"""What the offline baseline runners share (imputation-protocol/25, 26): the fold-preprocessing switch, the mean/mode
baseline scored beside each method, and an opt-in export of each fold's per-cell fills from the very fit scored.

A runner gives ``FoldScorers`` a ``fit(train, numerical, categorical)`` that returns every imputer to score (mean/mode
included) and the extra keys its CSV row carries. ``FoldScorers`` is then ``recompute_folds``'s ``fold_scorer`` and
its ``on_fold``. With a fills directory, each fold's cells of one population (``row`` is the position in the reset
test fold, as in the TRIDENT ledgers) are written to ``<dir>/<stem>_fold<k>.csv``, columns ``fold,row,column,kind,
actual`` and one per method (every imputer but mean/mode). The population is the one the variant is read on
(``read_population``): ``induced``, the test fold's real gaps, when the variant has a complete sibling, the default;
otherwise (mimic ``*_natural``, which has no induced cells) ``masked``, the EVAL_MASK_RATE cells, scored once per fold
by the runners (no extra rates; a second masked call to the same fold raises rather than overwrite the file). The
fills are the very frame the scored ``impute`` call returned (``_Recorded``; no second pass, so GPU nondeterminism
cannot split them), and the file is read back and rescored before it is renamed into place: its ``impute_score`` must
equal the one just logged.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from scripts.backfill_baseline_imputers import FoldScorer
from src.training.distribution_metrics import fold_distribution_scores
from src.training.imputation_baselines import BaselineImputer, score_baselines
from src.training.data import has_complete_sibling
from src.training.imputation_metrics import NUMERICAL, score_cells
from src.training.types import DEFAULT_FOLD_PREPROCESSING, FOLD_PREPROCESSINGS, DatasetSpec

NAIVE = "mean_mode"
KEYS = ["row", "column", "kind", "actual"]
# Every imputer scored on the fold, mean/mode included, and the extra keys of the fold's CSV row.
Fitter = Callable[[pd.DataFrame, Sequence[str], Sequence[str]], tuple[Sequence[BaselineImputer], Mapping[str, float]]]


def fold_preprocessing(variable: str, environ: Mapping[str, str] = os.environ) -> str:
    """The environment's ``FOLD_PREPROCESSING`` for a runner (default ``table``); any other value than table or fold
    stops the runner before it fits anything."""
    value = environ.get(variable, DEFAULT_FOLD_PREPROCESSING)
    if value not in FOLD_PREPROCESSINGS:
        raise SystemExit(f"{variable} must be {' or '.join(FOLD_PREPROCESSINGS)}, not {value!r}")
    return value


def read_population(variant: str) -> str:
    """The population a variant is read on: ``induced`` with a complete sibling, ``masked`` without one."""
    return "induced" if has_complete_sibling(DatasetSpec.from_name(variant, None)) else "masked"


def fills_directory(variable: str, environ: Mapping[str, str] = os.environ) -> Path | None:
    value = environ.get(variable)
    if not value:
        return None
    path = Path(value)
    path.mkdir(parents=True, exist_ok=True)
    return path


def hidden_mask(frame: pd.DataFrame, cells: pd.DataFrame) -> NDArray[np.bool_]:
    """The scored cells as ``score_baselines`` hides them."""
    hidden = np.zeros(frame.shape, dtype=bool)
    hidden[cells["row"].to_numpy(dtype=int), frame.columns.get_indexer(pd.Index(cells["column"]))] = True
    return hidden


def computed(scores: Mapping[str, float]) -> dict[str, float]:
    """The scores without the ones left NaN, so a runner's CSV has an empty cell there and not ``nan``."""
    return {name: value for name, value in scores.items() if np.isfinite(value)}


class _Recorded:
    """An imputer that keeps the frame its last ``impute`` returned, keyed by the hidden mask it was given."""

    def __init__(self, inner: BaselineImputer) -> None:
        self.inner, self.name = inner, inner.name
        self.last: tuple[bytes, pd.DataFrame] | None = None

    def fit(self, frame: pd.DataFrame) -> None:
        self.inner.fit(frame)

    def impute(self, frame: pd.DataFrame, hidden: NDArray[np.bool_]) -> pd.DataFrame:
        key = hidden.tobytes() + repr(hidden.shape).encode()
        if self.last is not None and self.last[0] == key:
            return self.last[1]
        filled = self.inner.impute(frame, hidden)
        self.last = (key, filled)
        return filled


def fold_fills(methods: Sequence[BaselineImputer], frame: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """One row per scored cell, ``KEYS`` and each method's guess, read back as ``score_baselines`` reads it."""
    hidden = hidden_mask(frame, cells)
    rows, columns = cells["row"].to_numpy(dtype=int), frame.columns.get_indexer(pd.Index(cells["column"]))
    kinds = cells["kind"].to_numpy()
    table = cells[KEYS].reset_index(drop=True)
    for method in methods:
        guesses = method.impute(frame, hidden).to_numpy(dtype=object)[rows, columns]
        table[method.name] = [float(guess) if kind == NUMERICAL else str(guess) for guess, kind in zip(guesses, kinds)]
    return table


def read_fills(path: Path) -> pd.DataFrame:
    """A fills file as scored: every value a string (a category named "NA" stays one), numbers back to floats."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    numerical = (table["kind"] == NUMERICAL).to_numpy()
    for column in table.columns.drop(["fold", "row", "column", "kind"]):
        values = table[column].to_numpy(dtype=object)
        values[numerical] = values[numerical].astype(float)
        table[column] = values
    return table.astype({"fold": int, "row": int})


def check_fills(table: pd.DataFrame, cells: pd.DataFrame, naive: Mapping[str, float | str],
                metrics: Mapping[str, float]) -> None:
    """The exported cells are the scored ones, once each, and rescoring each method's column gives the logged
    ``impute_score`` (rel tol 1e-6)."""
    scored = set(zip(cells["row"].astype(int), cells["column"].astype(str)))
    exported = list(zip(table["row"].astype(int), table["column"].astype(str)))
    if len(exported) != len(cells) or set(exported) != scored:
        raise ValueError(f"exported {len(exported)} cells, {len(set(exported))} distinct; scored {len(scored)}")
    for name in table.columns.drop(["fold", *KEYS]):
        got = score_cells(table[KEYS].assign(imputed=table[name]), naive).metrics["impute_score"]
        logged = metrics[f"baseline/{name}/impute_score"]
        if not np.isclose(got, logged, rtol=1e-6, atol=0.0, equal_nan=True):
            raise ValueError(f"{name}: exported fills score {got!r}, logged impute_score {logged!r}")


def export_fills(path: Path, fold: int, methods: Sequence[BaselineImputer], frame: pd.DataFrame, cells: pd.DataFrame,
                 naive: Mapping[str, float | str], metrics: Mapping[str, float]) -> None:
    """Write, read back, check, then rename: a file in place is a checked file."""
    partial = path.with_suffix(".partial")
    fold_fills(methods, frame, cells).assign(fold=fold)[["fold", *KEYS, *(m.name for m in methods)]].to_csv(partial, index=False, na_rep="nan")
    check_fills(read_fills(partial), cells, naive, metrics)
    partial.rename(path)


class FoldScorers:
    """``recompute_folds``'s ``fold_scorer`` and ``on_fold`` for one (variant, seed): a new one per seed, since it
    counts folds. ``recompute_folds`` builds a fold's scorer once per fold, in order (no ``done``)."""

    def __init__(self, fit: Fitter, folds: int, fills: Path | None, stem: str, population: str = "induced",
                 seed: int | None = None) -> None:
        """``seed``, the folds' own, also gives every imputer's ``dist_score`` and ``sw_score``."""
        if population not in ("induced", "masked"):
            raise ValueError(f"population must be induced or masked, not {population!r}")
        self.fit, self.folds, self.fills, self.stem, self.population = fit, folds, fills, stem, population
        self.fold, self.seed = 0, seed

    def __call__(self, train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> FoldScorer:
        self.fold += 1
        if self.fold > self.folds:
            raise RuntimeError(f"{self.stem}: scorer built for fold {self.fold} of {self.folds}")
        fold = self.fold
        fitted, extras = self.fit(train, numerical, categorical)
        imputers: list[BaselineImputer] = [i if i.name == NAIVE or self.fills is None else _Recorded(i) for i in fitted]
        methods = [imputer for imputer in imputers if imputer.name != NAIVE]
        exported = False

        def score(test: pd.DataFrame, cells: pd.DataFrame, naive: Mapping[str, float | str]) -> Mapping[str, float]:
            nonlocal exported
            export = self.fills is not None and not cells.empty and bool((cells["population"] == self.population).all())
            if export and exported:
                raise RuntimeError(f"{self.stem}: a second {self.population} call reached fold {fold}; its fills would overwrite the first")
            scored = score_baselines(imputers, test, cells, naive)
            metrics = {key: float(value) for key, value in scored.metrics.items()}
            if export:
                assert self.fills is not None
                export_fills(self.fills / f"{self.stem}_fold{fold}.csv", fold, methods, test, cells, naive, metrics)
                exported = True
            if self.seed is not None:
                named = {f"baseline/{name}": values for name, values in scored.fills.items()}
                metrics |= computed(fold_distribution_scores(named, cells, train, test, numerical, naive, self.seed, fold))
            return metrics | dict(extras)

        return score

    def on_fold(self, ordinal: int, metrics: dict[str, float]) -> None:
        if ordinal != self.fold:
            raise RuntimeError(f"{self.stem}: fold {ordinal} scored by the scorer built for fold {self.fold}")
