"""What the offline baseline runners share (imputation-protocol/25, 26): the fold-preprocessing switch, the mean/mode
baseline scored beside each method, and an opt-in export of each fold's per-cell fills from the very fit scored.

A runner gives ``FoldScorers`` a ``fit(train, numerical, categorical)`` that returns every imputer to score (mean/mode
included) and the extra keys its CSV row carries. ``FoldScorers`` is then ``recompute_folds``'s ``fold_scorer`` and
its ``on_fold``. With a fills directory, each fold's ``induced`` cells (the test fold's real gaps; ``row`` is the
position in the reset test fold, as in the TRIDENT ledgers) are written to ``<dir>/<stem>_fold<k>.csv``, columns
``fold,row,column,kind,actual`` and one per method (every imputer but mean/mode). The fills are the very frame the
scored ``impute`` call returned (``_Recorded``; no second pass, so GPU nondeterminism cannot split them), and the file
is read back and rescored before it is renamed into place: its ``impute_score`` must equal the one just logged. A variant without induced cells (mimic ``*_natural``) writes none.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from scripts.backfill_baseline_imputers import FoldScorer
from src.training.imputation_baselines import BaselineImputer, score_baselines
from src.training.imputation_metrics import NUMERICAL, score_cells
from src.training.types import DEFAULT_FOLD_PREPROCESSING, FOLD_PREPROCESSINGS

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

    def __init__(self, fit: Fitter, folds: int, fills: Path | None, stem: str) -> None:
        self.fit, self.folds, self.fills, self.stem = fit, folds, fills, stem
        self.fold = 0

    def __call__(self, train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> FoldScorer:
        self.fold += 1
        if self.fold > self.folds:
            raise RuntimeError(f"{self.stem}: scorer built for fold {self.fold} of {self.folds}")
        fold = self.fold
        fitted, extras = self.fit(train, numerical, categorical)
        imputers: list[BaselineImputer] = [i if i.name == NAIVE or self.fills is None else _Recorded(i) for i in fitted]
        methods = [imputer for imputer in imputers if imputer.name != NAIVE]

        def score(test: pd.DataFrame, cells: pd.DataFrame, naive: Mapping[str, float | str]) -> Mapping[str, float]:
            metrics = {key: float(value) for key, value in score_baselines(imputers, test, cells, naive).metrics.items()}
            if self.fills is not None and not cells.empty and (cells["population"] == "induced").all():
                export_fills(self.fills / f"{self.stem}_fold{fold}.csv", fold, methods, test, cells, naive, metrics)
            return metrics | dict(extras)

        return score

    def on_fold(self, ordinal: int, metrics: dict[str, float]) -> None:
        if ordinal != self.fold:
            raise RuntimeError(f"{self.stem}: fold {ordinal} scored by the scorer built for fold {self.fold}")
