"""E157's offline pass: ReMasker on one variant's folds (imputation-protocol/55).

    uv run --python 3.11 python -B scripts/experiments/remasker_run.py <out_dir> <variant> <seed> [<seed> ...]

For each seed, the variant's five folds are rebuilt exactly as a run built them
(``recompute_folds``: EVAL_MASK_RATE 0.2, no extra rates). ReMasker (``src/training/remasker.py``, the
paper's settings) is fitted on each training fold, on the GPU when there is one, and scored on the
fold's two populations by ``score_baselines``, the same cells and denominators as every baseline.

One CSV per (variant, seed), ``<out_dir>/<variant>_s<seed>.csv``, one row per fold, keys as in a
run's ``raw_fold_metrics.csv`` (``impute/<population>/baseline/remasker/<metric>``) plus the fit's
seconds. A finished file is skipped, so a relaunch resumes. Nothing is written to the store.
Run from the checkout root.

``REMASKER_REMASK=paper`` in the environment selects the paper's re-mask count (E158); the default is the reference
code's (E157). Each row records it as ``baseline/remasker/remask_paper`` (1 or 0).

A table with categorical columns (E161's MIMIC tables, read from ``$TRIDENT_DATASETS_ROOT``) is fitted on its
numerical columns alone, its categorical cells filled with the training mode (``baseline/remasker/categorical_mode``
1); the comparison that matters there is on the numerical cells.

The mean/mode baseline is scored beside it (``baseline/mean_mode/*``), so a CSV can be checked against the TRIDENT runs
(``scripts/explore/offline_mean_mode_check.py``); each row records ``REMASKER_FOLD_PREPROCESSING`` as
``baseline/remasker/fold_preprocessing_fold`` (1 or 0). ``REMASKER_FILLS=<dir>`` also writes each fold's fills of the
population the variant is read on (``read_population``: induced; masked for a variant without a complete sibling, mimic
``*_natural``) to ``<dir>/<variant>_s<seed>_fold<k>.csv`` (``scripts/experiments/fold_fills_export.py``); a seed whose
CSV is already done is skipped, fills included, so give an export a fresh ``<out_dir>``.
"""

from __future__ import annotations

import csv
import os
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.backfill_baseline_imputers import recompute_folds  # noqa: E402
from scripts.experiments.fold_fills_export import FoldScorers, fills_directory, fold_preprocessing, read_population  # noqa: E402
from src.training.imputation_baselines import BaselineImputer, MeanModeImputer  # noqa: E402
from src.training.remasker import fit_remasker_imputers  # noqa: E402

FOLDS = 5
RATE = 0.2
REMASK = os.environ.get("REMASKER_REMASK", "reference")
# ``fold`` scores the folds of a run under ``FOLD_PREPROCESSING fold`` (E236); ``table``, the default, as E157-E161 did.
FOLD_PREPROCESSING = fold_preprocessing("REMASKER_FOLD_PREPROCESSING")
FILLS = fills_directory("REMASKER_FILLS")


class _WithModes:
    """ReMasker on the numerical columns; a categorical column (the MIMIC tables, E161) gets the training mode,
    since ReMasker has no categorical path. Without this the hidden categorical cells would keep their true value."""

    name = "remasker"

    def __init__(self, remasker: BaselineImputer, modes: MeanModeImputer, categorical: Sequence[str]) -> None:
        self._remasker, self._modes, self._categorical = remasker, modes, list(categorical)

    def fit(self, frame: pd.DataFrame) -> None:
        self._remasker.fit(frame)
        self._modes.fit(frame)

    def impute(self, frame: pd.DataFrame, hidden: NDArray[np.bool_]) -> pd.DataFrame:
        out = self._remasker.impute(frame, hidden)
        out[self._categorical] = self._modes.impute(frame, hidden)[self._categorical]
        return out


def _fit(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> tuple[list[BaselineImputer], dict[str, float]]:
    naive = MeanModeImputer(numerical, categorical)
    naive.fit(train)
    started = time.time()
    remasker = fit_remasker_imputers(train, numerical, (), remask=REMASK)[0]
    seconds = time.time() - started
    method = _WithModes(remasker, naive, categorical) if categorical else remasker
    return [naive, method], {"baseline/remasker/fit_seconds": seconds, "baseline/remasker/remask_paper": float(REMASK == "paper"),
                             "baseline/remasker/categorical_mode": float(bool(categorical)),
                             "baseline/remasker/fold_preprocessing_fold": float(FOLD_PREPROCESSING == "fold")}


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        sys.exit(__doc__)
    out_dir, variant, seeds = Path(argv[0]), argv[1], [int(seed) for seed in argv[2:]]
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning)
    for seed in seeds:
        path = out_dir / f"{variant}_s{seed}.csv"
        if path.exists():
            print(f"SKIP {path.name}: done", flush=True)
            continue
        started = time.time()
        scorers = FoldScorers(_fit, FOLDS, FILLS, f"{variant}_s{seed}", population=read_population(variant), seed=seed)
        folds = recompute_folds(variant, seed, FOLDS, RATE, [], fold_scorer=scorers, on_fold=scorers.on_fold,
                                fold_preprocessing=FOLD_PREPROCESSING)
        columns = sorted({key for metrics in folds.values() for key in metrics})
        partial = path.with_suffix(".partial")
        with partial.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["variant", "seed", "fold", *columns])
            for fold, metrics in sorted(folds.items()):
                writer.writerow([variant, seed, fold, *(metrics.get(column, "") for column in columns)])
        partial.rename(path)
        print(f"DONE {variant} s{seed}: {len(folds)} folds, {time.time() - started:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
