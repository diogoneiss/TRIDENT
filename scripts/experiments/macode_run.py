"""E48's offline pass: MaCoDE on one variant's folds (imputation-protocol/07).

    uv run --python 3.11 python -B scripts/experiments/macode_run.py <out_dir> <variant> <seed> [<seed> ...]

For each seed, the variant's five folds are rebuilt exactly as a run built them
(``recompute_folds``: EVAL_MASK_RATE 0.2, no extra rates). MaCoDE (``src/training/macode.py``, the
paper's settings) is fitted on each training fold, on the GPU when there is one, and scored on the
fold's two populations by ``score_baselines``, the same cells and denominators as every baseline.

One CSV per (variant, seed), ``<out_dir>/<variant>_s<seed>.csv``, one row per fold, keys as in a
run's ``raw_fold_metrics.csv`` (``impute/<population>/baseline/macode/<metric>``) plus the fit's
seconds. A finished file is skipped, so a relaunch resumes. Nothing is written to the store.
Run from the checkout root.

The mean/mode baseline is scored beside it (``baseline/mean_mode/*``), so a CSV can be checked against the TRIDENT runs
(``scripts/explore/offline_mean_mode_check.py``). ``MACODE_FOLD_PREPROCESSING=fold`` scores the folds of a run under
``FOLD_PREPROCESSING fold``; ``table``, the default, as E48 did; each row records it as
``baseline/macode/fold_preprocessing_fold`` (1 or 0). ``MACODE_FILLS=<dir>`` also writes each fold's fills of the
population the variant is read on (``read_population``: induced; masked for a variant without a complete sibling, mimic
``*_natural``) to ``<dir>/<variant>_s<seed>_fold<k>.csv`` (``scripts/experiments/fold_fills_export.py``); a seed whose
CSV is already done is skipped, fills included, so give an export a fresh ``<out_dir>``.
"""

from __future__ import annotations

import csv
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.backfill_baseline_imputers import recompute_folds  # noqa: E402
from scripts.experiments.fold_fills_export import FoldScorers, fills_directory, fold_preprocessing, read_population  # noqa: E402
from src.training.imputation_baselines import BaselineImputer, MeanModeImputer  # noqa: E402
from src.training.macode import fit_macode_imputers  # noqa: E402

FOLDS = 5
RATE = 0.2
FOLD_PREPROCESSING = fold_preprocessing("MACODE_FOLD_PREPROCESSING")
FILLS = fills_directory("MACODE_FILLS")


def _fit(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> tuple[list[BaselineImputer], dict[str, float]]:
    naive = MeanModeImputer(numerical, categorical)
    naive.fit(train)
    started = time.time()
    imputers = fit_macode_imputers(train, numerical, categorical)
    return [naive, *imputers], {"baseline/macode/fit_seconds": time.time() - started,
                                "baseline/macode/fold_preprocessing_fold": float(FOLD_PREPROCESSING == "fold")}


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
