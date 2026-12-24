"""The E238 metrics panel's classics pass: the nine classic imputers on one variant's folds, for their fills.

    uv run --python 3.11 python -B scripts/experiments/classics_run.py <out_dir> <variant> <seed> [<seed> ...]

For each seed, the variant's five folds are rebuilt exactly as a run built them (``recompute_folds``: EVAL_MASK_RATE
0.2, no extra rates), and the classics a run logs beside TRIDENT are fitted on each training fold and scored on the
fold's populations by ``score_baselines``: mean_mode, knn5, knn10 and hgb (``fit_baseline_imputers``), lgbm, missforest,
condexp, softimpute and ice. The run's own ``raw_fold_metrics.csv`` holds their recorded scores; this pass supplies the
per-cell fills its panel reads, and its scores are only the gate that the refit is the run's.

One CSV per (variant, seed), ``<out_dir>/<variant>_s<seed>.csv``, one row per fold, keys as in a run's
``raw_fold_metrics.csv`` (``impute/<population>/baseline/<name>/<metric>``) plus ``baseline/classics/fit_seconds`` and
``baseline/classics/fold_preprocessing_fold`` (1 or 0). A finished file is skipped, so a relaunch resumes. Nothing is
written to the store. Run from the checkout root, on the CPU.

``CLASSICS_FOLD_PREPROCESSING=fold`` scores the folds of a run under ``FOLD_PREPROCESSING fold``; ``table`` is the
default. ``CLASSICS_THREADS`` (default 4) sets missForest's threads and caps BLAS/OpenMP's
(OMP/MKL/OPENBLAS_NUM_THREADS, unless already set). LightGBM keeps the 8 threads the runs used: its fits depend on the
count (mimic-cardio_natural's lgbm macro-F1 moved by up to 0.034 at 4), the forest's and the BLAS fits do not. ``CLASSICS_FILLS=<dir>`` also writes
each fold's fills of the population the variant is read on (``read_population``: induced; masked for a variant without a
complete sibling, mimic ``*_natural``) to ``<dir>/<variant>_s<seed>_fold<k>.csv``
(``scripts/experiments/fold_fills_export.py``); a seed whose CSV is already done is skipped, fills included, so give an
export a fresh ``<out_dir>``.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # cap BLAS/OpenMP (hgb, knn, the linear fits) before numpy loads; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, os.environ.get("CLASSICS_THREADS", "4"))

import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.backfill_baseline_imputers import recompute_folds  # noqa: E402
from scripts.experiments.fold_fills_export import FoldScorers, fills_directory, fold_preprocessing, read_population  # noqa: E402
from src.training import missforest  # noqa: E402
from src.training.imputation_baselines import BaselineImputer, fit_baseline_imputers  # noqa: E402
from src.training.lightgbm_baseline import fit_lightgbm_imputers  # noqa: E402
from src.training.linear_baselines import fit_linear_imputers  # noqa: E402
from src.training.missforest import fit_missforest_imputers  # noqa: E402

FOLDS = 5
RATE = 0.2
FOLD_PREPROCESSING = fold_preprocessing("CLASSICS_FOLD_PREPROCESSING")
FILLS = fills_directory("CLASSICS_FILLS")
THREADS = int(os.environ.get("CLASSICS_THREADS", "4"))
# The names a B2 run logs under impute/<population>/baseline/ (E236-E238's raw_fold_metrics.csv).
NAMES = ("mean_mode", "knn5", "knn10", "hgb", "lgbm", "missforest", "condexp", "softimpute", "ice")


def _fit(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> tuple[list[BaselineImputer], dict[str, float]]:
    started = time.time()
    imputers = [*fit_baseline_imputers(train, numerical, categorical), *fit_lightgbm_imputers(train, numerical, categorical),
                *fit_missforest_imputers(train, numerical, categorical), *fit_linear_imputers(train, numerical, categorical)]
    if tuple(sorted(i.name for i in imputers)) != tuple(sorted(NAMES)):
        raise RuntimeError(f"fitted {[i.name for i in imputers]}, the runs log {list(NAMES)}")
    return imputers, {"baseline/classics/fit_seconds": time.time() - started,
                      "baseline/classics/fold_preprocessing_fold": float(FOLD_PREPROCESSING == "fold")}


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        sys.exit(__doc__)
    out_dir, variant, seeds = Path(argv[0]), argv[1], [int(seed) for seed in argv[2:]]
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=UserWarning)
    missforest.THREADS = THREADS  # lightgbm_baseline.THREADS stays 8, as in the runs: its fits depend on it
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
