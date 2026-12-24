"""An offline pass: not-MIWAE on one variant's folds (imputation-protocol/25 and 26).

    uv run --python 3.11 python -B scripts/experiments/notmiwae_run.py <out_dir> <variant> <seed> [<seed> ...]

For each seed, the variant's five folds are rebuilt exactly as a run built them (``recompute_folds``: EVAL_MASK_RATE
0.2, no extra rates). not-MIWAE (``scripts/experiments/not_miwae.py``, ticket 25's settings) is fitted ONCE on each
training fold, on the CPU with ``not_miwae.THREADS`` threads, and that one fit is read two ways with 10,000 draws, as
E73 did (``fit_notmiwae_fills``, ticket 26): ``notmiwae_mean`` (the decoder's means under its weights, the primary
number) and ``notmiwae_draws`` (E72's fill). Both, and the mean/mode baseline, are scored on the fold's two populations
by ``score_baselines``, the same cells and denominators as every baseline.

One CSV per (variant, seed), ``<out_dir>/<variant>_s<seed>.csv``, one row per fold, keys as in a run's
``raw_fold_metrics.csv`` (``impute/<population>/baseline/<name>/<metric>``) plus the fit's seconds
(``baseline/notmiwae_mean/fit_seconds``). A finished file is skipped, so a relaunch resumes. Nothing is written to
the store. Run from the checkout root.

``NOTMIWAE_FOLD_PREPROCESSING=fold`` scores the folds of a run under ``FOLD_PREPROCESSING fold``; ``table`` is the
default; each row records it as ``baseline/notmiwae_mean/fold_preprocessing_fold`` (1 or 0). ``NOTMIWAE_FILLS=<dir>``
also writes each fold's induced-cell fills, both of them, to ``<dir>/<variant>_s<seed>_fold<k>.csv``
(``scripts/experiments/fold_fills_export.py``); a seed whose CSV is already done is skipped, fills included.
``NOTMIWAE_MIWAE=1`` (E261) also fits MIWAE beside it (``miwae``, ``fit_vae_pair``) and records not-MIWAE's learnt sign
parameter per column as ``baseline/notmiwae_mean/w/<column>``; the not-MIWAE fit and fills are the same either way.
"""

from __future__ import annotations

import csv
import os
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
from scripts.experiments.fold_fills_export import FoldScorers, fills_directory, fold_preprocessing  # noqa: E402
from scripts.experiments.not_miwae import fit_notmiwae_fills, fit_vae_pair  # noqa: E402
from src.training.imputation_baselines import BaselineImputer, MeanModeImputer  # noqa: E402

FOLDS = 5
RATE = 0.2
FOLD_PREPROCESSING = fold_preprocessing("NOTMIWAE_FOLD_PREPROCESSING")
FILLS = fills_directory("NOTMIWAE_FILLS")
WITH_MIWAE = os.environ.get("NOTMIWAE_MIWAE") == "1"


def _fit(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> tuple[list[BaselineImputer], dict[str, float]]:
    naive = MeanModeImputer(numerical, categorical)
    naive.fit(train)
    started = time.time()
    learnt: dict[str, float] = {}
    if WITH_MIWAE:
        views, learnt = fit_vae_pair(train, numerical, categorical)
    else:
        views = fit_notmiwae_fills(train, numerical, categorical)  # sets not_miwae.THREADS torch threads
    return [naive, *views], {**{f"baseline/notmiwae_mean/w/{column}": w for column, w in learnt.items()},
                             "baseline/notmiwae_mean/fit_seconds": time.time() - started,
                             "baseline/notmiwae_mean/fold_preprocessing_fold": float(FOLD_PREPROCESSING == "fold")}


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
        scorers = FoldScorers(_fit, FOLDS, FILLS, f"{variant}_s{seed}", seed=seed)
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
