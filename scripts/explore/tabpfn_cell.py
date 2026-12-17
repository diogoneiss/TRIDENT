"""Exploration (CLAUDE.md, "Two modes"): TabPFN v2 on one variant's folds as an exploration cell sees them.

    uv run --python 3.11 python -B scripts/explore/tabpfn_cell.py <variant> <seed> [<context_nan>]

``scripts/experiments/tabpfn_run.py``'s pass (``recompute_folds``, the same five folds and cells as a run) under
``FOLD_PREPROCESSING fold``, so its numbers pair with the cells of ``scripts/explore/cell.py``. ``context_nan`` (e.g.
0.2) hides that share of the training fold's cells at random before TabPFN is fitted (the Step 1 "PM" arm: the
context then shows gaps like the queries'). The mean/mode baseline is scored beside it: its numbers must equal the
exploration cells' own, which proves the folds and cells are the same. One CSV per call under
/scratch/diogoneiss/explore/tabpfn/, a row per fold, keys as in raw_fold_metrics.csv. Run from the checkout root.
"""

from __future__ import annotations

import csv
import os
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.backfill_baseline_imputers import FoldScorer, recompute_folds  # noqa: E402
from src.training.imputation_baselines import MeanModeImputer, score_baselines  # noqa: E402
from src.training.tabpfn_baseline import fit_tabpfn_imputers  # noqa: E402

OUT = Path(os.environ.get("TABPFN_OUT", "/scratch/diogoneiss/explore/tabpfn"))


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        sys.exit(__doc__)
    variant, seed = argv[0], int(argv[1])
    context_nan = float(argv[2]) if len(argv) > 2 else 0.0
    warnings.filterwarnings("ignore", category=UserWarning)

    def scorer(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> FoldScorer:
        naive = MeanModeImputer(numerical, categorical)
        naive.fit(train)
        context = train.mask(np.random.default_rng(2026).random(train.shape) < context_nan) if context_nan else train
        started = time.time()
        imputers = [naive, *fit_tabpfn_imputers(context, numerical, categorical)]
        seconds = time.time() - started

        def score(test: pd.DataFrame, cells: pd.DataFrame, means: Mapping[str, float | str]) -> Mapping[str, float]:
            metrics = {k: float(v) for k, v in score_baselines(imputers, test, cells, means).metrics.items()}
            return metrics | {"baseline/tabpfn/fit_seconds": seconds}

        return score

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{variant}_s{seed}{f'_ctx{round(context_nan * 100)}' if context_nan else ''}.csv"
    if path.exists():
        print(f"SKIP {path.name}: done", flush=True)
        return
    started = time.time()
    folds = recompute_folds(variant, seed, 5, 0.2, [], fold_scorer=scorer, fold_preprocessing="fold")
    columns = sorted({key for metrics in folds.values() for key in metrics})
    with path.with_suffix(".partial").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "seed", "fold", *columns])
        for fold, metrics in sorted(folds.items()):
            writer.writerow([variant, seed, fold, *(metrics.get(column, "") for column in columns)])
    path.with_suffix(".partial").rename(path)
    print(f"DONE {path.name}: {len(folds)} folds, {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
