"""Exploration (CLAUDE.md, "Two modes"): TabPFN v2 on one variant's folds as an exploration cell sees them.

    uv run --python 3.11 python -B scripts/explore/tabpfn_cell.py <variant> <seed> [<context_nan>]

``scripts/experiments/tabpfn_run.py``'s pass (``recompute_folds``, the same five folds and cells as a run) under
``FOLD_PREPROCESSING fold``, so its numbers pair with the cells of ``scripts/explore/cell.py``. ``context_nan`` (e.g.
0.2) hides that share of the training fold's cells at random before TabPFN is fitted (the Step 1 "PM" arm: the
context then shows gaps like the queries'). The mean/mode baseline is scored beside it: its numbers must equal the
exploration cells' own, which proves the folds and cells are the same. One CSV per call under
/scratch/diogoneiss/explore/tabpfn/, a row per fold, keys as in raw_fold_metrics.csv. Run from the checkout root.
``TABPFN_FILLS=<dir>`` also writes each fold's fills of the population the variant is read on (``read_population``:
induced; masked for a variant without a complete sibling, mimic ``*_natural``) to ``<dir>/<csv stem>_fold<k>.csv``
(``scripts/experiments/fold_fills_export.py``); a call whose CSV is already done is skipped, fills included.
``TABPFN_VERSION=v3.5`` takes that checkpoint instead of v2's, without v2's caps on rows and classes. The columns keep the
name ``baseline/tabpfn/…``, so such a call must name its own ``TABPFN_OUT``. ``TABPFN_CONTEXT_ROWS=<n>`` caps v3.5's context
(E270's stage 4: v2's 10,000).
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
import torch

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.backfill_baseline_imputers import recompute_folds  # noqa: E402
from scripts.experiments.fold_fills_export import FoldScorers, fills_directory, read_population  # noqa: E402
from src.training.imputation_baselines import BaselineImputer, MeanModeImputer  # noqa: E402
from src.training.tabpfn_baseline import Version, fit_tabpfn_imputers  # noqa: E402

OUT = Path(os.environ.get("TABPFN_OUT", "/scratch/diogoneiss/explore/tabpfn"))
VERSIONS: dict[str, Version] = {"v2": "v2", "v3.5": "v3.5"}


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        sys.exit(__doc__)
    variant, seed = argv[0], int(argv[1])
    context_nan = float(argv[2]) if len(argv) > 2 else 0.0
    version = VERSIONS[os.environ.get("TABPFN_VERSION", "v2")]
    if version != "v2" and "TABPFN_OUT" not in os.environ:
        sys.exit(f"TABPFN_VERSION={version} needs a TABPFN_OUT of its own: v2's CSVs have the same names")
    rows = int(os.environ["TABPFN_CONTEXT_ROWS"]) if "TABPFN_CONTEXT_ROWS" in os.environ else None
    if rows is not None and version == "v2":
        sys.exit("TABPFN_CONTEXT_ROWS is for v3.5: v2 has its own cap")
    warnings.filterwarnings("ignore", category=UserWarning)

    def fit(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> tuple[list[BaselineImputer], dict[str, float]]:
        naive = MeanModeImputer(numerical, categorical)
        naive.fit(train)
        context = train.mask(np.random.default_rng(2026).random(train.shape) < context_nan) if context_nan else train
        started = time.time()
        imputers: list[BaselineImputer] = [naive, *fit_tabpfn_imputers(context, numerical, categorical, version, rows)]
        return imputers, {"baseline/tabpfn/fit_seconds": time.time() - started}

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{variant}_s{seed}{f'_ctx{round(context_nan * 100)}' if context_nan else ''}.csv"
    if path.exists():
        print(f"SKIP {path.name}: done", flush=True)
        return
    started = time.time()
    scorers = FoldScorers(fit, 5, fills_directory("TABPFN_FILLS"), path.stem, population=read_population(variant), seed=seed)
    folds = recompute_folds(variant, seed, 5, 0.2, [], fold_scorer=scorers, on_fold=scorers.on_fold, fold_preprocessing="fold")
    columns = sorted({key for metrics in folds.values() for key in metrics})
    with path.with_suffix(".partial").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "seed", "fold", *columns])
        for fold, metrics in sorted(folds.items()):
            writer.writerow([variant, seed, fold, *(metrics.get(column, "") for column in columns)])
    path.with_suffix(".partial").rename(path)
    print(f"DONE {path.name}: {len(folds)} folds, {time.time() - started:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0:.1f} GB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
