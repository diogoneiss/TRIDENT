"""E197's cells: the imputation default on three OpenML tables never run, at 20 to 80nan
(docs/tickets/imputation-protocol/86-new-tables-confirmation.md). With ``NEW_TABLES_PICK=1``, E198's: the same on
the next table of each stratum, on its own seeds (docs/tickets/imputation-protocol/87-new-tables-second-set.md).
With ``NEW_TABLES_PICK=2``, E200's: the six tables left in the order
(docs/tickets/imputation-protocol/89-new-tables-remaining.md).

    uv run --python 3.11 python -B scripts/experiments/new_tables_run.py train K <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/new_tables_run.py --todo <queue> <queues>
    uv run --python 3.11 python -B scripts/experiments/new_tables_run.py --check     # each variant's resolved configuration
    uv run --python 3.11 python -B scripts/experiments/new_tables_run.py --tuned     # "variant seed seed seed" lines for baseline_budget_run.py

The tables are the first of each stratum in ``datasets/new_tables.json`` (``datasets/select_new_tables.py``), unless
``PICKS`` records a substitution. ``NEW_TABLES_STATE`` moves the state directory (another machine's disk) and
``QUEUE_SEEDS`` (comma-separated) limits ``--todo`` to those seeds, so two machines never train one cell. Each cell is a default imputation run of the checkout, five folds, tracked in
MLflow, with no flag beside the defaults. A cell is done when its cross-validation summary is written, so
relaunching resumes. Queues through ``c15_queue.sh`` with ``QUEUE_RUNNER`` and ``QUEUE_STATE``; the cells are dealt
largest table first, each to the least-loaded queue. Run from the checkout root.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

PICK = int(os.environ.get("NEW_TABLES_PICK") or "0")  # 0: E197's tables; 1: E198's, the next of each stratum; 2: E200's, the rest
_DIRECTORY, EXPERIMENT, SEEDS = {
    0: ("trident-2026-11-30-new-tables", "new-tables-2026-11-30", (6237, 5080, 9623)),
    1: ("trident-2026-12-01-new-tables-2", "new-tables-2-2026-12-01", (3362, 5477, 8126)),
    2: ("trident-2026-12-01-new-tables-3", "new-tables-3-2026-12-01", (6391, 4586, 7025)),
}[PICK]  # each study's seeds: in no store parameter, document, script or state directory
STATE = Path(os.environ.get("NEW_TABLES_STATE") or f"/scratch2/diogoneiss/{_DIRECTORY}")
TUNED = STATE / "tuned_bar"
_RECORD = json.loads((ROOT / "datasets" / "new_tables.json").read_text())["strata"]
# stratum -> positions in its order; a substitution is recorded in the ticket
PICKS: dict[str, tuple[int, ...]] = {s: (PICK,) if PICK < 2 else tuple(range(2, len(_RECORD[s]))) for s in "SMC"}
ROWS: dict[str, int] = {_RECORD[s][k]["name"]: int(_RECORD[s][k]["rows"]) for s in "SMC" for k in PICKS[s]}
TABLES: tuple[str, ...] = tuple(ROWS)
LEVELS = (20, 40, 60, 80)
VARIANTS: tuple[str, ...] = tuple(f"{table}_{level}nan" for table in TABLES for level in LEVELS)
ARM = "K"


def cell_dir(variant: str, seed: int) -> Path:
    return STATE / "results" / f"{variant}_s{seed}_{ARM}"


def finished(variant: str, seed: int) -> list[Path]:
    """The cell's run directories that reached the cross-validation summary; a run that died leaves none."""
    return [path.parents[1] for path in (cell_dir(variant, seed) / variant).glob("*/metrics/cv_summary.json")]


def train(variant: str, seed: int) -> None:
    from train import main as train_main

    assert variant in VARIANTS and seed in SEEDS, (variant, seed)
    out = cell_dir(variant, seed)
    args = Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": ARM})
    train_main(args, return_metrics=True)
    print("CELL_DONE", ARM, variant, seed, flush=True)


def todo(which: int, queues: int) -> None:
    loads = [0] * queues
    seeds = tuple(int(s) for s in os.environ["QUEUE_SEEDS"].split(",")) if os.environ.get("QUEUE_SEEDS") else SEEDS
    assert set(seeds) <= set(SEEDS), seeds
    for rows, variant, seed in sorted(((ROWS[v.rsplit("_", 1)[0]], v, s) for v in VARIANTS for s in seeds), reverse=True):
        target = loads.index(min(loads))
        loads[target] += rows
        if target == which - 1 and not finished(variant, seed):
            print(ARM, variant, seed)


def check() -> None:
    from src.training.config import build_training_parser, logged_hyperparameters, resolve_training_request

    parser = build_training_parser()
    seen = {}
    for variant in VARIANTS:
        resolved = dict(logged_hyperparameters(resolve_training_request(parser.parse_args(["--dataset_name", variant, "--task", "imputation"]))))
        text = json.dumps(resolved, sort_keys=True, default=str)
        seen[variant] = hashlib.sha256(text.encode()).hexdigest()[:12]
        print(variant, seen[variant])
    assert len(set(seen.values())) == 1, "the variants do not resolve to one configuration"
    print(text)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:2] == ["train", ARM] and len(argv) == 4:
        train(argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        todo(int(argv[1]), int(argv[2]))
    elif argv == ["--check"]:
        check()
    elif argv == ["--tuned"]:
        for variant in VARIANTS:
            print(variant, *SEEDS)
    else:
        sys.exit(__doc__)
