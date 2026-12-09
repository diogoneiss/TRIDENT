"""E217 (docs/tickets/imputation-protocol/104-biodeg-h.md; plan 2026-12-09-h-replication, step 1c): E195's twelve cells
again, the imputation default on ``biodeg`` at 20 to 80nan on seeds 1123/5813/2917, with H as the headline (ADR 0024 as
amended 2026-12-09): every cell passes ``RECIPE``, so the run keeps the epoch of the lowest validation loss with no
calibration and logs K and KC beside on the same trajectory.

    uv run --python 3.11 python -B scripts/experiments/biodeg_h_run.py train default <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/biodeg_h_run.py --todo <queue> <queues>
    uv run --python 3.11 python -B scripts/experiments/biodeg_h_run.py --units
    uv run --python 3.11 python -B scripts/experiments/biodeg_h_run.py --selftest

All twelve cells are gorgona8's, where E195 trained them: the baseline cache's key holds the machine, and only there is
a cell a second readout of E195's training (``DECODE_PATIENCE`` 0, so the trajectory does not depend on the checkpoint).
``train`` refuses a cell that is not this machine's. Cells are listed in E195's order, level by level. A cell is done
when its cross-validation summary is written, so relaunching resumes. Queues through ``c15_queue.sh`` with
``QUEUE_RUNNER``, ``QUEUE_STATE`` and ``QUEUE_THREADS=2``: ``train`` refuses a cell at any other thread count (the
ticket fixes two, the queue script's default). ``BIODEG_H_SMOKE=1``: the smoke, seed 1123 at 20 and 40nan, five decode
epochs, its own tag and its own cell directories (suffix ``_smoke``); its scores are never read. Any value of
``BIODEG_H_SMOKE``, "0" included, means the smoke: leave it unset for the study. ``--selftest`` asserts the resolved
checkpoint and calibration, and that today's resolved configuration is E195's recorded one but for the readout (and for
the five decode epochs under the smoke). Run from the checkout root.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from argparse import Namespace
from collections.abc import Mapping
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))
if not os.environ.get("QUEUE_STATE"):
    sys.exit("set QUEUE_STATE (the study's state directory)")

STATE = Path(os.environ["QUEUE_STATE"])
E195_STATE = Path(os.environ.get("E195_STATE") or "/scratch2/diogoneiss/trident-2026-11-30-biodeg-confirmation")
SMOKE = bool(os.environ.get("BIODEG_H_SMOKE"))
EXPERIMENT = "biodeg-h-smoke-2026-12-09" if SMOKE else "biodeg-h-2026-12-09"
# without ``decode_calibration none`` the default ``auto`` calibrates on the gaps' truth from 30% missing up
RECIPE = {"decode_checkpoint": "loss", "decode_calibration": "none", "score_induced_checkpoint": True, "score_calibrated": True}
READOUT = ("DECODE_CHECKPOINT", "DECODE_CALIBRATION")  # all a cell may differ in from E195's run of it
ARM = "default"  # E195's arm ``K``, renamed because K is a readout here
EPOCHS = {"decode_epochs": 5} if SMOKE else {}
THREADS = "2"  # per cell, fixed in ticket 104; E195's count is not recorded
VARIANTS: tuple[str, ...] = tuple(f"biodeg_{level}nan" for level in (20, 40, 60, 80))
SEEDS = (1123, 5813, 2917)  # E195's
MACHINE = "gorgona8" if socket.gethostname() == "gorgona8" else "medusa1"
UNITS: dict[str, list[tuple[str, int]]] = {
    "gorgona8": [("biodeg_20nan", 1123), ("biodeg_40nan", 1123)] if SMOKE else [(variant, seed) for variant in VARIANTS for seed in SEEDS],
    "medusa1": [],
}


def cell_dir(variant: str, seed: int) -> Path:
    return STATE / "results" / f"{variant}_s{seed}_{ARM}{'_smoke' if SMOKE else ''}"  # a smoke cell is never a study cell


def finished(variant: str, seed: int) -> list[Path]:
    """The cell's run directories that reached the cross-validation summary; a run that died leaves none."""
    return [path.parents[1] for path in (cell_dir(variant, seed) / variant).glob("*/metrics/cv_summary.json")]


def e195_run(variant: str, seed: int) -> Path:
    """E195's one run directory of the cell."""
    found = [path.parents[1] for path in (E195_STATE / "results" / f"{variant}_s{seed}_K" / variant).glob("*/metrics/cv_summary.json")]
    assert len(found) == 1, (variant, seed, len(found))
    return found[0]


def check_configuration(mine: Mapping[str, object], variant: str, seed: int) -> None:
    """``mine`` is E195's recorded configuration of the cell but for the readout. E195's files predate the Huber flag."""
    theirs = json.loads((e195_run(variant, seed) / "hyperparameters.json").read_text())
    assert (mine["DECODE_CHECKPOINT"], mine["DECODE_CALIBRATION"]) == ("loss", "none"), (variant, seed)
    assert (theirs["DECODE_CHECKPOINT"], theirs["DECODE_CALIBRATION"]) == ("induced", "none" if variant == "biodeg_20nan" else "gaps"), (variant, seed)
    assert theirs["DECODE_PATIENCE"] == 0, (variant, seed)  # so the trajectory is the same whatever the checkpoint
    moved = (*READOUT, "EPOCHS_DECODE") if SMOKE else READOUT  # the smoke trains five decode epochs
    assert not SMOKE or mine["EPOCHS_DECODE"] == 5, (variant, seed)
    assert {key: mine[key] for key in theirs if key not in moved} == {key: value for key, value in theirs.items() if key not in moved}, (variant, seed)
    assert {key: mine[key] for key in mine if key not in theirs} == {"DECODE_HUBER_DELTA": 0.0}, (variant, seed)


def train(variant: str, seed: int) -> None:
    from train import main as train_main

    if (variant, seed) not in UNITS[MACHINE]:
        sys.exit(f"{variant} seed {seed} is not a cell of {MACHINE}: E195 trained on gorgona8")
    if os.environ.get("OMP_NUM_THREADS") != THREADS:  # c15_queue.sh exports OMP_NUM_THREADS from QUEUE_THREADS
        sys.exit(f"E217 runs at {THREADS} threads a cell: launch through c15_queue.sh with QUEUE_THREADS={THREADS}")
    out = cell_dir(variant, seed)
    args = Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": ARM}, **RECIPE, **EPOCHS)
    train_main(args, return_metrics=True)
    print("CELL_DONE", ARM, variant, seed, flush=True)


def todo(which: int, queues: int) -> None:
    for k, (variant, seed) in enumerate(UNITS[MACHINE]):
        if k % queues == which - 1 and not finished(variant, seed):
            print(ARM, variant, seed)


def selftest() -> None:
    from src.training.config import complete_configuration, load_hyperparameters

    units = UNITS["gorgona8"]
    assert not UNITS["medusa1"] and len(units) == len(set(units)) == (2 if SMOKE else 12)
    assert SMOKE or ({variant for variant, _ in units}, {seed for _, seed in units}) == (set(VARIANTS), set(SEEDS))
    for variant, seed in units:  # the recipe wins over ``auto``; nothing else moved since E195
        resolved, _ = load_hyperparameters(Namespace(dataset_name=variant, task="imputation", **RECIPE, **EPOCHS))
        assert (resolved.decode_checkpoint, resolved.decode_calibration) == ("loss", "none"), variant
        check_configuration(complete_configuration(resolved, "imputation"), variant, seed)
    print(f"selftest passed: {len(units)} cells on gorgona8, none on medusa1; loss checkpoint and no calibration resolved; "
          f"E195's recorded configuration but for {', '.join(READOUT)}{' and EPOCHS_DECODE (5)' if SMOKE else ''} "
          f"(and DECODE_HUBER_DELTA 0.0, new since); DECODE_PATIENCE 0")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:2] == ["train", ARM] and len(argv) == 4:
        train(argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        todo(int(argv[1]), int(argv[2]))
    elif argv == ["--units"]:
        for machine, found in UNITS.items():
            for variant, seed in found:
                print(machine, variant, seed)
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
