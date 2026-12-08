"""E212 (docs/tickets/imputation-protocol/99-wide-huber.md): the imputation default (arm ``K``) against the same with
the decode stage's numerical loss as twice the Huber loss at delta 0.036 (arm ``HU``, ``--decode_huber_delta``) on
``gas-drift`` at 20, 40 and 60nan, seeds no run has used.

    uv run --python 3.11 python -B scripts/experiments/wide_huber_run.py train <arm> <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/wide_huber_run.py --todo <queue> <queues>
    uv run --python 3.11 python -B scripts/experiments/wide_huber_run.py --units

A unit is one variant and seed: its K cell, then its HU cell, in the same queue, so HU reads the fold's baselines from
the cache K wrote (the key holds the machine, never the model's flags) and both arms of a pair run on one machine
(ADR 0035). Units are split between the machines by a fixed table; ``--todo`` lists this machine's. A cell is done when
its cross-validation summary is written, so relaunching resumes. Queues through ``c15_queue.sh`` with
``QUEUE_RUNNER`` and ``QUEUE_STATE``. ``E212_SMOKE=1``: the smoke, seeds 9901 and 9902 at 20nan, five decode epochs,
its own tag; its scores are never read. Run from the checkout root.
"""

from __future__ import annotations

import os
import socket
import sys
from argparse import Namespace
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))
if not os.environ.get("QUEUE_STATE"):
    sys.exit("set QUEUE_STATE (the study's state directory)")

STATE = Path(os.environ["QUEUE_STATE"])
SMOKE = bool(os.environ.get("E212_SMOKE"))
EXPERIMENT = "wide-huber-smoke-2026-12-08" if SMOKE else "wide-huber-2026-12-08"
HUBER_DELTA = 0.036  # the median |fill - truth| of E190's induced numerical cells at 20 to 60nan, two figures (ticket 99)
ARMS: dict[str, float | None] = {"K": None, "HU": HUBER_DELTA}  # K passes no flag: the defaults as they are
MACHINE = "gorgona8" if socket.gethostname() == "gorgona8" else "medusa1"
if SMOKE:
    UNITS = {"medusa1": [("gas-drift_20nan", 9901), ("gas-drift_20nan", 9902)], "gorgona8": []}
else:
    # seeds in no store parameter or tag, tracked document or state directory name (ticket 99)
    UNITS = {
        "gorgona8": [("gas-drift_20nan", 7346), ("gas-drift_40nan", 7346)],
        "medusa1": [("gas-drift_60nan", 7346)] + [(f"gas-drift_{level}nan", seed) for seed in (3918, 5207) for level in (20, 40, 60)],
    }


def cell_dir(arm: str, variant: str, seed: int) -> Path:
    return STATE / "results" / f"{variant}_s{seed}_{arm}"


def finished(arm: str, variant: str, seed: int) -> bool:
    """A run that died leaves no cross-validation summary."""
    return any((cell_dir(arm, variant, seed) / variant).glob("*/metrics/cv_summary.json"))


def train(arm: str, variant: str, seed: int) -> None:
    from train import main as train_main

    out = cell_dir(arm, variant, seed)
    args = Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": arm})
    if ARMS[arm] is not None:
        args.decode_huber_delta = ARMS[arm]
    if SMOKE:
        args.decode_epochs = 5
    train_main(args, return_metrics=True)
    print("CELL_DONE", arm, variant, seed, flush=True)


def todo(which: int, queues: int) -> None:
    for k, (variant, seed) in enumerate(UNITS[MACHINE]):
        if k % queues == which - 1:
            for arm in ARMS:
                if not finished(arm, variant, seed):
                    print(arm, variant, seed)


def selftest() -> None:
    units = [unit for machine in UNITS.values() for unit in machine]
    assert len(units) == len(set(units)) == (2 if SMOKE else 9)
    if not SMOKE:
        assert {seed for _, seed in units} == {7346, 3918, 5207}
        assert {variant for variant, _ in units} == {f"gas-drift_{level}nan" for level in (20, 40, 60)}
    print("selftest passed:", {machine: len(found) for machine, found in UNITS.items()})


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["train"] and len(argv) == 4 and argv[1] in ARMS:
        train(argv[1], argv[2], int(argv[3]))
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
