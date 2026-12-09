"""E218 (ticket imputation-protocol/105, plan 2026-12-09-h-replication step 1b): the bigger encoder off MCAR on
pendigits and letter, read on H. E119's and E121's arms, variants, seeds and machines again (tickets 49 and 50), with
ADR 0024's recipe of 2026-12-09 on every cell, so each run's headline is H and K and KC come beside.

    uv run --python 3.11 python -B scripts/experiments/encoder_off_mcar_h_run.py train <arm> <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/encoder_off_mcar_h_run.py --todo <queue> <queues>
    uv run --python 3.11 python -B scripts/experiments/encoder_off_mcar_h_run.py --units
    uv run --python 3.11 python -B scripts/experiments/encoder_off_mcar_h_run.py --selftest

Two blocks, never pooled: ``A`` is E119's (MAR ``marf`` and MNAR ``probit`` at 40 and 60nan, ADR 0037 decision 3),
``B`` is E121's (the same at 20nan, ADR 0018 decision 4). Arms: ``SMALL`` (E119's ``M``, renamed because M is a
readout: LAYERS 2, DIM_FEED 32, no final norm) and ``BIG`` (LAYERS 4, DIM_FEED 256, final layer norm), both as an
override over the MCAR sibling's resolved configuration, as ``large_batch.py`` built them. A unit is one variant and
seed: SMALL then BIG in one queue, so BIG reads the fold's baselines from the cache SMALL wrote and both arms of a pair
run on one machine (ADR 0035). Every unit runs on the machine that recorded it: seed 42 on gorgona8 but for the two
pairs the originals' amendments moved to medusa1, seeds 7 and 13 on medusa1. A cell is done when its cross-validation
summary is written, so relaunching resumes. Queues through ``c15_queue.sh`` with ``QUEUE_RUNNER``, ``QUEUE_STATE`` and ``QUEUE_THREADS=4``
(``train`` refuses any other ``OMP_NUM_THREADS``).
``ENCODER_H_SMOKE=1``: the smoke, seed 9903 on two variants, five decode epochs, its own tag; its scores are never
read. Run from the checkout root.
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
SMOKE = bool(os.environ.get("ENCODER_H_SMOKE"))
EXPERIMENT = "encoder-off-mcar-h-smoke-2026-12-09" if SMOKE else "encoder-off-mcar-h-2026-12-09"
# without ``decode_calibration none`` the default ``auto`` calibrates on the gaps' truth from 30% missing up
RECIPE = {"decode_checkpoint": "loss", "decode_calibration": "none", "score_induced_checkpoint": True, "score_calibrated": True}
ARMS: dict[str, dict[str, object]] = {
    "SMALL": {"LAYERS": 2, "DIM_FEED": 32, "ENCODER_FINAL_NORM": "none"},  # the encoder before ADRs 0018 and 0037
    "BIG": {"LAYERS": 4, "DIM_FEED": 256, "ENCODER_FINAL_NORM": "layer"}}
BLOCKS = {"A": tuple(f"{b}_{m}_{r}nan" for m in ("marf", "probit") for b in ("pendigits", "letter") for r in (40, 60)),
          "B": tuple(f"{b}_{m}_20nan" for m in ("marf", "probit") for b in ("pendigits", "letter"))}
MOVED = [("letter_probit_60nan", 42), ("letter_probit_20nan", 42)]  # the pairs E119 and E121 ran on medusa1 (amendments)
MACHINE = "gorgona8" if socket.gethostname() == "gorgona8" else "medusa1"
if SMOKE:  # one variant at each side of the 30% line, where ``auto`` would calibrate
    UNITS = {"gorgona8": [], "medusa1": [("pendigits_probit_20nan", 9903), ("pendigits_probit_60nan", 9903)]}
else:
    # the order only deals each machine's queues about evenly by the recorded wall times (ticket 105, the projection):
    # gorgona8 under --todo <q> 2; medusa1 under --todo <q> 4, each table and level's four units one place further on
    _FOUR = [("marf", 13), ("probit", 13), ("probit", 7), ("marf", 7)]
    UNITS = {
        "gorgona8": [(variant, 42) for variant in (
            "pendigits_marf_40nan", "pendigits_probit_40nan", "pendigits_marf_60nan", "pendigits_probit_20nan",
            "pendigits_probit_60nan", "letter_marf_40nan", "pendigits_marf_20nan", "letter_probit_40nan",
            "letter_marf_60nan", "letter_marf_20nan")],
        "medusa1": [(f"{base}_{mechanism}_{level}nan", seed)
                    for k, (base, level) in enumerate((base, level) for base in ("letter", "pendigits") for level in (60, 40, 20))
                    for mechanism, seed in _FOUR[k % 4:] + _FOUR[:k % 4]] + MOVED,
    }


def block(variant: str) -> str:
    return "B" if variant.endswith("_20nan") else "A"


def configuration(arm: str, variant: str) -> dict[str, object]:
    """The MCAR sibling's resolved configuration (``<base>_<level>nan``: ADR 0036's P600 where it applies) with the
    arm's encoder, as E119 and E121 trained both arms. The recipe is passed beside it and wins over it."""
    from src.training.config import build_training_parser, logged_hyperparameters, resolve_training_request

    base, *_, level = variant.split("_")
    sibling = build_training_parser().parse_args(["--dataset_name", f"{base}_{level}", "--task", "imputation"])
    return {**logged_hyperparameters(resolve_training_request(sibling)), **ARMS[arm]}


def cell_dir(arm: str, variant: str, seed: int) -> Path:
    return STATE / "results" / f"{variant}_s{seed}_{arm}"


def finished(arm: str, variant: str, seed: int) -> bool:
    """A run that died leaves no cross-validation summary."""
    return any((cell_dir(arm, variant, seed) / variant).glob("*/metrics/cv_summary.json"))


def request(arm: str, variant: str, seed: int) -> Namespace:
    """The namespace a cell trains with: the arm's override, and the recipe beside it."""
    out = cell_dir(arm, variant, seed)
    args = Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": arm, "block": block(variant)},
                     hyperparams_override=configuration(arm, variant), **RECIPE)
    if SMOKE:
        args.decode_epochs = 5
    return args


def train(arm: str, variant: str, seed: int) -> None:
    # the recorded cells ran 4 threads each; c15_queue.sh defaults to 2 unless QUEUE_THREADS=4
    if os.environ.get("OMP_NUM_THREADS") != "4":
        sys.exit(f"OMP_NUM_THREADS is {os.environ.get('OMP_NUM_THREADS')!r}, not 4: launch c15_queue.sh with QUEUE_THREADS=4")
    from train import main as train_main

    train_main(request(arm, variant, seed), return_metrics=True)
    print("CELL_DONE", arm, variant, seed, flush=True)


def todo(which: int, queues: int) -> None:
    for k, (variant, seed) in enumerate(UNITS[MACHINE]):
        if k % queues == which - 1:
            for arm in ARMS:
                if not finished(arm, variant, seed):
                    print(arm, variant, seed)


def selftest() -> None:
    from src.training.config import complete_configuration, resolve_training_request

    units = [unit for machine in UNITS.values() for unit in machine]
    assert list(ARMS) == ["SMALL", "BIG"] and len(units) == len(set(units))
    for variant, seed in units:
        logged = {}
        for arm in ARMS:  # the namespace ``train`` passes: the recipe wins over the override and over ``auto``
            resolved = resolve_training_request(request(arm, variant, seed))
            values = resolved.hyperparameters
            assert (resolved.config_source, values.decode_checkpoint, values.decode_calibration) == ("override", "loss", "none"), (arm, variant)
            assert resolved.score_induced_checkpoint and resolved.score_calibrated and resolved.runtime.tracking_enabled, (arm, variant)
            assert values.decode_patience == 0, (arm, variant)  # so the decode trains every epoch whatever the checkpoint
            logged[arm] = complete_configuration(values, "imputation")
            assert {key: logged[arm][key] for key in ARMS[arm]} == ARMS[arm], (arm, variant)
        assert {key for key in logged["BIG"] if logged["BIG"][key] != logged["SMALL"][key]} == set(ARMS["BIG"]), variant
        # ADR 0018 decision 4 and ADR 0037 decision 3: the variant's own promoted file trains BIG
        own = request("BIG", variant, seed)
        del own.hyperparams_override
        assert complete_configuration(resolve_training_request(own).hyperparameters, "imputation") == logged["BIG"], variant
    if not SMOKE:
        assert {variant for variant, _ in units} == {*BLOCKS["A"], *BLOCKS["B"]} and len(BLOCKS["A"]) == 8 and len(BLOCKS["B"]) == 4
        assert len(units) == 36 and len(UNITS["gorgona8"]) == 10 and len(UNITS["medusa1"]) == 26
        assert {seed for _, seed in UNITS["gorgona8"]} == {42} and set(MOVED) <= set(UNITS["medusa1"])
        assert {seed for unit in UNITS["medusa1"] if unit not in MOVED for seed in unit[1:]} == {7, 13}
        assert all({seed for v, seed in units if v == variant} == {42, 7, 13} for variant in (*BLOCKS["A"], *BLOCKS["B"]))
    print("selftest passed:", {machine: len(found) for machine, found in UNITS.items()}, "units,", len(units) * len(ARMS), "cells;",
          "loss checkpoint, no calibration and DECODE_PATIENCE 0 on every arm and variant")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["train"] and len(argv) == 4 and argv[1] in ARMS:
        if (argv[2], int(argv[3])) not in UNITS[MACHINE]:  # a pair trains where its recorded run trained
            sys.exit(f"{argv[2]} seed {argv[3]} is not a unit of {MACHINE} (--units)")
        train(argv[1], argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        todo(int(argv[1]), int(argv[2]))
    elif argv == ["--units"]:
        for machine, found in UNITS.items():
            for variant, seed in found:
                print(machine, block(variant), variant, seed)
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
