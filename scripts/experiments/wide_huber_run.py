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
its own tag; its scores are never read.

``WIDE_HUBER_H=1``: E215 (docs/tickets/imputation-protocol/102-wide-huber-h.md), E212's units and machines again with
H as the headline (ADR 0024 as amended 2026-12-09): every cell passes ``RECIPE``, so the run keeps the epoch of the
lowest validation loss with no calibration and logs K and KC beside on the same trajectory. Its arms are ``SQ`` (the
default squared-error loss; E212's ``K`` arm, renamed because K is a readout here) and ``HU``. With ``E212_SMOKE=1``
its smoke, under its own tag. ``WIDE_HUBER_TABLE=nomao``: E214 (docs/tickets/imputation-protocol/101-wide-huber-nomao.md),
the same at H on the confirmation table ``nomao``, 20 and 40nan, fresh seeds, no smoke: ``train`` refuses a unit that
is not this machine's, ``--todo`` any queue count but the machine's (gorgona8 1, medusa1 2, one cell a card), and
``--selftest`` also checks the hashes of the complete table, the variants and the split (untracked files). Run from the checkout root.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import socket
import sys
import tempfile
from argparse import Namespace
from functools import partial
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))
if not os.environ.get("QUEUE_STATE"):
    sys.exit("set QUEUE_STATE (the study's state directory)")

STATE = Path(os.environ["QUEUE_STATE"])
SMOKE = bool(os.environ.get("E212_SMOKE"))
TABLE = os.environ.get("WIDE_HUBER_TABLE", "gas-drift")  # E214 sets nomao
H = TABLE == "nomao" or bool(os.environ.get("WIDE_HUBER_H"))  # E215 and E214: H as the headline, K and KC beside
if TABLE not in ("gas-drift", "nomao") or (SMOKE and TABLE != "gas-drift"):
    sys.exit(f"WIDE_HUBER_TABLE={TABLE}: gas-drift (E212) or nomao (E214, no smoke)")
STUDY = "E214" if TABLE == "nomao" else "E215" if H else "E212"
EXPERIMENT = {"E212": "wide-huber-2026-12-08", "E215": "wide-huber-h-2026-12-09", "E214": "wide-huber-nomao-2026-12-10"}[STUDY]
if SMOKE:
    EXPERIMENT = "wide-huber-h-smoke-2026-12-09" if H else "wide-huber-smoke-2026-12-08"
# without ``decode_calibration none`` the default ``auto`` calibrates on the gaps' truth from 30% missing up
RECIPE = {"decode_checkpoint": "loss", "decode_calibration": "none", "score_induced_checkpoint": True, "score_calibrated": True}
BASE = "SQ" if H else "K"  # the arm with the default loss
HUBER_DELTA = 0.036  # the median |fill - truth| of E190's induced numerical cells at 20 to 60nan, two figures (ticket 99)
ARMS: dict[str, float | None] = {BASE: None, "HU": HUBER_DELTA}  # the base arm passes no loss flag
MACHINE = "gorgona8" if socket.gethostname() == "gorgona8" else "medusa1"
if SMOKE:
    UNITS = {"medusa1": [("gas-drift_20nan", 9901), ("gas-drift_20nan", 9902)], "gorgona8": []}
elif TABLE == "nomao":
    # seeds in no store parameter or tag, tracked document (but as score digits) or state directory name (ticket 101);
    # medusa1's order puts seed 4817 in queue 1 (card 0) and 9236 in queue 2 (card 1) under --todo <q> 2
    UNITS = {"gorgona8": [("nomao_20nan", 2694), ("nomao_40nan", 2694)],
             "medusa1": [("nomao_20nan", 4817), ("nomao_20nan", 9236), ("nomao_40nan", 4817), ("nomao_40nan", 9236)]}
else:
    # seeds in no store parameter or tag, tracked document or state directory name (ticket 99)
    UNITS = {
        "gorgona8": [("gas-drift_20nan", 7346), ("gas-drift_40nan", 7346)],
        "medusa1": [("gas-drift_60nan", 7346)] + [(f"gas-drift_{level}nan", seed) for seed in (3918, 5207) for level in (20, 40, 60)],
    }
QUEUES = {"gorgona8": 1, "medusa1": 2}  # E214: one queue a card (a nomao cell peaked at 20.7 GB, ticket 80)
# E214's inputs, untracked, so no git freeze covers them: sha256 on both machines on 2026-12-10 (ticket 101)
DATA = {"datasets/processed_datasets/nomao/nomao_00nan.csv": "1928502bea53d77a6410a69074d35f8e9d1bc025ff07377e6be85f7fb3818b05",  # every gap's truth
        "datasets/processed_datasets/nomao/nomao_20nan.csv": "a7404608d7dc282a8dc7602eea9c7bf4dbfe08f426959e6d9e2697ad89d40fe6",
        "datasets/processed_datasets/nomao/nomao_40nan.csv": "b12321c4861bef79c52e4b0a8c81a9f4f4719dd57fa22e780cec61133bb52d75",
        "datasets/processed_datasets/splits/nomao_split.json": "7bdbab91ee913c003438ce5eb3da461b181e19f4431a99d966ec9082d16ff107"}


def cell_dir(arm: str, variant: str, seed: int) -> Path:
    return STATE / "results" / f"{variant}_s{seed}_{arm}"


def finished(arm: str, variant: str, seed: int) -> bool:
    """A run that died leaves no cross-validation summary."""
    return any((cell_dir(arm, variant, seed) / variant).glob("*/metrics/cv_summary.json"))


def train(arm: str, variant: str, seed: int) -> None:
    if TABLE == "nomao" and (variant, seed) not in UNITS[MACHINE]:  # before the import, so the selftest can assert it
        sys.exit(f"{variant} seed {seed} is not a unit of E214 on {MACHINE} (hostname {socket.gethostname()})")
    from train import main as train_main

    out = cell_dir(arm, variant, seed)
    args = Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": arm}, **(RECIPE if H else {}))
    if ARMS[arm] is not None:
        args.decode_huber_delta = ARMS[arm]
    if SMOKE:
        args.decode_epochs = 5
    train_main(args, return_metrics=True)
    print("CELL_DONE", arm, variant, seed, flush=True)


def todo(which: int, queues: int) -> None:
    if TABLE == "nomao" and not (queues == QUEUES[MACHINE] and 1 <= which <= queues):
        sys.exit(f"E214 runs on {MACHINE} in queues 1 to {QUEUES[MACHINE]}, not {which} of {queues}")
    for k, (variant, seed) in enumerate(UNITS[MACHINE]):
        if k % queues == which - 1:
            for arm in ARMS:
                if not finished(arm, variant, seed):
                    print(arm, variant, seed)


def selftest() -> None:
    global MACHINE, STATE
    units = [unit for machine in UNITS.values() for unit in machine]
    assert list(ARMS) == [BASE, "HU"] and (BASE == "SQ") == H
    if H:
        from src.training.config import load_hyperparameters

        for variant in sorted({variant for variant, _ in units}):  # the recipe wins over the promoted file and ``auto``
            resolved, _ = load_hyperparameters(Namespace(dataset_name=variant, task="imputation", **RECIPE))
            assert (resolved.decode_checkpoint, resolved.decode_calibration) == ("loss", "none"), variant
    if TABLE == "nomao":
        assert len(units) == len(set(units)) == 6 and {seed for _, seed in units} == {2694, 4817, 9236}
        assert {variant for variant, _ in units} == {"nomao_20nan", "nomao_40nan"}
        # each queue holds one seed, 20nan before 40nan, so a pair (and a seed) stays on one machine and card
        deal = {machine: [UNITS[machine][k::QUEUES[machine]] for k in range(QUEUES[machine])] for machine in UNITS}
        assert deal == {"gorgona8": [[("nomao_20nan", 2694), ("nomao_40nan", 2694)]],
                        "medusa1": [[("nomao_20nan", 4817), ("nomao_40nan", 4817)], [("nomao_20nan", 9236), ("nomao_40nan", 9236)]]}
        # todo() and train() as each machine runs them, on an empty scratch state (so no cell counts as finished)
        real = (MACHINE, STATE)
        with tempfile.TemporaryDirectory() as scratch:
            STATE = Path(scratch)
            for MACHINE in UNITS:
                for which in range(1, QUEUES[MACHINE] + 1):
                    with contextlib.redirect_stdout(io.StringIO()) as out:
                        todo(which, QUEUES[MACHINE])
                    listed = [tuple(line.split()) for line in out.getvalue().splitlines()]
                    assert listed == [(arm, variant, str(seed)) for variant, seed in deal[MACHINE][which - 1] for arm in ARMS], listed
                other = next(m for m in UNITS if m != MACHINE)
                refused = [partial(todo, q, n) for q, n in ((0, QUEUES[MACHINE]), (QUEUES[MACHINE] + 1, QUEUES[MACHINE]), (1, QUEUES[other]))]
                refused += [partial(train, "SQ", *UNITS[other][0]), partial(train, "HU", "nomao_60nan", UNITS[MACHINE][0][1])]
                for attempt in refused:
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            attempt()  # refused before any training import
                    except SystemExit:
                        continue
                    raise AssertionError(f"{attempt.func.__name__}{attempt.args} was not refused on {MACHINE}")
        MACHINE, STATE = real
        assert EXPERIMENT == "wide-huber-nomao-2026-12-10" and ARMS == {"SQ": None, "HU": 0.036} and H
        for path, digest in DATA.items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, f"{path} differs from ticket 101's hash"
            if path.endswith(".csv"):  # train's label_column, as wide_table_run passed it for E191
                assert "class" in (ROOT / path).open().readline().rstrip("\n").split(","), f"{path}: no class column"
        print("selftest passed:", {machine: len(found) for machine, found in UNITS.items()},
              f"units; queues {QUEUES}, one seed each, 20nan then 40nan; SQ then HU; --todo per queue and its refusals, train's refusals; "
              f"{len(DATA)} data hashes equal, label column class; "
              "loss checkpoint and no calibration resolved")
        return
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
