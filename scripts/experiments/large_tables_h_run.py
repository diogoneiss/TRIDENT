"""E229: a second readout at H (ADR 0024) of the large-table configuration studies on MCAR pendigits and letter:
E104 (ADR 0036, P600 against the 256/450 default, block P), E116 (ADR 0037, the bigger encoder, block E) and E109
(ADR 0036's amendment, P600 on pendigits_60nan, block Q). Each cell retrains on the machine that recorded it with its
recorded ``hyperparameters.json`` as ``hyperparams_override`` and ADR 0024's recipe beside it, so its headline is H
and K and KC come beside on the same trajectory; by the gate, K or KC beside equals the recorded number.

    uv run --python 3.11 python -B scripts/experiments/large_tables_h_run.py train <arm> <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/large_tables_h_run.py --todo <queue> <queues>
    uv run --python 3.11 python -B scripts/experiments/large_tables_h_run.py --units
    uv run --python 3.11 python -B scripts/experiments/large_tables_h_run.py --selftest

Three blocks, never pooled, keyed by seed (disjoint across blocks): ``P`` arms ``M450`` (E104's M, renamed because M
is a readout) and ``P600``; ``E`` arms ``SMALL`` (E116's M) and ``BIG``; ``Q`` arms ``M450`` and ``P600``. A unit is
one block, variant and seed, both arms in one queue (ADR 0035), on the machine that recorded it: medusa1 19 units
(``--todo <q> 4``), gorgona8 8 (``--todo <q> 2``), dealt by the recorded unit minutes (design section 8). Recorded
runs are read under ``<home>/trident-2026-10-30-large-batch-{e104,e116,e109}/<M|P600|BIG>/<variant>_s<seed>``.
``train`` and ``todo`` refuse a ``QUEUE_STATE`` other than ``STATE``; ``train`` refuses a unit of the other machine,
``OMP_NUM_THREADS`` other than 4 and a missing CUDA device. A cell is done when its cross-validation summary is
written, so relaunching resumes. Launch through ``c15_queue.sh`` with ``QUEUE_RUNNER``, ``QUEUE_STATE`` and
``QUEUE_THREADS=4``. ``LARGE_TABLES_H_SMOKE=1``: the smoke, seed 9904, ``pendigits_40nan`` in block P pinned to
s2468's recorded files and in block E to s7171's, five decode epochs, its own tag and state; its scores are never
read. Run from the checkout root.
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

SMOKE = bool(os.environ.get("LARGE_TABLES_H_SMOKE"))
EXPERIMENT = "large-tables-h-smoke-2026-12-12" if SMOKE else "large-tables-h-2026-12-12"
MACHINE = "gorgona8" if socket.gethostname() == "gorgona8" else "medusa1"
HOME = Path("/scratch2/diogoneiss" if MACHINE == "gorgona8" else "/scratch/diogoneiss")
STATE = HOME / ("trident-2026-12-12-large-tables-h" + ("-smoke" if SMOKE else ""))
# without ``decode_calibration none`` the default ``auto`` calibrates on the gaps' truth from 30% missing up
RECIPE = {"decode_checkpoint": "loss", "decode_calibration": "none", "score_induced_checkpoint": True, "score_calibrated": True}
READOUT = ("DECODE_CHECKPOINT", "DECODE_CALIBRATION")  # all a cell may differ in from its recorded run
NEW_KEYS = {"DECODE_HUBER_DELTA": 0.0, "DECODE_SW_WEIGHT": 0.0, "TRAIN_ROWS": 0, "DECODE_METRIC": "impute_score"}  # newer than the records
THREADS = "4"  # run_large_batch_queue.sh's, every recorded cell
ARMS = {"P": ("M450", "P600"), "E": ("SMALL", "BIG"), "Q": ("M450", "P600")}  # (first, second): second − first is the primary
RECORDED_ARM = {"M450": "M", "P600": "P600", "SMALL": "M", "BIG": "BIG"}  # large_batch.py's arm directories
STUDY = {"P": "e104", "E": "e116", "Q": "e109"}
VARIANTS = {"P": tuple(f"{b}_{r}nan" for b in ("pendigits", "letter") for r in (20, 40)),
            "E": tuple(f"{b}_{r}nan" for b in ("pendigits", "letter") for r in (40, 60)), "Q": ("pendigits_60nan",)}
SEEDS = {"P": {"gorgona8": (1357,), "medusa1": (2468, 3579)}, "E": {"gorgona8": (6161,), "medusa1": (7171, 8181)},
         "Q": {"gorgona8": (), "medusa1": (2121, 3232, 4343)}}  # large_batch.py's _use_e104, _use_e116, _use_e109
SMALL = {"LAYERS": 2, "DIM_FEED": 32, "ENCODER_FINAL_NORM": "none"}
BIG = {"LAYERS": 4, "DIM_FEED": 256, "ENCODER_FINAL_NORM": "layer"}
SMOKE_SEED, SMOKE_PIN = 9904, {"P": 2468, "E": 7171}  # the smoke's recorded files: block P s2468's, block E s7171's
Unit = tuple[str, str, int]  # block, variant, seed
if SMOKE:  # one unit per card
    QUEUES: dict[str, dict[int, list[Unit]]] = {
        "gorgona8": {}, "medusa1": {1: [("P", "pendigits_40nan", SMOKE_SEED)], 2: [("E", "pendigits_40nan", SMOKE_SEED)]}}
else:  # greedy on the recorded unit minutes (design section 8); block Q appended to medusa1's queues 1, 3 and 4
    QUEUES = {
        "medusa1": {
            1: [("E", "letter_60nan", 7171), ("P", "pendigits_20nan", 2468), ("E", "pendigits_40nan", 7171),
                ("E", "pendigits_60nan", 8181), ("Q", "pendigits_60nan", 2121)],
            2: [("P", "letter_20nan", 2468), ("E", "letter_40nan", 7171), ("E", "letter_40nan", 8181), ("P", "pendigits_40nan", 3579)],
            3: [("E", "letter_60nan", 8181), ("P", "letter_40nan", 3579), ("P", "pendigits_40nan", 2468),
                ("E", "pendigits_40nan", 8181), ("Q", "pendigits_60nan", 3232)],
            4: [("P", "letter_20nan", 3579), ("P", "letter_40nan", 2468), ("P", "pendigits_20nan", 3579),
                ("E", "pendigits_60nan", 7171), ("Q", "pendigits_60nan", 4343)]},
        "gorgona8": {
            1: [("E", "letter_60nan", 6161), ("E", "letter_40nan", 6161), ("E", "pendigits_60nan", 6161), ("P", "pendigits_40nan", 1357)],
            2: [("P", "letter_20nan", 1357), ("P", "letter_40nan", 1357), ("P", "pendigits_20nan", 1357), ("E", "pendigits_40nan", 6161)]}}
UNITS: dict[str, list[Unit]] = {machine: [u for q in sorted(qs) for u in qs[q]] for machine, qs in QUEUES.items()}


def block_of(seed: int) -> str:
    """The block a seed belongs to (the seeds are disjoint across blocks); not defined for the smoke's seed."""
    found = [b for b, machines in SEEDS.items() for seeds in machines.values() if seed in seeds]
    assert len(found) == 1, (seed, found)
    return found[0]


def cell_dir(arm: str, variant: str, seed: int) -> Path:
    return STATE / "results" / f"{variant}_s{seed}_{arm}"


def finished(arm: str, variant: str, seed: int) -> bool:
    """A run that died leaves no cross-validation summary."""
    return any((cell_dir(arm, variant, seed) / variant).glob("*/metrics/cv_summary.json"))


def recorded_runs(block: str, arm: str, variant: str, seed: int) -> list[Path]:
    """The recorded run directories of the cell on this disk (none for the other machine's cells)."""
    pinned = SMOKE_PIN[block] if SMOKE else seed
    cell = HOME / f"trident-2026-10-30-large-batch-{STUDY[block]}" / RECORDED_ARM[arm] / f"{variant}_s{pinned}"
    return [path.parents[1] for path in (cell / "results" / variant).glob("*/metrics/cv_summary.json")]


def recorded_run(block: str, arm: str, variant: str, seed: int) -> Path:
    found = recorded_runs(block, arm, variant, seed)
    assert len(found) == 1, (block, arm, variant, seed, len(found))
    return found[0]


def recorded(block: str, arm: str, variant: str, seed: int) -> dict[str, object]:
    out: dict[str, object] = json.loads((recorded_run(block, arm, variant, seed) / "hyperparameters.json").read_text())
    return out


def request(block: str, arm: str, variant: str, seed: int) -> Namespace:
    """The namespace a cell trains with: its recorded configuration as the override, and the recipe beside it."""
    out = cell_dir(arm, variant, seed)
    args = Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": arm, "block": block},
                     hyperparams_override=recorded(block, arm, variant, seed), **RECIPE)
    if SMOKE:
        args.decode_epochs = 5
    return args


def check_configuration(mine: Mapping[str, object], block: str, arm: str, variant: str, seed: int) -> None:
    """``mine`` is the recorded configuration of the cell but for the readout (and the smoke's five decode epochs);
    the recorded files predate the four ``NEW_KEYS``."""
    theirs = recorded(block, arm, variant, seed)
    skip = READOUT + (("EPOCHS_DECODE",) if SMOKE else ())
    assert (mine["DECODE_CHECKPOINT"], mine["DECODE_CALIBRATION"]) == ("loss", "none"), (arm, variant, seed)
    assert (theirs["DECODE_CHECKPOINT"], theirs["DECODE_CALIBRATION"]) == ("induced", "none" if variant.endswith("_20nan") else "gaps"), (arm, variant, seed)
    assert theirs["DECODE_PATIENCE"] == 0 and mine["DECODE_PATIENCE"] == 0, (arm, variant, seed)  # one trajectory whatever the checkpoint
    assert {key: mine[key] for key in theirs if key not in skip} == {key: value for key, value in theirs.items() if key not in skip}, (arm, variant, seed)
    assert {key: mine[key] for key in mine if key not in theirs} == NEW_KEYS, (arm, variant, seed)
    assert not SMOKE or mine["EPOCHS_DECODE"] == 5, (arm, variant, seed)


def pair_check(block: str, variant: str, first: Mapping[str, object], second: Mapping[str, object]) -> None:
    """The two arms of a pair as design section 4 states them (recorded files, or a new run's, which differ only in the readout)."""
    keys = {key for key in (*first, *second) if key not in READOUT and first.get(key) != second.get(key)}
    assert first["DECODE_PATIENCE"] == second["DECODE_PATIENCE"] == 0, (block, variant)
    if block in ("P", "Q"):
        assert keys == {"BATCH", "LR_PRE", "LR_DECODE", "EPOCHS_DECODE"}, (block, variant, keys)
        assert (first["BATCH"], first["EPOCHS_DECODE"], second["BATCH"], second["EPOCHS_DECODE"]) == (256, 450, 1024, 600), (block, variant)
        assert all(float(second[k]) == 4 * float(first[k]) for k in ("LR_PRE", "LR_DECODE")), (block, variant)  # type: ignore[arg-type]
        # the recorded encoder, the same in both arms: ADR 0018's at 20nan, the small one at 40 and 60nan
        assert {k: first[k] for k in SMALL} == (BIG if variant.endswith("_20nan") else SMALL), (block, variant)
    else:
        assert keys == set(SMALL), (block, variant, keys)
        assert ({k: first[k] for k in SMALL}, {k: second[k] for k in BIG}) == (SMALL, BIG), (block, variant)
        # E116's M configuration: P600 but at letter_60nan (256, LRs x1, 450)
        assert (first["BATCH"], first["EPOCHS_DECODE"]) == ((256, 450) if variant == "letter_60nan" else (1024, 600)), (block, variant)


def _guard_state() -> None:
    if os.environ.get("QUEUE_STATE") != str(STATE):  # c15_queue.sh writes progress.log and logs there
        sys.exit(f"QUEUE_STATE is {os.environ.get('QUEUE_STATE')!r}, not {STATE}")


def train(arm: str, variant: str, seed: int) -> None:
    import torch

    from train import main as train_main

    units = [u for u in UNITS[MACHINE] if (u[1], u[2]) == (variant, seed) and arm in ARMS[u[0]]]
    if len(units) != 1:  # a pair trains where its recorded run trained
        sys.exit(f"{arm} {variant} seed {seed} is not a unit of {MACHINE} (--units)")
    _guard_state()
    if os.environ.get("OMP_NUM_THREADS") != THREADS:  # c15_queue.sh exports OMP_NUM_THREADS from QUEUE_THREADS
        sys.exit(f"OMP_NUM_THREADS is {os.environ.get('OMP_NUM_THREADS')!r}, not {THREADS}: launch c15_queue.sh with QUEUE_THREADS={THREADS}")
    if not torch.cuda.is_available():  # a lost GPU would otherwise train the cell on the CPU, silently
        sys.exit("no CUDA device: the cell is not run")
    train_main(request(units[0][0], arm, variant, seed), return_metrics=True)
    print("CELL_DONE", arm, variant, seed, flush=True)


def todo(which: int, queues: int) -> None:
    _guard_state()
    if queues != len(QUEUES[MACHINE]) or which not in QUEUES[MACHINE]:
        sys.exit(f"{MACHINE} has queues 1 to {len(QUEUES[MACHINE])}, not {which} of {queues}")
    for block, variant, seed in QUEUES[MACHINE][which]:
        for arm in ARMS[block]:
            if not finished(arm, variant, seed):
                print(arm, variant, seed)


def _refusals() -> None:
    """``train``'s and ``todo``'s refusals, each asserted to exit with its own message; ``train.main`` is replaced by a
    function that raises, so no call here can train even if a guard were missing."""
    import torch

    import train as entry

    def forbidden(*_: object, **__: object) -> None:
        raise AssertionError("a refusal let train() reach train.main")

    def exits(text: str, call: object, *args: object) -> None:
        assert callable(call)
        try:
            call(*args)
        except SystemExit as raised:
            assert text in str(raised.code), (text, raised.code)
        else:
            raise AssertionError(f"no refusal: {text}")

    other = "medusa1" if MACHINE == "gorgona8" else "gorgona8"
    mine = UNITS[MACHINE][0]
    arm, variant, seed = ARMS[mine[0]][0], mine[1], mine[2]
    kept = (entry.main, {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "QUEUE_STATE")}, torch.cuda.is_available)
    entry.main = forbidden
    try:
        if UNITS[other]:
            exits("is not a unit of", train, ARMS[UNITS[other][0][0]][0], UNITS[other][0][1], UNITS[other][0][2])
        exits("is not a unit of", train, arm, variant, 1)  # no block has seed 1
        if not SMOKE:  # the smoke's two units share variant and seed, so there the other block's arm is a unit
            exits("is not a unit of", train, "BIG" if mine[0] != "E" else "P600", variant, seed)
        os.environ["QUEUE_STATE"] = str(STATE.parent / "not-e229")
        exits("QUEUE_STATE is", train, arm, variant, seed)
        exits("QUEUE_STATE is", todo, 1, len(QUEUES[MACHINE]))
        os.environ["QUEUE_STATE"] = str(STATE)
        for threads in (None, "2"):
            if threads is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = threads
            exits("OMP_NUM_THREADS is", train, arm, variant, seed)
        os.environ["OMP_NUM_THREADS"] = THREADS
        torch.cuda.is_available = lambda: False
        exits("no CUDA device", train, arm, variant, seed)
        for which, queues in ((0, len(QUEUES[MACHINE])), (len(QUEUES[MACHINE]) + 1, len(QUEUES[MACHINE])), (1, 3)):
            exits("has queues 1 to", todo, which, queues)
    finally:
        entry.main, torch.cuda.is_available = kept[0], kept[2]
        for key, value in kept[1].items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _large_batch_map() -> None:
    """Variants, seeds, machines and arms against ``large_batch.py``'s study switches, which trained the records."""
    from scripts.experiments import large_batch as lb

    for block, use in (("P", lb._use_e104), ("E", lb._use_e116), ("Q", lb._use_e109)):
        use()
        assert lb.STUDY == STUDY[block] and lb.VARIANTS == VARIANTS[block], block
        assert lb.SEEDS == {"gorgona8": SEEDS[block]["gorgona8"], "medusa": SEEDS[block]["medusa1"]}, block
        assert lb.ARMS == tuple(RECORDED_ARM[arm] for arm in ARMS[block]), block
        assert lb.STATE == HOME / f"trident-2026-10-30-large-batch-{STUDY[block]}", block
    assert lb.SMALL == SMALL and lb.CHANGES["BIG"] == BIG and lb.CHANGES["P600"] == {"BATCH": 1024, "LR_SCALE": 4, "EPOCHS_DECODE": 600}


def selftest() -> None:
    from src.training.config import complete_configuration, resolve_training_request

    units = [u for found in UNITS.values() for u in found]
    assert len(units) == len(set(units)), "a unit twice"
    if SMOKE:
        assert UNITS == {"gorgona8": [], "medusa1": [("P", "pendigits_40nan", SMOKE_SEED), ("E", "pendigits_40nan", SMOKE_SEED)]}
    else:
        assert (len(UNITS["medusa1"]), len(UNITS["gorgona8"])) == (19, 8) and [len(QUEUES["medusa1"][q]) for q in (1, 2, 3, 4)] == [5, 4, 5, 5]
        expected = {(b, v, s): m for b in ARMS for m, seeds in SEEDS[b].items() for s in seeds for v in VARIANTS[b]}
        assert {u: m for m, found in UNITS.items() for u in found} == expected, "units or their machine"
        assert all(block_of(s) == b for b, _, s in units)
        assert [u[0] for q in (1, 3, 4) for u in QUEUES["medusa1"][q][-1:]] == ["Q"] * 3  # block Q last on q1, q3, q4
    _large_batch_map()
    checked, structural = [], []
    for block, variant, seed in units:
        first, second = ARMS[block]
        if not recorded_runs(block, first, variant, seed):
            assert (block, variant, seed) not in UNITS[MACHINE], (block, variant, seed)
            if MACHINE == "medusa1":
                continue  # medusa1 holds no copy of gorgona8's records; gorgona8's selftest checks them
            # medusa1's records are not on gorgona8: their fold tables' copies are, under <record>/medusa
            for arm in (first, second):
                pinned = SMOKE_PIN[block] if SMOKE else seed
                copy = HOME / f"trident-2026-10-30-large-batch-{STUDY[block]}" / "medusa" / RECORDED_ARM[arm] / f"{variant}_s{pinned}"
                assert len(list(copy.rglob("raw_fold_metrics.csv"))) == 1, copy
            structural.append((block, variant, seed))
            continue
        pair_check(block, variant, recorded(block, first, variant, seed), recorded(block, second, variant, seed))
        for arm in (first, second):  # the namespace ``train`` passes: the recipe wins over the override and over ``auto``
            resolved = resolve_training_request(request(block, arm, variant, seed))
            values = resolved.hyperparameters
            assert (resolved.config_source, values.decode_checkpoint, values.decode_calibration) == ("override", "loss", "none"), (arm, variant)
            assert resolved.score_induced_checkpoint and resolved.score_calibrated and resolved.runtime.tracking_enabled, (arm, variant)
            check_configuration(complete_configuration(values, "imputation"), block, arm, variant, seed)
        checked.append((block, variant, seed))
    assert set(UNITS[MACHINE]) <= set(checked), "a unit of this machine without its recorded files"
    if UNITS[MACHINE]:
        _refusals()
    print(f"selftest passed{' (smoke)' if SMOKE else ''} on {MACHINE}: units {', '.join(f'{m} {len(u)}' for m, u in UNITS.items())} "
          f"({len(units) * 2} cells), each once in its machine's queues ({', '.join(f'{m} {len(q)}' for m, q in QUEUES.items())}); "
          f"blocks, seeds, machines and arms as large_batch.py's study switches; {len(checked)} units against their recorded files "
          f"(pair differences as design section 4; loss checkpoint and no calibration resolved, DECODE_PATIENCE 0, the recorded "
          f"configuration but for {', '.join(READOUT)}, and {', '.join(NEW_KEYS)} as today's defaults); {len(structural)} units of "
          f"the other machine structural only (their fold tables' copies here, one per arm), "
          f"{len(units) - len(checked) - len(structural)} skipped (no record or copy here); refusals of train and todo"
          + (" checked" if UNITS[MACHINE] else " skipped (no unit here)"))


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["train"] and len(argv) == 4:
        train(argv[1], argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        todo(int(argv[1]), int(argv[2]))
    elif argv == ["--units"]:
        for machine, qs in QUEUES.items():
            for q in sorted(qs):
                for block, variant, seed in qs[q]:
                    print(machine, q, block, variant, seed, "recorded by", STUDY[block].upper())
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
