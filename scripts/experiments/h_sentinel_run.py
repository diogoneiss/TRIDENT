"""E219 (docs/tickets/imputation-protocol/106-h-sentinels.md; plan 2026-12-09-h-replication, step 1d): sentinels for
step 0a's estimator of H on tables its pool never saw. Each cell reruns a recorded K run (decode patience 0) on its
seed and machine with H as the headline: ``RECIPE`` keeps the epoch of the lowest validation loss with no calibration
and logs K and KC beside on the same trajectory.

    uv run --python 3.11 python -B scripts/experiments/h_sentinel_run.py train default <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/h_sentinel_run.py --todo <queue> <queues>
    uv run --python 3.11 python -B scripts/experiments/h_sentinel_run.py --units
    uv run --python 3.11 python -B scripts/experiments/h_sentinel_run.py --selftest

52 cells: the twelve new OpenML tables at 20, 40, 60 and 80nan, each on one seed of its K study (E197's three tables
at 6237 on gorgona8, E198's at 8126 and E200's at 7025 on medusa1), and ``gas-drift`` seed 42 at the four levels on
gorgona8 (E190's cells). ``QUEUES`` deals each machine's cells by the recorded wall times, longest first: gorgona8 runs
``--todo <q> 8`` (queues 1 to 4 the new tables, 5 to 8 one ``gas-drift`` cell each, so the chain can hold the rounds
20+40nan, then 60+80nan), medusa1 ``--todo <q> 4``. ``train`` refuses a
cell that is not this machine's and any thread count but two (launch through ``c15_queue.sh`` with ``QUEUE_RUNNER``,
``QUEUE_STATE`` and ``QUEUE_THREADS=2``). A cell is done when its cross-validation summary is written, so relaunching
resumes. The recorded runs are read under ``RECORDED_ROOT`` (``/scratch2/diogoneiss`` on gorgona8, which also holds
copies of medusa1's two K states; ``/scratch/diogoneiss`` on medusa1). ``--selftest`` restates the seed rule over the
store's ``host`` tags, asserts the 52 units and their deal, and checks every unit whose recorded run is on this disk:
loss checkpoint and no calibration resolved, ``DECODE_PATIENCE`` 0, and the recorded configuration but for the readout
(and ``DECODE_HUBER_DELTA`` 0.0, new since). Run from the checkout root.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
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
EXPERIMENT = "h-sentinels-2026-12-10"
# without ``decode_calibration none`` the default ``auto`` calibrates on the gaps' truth from 30% missing up
RECIPE = {"decode_checkpoint": "loss", "decode_calibration": "none", "score_induced_checkpoint": True, "score_calibrated": True}
READOUT = ("DECODE_CHECKPOINT", "DECODE_CALIBRATION")  # all a cell may differ in from its recorded run
ARM = "default"
THREADS = "2"  # per cell, fixed in ticket 106; E190's count, E197 to E200's unrecorded
MACHINE = "gorgona8" if socket.gethostname() == "gorgona8" else "medusa1"
HOST = {"gorgona8": "gorgona8", "medusa1": "medusa"}  # the store's ``host`` tag is socket.gethostname()
RECORDED_ROOT = Path("/scratch2/diogoneiss" if MACHINE == "gorgona8" else "/scratch/diogoneiss")
LEVELS = (20, 40, 60, 80)
_STRATA = json.loads((ROOT / "datasets" / "new_tables.json").read_text())["strata"]
NEW_TABLES: tuple[str, ...] = tuple(table["name"] for stratum in "SMC" for table in _STRATA[stratum])
# the K studies (new_tables_run.py): state directory, tag, seeds in ticket order; a table's study is its position in
# its stratum (0: E197, 1: E198, from 2: E200)
STUDIES = {"E197": ("trident-2026-11-30-new-tables", "new-tables-2026-11-30", (6237, 5080, 9623)),
           "E198": ("trident-2026-12-01-new-tables-2", "new-tables-2-2026-12-01", (3362, 5477, 8126)),
           "E200": ("trident-2026-12-01-new-tables-3", "new-tables-3-2026-12-01", (6391, 4586, 7025))}
GAS = ("trident-2026-11-25-wide-standing", "wide-table-standing-2026-11-25", 42)  # E190's state, tag and the plan's seed
# the written rule (ticket 106): the seed all of whose cells in the K study carry host ``medusa``; E197 has none, so
# ticket 86's first seed, on gorgona8 where E197 ran. ``--selftest`` restates it over the store.
SEED = {"E197": 6237, "E198": 8126, "E200": 7025}
MACHINE_OF = {"E197": "gorgona8", "E198": "medusa1", "E200": "medusa1", "GAS": "gorgona8"}
# by recorded progress.log walls (cache misses), longest first to the least-loaded queue; gorgona8's 5 to 8 are gas-drift,
# one cell each, so the chain runs them in two rounds (5 and 6, then 7 and 8)
QUEUES: dict[str, dict[int, tuple[str, ...]]] = {
    "gorgona8": {
        1: ("wall-robot-navigation_60nan", "climate-model-simulation-crashes_60nan", "climate-model-simulation-crashes_20nan"),
        2: ("wall-robot-navigation_80nan", "tic-tac-toe_40nan", "climate-model-simulation-crashes_40nan"),
        3: ("wall-robot-navigation_40nan", "climate-model-simulation-crashes_80nan", "tic-tac-toe_60nan"),
        4: ("wall-robot-navigation_20nan", "tic-tac-toe_20nan", "tic-tac-toe_80nan"),
        5: ("gas-drift_20nan",), 6: ("gas-drift_40nan",), 7: ("gas-drift_60nan",), 8: ("gas-drift_80nan",)},
    "medusa1": {
        1: ("splice_40nan", "texture_80nan", "churn_40nan", "wdbc_80nan", "segment_80nan", "steel-plates-fault_20nan",
            "wdbc_20nan", "diabetes_80nan", "cmc_20nan"),
        2: ("splice_20nan", "texture_20nan", "churn_80nan", "cmc_60nan", "mfeat-zernike_20nan", "wdbc_60nan",
            "diabetes_40nan", "segment_40nan", "diabetes_20nan"),
        3: ("splice_60nan", "texture_60nan", "churn_20nan", "steel-plates-fault_60nan", "cmc_80nan", "wdbc_40nan",
            "mfeat-zernike_80nan", "segment_20nan", "cmc_40nan"),
        4: ("splice_80nan", "texture_40nan", "churn_60nan", "steel-plates-fault_80nan", "mfeat-zernike_40nan",
            "mfeat-zernike_60nan", "steel-plates-fault_40nan", "diabetes_60nan", "segment_60nan")},
}


def table_of(variant: str) -> str:
    return variant.rsplit("_", 1)[0]


def level_of(variant: str) -> int:
    return int(variant.rsplit("_", 1)[1][:-3])


def study_of(variant: str) -> str:
    table = table_of(variant)
    if table == "gas-drift":
        return "GAS"
    position = next(k for stratum in "SMC" for k, entry in enumerate(_STRATA[stratum]) if entry["name"] == table)
    return ("E197", "E198", "E200")[min(position, 2)]


def seed_of(variant: str) -> int:
    study = study_of(variant)
    return GAS[2] if study == "GAS" else SEED[study]


UNITS: dict[str, list[tuple[str, int]]] = {machine: [(v, seed_of(v)) for q in sorted(qs) for v in qs[q]] for machine, qs in QUEUES.items()}


def cell_dir(variant: str, seed: int) -> Path:
    return STATE / "results" / f"{variant}_s{seed}_{ARM}"


def finished(variant: str, seed: int) -> list[Path]:
    """The cell's run directories that reached the cross-validation summary; a run that died leaves none."""
    return [path.parents[1] for path in (cell_dir(variant, seed) / variant).glob("*/metrics/cv_summary.json")]


def recorded_state(variant: str) -> Path:
    study = study_of(variant)
    return RECORDED_ROOT / (GAS[0] if study == "GAS" else STUDIES[study][0])


def recorded_run(variant: str, seed: int) -> Path:
    """The recorded K run of the cell (E190, E197, E198 or E200): its one run directory."""
    found = [path.parents[1] for path in (recorded_state(variant) / "results" / f"{variant}_s{seed}_K" / variant).glob("*/metrics/cv_summary.json")]
    assert len(found) == 1, (variant, seed, len(found))
    return found[0]


def check_configuration(mine: Mapping[str, object], variant: str, seed: int) -> None:
    """``mine`` is the recorded configuration of the cell but for the readout; the recorded files predate the Huber flag."""
    theirs = json.loads((recorded_run(variant, seed) / "hyperparameters.json").read_text())
    assert (mine["DECODE_CHECKPOINT"], mine["DECODE_CALIBRATION"]) == ("loss", "none"), (variant, seed)
    assert (theirs["DECODE_CHECKPOINT"], theirs["DECODE_CALIBRATION"]) == ("induced", "none" if level_of(variant) == 20 else "gaps"), (variant, seed)
    assert theirs["DECODE_PATIENCE"] == 0 and mine["DECODE_PATIENCE"] == 0, (variant, seed)  # one trajectory whatever the checkpoint
    assert {key: mine[key] for key in theirs if key not in READOUT} == {key: value for key, value in theirs.items() if key not in READOUT}, (variant, seed)
    assert {key: mine[key] for key in mine if key not in theirs} == {"DECODE_HUBER_DELTA": 0.0}, (variant, seed)


def train(variant: str, seed: int) -> None:
    from train import main as train_main

    if (variant, seed) not in UNITS[MACHINE]:
        sys.exit(f"{variant} seed {seed} is not a cell of {MACHINE}: each cell trains where its recorded run trained")
    if os.environ.get("OMP_NUM_THREADS") != THREADS:  # c15_queue.sh exports OMP_NUM_THREADS from QUEUE_THREADS
        sys.exit(f"E219 runs at {THREADS} threads a cell: launch through c15_queue.sh with QUEUE_THREADS={THREADS}")
    out = cell_dir(variant, seed)
    args = Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": ARM}, **RECIPE)
    train_main(args, return_metrics=True)
    print("CELL_DONE", ARM, variant, seed, flush=True)


def todo(which: int, queues: int) -> None:
    if queues != len(QUEUES[MACHINE]) or which not in QUEUES[MACHINE]:
        sys.exit(f"{MACHINE} has queues 1 to {len(QUEUES[MACHINE])}, not {which} of {queues}")
    for variant in QUEUES[MACHINE][which]:
        if not finished(variant, seed_of(variant)):
            print(ARM, variant, seed_of(variant))


def seed_rule() -> dict[str, int]:
    """The written rule over the store: per K study, the seed all of whose finished parents carry host ``medusa``;
    with none, ticket 86's first seed, every cell of which must be on gorgona8."""
    store = sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)
    rule = {}
    for study, (_, tag, seeds) in STUDIES.items():
        hosts: dict[int, list[str]] = {}
        for seed, host in store.execute(
                """select s.value, h.value from runs r
                   join tags x on x.run_uuid = r.run_uuid and x.key = 'experiment' and x.value = ?
                   join tags s on s.run_uuid = r.run_uuid and s.key = 'seed'
                   join tags p on p.run_uuid = r.run_uuid and p.key = 'run_role' and p.value = 'parent'
                   join tags m on m.run_uuid = r.run_uuid and m.key = 'is_mirror' and m.value = 'false'
                   join tags h on h.run_uuid = r.run_uuid and h.key = 'host'
                   where r.status = 'FINISHED' and r.lifecycle_stage = 'active'""", (tag,)):
            hosts.setdefault(int(seed), []).append(str(host))
        tables = sum(study_of(f"{t}_20nan") == study for t in NEW_TABLES)
        assert set(hosts) == set(seeds) and all(len(found) == 4 * tables for found in hosts.values()), study
        medusa = [seed for seed in seeds if set(hosts[seed]) == {"medusa"}]
        assert len(medusa) <= 1, (study, medusa)
        rule[study] = medusa[0] if medusa else seeds[0]
        assert medusa or set(hosts[seeds[0]]) == {"gorgona8"}, study
    return rule


def selftest() -> None:
    from src.training.config import complete_configuration, load_hyperparameters

    units = [unit for found in UNITS.values() for unit in found]
    expected = {f"{t}_{level}nan" for t in (*NEW_TABLES, "gas-drift") for level in LEVELS}
    assert len(units) == len(set(units)) == 52 and {v for v, _ in units} == expected and len(NEW_TABLES) == 12
    assert (len(UNITS["gorgona8"]), len(UNITS["medusa1"])) == (16, 36)
    assert all(MACHINE_OF[study_of(v)] == machine for machine, found in UNITS.items() for v, _ in found)
    assert {study_of(f"{t}_20nan") for t in NEW_TABLES} == {"E197", "E198", "E200"}
    assert [QUEUES["gorgona8"][q] for q in (5, 6, 7, 8)] == [(f"gas-drift_{level}nan",) for level in LEVELS]  # the chain's two rounds
    assert seed_rule() == SEED, "the seed rule over the store's host tags"
    checked = []
    for variant, seed in units:  # the recipe wins over ``auto``; nothing else moved since the recorded run
        if not recorded_state(variant).exists():
            continue  # the other machine's recorded run, absent from this disk; that machine checks it
        resolved, _ = load_hyperparameters(Namespace(dataset_name=variant, task="imputation", **RECIPE))
        assert (resolved.decode_checkpoint, resolved.decode_calibration) == ("loss", "none"), variant
        check_configuration(complete_configuration(resolved, "imputation"), variant, seed)
        checked.append((variant, seed))
    assert set(UNITS[MACHINE]) <= set(checked) and (MACHINE != "gorgona8" or len(checked) == 52), len(checked)
    checked_count = len(checked)
    print(f"selftest passed: 52 units ({', '.join(f'{m} {len(found)}' for m, found in UNITS.items())}), each once in its machine's queues; "
          f"seeds by the store's host tags {SEED}; {checked_count} units' recorded configuration equal to today's but for "
          f"{', '.join(READOUT)} (and DECODE_HUBER_DELTA 0.0, new since); loss checkpoint and no calibration resolved; DECODE_PATIENCE 0")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:2] == ["train", ARM] and len(argv) == 4:
        train(argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        todo(int(argv[1]), int(argv[2]))
    elif argv == ["--units"]:
        for machine, qs in QUEUES.items():
            for q in sorted(qs):
                for variant in qs[q]:
                    print(machine, q, variant, seed_of(variant), study_of(variant))
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
