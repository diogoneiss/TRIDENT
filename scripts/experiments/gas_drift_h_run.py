"""E222 (docs/tickets/imputation-protocol/109-gas-drift-standing-h.md; plan 2026-12-09-h-replication, step 2, item 1):
``gas-drift`` at H on E190's seeds but 42, which E219 runs. Each cell reruns the configuration of its recorded K run
(decode patience 0) on its seed with H as the headline: ``e219.RECIPE`` keeps the epoch of the lowest validation loss
with no calibration and logs K and KC beside on the same trajectory. With E219's four seed-42 cells (ticket 106) they
make E190's twelve cells, measured at H.

    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/gas_drift_h_run.py train default <variant> <seed>
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/gas_drift_h_run.py --todo <queue> <queues>
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/gas_drift_h_run.py --units
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/gas_drift_h_run.py --selftest

8 cells: ``gas-drift`` at 20, 40, 60 and 80nan on seeds 7 and 13, each seed on the machine of its recorded K run and
its TabPFN file (``MACHINE_OF``; ADR 0035, split by seed, a pair on one machine): seed 13 on medusa1, whose recorded run
is E210's (``wide-table-tabpfn-2026-12-06``, host ``medusa``, 8 threads), seed 7 on gorgona8, whose recorded run is
E190's (``wide-table-standing-2026-11-25``, 2 threads), as seed 42's is. So every cell is a second readout. ``QUEUES``:
medusa1 ``--todo <q> 2``, one queue a card, each seed-13 cell on the card E210 ran it on; gorgona8 ``--todo <q> 4``,
one cell a queue, so its chain holds the rounds 20+40nan, then 60+80nan, as E219's did. ``train`` refuses any host but
its seed's and any thread count but ``THREADS`` of its machine (launch through ``c15_queue.sh`` with ``QUEUE_RUNNER``,
``QUEUE_STATE`` and ``QUEUE_THREADS``). A cell is done when its cross-validation summary is written, so relaunching
resumes. ``--selftest`` restates the recorded runs' hosts over the store and the host of every TabPFN sidecar on this
disk, asserts the 8 units, their placement and their deal (on medusa1 also against E210's ``progress.log``), and checks every unit whose recorded run is on this disk (all 12 with E219's seed-42 cells on gorgona8,
which holds E210's medusa1 copy; seed 13's 4 on medusa1): loss checkpoint and no calibration resolved,
``DECODE_PATIENCE`` 0, and the recorded configuration but for the readout (and ``DECODE_HUBER_DELTA`` 0.0). Run from
the checkout root.
"""

from __future__ import annotations

import json
import os
import re
import socket
import sqlite3
import sys
from argparse import Namespace
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

# E219's runner, frozen: its recipe, configuration check and cell layout. It needs QUEUE_STATE, and its STATE is ours.
from scripts.experiments import h_sentinel_run as e219  # noqa: E402
from scripts.experiments import wide_table_run as e190  # noqa: E402  (E190's seeds and variants; reads QUEUE_STATE only)

EXPERIMENT = "gas-drift-standing-h-2026-12-10"
ARM = e219.ARM  # "default"; cell directories <state>/results/<variant>_s<seed>_default as in E219
SEEDS = (7, 13)  # E190's seeds but E219's 42
# each seed where its recorded K run and its TabPFN file were made (the lead's placement under ADR 0035, ticket 109)
MACHINE_OF = {7: "gorgona8", 13: "medusa1"}
# per cell, the recorded runs' counts: E210's seed 13 at 8 on medusa1 (ticket 97); E190's seed 7 at 2, the count
# c15_queue.sh hard-coded until 75642aa (2026-11-27 00:28 GMT-3), after E190's last cell (the store records none)
THREADS = {"medusa1": "8", "gorgona8": "2"}
E190_TAG, E210_TAG = e190.EXPERIMENT, "wide-table-tabpfn-2026-12-06"
E190_STATE = e219.RECORDED_ROOT / e219.GAS[0]  # gorgona8 only
E210_STATE = e219.RECORDED_ROOT / "trident-2026-12-06-wide-tabpfn"  # medusa1's own; on gorgona8 its copy is under medusa1/
RECORDED_HOST = {42: "gorgona8", 7: "gorgona8", 13: "medusa"}  # the store's host tag of each seed's recorded K run
# medusa1: each seed-13 cell on the card E210 used (20 and 60nan card 0, 40 and 80nan card 1). gorgona8: one cell a
# queue, the chain running 1 and 2, then 3 and 4, two cells on its one card as E190's seed 7 and E219's rounds ran.
QUEUES: dict[str, dict[int, tuple[tuple[str, int], ...]]] = {
    "gorgona8": {q: ((f"gas-drift_{level}nan", 7),) for q, level in enumerate(e219.LEVELS, 1)},
    "medusa1": {1: (("gas-drift_20nan", 13), ("gas-drift_60nan", 13)), 2: (("gas-drift_40nan", 13), ("gas-drift_80nan", 13))},
}
# in the layout E219's report reads: on gorgona8 medusa1's cells sit under <state>/medusa1/results
UNITS: dict[str, list[tuple[str, int]]] = {m: [u for q in sorted(qs) for u in qs[q]] for m, qs in QUEUES.items()}


def recorded_run(variant: str, seed: int) -> Path:
    """The cell's recorded K run: E210's medusa1 run for seed 13, E190's run for 42 and 7; its one run directory."""
    if seed == 13:
        base = E210_STATE / "medusa1" if e219.MACHINE == "gorgona8" else E210_STATE
    else:
        base = E190_STATE
    found = [path.parents[1] for path in (base / "results" / f"{variant}_s{seed}_K" / variant).glob("*/metrics/cv_summary.json")]
    assert len(found) == 1, (variant, seed, len(found))
    return found[0]


# E219's check_configuration and report read ``recorded_run`` from its module when called; seed 42 resolves as before
e219.recorded_run = recorded_run


def on_disk(variant: str, seed: int) -> bool:
    """Whether the cell's recorded K run is on this machine's disk (gorgona8: all; medusa1: seed 13's)."""
    try:
        recorded_run(variant, seed)
    except AssertionError:
        return False
    return True


def train(variant: str, seed: int) -> None:
    from train import main as train_main

    machine = MACHINE_OF.get(seed)
    if machine is None or (variant, seed) not in UNITS[machine]:
        sys.exit(f"{variant} seed {seed} is not a cell of E222")
    if socket.gethostname() != e219.HOST[machine]:
        sys.exit(f"E222 trains seed {seed} on {machine} (hostname {e219.HOST[machine]}), not on {socket.gethostname()}")
    if os.environ.get("OMP_NUM_THREADS") != THREADS[machine]:  # c15_queue.sh exports OMP_NUM_THREADS from QUEUE_THREADS
        sys.exit(f"E222 runs at {THREADS[machine]} threads a cell on {machine}: launch through c15_queue.sh with QUEUE_THREADS={THREADS[machine]}")
    out = e219.cell_dir(variant, seed)
    args = Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": ARM}, **e219.RECIPE)
    train_main(args, return_metrics=True)
    print("CELL_DONE", ARM, variant, seed, flush=True)


def todo(which: int, queues: int) -> None:
    machine = e219.MACHINE
    mine = QUEUES[machine]
    if socket.gethostname() != e219.HOST[machine] or queues != len(mine) or which not in mine or not UNITS[machine]:
        sys.exit(f"E222 runs on {machine} in queues 1 to {len(mine)} only if it holds cells, not {which} of {queues} on {socket.gethostname()}")
    for variant, seed in mine[which]:
        if not e219.finished(variant, seed):
            print(ARM, variant, seed)


def e210_queues(log: Path) -> dict[int, tuple[tuple[str, int], ...]]:
    """E210's medusa1 deal from its ``progress.log``: each queue's seed-13 cells in the order they started."""
    ran: dict[int, tuple[tuple[str, int], ...]] = {}
    for line in log.read_text().splitlines():
        if found := re.search(r"queue (\d+): cell start K_(gas-drift_\d+nan)_s13$", line):
            ran[int(found[1])] = (*ran.get(int(found[1]), ()), (found[2], 13))
    return ran


def recorded_hosts() -> dict[tuple[str, int], str]:
    """The store's host tag of every finished non-mirror arm-K parent of E190 and E210, by (variant, seed)."""
    store = sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)
    hosts: dict[tuple[str, int], str] = {}
    for tag in (E190_TAG, E210_TAG):
        for variant, seed, host in store.execute(
                """select d.value, s.value, h.value from runs r
                   join tags x on x.run_uuid = r.run_uuid and x.key = 'experiment' and x.value = ?
                   join tags d on d.run_uuid = r.run_uuid and d.key = 'dataset'
                   join tags s on s.run_uuid = r.run_uuid and s.key = 'seed'
                   join tags a on a.run_uuid = r.run_uuid and a.key = 'arm' and a.value = 'K'
                   join tags p on p.run_uuid = r.run_uuid and p.key = 'run_role' and p.value = 'parent'
                   join tags m on m.run_uuid = r.run_uuid and m.key = 'is_mirror' and m.value = 'false'
                   join tags h on h.run_uuid = r.run_uuid and h.key = 'host'
                   where r.status = 'FINISHED' and r.lifecycle_stage = 'active'""", (tag,)):
            key = (str(variant), int(seed))
            if tag == E210_TAG or key[1] != 13:  # E190's seed 13 runs on gorgona8 are E210's reference only
                assert key not in hosts, key
                hosts[key] = str(host)
    return hosts


def selftest() -> None:
    from src.training.config import complete_configuration, load_hyperparameters

    units = [u for found in UNITS.values() for u in found]
    expected = {(v, s) for v in e190.VARIANTS for s in SEEDS}
    assert len(units) == len(set(units)) == 8 and set(units) == expected
    assert SEEDS == tuple(s for s in e190.SEEDS if s != e219.GAS[2]) and e190.VARIANTS == tuple(f"gas-drift_{lv}nan" for lv in e219.LEVELS)
    sentinels = [(v, s) for v, s in e219.UNITS["gorgona8"] if e219.table_of(v) == "gas-drift"]
    assert sorted(sentinels) == sorted((v, 42) for v in e190.VARIANTS) and len(set(sentinels) | expected) == 12
    # placement: each seed trains on the host of its recorded run (and of its TabPFN file, the report's tabpfn_dir)
    assert all(MACHINE_OF[s] == m for m, found in UNITS.items() for _, s in found) and {s: e219.HOST[MACHINE_OF[s]] for s in SEEDS} == {s: RECORDED_HOST[s] for s in SEEDS}
    assert QUEUES["gorgona8"] == {1: (("gas-drift_20nan", 7),), 2: (("gas-drift_40nan", 7),), 3: (("gas-drift_60nan", 7),), 4: (("gas-drift_80nan", 7),)}
    assert QUEUES["medusa1"] == {1: (("gas-drift_20nan", 13), ("gas-drift_60nan", 13)), 2: (("gas-drift_40nan", 13), ("gas-drift_80nan", 13))}
    if (E210_STATE / "progress.log").exists():  # medusa1 only (gorgona8's copy has none); queue q on card q-1 (ticket 97)
        assert e210_queues(E210_STATE / "progress.log") == QUEUES["medusa1"], e210_queues(E210_STATE / "progress.log")
    hosts = recorded_hosts()
    assert len(hosts) == 12 and all(hosts[(v, s)] == RECORDED_HOST[s] for v in e190.VARIANTS for s in e190.SEEDS), hosts
    # every TabPFN sidecar on this disk was fitted on its seed's recorded host (gorgona8: 12; medusa1: seed 13's 4)
    sidecars = [(s, path) for v in e190.VARIANTS for s in e190.SEEDS
                for path in (E210_STATE / "tabpfn" / f"{v}_s{s}.env.json", E210_STATE / "medusa1" / "tabpfn" / f"{v}_s{s}.env.json") if path.exists()]
    assert len(sidecars) == (12 if e219.MACHINE == "gorgona8" else 4), sidecars
    assert all(session["host"] == RECORDED_HOST[s] for s, path in sidecars for session in json.loads(path.read_text())), sidecars
    checked = []
    for variant, seed in sorted(set(units) | set(sentinels)):  # the recipe wins over ``auto``; nothing else moved since
        if not on_disk(variant, seed):
            continue  # recorded on gorgona8 and not on this disk; gorgona8's --selftest checks it
        resolved, _ = load_hyperparameters(Namespace(dataset_name=variant, task="imputation", **e219.RECIPE))
        assert (resolved.decode_checkpoint, resolved.decode_calibration) == ("loss", "none"), variant
        e219.check_configuration(complete_configuration(resolved, "imputation"), variant, seed)
        checked.append((variant, seed))
    assert len(checked) == (12 if e219.MACHINE == "gorgona8" else 4), len(checked)
    print(f"selftest passed: 8 units, seed 13's 4 on medusa1 in 2 queues (one a card, each cell on E210's card), seed 7's 4 on "
          f"gorgona8 one a queue (rounds 20+40nan, 60+80nan); with E219's 4 seed-42 cells E190's 12; recorded hosts by the "
          f"store's tags: seeds 42 and 7 gorgona8 (E190), seed 13 medusa (E210), each seed training there; "
          f"{len(sidecars)} TabPFN sidecars on this disk fitted on their seed's recorded host; "
          f"{'medusa1 deal equal to E210 progress.log; ' if (E210_STATE / 'progress.log').exists() else ''}"
          f"{len(checked)} units' recorded configuration equal to today's but for {', '.join(e219.READOUT)} "
          f"(and DECODE_HUBER_DELTA 0.0, new since); loss checkpoint and no calibration resolved; DECODE_PATIENCE 0")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:2] == ["train", ARM] and len(argv) == 4:
        train(argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        todo(int(argv[1]), int(argv[2]))
    elif argv == ["--units"]:
        for machine, qs in QUEUES.items():
            for q in sorted(qs):
                for variant, seed in qs[q]:
                    print(machine, q, variant, seed, "recorded on", RECORDED_HOST[seed], "by", E210_TAG if seed == 13 else E190_TAG)
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
