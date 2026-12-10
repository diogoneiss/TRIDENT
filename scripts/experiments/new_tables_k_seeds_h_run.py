"""E221 (docs/tickets/imputation-protocol/108-new-tables-k-seeds-h.md; plan 2026-12-09-h-replication, step 2, item 2):
the twelve new OpenML tables at H on the two K seeds per table that E219 did not run, all on medusa1. Each cell reruns
the configuration of its recorded K run (E197, E198 or E200; decode patience 0) on its seed with H as the headline:
``e219.RECIPE`` keeps the epoch of the lowest validation loss with no calibration and logs K and KC beside on the same
trajectory. With E219's 48 cells (ticket 106) they make the 144 K cells of the three studies, measured at H.

    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/new_tables_k_seeds_h_run.py train default <variant> <seed>
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/new_tables_k_seeds_h_run.py --todo <queue> 8
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/new_tables_k_seeds_h_run.py --units
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/new_tables_k_seeds_h_run.py --selftest

96 cells: every new table at 20, 40, 60 and 80nan on the K seeds of its study but E219's (E197's tables 5080 and 9623,
E198's 3362 and 5477, E200's 6391 and 4586). All train on medusa1 (the user's decision of 2026-12-10), whatever machine
recorded the K run: 33 recorded on medusa1 (``RECORDED_ON_MEDUSA``), 63 on gorgona8, which are not second readouts.
``QUEUES`` deals them to four queues by expected medusa1 wall time, longest first to the least-loaded queue, then
moves ``churn_40nan`` at 4586 (recorded on medusa1) to the front of queue 2 for an early same-machine gate (ticket
108); since the amendment of 2026-12-10 each deal is split into two queues on its card (``QUEUES``, eight). ``train`` refuses any host but medusa1 (``hostname`` ``medusa``) and any thread count but two (launch through
``c15_queue.sh`` with ``QUEUE_RUNNER``, ``QUEUE_STATE`` and ``QUEUE_THREADS=2``). A cell is done when its
cross-validation summary is written, so relaunching resumes. ``--selftest`` restates the seeds and the recorded hosts
over the store, asserts the 96 units and their deal, and checks every unit whose recorded run is on this disk (all 96 on
gorgona8, 36 on medusa1): loss checkpoint and no calibration resolved, ``DECODE_PATIENCE`` 0, and the recorded
configuration but for the readout (and ``DECODE_HUBER_DELTA`` 0.0). Run from the checkout root.
"""

from __future__ import annotations

import os
import socket
import sqlite3
import sys
from argparse import Namespace
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

# E219's runner, frozen: its recipe, studies, seeds and recorded-run lookup. It needs QUEUE_STATE, and its STATE is ours.
from scripts.experiments import h_sentinel_run as e219  # noqa: E402

EXPERIMENT = "new-tables-k-seeds-h-2026-12-10"
ARM = e219.ARM  # "default"; cell directories <state>/results/<variant>_s<seed>_default as in E219
HOST = "medusa"  # socket.gethostname() on medusa1, and the store's host tag there
# per K study, its seeds in ticket order but E219's
SEEDS: dict[str, tuple[int, ...]] = {study: tuple(s for s in seeds if s != e219.SEED[study]) for study, (_, _, seeds) in e219.STUDIES.items()}
_E200 = [f"{t}_{level}nan" for t in e219.NEW_TABLES if e219.study_of(f"{t}_20nan") == "E200" for level in e219.LEVELS]
# the store's host tag ``medusa`` among the 96 recorded K runs; --selftest restates it. Seed 4586: all but texture at 40
# to 80nan; seed 6391: diabetes and wdbc at every level, splice at 20nan, steel-plates-fault at 20 to 60nan.
RECORDED_ON_MEDUSA = frozenset(
    {(v, 4586) for v in _E200 if v not in ("texture_40nan", "texture_60nan", "texture_80nan")}
    | {(f"{t}_{level}nan", 6391) for t in ("diabetes", "wdbc") for level in e219.LEVELS}
    | {("splice_20nan", 6391), ("steel-plates-fault_20nan", 6391), ("steel-plates-fault_40nan", 6391), ("steel-plates-fault_60nan", 6391)})
# expected medusa1 minutes, longest first to the least-loaded queue (405 each): a cell recorded on medusa1 by E219's
# medusa1 wall of its variant (cache hit); one recorded on gorgona8 by medusa1's K wall of its variant at 8126 or 7025
# (a miss there), and on E197's tables, which never ran on medusa1, by its own gorgona8 K wall times 0.644 (medusa1 over
# gorgona8 on E198's tables). Queues 1 and 3 on card 0, 2 and 4 on card 1. Queue 2 then starts with churn_40nan at 4586,
# recorded on medusa1 with numerical metrics, so the first-cells smoke gates one cell on its own machine early.
DEAL: dict[int, tuple[tuple[str, int], ...]] = {
    1: (("wall-robot-navigation_60nan", 9623), ("wall-robot-navigation_20nan", 5080), ("splice_80nan", 6391),
        ("texture_60nan", 6391), ("churn_60nan", 6391), ("churn_20nan", 6391), ("cmc_60nan", 5477),
        ("mfeat-zernike_20nan", 5477), ("tic-tac-toe_40nan", 9623), ("splice_20nan", 6391),
        ("tic-tac-toe_80nan", 5080), ("mfeat-zernike_60nan", 5477), ("churn_80nan", 4586), ("segment_40nan", 5477),
        ("splice_80nan", 4586), ("segment_60nan", 3362), ("climate-model-simulation-crashes_20nan", 5080),
        ("cmc_40nan", 3362), ("cmc_20nan", 3362), ("diabetes_20nan", 4586), ("steel-plates-fault_60nan", 4586),
        ("steel-plates-fault_40nan", 4586), ("diabetes_60nan", 4586), ("diabetes_40nan", 4586)),
    2: (("churn_40nan", 4586), ("wall-robot-navigation_60nan", 5080), ("wall-robot-navigation_40nan", 5080),
        ("texture_40nan", 4586), ("texture_40nan", 6391), ("texture_80nan", 4586), ("steel-plates-fault_80nan", 6391),
        ("mfeat-zernike_20nan", 3362), ("segment_80nan", 3362), ("tic-tac-toe_20nan", 5080),
        ("climate-model-simulation-crashes_80nan", 5080), ("climate-model-simulation-crashes_80nan", 9623),
        ("tic-tac-toe_40nan", 5080), ("segment_40nan", 3362), ("texture_20nan", 4586),
        ("churn_20nan", 4586), ("segment_60nan", 5477), ("cmc_40nan", 5477), ("cmc_20nan", 5477),
        ("diabetes_20nan", 6391), ("steel-plates-fault_20nan", 4586), ("steel-plates-fault_40nan", 6391),
        ("diabetes_60nan", 6391), ("diabetes_40nan", 6391)),
    3: (("wall-robot-navigation_80nan", 9623), ("splice_60nan", 6391), ("wall-robot-navigation_40nan", 9623),
        ("texture_60nan", 4586), ("texture_80nan", 6391), ("cmc_60nan", 3362), ("mfeat-zernike_40nan", 5477),
        ("cmc_80nan", 5477), ("climate-model-simulation-crashes_60nan", 9623), ("splice_20nan", 4586),
        ("climate-model-simulation-crashes_60nan", 5080), ("mfeat-zernike_60nan", 3362),
        ("mfeat-zernike_80nan", 5477), ("tic-tac-toe_60nan", 9623), ("segment_20nan", 3362), ("churn_60nan", 4586),
        ("climate-model-simulation-crashes_40nan", 9623), ("wdbc_60nan", 4586),
        ("climate-model-simulation-crashes_20nan", 9623), ("wdbc_20nan", 6391), ("steel-plates-fault_20nan", 6391),
        ("wdbc_40nan", 6391), ("wdbc_80nan", 6391), ("diabetes_80nan", 6391)),
    4: (("wall-robot-navigation_80nan", 5080), ("splice_40nan", 6391), ("wall-robot-navigation_20nan", 9623),
        ("texture_20nan", 6391), ("churn_80nan", 6391), ("churn_40nan", 6391), ("mfeat-zernike_40nan", 3362),
        ("cmc_80nan", 3362), ("segment_80nan", 5477), ("splice_40nan", 4586), ("tic-tac-toe_80nan", 9623),
        ("tic-tac-toe_20nan", 9623), ("mfeat-zernike_80nan", 3362), ("tic-tac-toe_60nan", 5080),
        ("splice_60nan", 4586), ("segment_20nan", 5477), ("climate-model-simulation-crashes_40nan", 5080),
        ("wdbc_60nan", 6391), ("wdbc_20nan", 4586), ("steel-plates-fault_80nan", 4586),
        ("steel-plates-fault_60nan", 6391), ("wdbc_40nan", 4586), ("wdbc_80nan", 4586), ("diabetes_80nan", 4586)),
}
# Amendment of 2026-12-10 (ticket 108): each of the four deals is split into two queues on its card, its even-placed
# cells in queue q and its odd-placed ones in queue q + 4, so each card runs four cells at once; done cells are skipped.
QUEUES: dict[int, tuple[tuple[str, int], ...]] = {q: DEAL[q][0::2] for q in DEAL} | {q + 4: DEAL[q][1::2] for q in DEAL}
# in the layout E219's report reads: every cell is medusa1's (on gorgona8, under <state>/medusa1/results)
UNITS: dict[str, list[tuple[str, int]]] = {"gorgona8": [], "medusa1": [unit for q in sorted(QUEUES) for unit in QUEUES[q]]}


def train(variant: str, seed: int) -> None:
    from train import main as train_main

    if socket.gethostname() != HOST:
        sys.exit(f"E221 trains on medusa1 only (hostname {HOST}), not on {socket.gethostname()}")
    if (variant, seed) not in UNITS["medusa1"]:
        sys.exit(f"{variant} seed {seed} is not a cell of E221")
    if os.environ.get("OMP_NUM_THREADS") != e219.THREADS:  # c15_queue.sh exports OMP_NUM_THREADS from QUEUE_THREADS
        sys.exit(f"E221 runs at {e219.THREADS} threads a cell: launch through c15_queue.sh with QUEUE_THREADS={e219.THREADS}")
    out = e219.cell_dir(variant, seed)
    args = Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": ARM}, **e219.RECIPE)
    train_main(args, return_metrics=True)
    print("CELL_DONE", ARM, variant, seed, flush=True)


def todo(which: int, queues: int) -> None:
    if socket.gethostname() != HOST or queues != len(QUEUES) or which not in QUEUES:
        sys.exit(f"E221 runs on medusa1 in queues 1 to {len(QUEUES)}, not {which} of {queues} on {socket.gethostname()}")
    for variant, seed in QUEUES[which]:
        if not e219.finished(variant, seed):
            print(ARM, variant, seed)


def recorded_hosts() -> dict[tuple[str, int], str]:
    """The store's host tag of every finished parent of the three K studies, by (variant, seed)."""
    store = sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)
    hosts: dict[tuple[str, int], str] = {}
    for _, tag, _ in e219.STUDIES.values():
        for variant, seed, host in store.execute(
                """select d.value, s.value, h.value from runs r
                   join tags x on x.run_uuid = r.run_uuid and x.key = 'experiment' and x.value = ?
                   join tags d on d.run_uuid = r.run_uuid and d.key = 'dataset'
                   join tags s on s.run_uuid = r.run_uuid and s.key = 'seed'
                   join tags p on p.run_uuid = r.run_uuid and p.key = 'run_role' and p.value = 'parent'
                   join tags m on m.run_uuid = r.run_uuid and m.key = 'is_mirror' and m.value = 'false'
                   join tags h on h.run_uuid = r.run_uuid and h.key = 'host'
                   where r.status = 'FINISHED' and r.lifecycle_stage = 'active'""", (tag,)):
            assert (str(variant), int(seed)) not in hosts, (variant, seed)
            hosts[(str(variant), int(seed))] = str(host)
    return hosts


def on_disk(variant: str, seed: int) -> bool:
    """Whether the cell's recorded K run is on this machine's disk (gorgona8 holds all; medusa1 36 of the 96)."""
    return any((e219.recorded_state(variant) / "results" / f"{variant}_s{seed}_K" / variant).glob("*/metrics/cv_summary.json"))


def selftest() -> None:
    from src.training.config import complete_configuration, load_hyperparameters

    units = UNITS["medusa1"]
    expected = {(f"{t}_{level}nan", s) for t in e219.NEW_TABLES for level in e219.LEVELS for s in SEEDS[e219.study_of(f"{t}_20nan")]}
    assert len(units) == len(set(units)) == 96 and set(units) == expected and [len(QUEUES[q]) for q in range(1, 9)] == [12] * 8
    assert SEEDS == {"E197": (5080, 9623), "E198": (3362, 5477), "E200": (6391, 4586)}
    assert QUEUES[2][0] == ("churn_40nan", 4586) in RECORDED_ON_MEDUSA, "the smoke's early same-machine cell"
    sentinels = {(v, s) for found in e219.UNITS.values() for v, s in found if e219.table_of(v) != "gas-drift"}
    every = {(f"{t}_{level}nan", s) for t in e219.NEW_TABLES for level in e219.LEVELS for s in e219.STUDIES[e219.study_of(f"{t}_20nan")][2]}
    assert len(sentinels) == 48 and not sentinels & set(units) and sentinels | set(units) == every and len(every) == 144
    assert e219.seed_rule() == e219.SEED, "E219's seed rule over the store's host tags"
    hosts = recorded_hosts()
    assert {unit for unit in units if hosts[unit] == "medusa"} == RECORDED_ON_MEDUSA and len(RECORDED_ON_MEDUSA) == 33
    assert {hosts[unit] for unit in units if unit not in RECORDED_ON_MEDUSA} == {"gorgona8"}
    checked = []
    for variant, seed in units:  # the recipe wins over ``auto``; nothing else moved since the recorded run
        if not on_disk(variant, seed):
            continue  # recorded on gorgona8 and not copied here; gorgona8's --selftest checks it
        resolved, _ = load_hyperparameters(Namespace(dataset_name=variant, task="imputation", **e219.RECIPE))
        assert (resolved.decode_checkpoint, resolved.decode_calibration) == ("loss", "none"), variant
        e219.check_configuration(complete_configuration(resolved, "imputation"), variant, seed)
        checked.append((variant, seed))
    if socket.gethostname() == HOST:  # the 33 and the three texture copies at 4586 (ticket 108)
        assert RECORDED_ON_MEDUSA <= set(checked) and len(checked) == 36, len(checked)
    else:
        assert len(checked) == 96, len(checked)
    print(f"selftest passed: 96 units on medusa1, 12 in each of 8 queues (four a card), queue 2 led by churn_40nan 4586 (recorded on "
          f"medusa1); seeds {SEEDS}, E219's {e219.SEED} by the store's "
          f"host tags; with E219's 48 the 144 K cells; recorded on medusa1 33 and on gorgona8 63 by the store's host tags; "
          f"{len(checked)} units' recorded configuration equal to today's but for {', '.join(e219.READOUT)} (and "
          f"DECODE_HUBER_DELTA 0.0, new since); loss checkpoint and no calibration resolved; DECODE_PATIENCE 0")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:2] == ["train", ARM] and len(argv) == 4:
        train(argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        todo(int(argv[1]), int(argv[2]))
    elif argv == ["--units"]:
        for q in sorted(QUEUES):
            for variant, seed in QUEUES[q]:
                print("medusa1", q, variant, seed, e219.study_of(variant), "recorded on", "medusa1" if (variant, seed) in RECORDED_ON_MEDUSA else "gorgona8")
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
