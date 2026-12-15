"""E223 (docs/tickets/imputation-protocol/110-sliced-loss-h.md; plan 2026-12-09-h-replication, step 2, the sliced loss
term): E184's sliced Wasserstein decode-loss term (``--decode_sw_weight 0.8``) read at H, the deployable readout, on
the 26 MCAR variants of E184 and E185, seeds 101/202/303, both arms trained fresh on medusa1 (the user's decision of
2026-12-11, "medusa1 agora, os dois braços"). ``CTRL``: ``e219.RECIPE`` (the epoch of the lowest validation loss, no
calibration, K and KC logged beside on the same trajectory) at today's default ``DECODE_SW_WEIGHT`` 0. ``LH``: the same
plus the term. 156 cells; a unit is (variant, seed) with both arms, CTRL then LH, in one queue (ADR 0035: a pair stays
on one machine, here on one card).

    uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_run.py train <CTRL|LH> <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_run.py --todo <queue> 8
    uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_run.py --units
    uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_run.py --selftest

Eight queues on medusa1, four a card (1, 3, 5 and 7 on card 0; 2, 4, 6 and 8 on card 1, as E221's amendment ran), 2
threads a cell (16 of its 32 physical cores; the count of E174, E184, E185 and E221, whose medusa1 walls the schedule
rests on). That bounds the trainer only: lightgbm and missForest fit with ``n_jobs=8`` (``THREADS`` in
``src/training/lightgbm_baseline.py`` and ``missforest.py``), outside ``OMP_NUM_THREADS``, and the baseline cache key
holds the hostname, so a CTRL cell whose folds medusa1 never fitted fits them (up to 64 threads with eight queues at
once) and its LH cell then reads CTRL's entries. ``--todo`` deals the 78 units longest first by their expected medusa1 wall (``expected``: the recorded L
wall, scaled) to the least-loaded queue and prints each unit's CTRL cell, then its LH cell. ``train`` refuses any host
but medusa1 (``hostname`` ``medusa``), any thread count but 2 and a machine with no CUDA device (launch through
``c15_queue.sh`` with ``QUEUE_RUNNER``, ``QUEUE_STATE`` and ``QUEUE_THREADS=2``). A cell is done when its
cross-validation summary is written, so relaunching resumes. Cells live under ``<state>/results/<variant>_s<seed>_<arm>``
on medusa1 and under ``<state>/medusa1/results`` in gorgona8's copy. ``--selftest`` asserts the 78 units, the deal,
the refusals (``refuse``, with the hostname stubbed; no cell is trained), the variant sets against E184's and E174's
runners, today's resolved LH configuration equal to CTRL's but for ``DECODE_SW_WEIGHT`` (resolved from ``arguments``,
the Namespace ``train`` hands ``train.main``), and, where the recorded runs
are on this disk (gorgona8: all 78; medusa1: none), CTRL's against its E184/E185 K run's and E174's H run's, and LH's
against its L run's, but for the readout (and ``DECODE_HUBER_DELTA`` 0.0, new since). Run from the checkout root.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from argparse import Namespace
from collections.abc import Callable, Mapping
from pathlib import Path
from unittest import mock

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))
HOST = "medusa"  # socket.gethostname() on medusa1, and the store's host tag there
STATE = Path(os.environ.get("QUEUE_STATE") or ("/scratch/diogoneiss" if socket.gethostname() == HOST else "/scratch2/diogoneiss")
             + "/trident-2026-12-11-sliced-loss-h")
os.environ["QUEUE_STATE"] = str(STATE)  # E219's runner reads it at import

# E219's runner, frozen: its recipe, readout keys and configuration check
from scripts.experiments import h_sentinel_run as e219  # noqa: E402

EXPERIMENT = "sliced-loss-h-2026-12-11"
WEIGHTS = {"CTRL": 0.0, "LH": 0.8}  # LH: E184's weight (sliced_loss_run.WEIGHT, fixed by its smoke of 2026-11-19); E185 kept it
ARMS = tuple(WEIGHTS)  # a unit's order in its queue
RECORDED_ARM = {"CTRL": "K", "LH": "L"}  # the E184/E185 run each arm's configuration is checked against
THREADS = "2"
QUEUES = 8
# E184's 18 variants (sliced_loss_run.VARIANTS) and E185's 8 (sliced_loss_large_run.VARIANTS), restated: importing the
# latter repoints the former's module globals
E184_VARIANTS: tuple[str, ...] = (
    "kc2_20nan", "kc2_40nan", "kc2_80nan", "vehicle_20nan", "vehicle_40nan", "vehicle_80nan",
    "biodeg_20nan", "biodeg_40nan", "biodeg_80nan", "credit-g_20nan", "credit-g_40nan", "credit-g_60nan",
    "credit-g_80nan", "kr-vs-kp_20nan", "kr-vs-kp_40nan", "kr-vs-kp_60nan", "kr-vs-kp_80nan", "spambase_20nan",
)
E185_VARIANTS: tuple[str, ...] = (
    "pendigits_20nan", "pendigits_40nan", "pendigits_60nan", "pendigits_80nan",
    "electricity_20nan", "electricity_40nan", "electricity_80nan", "letter_20nan",
)
VARIANTS = E184_VARIANTS + E185_VARIANTS
SEEDS: tuple[int, ...] = (101, 202, 303)
UNITS: list[tuple[str, int]] = [(v, s) for v in VARIANTS for s in SEEDS]
# the recorded runs, read for configuration checks only (gorgona8's /scratch): E184's and E185's states and tags (cells
# <state>/results/<variant>_s<seed>_<arm>), E174's H runs (cells <state>/results/<variant>_s<seed>)
E184 = (Path("/scratch/diogoneiss/trident-2026-11-19-sliced-loss"), "sliced-loss-2026-11-19")
E185 = (Path("/scratch/diogoneiss/trident-2026-11-20-sliced-loss-large"), "sliced-loss-large-2026-11-20")
E174 = (Path("/scratch/diogoneiss/trident-2026-11-10-hybrid-thesis-seeds"), "hybrid-thesis-seeds-2026-11-10")
# mean wall of the three recorded L cells on gorgona8 in E184's and E185's progress.log (minutes; baseline cache hits)
MINUTES = {"kc2_20nan": 6, "kc2_40nan": 6, "kc2_80nan": 6, "vehicle_20nan": 6, "vehicle_40nan": 6, "vehicle_80nan": 7,
           "biodeg_20nan": 7, "biodeg_40nan": 8, "biodeg_80nan": 8, "credit-g_20nan": 7, "credit-g_40nan": 7,
           "credit-g_60nan": 7, "credit-g_80nan": 7, "kr-vs-kp_20nan": 15, "kr-vs-kp_40nan": 13, "kr-vs-kp_60nan": 14,
           "kr-vs-kp_80nan": 15, "spambase_20nan": 19, "pendigits_20nan": 52, "pendigits_40nan": 53, "pendigits_60nan": 47,
           "pendigits_80nan": 48, "electricity_20nan": 136, "electricity_40nan": 128, "electricity_80nan": 93, "letter_20nan": 44}
# medusa1 (8 queues, four a card, 2 threads) over gorgona8, the mean per-variant ratio of E221's walls to E219's on E197's
# twelve variants (progress.log): 0.50 on wall-robot-navigation (gorgona8 30 min a cell), 1.72 on the eight smaller
# ones (6 to 8 min; medusa1's were baseline cache misses). A variant whose recorded L wall is 30 min or more takes 0.5.
SCALE = {"gpu": 0.5, "small": 1.72}


def expected(variant: str) -> float:
    """Expected medusa1 minutes of one unit, both arms."""
    return len(ARMS) * MINUTES[variant] * SCALE["gpu" if MINUTES[variant] >= 30 else "small"]


def block_of(variant: str) -> tuple[Path, str]:
    return E184 if variant in E184_VARIANTS else E185


def one_run(root: Path) -> Path:
    """The one finished run directory under a cell's result directory."""
    found = [path.parents[1] for path in root.glob("*/metrics/cv_summary.json")]
    assert len(found) == 1, f"{root}: {len(found)} finished runs"
    return found[0]


def recorded_run(variant: str, seed: int, arm: str) -> Path:
    """E184's or E185's recorded run of the cell (``K``, the default; ``L``, the term), both at the default checkpoint."""
    return one_run(block_of(variant)[0] / "results" / f"{variant}_s{seed}_{arm}" / variant)


def control_run(variant: str, seed: int) -> Path:
    """E174's H run of the cell (published, beside; never paired with this study's cells)."""
    return one_run(E174[0] / "results" / f"{variant}_s{seed}" / variant)


def results() -> Path:
    """This study's cells: medusa1's own, or its copy under gorgona8's state."""
    return STATE / "results" if socket.gethostname() == HOST else STATE / "medusa1" / "results"


def cell_dir(arm: str, variant: str, seed: int) -> Path:
    return results() / f"{variant}_s{seed}_{arm}"


def finished(arm: str, variant: str, seed: int) -> list[Path]:
    """The cell's run directories that reached the cross-validation summary; a run that died leaves none."""
    return [path.parents[1] for path in (cell_dir(arm, variant, seed) / variant).glob("*/metrics/cv_summary.json")]


def check_configuration(mine: Mapping[str, object], arm: str, variant: str, seed: int) -> None:
    """A cell's configuration against its recorded E184/E185 run (CTRL: K; LH: L) by E219's check, and CTRL's also
    against E174's H run, which predates ``DECODE_SW_WEIGHT`` and ``TRAIN_ROWS`` and holds H's readout already."""
    assert mine["DECODE_SW_WEIGHT"] == WEIGHTS[arm], (arm, variant, seed)
    def recorded(variant: str, seed: int) -> Path:
        return recorded_run(variant, seed, RECORDED_ARM[arm])

    e219.recorded_run = recorded
    e219.check_configuration(mine, variant, seed)
    if arm == "CTRL":
        theirs = json.loads((control_run(variant, seed) / "hyperparameters.json").read_text())
        assert {key: mine[key] for key in theirs} == theirs, (variant, seed)
        assert {key: mine[key] for key in mine if key not in theirs} == {"DECODE_HUBER_DELTA": 0.0, "DECODE_SW_WEIGHT": 0.0, "TRAIN_ROWS": 0}, (variant, seed)


def recorded_here() -> bool:
    return E184[0].exists() and E185[0].exists() and (E174[0] / "results").exists() and any((E174[0] / "results").iterdir())


def deal() -> dict[int, list[tuple[str, int]]]:
    """Longest first by expected medusa1 minutes, each unit to the least-loaded queue."""
    loads = [0.0] * QUEUES
    queues: dict[int, list[tuple[str, int]]] = {q: [] for q in range(1, QUEUES + 1)}
    for variant, seed in sorted(UNITS, key=lambda u: (-expected(u[0]), u[0], u[1])):
        target = loads.index(min(loads))
        loads[target] += expected(variant)
        queues[target + 1].append((variant, seed))
    return queues


def refuse(arm: str, variant: str, seed: int) -> None:
    """``train``'s refusals before anything is imported or trained: the cell, the host, the threads."""
    if arm not in WEIGHTS or (variant, seed) not in UNITS:
        sys.exit(f"{arm} {variant} seed {seed} is not a cell of E223")
    if socket.gethostname() != HOST:
        sys.exit(f"E223 trains on medusa1 only (hostname {HOST}; the user's decision of 2026-12-11), not on {socket.gethostname()}")
    if os.environ.get("OMP_NUM_THREADS") != THREADS:  # c15_queue.sh exports OMP_NUM_THREADS from QUEUE_THREADS
        sys.exit(f"E223 runs at {THREADS} threads a cell: launch through c15_queue.sh with QUEUE_THREADS={THREADS}")


def train(arm: str, variant: str, seed: int) -> None:
    refuse(arm, variant, seed)
    import torch

    from train import main as train_main

    if not torch.cuda.is_available():  # a lost GPU would otherwise train the cell on the CPU, silently
        sys.exit("no CUDA device: the cell is not run")
    train_main(arguments(arm, variant, seed), return_metrics=True)
    print("CELL_DONE", arm, variant, seed, flush=True)


def todo(which: int, queues: int) -> list[str]:
    if socket.gethostname() != HOST or queues != QUEUES or which not in range(1, QUEUES + 1):
        sys.exit(f"E223 runs on medusa1 in queues 1 to {QUEUES}, not {which} of {queues} on {socket.gethostname()}")
    return [f"{arm} {variant} {seed}" for variant, seed in deal()[which] for arm in ARMS if not finished(arm, variant, seed)]


def arguments(arm: str, variant: str, seed: int) -> Namespace:
    """The Namespace ``train`` passes to ``train.main``; ``resolved`` and the selftest resolve this same one."""
    out = cell_dir(arm, variant, seed)
    return Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": arm}, decode_sw_weight=WEIGHTS[arm], **e219.RECIPE)


def resolved(arm: str, variant: str, seed: int) -> dict[str, object]:
    """The configuration ``train.main`` resolves for the cell (``resolve_training_request`` calls ``load_hyperparameters``)."""
    from src.training.config import complete_configuration, load_hyperparameters

    found, _ = load_hyperparameters(arguments(arm, variant, seed))
    assert (found.decode_checkpoint, found.decode_calibration) == ("loss", "none"), (arm, variant)
    return dict(complete_configuration(found, "imputation"))


def selftest() -> None:
    import tempfile

    from scripts.experiments import hybrid_fresh_seeds as e174
    from scripts.experiments import sliced_loss_run as e184

    global STATE
    assert len(UNITS) == len(set(UNITS)) == 78 and set(MINUTES) == set(VARIANTS)
    assert e184.VARIANTS == E184_VARIANTS and e184.WEIGHT == WEIGHTS["LH"] and e184.EXPERIMENT == E184[1] and e184.STATE == E184[0]
    assert set(VARIANTS) == set(e174.MCAR) and not set(E184_VARIANTS) & set(E185_VARIANTS)
    assert e174.STUDIES["e174"][:2] == E174[::-1] and e174.STUDIES["e174"][3] == SEEDS
    queues = deal()
    dealt = [u for q in sorted(queues) for u in queues[q]]
    assert sorted(dealt) == sorted(UNITS), "every unit in one queue"
    loads = [sum(expected(v) for v, _ in queues[q]) for q in sorted(queues)]
    assert max(loads) - min(loads) <= max(map(expected, VARIANTS)), loads
    electric = {q: sum(v.startswith("electricity_") for v, _ in queues[q]) for q in queues}
    assert sorted(electric.values()) == [1] * 7 + [2], electric  # nine units, never two on a queue but the ninth's
    # the refusals, the hostname stubbed; refuse() only, so nothing is imported or trained
    def refused(host: str, threads: str | None, call: Callable[[], object]) -> str:
        env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"} | ({} if threads is None else {"OMP_NUM_THREADS": threads})
        with mock.patch.object(socket, "gethostname", return_value=host), mock.patch.dict(os.environ, env, clear=True):
            try:
                call()
            except SystemExit as stop:
                return str(stop)
        return ""

    def cell(arm: str, variant: str, seed: int) -> Callable[[], object]:
        return lambda: refuse(arm, variant, seed)

    assert "medusa1 only" in refused("gorgona8", "2", cell("CTRL", "kc2_20nan", 101))
    assert "threads" in refused(HOST, "4", cell("LH", "kc2_20nan", 101)) and "threads" in refused(HOST, None, cell("LH", "kc2_20nan", 101))
    assert "not a cell" in refused(HOST, "2", cell("K", "kc2_20nan", 101)) and "not a cell" in refused(HOST, "2", cell("LH", "kc2_20nan", 7))
    assert refused(HOST, "2", cell("CTRL", "letter_20nan", 303)) == refused(HOST, "2", cell("LH", "electricity_20nan", 101)) == ""
    def queue(which: int, queues: int) -> Callable[[], object]:
        return lambda: todo(which, queues)

    assert all("queues 1 to 8" in refused(h, "2", queue(q, n)) for h, q, n in (("gorgona8", 1, 8), (HOST, 1, 4), (HOST, 9, 8), (HOST, 0, 8)))
    kept = STATE
    try:
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(socket, "gethostname", return_value=HOST):
            STATE = Path(directory)
            first = queues[1][0]
            assert todo(1, 8)[:2] == [f"CTRL {first[0]} {first[1]}", f"LH {first[0]} {first[1]}"] and len(todo(1, 8)) == 2 * len(queues[1])
            assert cell_dir("CTRL", *first) == STATE / "results" / f"{first[0]}_s{first[1]}_CTRL"
            done = cell_dir("CTRL", *first) / first[0] / "r" / "metrics"
            done.mkdir(parents=True)
            (done / "cv_summary.json").write_text("{}")
            assert todo(1, 8)[0] == f"LH {first[0]} {first[1]}" and len(todo(1, 8)) == 2 * len(queues[1]) - 1  # resumes
        with mock.patch.object(socket, "gethostname", return_value="gorgona8"):
            assert cell_dir("LH", "kc2_20nan", 101) == STATE / "medusa1" / "results" / "kc2_20nan_s101_LH"
    finally:
        STATE = kept
    # today's configurations, from train()'s own Namespace: LH is CTRL but for the weight, on every variant, on any machine
    assert all(arguments(a, "kc2_20nan", 202).mlflow_tags == {"experiment": EXPERIMENT, "arm": a} and arguments(a, "kc2_20nan", 202).seed == 202 for a in ARMS)
    for variant in VARIANTS:
        ctrl, lh = resolved("CTRL", variant, SEEDS[0]), resolved("LH", variant, SEEDS[0])
        assert {k for k in ctrl.keys() | lh.keys() if ctrl.get(k) != lh.get(k)} == {"DECODE_SW_WEIGHT"}, variant
    checked = 0
    if recorded_here():  # gorgona8's disk
        for variant, seed in UNITS:
            for arm in ARMS:
                check_configuration(resolved(arm, variant, seed), arm, variant, seed)
            checked += 1
    assert socket.gethostname() != "gorgona8" or checked == 78, checked
    print(f"selftest passed: 78 units (E184's 18 variants and E185's 8, the 26 of E174, seeds {list(SEEDS)}), two arms each "
          f"(CTRL weight 0, LH weight {WEIGHTS['LH']} as E184's), 156 cells; {QUEUES} queues dealt longest first by expected "
          f"medusa1 minutes, loads {[round(x) for x in loads]}, electricity units per queue {list(electric.values())}; "
          f"refusals (host, threads, cell, queue) with the hostname stubbed, --todo CTRL then LH and resuming; today's LH "
          f"configuration CTRL's but for DECODE_SW_WEIGHT on all 26 variants, resolved from train's own Namespace; {checked} units with CTRL's configuration equal "
          f"to its K run's and LH's to its L run's but for {', '.join(e219.READOUT)} (and DECODE_HUBER_DELTA 0.0, new since), "
          f"DECODE_PATIENCE 0, and CTRL's to E174's H run's on every key it has"
          + ("" if checked else " (no recorded run on this disk: gorgona8's --selftest checks them)"))


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["train"] and len(argv) == 4:
        train(argv[1], argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        print("\n".join(todo(int(argv[1]), int(argv[2]))))
    elif argv == ["--units"]:
        for q, units in deal().items():
            for variant, seed in units:
                print(q, variant, seed, f"{expected(variant):.0f} min (both arms)", "card", (q + 1) % 2)
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
