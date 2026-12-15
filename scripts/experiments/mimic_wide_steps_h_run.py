"""E225 (docs/tickets/mimic/18-wide-table-matched-steps-h.md; plan 2026-12-09-h-replication, step 2, mimic-wide's
capped arms): E180's three arms on ``mimic-wide`` read at H, the deployable readout, all 27 cells trained fresh on
medusa1 (the user's decision of 2026-12-11, about 23:04 GMT-3, "mimic-wide em H"). E180's arms, variants and seeds
(``mimic_wide_steps_run``): the full table (``M``, ``D``), capped at 10,000 rows (``M10k``, ``D10k``) and capped at
the full table's optimizer steps (``M10kS``, ``D10kS``), on ``mimic-wide_natural``, ``mimic-wide-donor_tmatch_20nan``
and ``mimic-wide-donor_mcar_20nan``, seeds 42/7/13. Each cell's E180 configuration but for the checkpoint: the epoch
of the lowest validation loss, no calibration (E180's cells were uncalibrated already). Beside, on the same
trajectory: on the donor variants ``e219.RECIPE``'s K and KC (E180's readout is K); on the natural table, which has
no complete sibling, ``score_checkpoints`` (the masked checkpoint, E180's readout there, M).

    uv run --python 3.11 python -B scripts/experiments/mimic_wide_steps_h_run.py train <arm> <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/mimic_wide_steps_h_run.py --todo <queue> 8
    uv run --python 3.11 python -B scripts/experiments/mimic_wide_steps_h_run.py --units
    uv run --python 3.11 python -B scripts/experiments/mimic_wide_steps_h_run.py --selftest

Eight queues on medusa1, four a card (1, 3, 5 and 7 on card 0; 2, 4, 6 and 8 on card 1), 2 threads a cell. ADR 0035
keeps a contrast on one machine: every cell is medusa1's, and both cards are RTX 5090s, so the 27 cells are dealt one
by one, longest first by their expected wall (``expected``), to the least-loaded queue. ``train`` refuses any host
but medusa1 (``hostname`` ``medusa``), any thread count but 2 and a machine with no CUDA device (launch through
``c15_queue.sh`` with ``QUEUE_RUNNER``, ``QUEUE_STATE`` and ``QUEUE_THREADS=2``). A cell is done when its
cross-validation summary is written, so relaunching resumes. Cells live under ``<state>/results/<variant>_s<seed>_<arm>``
on medusa1 and under ``<state>/medusa1/results`` in gorgona8's copy. The tables are read from ``$TRIDENT_DATASETS_ROOT``
(``/scratch/diogoneiss/trident-data`` on both machines, ``SHA256SUMS`` equal). ``--selftest`` asserts the cells, the
deal, the refusals (``refuse``, the hostname stubbed; no cell is trained), and, from ``train``'s own Namespace, each
cell's resolved configuration against E180's arm's (every arm on any machine: the arms differ from one another only as
E180's did) and, where E180's runs are on the disk (gorgona8: all 27; medusa1: none), against the recorded run's
``hyperparameters.json`` but for ``DECODE_CHECKPOINT`` and the keys added since. Run from the checkout root.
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
             + "/trident-2026-12-11-mimic-wide-steps-h")
os.environ["QUEUE_STATE"] = str(STATE)  # mimic_run and E219's runner read it at import
os.environ.setdefault("TRIDENT_DATASETS_ROOT", "/scratch/diogoneiss/trident-data")

from scripts.experiments import h_sentinel_run as e219  # noqa: E402  (its recipe)
from scripts.experiments import mimic_run as run  # noqa: E402
from scripts.experiments import mimic_wide_run as wide  # noqa: E402  (E176's variants and arms)
from scripts.experiments import mimic_wide_steps_run as steps  # noqa: E402  (E180's matched-steps arms)

E180_ARMS: dict[str, dict[str, object]] = {arm: dict(flags) for arm, flags in run.ARMS.items()}  # as E180 ran them
E180 = (Path("/scratch/diogoneiss/trident-2026-11-14-mimic-wide-steps"), "mimic-wide-steps-2026-11-14")
EXPERIMENT = "mimic-wide-steps-h-2026-12-11"
NATURAL = "mimic-wide_natural"
H = {"decode_checkpoint": "loss", "decode_calibration": "none"}
# what each cell scores beside H on its own trajectory: K and KC where a complete sibling exists, M where none does
BESIDE: dict[str, dict[str, object]] = {
    NATURAL: {"score_checkpoints": True},
    "mimic-wide-donor_tmatch_20nan": {k: v for k, v in e219.RECIPE.items() if k.startswith("score_")},
    "mimic-wide-donor_mcar_20nan": {k: v for k, v in e219.RECIPE.items() if k.startswith("score_")},
}
SUFFIXES = steps.SUFFIXES  # capped, capped at the full table's steps, full
SEEDS: tuple[int, ...] = run.SEEDS
WIDE_CELLS: tuple[tuple[str, str], ...] = wide.CELLS  # (E176's arm, variant)
CELLS: list[tuple[str, str, int]] = [(arm + suffix, variant, seed) for seed in run.SEEDS for arm, variant in wide.CELLS for suffix in SUFFIXES]
THREADS = "2"
QUEUES = 8
# expected medusa1 minutes of an uncontended cell: E176's full and E177's capped walls on medusa1 (progress.log of
# /scratch/diogoneiss/trident-2026-11-12-mimic-wide, two queues), the matched-steps arm as 1.5 times the full one
# (E180's gorgona8 walls put it at 1.1 to 2.0); for the deal only
FULL = {NATURAL: 105.0, "mimic-wide-donor_tmatch_20nan": 85.0, "mimic-wide-donor_mcar_20nan": 80.0}


def expected(arm: str, variant: str) -> float:
    return 20.0 if arm.endswith("10k") else 1.5 * FULL[variant] if arm.endswith("10kS") else FULL[variant]


def results() -> Path:
    """This study's cells: medusa1's own, or its copy under gorgona8's state."""
    return STATE / "results" if socket.gethostname() == HOST else STATE / "medusa1" / "results"


def cell_dir(arm: str, variant: str, seed: int) -> Path:
    return results() / f"{variant}_s{seed}_{arm}"


def finished(arm: str, variant: str, seed: int) -> list[Path]:
    """The cell's run directories that reached the cross-validation summary; a run that died leaves none."""
    return [path.parents[1] for path in (cell_dir(arm, variant, seed) / variant).glob("*/metrics/cv_summary.json")]


def one_run(root: Path) -> Path:
    found = [path.parents[1] for path in root.glob("*/metrics/cv_summary.json")]
    assert len(found) == 1, f"{root}: {len(found)} finished runs"
    return found[0]


def recorded_run(arm: str, variant: str, seed: int) -> Path:
    """E180's run of the cell (gorgona8's disk), read for its configuration and cell counts only."""
    return one_run(E180[0] / "results" / f"{variant}_s{seed}_{arm}" / variant)


def recorded_here() -> bool:
    return (E180[0] / "results").exists() and any((E180[0] / "results").iterdir())


def flags(arm: str, variant: str) -> dict[str, object]:
    """E180's flags for the arm with its checkpoint replaced by H's, and the readouts scored beside."""
    kept = {k: v for k, v in E180_ARMS[arm].items() if k != "decode_checkpoint"}
    return kept | H | BESIDE[variant]


def arguments(arm: str, variant: str, seed: int) -> Namespace:
    """The Namespace ``train`` passes to ``train.main``; ``resolved`` and the selftest resolve this same one."""
    out = cell_dir(arm, variant, seed)
    return Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": arm}, **flags(arm, variant))


def resolved(arm: str, variant: str, seed: int) -> dict[str, object]:
    """The configuration ``train.main`` resolves for the cell."""
    from src.training.config import complete_configuration, load_hyperparameters

    found, _ = load_hyperparameters(arguments(arm, variant, seed))
    assert (found.decode_checkpoint, found.decode_calibration, found.decode_patience) == ("loss", "none", 0), (arm, variant)
    return dict(complete_configuration(found, "imputation"))


ADDED = {"DECODE_HUBER_DELTA": 0.0, "DECODE_SW_WEIGHT": 0.0}  # keys added to the configuration since E180, at their defaults


def check_configuration(mine: Mapping[str, object], arm: str, variant: str, seed: int) -> None:
    """A cell's configuration against its E180 run's: equal but for ``DECODE_CHECKPOINT`` (masked or induced there,
    loss here) and the keys added since, at their defaults."""
    theirs = json.loads((recorded_run(arm, variant, seed) / "hyperparameters.json").read_text())
    assert theirs["DECODE_CHECKPOINT"] == ("masked" if variant == NATURAL else "induced") and mine["DECODE_CHECKPOINT"] == "loss", (arm, variant, seed)
    assert theirs["DECODE_CALIBRATION"] == mine["DECODE_CALIBRATION"] == "none" and theirs["DECODE_PATIENCE"] == mine["DECODE_PATIENCE"] == 0
    assert {k: mine[k] for k in theirs if k != "DECODE_CHECKPOINT"} == {k: v for k, v in theirs.items() if k != "DECODE_CHECKPOINT"}, (arm, variant, seed)
    assert {k: mine[k] for k in mine if k not in theirs} == ADDED, (arm, variant, seed)


def deal() -> dict[int, list[tuple[str, str, int]]]:
    """Longest first by expected minutes, each cell to the least-loaded queue."""
    loads = [0.0] * QUEUES
    queues: dict[int, list[tuple[str, str, int]]] = {q: [] for q in range(1, QUEUES + 1)}
    for arm, variant, seed in sorted(CELLS, key=lambda c: (-expected(c[0], c[1]), c[1], c[0], c[2])):
        target = loads.index(min(loads))
        loads[target] += expected(arm, variant)
        queues[target + 1].append((arm, variant, seed))
    return queues


def refuse(arm: str, variant: str, seed: int) -> None:
    """``train``'s refusals before anything is trained: the cell, the host, the threads."""
    if (arm, variant, seed) not in CELLS:
        sys.exit(f"{arm} {variant} seed {seed} is not a cell of E225")
    if socket.gethostname() != HOST:
        sys.exit(f"E225 trains on medusa1 only (hostname {HOST}; the user's decision of 2026-12-11), not on {socket.gethostname()}")
    if os.environ.get("OMP_NUM_THREADS") != THREADS:  # c15_queue.sh exports OMP_NUM_THREADS from QUEUE_THREADS
        sys.exit(f"E225 runs at {THREADS} threads a cell: launch through c15_queue.sh with QUEUE_THREADS={THREADS}")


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
        sys.exit(f"E225 runs on medusa1 in queues 1 to {QUEUES}, not {which} of {queues} on {socket.gethostname()}")
    return [f"{arm} {variant} {seed}" for arm, variant, seed in deal()[which] if not finished(arm, variant, seed)]


def selftest() -> None:
    import tempfile

    global STATE
    assert len(CELLS) == len(set(CELLS)) == 27 and SEEDS == (42, 7, 13) and getattr(steps, "run") is run
    assert set(E180_ARMS) == {"M", "D", "M10k", "D10k", "M10kS", "D10kS"} and run.EXPERIMENT == E180[1]
    assert [v for _, v in wide.CELLS] == [NATURAL, "mimic-wide-donor_tmatch_20nan", "mimic-wide-donor_mcar_20nan"]
    assert BESIDE["mimic-wide-donor_tmatch_20nan"] == {"score_induced_checkpoint": True, "score_calibrated": True}
    queues = deal()
    assert sorted(c for q in queues.values() for c in q) == sorted(CELLS), "every cell in one queue"
    loads = [sum(expected(a, v) for a, v, _ in queues[q]) for q in sorted(queues)]
    assert max(loads) - min(loads) <= max(expected(a, v) for a, v, _ in CELLS), loads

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

    assert "medusa1 only" in refused("gorgona8", "2", cell("M", NATURAL, 42))
    assert "threads" in refused(HOST, "4", cell("D10kS", "mimic-wide-donor_mcar_20nan", 7)) and "threads" in refused(HOST, None, cell("M", NATURAL, 42))
    assert "not a cell" in refused(HOST, "2", cell("D", NATURAL, 42)) and "not a cell" in refused(HOST, "2", cell("M", NATURAL, 101))
    assert refused(HOST, "2", cell("M10kS", NATURAL, 13)) == refused(HOST, "2", cell("D10k", "mimic-wide-donor_tmatch_20nan", 7)) == ""

    def queue(which: int, queues: int) -> Callable[[], object]:
        return lambda: todo(which, queues)

    assert all("queues 1 to 8" in refused(h, "2", queue(q, n)) for h, q, n in (("gorgona8", 1, 8), (HOST, 1, 4), (HOST, 9, 8), (HOST, 0, 8)))
    kept = STATE
    try:
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(socket, "gethostname", return_value=HOST):
            STATE = Path(directory)
            first = queues[1][0]
            assert todo(1, 8)[0] == " ".join(map(str, first)) and len(todo(1, 8)) == len(queues[1])
            done = cell_dir(*first) / first[1] / "r" / "metrics"
            done.mkdir(parents=True)
            (done / "cv_summary.json").write_text("{}")
            assert " ".join(map(str, first)) not in todo(1, 8) and len(todo(1, 8)) == len(queues[1]) - 1  # resumes
        with mock.patch.object(socket, "gethostname", return_value="gorgona8"):
            assert cell_dir("M", NATURAL, 42) == STATE / "medusa1" / "results" / f"{NATURAL}_s42_M"
    finally:
        STATE = kept
    # today's configurations, from train()'s own Namespace: per variant the arms differ as E180's did
    arms_of = {variant: [arm + s for s in SUFFIXES] for arm, variant in wide.CELLS}
    for variant, (capped, matched, full) in arms_of.items():
        conf = {arm: resolved(arm, variant, 42) for arm in (capped, matched, full)}
        assert {k for k in conf[full] if conf[full][k] != conf[capped][k]} == {"TRAIN_ROWS"}, variant
        assert {k for k in conf[full] if conf[full][k] != conf[matched][k]} == {"TRAIN_ROWS", "EPOCHS_PRE", "EPOCHS_DECODE"}, variant
        assert all(arguments(a, variant, 7).mlflow_tags == {"experiment": EXPERIMENT, "arm": a} for a in conf)
    checked = 0
    if recorded_here():  # gorgona8's disk
        for arm, variant, seed in CELLS:
            check_configuration(resolved(arm, variant, seed), arm, variant, seed)
            checked += 1
    assert socket.gethostname() != "gorgona8" or checked == 27, checked
    print(f"selftest passed: 27 cells (E180's arms {sorted(E180_ARMS)}, variants {[v for _, v in wide.CELLS]}, seeds "
          f"{list(run.SEEDS)}); {QUEUES} queues dealt cell by cell, longest first by expected medusa1 minutes, loads "
          f"{[round(x) for x in loads]}; refusals (host, threads, cell, queue) with the hostname stubbed, --todo resuming; "
          f"from train's own Namespace, loss checkpoint, no calibration, DECODE_PATIENCE 0, and per variant the capped arm "
          f"differing from the full one in TRAIN_ROWS only and the matched-steps arm in TRAIN_ROWS, EPOCHS_PRE and "
          f"EPOCHS_DECODE only; {checked} cells with the configuration equal to E180's run's but for DECODE_CHECKPOINT and "
          f"{sorted(ADDED)} at their defaults"
          + ("" if checked else " (no E180 run on this disk: gorgona8's --selftest checks them)"))


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["train"] and len(argv) == 4:
        train(argv[1], argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        print("\n".join(todo(int(argv[1]), int(argv[2]))))
    elif argv == ["--units"]:
        for q, cells in deal().items():
            for arm, variant, seed in cells:
                print(q, arm, variant, seed, f"{expected(arm, variant):.0f} min", "card", (q + 1) % 2)
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
