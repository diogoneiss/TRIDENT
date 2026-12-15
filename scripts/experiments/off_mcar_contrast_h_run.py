"""E224 (docs/tickets/imputation-protocol/111-off-mcar-contrast-h.md; plan 2026-12-09-h-replication, step 2, the
off-MCAR utility superset): E196's 72 cells (ticket 85, ``kr-vs-kp``'s four MAR gap draws and their matched controls
at 20, 40 and 60nan on seeds 4409/8243/4673) at H. Each cell reruns its recorded K run's configuration (E196's,
decode patience 0; a control pinned to its MAR sibling's resolution, as E196 trained it) on its seed, on gorgona8,
with H as the headline: ``e219.RECIPE`` keeps the epoch of the lowest validation loss with no calibration and logs K
and KC beside on the same trajectory. So every cell is a second readout of E196's training.

    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_h_run.py train default <variant> <seed>
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_h_run.py --todo <queue> 4
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_h_run.py --units
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_h_run.py --selftest

E196's runner (``off_mcar_contrast_run.py``) is imported first, unchanged: at import it points E192's runner
(``off_mcar_utility_run.py``) at E196's variants, seeds and draw-aware sibling. ``bind`` then moves E192's runner's
state, arm and tag to this study's, and points E219's runner (``h_sentinel_run.py``) at this study's state, tag and
72 units, at E196's state for the recorded runs, and at this module's ``check_configuration`` (E196 recorded no
calibration at 40nan, where E219's check expects ``gaps``). ``--todo`` is E192's deal as E196 used it (four queues,
one card); ``train`` refuses any host but gorgona8, any thread count but two, any state but ``STATE`` and a missing
CUDA device (launch through ``c15_queue.sh`` with ``QUEUE_RUNNER``, ``QUEUE_STATE`` and ``QUEUE_THREADS=2``). A cell
is done when its cross-validation summary is written, so relaunching resumes. ``--selftest`` asserts the 72 units, the
deal against E196's ``progress.log``, the recorded runs' host over the store, the 24 data files' sha1, and for every
unit the configuration ``train`` would resolve: loss checkpoint and no calibration, ``DECODE_PATIENCE`` 0, the
recorded configuration but for the readout (and ``DECODE_HUBER_DELTA`` 0.0), a control equal to its sibling, and every
refusal of ``train`` and ``todo`` (with ``train.main`` replaced by a function that raises). It trains nothing. Run from
the checkout root, on gorgona8.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import socket
import sqlite3
import sys
import tempfile
from argparse import Namespace
from collections.abc import Mapping
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

# first: E196's runner repoints E192's at import (variants, seeds, draw-aware sibling); ``bind`` then moves its state
from scripts.experiments import off_mcar_contrast_run as e196  # noqa: E402, I001
from scripts.experiments import off_mcar_utility_run as e192  # noqa: E402
from scripts.experiments import h_sentinel_run as e219  # noqa: E402  (needs QUEUE_STATE; its STATE is ours)

EXPERIMENT = "off-mcar-contrast-h-2026-12-11"
STATE = Path("/scratch2/diogoneiss/trident-2026-12-11-off-mcar-contrast-h")
ARM = e219.ARM  # "default"; cell directories <state>/results/<variant>_s<seed>_default as in E219
E196_STATE = e196.STATE  # E196's own constant, which nothing moves
assert E196_STATE == Path("/scratch2/diogoneiss/trident-2026-11-30-off-mcar-contrast") and e196.EXPERIMENT == "off-mcar-contrast-2026-11-30"
VARIANTS, SEEDS = e196.VARIANTS, e196.SEEDS
UNITS: list[tuple[str, int]] = [(v, s) for v in VARIANTS for s in SEEDS]
QUEUES = 4  # E196's: four queues on card 0
THREADS = "2"  # c15_queue.sh's default; E196's launch set no QUEUE_THREADS (derived, not recorded; ticket 111)
HOST = "gorgona8"
RECORDED = E196_STATE  # where the recorded K runs are read; the report's selftest moves it
# the data files the cells train on (gitignored, so outside the chain's freeze): draw 1's as ticket 83 pins them,
# draws 2 to 4's as on disk on 2026-12-11 (mtime 2026-11-30 00:16, before E196's first cell)
SHA1 = {
    "kr-vs-kp_marf_20nan": "a17288b4528983c07e1f22dd3f94e1c01c65be39", "kr-vs-kp_marf_40nan": "ed8a688ecf571ae4626000adfaf0471b422816a9",
    "kr-vs-kp_marf_60nan": "40869b21e4fad4a733d10c4915731d1ed01ab526", "kr-vs-kp_marfctl_20nan": "e72df3c847d0b6f7d8bd6a6e0965f55f2d00eddd",
    "kr-vs-kp_marfctl_40nan": "d72bdad8e9b2e28ec206c56871bec320b94ed70f", "kr-vs-kp_marfctl_60nan": "d49f16ddb789f827ce2bbf1f75fda20e9c086dbe",
    "kr-vs-kp_marfd2_20nan": "4c7ee0707354c3c942c5ed10bd44b00d36e874ff", "kr-vs-kp_marfd2_40nan": "2d60c3ae705522a1e9cb87e12549d46993e1c633",
    "kr-vs-kp_marfd2_60nan": "0b5b33de839c906bc32c9165a8f2885d128c5013", "kr-vs-kp_marfctld2_20nan": "199f92cbea22b1fde3ffea6fea43eb7bda5e67f0",
    "kr-vs-kp_marfctld2_40nan": "c4b1f5c78b28232e58456e385024f20edd9426e7", "kr-vs-kp_marfctld2_60nan": "5460b6bbb89fa39d619e0c1cfd3ad1f6292bcabe",
    "kr-vs-kp_marfd3_20nan": "fb208da83a39f953b95eacb5c22bda78935da487", "kr-vs-kp_marfd3_40nan": "56e0330df5f82c540f22a2e95a8ac81e4bbf028b",
    "kr-vs-kp_marfd3_60nan": "2de9d75cc646d1314d21940840dfd7cf4213a167", "kr-vs-kp_marfctld3_20nan": "30ff996bb2d3cf207fa66fbc80e4cc9abbf199a4",
    "kr-vs-kp_marfctld3_40nan": "472337440dd6856ce18c5eb9d0193eb6126514d6", "kr-vs-kp_marfctld3_60nan": "ee4727b6c1d3cbf256486a7f7e72924997cada88",
    "kr-vs-kp_marfd4_20nan": "99d217ccf4d1eba40ae85c6fa8edd99be17dc22f", "kr-vs-kp_marfd4_40nan": "269a6d17daf433f95bb4c76cb5e7ab0f9f1ea578",
    "kr-vs-kp_marfd4_60nan": "1a4bfbecb0e152861dc3ffec1e9bb30b4f145de0", "kr-vs-kp_marfctld4_20nan": "6a65d49c5eb37034334f60569e886d61d2601ce6",
    "kr-vs-kp_marfctld4_40nan": "c6eef98766bd452df6461d288d464bc839fa5957", "kr-vs-kp_marfctld4_60nan": "99cced8cdc9368ca932901424734289c438848f8",
}
DATA = ROOT / "datasets" / "processed_datasets" / "kr-vs-kp"


def recorded_state(variant: str) -> Path:  # noqa: ARG001
    """E196's state: every recorded K run of this study, ``results/<variant>_s<seed>_K/<variant>/<stamp>``."""
    return RECORDED


def check_configuration(mine: Mapping[str, object], variant: str, seed: int) -> None:
    """``mine`` is the recorded configuration of the cell but for the readout; E196 recorded ``induced`` with no
    calibration at 20 and 40nan (measured missing rate 0.139 and 0.278, under ``auto``'s 30%) and ``gaps`` at 60nan."""
    theirs = json.loads((e219.recorded_run(variant, seed) / "hyperparameters.json").read_text())
    assert (mine["DECODE_CHECKPOINT"], mine["DECODE_CALIBRATION"]) == ("loss", "none"), (variant, seed)
    assert (theirs["DECODE_CHECKPOINT"], theirs["DECODE_CALIBRATION"]) == ("induced", "gaps" if e219.level_of(variant) == 60 else "none"), (variant, seed)
    assert theirs["DECODE_PATIENCE"] == 0 and mine["DECODE_PATIENCE"] == 0, (variant, seed)  # one trajectory whatever the checkpoint
    assert {key: mine[key] for key in theirs if key not in e219.READOUT} == {k: v for k, v in theirs.items() if k not in e219.READOUT}, (variant, seed)
    assert {key: mine[key] for key in mine if key not in theirs} == {"DECODE_HUBER_DELTA": 0.0}, (variant, seed)


def bind(state: Path) -> None:
    """Point E192's runner (state, arm, tag) and E219's runner (state, tag, units, recorded runs, configuration
    check) at this study; their functions read these globals when called."""
    e192.STATE, e192.ARM, e192.EXPERIMENT = state, ARM, EXPERIMENT
    e219.STATE, e219.EXPERIMENT, e219.UNITS = state, EXPERIMENT, {"gorgona8": list(UNITS), "medusa1": []}
    e219.recorded_state, e219.check_configuration = recorded_state, check_configuration
    e219.RECORDED_ROOT = RECORDED  # only the gate's header reads it once recorded_state is replaced
    assert e192.VARIANTS == VARIANTS and e192.SEEDS == SEEDS and e192.sibling is e196.sibling and e192.MINUTES == {"kr-vs-kp": 12.0}


bind(e219.STATE)


def flags(variant: str) -> dict[str, object]:
    """What ``train`` passes beyond the cell: E196's control pin (its MAR sibling's resolution), then the H recipe,
    whose flags win over the pin (src/training/config.py)."""
    pin: dict[str, object] = {"hyperparams_override": e192.resolved(variant)} if variant != e196.sibling(variant) else {}
    return {**pin, **e219.RECIPE}


def train(variant: str, seed: int) -> None:
    import torch

    from train import main as train_main

    if (variant, seed) not in UNITS:
        sys.exit(f"{variant} seed {seed} is not a cell of E224")
    if socket.gethostname() != HOST:
        sys.exit(f"E224 trains on gorgona8 only, where E196 trained, not on {socket.gethostname()}")
    if os.environ.get("OMP_NUM_THREADS") != THREADS:  # c15_queue.sh exports OMP_NUM_THREADS from QUEUE_THREADS
        sys.exit(f"E224 runs at {THREADS} threads a cell: launch through c15_queue.sh with QUEUE_THREADS={THREADS}")
    if e219.STATE != STATE:
        sys.exit(f"E224 trains into {STATE} only, not {e219.STATE}")
    if not torch.cuda.is_available():  # a lost GPU would otherwise train the cell on the CPU, silently
        sys.exit("no CUDA device: the cell is not run")
    out = e219.cell_dir(variant, seed)
    args = Namespace(dataset_name=variant, label_column="class", output_dir=str(out), metrics_dir=str(out / "metrics"),
                     disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
                     mlflow_tags={"experiment": EXPERIMENT, "arm": ARM}, **flags(variant))
    train_main(args, return_metrics=True)
    print("CELL_DONE", ARM, variant, seed, flush=True)


def todo(which: int, queues: int) -> None:
    if socket.gethostname() != HOST or queues != QUEUES or not 1 <= which <= QUEUES:
        sys.exit(f"E224 runs on gorgona8 in queues 1 to {QUEUES}, not {which} of {queues} on {socket.gethostname()}")
    e192.todo(which, queues)  # E196's deal: equal costs, sorted by variant and seed, to the least-loaded queue


def deal() -> dict[int, list[tuple[str, int]]]:
    """``todo``'s deal on an empty state: every unit, per queue, in order."""
    kept = e192.STATE
    out: dict[int, list[tuple[str, int]]] = {}
    with tempfile.TemporaryDirectory() as directory:
        e192.STATE = Path(directory)
        try:
            for q in range(1, QUEUES + 1):
                printed = io.StringIO()
                with contextlib.redirect_stdout(printed):
                    e192.todo(q, QUEUES)
                out[q] = [(v, int(s)) for arm, v, s in (line.split() for line in printed.getvalue().splitlines()) if arm == ARM]
        finally:
            e192.STATE = kept
    return out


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

    kept = (entry.main, os.environ.get("OMP_NUM_THREADS"), e219.STATE, torch.cuda.is_available)
    entry.main = forbidden
    try:
        exits("is not a cell of E224", train, "kr-vs-kp_marf_20nan", 42)
        for threads in (None, "8"):
            if threads is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = threads
            exits(f"runs at {THREADS} threads a cell", train, "kr-vs-kp_marf_20nan", 4409)
        os.environ["OMP_NUM_THREADS"] = THREADS
        e219.STATE = STATE.parent / "not-e224"
        exits(f"trains into {STATE} only", train, "kr-vs-kp_marf_20nan", 4409)
        e219.STATE = STATE
        torch.cuda.is_available = lambda: False
        exits("no CUDA device", train, "kr-vs-kp_marf_20nan", 4409)
        for which, queues in ((5, 4), (0, 4), (1, 2)):
            exits(f"in queues 1 to {QUEUES}", todo, which, queues)
    finally:
        entry.main, e219.STATE, torch.cuda.is_available = kept[0], kept[2], kept[3]
        if kept[1] is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = kept[1]


def e196_deal() -> dict[int, list[tuple[str, int]]]:
    """E196's queues from its ``progress.log``: each queue's cells in the order they started (no score there)."""
    ran: dict[int, list[tuple[str, int]]] = {}
    for line in (E196_STATE / "progress.log").read_text().splitlines():
        if found := re.search(r"queue (\d): cell start K_(kr-vs-kp_\S+)_s(\d+)$", line):
            ran.setdefault(int(found[1]), []).append((found[2], int(found[3])))
    return ran


def recorded_hosts() -> dict[tuple[str, int], str]:
    """The store's host tag of every finished non-mirror arm-K parent of E196, by (variant, seed)."""
    store = sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)
    hosts: dict[tuple[str, int], str] = {}
    for variant, seed, host in store.execute(
            """select d.value, s.value, h.value from runs r
               join tags x on x.run_uuid = r.run_uuid and x.key = 'experiment' and x.value = ?
               join tags d on d.run_uuid = r.run_uuid and d.key = 'dataset'
               join tags s on s.run_uuid = r.run_uuid and s.key = 'seed'
               join tags a on a.run_uuid = r.run_uuid and a.key = 'arm' and a.value = 'K'
               join tags p on p.run_uuid = r.run_uuid and p.key = 'run_role' and p.value = 'parent'
               join tags m on m.run_uuid = r.run_uuid and m.key = 'is_mirror' and m.value = 'false'
               join tags h on h.run_uuid = r.run_uuid and h.key = 'host'
               where r.status = 'FINISHED' and r.lifecycle_stage = 'active'""", (e196.EXPERIMENT,)):
        key = (str(variant), int(seed))
        assert key not in hosts, key
        hosts[key] = str(host)
    return hosts


def selftest() -> None:
    from src.training.config import complete_configuration, load_hyperparameters

    assert len(UNITS) == len(set(UNITS)) == 72 and len(VARIANTS) == 24 and SEEDS == (4409, 8243, 4673)
    assert sorted(SHA1) == sorted(VARIANTS)
    mine = deal()
    assert sorted(u for found in mine.values() for u in found) == sorted(UNITS) and [len(mine[q]) for q in range(1, 5)] == [18] * 4
    assert e196_deal() == mine, "the deal is not E196's (progress.log)"
    hosts = recorded_hosts()
    assert sorted(hosts) == sorted(UNITS) and set(hosts.values()) == {HOST}, sorted(set(hosts.values()))
    for variant, digest in SHA1.items():
        assert hashlib.sha1((DATA / f"{variant}.csv").read_bytes()).hexdigest() == digest, variant
    configurations: dict[tuple[str, int], dict[str, object]] = {}
    for variant, seed in UNITS:  # the configuration train() resolves: the pin, then the recipe
        resolved, _ = load_hyperparameters(Namespace(dataset_name=variant, task="imputation", **flags(variant)))
        assert (resolved.decode_checkpoint, resolved.decode_calibration, resolved.decode_patience) == ("loss", "none", 0), variant
        configurations[(variant, seed)] = complete_configuration(resolved, "imputation")
        check_configuration(configurations[(variant, seed)], variant, seed)
    assert all(configurations[(v, s)] == configurations[(e196.sibling(v), s)] for v, s in UNITS), "a pair trains two configurations"
    assert socket.gethostname() == HOST, "the refusals are checked on gorgona8, where the host guard passes"
    _refusals()
    print(f"selftest passed: 72 units (E196's 24 variants x seeds {'/'.join(map(str, SEEDS))}) on gorgona8, 18 in each of 4 queues, "
          f"the deal equal to E196's progress.log queue by queue in order; the 72 recorded K runs' host gorgona8 by the store's tags; "
          f"the 24 data files' sha1 as pinned; 72 units' configuration as train resolves it (control pinned to its sibling, then the "
          f"recipe) equal to the recorded run's but for {', '.join(e219.READOUT)} (and DECODE_HUBER_DELTA 0.0, new since), recorded "
          f"induced/none at 20 and 40nan and induced/gaps at 60nan; loss checkpoint and no calibration resolved; DECODE_PATIENCE 0; "
          f"each control's configuration equal to its MAR sibling's; train refuses seed 42, OMP_NUM_THREADS unset and 8, "
          f"a state other than E224's and no CUDA device, and todo refuses 5 of 4, 0 of 4 and 1 of 2 (train.main replaced by "
          f"a function that raises)")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:2] == ["train", ARM] and len(argv) == 4:
        train(argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        todo(int(argv[1]), int(argv[2]))
    elif argv == ["--units"]:
        for q, found in deal().items():
            for variant, seed in found:
                print(HOST, q, variant, seed, "recorded by E196 under", E196_STATE)
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
