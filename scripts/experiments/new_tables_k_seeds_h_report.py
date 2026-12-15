"""E221's checks, gate and one read (docs/tickets/imputation-protocol/108-new-tables-k-seeds-h.md; plan
2026-12-09-h-replication, step 2, item 2): the default decoder at H on the twelve new OpenML tables, on the K seeds of
E197, E198 and E200 (144 runs: E219's 48 and this study's 96), against the bar and the tuned bar by E197's rule, one
block per table set, never one call.

    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/new_tables_k_seeds_h_report.py --checks [--partial]  # no score
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/new_tables_k_seeds_h_report.py --gate               # no score
    QUEUE_STATE=<any>   uv run --python 3.11 python -B scripts/experiments/new_tables_k_seeds_h_report.py --selftest           # fabricated runs only
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/new_tables_k_seeds_h_report.py                      # the read, gorgona8

The checks and the gate are E219's (``h_sentinel_report``), pointed by ``bind`` at this study's state, tag, units and
ticket (its ``LOST`` lines). ``--checks``: one finished run per cell (``--partial``: per finished cell), five folds, the
recorded K run's configuration but for the readout, every column with no null, the H, K and KC keys; on medusa1 only the
cells whose recorded run is on its disk (36 of 96; the rest are counted); on gorgona8, which holds every recorded run and
medusa1's copy under ``<state>/medusa1/results``, all 96, the store (one ``FINISHED`` parent with host ``medusa``, none
``RUNNING``, its mirror), and the 144 tuned-bar files: present, five folds, on the recorded K runs' folds and on each
found cell's by the mean fill's scores. ``--gate``: E219's gate in two groups, the cells recorded on medusa1 (expected
equal) and those recorded on gorgona8 (another machine: epochs, K and KC expected to differ, the baselines may be
equal; informational). The read refuses unless
ticket 106 at HEAD holds E219's Outcome; then it runs the full checks of both studies' cells and the tuned-bar files,
and prints ``new_tables_h_report``'s lines per block. Run from the checkout root.
"""

from __future__ import annotations

import contextlib
import io
import re
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import h_sentinel_report as hsr  # noqa: E402
from scripts.experiments import h_sentinel_run as e219  # noqa: E402
from scripts.experiments import new_tables_k_seeds_h_run as run  # noqa: E402
from scripts.experiments import new_tables_report as rep  # noqa: E402

TICKET = "docs/tickets/imputation-protocol/108-new-tables-k-seeds-h.md"
SETS = ("E197", "E198", "E200")  # the K studies whose tables each block holds
OUTCOME = re.compile(r"^## Outcome", re.M)  # E219's read written into ticket 106
Units = dict[str, list[tuple[str, int]]]
Frames = dict[tuple[str, int], pd.DataFrame]
Study = tuple[Path, str, Units, str]  # state, tag, units by machine, ticket
# E219 as its runner and report define it, kept before ``bind`` moves them: its state on gorgona8 (medusa1's cells
# under medusa1/results), its tag, its 48 new-table units (gas-drift is not this study's), ticket 106
E219: Study = (Path("/scratch2/diogoneiss/trident-2026-12-10-h-sentinels"), e219.EXPERIMENT,
               {m: [(v, s) for v, s in found if e219.table_of(v) != "gas-drift"] for m, found in e219.UNITS.items()}, hsr.TICKET)
E221: Study = (e219.STATE, run.EXPERIMENT, run.UNITS, TICKET)


def bind(study: Study, units: Units | None = None) -> None:
    """Point E219's runner and report at a study: their functions read these globals when called."""
    e219.STATE, e219.EXPERIMENT, e219.UNITS, hsr.TICKET = study[0], study[1], study[2] if units is None else units, study[3]


def here(units: Sequence[tuple[str, int]]) -> list[tuple[str, int]]:
    return [unit for unit in units if run.on_disk(*unit)]


def found(study: Study, partial: bool, store: bool = True) -> Frames:
    """A study's cells through E219's checks, by (variant, seed); only cells whose recorded K run is on this disk."""
    units = {machine: here(listed) for machine, listed in study[2].items()}
    bind(study, units)
    frames = {(v, s): frame for (v, s, _), frame in hsr.checks(partial, store).items()}
    left = sum(map(len, study[2].values())) - sum(map(len, units.values()))
    if left:
        print(f"  {left} units of {study[1]} not checked here: their recorded K run is not on this disk (gorgona8 checks them)")
    return frames


def every_unit() -> list[tuple[str, int]]:
    """The 144 (variant, seed) of the three K studies, each study's seeds in ticket order."""
    return [(f"{t}_{level}nan", s) for t in e219.NEW_TABLES for level in e219.LEVELS for s in e219.STUDIES[e219.study_of(f"{t}_20nan")][2]]


def tuned_dir(variant: str) -> Path:
    """The tuned-bar files of the K study that ran the variant (``baseline_budget_run.py``, one per variant and seed)."""
    return e219.RECORDED_ROOT / e219.STUDIES[e219.study_of(variant)][0] / "tuned_bar"


def tuned(variant: str, seed: int, frame: pd.DataFrame) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The tuned bar and the bar tuned on the validation mask, from the variant's K study's file, asserted to be on
    ``frame``'s folds by the mean fill's scores (``new_tables_report.tuned_bar``). Reads both modules' ``TUNED``."""
    from scripts.experiments import new_tables_h_report as nth
    from scripts.experiments import new_tables_run as ntr

    ntr.TUNED = nth.TUNED = tuned_dir(variant)
    bar, masked = rep.tuned_bar(variant, seed, frame), nth.masked_bar(variant, seed)
    assert len(bar) == len(masked) == 5, (variant, seed)
    return bar, masked


def tuned_checks(frames: Frames) -> None:
    """No score: every tuned-bar file present and on its recorded K run's folds, and on each found cell's."""
    pairs = every_unit()
    for variant, seed in pairs:
        tuned(variant, seed, hsr.fold_table(e219.recorded_run(variant, seed)))
    for (variant, seed), frame in frames.items():
        tuned(variant, seed, frame)
    print(f"tuned-bar files: {len(pairs)} of {len(pairs)} present, five folds, on the recorded K runs' folds and on the "
          f"{len(frames)} found H cells' folds by the mean fill's scores; under {sorted({str(tuned_dir(v)) for v, _ in pairs})}")


def checks(partial: bool = False) -> Frames:
    """No score."""
    frames = found(E221, partial)
    if e219.MACHINE == "gorgona8":
        tuned_checks(frames)
    return frames


def gate() -> dict[bool, dict[str, list[bool]]]:
    """No score: E219's gate in two groups by the machine that recorded the K run; informational, never blocks."""
    out = {}
    for same, label in ((True, "recorded on medusa1, the same machine: expected equal"),
                        (False, "recorded on gorgona8, another machine (E86; ADR 0034 and 0035): epochs, K and KC expected to differ, "
                                "the baselines may be equal; informational")):
        units = [unit for unit in here(E221[2]["medusa1"]) if (unit in run.RECORDED_ON_MEDUSA) == same]
        bind(E221, {"gorgona8": [], "medusa1": units})
        print(f"\n{label}; {len(units)} units with the recorded run on this disk")
        out[same] = hsr.gate()
    return out


def frames_of(variant: str, frames: Frames) -> list[pd.DataFrame]:
    """The variant's three runs in its K study's seed order: one E219's, two this study's."""
    return [frames[(variant, seed)] for seed in e219.STUDIES[e219.study_of(variant)][2]]


def block(variant: str, frames: Frames) -> str:
    """``new_tables_h_report.main``'s lines for one variant: its outcome, then the mask-tuned bar beside."""
    own = frames_of(variant, frames)
    bars = [tuned(variant, seed, frame) for seed, frame in zip(e219.STUDIES[e219.study_of(variant)][2], own)]
    outcome = rep.block(variant, own, [bar for bar, _ in bars])
    print("  beside, no call:", end="")
    rep.against([np.asarray(frame[f"{rep.P}/impute_score"], dtype=float) for frame in own], [masked for _, masked in bars],
                "the bar tuned on the validation mask")
    return outcome


def read() -> None:
    if e219.MACHINE != "gorgona8":
        sys.exit("the read runs on gorgona8, which leads the store and holds medusa1's copy and every recorded run")
    bind(E219)
    if not OUTCOME.search(hsr.committed_ticket()):
        sys.exit("the read refuses: E219's read comes first (ticket 106 at HEAD holds no Outcome; ticket 108, order)")
    frames = found(E219, False) | found(E221, False)
    assert sorted(frames) == sorted(every_unit()) and len(frames) == 144, len(frames)
    tuned_checks(frames)
    every: list[str] = []
    for name in SETS:
        variants = [f"{t}_{level}nan" for t in e219.NEW_TABLES if e219.study_of(f"{t}_20nan") == name for level in e219.LEVELS]
        print(f"\n=== the tables of {name} at H, {name}'s K seeds {list(e219.STUDIES[name][2])}: {len(variants)} variants ===")
        outcomes = [block(variant, frames) for variant in variants]
        print(f"H ON THE TABLES OF {name}: {rep.counts(outcomes)} of {len(outcomes)} -> {rep.study(outcomes)}")
        every += outcomes
    print(f"\nbeside, no call: over the {len(every)} variants {rep.counts(every)}")


def selftest() -> None:
    """On fabricated runs (``h_sentinel_report.fabricate``) of ``splice_40nan``, all-categorical: E219's cell at 7025 and
    this study's at 6391 (recorded on gorgona8) and 4586 (recorded on medusa1). No real run or file is opened."""
    global E219, E221
    kept = (E219, E221, e219.STATE, e219.RECORDED_ROOT, e219.MACHINE, e219.EXPERIMENT, e219.UNITS, hsr.TICKET)
    assert OUTCOME.search("x\n## Outcome (read once)\n") and not OUTCOME.search("## Note\n### Outcome\n  ## Outcome\n")
    assert [tuned_dir(v).parent.name for v in ("wall-robot-navigation_20nan", "cmc_80nan", "splice_40nan")] == \
        [e219.STUDIES[s][0] for s in SETS]
    assert len(every_unit()) == len(set(every_unit())) == 144
    variant, sentinel, mine = "splice_40nan", ("splice_40nan", 7025), [("splice_40nan", 6391), ("splice_40nan", 4586)]
    assert mine[0] not in run.RECORDED_ON_MEDUSA and mine[1] in run.RECORDED_ON_MEDUSA and set(mine) <= set(run.UNITS["medusa1"])
    quiet = contextlib.redirect_stdout(io.StringIO())
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        e219.RECORDED_ROOT, e219.MACHINE = root / "recorded", "medusa1"  # each study's cells in its own state's results/
        E219 = (root / "e219", E219[1], {"gorgona8": [], "medusa1": [sentinel]}, E219[3])
        E221 = (root / "e221", E221[1], E221[2], E221[3])
        for study, units in ((E219, [sentinel]), (E221, mine)):
            bind(study)
            hsr.fabricate(root, units)
        with quiet:
            assert sorted(found(E221, partial=True, store=False)) == sorted(mine)  # the other 94 have no recorded run here
            assert all(all(results) for group in gate().values() for results in group.values())
        moved = next((root / "e221" / "results").glob("splice_40nan_s6391_*/*/r/metrics/raw_fold_metrics.csv"))
        pd.read_csv(moved).assign(**{hsr.EPOCHS["loss"]: 201}).to_csv(moved, index=False)
        with quiet:
            results = gate()  # the moved epoch shows in the other machine's group only, as a count
        assert all(all(r) for r in results[True].values()) and results[False]["loss epoch"] == [False], results
        with quiet:
            frames = found(E219, partial=True, store=False) | found(E221, partial=True, store=False)
        assert [frame is frames[(variant, seed)] for frame, seed in zip(frames_of(variant, frames), (6391, 4586, 7025))] == [True] * 3
        csv = root / "recorded" / e219.STUDIES["E200"][0] / "tuned_bar" / "csv"
        csv.mkdir(parents=True)
        base = f"{rep.P}/baseline"
        for (v, seed), frame in frames.items():
            frame[f"{base}/missforest/impute_score"] = 1.5  # the strong tier ``block`` prints beside
            pd.DataFrame({"fold": frame["fold"], f"{base}/mean_mode/impute_score": frame[f"{base}/mean_mode/impute_score"],
                          rep.TUNED: 2.0, **{f"{base}/{m}_tuned_masked/impute_score": 3.0 for m in ("knn", "hgb", "lgbm")}}
                         ).to_csv(csv / f"{v}_s{seed}.csv", index=False)
        with quiet:
            tuned_checks_on = [tuned(v, s, frame)[1].tolist() for (v, s), frame in frames.items()]
            outcome = block(variant, frames)  # H about 0.73 against a bar at 1.0 and a tuned bar at 2.0
        # the mean fill (about 1.0) is the mask-tuned best; the others sit at 3.0
        assert outcome == "win" and all(np.allclose(values, 1.0, atol=0.01) for values in tuned_checks_on), (outcome, tuned_checks_on)
        off = csv / f"{variant}_s4586.csv"
        pd.read_csv(off).assign(**{f"{base}/mean_mode/impute_score": 9.0}).to_csv(off, index=False)
        try:
            tuned(variant, 4586, frames[(variant, 4586)])
        except AssertionError:
            pass
        else:
            raise AssertionError("a tuned-bar file on other folds passed")
    E219, E221 = kept[0], kept[1]
    e219.STATE, e219.RECORDED_ROOT, e219.MACHINE, e219.EXPERIMENT, e219.UNITS, hsr.TICKET = kept[2:]
    print("selftest passed: the Outcome guard; tuned-bar directories by K study; 144 units; on fabricated splice_40nan cells "
          "(E219's 7025, this study's 6391 and 4586) the checks find this study's two with the other 94 counted, the gate "
          "groups by recording machine and counts a moved epoch in the other machine's group without stopping, the three "
          "runs assemble in K seed order across both states, the tuned-bar switch reads E200's directory, a block calls "
          "a win, and a tuned-bar file on other folds is refused")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv in (["--checks"], ["--checks", "--partial"]):
        checks(partial=argv == ["--checks", "--partial"])
    elif argv == ["--gate"]:
        gate()
    elif argv == ["--selftest"]:
        selftest()
    elif not argv:
        read()
    else:
        sys.exit(__doc__)
