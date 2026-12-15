"""E222's checks, gate and one read (docs/tickets/imputation-protocol/109-gas-drift-standing-h.md; plan
2026-12-09-h-replication, step 2, item 1): the default decoder at H on ``gas-drift`` on E190's seeds 42, 7 and 13
(12 runs: E219's four seed-42 cells and this study's eight), by E190's rule against the bar and E210's against TabPFN v2.

    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/gas_drift_h_report.py --checks [--partial]  # no score
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/gas_drift_h_report.py --gate               # no score
    QUEUE_STATE=<any>   uv run --python 3.11 python -B scripts/experiments/gas_drift_h_report.py --selftest           # fabricated runs only
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/gas_drift_h_report.py                      # the read, gorgona8

The checks and the gate are E219's (``h_sentinel_report``), pointed by ``bind`` at this study's state, tag, units and
ticket (its ``LOST`` lines), with the recorded run of each cell from ``gas_drift_h_run.recorded_run``. ``--checks``: one
finished run per cell (``--partial``: per finished cell), five folds, the recorded K run's configuration but for the
readout, every column with no null, the H, K and KC keys; on medusa1 its own cells (seed 13's); on gorgona8 its own
(seed 7's, under ``<state>/results``) and medusa1's copy (under ``<state>/medusa1/results``), and the store (one
``FINISHED`` parent with its machine's host, none ``RUNNING``, its mirror). Both machines then check E210's TabPFN files
on this disk (gorgona8: all 12; medusa1: seed 13's 4): present, five folds, and on the recorded K run's cells and each
found cell's by the mean fill's ``rmse_num_z`` on both populations (within ``TOLERANCE``, no value printed). ``--gate``:
E219's gate in two groups by machine, seed 13 on medusa1 (recorded by E210 there at 8 threads) and seed 7 on gorgona8
(recorded by E190 there at 2 threads), both expected equal; informational.
The ``H`` assertion in ``standing`` holds by construction; H is guaranteed by E219's checks (loss checkpoint, no
calibration, patience 0 in ``hyperparameters.json`` and the store's tags). The read refuses unless
ticket 106 at HEAD holds E219's Outcome; then it runs the full checks of both studies' cells and the TabPFN files, and
prints per variant ``wide_table_report.block`` (E190's lines, the headline being H) and E210's lines against TabPFN at
H, then E190's study call and E210's. Run from the checkout root.
"""

from __future__ import annotations

import contextlib
import io
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

# first: it exits without QUEUE_STATE, before wide_tabpfn_report could default it to E190's state
from scripts.experiments import gas_drift_h_run as run  # noqa: E402
from scripts.experiments import h_sentinel_report as hsr  # noqa: E402
from scripts.experiments import h_sentinel_run as e219  # noqa: E402
from scripts.experiments import report_common as rc  # noqa: E402
from scripts.experiments import wide_table_report as e190r  # noqa: E402
from scripts.experiments import wide_table_run as e190  # noqa: E402
from scripts.experiments import wide_tabpfn_report as e210r  # noqa: E402
from scripts.experiments import wide_tabpfn_run as e210run  # noqa: E402
from scripts.backfill_baseline_imputers import TOLERANCE  # noqa: E402
from scripts.experiments.tabpfn_report import _with_tabpfn  # noqa: E402

TICKET = "docs/tickets/imputation-protocol/109-gas-drift-standing-h.md"
OUTCOME = re.compile(r"^## Outcome", re.M)  # E219's read written into ticket 106
NAIVE = tuple(f"impute/{p}/{e210run.NAIVE}" for p in ("masked", "induced"))
P = "impute/induced"
Units = dict[str, list[tuple[str, int]]]
Frames = dict[tuple[str, int], pd.DataFrame]
Study = tuple[Path, str, Units, str]  # state, tag, units by machine, ticket
# E219 as its runner and report define it, kept before ``bind`` moves them: its gorgona8 state, its tag, its four
# gas-drift units (seed 42, gorgona8), ticket 106
E219: Study = (Path("/scratch2/diogoneiss/trident-2026-12-10-h-sentinels"), e219.EXPERIMENT,
               {m: [(v, s) for v, s in found if e219.table_of(v) == "gas-drift"] for m, found in e219.UNITS.items()}, hsr.TICKET)
E222: Study = (e219.STATE, run.EXPERIMENT, run.UNITS, TICKET)
EVERY = [(v, s) for v in e190.VARIANTS for s in e190.SEEDS]  # the 12, E190's seed order 42, 7, 13


def bind(study: Study, units: Units | None = None) -> None:
    """Point E219's runner and report at a study: their functions read these globals when called."""
    e219.STATE, e219.EXPERIMENT, e219.UNITS, hsr.TICKET = study[0], study[1], study[2] if units is None else units, study[3]


def here(units: list[tuple[str, int]]) -> list[tuple[str, int]]:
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


def tabpfn_dir(seed: int) -> Path:
    """E210's TabPFN files of a seed: its own machine's ``tabpfn``, or on gorgona8 medusa1's copy."""
    mine = e210run.MACHINE[seed] == e219.HOST[e219.MACHINE]
    return run.E210_STATE / "tabpfn" if mine else run.E210_STATE / "medusa1" / "tabpfn"


def tabpfn_match(variant: str, seed: int, frame: pd.DataFrame) -> None:
    """No score: E210's TabPFN file of the cell is on ``frame``'s folds and cells, by the mean fill's ``rmse_num_z``."""
    table = pd.read_csv(tabpfn_dir(seed) / f"{variant}_s{seed}.csv", usecols=["fold", *NAIVE]).sort_values("fold").reset_index(drop=True)
    assert len(table) == 5 and table["fold"].tolist() == frame["fold"].tolist(), (variant, seed, "folds")
    for key in NAIVE:
        assert np.abs(table[key].to_numpy(float) - frame[key].to_numpy(float)).max() <= TOLERANCE, (variant, seed, key)


def tabpfn_checks(frames: Frames) -> None:
    """Every TabPFN file this disk should hold, on its recorded K run's cells and on each found cell's."""
    pairs = [(v, s) for v, s in EVERY if e219.MACHINE == "gorgona8" or e210run.MACHINE[s] == e219.HOST[e219.MACHINE]]
    for variant, seed in pairs:
        tabpfn_match(variant, seed, hsr.fold_table(run.recorded_run(variant, seed)))
    for (variant, seed), frame in frames.items():
        if (variant, seed) in pairs:
            tabpfn_match(variant, seed, frame)
    print(f"TabPFN files: {len(pairs)} of {len(EVERY)} (those on this disk) present, five folds, on the recorded K runs' cells "
          f"and on the {sum(k in pairs for k in frames)} found H cells' by the mean fill's rmse_num_z on both populations "
          f"(within {TOLERANCE:g}); under {sorted({str(tabpfn_dir(s)) for _, s in pairs})}")


def checks(partial: bool = False) -> Frames:
    """No score."""
    frames = found(E222, partial)
    tabpfn_checks(frames)
    return frames


def gate() -> dict[str, dict[str, list[bool]]]:
    """No score: E219's gate in two groups by the machine a cell trains on, each the machine of its recorded K run;
    both expected equal; never blocks."""
    out = {}
    for machine, label in (("medusa1", "seed 13 on medusa1, recorded by E210 there at 8 threads"),
                           ("gorgona8", "seed 7 on gorgona8, recorded by E190 there at 2 threads")):
        units = here(run.UNITS[machine])
        bind(E222, {m: units if m == machine else [] for m in run.UNITS})
        print(f"\n{label}, the same machine and threads: expected equal; {len(units)} units with the recorded run on this disk")
        out[machine] = hsr.gate()
    return out


def standing(frames: Frames) -> tuple[str, str]:
    """E190's lines and call against the bar, then E210's against TabPFN, on the twelve H runs; returns both calls."""
    to_bar, to_tabpfn = [], []
    for variant in e190.VARIANTS:
        seeds = e190.SEEDS
        cells = []
        for seed in seeds:
            frame, source = frames[(variant, seed)], rc.Run(variant, seed, "", "loss")
            assert np.array_equal(rc.model(frame, source, "H"), frame[f"{P}/impute_score"].to_numpy(float)), (variant, seed)
            merged = _with_tabpfn([(source, frame)], tabpfn_dir(seed))
            assert merged is not None, (variant, seed, "TabPFN file")
            cells += merged
        print(f"\n--- {variant}, readout H (each run's headline), seeds {list(seeds)} ---")
        to_bar.append(e190r.block(variant, [frames[(variant, seed)] for seed in seeds]))
        own = [rc.model(frame, source, "H") for source, frame in cells]
        theirs = [frame[f"{e210r.TABPFN}/impute_score"].to_numpy(float) for _, frame in cells]
        mean = float(np.concatenate(theirs).mean())
        v = rc.verdict([a - b for a, b in zip(own, theirs)], 0.01 * mean)
        to_tabpfn.append(v.call)
        print(f"  TabPFN v2 {mean:.4f}, 15 fold pairs")
        print(e210r._line(f"PRIMARY (E210's rule) H - TabPFN, impute_score (margin {0.01 * mean:.4f})", v))
        for metric in ("rmse_num_z", "mae_num_z"):
            mine = [rc.model(frame, source, "H", "induced", metric) for source, frame in cells]
            other = [frame[f"{e210r.TABPFN}/{metric}"].to_numpy(float) for _, frame in cells]
            print(e210r._line(f"beside, H - TabPFN, {metric}", rc.verdict([a - b for a, b in zip(mine, other)], 0.01 * float(np.concatenate(other).mean()))))
        strong = [rc.opponent(frame, "strong") for _, frame in cells]
        print(e210r._line(f"beside, H - strong tier with TabPFN (ADR 0028), best by run {sorted({n for n, _ in strong})}",
                          rc.verdict([a - b for a, (_, b) in zip(own, strong)], 0.01 * float(np.concatenate([b for _, b in strong]).mean()))))
    bar_call = "supported" if to_bar.count("better") == 4 else "refuted" if to_bar.count("better") == 0 else "mixed"
    print(f"\nE190's RULE, H AGAINST THE BAR over 4 variants: {rc.tally(to_bar)} -> {bar_call}")
    print(f"E210's RULE, H AGAINST TabPFN v2 over 4 variants: {rc.tally(to_tabpfn)} -> {e210r.study_call(to_tabpfn)} "
          f"(margin 1% of TabPFN's mean)")
    return bar_call, e210r.study_call(to_tabpfn)


def read() -> None:
    if e219.MACHINE != "gorgona8":
        sys.exit("the read runs on gorgona8, which leads the store and holds medusa1's copy, E190's runs and every TabPFN file")
    bind(E219)
    if not OUTCOME.search(hsr.committed_ticket()):
        sys.exit("the read refuses: E219's read comes first (ticket 106 at HEAD holds no Outcome; ticket 109, order)")
    frames = found(E219, False) | found(E222, False)
    assert sorted(frames) == sorted(EVERY), sorted(frames)
    tabpfn_checks(frames)
    standing(frames)


def selftest() -> None:
    """On fabricated runs (``h_sentinel_report.fabricate``) of all twelve cells, the machine set to gorgona8 (its own
    cells under ``<state>/results``, medusa1's copy under ``<state>/medusa1/results``), then to medusa1 (its own seed-13
    cells only); no real run or file is opened."""
    global E219, E222
    kept = (E219, E222, e219.STATE, e219.RECORDED_ROOT, e219.MACHINE, e219.EXPERIMENT, e219.UNITS, hsr.TICKET, run.E190_STATE, run.E210_STATE)
    assert OUTCOME.search("x\n## Outcome (read once)\n") and not OUTCOME.search("## Note\n### Outcome\n  ## Outcome\n")
    assert len(EVERY) == 12 and sorted(E219[2]["gorgona8"] + E222[2]["gorgona8"] + E222[2]["medusa1"]) == sorted(EVERY) and not E219[2]["medusa1"]
    assert e210run.MACHINE == run.RECORDED_HOST, e210run.MACHINE  # tabpfn_dir reads each seed's TabPFN host from here
    printed = io.StringIO()
    quiet = contextlib.redirect_stdout(printed)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        e219.RECORDED_ROOT, e219.MACHINE = root / "recorded", "gorgona8"
        run.E190_STATE, run.E210_STATE = root / "recorded" / e219.GAS[0], root / "recorded" / "trident-2026-12-06-wide-tabpfn"
        E219 = (root / "e219", E219[1], E219[2], E219[3])
        E222 = (root / "e222", E222[1], E222[2], E222[3])
        for study in (E219, E222):
            bind(study)
            hsr.fabricate(root, [unit for units in study[2].values() for unit in units])  # recorded K runs under E190's state
        for variant in e190.VARIANTS:  # seed 13 as gorgona8 holds it: E210's medusa1 run and the cell, both copies
            for source, target in ((run.E190_STATE / "results" / f"{variant}_s13_K", run.E210_STATE / "medusa1" / "results"),
                                   (root / "e222" / "results" / f"{variant}_s13_{run.ARM}", root / "e222" / "medusa1" / "results")):
                target.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source), str(target))
        with quiet:
            assert sorted(found(E222, partial=True, store=False)) == sorted(E222[2]["gorgona8"] + E222[2]["medusa1"])
            # gorgona8's chain starts its round 2 on this line's gorgona8 count, the first key
            assert "checks passed: 8 cells ({'gorgona8': 4, 'medusa1': 4})" in printed.getvalue()
            results = gate()
        assert all(all(r) for group in results.values() for r in group.values()), results
        assert [len(results[m]["loss epoch"]) for m in ("medusa1", "gorgona8")] == [4, 4], results
        moved = next((root / "e222" / "results").glob("gas-drift_40nan_s7_*/*/r/metrics/raw_fold_metrics.csv"))
        pd.read_csv(moved).assign(**{hsr.EPOCHS["loss"]: 201}).to_csv(moved, index=False)
        with quiet:
            results = gate()  # the moved epoch shows in gorgona8's group only, as a count
        assert all(all(r) for r in results["medusa1"].values()) and results["gorgona8"]["loss epoch"].count(False) == 1, results
        with quiet:
            frames = found(E219, partial=True, store=False) | found(E222, partial=True, store=False)
        assert sorted(frames) == sorted(EVERY)
        for (variant, seed), frame in frames.items():
            for m in ("impute_score", "rmse_num_z", "mae_num_z"):
                frame[f"{P}/baseline/missforest/{m}"] = 1.5  # the strong tier the runs log
            out = tabpfn_dir(seed)
            out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"fold": frame["fold"], **{key: frame[key] for key in NAIVE}, f"{e210r.TABPFN}/fit_seconds": 100.0,
                          **{f"{e210r.TABPFN}/{m}": 1.2 for m in ("impute_score", "rmse_num_z", "mae_num_z")}}
                         ).to_csv(out / f"{variant}_s{seed}.csv", index=False)
        assert {tabpfn_dir(s).parent.name for s in (42, 7, 13)} == {"medusa1", "trident-2026-12-06-wide-tabpfn"}
        with quiet:
            tabpfn_checks(frames)
            calls = standing(frames)  # H about 0.73 against a bar at 1.0, missForest 1.5 and TabPFN 1.2
        assert calls == ("supported", "decoder ahead"), calls
        for (variant, seed) in EVERY:
            path = tabpfn_dir(seed) / f"{variant}_s{seed}.csv"
            pd.read_csv(path).assign(**{f"{e210r.TABPFN}/impute_score": 0.5}).to_csv(path, index=False)
        with quiet:
            calls = standing(frames)
        assert calls == ("supported", "TabPFN ahead"), calls
        for worse in ((e190.VARIANTS[0],), e190.VARIANTS):  # H raised above the bar's 1.0: on one variant, then on all
            raised = {k: f.assign(**{f"{P}/impute_score": f[f"{P}/impute_score"] + 0.8}) if k[0] in worse else f for k, f in frames.items()}
            with quiet:
                calls = standing(raised)
            assert calls[0] == ("mixed" if len(worse) == 1 else "refuted"), (worse, calls)
        off =tabpfn_dir(7) / "gas-drift_60nan_s7.csv"
        pd.read_csv(off).assign(**{NAIVE[1]: lambda f: f[NAIVE[1]] + 1e-6}).to_csv(off, index=False)
        try:
            tabpfn_match("gas-drift_60nan", 7, frames[("gas-drift_60nan", 7)])
        except AssertionError:
            pass
        else:
            raise AssertionError("a TabPFN file on other cells passed")
        # medusa1's view of the same files: its state holds its own cells, E210's state its runs and TabPFN files, and
        # seed 7's recorded run is not on its disk
        e219.MACHINE = "medusa1"
        run.E190_STATE, run.E210_STATE = root / "absent", run.E210_STATE / "medusa1"
        E222 = (root / "e222" / "medusa1", E222[1], E222[2], E222[3])
        with quiet:
            mine = found(E222, partial=True, store=False)
            results = gate()
            tabpfn_checks(mine)
        assert sorted(mine) == sorted(E222[2]["medusa1"]) and len(results["medusa1"]["loss epoch"]) == 4 and results["gorgona8"] == {}, results
    E219, E222 = kept[0], kept[1]
    e219.STATE, e219.RECORDED_ROOT, e219.MACHINE, e219.EXPERIMENT, e219.UNITS, hsr.TICKET, run.E190_STATE, run.E210_STATE = kept[2:]
    print("selftest passed: the Outcome guard; 12 units (E219's 4 and this study's 8); each seed's TabPFN host the host of its recorded K run; on fabricated cells, as gorgona8, "
          "the checks find this study's 8 (seed 7's under <state>/results, seed 13's under <state>/medusa1/results with "
          "its recorded run under E210's medusa1 copy) and print gorgona8's count first, as its chain's round-2 gate reads "
          "it, the gate groups medusa1 and gorgona8, both equal, and counts a "
          "moved epoch in gorgona8's group without stopping, the twelve runs assemble across both states, E210's TabPFN "
          "files match by the mean fill on both populations, E190's block reads H as the headline beside K and KC, the "
          "calls come out supported and decoder ahead, then TabPFN ahead, the bar's call mixed with H raised on one "
          "variant and refuted on all four, and a TabPFN file on other cells is refused; as medusa1, the checks find "
          "seed 13's 4, the gate holds 4 in medusa1's group and none in gorgona8's, and seed 13's TabPFN files match")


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
