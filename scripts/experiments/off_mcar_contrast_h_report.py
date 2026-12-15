"""E224's checks, gate, CPU cells and one read (docs/tickets/imputation-protocol/111-off-mcar-contrast-h.md): E196's
question (ticket 85) at H. On ``kr-vs-kp``'s four MAR gap draws and their controls, is MAR's effect on the downstream
standing of the default's fill lower on the first draw than on the three later ones, the fill being the run's
headline at H (the loss checkpoint, no calibration)?

    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_h_report.py --checks [--partial]  # no score
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_h_report.py --gate               # no score
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_h_report.py --jobs               # "variant seed": run finished, CSV missing
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_h_report.py run <variant> <seed> # one CPU cell, CSV under <state>/utility/csv
    QUEUE_STATE=<any>   uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_h_report.py --selftest           # fabricated runs and cells only
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_h_report.py --tally              # the one read, gorgona8

E196's reader (``off_mcar_contrast.py``) and E192's cells (``off_mcar_utility.py``) are imported first, unchanged, as
E196 imported them; then this study's runner, whose ``bind`` moves E192's runner to this study's state and arm, and
``bind`` here moves the CSV directory (``OUT``) off E196's, so a cell reads this study's H runs and writes its own CSV.
``--checks`` and ``--gate`` are E219's (``h_sentinel_report``) on the 72 cells against E196's recorded K runs;
``--gate`` also runs E196's pair gate (both variants of a pair logged one configuration, every fold ledger present)
and exits 1 when no cell is finished or the pair gate fails. ``run`` refuses a cell whose one finished run is not H on
its recorded configuration. ``--tally`` refuses a partial set, failed checks, a failed pair gate and a cell computed
before its run's last fold ledger, then prints E196's lines (``off_mcar_contrast.report``, its measure, rule, secondary
and beside lines), relabelled "E224" and with the fill named H, the read E196 printed (from ticket 85 at HEAD) beside
with no test, and the imputation side at H. Run from the checkout root.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

# first: E196's reader, which imports E196's runner (repointing E192's) and then E192's cells (binding OUT to E196's
# csv); only then this study's runner, whose bind moves E192's runner off E196's state
from scripts.experiments import off_mcar_contrast as e196r  # noqa: E402, I001
from scripts.experiments import off_mcar_contrast_run as e196  # noqa: E402  (already imported by e196r: its mechanisms and draws)
from scripts.experiments import off_mcar_utility as ou  # noqa: E402
from scripts.experiments import off_mcar_contrast_h_run as run  # noqa: E402
from scripts.experiments import h_sentinel_report as hsr  # noqa: E402
from scripts.experiments import h_sentinel_run as e219  # noqa: E402
from scripts.experiments import off_mcar_utility_run as e192  # noqa: E402
from scripts.experiments import report_common as rc  # noqa: E402
from scripts.experiments import sliced_utility as u  # noqa: E402

TICKET = "docs/tickets/imputation-protocol/111-off-mcar-contrast-h.md"
E196_TICKET = "docs/tickets/imputation-protocol/85-off-mcar-contrast.md"
E196_OUT = run.E196_STATE / "utility" / "csv"
assert e196r.OUT == ou.OUT == E196_OUT and ou.CELLS == run.UNITS, "imported in the wrong order"
# E196's printed primary (ticket 85, "The read, unedited"); its fill was the headline of that run: K at 20 and 40nan,
# KC at 60nan, on the same trajectory as this study's H
E196_PRIMARY = "- -0.0097 [-0.0183, -0.0011] (NB [-0.0295, +0.0101]), by seed -0.0137, +0.0024, -0.0178 -> not settled"
# the gate's lines the read's "same trajectories" wording rests on, with the cell counts they must cover (exact equality)
SAME_TRAJECTORY = {"loss epoch": 72, "induced epoch": 72, "K beside": 72, "KC beside (40nan and above)": 24}
CHAIN = ROOT / "scripts" / "experiments" / "off_mcar_contrast_h_chain.sh"
# Nothing here opens a recorded run's ``tracking/`` files (ticket 111, "What is already seen"): E196's runs are read only
# through h_sentinel_report (hyperparameters.json and raw_fold_metrics.csv for the gate's counts).


def bind(state: Path) -> None:
    """This study's runner bound to ``state``, E219's report to this ticket, and the CSV directory to ``state``'s."""
    run.bind(state)
    hsr.TICKET = TICKET
    ou.OUT = e196r.OUT = state / "utility" / "csv"
    u.STATES = {state: run.VARIANTS}  # a lookup only: ``ou._fill`` reads e192.run_dir
    assert ou.OUT != E196_OUT and e192.STATE == state and e192.ARM == run.ARM == "default"


bind(e219.STATE)


def csv(variant: str, seed: int) -> Path:
    return ou.OUT / f"{variant}_s{seed}.csv"


def cell(variant: str, seed: int) -> None:
    """One CPU cell on the H run's fold ledgers: its one finished run, checked to be H on the recorded configuration."""
    runs = e219.finished(variant, seed)
    assert len(runs) == 1 and runs[0] == e192.run_dir(variant, seed), (variant, seed, len(runs))
    e219.check_configuration(json.loads((runs[0] / "hyperparameters.json").read_text()), variant, seed)
    ou.cell(variant, seed)


def jobs() -> None:
    for variant, seed in ou.CELLS:
        if e192.run_dir(variant, seed) is not None and not csv(variant, seed).exists():
            print(variant, seed)


def gate() -> int:
    """No score: E219's equality counts against E196's recorded runs (never block) and E196's pair gate."""
    found = hsr.gate()
    pairs = e192.gate()
    if not found:
        print("refused: no finished cell to gate")
        return 1
    return pairs


def relabel(text: str) -> str:
    """E196's printed lines as this study's: its labels "E196" to "E224", the fill named K (the CSV's column, the
    run's headline) to H. Nothing else changes."""
    lines = []
    for line in text.splitlines():
        if line.startswith("## E196: "):
            line = "## E224, ticket 85's measure and rule at H: " + line.removeprefix("## E196: ")
        elif line.startswith("E196: "):
            line = "E224: " + line.removeprefix("E196: ")
        lines.append(line.replace("F1(K)", "F1(H)").replace(", K+ind ", ", H+ind ").replace(", K ", ", H "))
    out = "\n".join(lines)
    assert "E196" not in out and "F1(K)" not in out and ", K " not in out, "a label was left"
    return out


def downstream(data: pd.DataFrame) -> str:
    """E196's report on the 72 cells' rows, relabelled; returns the primary's call."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        call = e196r.report(data)
    print(relabel(printed.getvalue()))
    return call


def e196_read() -> str:
    """E196's printed downstream lines, from ticket 85 at HEAD: from its "## E196:" header to its imputation side."""
    text = subprocess.run(["git", "show", f"HEAD:{E196_TICKET}"], capture_output=True, text=True, cwd=ROOT, check=True).stdout
    start = text.index("## E196: macro-F1")
    block = text[start:text.index("### Beside, the imputation side", start)].rstrip()
    assert E196_PRIMARY in block.splitlines() and block.count("\n- ") == 19, "ticket 85's read is not as copied"
    return block


def tally(store: bool = True) -> int:
    if store and e219.MACHINE != "gorgona8":
        sys.exit("the read runs on gorgona8, which leads the store")
    missing = [f"{v}_s{s}" for v, s in ou.CELLS if not csv(v, s).exists()]
    if missing:
        print(f"incomplete: {len(missing)} of {len(ou.CELLS)} cells are not computed")
        return 1
    hsr.checks(partial=False, store=store)  # exits or raises on a missing run, a non-H run, a null or the store
    if e192.gate():
        print("refused: the runs' gate failed")
        return 1
    stale = [f"{v}_s{s}" for v, s in ou.CELLS if csv(v, s).stat().st_mtime < e196r._ledgers(v, s)]
    assert not stale, f"cells computed before their run's last fold ledger: {stale}"
    print("### The equality gate against E196's recorded runs (counts only, never blocking)")
    trajectory = {check: found for check, found in hsr.gate().items() if check in SAME_TRAJECTORY}
    differing = sum(found.count(False) for found in trajectory.values())
    same = differing == 0 and {check: len(found) for check, found in trajectory.items()} == SAME_TRAJECTORY
    print()
    downstream(pd.concat([pd.read_csv(csv(v, s)) for v, s in ou.CELLS], ignore_index=True))
    print("\n### Beside, no test against the above: E196's read as printed (ticket 85), the headline of each recorded run as its fill "
          "(K at 20 and 40nan, KC at 60nan, " + ("the same trajectories as these H runs by the gate" if same else
          f"trajectories not shown the same: {differing} failing counts in the gate's epoch, K-beside and KC-beside lines above")
          + "); never pooled, never differenced")
    print(e196_read())
    print("(end of E196's lines: its fill was K at 20 and 40nan and KC at 60nan; no test against E224's lines)")
    print("\n### Beside, the imputation side: H's induced impute_score minus the bar's best baseline, 15 fold pairs, margin 1% of the bar")
    standing = {variant: ou._standing(variant) for variant in run.VARIANTS}
    for mechanism in e196.MECHANISMS:
        print(f"{mechanism}: {rc.tally(call for variant, (call, _) in standing.items() if ('_marfctl' in variant) == (mechanism == 'marfctl'))}")
    return 0


# ---- selftest ---------------------------------------------------------------------------------------------------


def _not_settled() -> pd.DataFrame:
    """Draw 1's MAR fill lowered on two seeds and raised on the third: the mean below zero, one seed against it."""
    data = e196r._fabricated(0.0)
    hit = (data["fill"] == "K") & ~data["variant"].str.contains("_marfctl") & (data["variant"].map(e196.draw) == 1)
    data.loc[hit, "macro_f1"] += data.loc[hit, "seed"].map({4409: -0.03, 8243: 0.03, 4673: -0.03})
    return data


def _fabricate(root: Path) -> None:
    """E219's fabricated runs for the 72 units, the recorded ones made E196's: impute_score only (``kr-vs-kp`` has no
    numerical column), no calibration at 40nan; the H runs given their five fold ledgers."""
    hsr.fabricate(root, run.UNITS)
    for variant, seed in run.UNITS:
        recorded = run.RECORDED / "results" / f"{variant}_s{seed}_K" / variant / "r"
        frame = pd.read_csv(recorded / "metrics" / "raw_fold_metrics.csv")
        frame = frame.drop(columns=[c for c in map(str, frame.columns) if c.endswith(("/rmse_num_z", "/mae_num_z"))])
        if e219.level_of(variant) == 40:
            frame[f"{hsr.P}/impute_score"] = frame[f"{hsr.P}/uncalibrated/impute_score"]
            hyper = json.loads((recorded / "hyperparameters.json").read_text())
            (recorded / "hyperparameters.json").write_text(json.dumps({**hyper, "DECODE_CALIBRATION": "none"}))
        frame.drop(columns=[c for c in map(str, frame.columns) if "/uncalibrated/" in c and e219.level_of(variant) != 60]).to_csv(recorded / "metrics" / "raw_fold_metrics.csv", index=False)
        ledgers = e219.finished(variant, seed)[0] / "imputation"
        ledgers.mkdir()
        for fold in range(1, 6):
            (ledgers / f"imputation_fold_{fold}_cells.csv").write_text("population\n")
            os.utime(ledgers / f"imputation_fold_{fold}_cells.csv", (time.time() - 3600, time.time() - 3600))


def _refuses(error: type[BaseException], text: str = "") -> bool:
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            code = tally(store=False)
    except error as raised:
        return text in str(raised)
    return code == 1 and text in printed.getvalue()


def selftest() -> None:
    """E196's rule at H on fabricated cells (confirmed, reversed, equivalent, not settled), the relabelling, the
    configuration check's per-level calibration, the checks, the gate and every refusal of the read on 72 fabricated
    runs; no real run or CSV is opened (ticket 85's committed text is, for E196's printed read)."""
    kept = (e219.STATE, run.RECORDED)
    quiet = contextlib.redirect_stdout(io.StringIO())
    for effect, expected in ((-0.03, "better"), (0.03, "worse"), (0.0, "equivalent")):
        with quiet:
            assert downstream(e196r._fabricated(effect)) == expected, effect
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        assert downstream(_not_settled()) == "none"
    out = printed.getvalue()
    assert out.startswith("## E224, ticket 85's measure and rule at H: ") and "\nE224: not settled" in out and "F1(H) − F1(missing)" in out
    assert out.count(", H ") == 8 and out.count(", H+ind ") == 8 and "E196" not in out
    try:
        relabel("## E196: x\nnot E196's")
    except AssertionError:
        pass
    else:
        raise AssertionError("a label left as E196 passed")
    assert e196_read().splitlines()[0].startswith("## E196: macro-F1")
    # the chain's freeze names every scripts module this report (and so the runner) loads
    chain = CHAIN.read_text()
    loaded = sorted(Path(str(m.__file__)).resolve().relative_to(ROOT) for n, m in sys.modules.items()
                    if (n == "scripts" or n.startswith("scripts.")) and m.__file__)
    frozen = chain[chain.index('FROZEN="') + 8:]
    frozen = frozen[:frozen.index('"')]
    for name, value in re.findall(r"^(E|Q|RUNNER|REPORT)=(\S+)$", chain, re.M):
        frozen = frozen.replace(f"${name}/", f"{value}/").replace(f"${name} ", f"{value} ")
    named = set(frozen.split())
    unfrozen = [str(path) for path in loaded if str(path) not in named]
    assert len(loaded) > 25 and not unfrozen, f"modules missing from the chain's FROZEN: {unfrozen}"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        run.RECORDED = root / "recorded"
        bind(root / "state")
        _fabricate(root)
        assert ou.OUT == root / "state" / "utility" / "csv" and not ou.OUT.exists()
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            assert len(hsr.checks(partial=True, store=False)) == 72
            results = hsr.gate()
            assert gate() == 0
        assert "checks passed: 72 cells ({'gorgona8': 72, 'medusa1': 0})" in printed.getvalue()
        assert all(all(found) for found in results.values()) and len(results["loss epoch"]) == 72, results
        assert len(results["KC beside (40nan and above)"]) == 24, "KC beside where E196 calibrated: 60nan only"
        # the configuration check per level: E196 recorded no calibration at 40nan, gaps at 60nan
        for variant, level in (("kr-vs-kp_marfd2_40nan", "gaps"), ("kr-vs-kp_marfctl_60nan", "none")):
            path = e219.recorded_run(variant, 4409) / "hyperparameters.json"
            good = path.read_text()
            path.write_text(json.dumps({**json.loads(good), "DECODE_CALIBRATION": level}))
            try:
                run.check_configuration(json.loads((e219.finished(variant, 4409)[0] / "hyperparameters.json").read_text()), variant, 4409)
            except AssertionError:
                pass
            else:
                raise AssertionError(f"{variant} recorded with {level} passed")
            path.write_text(good)
        moved = e219.finished("kr-vs-kp_marf_40nan", 8243)[0] / "metrics" / "raw_fold_metrics.csv"
        epochs = moved.read_text()
        pd.read_csv(moved).assign(**{hsr.EPOCHS["loss"]: 201}).to_csv(moved, index=False)
        with quiet:
            assert [found.count(False) for found in hsr.gate().values()][:2] == [1, 1] and gate() == 0  # counted, never blocks
        moved.write_text(epochs)
        # the CPU cell's guard: one finished run, H on its recorded configuration; ``ou.cell`` replaced by a recorder
        reached: list[tuple[str, int]] = []
        kept_cell = ou.cell
        ou.cell = lambda variant, seed: reached.append((variant, seed))
        try:
            cell("kr-vs-kp_marfd2_40nan", 4673)
            assert reached == [("kr-vs-kp_marfd2_40nan", 4673)], reached
            hyper = e219.finished("kr-vs-kp_marfd2_40nan", 4673)[0] / "hyperparameters.json"
            good = hyper.read_text()
            hyper.write_text(json.dumps({**json.loads(good), "DECODE_CHECKPOINT": "induced"}))
            for refused in ("a non-H run", "a second finished run"):
                try:
                    cell("kr-vs-kp_marfd2_40nan", 4673)
                except AssertionError:
                    pass
                else:
                    raise AssertionError(f"cell() ran on {refused}")
                hyper.write_text(good)
                second = e219.finished("kr-vs-kp_marfd2_40nan", 4673)[0].parent / "r2" / "metrics"
                second.mkdir(parents=True, exist_ok=True)
                (second / "cv_summary.json").write_text("{}")
            assert len(e219.finished("kr-vs-kp_marfd2_40nan", 4673)) == 2 and reached == [("kr-vs-kp_marfd2_40nan", 4673)]
            shutil.rmtree(second.parent)
        finally:
            ou.cell = kept_cell
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            jobs()
        assert len(printed.getvalue().splitlines()) == 72, "every finished run without its CSV is a job"
        # the read's refusals, in its order: partial set, a non-H run, a missing ledger (pair gate), a stale cell
        assert _refuses(SystemExit, "incomplete: 72 of 72")
        data = e196r._fabricated(-0.03)
        ou.OUT.mkdir(parents=True)
        for variant, seed in run.UNITS:
            data[(data["variant"] == variant) & (data["seed"] == seed)].to_csv(csv(variant, seed), index=False)
        hyper = e219.finished("kr-vs-kp_marfctld3_20nan", 4673)[0] / "hyperparameters.json"
        good = hyper.read_text()
        hyper.write_text(json.dumps({**json.loads(good), "DECODE_CHECKPOINT": "induced"}))
        assert _refuses(AssertionError, "kr-vs-kp_marfctld3_20nan")  # check_configuration names the cell
        hyper.write_text(good)
        ledger = e219.finished("kr-vs-kp_marfd4_60nan", 8243)[0] / "imputation" / "imputation_fold_3_cells.csv"
        ledger.rename(ledger.with_suffix(".away"))
        assert _refuses(SystemExit, "refused: the runs' gate failed")
        with quiet:
            assert gate() == 1, "a missing fold ledger fails the pair gate and --gate's exit"
        ledger.with_suffix(".away").rename(ledger)
        old = csv("kr-vs-kp_marf_60nan", 4409)
        os.utime(old, (time.time() - 7200, time.time() - 7200))
        assert _refuses(AssertionError, "computed before their run's last fold ledger")
        os.utime(old)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            assert tally(store=False) == 0
        read = printed.getvalue()
        assert "the same trajectories as these H runs by the gate" in read and "(end of E196's lines: its fill was K" in read
        assert "\nE224: confirmed: MAR's effect on the fill's standing is lower on draw 1 than on draws 2 to 4" in read
        mine = read[read.index("## E224, "):read.index("### Beside, no test against the above")]
        assert "E196" not in mine and E196_PRIMARY in read and read.count("\nmarf: ") == 1 and read.count("\nmarfctl: ") == 1
        pd.read_csv(moved).assign(**{hsr.EPOCHS["loss"]: 201}).to_csv(moved, index=False)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            assert tally(store=False) == 0
        assert "trajectories not shown the same: 1 failing counts" in printed.getvalue(), "a moved epoch kept the same-trajectory wording"
        moved.write_text(epochs)
        csv("kr-vs-kp_marfctld4_40nan", 4673).unlink()
        assert _refuses(SystemExit, "incomplete: 1 of 72")
    run.RECORDED = kept[1]
    bind(kept[0])
    print("selftest passed: E196's rule at H on fabricated cells: confirmed, reversed, equivalent, not settled (one seed against the "
          "other two); E196's labels relabelled E224 and its fill H, none left; E196's printed read found in ticket 85 at HEAD; on 72 "
          "fabricated runs the checks (72 on gorgona8) and the gate all equal, KC beside on the 24 cells at 60nan only, a moved epoch "
          "counted without blocking; the configuration check refuses gaps recorded at 40nan and none at 60nan; the read refuses a "
          "partial set, a non-H run, a missing fold ledger (pair gate, and --gate exits 1) and a stale cell, then reads 72 cells, "
          "prints confirmed and the same trajectories, and with a moved epoch prints them not shown the same; run refuses a "
          "non-H run and a second finished run and reaches the cell otherwise; --jobs lists 72; the chain's FROZEN names every "
          "scripts module loaded")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv in (["--checks"], ["--checks", "--partial"]):
        hsr.checks(partial=argv == ["--checks", "--partial"])
    elif argv == ["--gate"]:
        raise SystemExit(gate())
    elif argv == ["--jobs"]:
        jobs()
    elif argv[:1] == ["run"] and len(argv) == 3:
        cell(argv[1], int(argv[2]))
    elif argv == ["--selftest"]:
        selftest()
    elif argv == ["--tally"]:
        raise SystemExit(tally())
    else:
        sys.exit(__doc__)
