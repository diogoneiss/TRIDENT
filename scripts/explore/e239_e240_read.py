"""E239's and E240's reads (ticket imputation-protocol/121), as Markdown.

    uv run --python 3.11 python -B scripts/explore/e239_e240_read.py ablation [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e239_e240_read.py gas-drift <1|2> [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e239_e240_read.py --selftest

``ablation`` (E239): B2 (``e236-b2-b2``, reused) against each one-key arm on Block 2, folds paired on (seed, fold).
``gas-drift 1`` (E240): B2 (``e240-b2``) against the bar, missForest, strong_live and TabPFN v2, the single classics
beside; ``gas-drift 2``: against MaCoDE and ReMasker only, repeating no call of the first read.

Calls on ``impute_score`` only, E236's tally rule (``e236_read.tally_call``) over the study's whole variant count.
Each read happens once: while a cell or item is open, or anything fails a check (ledgers, configuration, folds,
mean/mode against B2's own at rel tol 1e-6, protocol flags, a score that is not finite, fewer than 15 fold pairs), only
the coverage is printed and the exit code is 3. A FAILED cell or a mismatching CSV therefore stops the read until the
user decides and the ticket is amended. No coverage line shows a score (a mean/mode mismatch shows mean/mode values).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.explore.e236_baselines import BASELINES, label  # noqa: E402
from scripts.explore.e236_read import (  # noqa: E402
    BLOCKS,
    DASH,
    LIVE,
    MCAR,
    SEEDS,
    Arm,
    Pair,
    _every,
    _fake_run,
    _group,
    _num,
    _pct,
    _values,
    attach,
    compare,
    counts,
    grid,
    last_status,
    level_of,
    load_arm,
    population_of,
    tally_call,
)
from scripts.explore.e238_read import _fake_csv, _fake_fills, _item_open, _protocol, rival_dist, unreadable  # noqa: E402
from scripts.explore.offline_mean_mode_check import check  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown  # noqa: E402

B2, V2 = "e236-b2-b2", "e236-b2-v2"
ARMS: dict[str, tuple[str, object, str]] = {  # arm -> the key it changes, to what, the component the call is about
    "e239-norow": ("MASK_RULE", "dynamic", "per-row mask rates"),
    "e239-nople": ("NUMERICAL_EMBEDDING", "linear", "the piecewise-linear embedding"),
    "e239-nogelu": ("ACTIVATION", "relu", "GELU"),
    "e239-pre": ("EPOCHS_PRE", 300, "leaving pre-training out"),
}
# Where an arm ran when not under its own name (ticket 121, amended 2026-12-22): fresh names, so no earlier job's output mixes in.
RAN_AS = {"e239-nogelu": ("e239-nogelu-medusa1",), "e239-pre": ("e239-pre-medusa1", "e239-pre-slurm")}
VERDICT = {"supported": "SUPPORTED: {} helps", "refuted": "REFUTED: B2 is better without {}",
           "mixed": "MIXED: no detectable effect of {}"}
GAS_B2 = "e240-b2"
GAS = tuple(f"gas-drift_{level}" for level in MCAR)
# medusa1 finished one TabPFN v2 item before its card dropped; every other item ran on the cluster (ticket 121).
LOCAL_ITEMS = frozenset({("tabpfn", "gas-drift_40nan", 7001)})
RIVALS = {1: ("tabpfn",), 2: ("macode", "remasker")}
NAMES = {"tabpfn": "TabPFN v2", "macode": "MaCoDE", "remasker": "ReMasker", "bar": "the bar", "missforest": "missForest",
         "strong_live": "strong_live", "impute_score": "impute_score", "mae_num_z": "MAE (z)", "rmse_num_z": "RMSE (z)",
         "dist_score": "dist_score", "seconds": "training seconds"}
STANDING = {"supported": "SUPPORTED (B2 ahead)", "refuted": "REFUTED (B2 behind)", "mixed": "MIXED (no call either way)"}
MEASURES = ("impute_score", "mae_num_z", "rmse_num_z", "dist_score")
GAPS = ("Gap = (A − B) / B of paired fold means (negative: A ahead); better / none / worse = variants whose "
        "Nadeau–Bengio 95% interval (15 fold pairs, test/train 1/4) says better / none / worse for A.")
RULE = ("Rule (E236's tally, over {} variants): supported if A is better on at least half and worse on at most one; "
        "refuted if worse on more than better; mixed otherwise.")
Runs = Mapping[tuple[str, int], Path]


def run_problem(run: Path | None) -> str | None:
    """Why a run cannot be read: absent, or without its ledgers (the cluster's results arrive by sync)."""
    if run is None:
        return "no finished run"
    if len(list((run / "imputation").glob("imputation_fold_*_cells.csv"))) != 5:
        return "not five ledgers"
    return None if (run / "metrics" / "per_column_imputation.csv").exists() else "no per-column table"


def config_changes(run: Path, reference: Path) -> dict[str, tuple[object, object]]:
    """Recorded hyperparameters that differ, reference value first; a key one side never recorded reads "absent"."""
    mine, theirs = (json.loads((path / "hyperparameters.json").read_text()) for path in (run, reference))
    return {key: (theirs.get(key, "absent"), mine.get(key, "absent")) for key in sorted(set(mine) | set(theirs))
            if mine.get(key, "absent") != theirs.get(key, "absent")}


def arm_runs(root: Path, experiment: str) -> tuple[dict[tuple[str, int], Path], dict[str, str], set[tuple[str, int]]]:
    """An arm's finished runs and last statuses over every directory it ran in, and the cells with a run in two of them."""
    runs: dict[tuple[str, int], Path] = {}
    status: dict[str, str] = {}
    twice: set[tuple[str, int]] = set()
    for source in RAN_AS.get(experiment, (experiment,)):
        found = finished_runs(root, source)
        twice |= set(runs) & set(found)
        runs |= found
        status |= last_status(root, source)
    return runs, status, twice


def arm_folds(root: Path, experiment: str, wanted: Sequence[str]) -> Arm:
    parts: dict[str, list[pd.DataFrame]] = {}
    for source in RAN_AS.get(experiment, (experiment,)):
        for v, frame in load_arm(root, source, wanted).items():
            parts.setdefault(v, []).append(frame)
    return {v: pd.concat(frames, ignore_index=True) for v, frames in parts.items()}


def _closing(problems: Sequence[str]) -> str:
    return (f"- **NOT READ: {len(problems)} problems:** {'; '.join(problems)}. Ticket 121 reads a study once, when all of it "
            "is in; a FAILED cell or an excluded CSV is the user's decision and a ticket amendment first.")


def _pair_problems(pairs: Mapping[str, Mapping[str, Pair]], wanted: Sequence[str]) -> list[str]:
    """Variants a call cannot use (fewer than 15 fold pairs, or a gap that is not finite); names and counts only."""
    return [f"against {name}: {why}" for name, found in pairs.items() for why in unreadable(found, wanted)]


# --- E239 ---------------------------------------------------------------------------------------------------------


def ablation_coverage(root: Path, wanted: Sequence[str]) -> tuple[list[str], list[str]]:
    cells = [(v, s) for v in wanted for s in SEEDS]
    reference = finished_runs(root, B2)
    lines, problems = [], []
    for experiment in (B2, V2, *ARMS):
        runs, status, twice = arm_runs(root, experiment)
        bad: dict[str, str] = {}
        changes: set[str] = set()
        for v, s in cells:
            run, last = runs.get((v, s)), status.get(f"{v}_s{s}")
            why = run_problem(run)
            if experiment in ARMS and last != "done":  # E236's own cells were read complete already
                why = last or "not started"
            if (v, s) in twice:
                why = "finished in two directories"
            if why is None and run is not None and experiment != B2 and (v, s) in reference:
                found = config_changes(run, reference[(v, s)])
                changes.add(", ".join(f"{key} {old} → {new}" for key, (old, new) in found.items()) or "nothing")
                if experiment in ARMS:
                    key, value, _ = ARMS[experiment]
                    if set(found) != {key} or found[key][1] != value:
                        why = f"configuration differs from B2's in {sorted(found) or 'nothing'}, expected {key} alone"
            if why:
                bad[f"{v}_s{s}"] = why
        ran = f" (as {', '.join(RAN_AS[experiment])})" if experiment in RAN_AS else ""
        lines.append(f"- `{experiment}`{ran}: {len(cells) - len(bad)} / {len(cells)} cells ready. Not ready: "
                     + (", ".join(f"{cell} ({why})" for cell, why in bad.items()) or "none") + "."
                     + (f" Recorded configuration against B2's: {'; '.join(sorted(changes))}." if changes else ""))
        problems += [f"{len(bad)} cells of `{experiment}`"] if bad else []
    return lines, problems


def _measure(a: Arm, b: Arm, metric: str) -> dict[str, Pair]:
    return compare(a, "model", b, "model", metric)


def _with_seconds(arm: Arm) -> Arm:
    return {v: frame.assign(**{"model/seconds": frame["seconds"]}) for v, frame in arm.items()}


def render_ablation(root: Path, wanted: Sequence[str] | None = None) -> tuple[str, bool]:
    wanted = list(wanted or grid(2, BLOCKS[2]))
    out = ["# E239 · B2 one component at a time on Block 2 (ticket 121)",
           "Not held out: B2 was chosen on Block 2 and every table here has been read. The study explains B2 and chooses "
           "nothing; one change at a time does not measure interactions.", GAPS]
    lines, problems = ablation_coverage(root, wanted)
    if problems:
        return "\n\n".join([*out, "## 1. Coverage", "\n".join([*lines, _closing(problems)])]) + "\n", False
    arms = {experiment: _with_seconds(arm_folds(root, experiment, wanted)) for experiment in (B2, V2, *ARMS)}
    scores = {arm: _measure(arms[B2], arms[arm], "impute_score") for arm in ARMS}
    beside = _measure(arms["e239-pre"], arms[V2], "impute_score")
    if problems := _pair_problems({**scores, f"{V2} (A = e239-pre)": beside}, wanted):
        return "\n\n".join([*out, "## 1. Coverage", "\n".join([*lines, _closing(problems)])]) + "\n", False
    out += ["## 1. Coverage", "\n".join([*lines, f"- Every comparison has its {5 * len(SEEDS)} fold pairs on every variant."])]

    calls = []
    for arm, (key, value, component) in ARMS.items():
        better, none, worse = counts(scores[arm])
        calls.append(f"- **B2 against `{arm}` (`{key}={value}`): {VERDICT[tally_call(better, worse, len(wanted))].format(component)}**, "
                     f"better / none / worse {better} / {none} / {worse} of {len(wanted)}")
    out += ["## 2. Calls (impute_score, A = B2, B = the arm)", "\n".join([*calls, "- " + RULE.format(len(wanted))])]

    levels = tuple(dict.fromkeys(level_of(v) for v in wanted))
    rows = [[f"B2 vs `{arm}`", _group(pairs, _every, True), *(_group(pairs, level_of, level) for level in levels)]
            for arm, pairs in scores.items()]
    rows.append([f"`e239-pre` vs v2 (`{V2}`)", _group(beside, _every, True), *(_group(beside, level_of, level) for level in levels)])
    out += ["## 3. By rate, descriptive: impute_score median gap · better / none / worse", markdown(["A vs B", "all", *levels], rows),
            "The last row holds pre-training on and compares decode lengths (section 1 has the recorded difference); no call."]

    sides = [(f"B2 vs `{arm}`", arms[B2], arms[arm]) for arm in ARMS]
    sides.append((f"`e239-pre` vs v2 (`{V2}`)", arms["e239-pre"], arms[V2]))
    measures = ("mae_num_z", "dist_score")
    rows = []
    for name, a, b in sides:
        found = {metric: _measure(a, b, metric) for metric in measures}
        thin = [f"{NAMES[m]}: {why}" for m in measures for why in unreadable(found[m], wanted)]
        seconds = [pair.gap for pair in _measure(a, b, "seconds").values()]
        rows.append([name, *(_group(found[m], _every, True) for m in measures), _pct(float(np.median(seconds))), ", ".join(thin) or "none"])
    out += ["## 4. Beside, descriptive: median gap · better / none / worse",
            markdown(["A vs B", *(NAMES[m] for m in measures), "training seconds (median gap)", "variants short of 15 pairs"], rows),
            f"Training seconds are indicative only, all from shared cards. `{B2}`, `{V2}`, `e239-nogelu` and "
            "`e239-pre`'s 20nan ran on medusa1, everything else on the SLURM cluster, where a gap also mixes in the machine."]

    tables = tuple(dict.fromkeys(table_of(v) for v in wanted))
    out += ["## 5. By table, descriptive: impute_score median gap · better / none / worse",
            markdown(["A vs B", *tables], [[f"B2 vs `{arm}`", *(_group(pairs, table_of, table) for table in tables)]
                                          for arm, pairs in scores.items()])]
    rows = [[v, _num(scores["e239-norow"][v].a), *(f"{_num(p[v].b)}, {_pct(p[v].gap)} ({p[v].call})" for p in scores.values())]
            for v in wanted]
    out += ["## 6. Per variant: impute_score means; the arm's mean, B2's gap to it and its Nadeau–Bengio call",
            markdown(["variant", "B2", *(f"`{arm}`" for arm in ARMS)], rows)]
    return "\n\n".join(out) + "\n", True


# --- E240 ---------------------------------------------------------------------------------------------------------


def item_dir(root: Path, name: str, variant: str, seed: int) -> Path:
    return root / ("e240-offline" if (name, variant, seed) in LOCAL_ITEMS else "e240-slurm") / name


def _csv_problem(frame: pd.DataFrame, name: str) -> str | None:
    """Protocol flags (the TabPFN CSVs carry none) and a finite impute_score on every fold; never shows a value."""
    if name in ("macode", "remasker") and (why := _protocol(frame, name)):
        return why
    key = f"impute/induced/baseline/{name}/impute_score"
    if key not in frame.columns:
        return "no impute_score"
    folds = frame.loc[~np.isfinite(frame[key].to_numpy(dtype=float)), "fold"].astype(int).tolist()
    return f"impute_score not finite on folds {folds}" if folds else None


def gas_coverage(root: Path, stage: int) -> tuple[list[str], list[str]]:
    items = [(v, s) for v in GAS for s in SEEDS]
    runs = finished_runs(root, GAS_B2)
    bad = {f"{v}_s{s}": why for v, s in items if (why := run_problem(runs.get((v, s))))}
    expected = json.loads((REPO / "configs" / "b2.json").read_text())
    for v, s in items:
        if f"{v}_s{s}" not in bad:
            recorded = json.loads((runs[(v, s)] / "hyperparameters.json").read_text())
            if off := sorted(key for key, value in expected.items() if recorded.get(key) != value):
                bad[f"{v}_s{s}"] = f"not configs/b2.json: {off}"
    lines = [f"- B2 (`{GAS_B2}`): {len(items) - len(bad)} / {len(items)} cells ready, configuration as `configs/b2.json`. Not "
             f"ready: {', '.join(f'{cell} ({why})' for cell, why in bad.items()) or 'none'}."]
    problems = [f"{len(bad)} cells of `{GAS_B2}`"] if bad else []
    for name in RIVALS[stage]:
        found: dict[str, str] = {}
        for v, s in items:
            path = item_dir(root, name, v, s) / f"{v}_s{s}.csv"
            other = root / ("e240-slurm" if path.parents[1].name == "e240-offline" else "e240-offline") / name / path.name
            if why := _item_open(path):
                found[f"{v}_s{s}"] = why
            elif other.exists():
                found[f"{v}_s{s}"] = f"also in {other.parent}"
        ready = len(items) - len(found)
        if not found and not problems:  # nothing beyond the fold column is opened before every item is in
            for directory in sorted({item_dir(root, name, v, s) for v, s in items}):
                mismatched, unchecked = check(directory, [root / GAS_B2])
                found |= {v: why for v, why in {**unchecked, **mismatched}.items() if v in GAS}
            for v, s in items:
                if why := _csv_problem(pd.read_csv(item_dir(root, name, v, s) / f"{v}_s{s}.csv"), name):
                    found[f"{v}_s{s}"] = why
            verdict = " Mean/mode against B2's own, protocol flags and finite scores: " + ("**failing**." if found else "every item passes.")
        else:
            verdict = " Checks wait for every item."
        lines.append(f"- {NAMES[name]}: {ready} / {len(items)} items in." + verdict
                     + (" " + "; ".join(f"{item}: {why}" for item, why in found.items()) + "." if found else ""))
        problems += [f"{len(found)} {NAMES[name]} items"] if found else []
    return lines, problems


def gather_gas(root: Path, stage: int) -> Arm:
    """B2's folds with every single classic of its runs and the stage's rivals joined, a rival's dist_score from its fills."""
    arm = load_arm(root, GAS_B2, GAS)
    runs = finished_runs(root, GAS_B2)
    for v, frame in arm.items():
        logged = []
        for s in SEEDS:
            raw = pd.read_csv(runs[(v, s)] / "metrics" / "raw_fold_metrics.csv")
            stem = f"impute/{population_of(raw)}/baseline"
            logged.append(pd.DataFrame({"seed": s, "fold": raw["fold"].astype(int), **{
                f"{name}/{metric}": _values(raw, f"{stem}/{name}/{metric}") for name in BASELINES for metric in MEASURES[:3]}}))
        extra = pd.concat(logged, ignore_index=True)
        arm[v] = frame.drop(columns=[c for c in extra.columns if c in frame.columns and c not in ("seed", "fold")]).merge(
            extra, on=["seed", "fold"], validate="one_to_one")
    for name in RIVALS[stage]:
        csvs = {v: pd.concat([pd.read_csv(item_dir(root, name, v, s) / f"{v}_s{s}.csv") for s in SEEDS], ignore_index=True)
                for v in GAS}
        arm = attach(arm, csvs, name)
        for v, frame in arm.items():
            parts = []
            for s in SEEDS:
                own = frame[frame["seed"] == s]
                parts.append(own.assign(**{f"{name}/dist_score": rival_dist(
                    {s: runs[(v, s)]}, item_dir(root, name, v, s) / "fills", v, own, name, "induced")}))
            arm[v] = pd.concat(parts, ignore_index=True)
    return arm


def render_gas(root: Path, stage: int) -> tuple[str, bool]:
    called = (*LIVE, "tabpfn") if stage == 1 else RIVALS[2]
    out = [f"# E240 · B2 on gas-drift, {'first' if stage == 1 else 'second'} read: "
           f"{', '.join(NAMES[name] for name in called)} (ticket 121)",
           "Not a fresh table: the older decoder had already beaten TabPFN v2 (E210, E222) and the bar (E222) on it, and it was "
           "used for development, so a win was expected when it was chosen. Four variants of one table say nothing about other "
           "wide tables.", GAPS]
    lines, problems = gas_coverage(root, stage)
    if not problems:
        arm = gather_gas(root, stage)
        beside = tuple(name for name in BASELINES if name != "missforest") if stage == 1 else ()
        res = {(name, m): compare(arm, "model", arm, name, m) for name in (*called, *beside) for m in MEASURES}
        problems = _pair_problems({NAMES[name]: res[(name, "impute_score")] for name in called}, GAS)
    if problems:
        return "\n\n".join([*out, "## 1. Coverage", "\n".join([*lines, _closing(problems)])]) + "\n", False
    for name in (*RIVALS[stage], *beside):
        for m in MEASURES if name in RIVALS[stage] else MEASURES[:3]:
            if short := unreadable(res[(name, m)], GAS):
                lines.append(f"- {NAMES.get(name) or label(name)}, {NAMES[m]}, not on every fold: {', '.join(short)}.")
    out += ["## 1. Coverage", "\n".join([*lines, f"- Every call has its {5 * len(SEEDS)} fold pairs on every variant."])]

    calls = []
    for name in called:
        better, none, worse = counts(res[(name, "impute_score")])
        calls.append(f"- **B2 against {NAMES[name]}: {STANDING[tally_call(better, worse, len(GAS))]}**, "
                     f"better / none / worse {better} / {none} / {worse} of {len(GAS)}")
    note = "" if stage == 1 else " The first read's calls are not repeated here."
    out += ["## 2. Calls (impute_score, A = B2)", "\n".join([*calls, "- " + RULE.format(len(GAS)) + note])]

    rows = [[NAMES.get(name) or label(name), *(_group(res[(name, m)], _every, True) for m in MEASURES)] for name in (*called, *beside)]
    out += ["## 3. Beside, descriptive (no gate): median gap · better / none / worse",
            markdown(["B2 against", *(NAMES[m] for m in MEASURES)], rows)]
    if stage == 1:
        out.append("The live baselines export no fills in these runs, so only TabPFN v2 has a dist_score to compare. The bar "
                   "and strong_live are chosen per run on its impute_score; their MAE and RMSE come from that same baseline.")
    b2 = {(v, m): float(arm[v][f"model/{m}"].mean()) for v in GAS for m in MEASURES}
    for m in MEASURES:
        shown = [name for name in (*called, *beside) if res[(name, m)]]
        rows = [[v, _num(b2[(v, m)]), *(f"{_num(p.b)} ({_pct(p.gap)}, {p.call})" if (p := res[(name, m)].get(v)) else DASH
                                        for name in shown)] for v in GAS]
        out += [f"## Per variant, {NAMES[m]}: fold means (B2's gap to it, its Nadeau–Bengio call)",
                markdown(["variant", "B2", *(NAMES.get(name) or label(name) for name in shown)], rows)]
    return "\n\n".join(out) + "\n", True


# --- selftest -----------------------------------------------------------------------------------------------------


def _fake_cell(root: Path, experiment: str, variant: str, seed: int, quality: float, config: Mapping[str, object],
               status: str | None = "done") -> Path:
    sources = RAN_AS.get(experiment, (experiment,))
    experiment = sources[0 if variant.endswith("_20nan") else -1]  # as the pre-training arm was split
    _fake_run(root, experiment, variant, seed, quality, ledgers=True)
    run = finished_runs(root, experiment)[(variant, seed)]
    (run / "hyperparameters.json").write_text(json.dumps(config))
    if status:
        with (root / experiment / "progress.log").open("a") as log:
            log.write(f"2026-12-22 01:30:33 -0300 start {variant}_s{seed} config=b2\n2026-12-22 02:30:33 -0300 {status} {variant}_s{seed}\n")
    return run


def selftest() -> None:
    config = json.loads((REPO / "configs" / "b2.json").read_text())
    assert len(grid(2, BLOCKS[2])) == 16 and len(GAS) == 4
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wanted = ["vehicle_20nan", "vehicle_60nan", "biodeg_20nan", "biodeg_60nan"]
        # B2 at 0.70: better than norow, worse than nople, level with nogelu, better than pre on half with one worse.
        quality = {B2: 0.70, V2: 0.90, "e239-norow": 0.80, "e239-nople": 0.60, "e239-nogelu": 0.70, "e239-pre": 0.80}
        for experiment, level in quality.items():
            changed = {V2: {"EPOCHS_PRE": 300, "EPOCHS_DECODE": 450}, B2: {}}.get(experiment) if experiment in (B2, V2) else {
                ARMS[experiment][0]: ARMS[experiment][1]}
            for v in wanted:
                at = {"biodeg_20nan": 0.60, "biodeg_60nan": 0.70}.get(v, level) if experiment == "e239-pre" else level
                for s in SEEDS:
                    if (experiment, v, s) != ("e239-pre", "biodeg_60nan", 7003):
                        _fake_cell(root, experiment, v, s, at, {**config, **(changed or {})})
        text, read = render_ablation(root, wanted)
        assert not read and "biodeg_60nan_s7003 (not started)" in text and "NOT READ: 1 problems" in text and "## 2." not in text, text
        last = _fake_cell(root, "e239-pre", "biodeg_60nan", 7003, 0.70, {**config, "EPOCHS_PRE": 300}, status="FAILED")
        text, read = render_ablation(root, wanted)
        assert not read and "biodeg_60nan_s7003 (FAILED)" in text and "## 2." not in text, text  # a run on disk does not outrank it
        with (root / "e239-pre-slurm" / "progress.log").open("a") as log:
            log.write("2026-12-22 03:30:33 -0300 done biodeg_60nan_s7003\n")
        (last / "hyperparameters.json").write_text(json.dumps({**config, "EPOCHS_PRE": 300, "ACTIVATION": "relu"}))
        text, read = render_ablation(root, wanted)
        assert not read and "differs from B2's in ['ACTIVATION', 'EPOCHS_PRE'], expected EPOCHS_PRE alone" in text, text
        (last / "hyperparameters.json").write_text(json.dumps({**config, "EPOCHS_PRE": 200}))  # the right key, another value
        text, read = render_ablation(root, wanted)
        assert not read and "EPOCHS_PRE 0 → 200" in text and "## 2." not in text, text
        (last / "hyperparameters.json").write_text(json.dumps({**config, "EPOCHS_PRE": 300}))
        per_column = last / "metrics" / "per_column_imputation.csv"
        kept = per_column.read_bytes()
        per_column.unlink()
        text, read = render_ablation(root, wanted)
        assert not read and "biodeg_60nan_s7003 (no per-column table)" in text and "## 2." not in text, text
        per_column.write_bytes(kept)
        ledger = last / "imputation" / "imputation_fold_4_cells.csv"
        kept = ledger.read_bytes()
        ledger.unlink()
        text, read = render_ablation(root, wanted)
        assert not read and "biodeg_60nan_s7003 (not five ledgers)" in text and "## 2." not in text, text
        ledger.write_bytes(kept)
        # A fold lost after coverage (a NaN score) still stops the read before any score is printed.
        raw = last / "metrics" / "raw_fold_metrics.csv"
        whole = raw.read_bytes()
        frame = pd.read_csv(raw)
        frame.loc[2, "impute/induced/impute_score"] = np.nan
        frame.to_csv(raw, index=False)
        text, read = render_ablation(root, wanted)
        assert not read and "against e239-pre: biodeg_60nan (14 fold pairs)" in text and "## 2." not in text, text
        raw.write_bytes(whole)
        copy = root / "e239-pre-medusa1" / "biodeg_60nan_s7003"  # the same cell from both machines: which one counts?
        shutil.copytree(last.parents[2], copy)
        text, read = render_ablation(root, wanted)
        assert not read and "biodeg_60nan_s7003 (finished in two directories)" in text and "## 2." not in text, text
        shutil.rmtree(copy)
        text, read = render_ablation(root, wanted)
        assert read, text
        for needle in ("(`MASK_RULE=dynamic`): SUPPORTED: per-row mask rates helps**, better / none / worse 4 / 0 / 0 of 4",
                       "(`NUMERICAL_EMBEDDING=linear`): REFUTED: B2 is better without the piecewise-linear embedding**, better / none / worse 0 / 0 / 4",
                       "(`ACTIVATION=relu`): MIXED: no detectable effect of GELU**, better / none / worse 0 / 4 / 0",
                       "(`EPOCHS_PRE=300`): SUPPORTED: leaving pre-training out helps**, better / none / worse 2 / 1 / 1 of 4",
                       "EPOCHS_DECODE 750 → 450, EPOCHS_PRE 0 → 300", "| `e239-pre` vs v2 (`e236-b2-v2`) | -"):  # A = pre, ahead of v2 here
            assert needle in text, (needle, text)

        # E240: B2 at 0.70 against TabPFN at 0.80; one TabPFN item in the offline directory, the other 11 on the cluster.
        for v in GAS:
            for s in SEEDS:
                run = _fake_cell(root, GAS_B2, v, s, 0.70, config, status=None)
                for name, level in (("tabpfn", 0.80), ("macode", 0.80), ("remasker", 0.60)):
                    directory = item_dir(root, name, v, s)
                    _fake_csv(directory, v, s, {name: level})
                    _fake_fills(directory / "fills", run, v, s, [name])
        assert item_dir(root, "tabpfn", "gas-drift_40nan", 7001) == root / "e240-offline" / "tabpfn"
        assert item_dir(root, "tabpfn", "gas-drift_20nan", 7001) == root / "e240-slurm" / "tabpfn"
        # The dead medusa1 item left two fills and no CSV: poison here, they must never be read.
        stale = root / "e240-offline" / "tabpfn" / "fills"
        for fold in (1, 2):
            (stale / f"gas-drift_20nan_s7001_fold{fold}.csv").write_text("not,a,fills,file\n")
        text, read = render_gas(root, 1)
        assert read, text
        for name in ("the bar", "missForest", "strong_live", "TabPFN v2"):
            assert f"**B2 against {name}: SUPPORTED (B2 ahead)**, better / none / worse 4 / 0 / 0 of 4" in text, (name, text)
        # Its fills equal B2's ledgers, so dist_score ties on all 15 folds of every variant, the split one included.
        assert "| TabPFN v2 | -" in text and "+0.0% · 0 / 4 / 0 |" in text and "TabPFN v2, dist_score, not on every fold" not in text, text
        assert "MaCoDE" not in text and "ReMasker" not in text and "| kNN5 | " in text, text
        # Only the first read's calls wait for TabPFN; the second repeats none of them.
        path = root / "e240-slurm" / "tabpfn" / "gas-drift_20nan_s7002.csv"
        content = path.read_bytes()
        path.unlink()
        text, read = render_gas(root, 1)
        assert not read and "gas-drift_20nan_s7002: missing" in text and "Checks wait" in text and "## 2." not in text, text
        text, read = render_gas(root, 2)
        assert read and "**B2 against MaCoDE: SUPPORTED (B2 ahead)**" in text and "**B2 against ReMasker: REFUTED (B2 behind)**" in text, text
        assert "TabPFN v2: " not in text and "against the bar" not in text and "kNN5" not in text, text
        path.write_bytes(content)
        (root / "e240-offline" / "tabpfn" / path.name).write_bytes(content)  # two copies: which one is the item?
        text, read = render_gas(root, 1)
        assert not read and "gas-drift_20nan_s7002: also in " in text, text
        (root / "e240-offline" / "tabpfn" / path.name).unlink()
        # A mismatching mean/mode, a missing protocol flag and a score that is not finite each stop the read.
        for change, needle in (({"shift": 0.01}, "seed 7002 fold 3"), ({"flags": 0.0}, "not fold_preprocessing_fold"),
                               ({"broken": {2: float("nan")}}, "impute_score not finite on folds [2]")):
            _fake_csv(root / "e240-slurm" / "macode", "gas-drift_60nan", 7002, {"macode": 0.80}, **change)
            text, read = render_gas(root, 2)
            assert not read and needle in text and "## 2." not in text and "0.80" not in text, (needle, text)
        _fake_csv(root / "e240-slurm" / "macode", "gas-drift_60nan", 7002, {"macode": 0.80})
        run = finished_runs(root, GAS_B2)[("gas-drift_80nan", 7003)]
        raw = run / "metrics" / "raw_fold_metrics.csv"
        whole = raw.read_bytes()
        frame = pd.read_csv(raw)
        frame.loc[2, "impute/induced/impute_score"] = np.nan  # B2's side loses a fold: only the pair gate sees it
        frame.to_csv(raw, index=False)
        text, read = render_gas(root, 2)
        assert not read and "against MaCoDE: gas-drift_80nan (14 fold pairs)" in text and "## 2." not in text, text
        raw.write_bytes(whole)
        (run / "hyperparameters.json").write_text(json.dumps({**config, "EPOCHS_DECODE": 450}))
        text, read = render_gas(root, 2)
        assert not read and "gas-drift_80nan_s7003 (not configs/b2.json: ['EPOCHS_DECODE'])" in text, text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", nargs="?", choices=("ablation", "gas-drift"))
    parser.add_argument("stage", nargs="?", type=int, choices=(1, 2), help="gas-drift's read")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    if args.study is None or (args.study == "gas-drift") != (args.stage is not None):
        parser.error("ablation, gas-drift <1|2>, or --selftest")
    text, read = render_ablation(args.root) if args.study == "ablation" else render_gas(args.root, args.stage)
    print(text, end="")
    if not read:
        sys.exit(3)  # coverage only


if __name__ == "__main__":
    main()
