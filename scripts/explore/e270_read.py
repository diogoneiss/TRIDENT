"""E270's read (ticket imputation-protocol/136): TabPFN v3.5 against v2, and B2 against v3.5. One read a stage.

    uv run --python 3.11 python -B scripts/explore/e270_read.py coverage | read <1|2|3|4> [<FAILED item>...] | selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set and everything committed. Prints Markdown. ``E270_PROCESSES``
(default 16), one BLAS thread each. Exit 3, with no score printed, while a v3.5 item of the stage is open, or FAILED and not named on the
command line (naming it says its failure was explained). A variant missing an item leaves the read.

Stage 1: Block 1's 12 tables, MCAR 20 to 80nan. Stage 2: X37's eight tables. Stage 3: MAR at 20 and 60nan (12 tables),
self-masking and censoring at 60nan (8). Stage 4: Blocks 2 to 4 of E236, no general claim, and v3.5 with v2's 10,000-row cap on the four
variants where it binds (``CAP``). B2's runs and v2's CSVs and fills are E237's, E238's, E262's, E261's, E263's and E264's.
v3.5's are in ``HOMES``, medusa1's copy first. ``impute_score``, MAE and macro-F1 come from the records; ``dist_score`` and
``sw_score`` of B2, v2 and the shuffled control are the panel's (``e238_panel.item_unit``), v3.5's are in its CSV, by the same code.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_variable] = "1"

import subprocess  # noqa: E402
import sys  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import read_fills  # noqa: E402
from scripts.experiments.report_common import holm, table_of  # noqa: E402
from scripts.explore import e236_read as e, e238_panel as panel, e262_read as x37  # noqa: E402
from scripts.explore.e238_downstream import e265_sources  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.e267_read import LEVELS as ALL  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown  # noqa: E402

HOMES = ("e270-tabpfn35", "e270-tabpfn35-slurm")
CAP = "e270-tabpfn35-cap10k"
CAP_VARIANTS = ("letter_20nan", "letter_marf_60nan", "mimic-wide_natural", "mimic-wide-donor_tmatch_20nan")
MCAR = {k: v for k, v in ALL.items() if k.startswith("MCAR")}
STAGES: dict[int, dict[str, list[str]]] = {
    1: MCAR,
    2: {**{f"MCAR {level}": [f"{t}_{level}" for t in x37.TABLES] for level in e.MCAR}, "MAR 60nan": list(x37.MAR), "self-masking 60nan": list(x37.MNAR)},
    3: {k: v for k, v in ALL.items() if k not in MCAR},
    4: {"MCAR": e.grid(2, e.BLOCKS[2]), "MAR 60nan": [v for v in e.grid(3, e.BLOCKS[3]) if "_marf_" in v],
        "self-masking 60nan": [v for v in e.grid(3, e.BLOCKS[3]) if "_probit_" in v],
        "MIMIC, natural gaps": [v for v in e.MIMIC_GRID if v.endswith("_natural")],
        "MIMIC, `tmatch` 20nan": [v for v in e.MIMIC_GRID if "_tmatch_" in v]}}
BLOCK = {v: block for block in (2, 3, 4) for v in e.grid(block, e.BLOCKS[block])}  # stage 4's
NAMES = {"b2": "B2", "v2": "TabPFN v2", "v35": "TabPFN v3.5", "v35cap": "TabPFN v3.5, 10,000 rows", "shuffled": "shuffled truth"}
PAIRS = (("v35", "v2"), ("b2", "v35"), ("b2", "v2"))  # the third was read before; it is printed for reference
CAP_PAIRS = (("v35", "v35cap"), ("v35cap", "v2"), ("v35", "v2"))
RECORDED, DISTANCES = ("impute_score", "mae_num_z", "macro_f1_cat"), ("dist_score", "sw_score")
SHOWN = [(s, m) for s in DISTANCES for m in NAMES if m != "v35cap" and (s, m) != ("dist_score", "shuffled")]
CAPPED = ("good-customer", "online-shoppers")  # columns over v2's ten classes
LEAST = {1: (12, 44), 2: (8, 30)}  # tables and MCAR variants a primary needs


@dataclass(frozen=True)
class Task:
    item: panel.Item
    run: Path
    v2: tuple[Path, Path]  # fills directory, record
    v35: tuple[Path, Path]
    cap: tuple[Path, Path] | None = None


def new(item: panel.Item, root: Path, homes: Sequence[str] = HOMES) -> tuple[Path, Path] | None:
    """v3.5's fills directory and record of an item that is whole: five folds in the CSV and five fills files."""
    for home in homes:
        record = root / home / "tabpfn" / f"{item.name}.csv"
        if record.exists() and sorted(pd.read_csv(record, usecols=["fold"])["fold"]) == [1, 2, 3, 4, 5] and all(
                (record.parent / "fills" / f"{item.name}_fold{k}.csv").exists() for k in range(1, 6)):
            return record.parent / "fills", record
    return None


def tasks_of(stage: int, root: Path) -> tuple[list[Task], list[str], list[str]]:
    """The stage's whole items, those FAILED and those still open. Raises when a B2 run or a v2 file is not there."""
    runs = {k: run for arm in {1: [B2_ARMS[1]], 2: [x37.B2], 3: [B2_ARMS[1]], 4: [B2_ARMS[b] for b in (2, 3, 4)]}[stage]
            for k, run in finished_runs(root, arm).items()}
    last: dict[str, set[str]] = {}
    # Stage 4's FAILED lines on medusa1 are its lost card's (ticket 136, amendment); the cluster ran those items again.
    for home in HOMES[1:] if stage == 4 else HOMES:
        for name, word in e.last_status(root, home).items():
            last.setdefault(name.split(":")[-1], set()).add(word)
    capped = {name.split(":")[-1]: word for name, word in e.last_status(root, CAP).items()} if stage == 4 else {}
    tasks: list[Task] = []
    failed: list[str] = []
    still: list[str] = []
    for variant in (v for level in STAGES[stage].values() for v in level):
        for seed in e.SEEDS:
            item = panel.Item(variant, seed, BLOCK[variant] if stage == 4 else 1)
            mine = new(item, root)
            if mine is None:
                (failed if last.get(item.name) == {"FAILED"} else still).append(item.name)
                continue
            cap = new(item, root, (CAP,)) if stage == 4 and variant in CAP_VARIANTS else None
            if cap is None and stage == 4 and variant in CAP_VARIANTS:
                (failed if capped.get(item.name) == "FAILED" else still).append(f"{item.name}_cap")
            if stage == 3:
                run, files, absent = e265_sources(item, ("tabpfn",), root)
                old = files.get("tabpfn")
            else:
                run, absent = runs.get((variant, seed)), {}
                fills = panel.fills_dir("tabpfn", item, root) if stage != 2 else root / x37.TABPFN / "tabpfn" / "fills"
                record = panel.record_path("tabpfn", item, root) if stage != 2 else root / x37.TABPFN / "tabpfn" / f"{item.name}.csv"
                old = (fills, record) if fills is not None and record.exists() else None
            if run is None or old is None or absent:
                raise ValueError(f"{item.name}: B2's run or v2's files are not there {absent}")
            tasks.append(Task(item, run, old, mine, cap))
    return tasks, failed, still


def unit(task: Task) -> tuple[pd.DataFrame, list[str]]:
    """One (variant, seed): a row a fold with ``<method>/<score>``. Any problem leaves the whole variant out of the read."""
    item = task.item
    stem = f"impute/{panel.population(item.variant)}"
    raw, old, mine = (pd.read_csv(path).set_index("fold").sort_index()
                      for path in (task.run / "metrics" / "raw_fold_metrics.csv", task.v2[1], task.v35[1]))
    longer = [("v35cap", pd.read_csv(task.cap[1]).set_index("fold").sort_index())] if task.cap else []
    problems = [f"{item.name}: {name}'s mean/mode {score} is not the run's" for name, frame in (("v2", old), ("v3.5", mine), *longer)
                for score in e.MEAN_MODE if (key := f"{stem}/baseline/mean_mode/{score}") in raw
                and not (key in frame and np.allclose(raw[key], frame[key], rtol=1e-6, atol=0.0, equal_nan=True))]
    out = pd.DataFrame({"variant": item.variant, "seed": item.seed, "fold": raw.index}).set_index("fold", drop=False)
    for method, frame, prefix in (("b2", raw, stem), ("v2", old, f"{stem}/baseline/tabpfn"), ("v35", mine, f"{stem}/baseline/tabpfn"),
                                  *((name, frame, f"{stem}/baseline/tabpfn") for name, frame in longer)):
        for score in (*RECORDED, *(DISTANCES if method.startswith("v35") else ())):
            out[f"{method}/{score}"] = frame[f"{prefix}/{score}"] if f"{prefix}/{score}" in frame else np.nan
        if not np.isfinite(out[f"{method}/impute_score"]).all():
            problems.append(f"{item.name}: {method} has a fold without impute_score")
    if np.array_equal(out["v35/impute_score"], out["v2/impute_score"]):
        problems.append(f"{item.name}: v3.5's scores are v2's, the version was not set")
    for k in raw.index:
        cells = panel.read_ledger(task.run, k, panel.population(item.variant))
        for name, files in (("v3.5", task.v35), ("v3.5 capped", task.cap)):
            if files and (why := panel.aligned(cells, read_fills(files[0] / f"{item.name}_fold{k}.csv"), "tabpfn")[1]):
                problems.append(f"{item.name} fold {k} {name}: {why}")
    scored = panel.item_unit(panel.Task(item, task.run, {"tabpfn": task.v2[0]}, panel.load(item.variant)))
    problems += scored.problems + [f"{item.name} fold {r.fold} {r.method}: {r.check1}" for r in scored.rows if r.check1]
    for row in scored.rows:
        if (source := {"b2": "b2", "tabpfn": "v2", "shuffled": "shuffled"}.get(row.method)) and row.check1 is None:
            out.loc[row.fold, [f"{source}/dist_score", f"{source}/sw_score"]] = [row.dist_score, row.sw_score]
    return out.reset_index(drop=True).replace([np.inf, -np.inf], np.nan), problems


def pairs(arm: e.Arm, a: str, b: str, score: str, variants: Sequence[str]) -> dict[str, e.Pair]:
    some = {v: arm[v] for v in variants if v in arm}
    return e.compare(some, a, some, b, score)


def tally(found: Mapping[str, e.Pair]) -> str:
    return " / ".join(map(str, e.counts(found)))


def render(stage: int, arm: e.Arm, dropped: Sequence[str], failed: Sequence[str], head: str) -> str:
    levels = STAGES[stage]
    mcar = [v for name, level in levels.items() if name.startswith("MCAR") for v in level]
    out = [f"# E270, stage {stage}: TabPFN v3.5 against v2, and B2 against v3.5 (ticket 136)\n\n{head}",
           "Gap = (A − B) / B in paired fold means, negative is A ahead (macro-F1: positive). Better / none / worse is for A, per variant, by the Nadeau–Bengio 95% interval at 1/4. "
           "Wilcoxon over tables, each the mean gap of its variants.",
           f"## 1. Coverage\n\n- Variants read: {len(arm)} of {sum(map(len, levels.values()))}. FAILED items: {', '.join(failed) or 'none'}.\n"
           f"- Left out: {'; '.join(dropped) or 'none'}."]
    if stage in LEAST:
        main = {(a, b): pairs(arm, a, b, "impute_score", mcar) for a, b in PAIRS[:2]}
        tests = {k: e.across(p, "impute_score") for k, p in main.items()}
        enough = {k: tests[k].tables == LEAST[stage][0] and len(main[k]) >= LEAST[stage][1] for k in main}
        adjusted = holm({f"{a} {b}": tests[a, b].p if enough[a, b] and np.isfinite(tests[a, b].p) else 1.0 for a, b in main})
        out.append("## 2. Calls, MCAR, `impute_score`\n\n" + "\n".join(
            f"- **P{i}, {NAMES[a]} against {NAMES[b]}: "
            f"{e.opponent_call(adjusted[f'{a} {b}'], tests[a, b].a_ahead, NAMES[b], NAMES[a]) if enough[a, b] else 'NOT EVALUABLE'}** "
            f"(Holm p over two = {adjusted[f'{a} {b}']:.3g}, median gap {tests[a, b].median:+.1%}, {tests[a, b].tables} tables, {tally(main[a, b])} of {len(main[a, b])})"
            for i, (a, b) in enumerate(main, start=1)))
    if stage != 1:
        rows = [(name, a, b, pairs(arm, a, b, "impute_score", level)) for name, level in levels.items()
                if stage == 4 or not name.startswith("MCAR") for a, b in PAIRS[:2]]
        out.append("## 3. Tallies by mechanism (E236's rule, no general claim)\n\n" + "\n".join(
            f"- {name}, {NAMES[a]} against {NAMES[b]}: **{e.tally_call(*(c := e.counts(p))[::2], len(p)).upper()}** ({' / '.join(map(str, c))} of {len(p)})" for name, a, b, p in rows))
    groups = {**({"MCAR, every rate": mcar} if mcar and stage != 4 else {}), **levels}
    if stage == 2:
        groups["MCAR without the two tables over v2's ten classes"] = [v for v in mcar if table_of(v) not in CAPPED]
        groups["MCAR, those two tables"] = [v for v in mcar if table_of(v) in CAPPED]
    table = []
    for name, variants in groups.items():
        for a, b in PAIRS:
            for score in (*RECORDED, *DISTANCES):
                if p := pairs(arm, a, b, score, variants):
                    t = e.across(p, score)
                    table.append([name, f"{NAMES[a]} against {NAMES[b]}", f"`{score}`", str(t.tables), f"{t.median:+.1%}", "n/a" if stage == 4 else f"{t.p:.3g}", tally(p)])
    out.append("## 4. Every score, no call (p uncorrected)\n\n" + markdown(["variants", "A against B", "score", "tables", "median gap", "p", "better / none / worse"], table))
    out.append("## 5. The distribution scores beside the shuffled control (E269)\n\nMedian over variants. The control has the right distributions and the wrong rows; its `dist_score` is 0 (E269).\n\n" + markdown(
        ["variants", *(f"{NAMES[m]}, `{s}`" for s, m in SHOWN)],
        [[name, *(f"{np.median([arm[v][f'{m}/{s}'].mean() for v in variants if v in arm]):.3f}" for s, m in SHOWN)]
         for name, variants in groups.items() if any(v in arm for v in variants)]))
    every = {k: pairs(arm, *k, "impute_score", list(arm)) for k in PAIRS[:2]}
    out.append("## 6. Per variant, `impute_score`\n\n" + markdown(["variant", "B2", "TabPFN v2", "TabPFN v3.5", "v3.5 against v2", "B2 against v3.5"], [
        [f"`{v}`", *(f"{arm[v][f'{m}/impute_score'].mean():.3f}" for m in ("b2", "v2", "v35")), *(f"{q[v].gap:+.1%}, {q[v].call}" for q in every.values())]
        for level in levels.values() for v in level if v in arm]))
    if stage == 4:
        longer: list[list[str]] = []
        for a, b in CAP_PAIRS:
            for score in (*RECORDED, *DISTANCES):
                found = pairs(arm, a, b, score, [v for v in CAP_VARIANTS if v in arm and f"v35cap/{score}" in arm[v] and arm[v][f"v35cap/{score}"].notna().all()])
                longer += [[f"`{v}`", f"{NAMES[a]} against {NAMES[b]}", f"`{score}`", f"{p.gap:+.1%}", p.call] for v, p in found.items()]
        out.append("## 7. What the longer context adds, no call\n\nThe first pair is the context alone, the second the version alone, the third both.\n\n"
                   + markdown(["variant", "A against B", "score", "gap", "A is"], longer))
    return "\n\n".join(out) + "\n"


def assemble(units: Sequence[tuple[pd.DataFrame, list[str]]]) -> tuple[e.Arm, list[str]]:
    dropped = [p for _, problems in units for p in problems]
    bad = {str(frame["variant"].iloc[0]) for frame, problems in units if problems}
    whole = pd.concat([frame for frame, _ in units], ignore_index=True)
    short = {str(v) for v, n in whole.groupby("variant")["seed"].nunique().items() if n < len(e.SEEDS)}
    dropped += [f"{v}: a seed is missing" for v in sorted(short)]
    bad |= short
    return {str(v): g.drop(columns="variant").reset_index(drop=True) for v, g in whole.groupby("variant") if v not in bad}, dropped


def selftest() -> None:
    assert [sum(map(len, s.values())) for s in STAGES.values()] == [48, 44, 40, 30]
    assert set(CAP_VARIANTS) <= set(BLOCK) == {v for level in STAGES[4].values() for v in level}
    rng = np.random.default_rng(0)
    level = {"b2": 0.80, "v2": 0.78, "v35": 0.70, "v35cap": 0.72, "shuffled": 1.3}
    for stage, levels in STAGES.items():
        units: list[tuple[pd.DataFrame, list[str]]] = []
        for v in (v for vs in levels.values() for v in vs):
            for seed in e.SEEDS:
                frame = pd.DataFrame({"variant": v, "seed": seed, "fold": range(1, 6)})
                for method, x in level.items():
                    if method == "v35cap" and not (stage == 4 and v in CAP_VARIANTS):
                        continue
                    for s in (*RECORDED, *DISTANCES):
                        frame[f"{method}/{s}"] = (1 - x if s in ("macro_f1_cat",) else x) + 1e-3 * rng.random(5)
                units.append((frame, []))
        arm, dropped = assemble(units)
        text = render(stage, arm, dropped, [], "h")
        m = sum(len(v) for k, v in levels.items() if k.startswith("MCAR"))
        if stage in LEAST:
            assert "P1, TabPFN v3.5 against TabPFN v2: TabPFN v3.5 ahead of TabPFN v2**" in text and f"{LEAST[stage][0]} tables, {m} / 0 / 0 of {m}" in text, text[:1800]
            assert "P2, B2 against TabPFN v3.5: B2 behind TabPFN v3.5**" in text and f"0 / 0 / {m} of {m}" in text
            fewer = {v: f for v, f in arm.items() if table_of(v) != table_of(next(iter(arm)))}
            assert "NOT EVALUABLE" in render(stage, fewer, [], [], "h")  # a table is missing
        if stage != 1:
            assert "TabPFN v3.5 against TabPFN v2: **SUPPORTED**" in text and "B2 against TabPFN v3.5: **REFUTED**" in text
        if stage == 4:
            assert "- MCAR, TabPFN v3.5 against TabPFN v2: **SUPPORTED** (16 / 0 / 0 of 16)" in text and text.count("against TabPFN v3.5, 10,000 rows |") == 20, text[-3000:]
        units[0] = (units[0][0], ["x: broken"])
        less, dropped = assemble(units[:-1])  # and the last variant lacks a seed
        text = render(stage, less, dropped, [], "h")
        assert len(less) == len(arm) - 2 and "Left out: x: broken; " in text and "a seed is missing" in text
    print("selftest ok")


def main(argv: Sequence[str]) -> int:
    if list(argv) == ["selftest"]:
        selftest()
        return 0
    if list(argv) == ["coverage"]:
        for stage in STAGES:
            tasks, failed, still = tasks_of(stage, DEFAULT_ROOT)
            print(f"stage {stage}: {len(tasks)} whole, {len(failed)} FAILED, {len(still)} open")
        return 0
    if len(argv) < 2 or argv[0] != "read" or argv[1] not in ("1", "2", "3", "4"):
        sys.exit(__doc__)
    stage = int(argv[1])
    if subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src", "docs/tickets"], capture_output=True, text=True, check=True, cwd=REPO).stdout:
        sys.exit("NOT READ: scripts, src or the tickets hold uncommitted changes")
    tasks, failed, still = tasks_of(stage, DEFAULT_ROOT)
    if still:
        print(f"NOT READ: {len(still)} items open, e.g. {still[:4]}", file=sys.stderr)
        return 3
    if set(failed) != set(argv[2:]):
        print(f"NOT READ: FAILED items {sorted(failed)}; explain them, then name them on the command line", file=sys.stderr)
        return 3
    processes = int(os.environ.get("E270_PROCESSES", "16"))
    with ProcessPoolExecutor(processes) as pool:
        units = list(pool.map(unit, tasks))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
    print(render(stage, *assemble(units), failed, f"Reader at `{commit}`, {len(tasks)} items, seeds 7001–7003."), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
