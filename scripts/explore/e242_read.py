"""E242's read (ticket imputation-protocol/123): B2 against HyperImpute 0.1.17 (transductive), Blocks 1-3.

    uv run --no-sync --python 3.11 python -B scripts/explore/e242_read.py coverage [--root DIR]
    uv run --no-sync --python 3.11 python -B scripts/explore/e242_read.py read [--root DIR] > docs/reports/e242-read.md
    uv run --no-sync --python 3.11 python -B scripts/explore/e242_read.py --selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set. ``coverage`` looks at the grid's progress.log, each fold's
``result.json``, and the names, headers and fold column of the CSVs that ``external_imputer_run.py score`` wrote
(``--partial`` for an item with a failed fold): no score. It exits 3 while anything is missing, and ``read`` then prints
that coverage alone. ``read`` also refuses while this file or the tracked code under ``scripts/`` and ``src/`` differs
from the commit, and prints no score (exit 1) when a check fails: a fold whose rebuild is not its B2 run's, mean/mode off
the run's by more than rel 1e-6, fills that are not the ledger's cells or do not give the CSV's scores again
(``e238_panel.gate``), an ok fold without a finite ``impute_score``.

B2's four recorded measures are its runs' (``e237-b1-b2``, ``e236-b2-b2``, ``e237-b3-b2``); its ``dist_score``
(``report.cells_dist_score``) and ``sw_score`` come from ``e238_panel.item_unit``, which rebuilds the folds.
``PANEL_PROCESSES`` (default 8 here) worker processes, one BLAS thread each.

Rules, on induced ``impute_score``, lower is better, 15 fold pairs a variant. Block 1: two-sided Wilcoxon over the 12
tables' mean relative gaps, Holm over this batch's opponents, HyperImpute and GAIN (the ticket's amendment of 2026-12-23
02:07 GMT-3): called when 2p < 0.05, whatever GAIN gives; no call at p >= 0.05; in between it waits for GAIN. Blocks 2
and 3: ``e236_read.tally_call`` on the variants' Nadeau-Bengio 95% intervals (test/train 1/4). The rest carries no call.
With a failed fold there are two reads: failed folds dropped from both sides, then each at 1.0 for HyperImpute.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")
    os.environ.setdefault("PANEL_PROCESSES", "8")  # read by e238_panel as it is imported

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections import Counter  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from itertools import combinations, product  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.external_imputer_run import CONTRACT, FOLDS, fold_directory, read_result  # noqa: E402
from scripts.experiments.report_common import holm, table_of  # noqa: E402
from scripts.explore.e236_read import (  # noqa: E402
    BLOCKS, DASH, SEEDS, Across, Arm, Pair, _num, _p, _pct, _subset, _tally, across, compare, counts, grid, last_status,
    level_of, read_offline, run_rows, tabpfn_mismatches, tally_call,
)
from scripts.explore.e238_panel import (  # noqa: E402
    LABEL, MEASURES, PROCESSES, FoldRow, Item, Layout, Task, _cell, _fabricate, b2_complete, gate, item_unit, items_of,
    provenance,
)
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.e241_read import RULES  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.training.types import PreparedDataset  # noqa: E402

EXPERIMENT = "e242-hyperimpute"
NAME = "hyperimpute"
HI = "HyperImpute (transductive)"  # the ticket: every table that shows it says "transductive"
STEM = f"impute/induced/baseline/{NAME}"
FAMILY = 2  # this batch's opponents, HyperImpute and GAIN, over which Holm runs (the ticket's amendment)
WAITS = "waits for GAIN"
FAILED_SCORE = 1.0  # the mean/mode fill's, on the three scores that divide by it
RATIOS = ("impute_score", "dist_score", "sw_score")
POOLS = ("every column", "some columns", "no column")


def layout_of() -> dict[int, list[str]]:
    return {block: grid(block, BLOCKS[block]) for block in (1, 2, 3)}


# ---------------------------------------------------------------- coverage: no score is read

@dataclass(frozen=True)
class Source:
    item: Item
    run: Path | None  # B2's
    ok: dict[int, dict[str, Any]]  # fold -> result.json
    failed: dict[int, dict[str, Any]]


def csv_missing(root: Path, item: Item, ok: Sequence[int]) -> str | None:
    """Why the item's CSV and fills do not hold exactly the ok folds; names, header and fold column only."""
    path = root / EXPERIMENT / "csv" / f"{item.name}.csv"
    if not ok:  # score writes no CSV then
        return "a CSV though no fold is ok" if path.exists() else None
    if not path.exists():
        return "no CSV"
    wanted = {f"{STEM}/{key}" for key in (*RATIOS, "transductive", "fold_preprocessing_fold", "impute_seconds", "peak_rss_mb")}
    if absent := sorted(wanted - set(pd.read_csv(path, nrows=0).columns)):
        return f"the CSV lacks {', '.join(absent)}"
    folds = sorted(pd.read_csv(path, usecols=["fold"])["fold"].astype(int))
    if folds != sorted(ok):
        return f"the CSV holds folds {folds}, the ok results are {sorted(ok)}"
    absent = [str(k) for k in ok if not (path.parent / "fills" / f"{item.name}_fold{k}.csv").exists()]
    return f"no fills file for folds {', '.join(absent)}" if absent else None


def coverage(root: Path, layout: Layout) -> tuple[str, bool, list[Source]]:
    status = last_status(root, EXPERIMENT)
    sources, missing, rows, failures = [], [], [], []
    for block, variants in layout.items():
        runs = finished_runs(root, B2_ARMS[block])
        tally: Counter[str] = Counter()
        items = items_of({block: variants})
        for item in items:
            ended = status.get(item.name) in ("done", "FAILED")
            ok, failed, unfinished = {}, {}, []
            for k in FOLDS:
                directory = fold_directory(root / EXPERIMENT / "work", item.variant, item.seed, k)
                result = read_result(directory)
                if result["status"] == "ok" and result.get("imputer") == NAME and result.get("contract") == CONTRACT:
                    ok[k] = result
                elif result["status"] != "ok" and ended and (directory / "worker.log").exists():
                    failed[k] = result
                    failures.append([f"{item.name} fold {k}", str(result.get("error")).replace("|", "/").replace("\n", " "),
                                     f"{result['seconds_impute']:.0f}" if result.get("seconds_impute") else DASH,
                                     str(result.get("xgboost_objective_resets", DASH))])
                else:
                    unfinished.append(k)
            run = runs.get((item.variant, item.seed))
            whole, why = b2_complete(run, item), csv_missing(root, item, list(ok))
            if not ended or unfinished:
                missing.append(f"{item.name}: item {status.get(item.name, 'not started')}, folds {unfinished} without a usable result")
            elif why:
                missing.append(f"{item.name}: {why}")
            if not whole:
                missing.append(f"B2 {item.name}")
            tally.update(ended=ended, ok=len(ok), failed=len(failed), csv=why is None and bool(ok), b2=whole)
            sources.append(Source(item, run, ok, failed))
        n = len(items)
        rows.append([str(block), f"{tally['ended']} / {n}", f"{tally['ok']} / {5 * n}", str(tally["failed"]),
                     f"{tally['csv']} / {n}", f"{tally['b2']} / {n} (`{B2_ARMS[block]}`)"])
    text = markdown(["block", f"{HI}: items ended", "folds ok", "folds failed", "CSVs with their fills", "B2 runs with ledgers"], rows)
    if failures:
        text += f"\n\nFailed folds of {HI}:\n\n" + markdown(["fold", f"{HI}: error", "seconds", "xgboost resets"], failures)
    if missing:
        text += (f"\n\n**Incomplete: {len(missing)} missing.** First of them:\n\n" + "\n".join(f"- {line}" for line in missing[:20]))
    return text, not missing, sources


# ---------------------------------------------------------------- the numbers

@dataclass(frozen=True)
class Unit:
    item: Item
    b2: pd.DataFrame  # run_rows, with sw_score
    fills: list[FoldRow]  # HyperImpute's, scored again from the exported fills
    problems: list[str]


def unit_of(task: Task) -> Unit:
    """One item in a worker: folds rebuilt and checked, B2's dist_score and sw_score, HyperImpute's fills scored again."""
    result = item_unit(task)
    own = {row.fold: row for row in result.rows if row.method == "b2"}
    frame = run_rows(pd.read_csv(task.run / "metrics" / "raw_fold_metrics.csv"), task.item.seed, {k: r.dist_score for k, r in own.items()})
    frame["model/sw_score"] = [own[k].sw_score if k in own else np.nan for k in frame["fold"]]
    return Unit(task.item, frame, [row for row in result.rows if row.method == NAME], result.problems)


def run_units(tasks: Sequence[Task], processes: int) -> list[Unit]:
    if processes <= 1:
        return [unit_of(task) for task in tasks]
    dearest_first = sorted(tasks, key=lambda t: -sum(p.stat().st_size for p in (t.run / "imputation").glob("*_cells.csv")))
    with ProcessPoolExecutor(max_workers=processes) as pool:
        return list(pool.map(unit_of, dearest_first))


def problems_of(units: Sequence[Unit], b2: Arm, csvs: Mapping[str, pd.DataFrame]) -> list[str]:
    """Every check that stops the read; no message holds a score."""
    found = [problem for unit in units for problem in unit.problems]
    found += [f"{v}: mean/mode, {why.split(': run ')[0]}: the CSV is not the run's" for v, why in tabpfn_mismatches({"B2": b2}, csvs).items()]
    found += [f"{v}: a B2 impute_score is not finite" for v, f in b2.items() if not np.isfinite(f["model/impute_score"]).all()]
    recorded: dict[tuple[str, int, int], pd.Series[Any]] = {}
    for variant, frame in csvs.items():
        if not np.isfinite(frame[f"{STEM}/impute_score"].to_numpy(dtype=float)).all():
            found.append(f"{variant}: an ok fold's impute_score is not finite")
        for flag in ("transductive", "fold_preprocessing_fold"):
            if (frame[f"{STEM}/{flag}"] != 1).any():
                found.append(f"{variant}: not {flag}")
        recorded |= {(variant, int(row["seed"]), int(row["fold"])): row for _, row in frame.iterrows()}
    for unit in units:
        for fold in unit.fills:
            where = f"{unit.item.name} fold {fold.fold}"
            if fold.check1 is not None:
                found.append(f"{where}: fills, {fold.check1}")
                continue
            row = recorded[(unit.item.variant, unit.item.seed, fold.fold)]
            for key, again in zip(RATIOS, (fold.rescored, fold.dist_score, fold.sw_score)):
                logged = float(row[f"{STEM}/{key}"])
                if gate(again, logged)[0] != "ok" and not (np.isnan(again) and np.isnan(logged)):
                    found.append(f"{where}: the fills do not give the CSV's {key} again (rel 1e-6)")
    return found


def hyper_arm(csvs: Mapping[str, pd.DataFrame]) -> Arm:
    names = {f"{STEM}/{key}": f"hyper/{key}" for key in (*MEASURES, "impute_seconds", "peak_rss_mb")}
    return {v: frame.rename(columns=names)[["seed", "fold", *(new for old, new in names.items() if old in frame.columns)]]
            for v, frame in csvs.items()}


def with_failed(hyper: Arm, failed: Sequence[tuple[str, int, int]]) -> Arm:
    """The second read's opponent: each failed (variant, seed, fold) at the mean/mode fill's 1.0."""
    out = dict(hyper)
    for variant in dict.fromkeys(v for v, _, _ in failed):
        rows = pd.DataFrame([{"seed": s, "fold": k, **{f"hyper/{m}": FAILED_SCORE for m in RATIOS}} for v, s, k in failed if v == variant])
        out[variant] = pd.concat([out[variant], rows], ignore_index=True) if variant in out else rows
    return out


def family_call(result: Across) -> str:
    """Block 1, with GAIN unread: Holm's adjusted p is between p (GAIN does not run, or has p < 0.025) and 2p."""
    if not result.p < 0.05 or result.a_ahead is None:  # a NaN p too
        return "no call"
    if FAMILY * result.p >= 0.05:
        return WAITS
    return "B2 ahead" if result.a_ahead else "B2 behind"


# ---------------------------------------------------------------- the report

def titled(title: str, header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """A table under a title that names the opponent, and so says "transductive"."""
    return [f"### {title}: B2 against {HI}", markdown(header, rows) if rows else "none."]


def render_block(block: int, variants: Sequence[str], b2: Arm, hyper: Arm, measures: Sequence[str]) -> list[str]:
    b2, hyper = ({v: arm[v] for v in variants if v in arm} for arm in (b2, hyper))
    pairs = {m: compare(b2, "model", hyper, "hyper", m) for m in measures}
    score = pairs["impute_score"]
    diffs = {}
    for v in score:
        both = b2[v].merge(hyper[v], on=["seed", "fold"], validate="one_to_one")
        diffs[v] = both.assign(diff=both["model/impute_score"] - both["hyper/impute_score"])
    calls = {rule: {v: judge(diffs[v]) for v in score} for rule, judge in RULES.items()}
    better, none, worse = counts(score)
    out = [f"## Block {block}: {len(score)} of {len(variants)} variants read"]
    if block == 1:
        result = across(score, "impute_score")
        side = "B2 ahead" if result.a_ahead else "B2 behind"
        waiting = (f" To be written once GAIN's fate is known: {side} if GAIN's grid does not run or GAIN's own p < 0.025; no call otherwise."
                   if family_call(result) == WAITS else "")
        out.append(f"**Block 1 call, B2 against {HI}: {family_call(result).upper()}.** Two-sided Wilcoxon over {result.tables} tables: "
                   f"p {_p(result.p)}, 2p {_p(min(1.0, FAMILY * result.p))}, median table gap {_pct(result.median)}.{waiting} Beside, no call: better / none / "
                   f"worse {better} / {none} / {worse}; 5p {_p(min(1.0, 5 * result.p))}, descriptive.\n\nRule (amended before the read): Holm over this batch's "
                   "opponents, HyperImpute (transductive) and GAIN. B2 ahead or behind when 2p < 0.05, whatever GAIN gives; no call when p ≥ 0.05; in between it waits for GAIN.")
    else:
        out.append(f"**Block {block} call, B2 against {HI}: {tally_call(better, worse, len(score)).upper()}.** Better / none / worse "
                   f"{better} / {none} / {worse} of {len(score)}.\n\nRule: supported with better on at least half and worse on at most 1; "
                   "refuted with worse on more than better; mixed otherwise.")
    if block == 3:
        out.append(f"Beside, no call, better / none / worse against {HI}: " + ", ".join(
            f"{label} (`{level}`) {_tally(_subset(score, level_of, level))}" for label, level in (("MAR", "marf_60nan"), ("MNAR", "probit_60nan"))) + ".")
    out += titled(f"{block}.1 Interval rules, better / none / worse (NB 1/4 is primary)", list(RULES),
                  [[" / ".join(str(list(by.values()).count(c)) for c in ("better", "none", "worse")) for by in calls.values()]])
    levels = list(dict.fromkeys(map(level_of, variants)))
    out += titled(f"{block}.2 Median gap · better / none / worse, by level", ["measure", "all", *levels],
                  [[LABEL[m], *(_cell(pairs[m], level) for level in (None, *levels))] for m in measures])
    out += titled(f"{block}.3 Median gap · better / none / worse, by table", ["table", *(LABEL[m] for m in measures)],
                  [[t, *(_cell(_subset(pairs[m], table_of, t), None) for m in measures)] for t in dict.fromkeys(map(table_of, variants))])
    rows = []
    for v in (v for v in variants if v in score):
        mean, low, high = nadeau_bengio_interval(diffs[v]["diff"])
        rows.append([v, str(score[v].folds), _num(score[v].a), _num(score[v].b), _pct(score[v].gap), f"{mean:+.4f} [{low:+.4f}, {high:+.4f}]",
                     *(by[v] for by in calls.values())])
    out += titled(f"{block}.4 Per variant, impute_score", ["variant", "fold pairs", "B2", HI, "gap", "difference, NB 1/4 95%", *RULES], rows)
    notes = [f"{v}: absent, no {HI} fold to pair" for v in variants if v not in score]
    for m in measures:  # a table without one kind of column has the measure on neither side
        short = {v: pairs[m][v].folds if v in pairs[m] else 0 for v in score if b2[v][f"model/{m}"].notna().any()}
        notes += [f"{v}: {LABEL[m]} on {n} of {len(diffs[v])} fold pairs" for v, n in short.items() if n < len(diffs[v])]
    return [*out, "\n".join(f"- {note}" for note in notes)] if notes else out


def pool_of(sources: Sequence[Source], work: Path) -> str:
    """How much of a variant had under 500 observed rows, where the package tries the forest and the linear model only."""
    small, every = 0, True
    for source in sources:
        for k, result in source.ok.items():
            meta = json.loads((fold_directory(work, source.item.variant, source.item.seed, k) / "meta.json").read_text())
            small += len(result["columns_under_500_observed"])
            every &= set(result["columns_under_500_observed"]) == set(meta["columns"])
    return POOLS[0] if every else POOLS[1] if small else POOLS[2]


def render_beside(layout: Layout, sources: Sequence[Source], b2: Arm, hyper: Arm, work: Path) -> list[str]:
    """Seconds, resets, learners and the reduced pool, over the ok folds."""
    cost, learners, pools = [], [], []
    for block, variants in layout.items():
        mine = [s for s in sources if s.item.block == block and s.ok]
        for table in dict.fromkeys(map(table_of, variants)):
            frames = [hyper[v] for v in variants if table_of(v) == table and v in hyper]
            if not frames:
                continue
            rows = pd.concat(frames)
            resets = [r["xgboost_objective_resets"] for s in mine if table_of(s.item.variant) == table for r in s.ok.values()]
            cost.append([str(block), table, str(len(rows)), f"{rows['hyper/impute_seconds'].median():.1f}", f"{rows['hyper/impute_seconds'].max():.1f}",
                         f"{rows['hyper/peak_rss_mb'].max():.0f}", str(sum(resets)), str(sum(n > 0 for n in resets))])
        tally: dict[str, Counter[str]] = {}
        for result in (r for s in mine for r in s.ok.values()):
            for name, learner in result["learners"].items():
                tally.setdefault(name, Counter()).update({key: learner[key] for key in ("evaluations", "failed", "selected")})
            for name, n in Counter(result["final_learner"].values()).items():
                tally.setdefault(name, Counter())["final"] += n
        learners += [[str(block), name, *(str(tally[name][key]) for key in ("evaluations", "failed", "selected", "final"))] for name in sorted(tally)]
        score = compare(b2, "model", hyper, "hyper", "impute_score")
        reached = {v: pool_of([s for s in mine if s.item.variant == v], work) for v in variants if v in score}
        for pool in POOLS:
            if names := [v for v in reached if reached[v] == pool]:
                pools.append([str(block), pool, str(len(names)), _cell({v: score[v] for v in names}, None), ", ".join(names)])
    return [
        f"## Beside, no call: how {HI} ran (ok folds)",
        f"### Seconds a fold and xgboost objective resets, {HI}",
        markdown(["block", "table", "folds", "median seconds", "most seconds", "most peak MB", "resets", "folds with a reset"], cost),
        f"### Learners, {HI}",
        "Chosen: times a column's search ended on the learner. Final: columns whose last fill came from it, those reusing another column's choice included.",
        markdown(["block", "learner", "evaluations", "failed evaluations", "chosen", "final"], learners),
        *titled("Variants by how many columns had under 500 observed rows (the pool is then the forest and the linear model)",
                ["block", "under 500 observed", "variants", "impute_score: median gap · better / none / worse", "which"], pools)]


def read(root: Path, layout: Layout, header: str, processes: int,
         prepared: Mapping[str, PreparedDataset] | None = None) -> tuple[str, int]:
    """The report and its exit code: 3 while anything is missing (coverage only), 1 when a check fails (no score), 0 read."""
    text, complete, sources = coverage(root, layout)
    if not complete:
        return f"{header}\n\n## Coverage: NOT READ\n\n{text}\n", 3
    csv = root / EXPERIMENT / "csv"
    # item_unit opens all five fills files, so an item with a failed fold is not scored again: score's own checks stand.
    tasks = [Task(s.item, s.run, {} if s.failed else {NAME: csv / "fills"}, (prepared or {}).get(s.item.variant))
             for s in sources if s.run is not None]
    units = run_units(tasks, processes)
    parts: dict[str, list[pd.DataFrame]] = {}
    for unit in sorted(units, key=lambda u: u.item.name):
        parts.setdefault(unit.item.variant, []).append(unit.b2)
    b2 = {v: pd.concat(frames, ignore_index=True) for v, frames in parts.items()}
    csvs = read_offline(csv, [v for variants in layout.values() for v in variants])
    if problems := problems_of(units, b2, csvs):
        return f"{header}\n\n## NOT READ: {len(problems)} checks failed\n\n" + "\n".join(f"- {p}" for p in problems) + "\n", 1
    hyper = hyper_arm(csvs)
    failed = [(s.item.variant, s.item.seed, k) for s in sources for k in s.failed]
    out = [header,
           f"Induced cells. Gap = (B2 − {HI}) / {HI} of the paired fold means, negative means B2 lower. Better means lower for impute_score, RMSE, "
           "MAE, dist_score and sw_score, higher for macro-F1. NB: Nadeau–Bengio 95% interval at that test/train ratio (1/4 primary, 2/7 the folds' "
           "real ratio); old t: plain t interval with every seed agreeing. Only the lines that start \"Block n call\" are calls.",
           f"**{HI} is fitted on the training rows stacked on the test rows, without the label, so it sees the test rows' observed cells; B2 is "
           "inductive.** Package defaults of 0.1.17 with two departures: column types from TRIDENT's lists, and the xgboost objective reset counted "
           "below. `xgboost-cpu` 3.2.0 stands for `xgboost`. No table or seed here is fresh for B2.",
           "## Coverage", text]
    reads: list[tuple[str, Arm, Sequence[str]]] = [("The read" + (": failed folds dropped from both sides (first of two)" if failed else ""), hyper, MEASURES)]
    if failed:
        reads.append((f"The second read: each failed fold of {HI} at {FAILED_SCORE} on impute_score, dist_score and sw_score", with_failed(hyper, failed), RATIOS))
    for title, arm, measures in reads:
        out.append(f"# {title}")
        for block, variants in layout.items():
            out += render_block(block, variants, b2, arm, measures)
    return "\n\n".join([*out, *render_beside(layout, sources, b2, hyper, root / EXPERIMENT / "work")]) + "\n", 0


def header_of(argv: Sequence[str]) -> tuple[str, str]:
    """``e238_panel.provenance`` under this read's title; it lists no untracked reader but its own, so this file is asked here."""
    head, refused = provenance(argv)
    own = subprocess.run(["git", "status", "--porcelain", "--", str(Path(__file__).resolve())], cwd=REPO, capture_output=True, text=True, check=True)
    title = f"# E242: B2 against {HI}, Blocks 1–3 (ticket 123)"
    return f"{title}\n\n{head.split(chr(10) * 2, 1)[1]}", refused.replace("ticket 120", "ticket 123") or ("e242_read.py is not committed" if own.stdout.strip() else "")


# ---------------------------------------------------------------- selftest: fabricated arms, runs and results

def _arms(gaps: Mapping[str, float], noise: Sequence[float] = (0.0,) * 15) -> tuple[Arm, Arm]:
    """HyperImpute at 0.5 on every fold, B2 at 0.5 (1 + gap) plus ``noise``; the other measures at fixed values."""
    b2, hyper = {}, {}
    for variant, gap in gaps.items():
        keys = pd.DataFrame({"seed": np.repeat(SEEDS, 5), "fold": list(FOLDS) * 3})
        ours: dict[str, Any] = {"impute_score": 0.5 * (1 + gap) + np.asarray(noise), "rmse_num_z": 0.6, "mae_num_z": 1.0, "macro_f1_cat": 0.6, "dist_score": 0.9, "sw_score": 0.3}
        theirs = {"impute_score": 0.5, "rmse_num_z": 0.8, "mae_num_z": 0.8, "macro_f1_cat": 0.8, "dist_score": 0.6, "sw_score": 0.4}
        b2[variant] = keys.assign(**{f"model/{m}": x for m, x in ours.items()})
        hyper[variant] = keys.assign(**{f"hyper/{m}": x for m, x in theirs.items()})
    return b2, hyper


def _selftest_calls() -> None:
    layout = layout_of()
    assert {b: len(v) * len(SEEDS) for b, v in layout.items()} == {1: 144, 2: 48, 3: 24}

    def called(p: float, ahead: bool | None) -> str:
        return family_call(Across(12, 0.0, p, ahead))
    assert [called(p, True) for p in (0.0249, 0.025, 0.0499, 0.05, float("nan"))] == ["B2 ahead", WAITS, WAITS, "no call", "no call"]
    assert called(0.001, False) == "B2 behind" and called(0.001, None) == "no call"
    for mine, gain in product((0.01, 0.0249, 0.026, 0.04, 0.0499, 0.05, 0.3), (1e-6, 0.0249, 0.025, 0.03, 0.2, 1.0)):  # what is said now against Holm later
        now, final = called(mine, True), holm({"hyperimpute": mine, "gain": gain})["hyperimpute"] < 0.05
        assert final == (gain < 0.025 if now == WAITS else now == "B2 ahead"), (mine, gain, now, final)

    # Block 1: table i's gap is i% (ranks 1-12), B2 ahead except on the ranks listed; p counted over all 2^12 sign patterns.
    tables = list(dict.fromkeys(map(table_of, layout[1])))
    sums = [sum(some) for size in range(13) for some in combinations(range(1, 13), size)]
    for behind, call in (((), "B2 AHEAD"), ((10,), "B2 AHEAD"), ((11,), "WAITS FOR GAIN"), ((1, 12), "WAITS FOR GAIN"), ((2, 12), "NO CALL"),
                         (tuple(range(2, 12)), "WAITS FOR GAIN"), (tuple(range(1, 13)), "B2 BEHIND")):
        rank = {t: i for i, t in enumerate(tables, start=1)}
        gaps = {v: rank[table_of(v)] / 100 * (1 if rank[table_of(v)] in behind else -1) for v in layout[1]}
        p = 2 * sum(s <= min(sum(behind), 78 - sum(behind)) for s in sums) / 4096
        text = "\n\n".join(render_block(1, layout[1], *_arms(gaps), MEASURES))
        lost = 4 * len(behind)
        assert f"**Block 1 call, B2 against {HI}: {call}.** Two-sided Wilcoxon over 12 tables: p {p:.3g}, 2p {min(1, 2 * p):.3g}," in text, (behind, p, text[:600])
        waits = f"known: {'B2 behind' if sum(behind) > 39 else 'B2 ahead'} if GAIN's grid does not run or GAIN's own p < 0.025"
        assert (waits in text) == (call == "WAITS FOR GAIN") and f"; 5p {min(1, 5 * p):.3g}, descriptive." in text, (behind, text[:900])
        assert f"better / none / worse {48 - lost} / 0 / {lost};" in text, text[:600]
    # Every other measure by hand: RMSE 0.6 to 0.8 and sw 0.3 to 0.4 are better, MAE 1.0 to 0.8 and dist 0.9 to 0.6 worse,
    # and macro-F1 0.6 to 0.8 is worse though lower.
    for line in ("| RMSE (z) | -25.0% · 48 / 0 / 0 |", "| MAE (z) | +25.0% · 0 / 0 / 48 |", "| macro-F1 | -25.0% · 0 / 0 / 48 |",
                 "| dist_score | +50.0% · 0 / 0 / 48 |", "| sw_score | -25.0% · 48 / 0 / 0 |"):
        assert line in text, (line, text)

    # Blocks 2 and 3: (better, worse) of the variants, the others level.
    for block, better, worse, call in ((2, 8, 1, "SUPPORTED"), (2, 8, 2, "MIXED"), (2, 7, 0, "MIXED"), (2, 3, 3, "MIXED"), (2, 3, 4, "REFUTED"),
                                       (3, 4, 1, "SUPPORTED"), (3, 3, 0, "MIXED"), (3, 0, 1, "REFUTED"), (3, 8, 0, "SUPPORTED")):
        names, n = layout[block], len(layout[block])
        gaps = {v: -0.1 if i < better else 0.1 if i < better + worse else 0.0 for i, v in enumerate(names)}
        text = "\n\n".join(render_block(block, names, *_arms(gaps), MEASURES))
        assert f"**Block {block} call, B2 against {HI}: {call}.** Better / none / worse {better} / {n - better - worse} / {worse} of {n}." in text, text
    assert "MAR (`marf_60nan`) 4 / 0 / 0, MNAR (`probit_60nan`) 4 / 0 / 0" in text, text
    half = {v: -0.1 if level_of(v) == "marf_60nan" else 0.1 for v in layout[3]}
    text = "\n\n".join(render_block(3, layout[3], *_arms(half), MEASURES))
    assert "MAR (`marf_60nan`) 4 / 0 / 0, MNAR (`probit_60nan`) 0 / 0 / 4" in text and ": MIXED.**" in text, text

    # One variant's interval by hand, placed so that 1/4 excludes zero and 2/7 does not.
    noise = np.tile([-0.01, 0.01, -0.01, 0.01, 0.0], 3)
    unit = 2.144787 * noise.std(ddof=1)  # t(0.975, 14)
    margin = unit * np.sqrt(1 / 15 + 1 / 4)
    mean = -(margin + unit * np.sqrt(1 / 15 + 2 / 7)) / 2
    text = "\n\n".join(render_block(3, layout[3], *_arms({layout[3][0]: 2 * mean}, noise.tolist()), MEASURES))
    assert f"| {mean:+.4f} [{mean - margin:+.4f}, {mean + margin:+.4f}] | better | none | better |" in text, text
    assert ": SUPPORTED.** Better / none / worse 1 / 0 / 0 of 1." in text  # out of the variants read
    assert "Block 3: 1 of 8 variants read" in text and f"- {layout[3][1]}: absent, no {HI} fold to pair" in text, text
    for block in layout:  # nothing left to read
        assert f"Block {block}: 0 of" in "\n".join(render_block(block, layout[block], *_arms({}), MEASURES))


def _write_result(directory: Path, columns: Sequence[str], small: Sequence[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "worker.log").write_text("")
    (directory / "meta.json").write_text(json.dumps({"columns": list(columns)}))
    learner = {"evaluations": 4, "scored": 3, "failed": 1, "errors": {}, "selected": 2}
    (directory / "result.json").write_text(json.dumps({
        "contract": CONTRACT, "status": "ok", "error": None, "imputer": NAME, "transductive": True, "seconds_impute": 2.0, "peak_rss_mb": 100.0,
        "learners": {"catboost": learner}, "final_learner": {"a": "catboost", "b": "catboost"}, "columns_under_500_observed": list(small),
        "xgboost_objective_resets": 3}))


def _fabricate_hyperimpute(root: Path, layout: Layout, prepared: Mapping[str, PreparedDataset]) -> None:
    """HyperImpute's files on ``_fabricate``'s runs: its fills are the run's HGB, scored in the run's own record."""
    base = root / EXPERIMENT
    (base / "csv" / "fills").mkdir(parents=True)
    log = []
    for item in items_of(layout):
        run = finished_runs(root, B2_ARMS[item.block])[(item.variant, item.seed)]
        table = prepared[item.variant]
        columns = [*table.numerical_columns, *table.categorical_columns]
        classics = root / "e238-panel" / "classics" / "fills"
        for k in FOLDS:
            small = {"wdbc": columns, "cmc": columns[:1], "vehicle": []}[table_of(item.variant)]
            _write_result(fold_directory(base / "work", item.variant, item.seed, k), columns, small)
            fills = pd.read_csv(classics / f"{item.name}_fold{k}.csv", dtype=str, keep_default_na=False)
            fills.rename(columns={"hgb": NAME})[["fold", "row", "column", "kind", "actual", NAME]].to_csv(
                base / "csv" / "fills" / f"{item.name}_fold{k}.csv", index=False)
        raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv")
        panel = {r.fold: r for r in item_unit(Task(item, run, {"hgb": classics}, table)).rows if r.method == "hgb"}
        frame = raw[["fold", *(c for c in raw.columns if "/mean_mode/" in c)]].assign(variant=item.variant, seed=item.seed)
        for name in (c for c in raw.columns if "/baseline/hgb/" in c):
            frame[name.replace("/hgb/", f"/{NAME}/")] = raw[name]
        extras: dict[str, Any] = {"dist_score": [panel[k].dist_score for k in raw["fold"]], "sw_score": [panel[k].sw_score for k in raw["fold"]],
                  "transductive": 1.0, "fold_preprocessing_fold": 1.0, "impute_seconds": 2.0, "peak_rss_mb": 100.0}
        frame.assign(**{f"{STEM}/{key}": value for key, value in extras.items()}).to_csv(base / "csv" / f"{item.name}.csv", index=False)
        log += [f"2026-12-23 01:40:00 -0300 start {item.name}", f"2026-12-23 01:41:00 -0300 done {item.name}"]
    (base / "progress.log").write_text("\n".join(log) + "\n")


def _perfect_ledger(run: Path) -> None:
    for path in (run / "imputation").glob("imputation_fold_*_cells.csv"):
        cells = pd.read_csv(path, dtype=str, keep_default_na=False)
        cells.assign(imputed=cells["actual"]).to_csv(path, index=False)


def _selftest_files(processes: int) -> None:
    layout = {1: ["wdbc_20nan", "cmc_20nan"], 3: ["vehicle_probit_60nan"]}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepared = _fabricate(root, layout)
        _fabricate_hyperimpute(root, layout, prepared)
        for run in finished_runs(root, B2_ARMS[3]).values():
            _perfect_ledger(run)
        base = root / EXPERIMENT
        work, csv, progress = base / "work", base / "csv", base / "progress.log"

        def attempt() -> tuple[str, int]:
            return read(root, layout, "# selftest", processes, prepared)

        def refused(path: Path, change: Callable[[Path], object], needle: str, code: int = 3) -> None:
            kept = path.read_bytes()
            change(path)
            text, got = attempt()
            path.write_bytes(kept)
            assert got == code and needle in text and "NOT READ" in text and "## Block" not in text and " call" not in text, (needle, got, text)

        def edit(key: str, change: Callable[[Any], Any]) -> Callable[[Path], None]:
            def apply(path: Path) -> None:
                frame = pd.read_csv(path)
                frame[key] = change(frame[key])
                frame.to_csv(path, index=False)
            return apply

        text, code = attempt()
        assert code == 0, text
        # A perfect B2 ledger is at distance 0 from the truth: -100% on both distances, better or level, never worse.
        for measure in ("dist_score", "sw_score"):
            assert f"| {measure} | -100.0% · 1 / 0 / 0 |" in text.split("## Block 3")[1], text
        for needle in ("| 1 | wdbc | 15 | 2.0 | 2.0 | 100 | 45 | 15 |", "| 1 | catboost | 120 | 30 | 60 | 60 |", "| 3 | catboost | 60 | 15 | 30 | 30 |",
                       "| 1 | every column | 1 | ", "| 1 | some columns | 1 | ", "| 3 | no column | 1 | ", "| 1 | 6 / 6 | 30 / 30 | 0 | 6 / 6 | 6 / 6 (`e237-b1-b2`) |"):
            assert needle in text, (needle, text)
        assert "second read" not in text and "first of two" not in text
        raw = pd.concat([pd.read_csv(finished_runs(root, B2_ARMS[1])[("cmc_20nan", s)] / "metrics" / "raw_fold_metrics.csv") for s in SEEDS])
        ours, theirs = (raw[f"impute/induced{x}/impute_score"].to_numpy() for x in ("", "/baseline/hgb"))
        assert f"| cmc_20nan | 15 | {ours.mean():.4f} | {theirs.mean():.4f} | {ours.mean() / theirs.mean() - 1:+.1%} |" in text, text

        one, fold = csv / "cmc_20nan_s7002.csv", fold_directory(work, "cmc_20nan", 7002, 2)
        refused(one, Path.unlink, "cmc_20nan_s7002: no CSV")
        refused(one, lambda p: pd.read_csv(p).query("fold != 3").to_csv(p, index=False), "the CSV holds folds [1, 2, 4, 5], the ok results are [1, 2, 3, 4, 5]")
        refused(one, lambda p: pd.read_csv(p).drop(columns=f"{STEM}/sw_score").to_csv(p, index=False), f"the CSV lacks {STEM}/sw_score")
        refused(csv / "fills" / "cmc_20nan_s7002_fold4.csv", Path.unlink, "no fills file for folds 4")
        refused(progress, lambda p: p.write_text(p.read_text() + "2026-12-23 02:00:00 -0300 start cmc_20nan_s7002\n"), "cmc_20nan_s7002: item start")
        refused(progress, lambda p: p.write_text(""), "item not started")
        refused(fold / "result.json", lambda p: p.write_text(p.read_text().replace(NAME, "gain")), "folds [2] without a usable result")
        refused(fold / "result.json", lambda p: p.write_text(p.read_text().replace(f'"contract": {CONTRACT}', '"contract": 99')), "folds [2] without a usable result")
        refused(fold / "result.json", Path.unlink, "the CSV holds folds [1, 2, 3, 4, 5], the ok results are [1, 3, 4, 5]")
        run = finished_runs(root, B2_ARMS[1])[("wdbc_20nan", 7001)]
        refused(run / "imputation" / "imputation_fold_3_cells.csv", Path.unlink, "B2 wdbc_20nan_s7001")
        # Checks that need the numbers: exit 1, and still no score.
        refused(one, edit("impute/induced/baseline/mean_mode/rmse_num_z", lambda x: x * 1.01),
                "cmc_20nan: mean/mode, B2 seed 7002 fold 1 mean_mode/rmse_num_z: the CSV is not the run's\n", 1)  # and no value
        refused(one, edit(f"{STEM}/transductive", lambda x: x * 0), "cmc_20nan: not transductive", 1)
        refused(one, edit(f"{STEM}/fold_preprocessing_fold", lambda x: x * 0), "not fold_preprocessing_fold", 1)
        refused(one, edit(f"{STEM}/impute_score", lambda x: x * np.nan), "impute_score is not finite", 1)
        for key in RATIOS:
            refused(one, edit(f"{STEM}/{key}", lambda x: x + 1e-3), f"cmc_20nan_s7002 fold 1: the fills do not give the CSV's {key} again", 1)
        refused(csv / "fills" / "cmc_20nan_s7002_fold4.csv", lambda p: pd.read_csv(p).iloc[1:].to_csv(p, index=False), "fold 4: fills, cells differ: 1 missing", 1)
        refused(run / "metrics" / "raw_fold_metrics.csv", edit("impute/induced/baseline/mean_mode/rmse_num_z", lambda x: x * 1.01), "off the run's", 1)
        refused(run / "metrics" / "raw_fold_metrics.csv", edit("impute/induced/impute_score", lambda x: x * np.nan), "wdbc_20nan: a B2 impute_score is not finite", 1)

        # Failed folds: one over the time limit, one killed without a result, and every fold of an item.
        (fold / "result.json").write_text(json.dumps({"status": "failed", "error": "over 3600 s"}))
        (fold_directory(work, "cmc_20nan", 7002, 5) / "result.json").unlink()
        log = fold_directory(work, "cmc_20nan", 7002, 5) / "worker.log"
        refused(log, Path.unlink, "cmc_20nan_s7002: item done, folds [5] without a usable result")  # never ran: missing, not failed
        text, code = attempt()
        assert code == 3 and "the ok results are [1, 3, 4]" in text, text
        pd.read_csv(one).query("fold not in (2, 5)").to_csv(one, index=False)
        for k in (2, 5):
            (csv / "fills" / f"cmc_20nan_s7002_fold{k}.csv").unlink()
        for k in FOLDS:
            (fold_directory(work, "wdbc_20nan", 7003, k) / "result.json").write_text(json.dumps({"status": "failed", "error": "x"}))
        assert "wdbc_20nan_s7003: a CSV though no fold is ok" in attempt()[0]
        (csv / "wdbc_20nan_s7003.csv").unlink()
        text, code = attempt()
        assert code == 0 and "| cmc_20nan_s7002 fold 2 | over 3600 s |" in text and "| cmc_20nan_s7002 fold 5 | no result.json |" in text, text
        first, second = text.split("# The second read")
        second = second.split("## Beside")[0]
        gone = np.isin(np.arange(15), (6, 9))  # seed 7002's folds 2 and 5
        filled = np.where(gone, 1.0, theirs)
        for part, a, b, n in ((first, ours[~gone], theirs[~gone], 13), (second, ours, filled, 15)):
            assert f"| cmc_20nan | {n} | {a.mean():.4f} | {b.mean():.4f} | {a.mean() / b.mean() - 1:+.1%} |" in part, (n, part)
        assert "| wdbc_20nan | 10 |" in first and "| wdbc_20nan | 15 |" in second and "RMSE" not in second and "(first of two)" in first, text
        # wdbc's seed 7003 is all failed: HGB's distances on the other ten folds, 1.0 on its five.
        panel = {s: item_unit(Task(Item("wdbc_20nan", s, 1), finished_runs(root, B2_ARMS[1])[("wdbc_20nan", s)],
                                   {"hgb": root / "e238-panel" / "classics" / "fills"}, prepared["wdbc_20nan"])).rows for s in SEEDS}
        for key in ("dist_score", "sw_score"):
            a, b = (np.array([getattr(r, key) for s in SEEDS for r in panel[s] if r.method == m]) for m in ("b2", "hgb"))
            b[10:] = 1.0
            row = next(line for line in second.split("### 1.3")[1].splitlines() if line.startswith("| wdbc |"))
            assert f"| {a.mean() / b.mean() - 1:+.1%} · " in row, (key, row)
        lines = text.splitlines()
        assert all("transductive" in line for line in lines if "HyperImpute" in line)
        for at, line in enumerate(lines):  # every table: its header, or the nearest heading above it
            if line.startswith("|---"):
                title = next(above for above in reversed(lines[:at]) if above.startswith("#"))
                assert "transductive" in line or "transductive" in lines[at - 1] or "transductive" in title, (title, lines[at - 1])


def selftest(processes: int = 2) -> None:
    _selftest_calls()
    _selftest_files(processes)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=("coverage", "read"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the explore directory (B2 arms and e242-hyperimpute)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    if args.mode is None:
        parser.error("coverage, read or --selftest")
    if args.mode == "coverage":
        text, complete, _ = coverage(args.root, layout_of())
        print(text)
        sys.exit(0 if complete else 3)
    header, refused = header_of(sys.argv if argv is None else ["e242_read.py", *argv])
    if refused:
        sys.exit(f"read refused: {refused}")
    text, code = read(args.root, layout_of(), header, PROCESSES)
    print(text, end="")
    sys.exit(code)


if __name__ == "__main__":
    main()
