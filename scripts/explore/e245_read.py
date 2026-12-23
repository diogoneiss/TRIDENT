"""E245's read (ticket imputation-protocol/124, X27 / S2): the dispersion of B2's fills, and an equal-weight mixture, against
TabPFN v2.

    uv run --python 3.11 python -B scripts/explore/e245_read.py coverage [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e245_read.py read [--root DIR] > docs/reports/e245-dispersion.md
    uv run --python 3.11 python -B scripts/explore/e245_read.py --selftest

Run from the checkout root. ``coverage`` counts files and folds only and exits 3 while an item is missing; ``read`` prints
the same coverage first and, while an item is missing, nothing else (exit 3). ``read`` refuses to run while this file or the
tracked code under ``scripts/`` and ``src/`` differs from the commit. ``PANEL_PROCESSES`` (default 8) worker processes, one
BLAS thread each.

It reads B2's fold ledgers (``e237-b1-b2``, ``e236-b2-b2``, ``e237-b3-b2``, ``induced`` cells) and TabPFN v2's fills and frozen
records through ``e238_panel``'s lookup. Each fold is rebuilt and checked as E238's panel does (a mismatch: no score, exit 1);
TabPFN's cells must be the ledger's (check 1) and both methods' rescored ``impute_score`` their records' (check 2). A
(variant, seed) that fails either is dropped and listed; a block with a variant left without any fold gets no call.

Per fold, on the standardized values: r = the mean over numerical columns of sd(fills) / sd(truths) over the scored cells (ADR
0025, ``metric_panel.panel``), a column whose truths are all equal left out. The measure is |r - 1|, B2 minus TabPFN v2; lower is
better. Rules:

- Block 1 (10 tables with numbers x 4 rates), primary: two-sided Wilcoxon over tables of the mean difference, p < 0.05.
- Blocks 2 and 3: supported with better on at least half the variants and worse on at most 1; refuted with more worse than better.
- Mixture (Block 1): the mean of the two fills on numbers, B2's category elsewhere (E60); a variant counts when its
  ``impute_score`` is better than both. 13 or more of 40: complementary; 3 or fewer: not complementary.

A variant's call is the Nadeau-Bengio 95% interval at 1/4; 2/7 and the older t rule are beside, without a call, as are the
mean over columns of |r - 1| and the mean per-column 1-Wasserstein distance.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # before numpy and e238_panel load; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")
    os.environ.setdefault("PANEL_PROCESSES", "8")

import argparse  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.stats import wasserstein_distance  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import KEYS, read_fills  # noqa: E402
from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.explore.e236_read import BLOCKS, SEEDS, Across, Pair, _num, _p, across, grid, tally_call  # noqa: E402
from scripts.explore.e238_panel import (  # noqa: E402
    FOLDS, PROCESSES, Item, Layout, ObjectArray, Task, _edit_csv, _edit_ledger, _fabricate, _folds_complete, _observed_cell, aligned,
    b2_complete, fills_dir, gate, load, provenance, read_ledger, rebuild_problem, record_path, tasks_of,
)
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.e241_read import PRIMARY_RULE, RULES  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.training.data import build_folds, fold_scaled  # noqa: E402
from src.training.imputation_metrics import NUMERICAL, mean_mode_baselines, score_cells  # noqa: E402
from src.training.types import PreparedDataset  # noqa: E402

NO_NUMBERS = ("tic-tac-toe", "splice")  # Block 1's tables without a numerical column (the ticket)
RECORD = "impute/induced/baseline/tabpfn/impute_score"
COMPLEMENTARY, NOT_COMPLEMENTARY = 13, 3  # variants of Block 1's 40
SPREAD = {"dev": "abs(r − 1), the measure", "col_dev": "mean over columns of abs(r − 1), beside", "w1": "per-column 1-Wasserstein distance (z), beside"}  # no "|" inside a Markdown table
Frames = Mapping[str, pd.DataFrame]  # variant -> one row per (seed, fold), "<method>/<measure>"


@dataclass
class Result:
    item: Item
    rows: list[dict[str, float]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # the fold's rebuild is not its run's: the read stops
    excluded: list[str] = field(default_factory=list)  # gate failures: the item is dropped
    flagged: list[str] = field(default_factory=list)


def layout_of() -> dict[int, list[str]]:
    return {block: [v for v in grid(block, BLOCKS[block]) if table_of(v) not in NO_NUMBERS] for block in (1, 2, 3)}


def coverage(root: Path, layout: Layout) -> tuple[str, bool]:
    """Items found per block and source; reads fold numbers and headers, never a score."""
    rows, missing = [], []
    for block, variants in layout.items():
        runs = finished_runs(root, B2_ARMS[block])
        items = [Item(v, s, block) for v in variants for s in SEEDS]
        absent = {f"B2 (`{B2_ARMS[block]}`, ledgers)": [i.name for i in items if not b2_complete(runs.get((i.variant, i.seed)), i)],
                  "TabPFN v2 record": [i.name for i in items if not _folds_complete(record_path("tabpfn", i, root), RECORD)],
                  "TabPFN v2 fills": [i.name for i in items if fills_dir("tabpfn", i, root) is None]}
        rows += [[str(block), what, f"{len(items) - len(names)} / {len(items)}"] for what, names in absent.items()]
        missing += [f"{what} {name}" for what, names in absent.items() for name in names]
    text = markdown(["block", "source", "items with 5 folds / expected"], rows)
    if missing:
        text += f"\n\n**Incomplete: {len(missing)} missing.** First of them: " + ", ".join(missing[:20]) + "."
    return text, not missing


def spread(cells: pd.DataFrame) -> dict[str, float]:
    """r, |r - 1|, the mean over columns of |r - 1| and of the 1-Wasserstein distance, on one fold's cells."""
    ratios, distances = [], []
    for _, group in cells[cells["kind"] == NUMERICAL].groupby("column"):
        actual, imputed = group["actual"].to_numpy(dtype=float), group["imputed"].to_numpy(dtype=float)
        distances.append(float(wasserstein_distance(imputed, actual)))
        if np.ptp(actual) > 0:  # not sd > 0, metric_panel's guard: rounding leaves equal truths an sd near 1e-17
            ratios.append(float(imputed.std() / actual.std()))
    w1 = float(np.mean(distances)) if distances else float("nan")
    if not ratios:
        return {"r": float("nan"), "dev": float("nan"), "col_dev": float("nan"), "w1": w1}
    r = float(np.mean(ratios))
    return {"r": r, "dev": abs(r - 1), "col_dev": float(np.mean(np.abs(np.array(ratios) - 1))), "w1": w1}


def mixture(b2: ObjectArray, tabpfn: ObjectArray, numeric: NDArray[np.bool_]) -> ObjectArray:
    """E60's blend (``tabpfn_blend.blend``, where it is inline): the mean on numbers, B2's category elsewhere."""
    return np.array([(float(a) + float(b)) / 2 if number else a for a, b, number in zip(b2, tabpfn, numeric)], dtype=object)


def item_unit(root: Path, task: Task) -> Result:
    item, result = task.item, Result(task.item)
    whole = task.prepared if task.prepared is not None else load(item.variant)
    numerical, categorical = list(whole.numerical_columns), list(whole.categorical_columns)
    raw = pd.read_csv(task.run / "metrics" / "raw_fold_metrics.csv").set_index("fold")
    recorded = {"b2": raw["impute/induced/impute_score"], "tabpfn": pd.read_csv(record_path("tabpfn", item, root)).set_index("fold")[RECORD]}
    for k, split in enumerate(build_folds(whole.frame, whole.label_column, 5, item.seed), start=1):
        features = fold_scaled(whole, split).frame.drop(columns=[whole.label_column])
        train = features.iloc[np.asarray(split.train_indices)].reset_index(drop=True)
        test = features.iloc[np.asarray(split.test_indices)].reset_index(drop=True)
        cells, naive = read_ledger(task.run, k, "induced"), mean_mode_baselines(train, numerical, categorical)
        problem = rebuild_problem(test, cells, "induced", numerical)
        if problem is None:  # the mean/mode's own errors, as e238_panel.item_unit checks them
            mine = score_cells(cells[KEYS].assign(imputed=cells["column"].map(naive)), naive).metrics
            for metric in ("rmse_num_z", "acc_cat"):
                key = f"impute/induced/baseline/mean_mode/{metric}"
                logged = float(raw[key].loc[k]) if key in raw.columns else float("nan")
                if metric in mine and np.isfinite(logged) and not np.isclose(mine[metric], logged, rtol=1e-6, atol=0.0):
                    problem = f"mean/mode {metric} off the run's"
        if problem is not None:
            result.problems.append(f"{item.name} fold {k}: {problem}")
            continue
        values, why = aligned(cells, read_fills(task.fills["tabpfn"] / f"{item.name}_fold{k}.csv"), "tabpfn")
        if values is None:
            result.excluded.append(f"TabPFN v2 {item.name} fold {k}: check 1, {why}")
            continue
        b2 = cells["imputed"].to_numpy(dtype=object)
        fills = {"b2": b2, "tabpfn": values}
        if item.block == 1:
            fills["mix"] = mixture(b2, values, (cells["kind"] == NUMERICAL).to_numpy(dtype=bool))
        row: dict[str, float] = {"seed": item.seed, "fold": k}
        for method, fill in fills.items():
            scored = cells[KEYS].assign(imputed=fill)
            row[f"{method}/impute_score"] = float(score_cells(scored, naive).metrics.get("impute_score", float("nan")))
            row |= {f"{method}/{measure}": value for measure, value in spread(scored).items()}
            if method in recorded:
                verdict, drift = gate(row[f"{method}/impute_score"], float(recorded[method].loc[k]))
                line = f"{'B2' if method == 'b2' else 'TabPFN v2'} {item.name} fold {k}: check 2, drift {drift:.2e}"
                if verdict != "ok":
                    (result.excluded if verdict == "excluded" else result.flagged).append(line)
        result.rows.append(row)
    return result


def differences(frames: Frames, a: str, b: str, measure: str) -> dict[str, pd.DataFrame]:
    """Fold-paired a minus b; a fold where no column has two distinct truths has no r, so it leaves the pairs."""
    return {v: f[["seed", "fold"]].assign(diff=f[f"{a}/{measure}"] - f[f"{b}/{measure}"]).dropna() for v, f in frames.items()}


def judged(folds: Frames, rule: str = PRIMARY_RULE) -> dict[str, str]:
    """Variant -> better / none / worse for the first side; every measure here is lower-is-better."""
    return {v: RULES[rule](f) for v, f in folds.items()}


def over_tables(folds: Frames) -> Across:
    """``e236_read.across`` on absolute mean differences (its ``gap`` is relative elsewhere): the ticket's unit."""
    return across({v: Pair(0.0, 0.0, float(f["diff"].mean()), "none", len(f), SEEDS) for v, f in folds.items()}, "dispersion")


def primary_call(result: Across) -> str:
    if not result.p < 0.05 or result.a_ahead is None:
        return "mixed"
    return "supported" if result.a_ahead else "refuted"


def mixture_call(count: int) -> str:
    return "complementary" if count >= COMPLEMENTARY else "not complementary" if count <= NOT_COMPLEMENTARY else "no call"


def _count(calls: Mapping[str, str]) -> str:
    return " / ".join(str(list(calls.values()).count(name)) for name in ("better", "none", "worse"))


def _interval(folds: pd.DataFrame) -> str:
    mean, low, high = nadeau_bengio_interval(folds["diff"])
    return f"{mean:+.4f} [{low:+.4f}, {high:+.4f}]"


def render_block(block: int, variants: Sequence[str], frames: Frames) -> list[str]:
    absent = [v for v in variants if v not in frames]
    dev = differences(frames, "b2", "tabpfn", "dev")
    calls, n = judged(dev), len(variants)
    out = [f"## Block {block}: {n} variants", ""]
    if absent:
        out += [f"Without any fold: {', '.join(absent)}; no call on this block.", ""]
    if block == 1:
        test = over_tables(dev)
        said = "NOT EVALUABLE" if absent else primary_call(test).upper()
        out += [f"- **Primary call, |r − 1|, B2 minus TabPFN v2, two-sided Wilcoxon over {test.tables} tables: {said}**, p {_p(test.p)}, "
                f"median table difference {test.median:+.4f}.",
                "- Rule: supported with p < 0.05 and B2 closer to the truth's spread; refuted with p < 0.05 and TabPFN v2 closer; mixed otherwise."]
    else:
        listed = list(calls.values())
        said = "NOT EVALUABLE" if absent else tally_call(listed.count("better"), listed.count("worse"), n).upper()
        out += [f"- **Block {block} call, |r − 1|, B2 against TabPFN v2 ({PRIMARY_RULE}): {said}**, better / none / worse {_count(calls)} of {n}.",
                "- Rule: supported with better on at least half and worse on at most 1; refuted with more worse than better; mixed otherwise."]
    rows = []
    for measure, label in SPREAD.items():
        folds = differences(frames, "b2", "tabpfn", measure)
        test = over_tables(folds)
        rows.append([label, f"{test.median:+.4f}", *(_count(judged(folds, rule)) for rule in RULES), f"{_p(test.p)} (n {test.tables})"])
    out += ["", f"### {block}.1 B2 minus TabPFN v2: better / none / worse per variant", "",
            markdown(["measure", "median table difference", *RULES, "Wilcoxon p over tables"], rows), "",
            f"### {block}.2 Dispersion per variant", "",
            markdown(["variant", "r, B2", "r, TabPFN v2", "abs(r − 1), B2", "abs(r − 1), TabPFN v2", "difference [NB 1/4]", "call"],
                     [[v, *(_num(float(frames[v][key].mean())) for key in ("b2/r", "tabpfn/r", "b2/dev", "tabpfn/dev")), _interval(dev[v]), calls[v]]
                      for v in variants if v in frames])]
    if block == 1:
        against = {name: differences(frames, "mix", name, "impute_score") for name in ("b2", "tabpfn")}
        both = {rule: [v for v in frames if judged(against["b2"], rule)[v] == judged(against["tabpfn"], rule)[v] == "better"] for rule in RULES}
        count = len(both[PRIMARY_RULE])
        said = "NOT EVALUABLE" if absent else mixture_call(count).upper()
        out += ["", "### 1.3 The equal-weight mixture, `impute_score`", "",
                f"- **Mixture call ({PRIMARY_RULE}): {said}**, better than both on {count} of {n}: {', '.join(both[PRIMARY_RULE]) or 'none'}.",
                f"- Rule: complementary with {COMPLEMENTARY} or more of 40; not complementary with {NOT_COMPLEMENTARY} or fewer; no call in between.", "",
                markdown(["mixture", *RULES], [["better than both", *(str(len(both[rule])) for rule in RULES)],
                                               *([f"against {label}, better / none / worse", *(_count(judged(against[name], rule)) for rule in RULES)]
                                                 for name, label in (("b2", "B2"), ("tabpfn", "TabPFN v2")))]), "",
                markdown(["variant", "B2", "TabPFN v2", "mixture", "mixture − B2 [NB 1/4]", "mixture − TabPFN v2 [NB 1/4]", "both"],
                         [[v, *(_num(float(frames[v][f"{m}/impute_score"].mean())) for m in ("b2", "tabpfn", "mix")),
                           *(_interval(against[m][v]) for m in ("b2", "tabpfn")), "yes" if v in both[PRIMARY_RULE] else "no"]
                          for v in variants if v in frames])]
    return [*out, ""]


def read(root: Path, layout: Layout, header: str, processes: int,
         prepared: Mapping[str, PreparedDataset] | None = None) -> tuple[str, int]:
    """The report and its exit code: 3 with coverage only, 1 when a fold's rebuild is not its run's (no score), 0 read."""
    text, complete = coverage(root, layout)
    if not complete:
        return f"{header}\n\n## Coverage: NOT READ\n\n{text}\n", 3
    tasks, _ = tasks_of(root, layout, prepared)
    if processes <= 1:
        results = [item_unit(root, task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=processes) as pool:
            results = list(pool.map(partial(item_unit, root), tasks))
    problems = [p for r in results for p in r.problems]
    if problems:
        return f"{header}\n\n## NOT READ: folds whose rebuild does not reproduce the run\n\n" + "\n".join(f"- {p}" for p in problems) + "\n", 1
    excluded, flagged = [e for r in results for e in r.excluded], [f for r in results for f in r.flagged]
    kept = [r for r in results if not r.excluded]
    no_r = [f"{r.item.name} fold {row['fold']}" for r in kept for row in r.rows if np.isnan(row["b2/r"])]
    out = [header, "", "r: per numerical column sd(fills) / sd(truths) over the scored cells, averaged over columns; |r − 1| is 0 when the "
           "fills spread as the truths do. Differences are B2 minus TabPFN v2, lower is better. NB: Nadeau–Bengio 95% interval over the "
           "(seed, fold) pairs at that test/train ratio; 1/4 carries the calls, 2/7 and the older t rule are beside.", "",
           "## Coverage and gate", "", text, "",
           f"Items dropped by the gate: {len(results) - len(kept)} of {len(results)}" + (" (" + "; ".join(excluded) + ")." if excluded else "."), "",
           f"Folds flagged (drift within 0.005) and kept: {len(flagged)}" + (" (" + "; ".join(flagged) + ")." if flagged else "."), "",
           f"Folds without r (no column with two distinct truths), out of the dispersion pairs: {len(no_r)}"
           + (" (" + "; ".join(no_r) + ")." if no_r else "."), ""]
    for block, variants in layout.items():
        rows = {v: [row for r in kept if r.item.variant == v and r.item.block == block for row in r.rows] for v in variants}
        out += render_block(block, variants, {v: pd.DataFrame(found) for v, found in rows.items() if found})
    return "\n".join(out), 0


def _designed(variants: Sequence[str], b2: Mapping[str, float], mixed: Sequence[str] = ()) -> dict[str, pd.DataFrame]:
    """15 folds per variant, TabPFN's |r - 1| at 0.3 and B2's at 0.3 + ``b2[variant]``, the mixture ahead of both on ``mixed``
    and otherwise ahead of B2 alone; the noise is far below the differences. Each table's differences are scaled by its own
    factor around 1, so the Wilcoxon has no ties."""
    out, tables = {}, list(dict.fromkeys(map(table_of, variants)))
    for v in variants:
        factor = 1 + (tables.index(table_of(v)) - (len(tables) - 1) / 2) / 1000
        noise = np.tile([-2e-4, -1e-4, 0.0, 1e-4, 2e-4], 3)
        frame = pd.DataFrame({"seed": np.repeat(SEEDS, 5), "fold": np.tile(FOLDS, 3)})
        for measure in ("r", *SPREAD):
            frame[f"b2/{measure}"], frame[f"tabpfn/{measure}"] = 0.3 + b2[v] * factor + noise, 0.3
        frame["b2/impute_score"], frame["tabpfn/impute_score"], frame["mix/impute_score"] = 0.6, 0.5, (0.4 if v in mixed else 0.55) + noise
        out[v] = frame
    return out


def selftest(processes: int = 2) -> None:
    # The two mean/sd pieces by hand: fills c times the truths spread c times as much; column a at 0.5, b at 1.7, so r = 1.1,
    # |r - 1| = 0.1 and the mean of |r - 1| is 0.6. W1 of x against c x on [-2, -1, 1, 2] is 1.5 |1 - c|: 0.75 and 1.05.
    a = np.array([-2.0, -1.0, 1.0, 2.0])
    cells = pd.DataFrame({"row": range(12), "column": ["a"] * 4 + ["b"] * 4 + ["u"] * 4, "kind": [NUMERICAL] * 8 + ["categorical"] * 4,
                          "actual": np.array([*a, *a, "p", "p", "q", "q"], dtype=object),
                          "imputed": np.array([*(0.5 * a), *(1.7 * a), "p", "q", "q", "q"], dtype=object)})
    found = spread(cells)
    assert np.allclose([found[k] for k in ("r", "dev", "col_dev", "w1")], [1.1, 0.1, 0.6, 0.9]), found
    from scripts.experiments.metric_panel import panel
    theirs = panel(cells.assign(twin=False, with_context=True), {"a": 0.0, "b": 0.0, "u": "p"})
    assert np.isclose(found["r"], theirs["dispersion"]) and np.isclose(found["w1"], theirs["wasserstein"])
    # A column of equal truths has no ratio (its W1 stays), whatever rounding makes of its sd.
    flat = pd.DataFrame({"row": range(7), "column": "c", "kind": NUMERICAL, "actual": [0.1] * 7, "imputed": [0.1 + 0.2 * i for i in range(7)]})
    more = spread(pd.concat([cells, flat]))
    assert np.isclose(more["r"], 1.1) and np.isclose(more["w1"], (0.75 + 1.05 + 0.6) / 3), more
    alone = spread(flat)
    assert np.isnan([alone["r"], alone["dev"], alone["col_dev"]]).all() and np.isclose(alone["w1"], 0.6), alone
    # Too wide is as far from the truth as too narrow.
    assert np.isclose(spread(cells.iloc[:4].assign(imputed=1.5 * a))["dev"], spread(cells.iloc[:4])["dev"])
    # The mixture: opposite errors cancel, the category is B2's.
    mixed = mixture(np.array([1.5, -3.0, "p"], dtype=object), np.array([0.5, -1.0, "q"], dtype=object), np.array([True, True, False]))
    assert list(mixed) == [1.0, -2.0, "p"]

    assert [mixture_call(k) for k in (40, 13, 12, 4, 3, 0)] == ["complementary"] * 2 + ["no call"] * 2 + ["not complementary"] * 2
    assert [primary_call(Across(10, 0.0, p, ahead)) for p, ahead in ((0.049, True), (0.049, False), (0.05, True), (0.05, False), (0.01, None),
                                                                     (float("nan"), None))] == ["supported", "refuted", *["mixed"] * 4]
    assert [tally_call(b, w, 16) for b, w in ((8, 1), (8, 2), (7, 1), (7, 7), (7, 8))] == ["supported", "mixed", "mixed", "mixed", "refuted"]

    layout = layout_of()
    assert {b: len(v) for b, v in layout.items()} == {1: 40, 2: 16, 3: 8} and len({table_of(v) for v in layout[1]}) == 10
    one = layout[1]
    # Block 1: all ten tables one way is p = 2 / 2^10; signs alternating over ranks 1 to 10 sum to 25 against 30, its p counted
    # over the 2^10 sign patterns.
    sums = [sum(i + 1 for i in range(10) if pattern >> i & 1) for pattern in range(1024)]
    alternating = 2 * sum(total <= 25 for total in sums) / 1024
    for b2, said, p in ((dict.fromkeys(one, -0.1), "SUPPORTED", "p 0.00195"), (dict.fromkeys(one, 0.1), "REFUTED", "p 0.00195"),
                        ({v: -0.1 if i // 4 % 2 else 0.1 for i, v in enumerate(one)}, "MIXED", f"p {alternating:.3g}")):
        text = "\n".join(render_block(1, one, _designed(one, b2, one[:13])))
        assert f"Wilcoxon over 10 tables: {said}**, {p}," in text, text
        assert "COMPLEMENTARY**, better than both on 13 of 40" in text and "NOT COMPLEMENTARY" not in text, text
    # The unit is the mean of absolute differences over the four rates: -0.4 and three times 0.1 is -0.025 a table.
    uneven = render_block(1, one, _designed(one, {v: -0.4 if v.endswith("_20nan") else 0.1 for v in one}))
    assert "SUPPORTED**, p 0.00195, median table difference -0.0250" in uneven[2] and "10 / 0 / 30" in "\n".join(uneven), uneven
    for k, said in ((12, "NO CALL"), (4, "NO CALL"), (3, "NOT COMPLEMENTARY")):
        text = "\n".join(render_block(1, one, _designed(one, dict.fromkeys(one, 0.0), one[:k])))
        assert f"(NB 1/4): {said}**, better than both on {k} of 40" in text, text
        assert f"| against TabPFN v2, better / none / worse | {k} / 0 / {40 - k} |" in text, text
    for block, better, worse, said in ((2, 8, 1, "SUPPORTED"), (2, 8, 2, "MIXED"), (2, 7, 0, "MIXED"), (2, 2, 3, "REFUTED"),
                                       (3, 4, 1, "SUPPORTED"), (3, 3, 0, "MIXED"), (3, 0, 1, "REFUTED")):
        names = layout[block]
        b2 = {v: -0.1 if i < better else 0.1 if i < better + worse else 0.0 for i, v in enumerate(names)}
        text = "\n".join(render_block(block, names, _designed(names, b2)))
        assert f"(NB 1/4): {said}**, better / none / worse {better} / {len(names) - better - worse} / {worse} of" in text, text
        assert "mixture" not in text, text
    # Differences between two rules' margins (t 0.975 at 14 df = 2.1448): both calls follow NB 1/4, not NB 2/7 and not the older
    # t. The other measures have B2 behind, so the calls read |r - 1| alone.
    wave = np.tile([-0.01, 0.01, -0.01, 0.01, 0.0], 3)
    for narrow, wide, said, tallied, count in ((1 / 4, 2 / 7, "SUPPORTED", "16 / 0 / 0", 40), (0, 1 / 4, "MIXED", "0 / 16 / 0", 0)):
        gap = wave.std(ddof=1) * 2.1448 * (np.sqrt(1 / 15 + narrow) + np.sqrt(1 / 15 + wide)) / 2
        for block in (1, 2):
            frames = {v: f.assign(**{"b2/dev": f["tabpfn/dev"] - gap + wave, "mix/impute_score": f["tabpfn/impute_score"] - gap + wave})
                      for v, f in _designed(layout[block], dict.fromkeys(layout[block], 0.1)).items()}
            text = "\n".join(render_block(block, layout[block], frames))
            assert (f"better than both on {count} of 40" if block == 1 else f"(NB 1/4): {said}**, better / none / worse {tallied} of") in text, text
            assert "Wilcoxon over 10 tables: SUPPORTED" in text or block == 2, text
    fewer = "\n".join(render_block(1, one, _designed(one[1:], dict.fromkeys(one, -0.1))))
    assert fewer.count("NOT EVALUABLE") == 2 and "SUPPORTED" not in fewer, fewer

    small = {1: ["wdbc_20nan", "cmc_20nan"], 3: ["vehicle_probit_60nan"]}  # e238_panel's fabricated tables
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepared = _fabricate(root, small)

        def run() -> tuple[str, int]:
            return read(root, small, "# selftest", processes, prepared)

        text, code = run()
        assert code == 0 and "Items dropped by the gate: 0 of 9." in text and "kept: 0." in text, text
        # The report's numbers recomputed from the files with pandas, on a table with categories.
        runs = finished_runs(root, B2_ARMS[1])
        folds = []
        for seed in SEEDS:
            for k in FOLDS:
                ledger = pd.read_csv(runs[("cmc_20nan", seed)] / "imputation" / f"imputation_fold_{k}_cells.csv")
                other = pd.read_csv(root / "e238-offline" / "tabpfn" / "fills" / f"cmc_20nan_s{seed}_fold{k}.csv")
                both = ledger.merge(other[["row", "column", "tabpfn"]], on=["row", "column"])
                numbers = both[both["kind"] == NUMERICAL].astype({"actual": float, "imputed": float, "tabpfn": float})
                sd = numbers.groupby("column")[["actual", "imputed", "tabpfn"]].std().query("actual > 0")
                r = (sd["imputed"] / sd["actual"]).mean(), (sd["tabpfn"] / sd["actual"]).mean()
                # impute_score from the pooled squares: the run's own mean/mode errors are the denominators
                naive = pd.read_csv(runs[("cmc_20nan", seed)] / "metrics" / "raw_fold_metrics.csv").set_index("fold").loc[k]
                rmse = np.sqrt((((numbers["imputed"] + numbers["tabpfn"]) / 2 - numbers["actual"]) ** 2).mean())
                words = both[both["kind"] != NUMERICAL]
                error = (words["imputed"] != words["actual"]).mean()
                missed = 1 - naive["impute/induced/baseline/mean_mode/acc_cat"]  # 0: score_cells takes 1 + error, not the ratio
                score = (len(numbers) * rmse / naive["impute/induced/baseline/mean_mode/rmse_num_z"]
                         + len(words) * (error / missed if missed else 1 + error)) / len(both)
                folds.append([*r, abs(r[0] - 1), abs(r[1] - 1), score])
        means = np.nanmean(folds, axis=0)
        assert "of the dispersion pairs: 2 (cmc_20nan_s7003 fold 5; vehicle_probit_60nan_s7001 fold 4)." in text, text
        assert "| cmc_20nan | " + " | ".join(f"{x:.4f}" for x in means[:4]) + " | " in text, (means, text)
        line = next(x for x in text.split("### 1.3")[1].splitlines() if x.startswith("| cmc_20nan |"))
        assert line.split(" | ")[3] == f"{means[4]:.4f}", (means, line)

        # A missing file: coverage only, exit 3.
        run_dir, record = runs[("wdbc_20nan", 7001)], record_path("tabpfn", Item("wdbc_20nan", 7001, 1), root)
        fills = root / "e238-offline" / "tabpfn" / "fills"
        for path, needle in ((run_dir / "imputation" / "imputation_fold_3_cells.csv", "ledgers) wdbc_20nan_s7001"),
                             (record, "TabPFN v2 record wdbc_20nan_s7001"), (fills / "vehicle_probit_60nan_s7003_fold5.csv", "TabPFN v2 fills vehicle_probit_60nan_s7003")):
            kept = path.read_bytes()
            path.unlink()
            text, code = run()
            path.write_bytes(kept)
            assert code == 3 and needle in text and "NOT READ" in text and "## Block" not in text, text
        # The gate: a flagged drift stays; B2 off its record, TabPFN off its cells: the item goes; a variant with none: no call.
        _edit_csv(record, 2, RECORD, 1e-4)
        _edit_csv(runs[("cmc_20nan", 7003)] / "metrics" / "raw_fold_metrics.csv", 1, "impute/induced/impute_score", 0.01)
        for seed in SEEDS:
            path = fills / f"vehicle_probit_60nan_s{seed}_fold1.csv"
            pd.read_csv(path).iloc[1:].to_csv(path, index=False)
        text, code = run()
        for needle in ("kept: 1 (TabPFN v2 wdbc_20nan_s7001 fold 2: check 2, drift 1.00e-04)", "Items dropped by the gate: 4 of 9",
                       "B2 cmc_20nan_s7003 fold 1: check 2, drift 1.00e-02", "vehicle_probit_60nan_s7002 fold 1: check 1, cells differ: 1 missing",
                       "Without any fold: vehicle_probit_60nan; no call on this block", "Block 3 call, |r − 1|, B2 against TabPFN v2 (NB 1/4): NOT EVALUABLE"):
            assert code == 0 and needle in text, (needle, text)
        # A fold rebuilt unlike its run: no score, exit 1.
        _edit_csv(run_dir / "metrics" / "raw_fold_metrics.csv", 2, "impute/induced/baseline/mean_mode/rmse_num_z", 1e-3)
        _edit_ledger(runs[("wdbc_20nan", 7002)], 4, _observed_cell)
        text, code = run()
        assert code == 1 and "## Block" not in text and "wdbc_20nan_s7001 fold 2: mean/mode rmse_num_z off" in text, text
        assert "wdbc_20nan_s7002 fold 4: 1 induced cells observed" in text, text


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=("coverage", "read"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the explore directory (B2 arms, records, fills)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    if args.mode is None:
        parser.error("coverage, read or --selftest")
    if args.mode == "coverage":
        text, complete = coverage(args.root, layout_of())
        print(text)
        sys.exit(0 if complete else 3)
    head, refused = provenance(sys.argv if argv is None else ["e245_read.py", *argv])
    # provenance does not see this file while it is untracked
    if refused or subprocess.run(["git", "status", "--porcelain", "--", __file__], cwd=REPO, capture_output=True, text=True, check=True).stdout:
        sys.exit(f"read refused: {refused or 'this reader is not committed (ticket 124)'}")
    title = "# E245 · Dispersion of the fills, and an equal-weight mixture: B2 against TabPFN v2 (ticket 124)"
    text, code = read(args.root, layout_of(), f"{title}\n\n{head.split(chr(10) * 2, 1)[1]}", PROCESSES)
    print(text)
    sys.exit(code)


if __name__ == "__main__":
    main()
