"""E236 Block 1 against each classical baseline, one by one: a post-hoc, descriptive addendum (no call).

    uv run --python 3.11 python -B scripts/explore/e236_baselines.py [--root DIR] > docs/reports/e236-block1-baselines.md
    uv run --python 3.11 python -B scripts/explore/e236_baselines.py --e237 > docs/reports/e237-block1-baselines.md
    uv run --python 3.11 python -B scripts/explore/e236_baselines.py --selftest

``--e237`` adds E237's B2 (`e237-b1-b2`, ticket imputation-protocol/119) as a third arm: B2 against each baseline and a
B2 column per table; the v2 and v1 rows and the reproduction check are unchanged.

Reads only E236 Block 1's two experiments (hardcoded below), through the reader's own helpers (scripts/explore/e236_read.py):
each baseline is taken from the same run, on the same folds, as the arm it is compared with. Exits 1, writing no report,
when the bar, strong_live or missForest rows, or the per-table v2, v1 and missForest means, differ from
docs/reports/e236-block1.md (the Block 1 read).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.explore.e236_read import (  # noqa: E402
    DASH,
    MCAR,
    PRIMARY,
    SEEDS,
    Arm,
    Pair,
    _against,
    _fake_run,
    _name,
    _p,
    _pct,
    _table_cell,
    _tally,
    _values,
    across,
    population_of,
    run_rows,
)
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown  # noqa: E402

EXPERIMENTS = {"v2": "e236-b1-v2", "v1": "e236-b1-v1"}  # Block 1 only: never glob e236-*
E237 = {"B2": "e237-b1-b2"}
BASELINES = ("mean_mode", "knn5", "knn10", "hgb", "lgbm", "missforest", "ice", "softimpute", "condexp")
ENVELOPES = ("bar", "strong_live")
LABELS = {"knn5": "kNN5", "knn10": "kNN10", "hgb": "HGB", "lgbm": "LightGBM (`lgbm`)", "ice": "ICE",
          "softimpute": "softImpute"}
CHECKED = ("bar", "strong_live", "missforest")  # rows that must equal section 3 of the Block 1 read
BLOCK1 = REPO / "docs" / "reports" / "e236-block1.md"
FIRST_LINE = ("Post-hoc, descriptive addendum to E236 Block 1, computed 2026-12-18 after Block 1's single read, "
              "requested by the user; no call.")
Row = tuple[str, str, str, str, str, str, str]  # A, B, tables, variants, median gap, Wilcoxon p, tally


def label(name: str) -> str:
    return LABELS.get(name, _name(name))


def load(root: Path, experiment: str, variants: set[str]) -> Arm:
    """As e236_read.load_arm, plus ``<baseline>/impute_score`` read from each run's own fold table (NaN where not
    logged); no dist_score ledgers (impute_score only)."""
    parts: dict[str, list[pd.DataFrame]] = {}
    for (variant, seed), run in sorted(finished_runs(root, experiment).items()):
        if variant not in variants or seed not in SEEDS:
            continue
        raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv")
        rows = run_rows(raw, seed, {})
        for name in BASELINES:
            rows[f"{name}/impute_score"] = _values(raw, f"impute/{population_of(raw)}/baseline/{name}/impute_score")
        parts.setdefault(variant, []).append(rows)
    return {variant: pd.concat(frames, ignore_index=True) for variant, frames in parts.items()}


def results(arms: Mapping[str, Arm]) -> dict[tuple[str, str], dict[str, Pair]]:
    return {(a, b): _against(arms, a, b, "impute_score") for a in arms for b in (*BASELINES, *ENVELOPES)}


def summary_rows(res: Mapping[tuple[str, str], Mapping[str, Pair]]) -> list[Row]:
    rows: list[Row] = []
    for (a, b), pairs in res.items():
        test = across(pairs, "impute_score")  # the per-table mean gaps, as section 3 of the Block 1 read
        if not pairs:
            rows.append((a, label(b), str(test.tables), "0", DASH, DASH, DASH))
            continue
        rows.append((a, label(b), str(test.tables), str(len(pairs)), _pct(test.median), _p(test.p), _tally(pairs)))
    return rows


def matrix(arms: Mapping[str, Arm], res: Mapping[tuple[str, str], Mapping[str, Pair]], tables: tuple[str, ...],
           levels: tuple[str, ...]) -> list[list[str]]:
    """Per table, the mean over levels of paired means: v2 and v1 on the folds they share, each baseline from v2's runs
    on v2's folds (section 5 of the Block 1 read)."""
    arm_pairs = _against(arms, "v2", "v1", "impute_score")
    b2_pairs = _against(arms, "B2", "v2", "impute_score") if "B2" in arms else None  # B2 on the folds it shares with v2
    return [[table, _table_cell(arm_pairs, table, levels, "a"), _table_cell(arm_pairs, table, levels, "b"),
             *(_table_cell(res[("v2", b)], table, levels, "b") for b in BASELINES),
             *([_table_cell(b2_pairs, table, levels, "a")] if b2_pairs is not None else [])] for table in tables]


def arms_agree(arms: Mapping[str, Arm]) -> dict[str, float]:
    """Per baseline, the largest |v2 run's value - v1 run's value| over shared (variant, seed, fold); NaN if none."""
    out: dict[str, float] = {}
    for name in BASELINES:
        diffs = []
        for variant in sorted(set(arms["v2"]) & set(arms["v1"])):
            column = f"{name}/impute_score"
            merged = arms["v2"][variant][["seed", "fold", column]].merge(
                arms["v1"][variant][["seed", "fold", column]], on=["seed", "fold"], validate="one_to_one").dropna()
            diffs.append((merged[f"{column}_x"] - merged[f"{column}_y"]).abs().to_numpy(dtype=float))
        joined = np.concatenate(diffs) if diffs else np.array([])
        out[name] = float(joined.max()) if len(joined) else float("nan")
    return out


def reproduction(block1: str, rows: list[Row], cells: list[list[str]]) -> list[str]:
    """Mismatches against the Block 1 read: section 3's bar, strong_live and missForest rows (tables, variants, median
    gap, p, tally) and section 5's impute_score v2, v1 and missForest columns."""
    found = {tuple(line.split(" | ")[:2]): line.strip(" |").split(" | ")
             for line in block1.split("## 3.")[1].split("## 4.")[0].splitlines() if line.startswith("| ")}
    bad = []
    for a, b, tables, variants, median, p, tally in rows:
        if b not in {label(name) for name in CHECKED} or a not in EXPERIMENTS:  # the Block 1 read has no B2
            continue
        theirs = found.get((f"| {a}", b))
        mine = [a, b, tables, variants, median, p, tally]
        if theirs is None or [*theirs[:6], theirs[8]] != mine:
            bad.append(f"section 3, {a} vs {b}: read {theirs}, here {mine}")
    section5 = block1.split("## 5.")[1].split("RMSE (z):")[0]
    lines = [line.strip(" |").split(" | ") for line in section5.splitlines() if line.startswith("| ")]
    header, body = lines[0], {line[0]: line for line in lines[1:]}  # the |---| rule starts without a space
    mine_header = ["table", "v2", "v1", *(label(b) for b in BASELINES)]
    for row in cells:
        for column in ("v2", "v1", "missForest"):
            theirs_cell = body.get(row[0], [])[header.index(column)] if row[0] in body else None
            if theirs_cell != row[mine_header.index(column)]:
                bad.append(f"section 5, {row[0]} {column}: read {theirs_cell}, here {row[mine_header.index(column)]}")
    return bad


def render(arms: Mapping[str, Arm], block1: str, tables: tuple[str, ...] = PRIMARY,
           levels: tuple[str, ...] = MCAR) -> tuple[str, list[str]]:
    res = results(arms)
    rows = summary_rows(res)
    cells = matrix(arms, res, tables, levels)
    bad = reproduction(block1, rows, cells)
    agree = arms_agree(arms)
    expected = len(tables) * len(levels) * len(SEEDS)
    coverage = "; ".join(f"**{a}** (`{({**EXPERIMENTS, **E237})[a]}`): {sum(int(f['seed'].nunique()) for f in arm.values())} / "
                         f"{expected} runs, population {', '.join(sorted({str(f['population'].iloc[0]) for f in arm.values()}))}"
                         for a, arm in arms.items())
    differ = [f"{label(n)} ({v:.3g})" for n, v in agree.items() if not (np.isfinite(v) and v < 1e-9)]
    b2 = "B2" in arms
    out = [
        FIRST_LINE if not b2 else ("E237 (ticket imputation-protocol/119), descriptive, no call: B2 beside E236's v2 "
                                   "and v1 against each classical baseline on Block 1."),
        "# E236 block 1: v2 and v1 against each classical baseline (descriptive)" if not b2 else
        "# E237 block 1: B2, v2 and v1 against each classical baseline (descriptive)",
        "Computed with `uv run --python 3.11 python -B scripts/explore/e236_baselines.py > "
        "docs/reports/e236-block1-baselines.md` on the committed reader (`scripts/explore/e236_read.py` as of eca4973"
        "), reading only " + " and ".join(f"`{e}`" for e in [*EXPERIMENTS.values(), *(E237.values() if b2 else [])])
        + ". Same definitions as "
        "[the Block 1 read](e236-block1.md): gap = (A − B) / B of paired fold means (negative is A ahead); median gap = "
        "median over tables of the per-table mean gap; Wilcoxon p = two-sided signed-rank test over those per-table "
        "means, **unadjusted and descriptive** (no Holm, no call: the 16 comparisons against the eight other single "
        "baselines are new; the missForest, bar and strong_live rows repeat the Block 1 read's, whose Holm p and calls "
        "stand there); tally = "
        "variants whose Nadeau–Bengio 95% interval on the fold differences says better / none / worse for A. Each "
        "baseline is read from the arm's own run, on the same (seed, fold); bar and strong_live are chosen per run on "
        "its impute_score CV mean (`report_common.opponent`).",
        "## Coverage and checks",
        "\n".join([
            f"- {coverage}.",
            f"- Baselines logged: {', '.join(label(n) for n in BASELINES)}; the runs name LightGBM `lgbm`. An em dash "
            "means a baseline not logged on any paired fold (tables then counts the tables it was read on).",
            "- **Reproduction check, passed:** the bar, strong_live and missForest rows below (median gap, Wilcoxon p, "
            "better / none / worse, tables, variants) equal section 3 of docs/reports/e236-block1.md for both arms, and "
            "the matrix's v2, v1 and missForest columns equal its section 5 impute_score table, cell for cell. "
            "missForest is the check on this script's own per-baseline columns; bar and strong_live go through the "
            "reader's.",
            "- Same baseline values in both arms' runs: " + (
                "every baseline, every shared (variant, seed, fold) (max |difference| < 1e-9), so the matrix's baseline "
                "columns, read from v2's runs, hold for v1's folds too." if not differ else
                f"no, largest |v2 run − v1 run| differences: {', '.join(differ)}; the v1 rows use v1's own copies."),
        ]),
        "## Against each baseline (impute_score)",
        markdown(["A", "B", "tables", "variants", "median gap", "Wilcoxon p (unadjusted)", "better / none / worse"],
                 [list(row) for row in rows]),
        "bar = the best weak baseline per run (mean_mode, kNN5, kNN10, HGB, LightGBM); strong_live = the best of "
        "missForest, ICE, softImpute and condexp per run. Descriptive: no p here supports a claim.",
        "## Per table, impute_score",
        f"Mean over the {len(levels)} rates of paired means: v2 and v1 on the folds they share, each baseline from v2's "
        "runs on v2's folds. `*` = read on fewer levels, or fewer than 15 fold pairs on a level.",
        markdown(["table", "v2", "v1", *(label(b) for b in BASELINES), *(["B2"] if b2 else [])], cells),
        *(["B2's column: its mean on the folds it shares with v2 (all, when both are complete)."] if b2 else []),
    ]
    return "\n\n".join(out) + "\n", bad


def read(root: Path, block1: str, e237: bool = False) -> tuple[str, list[str]]:
    variants = {f"{table}_{level}" for table in PRIMARY for level in MCAR}
    arms = {a: load(root, experiment, variants) for a, experiment in {**EXPERIMENTS, **(E237 if e237 else {})}.items()}
    for a, arm in arms.items():
        runs = sum(int(f["seed"].nunique()) for f in arm.values())
        if runs != len(variants) * len(SEEDS):
            return "", [f"{a}: {runs} runs on the grid, Block 1 read {len(variants) * len(SEEDS)}"]
    return render(arms, block1)


def selftest() -> None:
    tables, levels = ("wdbc", "segment", "cmc"), ("20nan", "40nan")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for table in tables:
            for level in levels:
                for seed in SEEDS:  # _fake_run logs mean_mode (1.0), knn5 (0.9), missforest (0.8), condexp (0.85) only
                    _fake_run(root, "e236-b1-v2", f"{table}_{level}", seed, 0.70)
                    _fake_run(root, "e236-b1-v1", f"{table}_{level}", seed, 0.95)
        _fake_run(root, "e236-b1-v2", "churn_20nan", 7001, 0.5)  # off the grid: never read
        variants = {f"{t}_{lv}" for t in tables for lv in levels}
        arms = {a: load(root, e, variants) for a, e in EXPERIMENTS.items()}
        assert set(arms["v2"]) == variants and all(len(f) == 15 for f in arms["v2"].values())
        res = results(arms)
        rows = {(r[0], r[1]): r for r in summary_rows(res)}
        assert rows[("v2", "kNN10")] == ("v2", "kNN10", "0", "0", DASH, DASH, DASH), rows  # not logged
        assert rows[("v2", "kNN5")][2:4] == ("3", "6") and rows[("v2", "kNN5")][6] == "6 / 0 / 0", rows
        gap = float(np.mean([(p.a - p.b) / p.b for p in res[("v2", "knn5")].values()]))
        assert abs(gap - (0.70 - 0.9) / 0.9) < 0.02 and rows[("v2", "kNN5")][4] == _pct(across(res[("v2", "knn5")], "impute_score").median)
        assert rows[("v1", "kNN5")][6] == "0 / 0 / 6"  # 0.95 against 0.9: worse everywhere
        # The envelopes as the reader picks them: bar = knn5 (mean_mode 1.0 is worse), strong_live = missforest.
        assert rows[("v2", "bar")][2:] == rows[("v2", "kNN5")][2:] and rows[("v2", "strong_live")][2:] == rows[("v2", "missForest")][2:]
        assert res[("v2", "missforest")] == _against(arms, "v2", "strong_live", "impute_score")
        # mean_mode is 1 by construction, so its gap is the model's score minus one.
        assert all(abs(p.b - 1.0) < 1e-12 for p in res[("v2", "mean_mode")].values())
        assert arms_agree(arms)["knn5"] == 0.0 and np.isnan(arms_agree(arms)["knn10"])
        # The reproduction check: a Block 1 read made of these numbers passes, one altered digit fails.
        cells = matrix(arms, res, tables, levels)
        section3 = "\n".join(f"| {a} | {b} | {t} | {n} | {m} | {p} | x | y | {tally} |"
                             for a, b, t, n, m, p, tally in rows.values() if b in ("bar", "strong_live", "missForest"))
        section5 = "| table | v2 | v1 | bar | missForest |\n|---|---|---|---|---|\n" + "\n".join(
            f"| {c[0]} | {c[1]} | {c[2]} | x | {c[3 + BASELINES.index('missforest')]} |" for c in cells)
        fake = f"## 3. x\n{section3}\n## 4. x\n## 5. x\nimpute_score:\n\n{section5}\n\nRMSE (z):\n"
        text, bad = render(arms, fake, tables, levels)
        assert not bad and text.splitlines()[0] == FIRST_LINE, bad
        assert "| v2 | kNN10 | 0 | 0 | — | — | — |" in text and "| wdbc | 0.7" in text, text
        assert reproduction(fake.replace(rows[("v1", "bar")][6], "9 / 9 / 9", 1), list(rows.values()), cells)
        assert reproduction(fake.replace(f"| {cells[0][1]} |", "| 0.1234 |", 1), list(rows.values()), cells)
        # --e237: B2's rows and column join, the v2 and v1 output and the check stay as they were.
        for table in tables:
            for level in levels:
                for seed in SEEDS:
                    _fake_run(root, "e237-b1-b2", f"{table}_{level}", seed, 0.60)
        with3 = {**arms, "B2": load(root, "e237-b1-b2", variants)}
        text3, bad3 = render(with3, fake, tables, levels)
        assert not bad3 and "| B2 | kNN5 | 3 | 6 |" in text3 and text3.splitlines()[0].startswith("E237"), bad3
        assert "| v2 | kNN5 |" in text3 and [ln for ln in text.splitlines() if ln.startswith("| v")] == [
            ln for ln in text3.splitlines() if ln.startswith("| v")], "v2/v1 rows changed"
        assert matrix(with3, results(with3), tables, levels)[0][-1].startswith("0.6"), "B2 column"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--e237", action="store_true", help="add E237's B2 (e237-b1-b2) as a third arm")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    text, bad = read(args.root, BLOCK1.read_text(encoding="utf-8"), args.e237)
    if bad:
        sys.exit("reproduction check FAILED, no report:\n" + "\n".join(bad))
    print(text, end="")


if __name__ == "__main__":
    main()
