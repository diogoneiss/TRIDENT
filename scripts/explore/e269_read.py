"""E269's read (X42; ticket imputation-protocol/135): the shuffled-truth control under MAR and MNAR. Descriptive, no call.

    uv run --python 3.11 python -B scripts/explore/e269_read.py coverage | read | selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set. Prints Markdown. ``E269_PROCESSES`` (default 16), one BLAS
thread each. The control (E182): each column's truths permuted among its own scored cells, so every column's distribution
is right and every row is wrong. It says what a score cannot see: ``dist_score`` rates it near 0; ``sw_score`` sees the
rows on a variant only where the control's mean reaches E182's floor of 0.10. Below it the score is blind to rows there,
which is no finding on any imputer.

Variants: E263's (MAR, and its rate-matched MCAR control ``marfctl``, 20 and 60nan, 12 tables) and E264's (self-masking and
censoring at 60nan, 8 numerical tables), with the same eight tables at MCAR 60nan beside. Runs and fills are E263's and
E264's own (``e263_read.coverage``). ``dist_score`` and ``sw_score`` are the panel's (``e238_panel.item_unit``); the
control's ``impute_score`` is ``score_cells`` on the same permuted values. A fold whose mean/mode distance is 0 has no ratio
and is left out and counted. Exit 3 while an item is missing; no score is printed then.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_variable] = "1"

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import KEYS  # noqa: E402
from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.experiments.sliced_run import CONTROL  # noqa: E402
from scripts.explore import e238_panel as panel, e263_read as e263  # noqa: E402
from scripts.explore.e236_read import SEEDS, Pair, across, level_of  # noqa: E402
from scripts.explore.e241_read import RULES  # noqa: E402
from scripts.explore.e261_read import MANIFEST  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, cells_dist_score, markdown, per_column_table  # noqa: E402
from src.training.data import build_folds, fold_scaled  # noqa: E402
from src.training.imputation_metrics import mean_mode_baselines, score_cells  # noqa: E402

SHUFFLED = "shuffled"
FILLS = {"tabpfn": "tabpfn", "missforest": "classics"}  # method -> its source in E263's tasks
NAMES = {"b2": "B2", "tabpfn": "TabPFN v2", "missforest": "missForest"}
LEVELS = {"marf_20nan": "MAR 20nan", "marf_60nan": "MAR 60nan", "marfctl_20nan": "MCAR matched to MAR, 20nan", "marfctl_60nan": "MCAR matched to MAR, 60nan",
          "probit_60nan": "self-masking 60nan", "censor_60nan": "censoring 60nan", "60nan": "MCAR 60nan, the MNAR tables"}
AGAINST = (("marf_20nan", "marfctl_20nan"), ("marf_60nan", "marfctl_60nan"), ("probit_60nan", "60nan"), ("censor_60nan", "60nan"))
FULL, MCAR = 15, "60nan"


def tasks_of(root: Path) -> tuple[list[e263.Task], str, int]:
    manifest = json.loads(MANIFEST.read_text())["variants"]
    covered = [e263.coverage(study, root, manifest) for study in e263.TITLE]
    return [t for c in covered for t in c.tasks], "\n\n".join(c.text for c in covered), sum(c.missing + len(c.failed) for c in covered)


def unit(task: e263.Task) -> tuple[list[dict[str, object]], list[str]]:
    """One (variant, seed): the panel's rows for B2, the fills and the control, plus the control's other two scores."""
    item = task.item
    fills = {m: task.files[s][0].parent / "fills" for m, s in FILLS.items() if s in task.files and (task.files[s][0].parent / "fills").is_dir()}
    if level_of(item.variant) == MCAR:  # E238's, read in its panel
        fills = {m: d for m in FILLS if (d := panel.fills_dir(m, item, DEFAULT_ROOT)) is not None}
    whole = panel.load(item.variant) if task.tables is None else task.tables[0]
    scored = panel.item_unit(panel.Task(item, task.run, fills, whole))
    problems = scored.problems + [f"{item.name} fold {r.fold} {r.method}: {r.check1}" for r in scored.rows if r.check1]
    problems += [f"{item.name}: no fills of {m}" for m in FILLS if m not in fills]
    naive_sw = {r.fold: r.sw for r in scored.rows if r.method == "mean_mode"}
    rows: dict[tuple[str, int], dict[str, object]] = {
        (r.method, r.fold): {"variant": item.variant, "method": r.method, "seed": item.seed, "fold": r.fold,
                             "sw_score": r.sw_score if naive_sw[r.fold] > 0 else np.nan, "dist_score": r.dist_score, "impute_score": r.rescored} for r in scored.rows}
    per_column = per_column_table(task.run, "induced")
    assert per_column is not None  # coverage checked the file
    numerical, categorical = list(whole.numerical_columns), list(whole.categorical_columns)
    for k, split in enumerate(build_folds(whole.frame, whole.label_column, 5, item.seed), start=1):
        if (SHUFFLED, k) not in rows:
            continue
        dataset = fold_scaled(whole, split)
        features = dataset.frame.drop(columns=[dataset.label_column])
        naive = mean_mode_baselines(features.iloc[np.asarray(split.train_indices)], numerical, categorical)
        cells = panel.read_ledger(task.run, k, "induced")
        position = np.asarray(features.columns.get_indexer(pd.Index(cells["column"])), dtype=np.int64)
        values = panel.shuffled_truth(cells, position, item.seed, k)
        dist = cells_dist_score(cells[["column", "kind", "actual"]].assign(imputed=values), per_column, k)
        rows[SHUFFLED, k] |= {"dist_score": np.nan if dist is None else dist, "moved": float(np.mean(values != cells["actual"].to_numpy(dtype=object))),
                              "impute_score": score_cells(cells[KEYS].assign(imputed=values), naive).metrics["impute_score"]}
    return list(rows.values()), problems


def _folds(frame: pd.DataFrame, variant: str, method: str, score: str) -> pd.Series[float]:
    part = frame[(frame["variant"] == variant) & (frame["method"] == method)]
    return part.set_index(["seed", "fold"])[score].replace([np.inf, -np.inf], np.nan).dropna().sort_index()


def _mean(frame: pd.DataFrame, variant: str, method: str, score: str) -> float:
    folds = _folds(frame, variant, method, score)
    return float(folds.mean()) if len(folds) else float("nan")


def _median(values: Sequence[float]) -> str:
    kept = [v for v in values if np.isfinite(v)]
    return f"{np.median(kept):.3f}" if kept else "—"


def versus(frame: pd.DataFrame, variants: Sequence[str], method: str) -> str:
    """The method against the control on ``sw_score``: median gap, then better / none / worse by Nadeau-Bengio at 1/4."""
    calls, gaps = [], []
    for v in variants:
        both = pd.DataFrame({"a": _folds(frame, v, method, "sw_score"), "b": _folds(frame, v, SHUFFLED, "sw_score")}).dropna()
        if len(both) and both["b"].mean() > 0:
            calls.append(RULES["NB 1/4"](both.assign(diff=both["a"] - both["b"]).reset_index()))
            gaps.append(float(both["a"].mean() / both["b"].mean() - 1))
    return f"{100 * np.median(gaps):+.0f}% ({'/'.join(str(calls.count(c)) for c in ('better', 'none', 'worse'))})" if gaps else "—"


def render(frame: pd.DataFrame, coverage_text: str, head: str) -> str:
    variants = {level: [v for v in frame["variant"].unique() if level_of(v) == level] for level in LEVELS}
    mean = {v: _mean(frame, v, SHUFFLED, "sw_score") for vs in variants.values() for v in vs}
    out = [f"# E269: the shuffled-truth control under MAR and MNAR (X42, ticket 135)\n\n{head}",
           "Descriptive, no call. The control permutes each column's truths among its scored cells: right distributions, wrong rows. Lower is better on every score; mean/mode is 1.",
           "## 1. What each score says of the control\n\nMedian over the level's variants of the per-variant mean. *Sees the rows*: variants where the control's "
           f"`sw_score` reaches E182's floor of {CONTROL}. *Moved*: scored cells whose value the permutation changed.",
           markdown(["level", "variants", "moved", "`dist_score`", "`impute_score`", "`sw_score`", "sees the rows"],
                    [[LEVELS[level], str(len(vs)), *(_median([_mean(frame, v, SHUFFLED, s) for v in vs]) for s in ("moved", "dist_score", "impute_score", "sw_score")),
                      f"{sum(mean[v] >= CONTROL for v in vs)} / {len(vs)}"] for level, vs in variants.items()]),
           "Below the floor: " + (", ".join(f"`{v}`" for v, m in mean.items() if not m >= CONTROL) or "none") + ".",
           "## 2. The imputers against the control, `sw_score`\n\nMedian `sw_score`, then the gap to the control (negative, the imputer is closer to the true rows) and better / none / worse per variant, Nadeau–Bengio at 1/4. Variants below the floor are counted too; there the comparison says nothing on rows.",
           markdown(["level", "control", *(x for n in NAMES.values() for x in (n, f"{n} against the control"))],
                    [[LEVELS[level], _median([mean[v] for v in vs]),
                      *(x for m in NAMES for x in (_median([_mean(frame, v, m, "sw_score") for v in vs]), versus(frame, vs, m)))] for level, vs in variants.items()]),
           "## 3. The mechanism's effect on the control\n\nThe control's `sw_score` on the mechanism against MCAR on the same tables: relative gap, median over tables, two-sided Wilcoxon, uncorrected."]
    rows = []
    for level, base in AGAINST:
        tables = {table_of(v): v for v in variants[base]}
        gaps = {v: mean[v] / mean[tables[table_of(v)]] - 1 for v in variants[level] if table_of(v) in tables}
        result = across({v: Pair(1.0 + g, 1.0, g, "none", FULL, SEEDS) for v, g in gaps.items()}, "sw_score")
        rows.append([LEVELS[level], LEVELS[base], str(result.tables), f"{100 * result.median:+.0f}%", f"{sum(g < 0 for g in gaps.values())} / {len(gaps)}", f"{result.p:.3g}"])
    out += [markdown(["mechanism", "against", "tables", "median gap", "tables lower", "p"], rows), "## 4. Per variant, `sw_score` and the folds behind it",
            markdown(["variant", "control", *NAMES.values(), *(f"{n}, `impute_score`" for n in ("control", *NAMES.values())), "folds"],
                     [[f"`{v}`", *(f"{x:.3f}" if np.isfinite(x) else "—" for x in (mean[v], *(_mean(frame, v, m, "sw_score") for m in NAMES), *(_mean(frame, v, m, "impute_score") for m in (SHUFFLED, *NAMES)))),
                       str(len(_folds(frame, v, SHUFFLED, "sw_score")))] for vs in variants.values() for v in vs]),
            "## 5. Coverage of the runs read (E263's and E264's)", coverage_text]
    return "\n\n".join(out) + "\n"


def main(argv: Sequence[str]) -> None:
    if list(argv) not in (["coverage"], ["read"], ["selftest"]):
        sys.exit(__doc__)
    if argv[0] == "selftest":
        return selftest()
    tasks, text, missing = tasks_of(DEFAULT_ROOT)
    if argv[0] == "coverage" or missing:
        print(f"{text}\n\n{len(tasks)} items, {missing} missing or failed")
        sys.exit(3 if missing else 0)
    head, refused = panel.provenance(["e269_read.py", *argv])
    if not refused and subprocess.run(["git", "status", "--porcelain", "--", __file__], cwd=REPO, capture_output=True, text=True, check=True).stdout:
        refused = "this reader is not committed"  # the panel's check does not see an untracked file
    if refused:
        sys.exit(f"read refused: {refused.replace('ticket 120', 'ticket 135')}")
    processes = int(os.environ.get("E269_PROCESSES", "16"))
    head = head.replace(f"{panel.PROCESSES} processes", f"{processes} processes")
    ordered = sorted(tasks, key=lambda t: -sum(p.stat().st_size for p in (t.run / "imputation").glob("*_cells.csv")))
    with ProcessPoolExecutor(max_workers=processes) as pool:
        results = list(pool.map(unit, ordered, chunksize=1))
    problems = [p for _, found in results for p in found]
    if problems:
        sys.exit("no score printed:\n" + "\n".join(problems[:40]))
    print(render(pd.DataFrame([r for rows, _ in results for r in rows]), text, head.split("\n\n", 1)[1]), end="")


def selftest() -> None:
    rows = []
    for level in LEVELS:
        for table in (e263.ORDERED if level in ("probit_60nan", "censor_60nan", "60nan") else e263.TABLES):
            control = 0.05 if level == "censor_60nan" else 0.4
            for seed in SEEDS:
                for fold in panel.FOLDS:
                    wobble = (0.0, 0.001, -0.001, 0.001, -0.001)[fold - 1]
                    for method, sw in ((SHUFFLED, control), ("b2", 0.2), ("tabpfn", 0.4 + 5 * wobble), ("missforest", 0.6)):
                        rows.append({"variant": f"{table}_{level}", "method": method, "seed": seed, "fold": fold, "sw_score": sw + wobble,
                                     "dist_score": 0.0, "impute_score": 1.4, "moved": 0.9})
    rows[0]["sw_score"] = float("nan")  # a fold without a ratio is left out, not read as 0
    text = render(pd.DataFrame(rows), "coverage", "head")

    def cells(start: str, nth: int = 0) -> list[str]:
        return [c.strip() for c in [line for line in text.splitlines() if line.startswith(f"| {start} |")][nth].strip("|").split("|")]

    assert cells("MAR 20nan")[-1] == "12 / 12" and cells("censoring 60nan")[-1] == "0 / 8", text[:3000]
    assert cells("MAR 20nan", 1)[3:] == ["-50% (12/0/0)", "0.400", "+0% (0/12/0)", "0.600", "+50% (0/0/12)"], cells("MAR 20nan", 1)
    assert cells("censoring 60nan", 2)[3:] == ["-88%", "8 / 8", "0.00781"] and cells("MAR 60nan", 2)[3:] == ["+0%", "0 / 12", "1"], cells("censoring 60nan", 2)
    first = rows[0]["variant"]
    assert cells(f"`{first}`")[-1] == "14" and "nan" not in text.replace("20nan", "").replace("60nan", ""), cells(f"`{first}`")
    truth = pd.DataFrame({"actual": np.array(["a", "b", "c", 1.0, 2.0, 3.0], dtype=object)})
    mixed = panel.shuffled_truth(truth, np.array([0, 0, 0, 1, 1, 1]), 7001, 1)
    assert sorted(mixed[:3]) == ["a", "b", "c"] and sorted(mixed[3:]) == [1.0, 2.0, 3.0]  # never across columns
    print("selftest ok")


if __name__ == "__main__":
    main(sys.argv[1:])
