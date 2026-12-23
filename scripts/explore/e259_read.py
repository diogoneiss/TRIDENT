"""E259's read (ticket imputation-protocol/128): three diagnostics of B2 on Block 1, from what is already saved.

    uv run --python 3.11 python -B scripts/explore/e259_read.py coverage [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e259_read.py read [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e259_read.py --selftest

Prints Markdown; descriptive, no call. B2 is ``e237-b1-b2`` on its induced cells, seeds 7001-7003. Lower is better everywhere.

- S32: the variants where B2 beats TabPFN v2 (``e238_panel.record_path``) on ``impute_score`` by the Nadeau-Bengio 1/4 interval,
  by name, and the gap (B2 - TabPFN) / TabPFN of paired means by rate, type, rows and columns. The ticket fixes no cut for rows
  and columns: each splits at the median over the tables, from the tables' shapes alone, and every table is listed too.
- S34: whether the loss or the ``impute_score`` on the validation mask, in ``raw_fold_metrics.csv``, tells the variants whose
  15-fold mean test ``impute_score`` is above 1.0. AUC over the variants, of the field's own 15-fold mean: 1 when every such
  variant has a higher value than the rest, 0.5 for no information. Looked for by header; when absent the report says so and
  reads ``impute/masked/impute_score`` in its place, which scores hidden observed cells of the test rows (``src/training/decoding.py``).
- B-17: ``impute_score_classcond`` (``src/training/imputation_metrics.py``) on the tables with categorical columns, each fold
  rebuilt as its run built it, from the saved ledger. The class-conditional mean/mode fill scores 1.

Exit 3, coverage only (files, folds and headers), while a file is missing. Exit 1, no score, when this reader or the tracked
code under ``scripts/`` and ``src/`` differs from the commit, or a check fails: 15 finite fold pairs, the TabPFN CSV's
mean/mode equal to the run's, the ledger's rebuilt cells and rescored ``impute_score`` equal to the run's (rel 1e-6).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.explore import e238_panel as panel  # noqa: E402
from scripts.explore.e236_read import (  # noqa: E402
    SEEDS, Arm, Pair, _group, _num, _pct, _tally, attach, compare, level_of, numerical_only, read_offline, run_rows, tabpfn_mismatches,
)
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.training.data import build_folds, fold_scaled  # noqa: E402
from src.training.imputation_metrics import (  # noqa: E402
    CLASS_SCORE, NUMERICAL, class_conditional_score, class_mean_mode_baselines, class_naive_errors, mean_mode_baselines, score_cells,
)
from src.training.types import PreparedDataset  # noqa: E402

SCORE = "impute/induced/impute_score"
TABPFN = "impute/induced/baseline/tabpfn/impute_score"
VALIDATION_SCORE = "validation/impute/masked/impute_score"
MASKED_SCORE = "impute/masked/impute_score"  # observed cells of the test rows, hidden on purpose
TYPES = {True: "numerical", False: "mixed and categorical"}
Runs = Mapping[tuple[str, int], Path]
Shapes = Mapping[str, tuple[int, int]]  # table -> rows, columns without the class


def _raw(run: Path) -> Path:
    return run / "metrics" / "raw_fold_metrics.csv"


def _tabpfn_csv(root: Path, variant: str, seed: int) -> Path:
    return panel.record_path("tabpfn", panel.Item(variant, seed, 1), root)


def coverage(root: Path, variants: Sequence[str]) -> tuple[str, bool]:
    """Runs and CSVs found of those expected: files, the fold column and headers only, no score."""
    runs = finished_runs(root, B2_ARMS[1])
    items = [panel.Item(v, s, 1) for v in variants for s in SEEDS]
    absent = {f"B2 (`{B2_ARMS[1]}`, metrics and ledgers)": [i.name for i in items if not panel.b2_complete(runs.get((i.variant, i.seed)), i)],
              "TabPFN v2 (CSV)": [i.name for i in items if not panel._folds_complete(_tabpfn_csv(root, i.variant, i.seed), TABPFN)]}
    text = markdown(["source", "items found / expected", "missing"],
                    [[name, f"{len(items) - len(gone)} / {len(items)}", ", ".join(gone) or "none"] for name, gone in absent.items()])
    return text, not any(absent.values())


# ---------------------------------------------------------------- S32

def s32(pairs: Mapping[str, Pair], shapes: Shapes) -> list[str]:
    better = [v for v, p in pairs.items() if p.call == "better"]
    row_cut, column_cut = (float(np.median([shape[i] for shape in shapes.values()])) for i in (0, 1))
    factors: dict[str, Callable[[str], str]] = {
        "rate": level_of, "type": lambda v: TYPES[numerical_only(table_of(v))],
        "rows": lambda v: f"{'at most' if shapes[table_of(v)][0] <= row_cut else 'above'} {row_cut:g}",
        "columns": lambda v: f"{'at most' if shapes[table_of(v)][1] <= column_cut else 'above'} {column_cut:g}"}
    groups = [[factor, label, str(len({table_of(v) for v in pairs if key(v) == label})), str(sum(key(v) == label for v in pairs)),
               _group(pairs, key, label)] for factor, key in factors.items() for label in sorted({key(v) for v in pairs})]
    return ["## S32: where B2 is better than TabPFN v2 in `impute_score`",
            f"Better / none / worse for B2 (Nadeau–Bengio 1/4): {_tally(pairs)} of {len(pairs)} variants; median gap "
            f"{_pct(float(np.median([p.gap for p in pairs.values()])))}. Gap = (B2 − TabPFN v2) / TabPFN v2 of paired means, negative means B2 ahead.",
            f"The {len(better)} variants where B2 is better:",
            markdown(["variant", "B2", "TabPFN v2", "gap"], [[v, _num(pairs[v].a), _num(pairs[v].b), _pct(pairs[v].gap)] for v in better])
            if better else "none.",
            "Rows and columns split at the median over the tables; the ticket fixes no cut, and with this few tables the factors overlap.",
            markdown(["factor", "group", "tables", "variants", "median gap · better / none / worse"], groups),
            markdown(["table", "rows", "columns", "type", "median gap · better / none / worse"],
                     [[t, str(shapes[t][0]), str(shapes[t][1]), TYPES[numerical_only(t)], _group(pairs, table_of, t)]
                      for t in dict.fromkeys(map(table_of, pairs))])]


# ---------------------------------------------------------------- S34

def is_validation_field(name: str) -> bool:
    """The validation mask's score as a search logs it (src/training/types.py), or any loss."""
    return name == VALIDATION_SCORE or "loss" in name.rsplit("/", 1)[-1]


def auc(signal: ArrayLike, positive: ArrayLike) -> float:
    """P(a positive's signal is higher than a negative's), ties one half; NaN without both classes."""
    values, flag = np.asarray(signal, dtype=float), np.asarray(positive, dtype=bool)
    n, rest = int(flag.sum()), int((~flag).sum())
    return float((rankdata(values)[flag].sum() - n * (n + 1) / 2) / (n * rest)) if n and rest else float("nan")


def s34(raws: Mapping[str, Sequence[pd.DataFrame]]) -> list[str]:
    """``raws``: variant -> its runs' ``raw_fold_metrics.csv``, one per seed."""
    headers = [set(raw.columns) for frames in raws.values() for raw in frames]
    found = sorted(filter(is_validation_field, set().union(*headers)))
    out = ["## S34: does the validation mask tell the variants with a test `impute_score` above 1.0?"]
    if not found:
        out.append(f"Not recorded: none of the {len(headers)} `raw_fold_metrics.csv` has a loss or a score on the validation mask. In its place (the "
                   f"ticket's amendment), `{MASKED_SCORE}`: observed cells of the test rows, hidden on purpose, whose truth a user would hold.")
        found = [MASKED_SCORE]
    out.append(markdown(["field", "runs with it"], [[f"`{name}`", f"{sum(name in h for h in headers)} / {len(headers)}"] for name in found]))

    def means(name: str) -> dict[str, float]:
        return {v: float(np.concatenate([raw[name].to_numpy(dtype=float) for raw in frames]).mean()) for v, frames in raws.items()}
    test = means(SCORE)
    above = [value > 1.0 for value in test.values()]
    fields = {name: means(name) for name in found if all(name in h for h in headers)}
    out += [f"AUC over {len(raws)} variants, {sum(above)} of them above 1.0; 1: every one of those has a higher value than the rest; 0.5: no "
            "information. A field some run lacks is not read, and the AUC is undefined (—) without variants on both sides.",
            markdown(["field", "AUC"], [[f"`{name}`", _num(auc(list(values.values()), above))] for name, values in fields.items()]),
            "The variants above 1.0:",
            markdown(["variant", "test `impute_score`", *(f"`{name}`" for name in fields)],
                     [[v, _num(test[v]), *(_num(values[v]) for values in fields.values())] for v in raws if test[v] > 1.0])
            if any(above) else "none."]
    return out


# ---------------------------------------------------------------- B-17

def classcond_folds(run: Path, item: panel.Item, whole: PreparedDataset) -> tuple[pd.DataFrame, list[str]]:
    """One run's folds rebuilt: ``impute_score`` and ``impute_score_classcond`` of the ledger's induced cells, and what failed."""
    numerical, categorical = list(whole.numerical_columns), list(whole.categorical_columns)
    recorded = pd.read_csv(_raw(run)).set_index("fold")[SCORE].astype(float).to_dict()
    rows, problems = [], []
    for k, split in enumerate(build_folds(whole.frame, whole.label_column, 5, item.seed), start=1):
        frame = fold_scaled(whole, split).frame
        classes = frame[whole.label_column].astype(str).to_numpy()  # as src/training/decoding.py names them
        features = frame.drop(columns=[whole.label_column])
        train, test = (features.iloc[np.asarray(i)].reset_index(drop=True) for i in (split.train_indices, split.test_indices))
        cells = panel.read_ledger(run, k, "induced")
        naive = mean_mode_baselines(train, numerical, categorical)
        problem = panel.rebuild_problem(test, cells, "induced", numerical)
        own = score_cells(cells, naive).metrics
        if problem is None and panel.gate(own.get("impute_score", float("nan")), recorded[k])[0] != "ok":
            problem = "the ledger's rescored impute_score is not the run's"
        if problem is not None:
            problems.append(f"{item.name} fold {k}: {problem}")
            continue
        fills = class_mean_mode_baselines(train, classes[split.train_indices], numerical, categorical)
        errors = class_naive_errors(cells, classes[split.test_indices], fills, naive)
        score = class_conditional_score(own, int(own["n_num_cells"]), int(own["n_cat_cells"]), *errors)
        rows.append({"seed": item.seed, "fold": k, "model/impute_score": own["impute_score"], f"model/{CLASS_SCORE}": score, f"fill/{CLASS_SCORE}": 1.0})
    return pd.DataFrame(rows), problems


def b17(arm: Arm) -> list[str]:
    pairs = compare(arm, "model", arm, "fill", CLASS_SCORE)
    rows = []
    for v in arm:
        _, low, high = nadeau_bengio_interval(arm[v][f"model/{CLASS_SCORE}"])
        rows.append([v, _num(float(arm[v]["model/impute_score"].mean())), _num(pairs[v].a), f"[{_num(low)}, {_num(high)}]", pairs[v].call])
    return [f"## B-17: `{CLASS_SCORE}` of B2 on the tables with categorical columns",
            "B2's own errors over those of the mean/mode of the row's class (training rows only): that fill scores 1, below 1 B2 is better than it. "
            "The fill reads the class, which B2 does not see: a stricter bar, not a deployable imputer.",
            f"Better / none / worse than the fill (Nadeau–Bengio 1/4 against 1): {_tally(pairs)} of {len(pairs)} variants.",
            markdown(["variant", "`impute_score`", f"`{CLASS_SCORE}`", "95% interval", "against the fill"], rows)]


# ---------------------------------------------------------------- the read

def read(root: Path, variants: Sequence[str], header: str) -> tuple[str, int]:
    """The report and its exit code: 3 while a file is missing, 1 when a check fails (no score either way), 0 read."""
    text, complete = coverage(root, variants)
    if not complete:
        return f"{header}\n\n## Coverage: NOT READ\n\n{text}\n", 3
    runs: Runs = finished_runs(root, B2_ARMS[1])
    raws = {v: [pd.read_csv(_raw(runs[v, s])) for s in SEEDS] for v in variants}
    b2 = {v: pd.concat([run_rows(raw, s, {}) for raw, s in zip(raws[v], SEEDS)], ignore_index=True) for v in variants}
    csvs = read_offline(_tabpfn_csv(root, variants[0], SEEDS[0]).parent, list(variants))
    both = attach(b2, csvs, "tabpfn")
    # The mismatch's message ends in the two values; a refused read shows none.
    problems = [f"{v}: mean/mode, {why.split(':')[0]}" for v, why in tabpfn_mismatches({"B2": b2}, csvs).items()]
    problems += [f"{v}: an impute_score not finite, {source}" for v in variants for source in ("model", "tabpfn")
                 if not np.isfinite(both[v][f"{source}/impute_score"].to_numpy(dtype=float)).all()]
    tables = {t: next(v for v in variants if table_of(v) == t) for t in dict.fromkeys(map(table_of, variants))}
    whole = {v: panel.load(v) for v in variants if v in tables.values() or not numerical_only(table_of(v))}
    given: dict[str, pd.DataFrame] = {}
    for v in (v for v in variants if not numerical_only(table_of(v))):
        parts = [classcond_folds(runs[v, s], panel.Item(v, s, 1), whole[v]) for s in SEEDS]
        given[v] = pd.concat([rows for rows, _ in parts], ignore_index=True)
        problems += [problem for _, failed in parts for problem in failed]
    if problems:
        return f"{header}\n\n## NOT READ: {len(problems)} failed checks\n\n" + "\n".join(f"- {p}" for p in problems) + "\n", 1
    shapes = {t: (len(whole[v].frame), whole[v].frame.shape[1] - 1) for t, v in tables.items()}
    out = [header, "**Descriptive, no call.** The scores behind all three were read in E236–E238; they explain, they do not confirm. B2 is "
           f"`{B2_ARMS[1]}`; induced cells, lower is better, means over 15 folds (3 seeds × 5).", "## Coverage", text,
           *s32(compare(both, "model", both, "tabpfn", "impute_score"), shapes), *s34(raws), *b17(given)]
    return "\n\n".join(out) + "\n", 0


def provenance(argv: Sequence[str]) -> tuple[str, str]:
    """The header, and why a real read is refused or "". The panel's check covers tracked code; this file may be untracked."""
    head, refused = panel.provenance(argv)
    status = subprocess.run(["git", "status", "--porcelain", "--", str(Path(__file__).resolve())], cwd=REPO, capture_output=True, text=True, check=False)
    if status.returncode or status.stdout.strip():
        refused = refused or "this reader differs from the commit: it is committed before its read (ticket 128)"
    stamp = head.split("\n\n")[1].rsplit(", ", 1)[0]  # the panel's "Read <when> from commit <c>, command <argv>", without its pool size
    return f"# E259 · Three diagnostics of B2 on Block 1 (S32, S34, B-17; ticket 128)\n\n{stamp}.", refused.replace("ticket 120", "ticket 128")


# ---------------------------------------------------------------- selftest

def _selftest_s32() -> None:
    """The real 48 variants with designed gaps: numerical tables -10% and better, the four others +20%, worse at 80nan only."""
    variants = panel.layout_of()[1]
    tables = list(dict.fromkeys(map(table_of, variants)))
    mixed = {"churn", "cmc", "splice", "tic-tac-toe"}
    assert len(variants) == 48 and {t for t in tables if not numerical_only(t)} == mixed
    pairs = {v: Pair(1.2, 1.0, 0.2, "worse" if level_of(v) == "80nan" else "none", 15, SEEDS) if table_of(v) in mixed
             else Pair(0.9, 1.0, -0.1, "better", 15, SEEDS) for v in variants}
    # The four are the shortest and the widest tables; medians of 100..1200 and of 1..12.
    order = sorted(tables, key=lambda t: t not in mixed)
    shapes = {t: (100 * (i + 1), 12 - i) for i, t in enumerate(order)}
    text = "\n\n".join(s32(pairs, shapes))
    for needle in ("(Nadeau–Bengio 1/4): 32 / 12 / 4 of 48 variants; median gap -10.0%", "The 32 variants where B2 is better:",
                   "| wdbc_20nan | 0.9000 | 1.0000 | -10.0% |",
                   "| rate | 80nan | 12 | 12 | -10.0% · 8 / 0 / 4 |", "| rate | 20nan | 12 | 12 | -10.0% · 8 / 4 / 0 |",
                   "| type | numerical | 8 | 32 | -10.0% · 32 / 0 / 0 |", "| type | mixed and categorical | 4 | 16 | +20.0% · 0 / 12 / 4 |",
                   "| rows | at most 650 | 6 | 24 | +20.0% · 8 / 12 / 4 |", "| rows | above 650 | 6 | 24 | -10.0% · 24 / 0 / 0 |",
                   "| columns | at most 6.5 | 6 | 24 | -10.0% · 24 / 0 / 0 |", "| columns | above 6.5 | 6 | 24 | +20.0% · 8 / 12 / 4 |",
                   f"| cmc | {shapes['cmc'][0]} | {shapes['cmc'][1]} | mixed and categorical | +20.0% · 0 / 3 / 1 |"):
        assert needle in text, (needle, text)
    assert "| cmc_20nan |" not in text, text
    none = "\n\n".join(s32({v: p for v, p in pairs.items() if table_of(v) in mixed}, {t: shapes[t] for t in mixed}))
    assert "The 0 variants where B2 is better:\n\nnone." in none, none
    odd = "\n\n".join(s32({f"{t}_20nan": pairs[f"{t}_20nan"] for t in tables[:3]}, {t: (10 * i, i) for i, t in enumerate(tables[:3], start=1)}))
    assert "| rows | at most 20 | 2 | 2 |" in odd and "| columns | at most 2 | 2 | 2 |" in odd, odd  # the median table itself is "at most"


def _selftest_s34() -> None:
    rng = np.random.default_rng(0)
    signal, flag = rng.integers(0, 6, 48).astype(float), rng.random(48) < 0.3  # integers: many ties
    wins = [float(a > b) + 0.5 * float(a == b) for a in signal[flag] for b in signal[~flag]]
    assert np.isclose(auc(signal, flag), np.mean(wins)) and np.isclose(auc(-signal, flag), 1 - np.mean(wins))
    assert np.isnan(auc([1.0, 2.0], [True, True])) and np.isnan(auc([1.0, 2.0], [False, False]))
    kept = {"decode/lowest_val_loss": True, VALIDATION_SCORE: True, "loss": True, "impute/masked/impute_score": False,
            "impute/induced/loss_checkpoint/impute_score": False, "validation/impute/masked/baseline/hgb/impute_score": False}
    assert {name: is_validation_field(name) for name in kept} == kept

    # Means 0.8, 1.0 (not above), 1.1 and 1.2, though folds of the first are above 1.0, some of the last below, and seeds differ.
    def raws(test: Mapping[str, float], fields: Mapping[str, Sequence[float]]) -> dict[str, list[pd.DataFrame]]:
        spread = np.array([-0.3, 0.3, 0.0, 0.0, 0.0])
        return {v: [pd.DataFrame({"fold": range(1, 6), SCORE: mean + spread + shift, "impute/masked/impute_score": 0.77,
                                  **{name: values[i] for name, values in fields.items()}}) for shift in (0.25, 0.0, -0.25)]
                for i, (v, mean) in enumerate(test.items())}
    test = {"a": 0.8, "b": 1.0, "c": 1.1, "d": 1.2}
    frames = raws(test, {VALIDATION_SCORE: [0.5, 0.6, 0.7, 0.9], "val_loss": [4.0, 3.0, 2.0, 1.0], "train_loss": [1.0, 2.0, 1.0, 2.0]})
    text = "\n\n".join(s34(frames))
    for needle in ("AUC over 4 variants, 2 of them above 1.0", f"| `{VALIDATION_SCORE}` | 1.0000 |", "| `val_loss` | 0.0000 |",
                   "| `train_loss` | 0.5000 |", f"| `{VALIDATION_SCORE}` | 12 / 12 |", "| c | 1.1000 | 1.0000 | 2.0000 | 0.7000 |"):
        assert needle in text, (needle, text)
    assert "| b |" not in text and "0.77" not in text, text
    frames["a"][0] = frames["a"][0].drop(columns="val_loss")
    partial = "\n\n".join(s34(frames))
    assert "| `val_loss` | 11 / 12 |" in partial and "| `val_loss` | 0.0000 |" not in partial and "| 1.0000 |" in partial, partial
    low = "\n\n".join(s34(raws(dict.fromkeys(test, 0.9), {"val_loss": [1.0, 2.0, 3.0, 4.0]})))
    assert "| `val_loss` | — |" in low and low.endswith("The variants above 1.0:\n\nnone."), low
    absent = s34(raws(test, {}))
    assert absent[1].startswith("Not recorded: none of the 12 ") and "| c | 1.1000 | 0.7700 |" in absent[-1], absent
    assert f"| `{MASKED_SCORE}` | 12 / 12 |" in absent[2] and f"| `{MASKED_SCORE}` | 0.5000 |" in "".join(absent), absent
    ranked = {v: [raw.assign(**{MASKED_SCORE: value}) for raw in rows] for (v, rows), value in zip(raws(test, {}).items(), (0.5, 0.6, 0.7, 0.9))}
    assert f"| `{MASKED_SCORE}` | 1.0000 |" in "".join(s34(ranked))


def _by_hand(run: Path, seed: int, whole: PreparedDataset) -> tuple[list[float], list[list[object]]]:
    """B-17 written out cell by cell, without imputation_metrics: per fold the score, and the class-conditional fill."""
    scores, fills = [], []
    for k, split in enumerate(build_folds(whole.frame, "class", 5, seed), start=1):
        frame = fold_scaled(whole, split).frame
        train, test = frame.iloc[split.train_indices], frame.iloc[split.test_indices]
        ledger = panel.read_ledger(run, k, "induced")
        fill: list[object] = []
        for row, name, kind in ledger[["row", "column", "kind"]].itertuples(index=False):
            seen = train.loc[train["class"] == test["class"].iloc[row], name].dropna()
            fill.append(float(seen.sum() / len(seen)) if kind == NUMERICAL else str(seen.value_counts().sort_index().idxmax()))
        number = (ledger["kind"] == NUMERICAL).to_numpy()
        truth, guess, naive = ledger["actual"].to_numpy(), ledger["imputed"].to_numpy(), np.array(fill, dtype=object)

        def rmse(values: ArrayLike) -> float:
            return float(np.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(np.asarray(values)[number], truth[number])) / number.sum()))

        def wrong(values: ArrayLike) -> float:
            return sum(bool(a != b) for a, b in zip(np.asarray(values)[~number], truth[~number])) / int((~number).sum())
        scores.append(float(number.mean() * rmse(guess) / rmse(naive) + (~number).mean() * wrong(guess) / wrong(naive)))
        fills.append(fill)
    return scores, fills


def _selftest_files() -> None:
    """From files to the page: TabPFN set to twice B2's score on wdbc and half of it on cmc."""
    variants = ("wdbc_20nan", "cmc_20nan")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepared = panel._fabricate(root, {1: list(variants)})
        runs = finished_runs(root, B2_ARMS[1])
        for (variant, seed), run in runs.items():
            path, raw = _tabpfn_csv(root, variant, seed), pd.read_csv(_raw(run))
            shared = [c for c in raw.columns if "/mean_mode/" in c]
            pd.read_csv(path).assign(**{TABPFN: raw[SCORE] * (2.0 if variant == "wdbc_20nan" else 0.5)}, **{c: raw[c] for c in shared}).to_csv(path, index=False)

        for s in SEEDS:  # as a real ledger: the masked cells of the test rows beside the induced ones
            for k in panel.FOLDS:
                panel._edit_ledger(runs["cmc_20nan", s], k, lambda ledger: pd.concat(
                    [ledger, ledger.assign(population="masked", imputed=ledger["actual"])], ignore_index=True))

        def cli(mode: str) -> tuple[str, object]:
            """What ``main`` prints and its exit code, on the two fabricated variants."""
            out = io.StringIO()
            with (mock.patch.object(panel, "layout_of", return_value={1: list(variants)}), mock.patch.object(panel, "load", prepared.__getitem__),
                  mock.patch(f"{__name__}.provenance", return_value=("# selftest", "")), contextlib.redirect_stdout(out)):
                try:
                    main([mode, "--root", str(root)])
                except SystemExit as stop:
                    return out.getvalue(), stop.code
            raise AssertionError("main ends in an exit code")

        def shown() -> str:
            text, code = cli("read")
            assert code == 0 and cli("coverage")[1] == 0, text
            return text

        def refused(code: int, needle: str) -> None:
            text, got = cli("read")
            assert got == code and needle in text and "NOT READ" in text and not any(f"## {s}" in text for s in ("S32", "S34", "B-17")), (needle, text)
            assert cli("coverage")[1] == (3 if code == 3 else 0), needle

        text, cmc = shown(), prepared["cmc_20nan"]
        for needle in ("1 / 0 / 1 of 2 variants; median gap +25.0%", "The 1 variants where B2 is better:", "Not recorded: none of the 6 ",
                       "| wdbc | 60 | 3 | numerical | -50.0% · 1 / 0 / 0 |", "| cmc | 60 | 3 | mixed and categorical | +100.0% · 0 / 0 / 1 |",
                       "they explain, they do not confirm", "| TabPFN v2 (CSV) | 6 / 6 | none |"):
            assert needle in text, (needle, text)
        hand = {s: _by_hand(runs["cmc_20nan", s], s, cmc) for s in SEEDS}
        for s in SEEDS:
            rows, problems = classcond_folds(runs["cmc_20nan", s], panel.Item("cmc_20nan", s, 1), cmc)
            assert not problems and np.allclose(rows[f"model/{CLASS_SCORE}"], hand[s][0], rtol=1e-9), (rows, hand[s][0])
        scores = np.array([score for s in SEEDS for score in hand[s][0]])
        mean, margin = scores.mean(), 2.1447867 * np.sqrt((1 / 15 + 1 / 4) * scores.var(ddof=1))  # t(14) at 0.975
        plain = np.mean([pd.read_csv(_raw(runs["cmc_20nan", s]))[SCORE].mean() for s in SEEDS])
        section = text.split("## B-17")[1]
        assert f"| cmc_20nan | {plain:.4f} | {mean:.4f} | [{mean - margin:.4f}, {mean + margin:.4f}] |" in section and "| wdbc_20nan |" not in section, section

        # The class fill itself scores 1 on every fold, a perfect fill 0; the runs' record follows the ledger, as the gate asks.
        def refill(perfect: bool) -> None:
            for s in SEEDS:
                run = runs["cmc_20nan", s]
                raw = pd.read_csv(_raw(run))
                for k, split in enumerate(build_folds(cmc.frame, "class", 5, s), start=1):
                    fill = pd.Series(hand[s][1][k - 1], dtype=object)
                    panel._edit_ledger(run, k, lambda ledger: ledger.assign(imputed=ledger["actual"] if perfect else fill))
                    train = fold_scaled(cmc, split).frame.iloc[split.train_indices]
                    naive = mean_mode_baselines(train, cmc.numerical_columns, cmc.categorical_columns)
                    raw.loc[raw["fold"] == k, SCORE] = score_cells(panel.read_ledger(run, k, "induced"), naive).metrics["impute_score"]
                raw.to_csv(_raw(run), index=False)
        refill(perfect=False)
        assert " | 1.0000 | [1.0000, 1.0000] | " in shown().split("## B-17")[1]
        refill(perfect=True)
        text = shown()  # impute_score is not 0 here: on one fold the plain mode misses no category, which _ratio reads as parity
        assert " | 0.0000 | [0.0000, 0.0000] | better |" in text.split("## B-17")[1], text

        # Checks that forbid the read, then files that are missing.
        run, csv = runs["cmc_20nan", 7002], _tabpfn_csv(root, "wdbc_20nan", 7003)
        panel._edit_csv(_raw(run), 2, SCORE, 1e-3)
        refused(1, "cmc_20nan_s7002 fold 2: the ledger's rescored impute_score is not the run's")
        panel._edit_csv(_raw(run), 2, SCORE, -1e-3)
        ledger = run / "imputation" / "imputation_fold_4_cells.csv"
        kept = ledger.read_bytes()
        panel._edit_ledger(run, 4, panel._observed_cell)
        refused(1, "cmc_20nan_s7002 fold 4: 1 induced cells observed in the rebuilt test fold")
        ledger.write_bytes(kept)
        panel._edit_ledger(run, 4, lambda cells: cells.assign(row=cells["row"].where(cells.index != 0, "999")))
        refused(1, "cmc_20nan_s7002 fold 4: a ledger row beyond the test fold")
        ledger.write_bytes(kept)
        good = pd.read_csv(csv)
        good.assign(**{TABPFN: np.nan}).to_csv(csv, index=False)
        refused(1, "wdbc_20nan: an impute_score not finite, tabpfn")
        naive_rmse = "impute/induced/baseline/mean_mode/rmse_num_z"
        good.assign(**{naive_rmse: good[naive_rmse] * 1.01}).to_csv(csv, index=False)
        refused(1, "wdbc_20nan: mean/mode, B2 seed 7003 fold 1 mean_mode/rmse_num_z\n")
        good.drop(columns=TABPFN).to_csv(csv, index=False)
        refused(3, "| TabPFN v2 (CSV) | 5 / 6 | wdbc_20nan_s7003 |")
        good.iloc[:4].to_csv(csv, index=False)
        refused(3, "| TabPFN v2 (CSV) | 5 / 6 | wdbc_20nan_s7003 |")
        csv.unlink()
        refused(3, "| TabPFN v2 (CSV) | 5 / 6 | wdbc_20nan_s7003 |")
        good.to_csv(csv, index=False)
        numeric = _raw(runs["wdbc_20nan", 7001])  # no ledger check covers B2's own score on a numerical table
        recorded = numeric.read_bytes()
        panel._edit_csv(numeric, 3, SCORE, float("nan"))
        refused(1, "wdbc_20nan: an impute_score not finite, model")
        numeric.write_bytes(recorded)
        ledger.unlink()
        refused(3, "| 5 / 6 | cmc_20nan_s7002 |")
        ledger.write_bytes(kept)
        (run / "metrics" / "cv_summary.json").unlink()
        refused(3, "| 5 / 6 | cmc_20nan_s7002 |")


def _selftest_provenance() -> None:
    """An uncommitted reader or tracked code refuses before a file is opened; a clean tree does not."""
    head = "# E238\n\nRead 2026-12-23 02:00 GMT-3 from commit `abc`, command `e259_read.py read`, 4 processes."

    def asked(refusal: str, status: str, code: int = 0) -> tuple[str, str]:
        done = subprocess.CompletedProcess([], code, stdout=status)
        with mock.patch.object(panel, "provenance", return_value=(head, refusal)), mock.patch.object(subprocess, "run", return_value=done):
            return provenance(["e259_read.py", "read"])
    title, clean = asked("", "")
    assert not clean and title.startswith("# E259") and title.endswith("command `e259_read.py read`."), title
    assert "differs from the commit" in asked("", "?? scripts/explore/e259_read.py")[1]
    assert "differs from the commit" in asked("", "", 128)[1]  # git itself failed
    assert asked("code differs (ticket 120)", "")[1] == "code differs (ticket 128)"
    with mock.patch(f"{__name__}.provenance", return_value=("# x", "code differs")), mock.patch(f"{__name__}.read") as opened:
        try:
            main(["read"])
        except SystemExit as stop:
            assert stop.code == "read refused: code differs"
        else:
            raise AssertionError("a refused read went on")
        assert not opened.called


def selftest() -> None:
    _selftest_s32()
    _selftest_s34()
    _selftest_files()
    _selftest_provenance()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=("coverage", "read"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the explore directory")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    if args.mode is None:
        parser.error("coverage, read or --selftest")
    variants = panel.layout_of()[1]
    if args.mode == "coverage":
        text, complete = coverage(args.root, variants)
        print(text)
        sys.exit(0 if complete else 3)
    header, refused = provenance(sys.argv if argv is None else ["e259_read.py", *argv])
    if refused:
        sys.exit(f"read refused: {refused}")
    text, code = read(args.root, variants, header)
    print(text, end="")
    sys.exit(code)


if __name__ == "__main__":
    main()
