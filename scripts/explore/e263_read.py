"""E263's and E264's single read (ticket imputation-protocol/132): B2 on Block 1's tables under MAR and under two MNAR mechanisms.

    uv run --no-sync --python 3.11 python -B scripts/explore/e263_read.py coverage [e263|e264] [--root DIR]
    uv run --no-sync --python 3.11 python -B scripts/explore/e263_read.py read e263 [--root DIR] > docs/reports/e263-mar.md
    uv run --no-sync --python 3.11 python -B scripts/explore/e263_read.py read e264 [--root DIR] > docs/reports/e264-mnar.md
    uv run --no-sync --python 3.11 python -B scripts/explore/e263_read.py selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set. ``coverage`` counts items, never a score, and exits 3 while one is
missing. ``read`` prints Markdown: that coverage alone (exit 3) while an item of its study is missing, no score (exit 1) when a
check fails, and it refuses while this file, the censoring manifest or the tracked code under ``scripts/`` and ``src/`` differs
from the commit. ``PANEL_PROCESSES`` (default 8) workers, one BLAS thread each.

The rules are the ticket's and are printed above each table. What it leaves open, pinned here:

- An item is present, FAILED (its log's last line; for HyperImpute and GAIN, fold by fold) or missing. Only a missing one stops
  the read. A FAILED one leaves both sides of every pair it would enter; the fold pairs lost are listed.
- ``bar``, ``strong_live`` and ``strong`` are chosen per run (variant, seed) on the five-fold mean of the score being read, ties
  by name, as E243 and E261 did; on ``impute_score`` that is ``report_common.opponent``'s choice. ``strong`` holds TabPFN v2 on
  every score. A run without one of a tier's members has no such tier: the best of fewer would be a weaker opponent.
- The signed bias leaves out a column constant in the complete training rows (``segment``'s ``region.pixel.count`` under
  ``probit``): E244's unit divides by its standard deviation, and a constant has no high values to hide.
- E264's two descriptive readings (amendment of 2026-12-24, 10:27) are its sections 5 and 6. LOD, on ``censor_60nan``, is told the
  side, so it is in no tier, family or call. The cost's MCAR side is records alone: ``e237-b1-b2`` and E236's TabPFN v2.

``impute_score`` is the record's (B2 and the classics: the B2 run's; the others: their CSV's), ``dist_score`` and ``sw_score``
are ``e238_panel.item_unit``'s, MAE is ``score_cells``' on the exported fills.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # before numpy and e238_panel load; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")
    os.environ.setdefault("PANEL_PROCESSES", "8")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402
from itertools import combinations  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.external_imputer_run import CONTRACT, fold_directory, read_result  # noqa: E402
from scripts.experiments.fold_fills_export import KEYS, read_fills  # noqa: E402
from scripts.experiments.report_common import STRONG, WEAK, holm, table_of  # noqa: E402
from scripts.explore import e238_panel as panel, e242_read as e242  # noqa: E402
from scripts.explore.e236_read import (  # noqa: E402
    PRIMARY as BLOCK1, SEEDS, Across, Pair, _p, _pct, across, compare, last_status, level_of, numerical_only, opponent_call, run_rows, runs_with_spare,
    tabpfn_mismatches,
)
from scripts.explore.e238_panel import CLASSICS, FOLDS, Item, ObjectArray  # noqa: E402
from scripts.explore.e241_read import RULES  # noqa: E402
from scripts.explore.e244_read import Result as Split, Study, pair_problems, signed_bias  # noqa: E402
from scripts.explore.e253_read import LOSS_ALPHA  # noqa: E402
from scripts.explore.e261_read import MANIFEST, NEW, SPARE, Tables, holds, raw_path  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.embedder import as_category_strings  # noqa: E402
from src.training.data import build_folds, fold_scaled, in_variant_dtypes, load_complete_sibling  # noqa: E402
from src.training.imputation_metrics import NUMERICAL, mean_mode_baselines, score_cells  # noqa: E402
from src.training.types import DatasetSpec, PreparedDataset  # noqa: E402

TABLES = BLOCK1
ORDERED = tuple(t for t in BLOCK1 if numerical_only(t))  # MNAR needs an order to tilt or cut by; ReMasker runs on these only
RATES = ("20nan", "60nan")
MECHANISMS = ("probit_60nan", "censor_60nan")
MCAR, MCAR_B2, MCAR_TABPFN = "60nan", "e237-b1-b2", "e236-offline/tabpfn"  # E264's descriptive cost: the level, and where its records are
REUSED = ("texture_censor_60nan", "wall-robot-navigation_censor_60nan")  # E261's
TITLE = {"e263": "E263: B2 under MAR on Block 1's 12 tables", "e264": "E264: B2 under MNAR on Block 1's 8 numerical tables"}

STEM = "impute/induced/baseline"
B2, B2_SPARE = "e263-b2", "e263-b2-medusa1"  # the second only for a cell the cluster did not finish (ticket 132, 2026-12-24 10:00)
TIERS = {"bar": WEAK, "strong_live": STRONG, "strong": (*STRONG, "tabpfn")}
LEVEL = ("bar", "missforest", "strong_live", "tabpfn", "macode", "remasker", "hyperimpute", "gain")  # E263's eight
RIVALS = ("strong", "bar")  # the cost of the mechanism: primary, secondary
FAMILIES = {"primary": ("bar", "tabpfn"), "secondary": ("missforest", "strong_live", "macode", "remasker", "hyperimpute", "gain", "notmiwae_mean")}
METHODS = ("b2", *CLASSICS, "tabpfn", "macode", "remasker", "hyperimpute", "gain", "notmiwae_mean")
LABEL = {**panel.LABEL, "bar": "`bar`", "strong": "`strong`", "strong_live": "`strong_live`", "hyperimpute": e242.HI, "gain": "GAIN (inductive)", "lod": "LOD (told the side)"}
BESIDE = ("dist_score", "sw_score", "mae_num_z")
SCORES = ("impute_score", *BESIDE)
RATIOS = {"NB 1/4": 0.25, "NB 2/7": 2 / 7}
FULL = len(SEEDS) * len(FOLDS)

Folds = pd.Series  # one value per (seed, fold)
Row = dict[str, object]


# ---------------------------------------------------------------- where the files are

@dataclass(frozen=True)
class Source:
    methods: tuple[str, ...]
    directory: str  # its CSVs; the fills are in fills/ below
    log: str  # the directory whose progress.log names its items
    prefix: str
    flags: Mapping[str, float] = field(default_factory=dict)  # what every row of the CSV must say of how it was run


_FOLD = "fold_preprocessing_fold"
SOURCES = {
    "classics": Source(CLASSICS, "e263-classics", "e263-cpu", "classics", {f"classics/{_FOLD}": 1.0}),
    "tabpfn": Source(("tabpfn",), "e263-tabpfn/tabpfn", "e263-tabpfn", "tabpfn_cell"),
    "macode": Source(("macode",), "e263-macode/macode", "e263-macode", "macode_run", {f"macode/{_FOLD}": 1.0}),
    "remasker": Source(("remasker",), "e263-remasker/remasker", "e263-remasker", "remasker_run", {f"remasker/{_FOLD}": 1.0, "remasker/remask_paper": 1.0}),
    "hyperimpute": Source(("hyperimpute",), "e263-hyperimpute/csv", "e263-cpu", "hyperimpute", {f"hyperimpute/{_FOLD}": 1.0, "hyperimpute/transductive": 1.0}),
    "gain": Source(("gain",), "e263-gain/csv", "e263-cpu", "gain", {f"gain/{_FOLD}": 1.0, "gain/transductive": 0.0}),
    "notmiwae": Source(("notmiwae_mean",), "e263-notmiwae", "e263-cpu", "notmiwae", {f"notmiwae_mean/{_FOLD}": 1.0}),
}
EXTERNAL = ("hyperimpute", "gain")  # E242's and E253's workers: a fold fails alone
IN_E261 = {"classics": ("e261-classics", "e261-queue", "classics"), "tabpfn": ("e261-tabpfn/tabpfn", "e261-tabpfn", "tabpfn_cell"),
           "notmiwae": ("e261-vae", "e261-queue", "vae")}


def variants_of(study: str) -> list[str]:
    if study == "e263":
        return [f"{table}_{family}_{rate}" for rate in RATES for family in ("marf", "marfctl") for table in TABLES]
    return [f"{table}_{mechanism}" for mechanism in MECHANISMS for table in ORDERED]


def mcar_of(study: str) -> list[str]:
    return [f"{table}_{MCAR}" for table in ORDERED] if study == "e264" else []


def sources_of(variant: str) -> list[str]:
    level = level_of(variant)
    if level == MCAR:
        return ["tabpfn"]
    if level.startswith("marfctl"):
        return ["classics", "tabpfn"]
    left_out = {"notmiwae"} if level.startswith("marf") else {"remasker"} if level.startswith("censor") else set()
    return [s for s in SOURCES if s not in left_out and (s != "remasker" or table_of(variant) in ORDERED)]


def source_of(name: str, variant: str) -> Source:
    if level_of(variant) == MCAR:
        return replace(SOURCES[name], directory=MCAR_TABPFN, log="e236-offline")
    if variant not in REUSED or name not in IN_E261:
        return SOURCES[name]
    directory, log, prefix = IN_E261[name]
    return replace(SOURCES[name], directory=directory, log=log, prefix=prefix)


# ---------------------------------------------------------------- coverage: no score is read

@dataclass(frozen=True)
class Task:
    item: Item
    run: Path  # B2's
    files: Mapping[str, tuple[Path, tuple[int, ...]]]  # source -> its CSV and the folds it holds
    sides: Mapping[str, str] | None = None  # censoring: column -> left or right
    tables: tuple[PreparedDataset, pd.DataFrame] | None = None  # the selftest's; None: read from the datasets root


@dataclass(frozen=True)
class Coverage:
    text: str
    missing: int
    tasks: list[Task]
    failed: list[str]


def offline_state(name: str, item: Item, root: Path, status: Mapping[str, str]) -> tuple[tuple[int, ...] | None, str]:
    """The folds the source holds for the item (fewer than five: the rest FAILED), or None while it is missing, and why."""
    source = source_of(name, item.variant)
    last = status.get(f"{source.prefix}:{item.name}")
    directory = root / source.directory
    if name in EXTERNAL:
        results = {k: read_result(fold_directory(root / f"e263-{name}" / "work", item.variant, item.seed, k)) for k in FOLDS}
        ok = tuple(k for k, r in results.items() if r["status"] == "ok" and r.get("imputer") == name and r.get("contract") == CONTRACT
                   and (name != "gain" or r.get("loss_alpha") == LOSS_ALPHA))
        if last not in ("done", "FAILED") or (last == "done" and len(ok) < len(FOLDS)):
            return None, f"{len(ok)} of 5 folds with a usable result, last status {last}"
        with mock.patch.multiple(e242, EXPERIMENT=f"e263-{name}", STEM=f"{STEM}/{name}"):
            why = e242.csv_missing(root, item, ok)
        return (None, f"not scored: {why}") if why else (ok, "")
    if last == "FAILED":
        return (), ""
    if last == "start" or not holds(directory / f"{item.name}.csv", source.methods):
        return None, "no CSV with five folds"
    if level_of(item.variant) == MCAR:  # its fills are not read
        return tuple(FOLDS), ""
    absent = [k for k in FOLDS if not (directory / "fills" / f"{item.name}_fold{k}.csv").exists()]
    return (None, f"no fills for folds {absent}") if absent else (tuple(FOLDS), "")


def coverage(study: str, root: Path, manifest: Mapping[str, Any], tables: Tables | None = None) -> Coverage:
    items = [Item(v, s, 0) for v in (*variants_of(study), *mcar_of(study)) for s in SEEDS]
    arms = {B2: runs_with_spare(root, B2, B2_SPARE), **{arm: (finished_runs(root, arm), last_status(root, arm)) for arm in (NEW, SPARE, MCAR_B2)}}
    logs = {log: last_status(root, log) for log in {source_of(name, i.variant).log for i in items for name in sources_of(i.variant)}}
    counts: dict[tuple[str, str], list[str]] = {}
    missing: list[str] = []
    failed: list[str] = []
    tasks = []

    def count(source: str, item: Item, state: str, why: str) -> None:
        counts.setdefault((source, level_of(item.variant)), []).append(state)
        if state != "ok":
            (failed if state == "FAILED" else missing).append(f"{source} {item.name}{f' ({why})' if why else ''}")

    for item in items:
        arm = MCAR_B2 if level_of(item.variant) == MCAR else B2
        if item.variant in REUSED:  # e261_read's rule: the medusa1 copy only for a cell the cluster never finished
            cluster = arms[NEW][1].get(item.name, "done" if (root / NEW / item.name).exists() else "start")
            arm = SPARE if cluster == "start" and (root / SPARE / item.name).exists() else NEW
        runs, status = arms[arm]
        run = runs.get((item.variant, item.seed), Path("absent"))
        last = status.get(item.name, "done")
        ready = last == "done" and panel.b2_complete(run, item) and holds(raw_path(run), CLASSICS)
        count("B2, its ledgers and nine live baselines", item, "ok" if ready else "FAILED" if last == "FAILED" else "missing", "")
        files = {}
        for name in sources_of(item.variant):
            source = source_of(name, item.variant)
            folds, why = offline_state(name, item, root, logs[source.log])
            whole = folds is not None and len(folds) == len(FOLDS)
            lost = "" if folds is None or whole or not folds else f"folds {', '.join(str(k) for k in FOLDS if k not in folds)}"
            count(name, item, "ok" if whole else "missing" if folds is None else "FAILED", why or lost)
            if folds:
                files[name] = root / source.directory / f"{item.name}.csv", folds
        if ready:
            sides = {c: e["side"] for c, e in manifest[item.variant]["columns"].items()} if level_of(item.variant).startswith("censor") else None
            tasks.append(Task(item, run, files, sides, None if tables is None else tables[item.variant]))
    levels = list(dict.fromkeys(level_of(i.variant) for i in items))

    def cell(states: Sequence[str]) -> str:
        return f"{states.count('ok')} / {len(states)}" + (f", {states.count('FAILED')} FAILED" if "FAILED" in states else "") if states else "-"

    text = markdown(["source: items present / expected", *(f"{x} (MCAR)" if x == MCAR else x for x in levels)],
                    [[source, *(cell(counts.get((source, level), [])) for level in levels)] for source in dict.fromkeys(s for s, _ in counts)])
    if failed:
        text += f"\n\n**{len(failed)} FAILED** (not rerun without the user's word; left out of both sides of every pair):\n\n" + "\n".join(f"- {x}" for x in failed)
    if missing:
        text += f"\n\n**Incomplete: {len(missing)} missing.** First of them:\n\n" + "\n".join(f"- {x}" for x in missing[:20])
    return Coverage(text, len(missing), tasks, failed)


# ---------------------------------------------------------------- one (variant, seed)

@dataclass
class Result:
    split: Split  # the rows and divisors ``pair_problems`` compares
    rows: list[Row] = field(default_factory=list)  # one per (method, fold)
    flagged: list[tuple[str, str, float]] = field(default_factory=list)  # method, item, largest drift
    problems: list[str] = field(default_factory=list)
    constant: set[str] = field(default_factory=set)  # columns left out of the bias


def file_problems(source: Source, path: Path, item: Item, raw: pd.DataFrame, csv: pd.DataFrame) -> list[str]:
    """Why an offline CSV is not of this item, this B2 run's folds, or the settings the ticket names; no value is quoted."""
    said = [] if (csv["variant"] == item.variant).all() and (csv["seed"] == item.seed).all() else ["it holds another item's rows"]
    said += [f"{flag} is not {wanted:g}" for flag, wanted in source.flags.items() if (csv.get(f"{STEM}/{flag}", pd.Series([np.nan])) != wanted).any()]
    off = tabpfn_mismatches({"B2": {item.variant: run_rows(raw, item.seed, {})}}, {item.variant: csv}).get(item.variant)
    said += [f"its mean/mode is not the B2 run's ({off.split(': run ')[0]})"] if off else []
    return [f"{item.name}: {path.parent.name}/{path.name}, {why}" for why in said]


def cells_problem(cells: pd.DataFrame, test: pd.DataFrame, truth: pd.DataFrame, numerical: Sequence[str]) -> str | None:
    """Why the ledger is not the rebuilt test fold's gaps with the complete table's values, or None. ``truth`` is scaled as the fold is."""
    column = test.columns.get_indexer(pd.Index(cells["column"]))
    where = np.column_stack([cells["row"], column])
    if not np.array_equal(np.argwhere(test.isna().to_numpy()), where[np.lexsort((where[:, 1], where[:, 0]))]):
        return "the ledger is not the gaps of the rebuilt test fold"
    for name, group in cells.groupby("column"):
        mine, theirs = truth[name].iloc[group["row"]], group["actual"]
        if name in numerical:  # actual went through float32
            same = np.isclose(mine.to_numpy(dtype=float), theirs.to_numpy(dtype=float), rtol=1e-6, atol=1e-6).all()
        else:
            same = (as_category_strings(mine) == theirs.to_numpy(dtype=object).astype(str)).all()
        if not same:
            return f"{name}: a cell's actual is not the complete table's value"
    return None


def signs_of(task: Task, whole: PreparedDataset, complete: pd.DataFrame) -> tuple[pd.Series[float] | None, str | None]:
    """MNAR: per column the mechanism touches, +1 when low values are hidden and -1 when high ones are, so that fill minus
    truth times it is positive on a pull to the observed side; and why the variant is not what the mechanism says."""
    if level_of(task.item.variant).startswith("probit"):
        signs = pd.Series(-1.0, index=list(whole.numerical_columns))
    elif task.sides is not None:
        signs = pd.Series({c: 1.0 if side == "left" else -1.0 for c, side in task.sides.items()})
    else:
        return None, None
    table = whole.frame.drop(columns=[whole.label_column])
    if set(table.columns[table.isna().any()]) != set(signs.index):
        return signs, "the columns with gaps are not the ones the mechanism touches"
    assert whole.raw_numerical is not None  # the frame is scaled
    shown, hidden = whole.raw_numerical[signs.index], complete[signs.index].where(table[signs.index].isna())
    if task.sides is not None and ((hidden - shown.min().where(signs > 0, shown.max())) * signs > 0).any(axis=None):
        return signs, "a hidden value is not on the manifest's side of the cut"
    return signs, None


def item_unit(task: Task) -> Result:
    """Every fold rebuilt as the run built it and checked, every method's fills gated, scored and their bias taken."""
    item, name = task.item, task.item.name
    if task.tables is not None:
        whole, complete = task.tables
    else:
        sibling = load_complete_sibling(DatasetSpec.from_name(item.variant, None))
        assert sibling is not None
        whole, complete = panel.load(item.variant), sibling
    numerical, categorical = list(whole.numerical_columns), list(whole.categorical_columns)
    complete = in_variant_dtypes(complete.copy(), whole.frame, categorical)
    result = Result(Split(item))
    raw = pd.read_csv(raw_path(task.run)).astype({"fold": int})
    sources = {s: source_of(s, item.variant) for s in task.files}
    csvs = {s: pd.read_csv(path).astype({"fold": int}) for s, (path, _) in task.files.items()}
    result.problems += [p for s, csv in csvs.items() for p in file_problems(sources[s], task.files[s][0], item, raw, csv)]
    signs, why = signs_of(task, whole, complete)
    result.problems += [f"{name}: {why}"] if why else []
    if result.problems:
        return result
    logged = raw.set_index("fold")
    records = {"b2": logged["impute/induced/impute_score"], **{m: logged[f"{STEM}/{m}/impute_score"] for m in CLASSICS},
               **{m: csvs[s].set_index("fold")[f"{STEM}/{m}/impute_score"] for s in csvs if s != "classics" for m in sources[s].methods}}
    if level_of(item.variant) == MCAR:  # the cost's other side, already read in E236 and E237: the records alone, no ledger and no fill
        result.problems = [f"{name}: a recorded score of {LABEL[m]} is not finite" for m, r in records.items() if not np.isfinite(r.loc[list(FOLDS)]).all()]
        result.rows = [{"variant": item.variant, "method": m, "seed": item.seed, "fold": k, "impute_score": float(r.loc[k])} for m, r in records.items() for k in FOLDS]
        return result
    drifts: dict[str, float] = {}
    told: dict[int, pd.DataFrame] = {}  # LOD's fills per fold, as an export
    rows: dict[tuple[str, int], Row] = {}
    for k, split in enumerate(build_folds(whole.frame, whole.label_column, len(FOLDS), item.seed), start=1):
        dataset = fold_scaled(whole, split)
        features = dataset.frame.drop(columns=[dataset.label_column])
        train, test = np.asarray(split.train_indices), np.asarray(split.test_indices)
        truth = complete[features.columns].iloc[test].reset_index(drop=True)
        spread, scale = complete[numerical].iloc[train].std(ddof=0), pd.Series(dtype=float)
        if numerical:
            assert dataset.scaler is not None
            scale = pd.Series(np.asarray(dataset.scaler.scale_, dtype=float), index=numerical)
            truth[numerical] = (truth[numerical] - np.asarray(dataset.scaler.mean_, dtype=float)) / scale
        cells = panel.read_ledger(task.run, k, "induced")
        problem = cells_problem(cells, features.iloc[test].reset_index(drop=True), truth, numerical)
        biased = [] if signs is None else [c for c in signs.index if spread[c] > 0]
        if problem is None and not set(biased) <= set(cells["column"]):
            problem = "a column the mechanism touches has no scored cell"
        if problem is not None:
            result.problems.append(f"{name} fold {k}: {problem}")
            continue
        result.split.split[k] = train, test, spread.to_numpy(dtype=float)
        result.constant |= set() if signs is None else set(signs.index) - set(biased)
        naive = mean_mode_baselines(features.iloc[train], numerical, categorical)
        fills: dict[str, ObjectArray] = {"b2": cells["imputed"].to_numpy(dtype=object), "mean_mode": cells["column"].map(naive).to_numpy(dtype=object)}
        if signs is not None and task.sides is not None:  # signs_of stopped on a column with gaps that the manifest does not name
            shown = features[signs.index].iloc[train]
            fills["lod"] = cells["column"].map(shown.min().where(signs > 0, shown.max())).to_numpy(dtype=object)
            told[k] = cells[KEYS].assign(fold=k, lod=fills["lod"])
        for s, (path, folds) in task.files.items():
            if k not in folds:
                continue
            exported = read_fills(path.parent / "fills" / f"{name}_fold{k}.csv")
            for method in (m for m in sources[s].methods if m != "mean_mode"):
                values, off = panel.aligned(cells, exported, method)
                if values is None:
                    result.problems.append(f"{name} fold {k}: {LABEL[method]}'s fills, {off}")
                else:
                    fills[method] = values
        kept = cells["column"].isin(biased).to_numpy()
        for method, values in fills.items():
            metrics = score_cells(cells[KEYS].assign(imputed=values), naive).metrics
            record = metrics["impute_score"] if method == "lod" else float(records[method].loc[k])  # LOD has no record but this one
            verdict, drift = panel.gate(metrics["impute_score"], record)
            if verdict == "excluded":
                result.problems.append(f"{name} fold {k}: {LABEL[method]}'s fills do not rescore to the record within {panel.ABS}")
            elif verdict == "flagged":
                drifts[method] = max(drift, drifts.get(method, 0.0))
            rows[method, k] = {"variant": item.variant, "method": method, "seed": item.seed, "fold": k, "impute_score": record,
                               "mae_num_z": metrics.get("mae_num_z", np.nan), "dist_score": np.nan, "sw_score": np.nan,
                               "bias": np.nan if signs is None else signed_bias(cells[kept], values[kept], scale * signs, spread)[0]}
    if result.problems:
        return result
    # The panel opens all five fills files, so an external item with a failed fold keeps the scores its CSV was given.
    directories = {m: path.parent / "fills" for s, (path, folds) in task.files.items() if len(folds) == len(FOLDS) for m in sources[s].methods if m != "mean_mode"}
    with tempfile.TemporaryDirectory() as lod:
        for k, table in told.items():
            table.to_csv(Path(lod) / f"{name}_fold{k}.csv", index=False)
        scored = panel.item_unit(panel.Task(item, task.run, directories | ({"lod": Path(lod)} if told else {}), whole))
    result.problems += scored.problems
    for one in (r for r in scored.rows if r.method != "shuffled"):
        rows[one.method, one.fold] |= {"dist_score": one.dist_score, "sw_score": one.sw_score}
    for s in (s for s in EXTERNAL if s in csvs):
        for k in task.files[s][1]:
            for score in ("dist_score", "sw_score"):
                row, given = rows[s, k], float(csvs[s].set_index("fold")[f"{STEM}/{s}/{score}"].loc[k])
                if s not in directories:
                    row[score] = given
                elif panel.gate(float(str(row[score])), given)[0] != "ok":
                    result.problems.append(f"{name} fold {k}: {LABEL[s]}'s fills do not give the CSV's {score} again (rel 1e-6)")
    result.problems += [f"{name} fold {k}: a score of {LABEL[m]} is not finite" for (m, k), row in rows.items()
                        if not np.isfinite([float(str(row[x])) for x in ("impute_score", "dist_score", "sw_score", *(["bias"] if signs is not None else []))]).all()]
    result.rows = [*rows.values(), *({"variant": item.variant, "method": m, "seed": item.seed, "fold": k, "impute_score": float(records[m].loc[k])}
                                     for m in CLASSICS for k in FOLDS if (m, k) not in rows)]  # the classics' refit FAILED: the run's scores stand
    result.flagged = [(method, name, drift) for method, drift in drifts.items()]
    return result


def run_tasks(tasks: Sequence[Task], processes: int) -> list[Result]:
    """Dearest first, by ledger size."""
    ordered = sorted(tasks, key=lambda t: -sum(p.stat().st_size for p in (t.run / "imputation").glob("*_cells.csv")))
    if processes <= 1:
        return [item_unit(task) for task in ordered]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        return list(pool.map(item_unit, ordered, chunksize=1))


# ---------------------------------------------------------------- the rules, on a frame indexed by (variant, method, seed, fold)

def indexed(rows: Sequence[Row]) -> pd.DataFrame:
    return pd.DataFrame(rows).set_index(["variant", "method", "seed", "fold"]).sort_index()


def own(frame: pd.DataFrame, variant: str, method: str, score: str) -> Folds:
    """The method's finite folds; empty when it has none."""
    if (variant, method) not in frame.index:
        return pd.Series(frame[score].iloc[:0].droplevel(["variant", "method"]))
    return pd.Series(frame[score].loc[(variant, method)]).dropna()


def members(frame: pd.DataFrame, variant: str, tier: str, score: str) -> dict[int, str]:
    """Seed -> the tier's member, the lowest five-fold mean of ``score`` on that run; no entry for a run short of a member's fold."""
    folds = {m: own(frame, variant, m, score) for m in TIERS[tier]}
    whole = [s for s in SEEDS if all((f.index.get_level_values("seed") == s).sum() == len(FOLDS) for f in folds.values())]
    return {s: min((float(f.loc[s].mean()), m) for m, f in folds.items())[1] for s in whole}


def value(frame: pd.DataFrame, variant: str, name: str, score: str) -> Folds:
    if name not in TIERS:
        return own(frame, variant, name, score)
    parts: list[Folds] = [own(frame, variant, m, score).loc[[s]] for s, m in members(frame, variant, name, score).items()]
    return pd.concat(parts) if parts else own(frame, variant, "", score)


def sides_of(frame: pd.DataFrame, variant: str, against: str, score: str) -> pd.DataFrame:
    """One row per (seed, fold) both have: ``b2/<score>``, ``x/<score>`` and ``diff``, B2 minus the opponent; below 0, B2 is better."""
    both = pd.DataFrame({f"b2/{score}": value(frame, variant, "b2", score), f"x/{score}": value(frame, variant, against, score)}).dropna()
    return both.assign(diff=both.iloc[:, 0] - both.iloc[:, 1]).rename_axis(["seed", "fold"]).reset_index()


def tally(folds: Sequence[pd.DataFrame], rule: str) -> str:
    calls = [RULES[rule](one) for one in folds if len(one)]
    return " / ".join(str(calls.count(call)) for call in ("better", "none", "worse"))


@dataclass(frozen=True)
class Test:
    result: Across
    folds: list[pd.DataFrame]  # per table, ``diff``


def level_test(frame: pd.DataFrame, variants: Sequence[str], against: str, score: str) -> Test:
    """Wilcoxon over the tables' relative gaps (B2 - opponent) / opponent of the paired fold means."""
    arms = {v: both for v in variants if len(both := sides_of(frame, v, against, score))}
    return Test(across(compare(arms, "b2", arms, "x", score), score), list(arms.values()))


def contrast_of(frame: pd.DataFrame, variant: str, base: str, rival: str, score: str) -> pd.DataFrame:
    """Per (seed, fold), ``diff``: B2 minus the rival on the variant, minus the same on the base; above 0, the variant's mechanism costs B2 ground."""
    ours, control = (sides_of(frame, v, rival, score)[["seed", "fold", "diff"]] for v in (variant, base))
    both = ours.merge(control, on=["seed", "fold"], suffixes=("_variant", "_base"), validate="one_to_one")
    return both.assign(diff=both["diff_variant"] - both["diff_base"])


def contrast(frame: pd.DataFrame, table: str, rate: str, rival: str, score: str) -> pd.DataFrame:
    return contrast_of(frame, f"{table}_marf_{rate}", f"{table}_marfctl_{rate}", rival, score)


def cost_test(frame: pd.DataFrame, rate: str, rival: str, score: str) -> Test:
    """Wilcoxon over the tables' mean contrasts, in the score's points."""
    folds = {t: one for t in TABLES if len(one := contrast(frame, t, rate, rival, score))}
    pairs = {t: Pair(0.0, 1.0, float(one["diff"].mean()), "none", len(one), SEEDS) for t, one in folds.items()}
    return Test(across(pairs, score), list(folds.values()))


def adjusted(tests: Mapping[str, Test]) -> dict[str, float]:
    """Holm over the family given; an untestable opponent counts as p = 1."""
    return holm({name: test.result.p if np.isfinite(test.result.p) else 1.0 for name, test in tests.items()})


def cost_call(holm_p: float, ahead: bool | None) -> str:
    if not holm_p < 0.05 or ahead is None:
        return "no cost detected"
    return "MAR gains ground" if ahead else "MAR costs ground"


# ---------------------------------------------------------------- Markdown

def _bounds(folds: pd.DataFrame, rule: str) -> str:
    _, low, high = nadeau_bengio_interval(folds["diff"], RATIOS[rule])
    return f"[{low:+.4f}, {high:+.4f}] {RULES[rule](folds)}"


def _points(x: float) -> str:
    return f"{x:+.4f}" if np.isfinite(x) else "-"


def _contrast_cells(one: pd.DataFrame) -> list[str]:
    return [str(len(one)), *(f"{one[x].mean():+.4f}" for x in ("diff_variant", "diff_base", "diff")), *(_bounds(one, rule) for rule in RATIOS)]


def level_table(frame: pd.DataFrame, variants: Sequence[str], opponents: Sequence[str], score: str, calls: bool) -> str:
    """One family: every opponent's test, with Holm and the call only where the ticket gives one."""
    tests = {o: level_test(frame, variants, o, score) for o in opponents}
    holm_p = adjusted(tests)
    rows = [[LABEL[o], str(t.result.tables), _pct(t.result.median), _p(t.result.p),
             *([_p(holm_p[o]), f"**{opponent_call(holm_p[o], t.result.a_ahead, LABEL[o], 'B2')}**"] if calls else []), *(tally(t.folds, rule) for rule in RATIOS)]
            for o, t in tests.items()]
    return markdown(["B2 against", "tables", "median gap", "Wilcoxon p", *(["Holm p", "call"] if calls else []), *(f"better / none / worse, {rule}" for rule in RATIOS)], rows)


def cost_table(frame: pd.DataFrame, score: str, calls: bool) -> str:
    rows = []
    for rival in RIVALS:
        tests = {rate: cost_test(frame, rate, rival, score) for rate in RATES}
        holm_p = adjusted(tests)
        for rate, t in tests.items():
            above = sum(float(one["diff"].mean()) > 0 for one in t.folds)
            rows.append([LABEL[rival], rate, str(t.result.tables), _points(t.result.median), f"{above} of {len(t.folds)}", _p(t.result.p),
                         *([_p(holm_p[rate]), f"**{cost_call(holm_p[rate], t.result.a_ahead)}**"] if calls else []), *(tally(t.folds, rule) for rule in RATIOS)])
    return markdown(["rival", "rate", "tables", "median contrast", "tables above 0", "Wilcoxon p", *(["Holm p", "call"] if calls else []),
                     *(f"B2 gains / none / loses, {rule}" for rule in RATIOS)], rows)


def detail_table(frame: pd.DataFrame, variants: Sequence[str], opponents: Sequence[str], score: str) -> str:
    rows = []
    for variant in variants:
        for o in opponents:
            both = sides_of(frame, variant, o, score)
            if not len(both):
                continue
            chosen = f" ({', '.join(members(frame, variant, o, score).values())})" if o in TIERS else ""
            ours, theirs = float(both[f"b2/{score}"].mean()), float(both[f"x/{score}"].mean())
            rows.append([table_of(variant), LABEL[o] + chosen, str(len(both)), f"{ours:.4f}", f"{theirs:.4f}", _pct(ours / theirs - 1 if theirs else np.nan),
                         f"{ours - theirs:+.4f}", *(_bounds(both, rule) for rule in RATIOS)])
    return markdown(["table", "opponent (a tier's member per seed)", "fold pairs", "B2", "opponent", "gap", "B2 − opponent", *(f"{rule}, 95%" for rule in RATIOS)], rows)


def means_table(frame: pd.DataFrame, variants: Sequence[str], opponents: Sequence[str], score: str) -> str:
    """Every table's means on a score without a call, with the opponent's NB 1/4 and 2/7 verdicts for B2."""
    rows = []
    for variant in variants:
        ours = own(frame, variant, "b2", score)
        if not len(ours):
            continue
        cells = []
        for both in (sides_of(frame, variant, o, score) for o in opponents):
            cells.append(f"{both[f'x/{score}'].mean():.4f} {' / '.join(RULES[rule](both) for rule in RATIOS)}" if len(both) else "-")
        rows.append([table_of(variant), f"{ours.mean():.4f}", *cells])
    return markdown(["table", "B2", *(LABEL[o] for o in opponents)], rows)


def bias_table(frame: pd.DataFrame, mechanism: str) -> str:
    variants, rows = [f"{t}_{mechanism}" for t in ORDERED], []
    for method in (*METHODS, "lod"):
        folds = {v: own(frame, v, method, "bias") for v in variants}
        if not any(map(len, folds.values())):
            continue
        cells = []
        for f in folds.values():
            half = [high - mean for mean, _, high in (nadeau_bengio_interval(f, ratio) for ratio in RATIOS.values())]
            cells.append(f"{f.mean():+.3f} ± {half[0]:.3f} ({half[1]:.3f})" if len(f) else "-")
        rows.append([LABEL[method], *cells, f"{np.mean([float(f.mean()) for f in folds.values() if len(f)]):+.3f}"])
    return markdown(["method", *ORDERED, "mean of the tables"], rows)


def short_pairs(frame: pd.DataFrame, study: str) -> str:
    """The pairs a FAILED item left with fewer than 15 folds, on ``impute_score`` and on the fills' scores."""
    lines = []
    for variant in variants_of(study):
        level = level_of(variant)
        opponents = RIVALS if level.startswith("marfctl") else (*LEVEL, *(["strong"] if study == "e263" else ["notmiwae_mean"]))
        expected = {m for s in sources_of(variant) for m in SOURCES[s].methods}
        for o in (o for o in opponents if o in TIERS or o in expected):
            for score in ("impute_score", "dist_score"):
                n = len(sides_of(frame, variant, o, score))
                if n < FULL:
                    lines.append(f"- {variant}, {LABEL[o]}, `{score}`{'' if score == 'impute_score' else ' (as `sw_score` and MAE)'}: {n} of {FULL} fold pairs")
    return "\n".join(lines) or "none."


READING = ("Lower is better on every score. Gap = (B2 − opponent) / opponent of the paired fold means; negative, B2 is ahead. NB: Nadeau–Bengio's 95% interval over the "
           "(seed, fold) pairs at that test/train ratio, better / none / worse for B2; 1/4 is the registered one and 2/7 the folds' real ratio. `bar` is the best of mean/mode, kNN-5, "
           "kNN-10, HGB and LightGBM, `strong_live` the best of missForest, condexp, SoftImpute and ICE, `strong` those four and TabPFN v2; each is chosen per run on the "
           "five-fold mean of the score being read. " + e242.HI + " sees the test rows' observed cells; every other method is fitted on the training rows only.")


def beside(frame: pd.DataFrame, groups: Mapping[str, Sequence[str]], opponents: Sequence[str], number: int, cost: bool) -> list[str]:
    out = [f"## {number}. Beside, no call: `dist_score`, `sw_score` and MAE on the exported fills",
           "Raw Wilcoxon p, no Holm. MAE is in the fold's scaled units and is absent on a table without numerical columns."]
    for score in BESIDE:
        for title, variants in groups.items():
            shown = [o for o in opponents if any(len(own(frame, v, o, score)) for v in variants) or o in TIERS]
            out += [f"### `{score}`, {title}", level_table(frame, variants, shown, score, False), "Means; after each opponent, B2's verdict at 1/4 / at 2/7.",
                    means_table(frame, variants, shown, score)]
        if cost:
            out += [f"### `{score}`, cost of the mechanism", cost_table(frame, score, False)]
    return out


def report_e263(frame: pd.DataFrame) -> str:
    groups = {f"MAR at {rate}": [f"{t}_marf_{rate}" for t in TABLES] for rate in RATES}
    out = [READING, "## 1. Level under MAR, `impute_score`",
           "Two-sided Wilcoxon over the tables' gaps, Holm over the eight opponents within a rate. B2 ahead or behind at Holm p < 0.05, the side being the sign of the rank sum; "
           "no call otherwise. ReMasker has the 8 numerical tables, so its raw p is never under 0.0078 and it can be called only when at least two other opponents have a smaller p."]
    out += [part for title, variants in groups.items() for part in (f"### {title}", level_table(frame, variants, LEVEL, "impute_score", True))]
    out += ["## 2. Cost of the mechanism, `impute_score`",
            "Per table, (B2 − rival) on `marf` minus the same on `marfctl`, paired by seed and fold, in the score's points; above 0, MAR costs B2 ground. The rival is chosen in "
            "each variant apart. Two-sided Wilcoxon over the tables, Holm over the two rates within a rival. `strong` is primary, `bar` secondary.",
            cost_table(frame, "impute_score", True), "### Per table"]
    rows = []
    for rival in RIVALS:
        for rate in RATES:
            for t in TABLES:
                if len(one := contrast(frame, t, rate, rival, "impute_score")):
                    rows.append([LABEL[rival], rate, t, *_contrast_cells(one)])
    out += [markdown(["rival", "rate", "table", "fold pairs", "B2 − rival, MAR", "same, control", "contrast", *(f"{rule}, 95%" for rule in RATIOS)], rows),
            "## 3. Per table, `impute_score`"]
    out += [part for title, variants in groups.items() for part in (f"### {title}", detail_table(frame, variants, LEVEL, "impute_score"))]
    return "\n\n".join([*out, *beside(frame, groups, LEVEL, 4, True)])


def descriptive_e264(frame: pd.DataFrame) -> list[str]:
    """LOD and the cost against MCAR (ticket 132, amendment of 2026-12-24, 10:27): no p-value and no call."""
    censored = [f"{t}_censor_60nan" for t in ORDERED]
    out = ["## 5. Descriptive, no call: B2 against LOD on `censor_60nan`",
           "LOD fills each gap with the column's lowest (left cut) or highest (right cut) observed value of the training fold. It is told the side of the cut, so it is in no tier, "
           "no Holm family and no call; its signed bias is in section 2. B2 − LOD below 0: B2 is ahead."]
    for score in SCORES:
        folds = [sides_of(frame, v, "lod", score) for v in censored]
        out += [f"### `{score}`, B2 against LOD", detail_table(frame, censored, ["lod"], score),
                f"Tables better / none / worse for B2: {', '.join(f'{tally(folds, rule)} at {rule}' for rule in RATIOS)}."]
    rows, totals = [], []
    for rival in FAMILIES["primary"]:
        for m in MECHANISMS:
            costs = {t: one for t in ORDERED if len(one := contrast_of(frame, f"{t}_{m}", f"{t}_{MCAR}", rival, "impute_score"))}
            rows += [[LABEL[rival], f"`{m}`", t, *_contrast_cells(one)] for t, one in costs.items()]
            above = sum(float(one["diff"].mean()) > 0 for one in costs.values())
            totals.append([LABEL[rival], f"`{m}`", f"{above} of {len(costs)}", *(tally(list(costs.values()), rule) for rule in RATIOS)])
    return [*out, "## 6. Descriptive, no call: cost against MCAR, `impute_score`",
            "Per table, (B2 − rival) on the mechanism's variant minus the same on the table's `60nan` (MCAR), paired by seed and fold, in the score's points; above 0 (worse), "
            "the mechanism costs B2 ground. `bar` is chosen in each variant apart. The MCAR side is the recorded scores of `e237-b1-b2` and of E236's TabPFN v2; its fills are not rescored here.",
            "Limits: the MCAR side was read in E236 and E237, and `texture` and `wall-robot-navigation` under censoring, LOD included, in E261. `impute_score` divides by the "
            "mean/mode fill's error, which the mechanism moves too, so only the gap to a rival is compared between mechanisms, never a level, and censoring hides 0.51 of the cells of "
            "`segment` and `steel-plates-fault`, some of whose columns it leaves complete, against 0.60 under MCAR.",
            markdown(["rival", "mechanism", "tables above 0", *(f"B2 gains / none / loses, {rule}" for rule in RATIOS)], totals),
            "### Per table, against MCAR",
            markdown(["rival", "mechanism", "table", "fold pairs", "B2 − rival, mechanism", "same, MCAR", "contrast", *(f"{rule}, 95%" for rule in RATIOS)], rows)]


def report_e264(frame: pd.DataFrame, constant: Mapping[str, Sequence[str]], excluded: Mapping[str, Sequence[str]]) -> str:
    groups = {mechanism: [f"{t}_{mechanism}" for t in ORDERED] for mechanism in MECHANISMS}
    everyone = {m: tuple(o for o in (*FAMILIES["primary"], *FAMILIES["secondary"]) if o != "remasker" or m == "probit_60nan") for m in MECHANISMS}
    out = [READING, "## 1. `impute_score`, each mechanism apart",
           "Two-sided Wilcoxon over the tables' gaps. **Primary:** `bar` and TabPFN v2, Holm over the two; B2 ahead or behind at Holm p < 0.05, no call otherwise. **Secondary, "
           "descriptive:** the others, Holm over them printed. With 8 tables the smallest p is 0.0078: over the seven of `probit_60nan` Holm starts at 0.0547, so none can pass 0.05, "
           "while over the six of `censor_60nan` it starts at 0.0469 and one can. `texture` and `wall-robot-navigation` under `censor_60nan` were read "
           "in E261, where B2 fell behind both primary opponents on `texture` and behind TabPFN v2 on `wall-robot-navigation`."]
    for mechanism, variants in groups.items():
        for family, opponents in FAMILIES.items():
            shown = [o for o in opponents if o in everyone[mechanism]]
            table = level_table(frame, variants, shown, "impute_score", True)
            out += [f"### `{mechanism}`, {family}", table if family == "primary" else table.replace("| call |", "| descriptive reading |").replace("**", "")]
    out += ["## 2. Signed bias, no call",
            "Fill − truth on the hidden cells, averaged within a column, over the column's standard deviation in the complete table's training rows (E244's unit), signed so that "
            "positive is a pull toward the observed side, averaged over the columns the mechanism touches. Mean ± half of the NB 95% interval at 1/4 (at 2/7)."]
    for mechanism in MECHANISMS:
        out += [f"### `{mechanism}`", bias_table(frame, mechanism)]
        notes = [f"- {v}: {', '.join(names)} constant in the training rows, left out" for v, names in constant.items() if v in groups[mechanism] and names]
        notes += [f"- {v}: {', '.join(names)} left complete by the cut, left out" for v, names in excluded.items() if v in groups[mechanism] and names]
        out += ["\n".join(notes)] if notes else []
    out += ["## 3. Per table, `impute_score`"]
    out += [part for m, variants in groups.items() for part in (f"### `{m}`", detail_table(frame, variants, everyone[m], "impute_score"))]
    return "\n\n".join([*out, *beside(frame, groups, (*FAMILIES["primary"], *FAMILIES["secondary"]), 4, False), *descriptive_e264(frame)])


# ---------------------------------------------------------------- the read

def read(study: str, root: Path, manifest: Mapping[str, Any], header: str, processes: int, tables: Tables | None = None) -> tuple[str, int]:
    """The report and its exit code: 3 while an item is missing, 1 when a check fails (no score either way), 0 read."""
    covered = coverage(study, root, manifest, tables)
    if covered.missing:
        return f"{header}\n\n## Coverage: NOT READ\n\n{covered.text}\n", 3
    return assemble(study, run_tasks(covered.tasks, processes), manifest, f"## Coverage and checks\n\n{covered.text}", header)


def assemble(study: str, results: Sequence[Result], manifest: Mapping[str, Any], coverage_text: str, header: str) -> tuple[str, int]:
    problems = [p for r in results for p in r.problems]
    if study == "e263" and not problems:
        splits = {(r.split.item.variant, r.split.item.seed): r.split for r in results}
        pairs = tuple((f"{t}_marf_{rate}", f"{t}_marfctl_{rate}") for t in TABLES for rate in RATES)
        problems = pair_problems(Study("", pairs, 0, ()), [splits.get((v, s), Split(Item(v, s, 0))) for v in variants_of(study) for s in SEEDS])
    if problems:
        return f"{header}\n\n{coverage_text}\n\n## NOT READ: {len(problems)} checks failed\n\n" + "\n".join(f"- {p}" for p in problems) + "\n", 1
    frame = indexed([row for r in results for row in r.rows])
    flagged = [[LABEL[m], name, f"{drift:.2e}"] for r in results for m, name, drift in sorted(r.flagged)]
    if study == "e263":
        body = report_e263(frame)
    else:
        constant = {v: sorted({c for r in results if r.split.item.variant == v for c in r.constant}) for v in variants_of(study)}
        body = report_e264(frame, constant, {v: list(manifest[v]["excluded"]) for v in variants_of(study) if v in manifest})
    return "\n\n".join([
        header, "These tables and seeds were read under MCAR (E236 to E242, E253) and B2 was chosen knowing part of that; the gaps are new.", coverage_text,
        "Every check passed: mean/mode of every offline CSV equal to the B2 run's (rel 1e-6); every ledger the gaps of its rebuilt fold, with the complete table's values; every fills "
        "file on the ledger's cells; every fill, the refitted classics' against the B2 run's record, rescoring within 0.005"
        + ("; both variants of a MAR pair on the same rows." if study == "e263" else ". Of the MCAR runs of section 6 only the variant, seed, mean/mode and finiteness.") + (" Beyond rel 1e-6, so read but listed:" if flagged else " None is beyond rel 1e-6."),
        *([markdown(["method", "item", "largest fold drift of `impute_score`"], flagged)] if flagged else []),
        "Fewer than 15 fold pairs:", short_pairs(frame, study), body]).replace("—", "-") + "\n", 0  # e236_read's sign for no value


# ---------------------------------------------------------------- selftest: hand-made frames, then fabricated tables, runs, records and fills

WAVE = 0.004 * np.array([-1.0, 1.0, -1.0, 1.0, 0.0])
SOLVED = {m: 5.0 for m in METHODS} | {"b2": 0.5}


def _frame(study: str, set_to: Mapping[tuple[str, str], float]) -> pd.DataFrame:
    """Every variant and method at 5 but B2 at 0.5, and ``set_to``'s (variant, method) at its value; the same on every fold and score."""
    index = pd.MultiIndex.from_product([[*variants_of(study), *mcar_of(study)], METHODS, SEEDS, FOLDS], names=["variant", "method", "seed", "fold"])
    one = pd.Series([set_to.get((v, m), SOLVED[m]) for v, m, _, _ in index], index=index)
    return pd.DataFrame({score: one for score in (*SCORES, "bias")}).sort_index()


def _exact(against: Sequence[int], n: int) -> float:
    """The two-sided signed-rank p with ranks 1 to n and those listed on the other side, counted over the 2^n sign patterns."""
    low = min(sum(against), n * (n + 1) // 2 - sum(against))
    return min(1.0, 2 * float(sum(sum(some) <= low for size in range(n + 1) for some in combinations(range(1, n + 1), size))) / 2.0**n)


def _row(text: str, *starts: str) -> list[str]:
    """The cells of the first table row starting with the labels, after the headings listed before the last of them."""
    *headings, label = starts
    for heading in headings:
        text = text.split(heading, 1)[1]
    return [c.strip() for c in next(x for x in text.splitlines() if x.startswith(f"| {label} |")).strip("|").split(" | ")]


def _rule_checks() -> None:
    assert len(TABLES) == 12 and len(ORDERED) == 8 and len(variants_of("e263")) == 48 and len(variants_of("e264")) == 16
    wanted = {s: sum(s in sources_of(v) and source_of(s, v) == SOURCES[s] for study in TITLE for v in variants_of(study)) * len(SEEDS) for s in SOURCES}
    assert wanted == {"classics": 186, "tabpfn": 186, "macode": 120, "remasker": 72, "hyperimpute": 120, "gain": 120, "notmiwae": 42}, wanted
    assert np.isclose(_exact([], 12), 2 / 4096) and np.isclose(_exact([], 8), 2 / 256)

    # Level. Table i's gap against an opponent is i%, B2 ahead except on the ranks listed; ICE is strong_live, HGB the bar.
    behind = {"hgb": (), "missforest": (), "ice": (12,), "tabpfn": tuple(range(1, 13)), "macode": (1, 2, 11), "remasker": (), "hyperimpute": (10,), "gain": (1, 3, 5, 8, 10, 12)}
    set_to: dict[tuple[str, str], float] = {}
    for method, ranks in behind.items():
        for i, t in enumerate(ORDERED if method == "remasker" else TABLES, start=1):
            gap = (1 if i in ranks else -1) * i / 100 - (0.3 if method == "missforest" else 0.0)
            set_to[f"{t}_marf_20nan", method] = 0.5 / (1 + gap)
    frame = _frame("e263", set_to)
    frame = frame.drop(index=[(v, "remasker") for v in variants_of("e263") if table_of(v) not in ORDERED])
    raw = {o: _exact(behind[{"bar": "hgb", "strong_live": "ice"}.get(o, o)], 8 if o == "remasker" else 12) for o in LEVEL}
    text = level_table(frame, [f"{t}_marf_20nan" for t in TABLES], LEVEL, "impute_score", True)
    order, running = sorted(LEVEL, key=raw.__getitem__), 0.0
    for rank, o in enumerate(order):  # Holm by hand
        running = max(running, min(1.0, (8 - rank) * raw[o]))
        row = _row(text, LABEL[o])
        side = "behind" if o == "tabpfn" else "ahead of"
        assert row[1] == ("8" if o == "remasker" else "12") and row[3:6] == [_p(raw[o]), _p(running), f"**{f'B2 {side} {LABEL[o]}' if running < 0.05 else 'no call'}**"], (o, row)
        lost = len(behind[{"bar": "hgb", "strong_live": "ice"}.get(o, o)])
        assert row[6] == row[7] == f"{(8 if o == 'remasker' else 12) - lost} / 0 / {lost}", (o, row)
    said = {o: _row(text, LABEL[o])[5] for o in LEVEL}
    assert "behind" in said["tabpfn"] and "ahead" in said["bar"] and said["gain"] == "**no call**" and said["strong_live"] == "**no call**", said
    assert _row(text, "`bar`")[2] == "-6.5%" and _row(text, "TabPFN v2")[2] == "+6.5%"
    assert _row(level_table(frame, [f"{t}_marf_60nan" for t in TABLES], LEVEL, "impute_score", True), "`bar`")[2] == "-90.0%"  # the rates are read apart

    # Cost: strong is TabPFN v2, the bar HGB. B2 loses i thousandths under MAR on strong at 20nan, gains them on the bar at 60nan.
    def costs(lose: Mapping[tuple[str, str], Sequence[float]]) -> pd.DataFrame:
        values = {(f"{t}_{family}_{rate}", m): 0.6 - (moved[i] if family == "marf" else 0.0) for (rate, m), moved in lose.items() for i, t in enumerate(TABLES) for family in ("marf", "marfctl")}
        return _frame("e263", values)
    up = [i / 1000 for i in range(1, 13)]
    mixed = [-x if i % 2 else x for i, x in enumerate(up)]
    frame = costs({("20nan", "tabpfn"): up, ("60nan", "tabpfn"): mixed, ("20nan", "hgb"): [0.0] * 12, ("60nan", "hgb"): [-x for x in up]})
    text = cost_table(frame, "impute_score", True)
    p, half = _exact([], 12), _exact([i for i in range(1, 13) if i % 2 == 0], 12)
    for rival, rate, want in (("`strong`", "20nan", ["12", "+0.0065", "12 of 12", _p(p), _p(2 * p), "**MAR costs ground**", "0 / 0 / 12", "0 / 0 / 12"]),
                              ("`strong`", "60nan", ["12", "-0.0005", "6 of 12", _p(half), _p(half), "**no cost detected**", "6 / 0 / 6", "6 / 0 / 6"]),
                              ("`bar`", "20nan", ["12", "+0.0000", "0 of 12", "1", "1", "**no cost detected**", "0 / 12 / 0", "0 / 12 / 0"]),
                              ("`bar`", "60nan", ["12", "-0.0065", "0 of 12", _p(p), _p(2 * p), "**MAR gains ground**", "12 / 0 / 0", "12 / 0 / 0"])):
        row = _row(text, f"{rival} | {rate}")
        assert row[2:] == want, (rival, rate, row, want)
    assert contrast(frame, TABLES[2], "20nan", "strong", "impute_score")["diff"].round(9).eq(0.003).all()
    # The rival of each variant is its own: ICE takes strong on the control alone.
    frame.loc[(f"{TABLES[0]}_marfctl_20nan", "ice"), "impute_score"] = 0.1
    assert set(members(frame, f"{TABLES[0]}_marfctl_20nan", "strong", "impute_score").values()) == {"ice"}
    assert np.allclose(contrast(frame, TABLES[0], "20nan", "strong", "impute_score")["diff"], (0.5 - 0.599) - (0.5 - 0.1))
    # Holm over the two rates: a raw p between 0.025 and 0.05 on both is no call, though each would be alone.
    ranks = next(r for size in range(1, 12) for r in combinations(range(1, 13), size) if 0.025 < _exact(r, 12) < 0.05)
    signed = [-x if i in ranks else x for i, x in enumerate(up, start=1)]
    text = cost_table(costs({(rate, "tabpfn"): signed for rate in RATES}), "impute_score", True)
    assert all(_row(text, f"`strong` | {rate}")[5:8] == [_p(_exact(ranks, 12)), _p(2 * _exact(ranks, 12)), "**no cost detected**"] for rate in RATES), text

    # Pairing is by seed and fold: a move shared by both sides, or by both variants, cancels; a table counts by its mean, not a fold.
    frame = costs({("20nan", "tabpfn"): up})
    seed, fold = (frame.index.get_level_values(name).to_numpy(dtype=int) for name in ("seed", "fold"))
    ours, mar = frame.index.get_level_values("method") == "b2", frame.index.get_level_values("variant").str.contains("_marf_")
    moves = (fold + 5 * (seed - SEEDS[0])) / 1000
    frame["impute_score"] += moves * (1 + ours) + WAVE[fold - 1] * (ours & mar)
    one = sides_of(frame, f"{TABLES[0]}_marfctl_20nan", "strong", "impute_score")
    assert len(one) == FULL and np.allclose(one["diff"], -0.1 + (one["fold"] + 5 * (one["seed"] - SEEDS[0])) / 1000)
    one = contrast(frame, TABLES[2], "20nan", "strong", "impute_score")
    assert len(one) == FULL and np.allclose(one["diff"], 0.003 + WAVE[one["fold"] - 1]) and np.isclose(cost_test(frame, "20nan", "strong", "impute_score").result.median, 0.0065)

    # NB at 1/4 and 2/7: a mean between the two margins is a verdict at 1/4 only.
    noise = np.tile(WAVE, 3)
    unit = 2.144787 * noise.std(ddof=1)  # t(0.975, 14)
    mean = unit * (np.sqrt(1 / 15 + 1 / 4) + np.sqrt(1 / 15 + 2 / 7)) / 2
    keys = pd.MultiIndex.from_product([SEEDS, FOLDS], names=["seed", "fold"]).to_frame(index=False)
    assert [tally([keys.assign(diff=noise + by)], rule) for by in (mean, -mean) for rule in RATIOS] == ["0 / 0 / 1", "0 / 1 / 0", "1 / 0 / 0", "0 / 1 / 0"]

    # MNAR: families of two and of the rest, on 8 tables; the smallest p, 0.0078, doubles to 0.0156 in the first and stays short in the second.
    set_to = dict[tuple[str, str], float]()
    for mechanism, direction in zip(MECHANISMS, (-1, 1)):
        for i, t in enumerate(ORDERED, start=1):
            set_to |= {(f"{t}_{mechanism}", "hgb"): 0.5 / (1 - i / 100), (f"{t}_{mechanism}", "tabpfn"): 0.5 / (1 + direction * i / 100),
                       (f"{t}_{mechanism}", "gain"): 0.5 / (1 + (i / 100 if i % 2 else -i / 100))}
    frame = _frame("e264", set_to)
    frame = frame.drop(index=[(f"{t}_censor_60nan", "remasker") for t in ORDERED])
    text = report_e264(frame, {f"{ORDERED[0]}_probit_60nan": ["flat"]}, {f"{ORDERED[1]}_censor_60nan": ["whole"]})
    for mechanism, words in (("probit_60nan", "ahead of"), ("censor_60nan", "behind")):
        first, second = f"### `{mechanism}`, primary", f"### `{mechanism}`, secondary"
        assert _row(text, first, "`bar`")[1:6] == ["8", "-4.5%", "0.00781", "0.0156", "**B2 ahead of `bar`**"], text[:3000]
        assert _row(text, first, "TabPFN v2")[3:6] == ["0.00781", "0.0156", f"**B2 {words} TabPFN v2**"], text[:3000]
        n = 7 if mechanism == "probit_60nan" else 6  # ReMasker is out of the censored family
        assert _row(text, second, "missForest")[4] == _p(n * 2 / 256) and _row(text, second, "GAIN (inductive)")[5] == "no call", text[:4000]
        assert ("| ReMasker |" in text.split(second)[1].split("##")[0]) == (n == 7)
    # LOD far ahead of everything leaves sections 1 to 4 as they are, but for its own line in the censored bias table.
    lod = frame.loc[(censored := [f"{t}_censor_60nan" for t in ORDERED], ["b2"]), :].rename(index={"b2": "lod"}, level="method") * 0.002
    beaten = report_e264(pd.concat([frame, lod]).sort_index(), {f"{ORDERED[0]}_probit_60nan": ["flat"]}, {f"{ORDERED[1]}_censor_60nan": ["whole"]})
    before, after = (x.split("## 5.")[0].splitlines() for x in (text, beaten))
    own_line = [x for x in after if "LOD" in x]
    assert len(censored) == 8 and len(own_line) == 1 and own_line[0].startswith("| LOD (told the side) | +0.001") and [x for x in after if x not in own_line] == before, own_line
    for score in SCORES:
        part = beaten.split("## 5.")[1].split(f"### `{score}`, B2 against LOD")[1].split("##")[0]
        assert part.count("| +0.4990 |") == 8 and "for B2: 0 / 0 / 8 at NB 1/4, 0 / 0 / 8 at NB 2/7." in part, part
    # Cost against MCAR: the bar is HGB on the variants and kNN-5 under MCAR; 0.5 - 0.5 / (1 - i%) + 0.02 is above 0 for i = 1 to 3 only.
    set_to |= {(f"{t}_{MCAR}", m): x for t in ORDERED for m, x in (("knn5", 0.52), ("tabpfn", 0.51))}
    cost = report_e264(_frame("e264", set_to), {}, {}).split("## 5.")[1]
    for rival, m, want in (("`bar`", "probit_60nan", ["3 of 8", "5 / 0 / 3"]), ("`bar`", "censor_60nan", ["3 of 8", "5 / 0 / 3"]),
                           ("TabPFN v2", "probit_60nan", ["1 of 8", "7 / 0 / 1"]), ("TabPFN v2", "censor_60nan", ["8 of 8", "0 / 0 / 8"])):
        row = _row(cost, "## 6.", f"{rival} | `{m}`")
        assert row[2:] == [*want, want[1]], (rival, m, row)
    assert _row(cost, "### Per table, against MCAR", f"`bar` | `probit_60nan` | {ORDERED[3]}")[3:7] == ["15", "-0.0208", "-0.0200", "-0.0008"], cost
    assert " p |" not in cost and "**" not in cost
    set_to = {(f"{t}_probit_60nan", m): 0.5 / (1 + (i if i < 3 else -i) / 100) for m in ("hgb", "tabpfn") for i, t in enumerate(ORDERED, start=1)}  # raw p 0.0391 on both
    two = level_table(_frame("e264", set_to), [f"{t}_probit_60nan" for t in ORDERED], FAMILIES["primary"], "impute_score", True)
    assert all(_row(two, LABEL[o])[3:6] == [_p(_exact((1, 2), 8)), _p(2 * _exact((1, 2), 8)), "**no call**"] for o in FAMILIES["primary"]) and _exact((1, 2), 8) < 0.05, two
    assert f"- {ORDERED[0]}_probit_60nan: flat constant" in text and f"- {ORDERED[1]}_censor_60nan: whole left complete" in text

    # Tiers: the score read decides, the mean and not a fold, ties by name; a run short of one member has no tier, and the pair loses its folds.
    v = f"{TABLES[0]}_marf_60nan"
    frame = _frame("e263", {(v, "knn5"): 0.4, (v, "hgb"): 0.4, (v, "tabpfn"): 0.3})
    frame.loc[(v, "lgbm"), "sw_score"] = 0.2
    frame.loc[(v, "knn10", SEEDS[1]), "impute_score"] = [0.9, 0.2, 0.2, 0.2, 0.2]
    assert members(frame, v, "bar", "impute_score") == dict(zip(SEEDS, ("hgb", "knn10", "hgb"))) and set(members(frame, v, "bar", "sw_score").values()) == {"lgbm"}
    assert set(members(frame, v, "strong", "dist_score").values()) == {"tabpfn"} and "tabpfn" not in members(frame, v, "strong_live", "dist_score").values()
    gone = frame.drop(index=[(v, "tabpfn", SEEDS[0], k) for k in FOLDS])
    assert list(members(gone, v, "strong", "impute_score")) == list(SEEDS[1:]) and len(contrast(gone, TABLES[0], "60nan", "strong", "impute_score")) == 10
    listed = short_pairs(gone, "e263")
    assert f"- {v}, TabPFN v2, `impute_score`: 10 of 15" in listed and f"- {v}, `strong`, `impute_score`: 10 of 15" in listed and listed.count("impute_score") == 2, listed
    assert level_test(gone.drop(index=[(v, "tabpfn")]), [v, f"{TABLES[1]}_marf_60nan"], "tabpfn", "impute_score").result.tables == 1


SMALL = {"TABLES": ("segment", "cmc", "texture"), "ORDERED": ("segment", "texture")}  # the fabricated study's; texture reads E261's files
SIDES = {"a": "left", "b": "right", "c": "left"}


def _fake_tables() -> tuple[dict[str, tuple[PreparedDataset, pd.DataFrame]], dict[str, Any]]:
    """Three numerical columns on different scales; segment adds a constant one, cmc two categories, one written as a number, which
    the complete table reads as integers and a variant as floats. The frame is scaled over the table, as ``prepare_dataset`` leaves it."""
    tables: dict[str, tuple[PreparedDataset, pd.DataFrame]] = {}
    manifest: dict[str, Any] = {}
    n = 100
    for i, variant in enumerate(v for side in (variants_of, mcar_of) for study in TITLE for v in side(study)):
        table, level = table_of(variant), level_of(variant)
        rng = np.random.default_rng(SMALL["TABLES"].index(table))
        z = rng.normal(size=(n, 3))
        complete = pd.DataFrame({"a": 1000 + 100 * z[:, 0], "b": 0.01 * z[:, 1], "c": 5 + z[:, 2]})
        numerical = [*SIDES]
        if table == "segment":
            complete["flat"], numerical = 9.0, [*numerical, "flat"]
        elif table == "cmc":
            complete["u"] = np.where(z[:, 0] > 0.3, "p", np.where(z[:, 1] > 0, "q", "r"))
            complete["n"] = 1 + (z[:, 1] > 0.2) + (z[:, 2] > 0.4)
        frame, draw = complete.copy(), np.random.default_rng(50 + i)
        touched = [str(c) for c in complete if not (c == "a" and level.startswith("marf")) and not (c == "flat" and level.startswith("censor"))]
        for c in touched:
            order = draw.permutation(n)
            if level.startswith("censor"):
                order = np.argsort(complete[c].to_numpy() * (1 if SIDES[c] == "left" else -1))
            elif level.startswith("probit"):
                order = np.argsort(-complete[c].to_numpy() / (complete[c].std() or 1.0) + draw.normal(size=n))
            frame[c] = complete[c].mask(np.isin(np.arange(n), order[:round(n * int(level[-5:-3]) / 100)]))
        if level.startswith("censor"):
            manifest[variant] = {"columns": {c: {"side": s} for c, s in SIDES.items()}, "excluded": {"flat": "x"} if table == "segment" else {}}
        labels = pd.Series(np.arange(n) % 2, name="class")
        scaled = frame.assign(**{c: (frame[c] - frame[c].mean()) / (frame[c].std(ddof=0) or 1.0) for c in numerical})
        prepared = panel._prepared(scaled.join(labels), numerical, ["u", "n"] if table == "cmc" else [])
        tables[variant] = replace(prepared, raw_numerical=frame[numerical]), complete.join(labels)
    return tables, manifest


def _page_checks() -> None:
    """The page's calls are on impute_score, and each table beside is on its own score: B2 differs by score, by rate or mechanism, and under MAR."""
    with mock.patch.dict(globals(), SMALL):
        for study in TITLE:
            frame, opponents = _frame(study, {}), LEVEL if study == "e263" else FAMILIES["primary"] + FAMILIES["secondary"]
            names, ours = frame.index.get_level_values("variant"), frame.index.get_level_values("method") == "b2"
            for i, score in enumerate(SCORES):
                frame[score] += ours * (0.1 * i + 0.05 * i * names.str.contains("_marf_") + 0.01 * names.str.contains("_20nan|_probit_"))
            if study == "e263":
                groups, text = [[f"{t}_marf_{rate}" for t in TABLES] for rate in RATES], report_e263(frame)
                wanted = [cost_table(frame, score, score == "impute_score") for score in SCORES]
            else:
                groups, text = [[f"{t}_{m}" for t in ORDERED] for m in MECHANISMS], report_e264(frame, {}, {})
                wanted = []
            for group in groups:
                wanted += [level_table(frame, group, LEVEL if study == "e263" else FAMILIES["primary"], "impute_score", True)]
                wanted += [level_table(frame, group, opponents, score, False) for score in BESIDE]
            assert len(set(wanted)) == len(wanted) and all(table in text for table in wanted), (study, [table in text for table in wanted])


def _delta(method: str, seed: int, fold: int) -> float:
    return 0.1 + 0.05 * METHODS.index(method) + float(WAVE[fold - 1]) + (seed - 7002) * 1e-3


def _log(root: Path, directory: str, name: str, word: str) -> None:
    (root / directory).mkdir(parents=True, exist_ok=True)
    with (root / directory / "progress.log").open("a") as log:
        log.write(f"2026-12-24 10:00:00 -0300 {word} {name}\n")


def _arm(variant: str) -> str:
    return NEW if variant in REUSED else MCAR_B2 if level_of(variant) == MCAR else B2


def _fabricate(root: Path, tables: Tables, processes: int) -> dict[tuple[str, str, int, int], dict[str, float]]:
    """Every file of both studies: each numerical fill is the truth moved by ``_delta`` complete-table standard deviations toward
    the observed side. Returns the bias, and on all-numerical tables the scores, worked out here without the reader's functions."""
    items = [Item(v, s, 0) for study in TITLE for v in (*variants_of(study), *mcar_of(study)) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        parts = list(pool.map(_fabricate_item, [root] * len(items), items, [tables[i.variant] for i in items]))
    for item in items:
        for source in (source_of(s, item.variant) for s in sources_of(item.variant)):
            _log(root, source.log, f"{source.prefix}:{item.name} (slurm 1 medusa4)", "done")
        _log(root, _arm(item.variant), f"{item.name} config=b2", "done")
    return {key: value for part in parts for key, value in part.items()}


def _fabricate_item(root: Path, item: Item, pair: tuple[PreparedDataset, pd.DataFrame]) -> dict[tuple[str, str, int, int], dict[str, float]]:
    expected: dict[tuple[str, str, int, int], dict[str, float]] = {}
    variant, seed, level = item.variant, item.seed, level_of(item.variant)
    prepared, complete = pair
    numerical, categorical = list(prepared.numerical_columns), list(prepared.categorical_columns)
    sign = {c: 1.0 if level.startswith("censor") and SIDES.get(c) == "left" else -1.0 for c in numerical}
    run = root / _arm(variant) / item.name / "results" / variant / "20261224_000000"
    (run / "metrics").mkdir(parents=True)
    (run / "imputation").mkdir()
    (run / "metrics" / "cv_summary.json").write_text("{}")
    names = sources_of(variant)
    methods = ["b2", *(m for s in dict.fromkeys(("classics", *names)) for m in SOURCES[s].methods if m != "mean_mode")]
    raw, columns, lines = [], [], {s: list[dict[str, Any]]() for s in names}
    for k, split in enumerate(build_folds(prepared.frame, "class", 5, seed), start=1):
        train, test = np.asarray(split.train_indices), np.asarray(split.test_indices)
        assert prepared.raw_numerical is not None
        shown, whole = prepared.raw_numerical.join(prepared.frame[categorical]).iloc[train], complete.drop(columns=["class"])
        mean, unit = shown[numerical].mean(), whole[numerical].iloc[train].std(ddof=0)
        sd = shown[numerical].std(ddof=0).where(lambda x: x > 0, 1.0)
        where = np.argwhere(prepared.frame.drop(columns=["class"]).iloc[test].isna().to_numpy())
        column = whole.columns[where[:, 1]]
        kind = np.where(column.isin(numerical), NUMERICAL, "categorical")
        truth = [whole.iloc[test[r], c] for r, c in where]
        actual = np.array([float(np.float32((x - mean[c]) / sd[c])) if c in numerical else f"{x}.0" if c == "n" else str(x) for x, c in zip(truth, column)], dtype=object)
        cells = pd.DataFrame({"row": where[:, 0], "column": column, "kind": kind, "actual": actual})
        naive: dict[str, float | str] = {**dict.fromkeys(numerical, 0.0), **{c: str(shown[c].mode()[0]) for c in categorical}}
        fills = {m: np.array([a + _delta(m, seed, k) * sign[c] * unit[c] / sd[c] if c in numerical else (naive[c] if (r + METHODS.index(m)) % 3 else a)
                              for a, c, r in zip(actual, column, where[:, 0])], dtype=object) for m in methods}
        fills["mean_mode"] = np.array([naive[c] for c in column], dtype=object)
        if level.startswith("censor"):  # the lowest or highest value the training rows show
            fills["lod"] = np.array([((shown[c].min() if sign[c] > 0 else shown[c].max()) - mean[c]) / sd[c] for c in column], dtype=object)
        scores = {m: score_cells(cells.assign(imputed=f), naive) for m, f in fills.items()}
        for m in fills:
            hand: dict[str, float] = {}
            if m == "lod":
                pulled = [(f - a) * sign[c] * sd[c] / unit[c] for f, a, c in zip(fills[m], actual, column)]
                hand["bias"] = float(pd.Series(pulled).groupby(np.asarray(column)).mean().mean())
            elif not level.startswith("marf") and m != "mean_mode":
                hand["bias"] = _delta(m, seed, k)
            if not categorical:
                off, base = (fills[m] - actual).astype(float), actual.astype(float)
                hand |= {"impute_score": float(np.sqrt(np.mean(off**2) / np.mean(base**2))), "mae_num_z": float(np.abs(off).mean())}
                if m != "mean_mode":  # a constant shift's Wasserstein distance is its size
                    per = pd.DataFrame({"column": column, "off": np.abs(off), "base": np.abs(base)}).groupby("column").mean()
                    hand["dist_score"] = float(per["off"].mean() / per["base"].mean())
            expected[variant, m, seed, k] = hand if level != MCAR else {"impute_score": hand["impute_score"]}
        cells.assign(population="induced", imputed=fills["b2"]).sample(frac=1.0, random_state=k).to_csv(run / "imputation" / f"imputation_fold_{k}_cells.csv", index=False)
        raw.append({"fold": k, **{f"impute/induced/{x}": y for x, y in scores["b2"].metrics.items()},
                    **{f"{STEM}/{m}/{x}": y for m in CLASSICS for x, y in scores[m].metrics.items()}})
        per_column = scores["mean_mode"].per_column
        per_column = per_column[per_column["metric"].isin(["mae_num_z", "acc_cat"])]
        columns.append(per_column.assign(fold=k, population="induced", metric="baseline/mean_mode/" + per_column["metric"]))
        for s in names:
            source = source_of(s, variant)
            held = [m for m in source.methods if m != "mean_mode"]
            lines[s].append({"variant": variant, "seed": seed, "fold": k, **{f"{STEM}/{f}": x for f, x in source.flags.items()},
                             **{f"{STEM}/{m}/{x}": y for m in ("mean_mode", *held) for x, y in scores[m].metrics.items()}})
            (root / source.directory / "fills").mkdir(parents=True, exist_ok=True)
            cells.assign(fold=k, **{m: fills[m] for m in held}).to_csv(root / source.directory / "fills" / f"{item.name}_fold{k}.csv", index=False)
            if s in EXTERNAL:
                work = fold_directory(root / f"e263-{s}" / "work", variant, seed, k)
                work.mkdir(parents=True)
                (work / "result.json").write_text(json.dumps({"status": "ok", "imputer": s, "contract": CONTRACT, "loss_alpha": LOSS_ALPHA}))
    pd.DataFrame(raw).to_csv(raw_path(run), index=False)
    pd.concat(columns)[["fold", "population", "column", "metric", "value"]].to_csv(run / "metrics" / "per_column_imputation.csv", index=False)
    external = {s: root / SOURCES[s].directory / "fills" for s in EXTERNAL if s in names}
    again = {(r.method, r.fold): r for r in panel.item_unit(panel.Task(item, run, external, prepared)).rows} if external else {}
    for s, rows in lines.items():
        source = source_of(s, variant)
        for row in rows if s in EXTERNAL else ():
            one = again[s, row["fold"]]
            row |= {f"{STEM}/{s}/dist_score": one.dist_score, f"{STEM}/{s}/sw_score": one.sw_score, f"{STEM}/{s}/impute_seconds": 1.0, f"{STEM}/{s}/peak_rss_mb": 1.0}
        pd.DataFrame(rows).to_csv(root / source.directory / f"{item.name}.csv", index=False)
    return expected


def _study_checks(processes: int) -> None:
    with mock.patch.dict(globals(), SMALL), tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tables, manifest = _fake_tables()
        for study in TITLE:
            text, code = read(study, root, manifest, "# empty", processes, tables)
            assert code == 3 and "NOT READ" in text and "0 / 9" * (study == "e263") in text and "## 1." not in text, text
        expected = _fabricate(root, tables, processes)
        seen, results = {}, {}
        for study, items in (("e263", 36), ("e264", 18)):
            covered = coverage(study, root, manifest, tables)
            assert not covered.missing and not covered.failed and len(covered.tasks) == items, covered.text
            results[study] = run_tasks(covered.tasks, processes)
            text, code = assemble(study, results[study], manifest, covered.text, "# selftest")
            assert code == 0 and "None is beyond rel 1e-6" in text and "Fewer than 15 fold pairs:\n\nnone." in text and "—" not in text, text[:3000]
            frame, seen[study] = indexed([row for r in results[study] for row in r.rows]), text
            for key in frame.index:
                for score, by_hand in expected[key].items():
                    assert np.isclose(frame.loc[key, score], by_hand, rtol=1e-6, atol=1e-6), (key, score, frame.loc[key, score], by_hand)
            assert set(frame.index) == {key for key in expected if key[0] in (*variants_of(study), *mcar_of(study))}
            assert np.isfinite(frame.loc[variants_of(study), ["impute_score", "dist_score", "sw_score", "mae_num_z"]].to_numpy()).all() and frame["bias"].isna().all() == (study == "e263")
        # Sign: positive is a pull to the observed side under both mechanisms, whatever the column's side; the page shows it, without the constant column.
        ours = float(np.mean([_delta("b2", s, k) for s in SEEDS for k in FOLDS]))
        for mechanism in MECHANISMS:
            row = _row(seen["e264"], "## 2.", f"### `{mechanism}`", "B2")
            assert all(x.startswith(f"{ours:+.3f}") for x in row[1:]), row
        assert "- segment_probit_60nan: flat constant in the training rows" in seen["e264"] and "- segment_censor_60nan: flat left complete" in seen["e264"]
        # LOD and the cost against MCAR on the page, against the numbers worked out by hand; LOD pulls to the observed side and is in no other table.
        def mean_of(variant: str, method: str, score: str) -> float:
            return float(np.mean([expected[variant, method, s, k][score] for s in SEEDS for k in FOLDS]))
        for score in ("impute_score", "dist_score", "mae_num_z"):
            mine, theirs = (mean_of("segment_censor_60nan", m, score) for m in ("b2", "lod"))
            row = _row(seen["e264"], "## 5.", f"### `{score}`, B2 against LOD", "segment | LOD (told the side)")
            assert row[2:7] == ["15", f"{mine:.4f}", f"{theirs:.4f}", f"{mine / theirs - 1:+.1%}", f"{mine - theirs:+.4f}"], row
        pulled, row = [mean_of(f"{t}_censor_60nan", "lod", "bias") for t in ORDERED], _row(seen["e264"], "## 2.", "### `censor_60nan`", "LOD (told the side)")
        assert min(pulled) > 0 and [x[:6] for x in row[1:3]] == [f"{x:+.3f}" for x in pulled], (row, pulled)
        assert sum("LOD" in x for x in seen["e264"].split("## 5.")[0].splitlines()) == 1 and "LOD" not in seen["e263"]
        for m in MECHANISMS:
            on, off = (mean_of(v, "b2", "impute_score") - mean_of(v, "tabpfn", "impute_score") for v in (f"segment_{m}", f"segment_{MCAR}"))
            row = _row(seen["e264"], "### Per table, against MCAR", f"TabPFN v2 | `{m}` | segment")
            assert row[3:7] == ["15", f"{on:+.4f}", f"{off:+.4f}", f"{on - off:+.4f}"], row
        # The page's level and cost against the numbers worked out by hand on segment.
        hand = pd.DataFrame.from_dict(expected, orient="index").rename_axis(["variant", "method", "seed", "fold"]).sort_index()
        both = {f: sides_of(hand, f"segment_{f}_60nan", "strong", "impute_score") for f in ("marf", "marfctl")}
        moved = both["marf"]["diff"].mean() - both["marfctl"]["diff"].mean()
        assert _row(seen["e263"], "### Per table", "`strong` | 60nan | segment")[6] == f"{moved:+.4f}", seen["e263"]
        theirs, mine = (float(value(hand, "segment_marf_20nan", m, "impute_score").mean()) for m in ("macode", "b2"))
        assert _row(seen["e263"], "## 3.", "### MAR at 20nan", "segment | MaCoDE")[3:6] == [f"{mine:.4f}", f"{theirs:.4f}", f"{mine / theirs - 1:+.1%}"]
        _gate_checks(root, manifest, tables, results["e263"], processes)


def _gate_checks(root: Path, manifest: Mapping[str, Any], tables: Tables, results: list[Result], processes: int) -> None:
    covered = {study: coverage(study, root, manifest, tables) for study in TITLE}
    task = next(t for t in covered["e263"].tasks if t.item.name == "segment_marf_60nan_s7002")
    censored = next(t for t in covered["e264"].tasks if t.item.name == "texture_censor_60nan_s7002")
    mcar = next(t for t in covered["e264"].tasks if t.item.name == f"texture_{MCAR}_s7002")
    name = task.item.name

    def stopped(study: str, needle: str) -> None:
        variant = (task if study == "e263" else censored).item.variant  # its three items, for speed
        with mock.patch.dict(globals(), variants_of=lambda study: [variant]):
            text, code = read(study, root, manifest, "#", 1, tables)
        assert code == 3 and needle in text and "Incomplete: 1 missing" in text and "## 1." not in text and "0." not in text, (needle, text)

    # Missing: any file of any source, a CSV short of a fold, a B2 ledger, an item started again; the read stops on it.
    paths = [(study, path, needle) for study, t in (("e263", task), ("e264", censored)) for s, (csv, _) in t.files.items()
             for path, needle in ((csv, f"{s} {t.item.name}"), (csv.parent / "fills" / f"{t.item.name}_fold4.csv", f"{s} {t.item.name}"))]
    paths += [("e263", task.run / "imputation" / "imputation_fold_3_cells.csv", f"nine live baselines {name}")]
    paths += [("e264", mcar.files["tabpfn"][0], f"tabpfn {mcar.item.name}"), ("e264", raw_path(mcar.run), f"nine live baselines {mcar.item.name}")]
    assert task.files["classics"][0].parent.name == "e263-classics" and censored.files["classics"][0].parent.name == "e261-classics"
    assert {p.parent.parent.name for s, (p, _) in censored.files.items() if s in EXTERNAL} == {"e263-hyperimpute", "e263-gain"} and "remasker" not in censored.files
    for study, path, needle in paths:
        aside = path.rename(root / "aside")
        stopped(study, needle)
        aside.rename(path)
    csv = task.files["macode"][0]
    kept = csv.read_bytes()
    pd.read_csv(csv).query("fold != 5").to_csv(csv, index=False)
    stopped("e263", f"macode {name}")
    csv.write_bytes(kept)
    for log, item in (("e263-macode", f"macode_run:{name}"), (B2, name), ("e263-cpu", f"gain:{name}")):
        _log(root, log, item, "start")
        stopped("e263", name)
        _log(root, log, item, "done")
    # The medusa1 copy of a reused cell stands in only for one the cluster never finished.
    cell, spare = root / NEW / censored.item.name, root / SPARE / censored.item.name
    shutil.copytree(cell, spare)
    for status, arm in (("done", NEW), ("start", SPARE)):
        _log(root, NEW, censored.item.name, status)
        assert next(t for t in coverage("e264", root, manifest, tables).tasks if t.item == censored.item).run.is_relative_to(root / arm)
    _log(root, NEW, censored.item.name, "done")
    # Block 1's own cells likewise: the cluster's copy whenever it finished, medusa1's only where that one is done.
    cell, spare = root / B2 / name, root / B2_SPARE / name
    shutil.copytree(cell, spare)
    for cluster, local, arm in (("done", "done", B2), ("start", "done", B2_SPARE), ("FAILED", "done", B2_SPARE)):
        _log(root, B2, name, cluster)
        _log(root, B2_SPARE, name, local)
        assert next(t for t in coverage("e263", root, manifest, tables).tasks if t.item == task.item).run.is_relative_to(root / arm)
    _log(root, B2, name, "start")
    _log(root, B2_SPARE, name, "start")
    stopped("e263", name)
    _log(root, B2, name, "done")

    # FAILED: reported, out of both sides, and the read goes on. A whole item, one fold of an external one, and B2 itself.
    failures = [("e263-macode", f"macode_run:{name}"), ("e263-tabpfn", "tabpfn_cell:cmc_marfctl_20nan_s7001"), ("e263-cpu", "classics:cmc_marf_20nan_s7003"),
                (B2, "texture_marf_20nan_s7001"), ("e263-cpu", f"gain:{name}")]
    csv.unlink()
    work = fold_directory(root / "e263-gain" / "work", task.item.variant, task.item.seed, 2) / "result.json"
    work.write_text(json.dumps({"status": "failed", "error": "x"}))
    gain = task.files["gain"][0]
    whole = gain.read_bytes()
    for log, item in failures:
        _log(root, log, item, "FAILED")
    stopped("e263", f"gain {name} (not scored: the CSV holds folds")  # its CSV still has the failed fold
    pd.read_csv(gain).query("fold != 2").to_csv(gain, index=False)
    text, code = read("e263", root, manifest, "#", processes, tables)
    assert code == 0 and "**5 FAILED**" in text and f"- gain {name} (folds 2)" in text and f"- macode {name}\n" in text, text[:3000]
    short = text.split("Fewer than 15 fold pairs:")[1].split("## 1.")[0]
    for needle in ("segment_marf_60nan, MaCoDE, `impute_score`: 10 of 15", "segment_marf_60nan, GAIN (inductive), `impute_score`: 14 of 15", "cmc_marfctl_20nan, `strong`, `impute_score`: 10 of 15",
                   "cmc_marf_20nan, `bar`, `dist_score` (as `sw_score` and MAE): 10 of 15", "texture_marf_20nan, TabPFN v2, `impute_score`: 10 of 15"):
        assert f"- {needle}" in short, (needle, short)
    assert "cmc_marf_20nan, `bar`, `impute_score`" not in short and "segment_marf_20nan" not in short, short  # the run's own classics stand
    assert _row(text, "### Per table", "`strong` | 20nan | cmc")[3] == "10" and _row(text, "### Per table", "`strong` | 20nan | texture")[3] == "10"
    gain.write_bytes(whole)
    csv.write_bytes(kept)
    work.write_text(json.dumps({"status": "ok", "imputer": "gain", "contract": CONTRACT, "loss_alpha": LOSS_ALPHA}))
    for log, item in failures:
        _log(root, log, item, "done")
    assert not coverage("e263", root, manifest, tables).failed

    # A check that fails prints no score.
    def fails(one: Task, path: Path, change: Callable[[pd.DataFrame], pd.DataFrame], needle: str) -> None:
        kept = path.read_bytes()
        change(pd.read_csv(path)).to_csv(path, index=False)
        result = item_unit(one)
        path.write_bytes(kept)
        assert result.problems and all(needle in p for p in result.problems), (needle, result.problems)
        text, code = assemble("e264", [result], manifest, "", "#")
        assert code == 1 and "NOT READ" in text and "## 1." not in text, text

    def lift(column: str, by: float) -> Callable[[pd.DataFrame], pd.DataFrame]:
        return lambda f: f.assign(**{column: np.where(np.arange(len(f)) == 1, f[column] + by, f[column])})

    mixed = next(t for t in covered["e263"].tasks if t.item.name == "cmc_marf_60nan_s7001")
    for s in task.files:
        fails(task, task.files[s][0], lift(f"{STEM}/mean_mode/mae_num_z", 1e-4), "its mean/mode is not the B2 run's (B2 seed 7002 fold 2 mean_mode/mae_num_z)")
        fails(task, task.files[s][0].parent / "fills" / f"{name}_fold2.csv", lambda f: f.iloc[1:], "fold 2: ")
        if s != "tabpfn":
            fails(task, task.files[s][0], lift(f"{STEM}/{next(iter(SOURCES[s].flags))}", 1.0), "is not 1")
    fails(mixed, mixed.files["tabpfn"][0], lift(f"{STEM}/mean_mode/acc_cat", 1e-4), "mean_mode/acc_cat")
    fails(task, task.files["remasker"][0], lambda f: f.assign(**{f"{STEM}/remasker/remask_paper": 0.0}), "remask_paper is not 1")
    fails(task, task.files["gain"][0], lambda f: f.assign(**{f"{STEM}/gain/transductive": 1.0}), "transductive is not 0")
    fails(task, task.files["tabpfn"][0], lambda f: f.assign(variant="segment_marf_20nan"), "another item's rows")
    raw, ledger = raw_path(task.run), task.run / "imputation" / "imputation_fold_3_cells.csv"
    fails(task, raw, lift(f"{STEM}/ice/impute_score", 0.01), "fold 2: ICE's fills do not rescore")
    fails(task, raw, lift("impute/induced/impute_score", 0.01), "fold 2: B2's fills do not rescore")
    for s in ("tabpfn", "macode", "remasker", *EXTERNAL):
        for by in (0.01, float("nan")):
            fails(task, task.files[s][0], lift(f"{STEM}/{s}/impute_score", by), f"fold 2: {LABEL[s]}'s fills do not rescore")
    fails(mcar, mcar.files["tabpfn"][0], lift(f"{STEM}/mean_mode/mae_num_z", 1e-4), "its mean/mode is not the B2 run's (B2 seed 7002 fold 2 mean_mode/mae_num_z)")
    fails(mcar, mcar.files["tabpfn"][0], lift(f"{STEM}/tabpfn/impute_score", float("nan")), "a recorded score of TabPFN v2 is not finite")
    fails(censored, censored.files["notmiwae"][0], lift(f"{STEM}/notmiwae_mean/impute_score", 0.01), "not-MIWAE's fills do not rescore")
    fails(task, task.files["gain"][0], lift(f"{STEM}/gain/sw_score", 1e-3), "do not give the CSV's sw_score again")
    fails(task, ledger, lambda f: f.iloc[1:], "fold 3: the ledger is not the gaps")
    fails(task, ledger, lift("actual", 1e-3), "is not the complete table's value")
    fails(mixed, mixed.run / "imputation" / "imputation_fold_3_cells.csv", lambda f: f.assign(actual=f["actual"].replace({"p": "q"})), "fold 3: u: a cell's actual")
    assert censored.sides is not None
    for sides, needle in (({**censored.sides, "a": "right"}, "not on the manifest's side"), ({"a": "left"}, "not the ones the mechanism touches")):
        stop = item_unit(replace(censored, sides=sides))  # LOD would fill the wrong end, or leave a column without a value
        assert needle in stop.problems[0] and not stop.rows
    # A small drift of a refitted classic is listed, and the B2 run's score is the one read; the refit's own CSV score never is.
    kept = raw.read_bytes()
    lift(f"{STEM}/ice/impute_score", 1e-4)(pd.read_csv(raw)).to_csv(raw, index=False)
    result = item_unit(task)
    raw.write_bytes(kept)
    was, now = (next(float(str(row["impute_score"])) for row in r.rows if (row["method"], row["fold"]) == ("ice", 2)) for r in (item_unit(task), result))
    assert not result.problems and [(m, n) for m, n, _ in result.flagged] == [("ice", name)] and np.isclose(now - was, 1e-4)
    # The two variants of a MAR pair must share their rows.
    split = next(r.split.split for r in results if r.split.item == task.item)
    rows, tests, spread = split[4]
    split[4] = rows, np.roll(tests, 1), spread
    text, code = assemble("e263", results, manifest, "", "#")
    split[4] = rows, tests, spread
    assert code == 1 and "segment_marf_60nan and segment_marfctl_60nan, s7002 fold 4: the training rows" in text and "## 1." not in text, text


def selftest(processes: int = 4) -> None:
    _rule_checks()
    _page_checks()
    _study_checks(processes)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("coverage", "read", "selftest"))
    parser.add_argument("study", nargs="?", choices=tuple(TITLE), help="coverage without one counts both")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the explore directory (B2 arms, records, fills)")
    args = parser.parse_args(argv)
    if args.mode == "selftest":
        selftest()
        print("selftest ok")
        return
    manifest = json.loads(MANIFEST.read_text())["variants"]
    if args.mode == "coverage":
        covered = {study: coverage(study, args.root, manifest) for study in ([args.study] if args.study else TITLE)}
        print("\n\n".join(f"## {TITLE[study]}\n\n{one.text}" for study, one in covered.items()))
        sys.exit(3 if any(one.missing for one in covered.values()) else 0)
    if args.study is None:
        parser.error("read e263 or read e264")
    head, refused = panel.provenance(sys.argv if argv is None else ["e263_read.py", *argv])
    if not refused and subprocess.run(["git", "status", "--porcelain", "--", __file__, str(MANIFEST)], cwd=REPO, capture_output=True, text=True, check=True).stdout:
        refused = "this reader or the manifest is not committed"  # the panel's check does not see a new, untracked file
    if refused:
        sys.exit(f"read refused: {refused.replace('ticket 120', 'ticket 132')}")
    text, code = read(args.study, args.root, manifest, f"# {TITLE[args.study]} (ticket 132)\n\n{head.split(chr(10) * 2, 1)[1]}", panel.PROCESSES)
    print(text, end="")
    sys.exit(code)


if __name__ == "__main__":
    main()
