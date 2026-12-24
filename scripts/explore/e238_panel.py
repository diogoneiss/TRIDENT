"""E238's metrics panel (ticket imputation-protocol/120, "Addendum 2026-12-20 GMT-3: the metrics panel"): B2 against the
13 baselines on six fidelity measures, descriptive, no call, no Holm.

    uv run --python 3.11 python -B scripts/explore/e238_panel.py coverage [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e238_panel.py read [--root DIR] > docs/reports/e238-metrics-panel.md
    uv run --python 3.11 python -B scripts/explore/e238_panel.py --selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set (the MIMIC tables). ``coverage`` counts files and folds
only (no score is read) and exits 3 while an item is missing. ``read`` refuses (coverage printed, exit 3) while any
item is missing, and refuses to run while this file or the tracked code under ``scripts/`` and ``src/`` differs from the
commit (the read-once rule: the reader is committed before its first real read); a fold whose rebuild does not
reproduce its run, or whose run has no mean/mode per-column row for one of its columns, prints no score either (exit 1).

B2's fills are its runs' fold ledgers (``e237-b1-b2``, ``e236-b2-b2``, ``e237-b3-b2``, ``e236-b4-b2``) on ``induced``,
``masked`` for the MIMIC natural variants. Per (variant, seed) the five folds are rebuilt as a run built them
(``prepare_dataset``, ``build_folds`` with the seed, ``fold_scaled``) and checked against the ledger (induced cells are
the test fold's NaNs; masked cells are observed there with the ledger's ``actual``; the mean/mode's RMSE and accuracy
equal the run's). Each method's fills (one directory per item: the E238 fills where they exist, else
``e238-panel/<method>/fills``) are gated: check 1, the cells (row, column, kind) are the ledger's with equal ``actual``
(rel 1e-9; categories as strings); check 2, the rescored ``impute_score`` against the frozen record (rel 1e-6 ok,
absolute 0.005 flagged, beyond excluded). A check-1 failure, a drift beyond 0.005 or a non-finite score on any fold
drops that (method, variant, seed) from ``dist_score`` and SW only; its four recorded measures stay.

``impute_score``, RMSE, MAE and macro-F1 come from the frozen records only (B2 and the classics: the B2 run's
``raw_fold_metrics.csv``; the rivals: their E236/E238 offline CSVs). ``dist_score`` is ``report.cells_dist_score`` with
the B2 run's per-column mean/mode distances. SW: the test rows holding a scored cell, built with the fills and with the
truth (other cells as observed, real gaps 0 / an all-zero block on both sides); numbers in the fold's standardized
space; each categorical column one-hot over the training fold's categories plus one ``unseen`` slot, divided by sqrt 2;
2048 directions from ``default_rng([seed, fold])`` (``sliced_run.directions``), the same for every method of the fold;
``sw_score`` = SW / SW(mean/mode). E182's shuffled-truth control is printed beside.

Summary per block and group, per method and measure: the median over variants of the per-variant mean, over its paired
folds, of the fold's relative gap (B2 - method) / method (the addendum's wording; ``fold_gaps``; NaN for the variant when a
method fold is 0, listed), and the better / none / worse tally of the per-variant Nadeau-Bengio 95% interval
(``e236_read.compare``); Block 1 adds a two-sided Wilcoxon over tables of the per-table mean gap,
unadjusted, n beside. ``PANEL_PROCESSES`` (default 4) worker processes, one BLAS thread each.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Callable, Iterable, Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from zoneinfo import ZoneInfo  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import KEYS, read_fills  # noqa: E402
from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.experiments.sliced_run import directions, sliced  # noqa: E402
from scripts.explore.e236_read import (  # noqa: E402
    BLOCKS,
    DASH,
    SEEDS,
    Pair,
    _num,
    _p,
    _pct,
    _tally,
    across,
    compare,
    grid,
    level_of,
    numerical_only,
)
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, cells_dist_score, finished_runs, markdown, per_column_table  # noqa: E402
from src.embedder import as_category_strings  # noqa: E402
from src.training.data import build_folds, fold_scaled, prepare_dataset  # noqa: E402
from src.training.imputation_metrics import CATEGORICAL, NUMERICAL, _ratio, mean_mode_baselines, score_cells  # noqa: E402
from src.training.types import DatasetSpec, PreparedDataset  # noqa: E402

CLASSICS = ("mean_mode", "knn5", "knn10", "hgb", "lgbm", "missforest", "ice", "softimpute", "condexp")
RIVALS = ("remasker", "macode", "notmiwae_mean", "notmiwae_draws", "tabpfn", "tabpfn_pm")
METHODS = (*CLASSICS, *RIVALS)
LABEL = {"b2": "B2", "mean_mode": "mean/mode", "knn5": "kNN-5", "knn10": "kNN-10", "hgb": "HGB", "lgbm": "LightGBM",
         "missforest": "missForest", "ice": "ICE", "softimpute": "SoftImpute", "condexp": "condexp",
         "remasker": "ReMasker", "macode": "MaCoDE", "notmiwae_mean": "not-MIWAE", "notmiwae_draws": "not-MIWAE draws (beside)",
         "tabpfn": "TabPFN v2", "tabpfn_pm": "TabPFN v2 PM", "shuffled": "control: shuffled truth",
         "impute_score": "impute_score", "rmse_num_z": "RMSE (z)", "mae_num_z": "MAE (z)", "macro_f1_cat": "macro-F1",
         "dist_score": "dist_score", "sw_score": "sw_score"}
RECORDED = ("impute_score", "rmse_num_z", "mae_num_z", "macro_f1_cat")
MEASURES = (*RECORDED, "dist_score", "sw_score")
FOLDS = (1, 2, 3, 4, 5)
REL, ABS, IDENTITY = 1e-6, 0.005, 1e-9  # check 2's ok and flag bounds; check 1's tolerance on numbers
CHUNK = 256  # directions projected at a time: an n x 256 block, never n x 2048
PROCESSES = int(os.environ.get("PANEL_PROCESSES", "4"))
Layout = Mapping[int, Sequence[str]]
FloatArray = NDArray[np.float64]
ObjectArray = NDArray[np.object_]


@dataclass(frozen=True)
class Item:
    variant: str
    seed: int
    block: int

    @property
    def name(self) -> str:
        return f"{self.variant}_s{self.seed}"


def layout_of() -> dict[int, list[str]]:
    return {block: grid(block, BLOCKS[block]) for block in (1, 2, 3, 4)}


def items_of(layout: Layout) -> list[Item]:
    return [Item(v, s, block) for block, variants in layout.items() for v in variants for s in SEEDS]


def population(variant: str) -> str:
    return "masked" if level_of(variant) == "natural" else "induced"


def applies(method: str, item: Item) -> bool:
    """The addendum's designed coverage; every other (method, variant) is absent by design."""
    level = level_of(item.variant)
    if method == "remasker":
        return item.block <= 3 and numerical_only(table_of(item.variant))
    if method.startswith("notmiwae"):
        return level == "probit_60nan"
    if method == "tabpfn_pm":
        return level == "natural"
    return True


def stem(method: str, item: Item) -> str:
    return item.name + ("_ctx20" if method == "tabpfn_pm" else "")


def column(method: str) -> str:
    """The method's name in its record keys and fills (the PM arm logs as ``tabpfn``)."""
    return "tabpfn" if method == "tabpfn_pm" else method


def record_path(method: str, item: Item, root: Path) -> Path:
    """Where a method's recorded measures are: the B2 run for B2 and the classics (raw_fold_metrics.csv, not returned
    here), else the frozen offline CSV the addendum names."""
    e236, e238 = root / "e236-offline", root / "e238-offline"
    if method == "remasker":
        directory = (e236 / "remasker" if item.block == 1 else root / "e238-slurm-letter" / "remasker"
                     if table_of(item.variant) == "letter" else e238 / "remasker")
    else:
        directory = {"tabpfn": e236 / "tabpfn", "tabpfn_pm": e236 / "tabpfn", "macode": e238 / "macode",
                     "notmiwae_mean": e238 / "notmiwae", "notmiwae_draws": e238 / "notmiwae"}[method]
    return directory / f"{stem(method, item)}.csv"


def fills_candidates(method: str, item: Item, root: Path) -> list[Path]:
    """E238's fills first, then the panel's export; one directory per item, never folds of two."""
    e238, panel = root / "e238-offline", root / "e238-panel"
    if method in CLASSICS:
        return [panel / "classics" / "fills"]
    if method == "remasker":
        if item.block == 1:
            return [e238 / "remasker-b1" / "fills", panel / "remasker-b1" / "fills"]
        return [record_path(method, item, root).parent / "fills"]
    if method.startswith("notmiwae"):
        return [e238 / "notmiwae" / "fills"]
    if method == "tabpfn_pm":
        return [panel / "tabpfn" / "fills"]
    return [e238 / method / "fills", panel / method / "fills"]


def fills_dir(method: str, item: Item, root: Path) -> Path | None:
    for directory in fills_candidates(method, item, root):
        if all((directory / f"{stem(method, item)}_fold{k}.csv").exists() for k in FOLDS):
            return directory
    return None


def fill_methods(item: Item) -> list[str]:
    """The methods whose fills are read from files (mean/mode's are the training fold's mean and mode)."""
    return [m for m in METHODS if m != "mean_mode" and applies(m, item)]


def _folds_complete(path: Path, key: str) -> bool:
    """A CSV holding folds 1-5 and the key; reads the fold column and the header only, never a score."""
    if not path.exists():
        return False
    header = pd.read_csv(path, nrows=0).columns
    return key in header and sorted(pd.read_csv(path, usecols=["fold"])["fold"].astype(int)) == list(FOLDS)


def b2_complete(run: Path | None, item: Item) -> bool:
    if run is None:
        return False
    pop = population(item.variant)
    return (_folds_complete(run / "metrics" / "raw_fold_metrics.csv", f"impute/{pop}/impute_score")
            and (run / "metrics" / "per_column_imputation.csv").exists()
            and all((run / "imputation" / f"imputation_fold_{k}_cells.csv").exists() for k in FOLDS))


def coverage(root: Path, layout: Layout) -> tuple[str, bool]:
    """Per block and method, items expected and found for records and fills: counts only, no score."""
    rows, missing = [], []
    for block, variants in layout.items():
        runs = finished_runs(root, B2_ARMS[block])
        items = [Item(v, s, block) for v in variants for s in SEEDS]
        absent = [i.name for i in items if not b2_complete(runs.get((i.variant, i.seed)), i)]
        rows.append([str(block), f"B2 (`{B2_ARMS[block]}`, ledgers)", f"{len(items) - len(absent)} / {len(items)}", DASH])
        missing += [f"B2 {name}" for name in absent]
        for method in METHODS:
            wanted = [i for i in items if applies(method, i)]
            if not wanted:
                continue
            pop = {i: population(i.variant) for i in wanted}
            if method in CLASSICS:
                no_record = [i for i in wanted if i.name in absent or not _folds_complete(
                    runs[(i.variant, i.seed)] / "metrics" / "raw_fold_metrics.csv", f"impute/{pop[i]}/baseline/{method}/impute_score")]
            else:
                no_record = [i for i in wanted if not _folds_complete(
                    record_path(method, i, root), f"impute/{pop[i]}/baseline/{column(method)}/impute_score")]
            no_fills = [] if method == "mean_mode" else [i for i in wanted if fills_dir(method, i, root) is None]
            rows.append([str(block), LABEL[method], f"{len(wanted) - len(no_record)} / {len(wanted)}",
                         "computed" if method == "mean_mode" else f"{len(wanted) - len(no_fills)} / {len(wanted)}"])
            missing += [f"{LABEL[method]} record {i.name}" for i in no_record]
            missing += [f"{LABEL[method]} fills {stem(method, i)}" for i in no_fills]
    text = markdown(["block", "method", "records (items found / expected)", "fills (items with 5 folds / expected)"], rows)
    if missing:
        text += (f"\n\n**Incomplete: {len(missing)} missing.** First of them: " + ", ".join(missing[:20])
                 + (", …" if len(missing) > 20 else "") + ".")
    return text, not missing


def read_ledger(run: Path, fold: int, pop: str) -> pd.DataFrame:
    """A fold ledger's cells of one population, as strings (a category spelt "NA" stays one), numbers back to floats."""
    table = pd.read_csv(run / "imputation" / f"imputation_fold_{fold}_cells.csv", dtype=str, keep_default_na=False)
    table = table[table["population"] == pop].reset_index(drop=True)
    numeric = (table["kind"] == NUMERICAL).to_numpy()
    for name in ("actual", "imputed"):
        values = table[name].to_numpy(dtype=object)
        values[numeric] = values[numeric].astype(float)
        table[name] = values
    return table.astype({"row": int})


def load(variant: str) -> PreparedDataset:
    """``prepare_dataset`` without its prints: the report is stdout."""
    with contextlib.redirect_stdout(io.StringIO()):
        return prepare_dataset(DatasetSpec.from_name(variant, None))


def aligned(cells: pd.DataFrame, table: pd.DataFrame, name: str) -> tuple[ObjectArray | None, str | None]:
    """Check 1: a fills file's column in the ledger's cell order, joined on (row, column), its cells exactly the
    ledger's with equal ``actual``; or None and why not."""
    if name not in table.columns:
        return None, f"no column {name}"
    try:
        merged = cells[["row", "column", "kind", "actual"]].merge(
            table[["row", "column", "kind", "actual", name]], on=["row", "column"], how="outer", suffixes=("", "_fill"),
            validate="one_to_one", indicator=True)
    except pd.errors.MergeError:
        return None, "a cell twice in the fills"
    if (merged["_merge"] != "both").any():
        return None, (f"cells differ: {int((merged['_merge'] == 'left_only').sum())} missing from the fills, "
                      f"{int((merged['_merge'] == 'right_only').sum())} extra")
    merged = cells[["row", "column"]].merge(merged, on=["row", "column"], how="left")
    numeric = (merged["kind"] == NUMERICAL).to_numpy()
    if not (merged["kind"] == merged["kind_fill"]).all():
        return None, "a cell's kind differs"
    a, b = merged["actual"].to_numpy(dtype=object), merged["actual_fill"].to_numpy(dtype=object)
    same = np.isclose(a[numeric].astype(float), b[numeric].astype(float), rtol=IDENTITY, atol=0.0).all() and bool(
        (a[~numeric].astype(str) == b[~numeric].astype(str)).all())
    if not same:
        return None, "actual differs from the ledger's"
    return merged[name].to_numpy(dtype=object), None


def gate(rescored: float, recorded: float) -> tuple[str, float]:
    """Check 2: ``ok`` within rel 1e-6, ``flagged`` within 0.005 absolute (E182's gate), else ``excluded``."""
    if not (np.isfinite(rescored) and np.isfinite(recorded)):
        return "excluded", float("nan")
    drift = abs(rescored - recorded)
    if drift <= REL * abs(recorded):
        return "ok", drift
    return ("flagged" if drift <= ABS else "excluded"), drift


def unstable_ice(method: str, variant: str, drift: float) -> bool:
    """ICE on ``splice``: its fit depends on the number of BLAS threads (2 against 1 changed 7,113 of 36,000 cells, 2026-12-24),
    so E263 to E265 list a refit's drift there, whatever its size, instead of stopping on it."""
    return method == "ice" and variant.startswith("splice_") and bool(np.isfinite(drift))


class Encoder:
    """The test rows holding a scored cell as SW sees them: the observed cells in the fold's standardized space, real
    gaps left in those rows at 0 (numbers) or an all-zero block (categories) on every version, each categorical column
    one-hot over the training fold's categories plus an ``unseen`` slot, divided by sqrt 2. Numbers first, then the
    categorical blocks, in feature order (``sliced_run``'s layout)."""

    def __init__(self, train: pd.DataFrame, test: pd.DataFrame, numerical: Sequence[str], cells: pd.DataFrame) -> None:
        local = cells["row"].to_numpy(dtype=int)
        position = np.asarray(test.columns.get_indexer(pd.Index(cells["column"])))
        is_number = np.array([c in set(numerical) for c in test.columns])
        self.rows = np.unique(local)
        self.at = np.searchsorted(self.rows, local)
        part = test.iloc[self.rows]
        gaps = part.isna().to_numpy()
        scored = np.zeros_like(gaps)
        scored[self.at, position] = True
        self.leftover = int((gaps & ~scored).sum())
        numbers, categories = np.flatnonzero(is_number), np.flatnonzero(~is_number)
        slot = np.zeros(len(test.columns), dtype=int)
        slot[numbers], slot[categories] = np.arange(len(numbers)), np.arange(len(categories))
        names = [str(c) for c in test.columns]
        self.numbers = np.nan_to_num(part[[names[j] for j in numbers]].to_numpy(dtype=float), nan=0.0)  # scored cells overwritten
        self.vocab = [sorted(set(as_category_strings(train[names[j]])[train[names[j]].notna().to_numpy()])) for j in categories]
        self.codes = np.zeros((len(self.rows), len(categories)), dtype=np.int64)
        for i, j in enumerate(categories):
            self.codes[:, i] = self._codes(i, as_category_strings(part[names[j]]))
        self.codes[gaps[:, categories]] = -1
        self.cell_number, self.cell_slot = is_number[position], slot[position]
        self.width = len(numbers) + sum(len(v) + 1 for v in self.vocab)

    def _codes(self, i: int, values: NDArray[np.str_] | ObjectArray) -> NDArray[np.int64]:
        codes = np.asarray(pd.Categorical(np.asarray(values, dtype=str), categories=self.vocab[i]).codes, dtype=np.int64)
        codes[codes < 0] = len(self.vocab[i])  # the unseen slot
        return codes

    def fill(self, values: ObjectArray) -> tuple[FloatArray, NDArray[np.int64]]:
        numbers, codes = self.numbers.copy(), self.codes.copy()
        here = self.cell_number
        numbers[self.at[here], self.cell_slot[here]] = values[here].astype(float)
        for i in range(len(self.vocab)):
            here = ~self.cell_number & (self.cell_slot == i)
            codes[self.at[here], i] = self._codes(i, values[here])
        return numbers, codes

    def unseen(self, values: ObjectArray) -> int:
        codes = self.fill(values)[1]
        return int(sum((codes[:, i] == len(names)).sum() for i, names in enumerate(self.vocab)))

    def encode(self, values: ObjectArray) -> FloatArray:
        numbers, codes = self.fill(values)
        blocks = [numbers]
        for i, names in enumerate(self.vocab):
            hot = np.zeros((len(codes), len(names) + 1))
            valid = codes[:, i] >= 0
            hot[np.flatnonzero(valid), codes[valid, i]] = 1.0 / np.sqrt(2.0)
            blocks.append(hot)
        return np.asarray(np.hstack(blocks), dtype=np.float64)


def sw_distances(versions: Mapping[str, FloatArray], truth: FloatArray, along: FloatArray) -> dict[str, float]:
    """``sliced_run.sliced`` of every version against the truth, the truth's sorted projections computed once per
    chunk of directions (equal chunks, so the mean of chunk means is the mean)."""
    total = dict.fromkeys(versions, 0.0)
    for start in range(0, len(along), CHUNK):
        block = along[start:start + CHUNK]
        reference = np.sort(truth @ block.T, axis=0)
        for name, rows in versions.items():
            total[name] += float(np.abs(np.sort(rows @ block.T, axis=0) - reference).sum())
    return {name: value / (truth.shape[0] * len(along)) for name, value in total.items()}


def shuffled_truth(cells: pd.DataFrame, position: NDArray[np.int64], seed: int, fold: int) -> ObjectArray:
    """E182's control: each column's truths permuted among its scored cells, rng [seed, fold, 1]."""
    shuffled = cells["actual"].to_numpy(dtype=object).copy()
    order = np.random.default_rng([seed, fold, 1])
    for where in (np.flatnonzero(position == c) for c in np.unique(position)):
        shuffled[where] = shuffled[order.permutation(where)]
    return shuffled


@dataclass(frozen=True)
class Task:
    item: Item
    run: Path
    fills: Mapping[str, Path]  # method -> its item's fills directory
    prepared: PreparedDataset | None = None  # the selftest's table; None: prepare_dataset


@dataclass(frozen=True)
class FoldRow:
    method: str
    fold: int
    check1: str | None
    rescored: float
    dist_score: float
    sw: float
    sw_score: float


@dataclass
class ItemResult:
    item: Item
    rows: list[FoldRow] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    shape: list[tuple[int, int, int]] = field(default_factory=list)  # per fold: SW rows, leftover gaps, unseen truths


def rebuild_problem(test: pd.DataFrame, cells: pd.DataFrame, pop: str, numerical: Sequence[str]) -> str | None:
    """The rebuilt test fold against the ledger: induced cells are its NaNs, masked cells observed with ``actual``."""
    position = np.asarray(test.columns.get_indexer(pd.Index(cells["column"])))
    if (position < 0).any():
        return "a ledger column the table does not have"
    local = cells["row"].to_numpy(dtype=int)
    if local.max(initial=-1) >= len(test):
        return "a ledger row beyond the test fold"
    gaps = test.isna().to_numpy()[local, position]
    if pop == "induced":
        return None if gaps.all() else f"{int((~gaps).sum())} induced cells observed in the rebuilt test fold"
    if gaps.any():
        return f"{int(gaps.sum())} masked cells are NaN in the rebuilt test fold"
    numeric = np.array([c in set(numerical) for c in cells["column"]])
    actual = cells["actual"].to_numpy(dtype=object)
    for name in cells.loc[~numeric, "column"].unique():
        here = (cells["column"] == name).to_numpy()
        if not (as_category_strings(test[name])[local[here]] == actual[here].astype(str)).all():
            return f"{name}: a masked cell's actual is not the observed category"
    observed = test.to_numpy(dtype=object)[local[numeric], position[numeric]].astype(float)
    if not np.isclose(observed, actual[numeric].astype(float), rtol=1e-6, atol=1e-6).all():  # actual went through float32
        return "a masked cell's actual is not the observed number"
    return None


def item_unit(task: Task) -> ItemResult:
    """One (variant, seed): every fold rebuilt and checked, every method's fills aligned, rescored, its
    ``dist_score`` and SW. Scalars only go back to the caller."""
    item, pop = task.item, population(task.item.variant)
    whole = task.prepared if task.prepared is not None else load(item.variant)
    numerical, categorical = list(whole.numerical_columns), list(whole.categorical_columns)
    raw = pd.read_csv(task.run / "metrics" / "raw_fold_metrics.csv").set_index("fold")
    per_column = per_column_table(task.run, pop)
    result = ItemResult(item)
    for k, split in enumerate(build_folds(whole.frame, whole.label_column, 5, item.seed), start=1):
        dataset = fold_scaled(whole, split)
        features = dataset.frame.drop(columns=[dataset.label_column])
        train = features.iloc[np.asarray(split.train_indices)].reset_index(drop=True)
        test = features.iloc[np.asarray(split.test_indices)].reset_index(drop=True)
        cells = read_ledger(task.run, k, pop)
        naive = mean_mode_baselines(train, numerical, categorical)
        fills: dict[str, ObjectArray] = {"b2": cells["imputed"].to_numpy(dtype=object),
                                         "mean_mode": cells["column"].map(naive).to_numpy(dtype=object)}
        problem = rebuild_problem(test, cells, pop, numerical)
        if problem is None:
            mine = score_cells(cells[KEYS].assign(imputed=fills["mean_mode"]), naive).metrics
            for metric in ("rmse_num_z", "acc_cat"):
                key = f"impute/{pop}/baseline/mean_mode/{metric}"
                logged = float(raw.loc[[k], key].to_numpy(dtype=float)[0]) if key in raw.columns else float("nan")
                if metric in mine and np.isfinite(logged) and not np.isclose(mine[metric], logged, rtol=1e-6, atol=0.0):
                    problem = f"mean/mode {metric} off the run's by {abs(mine[metric] - logged):.2e}"
        if problem is None and (per_column is None or cells_dist_score(cells[["column", "kind", "actual", "imputed"]], per_column, k) is None):
            problem = "no mean/mode per-column row for dist_score"
        if problem is not None or per_column is None:  # the second only narrows the type: it set a problem above
            result.problems.append(f"{item.name} fold {k}: {problem}")
            continue
        checks: dict[str, str] = {}
        tables: dict[Path, pd.DataFrame] = {}
        for method, directory in task.fills.items():
            path = directory / f"{stem(method, item)}_fold{k}.csv"
            if path not in tables:
                tables[path] = read_fills(path)
            values, why = aligned(cells, tables[path], column(method))
            if values is None:
                checks[method] = why or "?"
            else:
                fills[method] = values
        position = np.asarray(test.columns.get_indexer(pd.Index(cells["column"])), dtype=np.int64)
        encoder = Encoder(train, test, numerical, cells)
        truth = cells["actual"].to_numpy(dtype=object)
        versions = {name: encoder.encode(values) for name, values in
                    {**fills, "shuffled": shuffled_truth(cells, position, item.seed, k)}.items()}
        sw = sw_distances(versions, encoder.encode(truth), directions(item.seed, k, encoder.width))
        result.shape.append((len(encoder.rows), encoder.leftover, encoder.unseen(truth)))
        for name in [*fills, "shuffled"]:
            values = fills.get(name, truth)
            scored = cells[KEYS].assign(imputed=values)
            rescored = score_cells(scored, naive).metrics.get("impute_score", float("nan")) if name != "shuffled" else float("nan")
            dist = cells_dist_score(scored[["column", "kind", "actual", "imputed"]], per_column, k) if name != "shuffled" else None
            result.rows.append(FoldRow(name, k, None, float(rescored), float("nan") if dist is None else float(dist), sw[name],
                                       _ratio(sw[name], sw["mean_mode"])))
        result.rows += [FoldRow(method, k, why, float("nan"), float("nan"), float("nan"), float("nan")) for method, why in checks.items()]
    return result


def run_items(tasks: Sequence[Task], processes: int) -> list[ItemResult]:
    """Dearest first (by ledger size), one item per worker call."""
    def cost(task: Task) -> int:
        return -sum(p.stat().st_size for p in (task.run / "imputation").glob("imputation_fold_*_cells.csv"))
    ordered = sorted(tasks, key=cost)
    if processes <= 1:
        return [item_unit(task) for task in ordered]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        return list(pool.map(item_unit, ordered, chunksize=1))


def _frame(raw: pd.DataFrame, stem_key: str) -> pd.DataFrame:
    """Per fold, the four recorded measures under ``stem_key`` (NaN where not logged: one kind of column only)."""
    frame = raw.set_index(raw["fold"].astype(int))
    return pd.DataFrame({m: frame[f"{stem_key}/{m}"].astype(float) if f"{stem_key}/{m}" in frame.columns else np.nan
                         for m in RECORDED}, index=frame.index)


@dataclass(frozen=True)
class GateRow:
    method: str
    block: int
    item: str
    verdict: str
    reason: str
    drift: float  # the item's largest finite fold drift


@dataclass
class Panel:
    arms: dict[int, dict[str, pd.DataFrame]]  # block -> variant -> one row per (seed, fold), "<source>/<measure>"
    gates: list[GateRow]  # per (method, item)
    drifts: dict[tuple[str, int], list[float]]  # (method, block) -> every finite fold drift
    shapes: dict[int, list[tuple[int, int, int]]]
    problems: list[str]


def assemble(results: Iterable[ItemResult], root: Path, runs: Mapping[Item, Path]) -> Panel:
    """Recorded measures from the frozen records, the gate's verdicts, and the fills' measures where the gate lets
    them through."""
    panel = Panel({}, [], {}, {}, [])
    parts: dict[tuple[int, str], list[pd.DataFrame]] = {}
    for result in results:
        item, pop = result.item, population(result.item.variant)
        panel.problems += result.problems
        panel.shapes.setdefault(item.block, []).extend(result.shape)
        raw = pd.read_csv(runs[item] / "metrics" / "raw_fold_metrics.csv")
        frame: dict[str, Sequence[object] | NDArray[np.float64]] = {"seed": [item.seed] * len(FOLDS), "fold": list(FOLDS)}
        computed = {(r.method, r.fold): r for r in result.rows}
        recorded = _frame(raw, f"impute/{pop}")
        frame |= {f"model/{m}": recorded.reindex(FOLDS)[m].to_numpy(dtype=float) for m in RECORDED}
        for name, source in (("b2", "model"), ("shuffled", "shuffled")):
            for measure in ("dist_score", "sw", "sw_score"):
                if name == "shuffled" and measure == "dist_score":
                    continue
                frame[f"{source}/{measure}"] = [getattr(computed[(name, k)], measure) if (name, k) in computed else np.nan for k in FOLDS]
        for method in (m for m in METHODS if applies(m, item)):
            if method in CLASSICS:
                recorded = _frame(raw, f"impute/{pop}/baseline/{method}")
            else:
                recorded = _frame(pd.read_csv(record_path(method, item, root)), f"impute/{pop}/baseline/{column(method)}")
            recorded = recorded.reindex(FOLDS)
            frame |= {f"{method}/{m}": recorded[m].to_numpy(dtype=float) for m in RECORDED}
            verdicts, reasons, drifts = [], [], []
            for k in FOLDS:
                row = computed.get((method, k))
                if row is None:  # the fold's rebuild failed: reported under problems, the read stops
                    continue
                if row.check1 is not None:
                    verdicts.append("excluded")
                    reasons.append(f"fold {k}: check 1, {row.check1}")
                    continue
                verdict, drift = gate(row.rescored, float(recorded.loc[[k], "impute_score"].to_numpy(dtype=float)[0]))
                verdicts.append(verdict)
                if np.isfinite(drift):
                    drifts.append(drift)
                if verdict == "excluded":
                    reasons.append(f"fold {k}: " + (f"drift {drift:.2e} > {ABS}" if np.isfinite(drift) else "impute_score not finite"))
            panel.drifts.setdefault((method, item.block), []).extend(drifts)
            worst = "excluded" if "excluded" in verdicts else "flagged" if "flagged" in verdicts else "ok"
            panel.gates.append(GateRow(method, item.block, item.name, worst, "; ".join(reasons), max(drifts, default=float("nan"))))
            for measure in ("dist_score", "sw", "sw_score"):
                frame[f"{method}/{measure}"] = [getattr(computed[(method, k)], measure)
                                                if worst != "excluded" and (method, k) in computed else np.nan for k in FOLDS]
        parts.setdefault((item.block, item.variant), []).append(pd.DataFrame(frame))
    for (block, variant), frames in sorted(parts.items()):
        panel.arms.setdefault(block, {})[variant] = pd.concat(frames, ignore_index=True)
    return panel


def _methods(arm: Mapping[str, pd.DataFrame]) -> list[str]:
    present = {c.split("/")[0] for frame in arm.values() for c in frame.columns}
    return [m for m in METHODS if m in present]


def _groups(block: int, variants: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(level_of(v) for v in variants))


def fold_gaps(arm: dict[str, pd.DataFrame], method: str, measure: str) -> dict[str, Pair]:
    """``compare`` of B2 against the method, its gap replaced by the addendum's: the mean over the paired folds of
    (B2 - method) / method; NaN for the variant when a method fold is 0 (as ``compare`` does for a zero mean)."""
    pairs = compare(arm, "model", arm, method, measure)
    for variant, pair in pairs.items():
        folds = arm[variant][[f"model/{measure}", f"{method}/{measure}"]].dropna().to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = (folds[:, 0] - folds[:, 1]) / folds[:, 1]
        pairs[variant] = replace(pair, gap=float(np.mean(ratios)) if np.isfinite(ratios).all() else float("nan"))
    return pairs


def _cell(pairs: Mapping[str, Pair], group: str | None) -> str:
    """``e236_read._group`` with a non-finite gap left out of the median only (it stays in the tally)."""
    kept = {v: p for v, p in pairs.items() if group is None or level_of(v) == group}
    gaps = [p.gap for p in kept.values() if np.isfinite(p.gap)]
    return f"{_pct(float(np.median(gaps)) if gaps else float('nan'))} · {_tally(kept)}" if kept else DASH


def _median_mean(arm: Mapping[str, pd.DataFrame], key: str, group: str | None) -> float:
    means = [float(frame[key].mean()) for v, frame in arm.items() if key in frame.columns
             and (group is None or level_of(v) == group) and frame[key].notna().any()]
    return float(np.median(means)) if means else float("nan")


ABSENCES = """- ReMasker: Blocks 1-3 on purely numerical tables only (Block 1's 8 numerical tables); absent from categorical and
  mixed tables and from Block 4 (the user's decision, as in E238's Front 1).
- not-MIWAE: Block 3 `probit_60nan` only; the mean fill is the column, the draws fill is printed beside it.
- TabPFN v2 PM (`_ctx20`): the three MIMIC natural variants only. TabPFN v2 pure, MaCoDE and the 9 classics: every block.
- B2 is not retrained and has no gate: its fills are its own runs' ledgers, the record they were scored from."""


def render(panel: Panel, coverage_text: str, header: str) -> str:
    out = [header,
           "Gap = the mean over the paired folds of (B2 − method) / method (negative: B2 lower); better / none / worse = variants "
           "whose Nadeau–Bengio 95% interval (15 fold pairs, test/train 1/4) puts B2 better / neither / worse, better "
           "meaning lower for impute_score, RMSE, MAE, dist_score and sw_score and higher for macro-F1. Descriptive: no "
           "call, no Holm, nothing held out (every table and seed was read in E236–E238).",
           "## 1. Coverage", coverage_text, "## 2. Absent by design", ABSENCES]
    gate_rows, listed = [], []
    panel.gates.sort(key=lambda g: (g.block, METHODS.index(g.method), g.item))  # the pool finishes dearest first
    for (method, block) in dict.fromkeys((g.method, g.block) for g in panel.gates):
        mine = [g for g in panel.gates if g.method == method and g.block == block]
        verdicts = [g.verdict for g in mine]
        drifts = panel.drifts.get((method, block), [])
        gate_rows.append([LABEL[method], str(block), str(verdicts.count("ok")), str(verdicts.count("flagged")),
                          str(verdicts.count("excluded")), str(len(drifts)),
                          f"{np.median(drifts):.2e}" if drifts else DASH, f"{np.max(drifts):.2e}" if drifts else DASH])
        listed += [[LABEL[method], str(block), g.item, g.verdict, f"{g.drift:.2e}" if np.isfinite(g.drift) else DASH, g.reason or DASH]
                   for g in mine if g.verdict != "ok"]
    out += ["## 3. Gate (fills against the frozen record) and drift",
            "Items: (method, variant, seed). Drift = |rescored − recorded| impute_score per fold (every gated fold, "
            "excluded items included); ok within rel 1e-6, flagged within 0.005 absolute, excluded beyond, on a check-1 "
            "failure or a non-finite score. An excluded item leaves dist_score and SW only.",
            markdown(["method", "block", "ok", "flagged", "excluded", "folds", "median drift", "max drift"], gate_rows),
            "Flagged and excluded items:",
            markdown(["method", "block", "item", "verdict", "max drift", "reason"], listed) if listed else "none."]
    shape_rows = [[str(b), str(len(s)), str(sum(x[0] for x in s)), str(sum(x[1] for x in s)), str(sum(x[2] for x in s))]
                  for b, s in sorted(panel.shapes.items())]
    out += ["## 4. SW's rows", markdown(["block", "folds", "rows with a scored cell", "real gaps set alike (0 / all-zero)",
                                          "categorical values in the unseen slot (truth rows)"], shape_rows)]
    short: list[str] = []
    infinite: list[str] = []
    for block, arm in sorted(panel.arms.items()):
        groups = _groups(block, arm)
        methods = _methods(arm)
        res = {m: {measure: fold_gaps(arm, m, measure) for measure in MEASURES} for m in methods}
        out.append(f"## Block {block} ({len(arm)} variants; groups {', '.join(groups)})")
        for measure in MEASURES:
            rows = [[LABEL[m], str(len(res[m][measure])), _cell(res[m][measure], None),
                     *(_cell(res[m][measure], g) for g in groups)] for m in methods if res[m][measure]]
            out += [f"### Block {block} · {LABEL[measure]}: median gap · better / none / worse",
                    markdown(["B2 against", "variants", "all", *groups], rows)]
            for m in methods:
                pairs = res[m][measure]
                thin = {v: p.folds for v, p in pairs.items() if p.folds < 5 * len(SEEDS)}
                thin |= {v: 0 for v, frame in arm.items() if v not in pairs and f"{m}/{measure}" in frame.columns
                         and frame[f"model/{measure}"].notna().any()}  # B2 has none where the measure is absent by design
                if thin:
                    short.append(f"Block {block} {LABEL[m]} {LABEL[measure]}: " + ", ".join(f"{v} ({n})" for v, n in sorted(thin.items())))
                zero = sorted(v for v, p in pairs.items() if not np.isfinite(p.gap))
                if zero:
                    infinite.append(f"Block {block} {LABEL[m]} {LABEL[measure]}: " + ", ".join(zero))
        if block == 1:
            rows = []
            for m in methods:
                cells = []
                for measure in MEASURES:
                    test = across(res[m][measure], measure)
                    cells.append(f"{_pct(test.median)}, p {_p(test.p)} (n {test.tables})" if test.tables else DASH)
                rows.append([LABEL[m], *cells])
            out += ["### Block 1 · two-sided Wilcoxon over tables of the per-table mean gap (unadjusted, descriptive): "
                    "median of the table gaps, p (n tables)", markdown(["B2 against", *(LABEL[x] for x in MEASURES)], rows)]
        beside = [[LABEL[s], *(f"{_num(_median_mean(arm, f'{k}/sw_score', g))} · {_num(_median_mean(arm, f'{k}/sw', g))}"
                               for g in (None, *groups))]
                  for s, k in (("b2", "model"), *((m, m) for m in methods), ("shuffled", "shuffled"))]
        out += [f"### Block {block} · beside: sw_score · raw SW, median over variants of the per-variant mean",
                markdown(["fill", "all", *groups], beside)]
    out += ["## Fewer than 15 fold pairs", "\n".join(f"- {line}" for line in short) or "none.",
            "## Gap not finite (a method fold at 0; the variant leaves the median and the Wilcoxon, its tally stays)",
            "\n".join(f"- {line}" for line in infinite) or "none."]
    return "\n\n".join(out) + "\n"


def provenance(argv: Sequence[str]) -> tuple[str, str]:
    """The header line, and why a real read is refused (this file or the tracked code it imports not committed), or ""."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False).stdout.strip()
    dirty = (git("status", "--porcelain", "--untracked-files=no", "--", "scripts", "src")
             or git("status", "--porcelain", "--", "scripts/explore/e238_panel.py"))
    commit = git("rev-parse", "HEAD")
    now = datetime.now(ZoneInfo("America/Sao_Paulo")).strftime("%Y-%m-%d %H:%M GMT-3")
    head = (f"# E238 metrics panel: B2 against 13 baselines on six fidelity measures (ticket 120, addendum 2026-12-20)\n\n"
            f"Read {now} from commit `{commit}`, command `{' '.join(argv)}`, {PROCESSES} processes.")
    if not commit:
        return head, "no git commit found for this checkout"
    return head, ("the reader or the code it imports (scripts/, src/) differs from the commit: the reader is committed "
                  "before its first real read (ticket 120)" if dirty else "")


def tasks_of(root: Path, layout: Layout, prepared: Mapping[str, PreparedDataset] | None = None) -> tuple[list[Task], dict[Item, Path]]:
    tasks, runs = [], {}
    for block, variants in layout.items():
        found = finished_runs(root, B2_ARMS[block])
        for item in (Item(v, s, block) for v in variants for s in SEEDS):
            runs[item] = found[(item.variant, item.seed)]
            dirs = {m: d for m in fill_methods(item) if (d := fills_dir(m, item, root)) is not None}
            tasks.append(Task(item, runs[item], dirs, (prepared or {}).get(item.variant)))
    return tasks, runs


def read(root: Path, layout: Layout, header: str, processes: int,
         prepared: Mapping[str, PreparedDataset] | None = None) -> tuple[str, int]:
    """The report and its exit code: 3 while coverage is incomplete (coverage only), 1 when a fold's rebuild does not
    reproduce its run or the run has no mean/mode per-column row for a column of the fold (no score printed), 0 read."""
    text, complete = coverage(root, layout)
    if not complete:
        return f"{header}\n\n## Coverage: NOT READ\n\n{text}\n", 3
    tasks, runs = tasks_of(root, layout, prepared)
    panel = assemble(run_items(tasks, processes), root, runs)
    if panel.problems:
        return (f"{header}\n\n## NOT READ: {len(panel.problems)} folds whose rebuild does not reproduce the run or that "
                "lack a mean/mode per-column row\n\n"
                + "\n".join(f"- {p}" for p in panel.problems) + "\n"), 1
    return render(panel, text, header), 0


# ---------------------------------------------------------------- selftest: fabricated tables, runs, records, fills

def _fake_tables(rng: np.random.Generator) -> dict[str, tuple[pd.DataFrame, pd.DataFrame | None, list[str], list[str]]]:
    """variant -> (variant frame, complete frame or None for natural, numerical, categorical)."""
    out: dict[str, tuple[pd.DataFrame, pd.DataFrame | None, list[str], list[str]]] = {}
    n = 60
    for variant, numerical, categorical in (("wdbc_20nan", ["a", "b", "c"], []), ("cmc_20nan", ["a", "b"], ["u"]),
                                            ("mimic-sofa_natural", ["a", "b"], ["g"]), ("vehicle_probit_60nan", ["a", "b"], [])):
        base = rng.normal(size=(n, 2))
        complete = pd.DataFrame({c: base[:, i % 2] + 0.5 * rng.normal(size=n) for i, c in enumerate(numerical)})
        for c in categorical:
            complete[c] = np.where(base[:, 0] > 0.3, "p", np.where(base[:, 1] > 0, "q", "r"))
        complete["class"] = (base[:, 0] + base[:, 1] > 0).astype(int)
        frame = complete.copy()
        hide = rng.random((n, len(numerical) + len(categorical))) < 0.25
        frame[[*numerical, *categorical]] = frame[[*numerical, *categorical]].mask(hide)
        if variant == "cmc_20nan":  # one row with a category no training fold of the other rows shows, its number hidden
            frame.loc[7, "u"], complete.loc[7, "u"] = "zz", "zz"
            frame.loc[7, "a"] = np.nan
        out[variant] = (frame, None if level_of(variant) == "natural" else complete, numerical, categorical)
    return out


def _prepared(frame: pd.DataFrame, numerical: list[str], categorical: list[str]) -> PreparedDataset:
    return PreparedDataset(frame=frame, label_column="class", categorical_columns=categorical, numerical_columns=numerical,
                           label_classes=[0, 1], source_path=Path("x"), splits_path=Path("y"), raw_numerical=frame[numerical].copy())


def _guess(actual: ObjectArray, kinds: ObjectArray, rng: np.random.Generator, noise: float) -> ObjectArray:
    """A fill: numbers moved by ``noise`` sd, categories kept with probability 1 - noise, else "r"."""
    out = actual.copy()
    for i, (a, kind) in enumerate(zip(actual, kinds)):
        out[i] = float(a) + noise * float(rng.normal()) if kind == NUMERICAL else (a if rng.random() > noise else "r")
    return out


NOISE = {"b2": 0.3, "knn5": 0.6, "knn10": 0.6, "hgb": 0.5, "lgbm": 0.5, "missforest": 0.4, "ice": 0.7, "softimpute": 0.7,
         "condexp": 0.8, "remasker": 0.45, "macode": 0.55, "tabpfn": 0.35, "tabpfn_pm": 0.0, "notmiwae_mean": 0.6,
         "notmiwae_draws": 0.9}


def _fabricate(root: Path, layout: Layout) -> dict[str, PreparedDataset]:
    """B2 runs, frozen records and fills for every item, consistent so that every gate passes; returns the tables."""
    rng = np.random.default_rng(0)
    tables = _fake_tables(rng)
    prepared = {v: _prepared(t[0], t[2], t[3]) for v, t in tables.items()}
    for block, variants in layout.items():
        for variant in variants:
            frame, complete, numerical, categorical = tables[variant]
            pop = population(variant)
            for seed in SEEDS:
                item = Item(variant, seed, block)
                run = root / B2_ARMS[block] / f"{item.name}" / "results" / variant / "20261220_000000"
                (run / "metrics").mkdir(parents=True)
                (run / "imputation").mkdir()
                (run / "metrics" / "cv_summary.json").write_text("{}")
                raw_rows: list[dict[str, float]] = []
                per_column: list[pd.DataFrame] = []
                records: dict[str, list[dict[str, object]]] = {m: [] for m in RIVALS if applies(m, item) and m in NOISE}
                whole = prepared[variant]
                for k, split in enumerate(build_folds(frame, "class", 5, seed), start=1):
                    dataset = fold_scaled(whole, split)
                    features = dataset.frame.drop(columns=["class"])
                    train = features.iloc[np.asarray(split.train_indices)].reset_index(drop=True)
                    test = features.iloc[np.asarray(split.test_indices)].reset_index(drop=True)
                    if complete is not None:
                        truth = complete.drop(columns=["class"]).iloc[np.asarray(split.test_indices)].reset_index(drop=True)
                        truth[numerical] = dataset.scaler.transform(truth[numerical])
                        where = test.isna().to_numpy()
                    else:
                        truth = test
                        where = test.notna().to_numpy() & (np.random.default_rng([seed, k]).random(test.shape) < 0.3)
                    rows, cols = np.nonzero(where)
                    order = rng.permutation(len(rows))  # ledgers need not be row-major
                    rows, cols = rows[order], cols[order]
                    names = test.columns[cols]
                    kinds = np.array([NUMERICAL if c in numerical else CATEGORICAL for c in names], dtype=np.object_)
                    values = truth.to_numpy(dtype=object)
                    actual = np.array([float(np.float32(values[r, c])) if kind == NUMERICAL else str(values[r, c])
                                       for r, c, kind in zip(rows, cols, kinds)], dtype=np.object_)
                    cells = pd.DataFrame({"row": rows, "column": names, "kind": kinds, "actual": actual})
                    naive = mean_mode_baselines(train, numerical, categorical)
                    fills = {m: _guess(actual, kinds, rng, NOISE[m]) for m in ("b2", *(m for m in CLASSICS if m != "mean_mode"),
                                                                              *(m for m in RIVALS if applies(m, item) and m in NOISE))}
                    fills["mean_mode"] = cells["column"].map(naive).to_numpy(dtype=object)
                    scores = {m: score_cells(cells.assign(imputed=f), naive) for m, f in fills.items()}
                    ledger = cells.assign(population=pop, imputed=fills["b2"], confidence=0.5)
                    ledger.to_csv(run / "imputation" / f"imputation_fold_{k}_cells.csv", index=False)
                    raw: dict[str, float] = {"fold": k}
                    for m in ("b2", *CLASSICS):
                        stem_key = f"impute/{pop}" + ("" if m == "b2" else f"/baseline/{m}")
                        raw |= {f"{stem_key}/{x}": v for x, v in scores[m].metrics.items()}
                    if categorical:  # macro-F1 recorded at designed values: B2 0.8 against kNN-10 0.6
                        raw[f"impute/{pop}/macro_f1_cat"], raw[f"impute/{pop}/baseline/knn10/macro_f1_cat"] = 0.8, 0.6
                    raw_rows.append(raw)
                    naive_cols = scores["mean_mode"].per_column
                    naive_cols = naive_cols[naive_cols["metric"].isin(["mae_num_z", "acc_cat"])]
                    per_column.append(naive_cols.assign(fold=k, population=pop, metric="baseline/mean_mode/" + naive_cols["metric"]))
                    for m in records:
                        stem_key = f"impute/{pop}/baseline/{column(m)}"
                        records[m].append({"variant": variant, "seed": seed, "fold": k,
                                           **{f"{stem_key}/{x}": v for x, v in scores[m].metrics.items()}})
                    exported = cells.assign(fold=k)
                    classics = [m for m in CLASSICS if m != "mean_mode"]
                    out = root / "e238-panel" / "classics" / "fills"
                    out.mkdir(parents=True, exist_ok=True)
                    exported.assign(**{m: fills[m] for m in classics})[["fold", *KEYS, *classics]].sample(
                        frac=1.0, random_state=k).to_csv(out / f"{item.name}_fold{k}.csv", index=False)
                    files: dict[Path, list[str]] = {}  # not-MIWAE's two fills share one file
                    for m in records:  # Block 4's TabPFN and MaCoDE from the panel's directory, the rest from E238's
                        files.setdefault(fills_candidates(m, item, root)[-1 if block == 4 else 0] / f"{stem(m, item)}_fold{k}.csv", []).append(m)
                    for path, ms in files.items():
                        path.parent.mkdir(parents=True, exist_ok=True)
                        exported.assign(**{column(m): fills[m] for m in ms})[["fold", *KEYS, *map(column, ms)]].to_csv(path, index=False)
                pd.DataFrame(raw_rows).to_csv(run / "metrics" / "raw_fold_metrics.csv", index=False)
                pd.concat(per_column)[["fold", "population", "column", "metric", "value"]].to_csv(
                    run / "metrics" / "per_column_imputation.csv", index=False)
                written: dict[Path, pd.DataFrame] = {}  # not-MIWAE's two fills share one record
                for m, rows_out in records.items():
                    path, part = record_path(m, item, root), pd.DataFrame(rows_out)
                    written[path] = part if path not in written else written[path].merge(part, on=["variant", "seed", "fold"])
                for path, part in written.items():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    part.to_csv(path, index=False)
    return prepared


def _edit_csv(path: Path, fold: int, key: str, by: float) -> None:
    frame = pd.read_csv(path)
    frame.loc[frame["fold"] == fold, key] += by
    frame.to_csv(path, index=False)


def _edit_ledger(run: Path, fold: int, change: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
    path = run / "imputation" / f"imputation_fold_{fold}_cells.csv"
    change(pd.read_csv(path, dtype=str, keep_default_na=False)).to_csv(path, index=False)


def _observed_cell(ledger: pd.DataFrame) -> pd.DataFrame:
    """One induced cell moved to a (row, column) of the same column that the ledger lacks: observed in the test fold,
    since the fabricated ledger holds every NaN of it."""
    for name, rows in ledger.groupby("column")["row"]:
        free = sorted(set(range(int(ledger["row"].astype(int).max()) + 1)) - set(rows.astype(int)))
        if free:
            ledger.loc[rows.index[0], "row"] = str(free[0])
            return ledger
    raise AssertionError("no observed cell to point at")


def selftest(processes: int = 2) -> None:
    # The gate's three outcomes, and a score that is not finite.
    assert gate(0.5, 0.5) == ("ok", 0.0) and gate(0.5 + 1e-4, 0.5)[0] == "flagged" and gate(0.51, 0.5)[0] == "excluded"
    assert unstable_ice("ice", "splice_marf_20nan", 0.02) and not unstable_ice("ice", "splice_marf_20nan", float("nan"))
    assert not unstable_ice("ice", "cmc_marf_20nan", 0.02) and not unstable_ice("missforest", "splice_marf_20nan", 0.02)
    assert gate(float("nan"), 0.5)[0] == "excluded" and gate(0.5 + 4e-7, 0.5)[0] == "ok"
    assert {m for m in METHODS if applies(m, Item("wdbc_20nan", 7001, 1))} == set(METHODS) - {"notmiwae_mean", "notmiwae_draws", "tabpfn_pm"}
    assert not applies("remasker", Item("cmc_20nan", 7001, 1)) and not applies("remasker", Item("mimic-sofa_natural", 7001, 4))
    assert applies("tabpfn_pm", Item("mimic-sofa_natural", 7001, 4)) and applies("notmiwae_mean", Item("vehicle_probit_60nan", 7001, 3))
    real = layout_of()
    counts = {b: len(v) * len(SEEDS) for b, v in real.items()}
    assert counts == {1: 144, 2: 48, 3: 24, 4: 18}, counts
    every = items_of(real)
    tally = {m: sum(applies(m, i) for i in every) for m in METHODS}
    assert tally["mean_mode"] == 234 and tally["tabpfn"] == 234 and tally["tabpfn_pm"] == 9 and tally["macode"] == 234
    assert tally["remasker"] == 96 + 72 and tally["notmiwae_mean"] == 12, tally
    assert record_path("tabpfn_pm", Item("mimic-sofa_natural", 7002, 4), Path("/r")) == Path("/r/e236-offline/tabpfn/mimic-sofa_natural_s7002_ctx20.csv")
    assert record_path("remasker", Item("letter_20nan", 7001, 2), Path("/r")).parent == Path("/r/e238-slurm-letter/remasker")
    assert record_path("remasker", Item("wdbc_20nan", 7001, 1), Path("/r")).parent == Path("/r/e236-offline/remasker")
    layout = {1: ["wdbc_20nan", "cmc_20nan"], 3: ["vehicle_probit_60nan"], 4: ["mimic-sofa_natural"]}  # the fake tables
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepared = _fabricate(root, layout)
        header = "# selftest"
        missing = root / "e238-panel" / "tabpfn" / "fills" / "mimic-sofa_natural_s7002_ctx20_fold4.csv"
        kept = missing.read_bytes()
        missing.unlink()
        text, code = read(root, layout, header, processes, prepared)
        assert code == 3 and "NOT READ" in text and "TabPFN v2 PM fills mimic-sofa_natural_s7002_ctx20" in text, text
        assert "| 4 | TabPFN v2 PM | 3 / 3 | 2 / 3 |" in text and "## Block" not in text, text
        missing.write_bytes(kept)
        runs1 = finished_runs(root, B2_ARMS[1])

        def refused(path: Path, change: Callable[[Path], None], needle: str) -> None:
            """Coverage stops the read while ``path`` is changed by ``change``; the file is restored after."""
            kept = path.read_bytes()
            change(path)
            text, code = read(root, layout, header, processes, prepared)
            path.write_bytes(kept)
            assert code == 3 and needle in text and "## Block" not in text, (needle, text)

        macode = record_path("macode", Item("wdbc_20nan", 7001, 1), root)
        refused(macode, Path.unlink, "MaCoDE record wdbc_20nan_s7001")
        refused(macode, lambda p: pd.read_csv(p).query("fold != 3").to_csv(p, index=False), "MaCoDE record wdbc_20nan_s7001")
        refused(runs1[("cmc_20nan", 7001)] / "imputation" / "imputation_fold_3_cells.csv", Path.unlink, "B2 cmc_20nan_s7001")
        refused(root / "e238-panel" / "classics" / "fills" / "wdbc_20nan_s7002_fold2.csv", Path.unlink,
                "kNN-5 fills wdbc_20nan_s7002")
        # A flagged drift (MaCoDE), an excluded one (HGB, in the B2 run's record) and a check-1 failure (TabPFN); a
        # non-finite recorded score (TabPFN, Block 3); ICE excluded on every seed of wdbc_20nan.
        _edit_csv(record_path("macode", Item("wdbc_20nan", 7001, 1), root), 2, "impute/induced/baseline/macode/impute_score", 1e-4)
        hgb_run = finished_runs(root, B2_ARMS[1])[("cmc_20nan", 7003)]
        _edit_csv(hgb_run / "metrics" / "raw_fold_metrics.csv", 1, "impute/induced/baseline/hgb/impute_score", 0.01)
        broken = fills_dir("tabpfn", Item("cmc_20nan", 7002, 1), root)
        assert broken is not None
        path = broken / "cmc_20nan_s7002_fold3.csv"
        pd.read_csv(path).iloc[1:].to_csv(path, index=False)
        _edit_csv(record_path("tabpfn", Item("vehicle_probit_60nan", 7001, 3), root), 2,
                  "impute/induced/baseline/tabpfn/impute_score", float("nan"))
        for seed in SEEDS:
            _edit_csv(runs1[("wdbc_20nan", seed)] / "metrics" / "raw_fold_metrics.csv", 1,
                      "impute/induced/baseline/ice/impute_score", 0.01)
        text, code = read(root, layout, header, processes, prepared)
        assert code == 0, text
        fewer = text.split("## Fewer than 15 fold pairs")[1].split("## Gap not finite")[0]
        for needle in ("Block 1 ICE dist_score: wdbc_20nan (0)", "Block 1 ICE sw_score: wdbc_20nan (0)",
                       "Block 3 TabPFN v2 sw_score: vehicle_probit_60nan (10)"):
            assert needle in fewer, (needle, fewer)
        assert "ICE impute_score" not in fewer and "macro-F1" not in fewer and "ReMasker" not in fewer, fewer
        # a perfect fill: every method fold at 0, so every gap is NaN, listed, its tally kept
        assert "- Block 4 TabPFN v2 PM dist_score: mimic-sofa_natural" in text.split("## Gap not finite")[1], text
        for needle in ("| HGB | 1 | cmc_20nan_s7003 | excluded | 1.00e-02 | fold 1: drift 1.00e-02 > 0.005 |",
                       "| MaCoDE | 1 | wdbc_20nan_s7001 | flagged | 1.00e-04 | — |",
                       "| TabPFN v2 | 1 | cmc_20nan_s7002 | excluded | ",
                       "fold 3: check 1, cells differ: 1 missing from the fills, 0 extra",
                       "| HGB | 1 | 5 | 0 | 1 | 30 |",  # every gated fold's drift reported, the excluded item's too
                       # recorded measures stay; dist_score and SW lose the excluded seed
                       "Block 1 HGB dist_score: cmc_20nan (10)", "Block 1 HGB sw_score: cmc_20nan (10)",
                       "Block 1 TabPFN v2 sw_score: cmc_20nan (10)",
                       # macro-F1 is higher-better: B2 0.8 against kNN-10 0.6 is +33.3% and better
                       "| kNN-10 | 1 | +33.3% · 1 / 0 / 0 | +33.3% · 1 / 0 / 0 |",
                       # Wilcoxon over 2 tables, one way: exact two-sided p 0.5; ReMasker and macro-F1 on 1 table
                       "p 0.5 (n 2)", "| ReMasker | -", "(n 1)",
                       "| control: shuffled truth |", "| 4 | 15 |", "| 3 | 15 |",
                       "| not-MIWAE | 3 | 3 | 0 | 0 | 15 |", "| not-MIWAE draws (beside) | 3 | 3 | 0 | 0 | 15 |",
                       "| ReMasker | 3 | 3 | 0 | 0 | 15 |", "| 3 | not-MIWAE draws (beside) | 3 / 3 | 3 / 3 |",
                       "| TabPFN v2 | 3 | vehicle_probit_60nan_s7001 | excluded | ", "fold 2: impute_score not finite",
                       "| ICE | 1 | 3 | 0 | 3 | 30 |"):
            assert needle in text, (needle, text)
        assert "HGB impute_score" not in fewer, text
        assert "| mean/mode | 1.0000 · " in text, text  # sw_score of mean/mode is 1 by construction
        assert "| TabPFN v2 PM | 0.0000 · 0.0000 | 0.0000 · 0.0000 |" in text, text  # a perfect fill: SW 0
        rows = [line for line in text.splitlines() if line.startswith("| 1 | 30 |") or line.startswith("| 4 | 15 |")]
        assert len(rows) == 2 and all(int(line.split("|")[5]) > 0 for line in rows[:1]), rows  # cmc's unseen category
        assert int(rows[1].split("|")[4]) > 0, rows  # the natural variant's real gaps
        tasks, _ = tasks_of(root, layout, prepared)
        mimic = item_unit(next(t for t in tasks if t.item.variant == "mimic-sofa_natural"))
        pm = [r for r in mimic.rows if r.method == "tabpfn_pm"]
        assert len(pm) == 5 and all(r.sw == 0.0 and r.dist_score == 0.0 and r.rescored == 0.0 for r in pm), pm
        assert all(r.sw_score == 1.0 for r in mimic.rows if r.method == "mean_mode")
        assert sum(r.sw for r in mimic.rows if r.method == "shuffled") > 0  # a fold can permute equal truths only
        # A refit's own per-fold CSV is never read as the record: decoys beside the fills change nothing.
        for directory, method in (("e238-offline/tabpfn", "tabpfn"), ("e238-panel/tabpfn", "tabpfn"),
                                  ("e238-offline/remasker-b1", "remasker"), ("e238-panel/macode", "macode")):
            decoy = pd.read_csv(record_path(method, Item("wdbc_20nan", 7002, 1), root))
            decoy[f"impute/induced/baseline/{method}/impute_score"] += 1.0
            decoy.to_csv(root / directory / "wdbc_20nan_s7002.csv", index=False)
        again, code = read(root, layout, header, processes, prepared)
        assert code == 0 and again == text
        # A fold rebuilt unlike its run, or lacking a mean/mode per-column row, stops the read before any score.
        _edit_csv(hgb_run / "metrics" / "raw_fold_metrics.csv", 2, "impute/induced/baseline/mean_mode/rmse_num_z", 1e-3)
        _edit_ledger(runs1[("wdbc_20nan", 7002)], 4, _observed_cell)
        natural = finished_runs(root, B2_ARMS[4])[("mimic-sofa_natural", 7003)]

        def moved(ledger: pd.DataFrame) -> pd.DataFrame:
            first = ledger.index[ledger["kind"] == NUMERICAL][0]
            ledger.loc[first, "actual"] = str(float(ledger.loc[first, "actual"]) + 1.0)
            return ledger
        _edit_ledger(natural, 1, moved)
        per_column_path = runs1[("cmc_20nan", 7001)] / "metrics" / "per_column_imputation.csv"
        pd.read_csv(per_column_path).query("fold != 5").to_csv(per_column_path, index=False)
        text, code = read(root, layout, header, processes, prepared)
        assert code == 1 and "## Block" not in text, text
        for needle in ("cmc_20nan_s7003 fold 2: mean/mode rmse_num_z off the run's",
                       "wdbc_20nan_s7002 fold 4: 1 induced cells observed in the rebuilt test fold",
                       "mimic-sofa_natural_s7003 fold 1: a masked cell's actual is not the observed number",
                       "cmc_20nan_s7001 fold 5: no mean/mode per-column row for dist_score"):
            assert needle in text, (needle, text)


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
    header, refused = provenance(sys.argv if argv is None else ["e238_panel.py", *argv])
    if refused:
        sys.exit(f"read refused: {refused}")
    text, code = read(args.root, layout_of(), header, PROCESSES)
    print(text, end="")
    sys.exit(code)


if __name__ == "__main__":
    main()
