"""E238 Front 2 (docs/tickets/imputation-protocol/120-baselines-and-downstream.md): a short downstream reading of the
fills, descriptive, no call.

    uv run --python 3.11 python -B scripts/explore/e238_downstream.py units                  # the 108 "variant seed" units, dearest first
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py run <variant> <seed> [--stage preview|full]
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py tally <preview|full>   # Markdown to stdout
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py --selftest

Per fold, as ``recompute_folds`` builds it: ``fold_scaled`` (scaler fitted on the training rows), B2's ledger's
``induced`` cells (asserted equal to the test fold's NaNs), and the truth of every row from the complete sibling
through the fold's scaler. The classics are refitted on the training rows and asked for exactly the ledger's cells;
B2's fills are the ledger's; TabPFN v2, ReMasker and MaCoDE come from their fill files, joined on (row, column).
Every fill is rescored and must reproduce its logged ``impute_score`` (B2 and the classics: the B2 run's
raw_fold_metrics.csv, rtol 1e-6, hgb 1e-4, mean/mode on mae_num_z / acc_cat; GPU methods: their offline CSV, rtol
1e-6), or the unit stops. Readers (logistic, MLP, forest) and KMeans are fitted once per fold on the truth-filled
non-test rows (one-hot fitted there too) and scored on the test fold as each method filled it: macro-F1, PR-AUC
(imputer_utility._pr_auc), and the ARI between KMeans' partition of the truth test fold and of the filled one.

Stages: ``preview`` holds truth, the classics, B2 and TabPFN v2; ``full`` holds truth, B2, ReMasker (numerical
tables only) and MaCoDE, with the same deterministic reader fits, so the preview's rows are never recomputed and the
full tally prints only the two added methods. Each tally also prints its refit's drift from E236's recorded
``impute_score`` (ticket 120): TabPFN v2 at the preview, ReMasker's Block 1 refits at the full read. One CSV per unit, ``$E238_DOWNSTREAM_OUT/<stage>/csv/<variant>_s<seed>.csv``
(written .partial then renamed; a finished one is skipped). Run from the checkout root, on the CPU.

E252 (ticket 126) is the third stage, ``e252``: MAR, the MIMIC transplants and MCAR 20/40nan, 117 units, same protocol.

    uv run --python 3.11 python -B scripts/explore/e238_downstream.py units --stage e252
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py coverage               # inputs and units, counts only
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py run <variant> <seed> --stage e252
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py tally e252 > docs/reports/e252-downstream.md

One pass per unit holds every method. All fills but B2's (its ledger) and mean/mode's (refitted) are read from the files
e238_panel.fills_dir finds, the classics' too, under the same checks: a classic against the B2 run's record, a GPU method
against the CSV of the same fit, beside its fills. CSVs go to ``$E252_DOWNSTREAM_OUT/csv/``. The tally prints the units'
coverage first and exits 3, with no score, while one of the 117 is missing or incomplete; it also refuses while
scripts/ or src/ differ from the commit. Needs ``TRIDENT_DATASETS_ROOT`` (MIMIC). Every measure is higher-is-better.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

if __name__ == "__main__":  # the ticket's BLAS cap, set before numpy loads; an importing test session is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_variable] = "4"
# imputer_utility imports downstream_utility, which exits at import without it; nothing is written there
os.environ.setdefault("DOWNSTREAM_OUT", str(Path(tempfile.gettempdir()) / "e238-unused"))

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402
from unittest.mock import patch  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from sklearn.cluster import KMeans  # type: ignore[import-untyped]  # noqa: E402
from sklearn.compose import ColumnTransformer  # type: ignore[import-untyped]  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import adjusted_rand_score, f1_score  # type: ignore[attr-defined]  # noqa: E402
from sklearn.neural_network import MLPClassifier  # type: ignore[import-untyped]  # noqa: E402
from sklearn.pipeline import make_pipeline  # type: ignore[import-untyped]  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # type: ignore[attr-defined]  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import KEYS, NAIVE, fold_fills, read_fills  # noqa: E402
from scripts.experiments.imputer_utility import _pr_auc  # noqa: E402
from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.experiments.sliced_run import _ledger  # noqa: E402
from scripts.explore.e236_read import PRIMARY, SECONDARY, SEEDS, level_of, numerical_only  # noqa: E402
from scripts.explore.e238_panel import FOLDS, Item, _folds_complete, b2_complete, fills_dir, provenance  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.embedder import as_category_strings  # noqa: E402
from src.training import missforest  # noqa: E402
from src.training.data import build_folds, fold_scaled, in_variant_dtypes, load_complete_sibling, prepare_dataset  # noqa: E402
from src.training.imputation_baselines import BaselineImputer, GradientBoostingImputer, KnnImputer, MeanModeImputer  # noqa: E402
from src.training.imputation_metrics import CATEGORICAL, NUMERICAL, mean_mode_baselines, score_cells  # noqa: E402
from src.training.linear_baselines import IceImputer  # noqa: E402
from src.training.missforest import MissForestImputer  # noqa: E402
from src.training.types import DatasetSpec, FoldSplit, PreparedDataset  # noqa: E402

OUT = Path(os.environ.get("E238_DOWNSTREAM_OUT", "/scratch/diogoneiss/explore/e238-offline/downstream"))
E252_OUT = Path(os.environ.get("E252_DOWNSTREAM_OUT", "/scratch/diogoneiss/explore/e252-downstream"))
OFFLINE = Path("/scratch/diogoneiss/explore/e238-offline")
SLURM_LETTER = Path("/scratch/diogoneiss/explore/e238-slurm-letter")
E236_OFFLINE = Path("/scratch/diogoneiss/explore/e236-offline")  # E236's recorded TabPFN and ReMasker scores
THREADS = int(os.environ.get("IMPUTER_THREADS", "4"))
B2_ARM = {1: "e237-b1-b2", 2: "e236-b2-b2", 3: "e237-b3-b2", 4: "e236-b4-b2"}
LEVELS = {1: ("60nan", "80nan"), 2: ("60nan", "80nan"), 3: ("probit_60nan",)}
# shortcut: cost order by rows x columns (splice first: hgb on 60 categorical columns), not measured; re-rank if a lane idles
DEAREST = ("splice", "letter", "texture", "pendigits", "wall-robot-navigation", "churn", "mfeat-zernike",
           "steel-plates-fault", "segment", "biodeg", "wdbc", "vehicle", "cmc", "climate-model-simulation-crashes",
           "tic-tac-toe", "diabetes")
CLASSICS = (NAIVE, "knn10", "hgb", "missforest", "ice")
GPU = ("tabpfn", "remasker", "macode")
STAGES = {"preview": ("truth", *CLASSICS, "b2", "tabpfn"), "full": ("truth", "b2", "remasker", "macode"),
          "e252": ("truth", *CLASSICS, "b2", "tabpfn", "remasker", "macode")}
DRIFT = {"preview": "tabpfn", "full": "remasker"}  # the refit whose drift from E236 each read reports
LEARNERS = ("logistic", "mlp", "forest")
MEASURES = (*((learner, measure) for learner in LEARNERS for measure in ("f1", "prauc")), ("kmeans", "ari"))
P = "impute/induced"
DONORS = ("mimic-wide-donor", "mimic-sofa-donor", "mimic-cardio-donor")
# E252 refits no classic, so its cost is the readers': E238's measured seconds per unit at the full stage, MIMIC by rows
DEAREST_READERS = (*DONORS, "letter", "texture", "pendigits", "splice", "wall-robot-navigation", "mfeat-zernike", "churn",
                   "steel-plates-fault", "segment", "biodeg", "vehicle", "cmc", "diabetes", "wdbc", "tic-tac-toe",
                   "climate-model-simulation-crashes")
GROUPS = {"marf_60nan": "MAR", "tmatch_20nan": "MIMIC", "20nan": "20nan", "40nan": "40nan"}  # level -> ticket 126's group
RATIOS = (0.25, 2 / 7)  # Nadeau-Bengio test/train: 1/4 carries the tally, 2/7 (the folds' real ratio) stands beside


def block_of(variant: str) -> int:
    if level_of(variant) == "tmatch_20nan":
        return 4
    return 1 if table_of(variant) in PRIMARY else 3 if level_of(variant) in ("marf_60nan", "probit_60nan") else 2


def units() -> list[tuple[str, int]]:
    tables = {1: PRIMARY, 2: SECONDARY, 3: SECONDARY}
    found = [(f"{table}_{level}", seed) for block, levels in LEVELS.items() for table in tables[block]
             for level in levels for seed in SEEDS]
    assert len(found) == 108 and set(map(table_of, (v for v, _ in found))) == set(DEAREST)
    return sorted(found, key=lambda unit: (DEAREST.index(table_of(unit[0])), unit[0], unit[1]))


def units_e252() -> list[tuple[str, int]]:
    """Ticket 126's order: MAR, MIMIC, then MCAR 20 and 40nan; dearest table first within each."""
    parts = [[f"{table}_marf_60nan" for table in SECONDARY], [f"{table}_tmatch_20nan" for table in DONORS],
             [f"{table}_{level}" for table in (*PRIMARY, *SECONDARY) for level in ("20nan", "40nan")]]
    return [(variant, seed) for part in parts
            for variant in sorted(part, key=lambda v: (DEAREST_READERS.index(table_of(v)), v)) for seed in SEEDS]


def methods_of(stage: str, variant: str) -> tuple[str, ...]:
    return tuple(m for m in STAGES[stage] if m != "remasker" or numerical_only(table_of(variant)))


def gpu_root(method: str, variant: str) -> Path:
    """Where a GPU method's offline CSV and its ``fills/`` live: one root per unit, so a score and its fills are one fit."""
    if method != "remasker":
        return OFFLINE / method
    if block_of(variant) == 1:
        return OFFLINE / "remasker-b1"
    return SLURM_LETTER / "remasker" if table_of(variant) == "letter" else OFFLINE / "remasker"


def e252_files(item: Item, methods: Sequence[str], run_dir: Path, root: Path) -> dict[str, tuple[Path, Path]]:
    """Per method read from files, its fills directory and the CSV its ``impute_score`` is checked against: the B2 run's
    for a classic; for a GPU method the CSV of the same fit, beside its fills (E238's rule), not E236's frozen one."""
    found: dict[str, tuple[Path, Path]] = {}
    for method in (m for m in methods if m not in ("truth", "b2", NAIVE)):
        directory = fills_dir(method, item, root)
        if directory is None:
            raise FileNotFoundError(f"{method}: no directory holds the five fills of {item.name}")
        found[method] = directory, (directory.parent / f"{item.name}.csv" if method in GPU
                                    else run_dir / "metrics" / "raw_fold_metrics.csv")
    return found


def _same(a: Sequence[object], b: Sequence[object], kinds: Sequence[object]) -> NDArray[np.bool_]:
    """Cell by cell: numbers within 1e-6 (both went through float32), categories spelt alike."""
    return np.array([np.isclose(float(str(x)), float(str(y)), rtol=1e-6, atol=1e-6) if kind == NUMERICAL else str(x) == str(y)
                     for x, y, kind in zip(a, b, kinds)], dtype=np.bool_)


def joined(cells: pd.DataFrame, table: pd.DataFrame, method: str, truth: Sequence[object]) -> NDArray[np.object_]:
    """A fill file's column in the ledger's cell order, joined on (row, column), never by position: the same cell set
    once each, and its ``actual`` the truth."""
    merged = cells[["row", "column"]].merge(table[["row", "column", "actual", method]], on=["row", "column"], how="outer",
                                            validate="one_to_one", indicator=True)
    if (merged["_merge"] != "both").any():
        raise ValueError(f"{method}: fill file and ledger differ on {int((merged['_merge'] != 'both').sum())} cells")
    merged = cells[["row", "column"]].merge(merged, on=["row", "column"], how="left")
    if not _same(merged["actual"].tolist(), truth, cells["kind"].tolist()).all():
        raise ValueError(f"{method}: the fill file's actual is not the truth")
    return merged[method].to_numpy(dtype=object)


def check(method: str, cells: pd.DataFrame, fill: NDArray[np.object_], naive: Mapping[str, float | str],
          logged: pd.Series) -> None:
    """The fill rescored gives what its run or offline CSV logged; reports the relative deviation, never the score."""
    stem = f"{P}/impute_score" if method == "b2" else f"{P}/baseline/{method}/impute_score"
    wanted = (["mae_num_z", "acc_cat"] if method == NAIVE else ["impute_score"])
    keys = {m: f"{P}/baseline/{NAIVE}/{m}" if method == NAIVE else stem for m in wanted}
    keys = {m: key for m, key in keys.items() if key in logged.index and np.isfinite(float(logged[key]))}
    if not keys:
        raise ValueError(f"{method}: nothing logged to check against")
    got = score_cells(cells[KEYS].assign(imputed=fill.tolist()), naive).metrics
    rtol = 1e-4 if method == "hgb" else 1e-6
    for metric, key in keys.items():
        expected = float(logged[key])
        if not np.isclose(got[metric], expected, rtol=rtol, atol=0.0):
            raise ValueError(f"{method}: rescored {metric} off its logged value by {abs(got[metric] - expected) / max(abs(expected), 1e-12):.2e} relative (rtol {rtol:g})")


def truth_frame(sibling: pd.DataFrame, prepared: PreparedDataset) -> pd.DataFrame:
    """Every row's truth in the fold's scale, as ``recompute_folds`` builds it; categories as strings."""
    features = prepared.frame.drop(columns=[prepared.label_column]).reset_index(drop=True)
    numerical, categorical = list(prepared.numerical_columns), list(prepared.categorical_columns)
    truth = in_variant_dtypes(sibling[list(features.columns)].copy(), features, categorical)
    if numerical:
        truth[numerical] = prepared.scaler.transform(truth[numerical])
    for column in categorical:
        truth[column] = as_category_strings(truth[column])
    if truth.isna().any().any():
        raise ValueError("the complete sibling has a gap")
    return truth


def _encoder(numerical: Sequence[str], categorical: Sequence[str]) -> Any:
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical)), ("num", "passthrough", list(numerical))])


def _model(learner: str, seed: int) -> Any:
    if learner == "logistic":
        return LogisticRegression(max_iter=5000)
    if learner == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=500, random_state=seed)
    return RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=4)


def fold_unit(prepared: PreparedDataset, sibling: pd.DataFrame, fold: FoldSplit, ledger: pd.DataFrame, logged: pd.Series,
              files: Mapping[str, tuple[pd.DataFrame, pd.Series]], methods: Sequence[str], seed: int,
              n_classes: int) -> list[dict[str, object]]:
    """One fold, every check, then the readers: rows of (method, learner, f1, prauc, ari, n_cells).
    ``files`` holds the fill table and the record's row for this fold of each method read from a file: the GPU methods,
    and at stage e252 the classics, which are refitted otherwise."""
    numerical, categorical = list(prepared.numerical_columns), list(prepared.categorical_columns)
    features = prepared.frame.drop(columns=[prepared.label_column]).reset_index(drop=True)
    labels = prepared.frame[prepared.label_column].reset_index(drop=True)
    test_index = np.asarray(fold.test_indices)
    train = features.iloc[np.asarray(fold.train_indices)].reset_index(drop=True)
    test = features.iloc[test_index].reset_index(drop=True)
    truth = truth_frame(sibling, prepared)
    truth_test = truth.iloc[test_index].reset_index(drop=True)
    local = ledger["row"].to_numpy(dtype=int)
    position = features.columns.get_indexer(pd.Index(ledger["column"]))
    gaps = test.isna().to_numpy()
    if gaps.sum() != len(ledger) or not gaps[local, position].all():
        raise ValueError(f"the ledger's {len(ledger)} induced cells are not the test fold's {int(gaps.sum())} NaNs")
    observed = ~gaps
    for j, column in enumerate(features.columns):
        seen = observed[:, j]
        if column in numerical:
            ok = np.allclose(test[column].to_numpy(dtype=float)[seen], truth_test[column].to_numpy(dtype=float)[seen], rtol=1e-9, atol=1e-9)
        else:
            ok = bool((as_category_strings(test[column])[seen] == truth_test[column].to_numpy()[seen]).all())
        if not ok:
            raise ValueError(f"{column}: an observed test cell is not the sibling's")
    kinds = ledger["kind"].tolist()
    truth_at = truth_test.to_numpy(dtype=object)[local, position].tolist()
    if not _same(ledger["actual"].tolist(), truth_at, kinds).all():
        raise ValueError("the ledger's actual is not the truth")
    naive = mean_mode_baselines(train, numerical, categorical)
    fills: dict[str, NDArray[np.object_]] = {}
    if "b2" in methods:
        fills["b2"] = ledger["imputed"].to_numpy(dtype=object)
    classics: list[BaselineImputer] = [imputer for imputer in (
        MeanModeImputer(numerical, categorical), KnnImputer(numerical, categorical, n_neighbors=10),
        GradientBoostingImputer(numerical, categorical), MissForestImputer(numerical, categorical),
        IceImputer(numerical, categorical)) if imputer.name in methods and imputer.name not in files]
    for imputer in classics:
        imputer.fit(train)
    if classics:
        table = fold_fills(classics, test, ledger)
        fills |= {imputer.name: table[imputer.name].to_numpy(dtype=object) for imputer in classics}
    for method in files:
        fills[method] = joined(ledger, files[method][0], method, truth_at)
    for method, fill in fills.items():
        check(method, ledger, fill, naive, files[method][1] if method in files else logged)
    known = {column: set(truth[column]) for column in categorical}
    filled = {"truth": truth_test}
    for method, fill in fills.items():
        if any(kind != NUMERICAL and value not in known[column] for value, kind, column in zip(fill, kinds, ledger["column"])):
            raise ValueError(f"{method}: a categorical fill is spelt unlike every truth of its column")
        block = truth_test.to_numpy(dtype=object, copy=True)
        block[local, position] = fill
        frame = pd.DataFrame(block, columns=features.columns)
        frame[numerical] = frame[numerical].astype(float)
        frame[categorical] = frame[categorical].astype(str)
        filled[method] = frame
    outside = np.setdiff1d(np.arange(len(features)), test_index)
    x, y, y_test = truth.iloc[outside], labels.iloc[outside], labels.iloc[test_index]
    rows: list[dict[str, object]] = []
    for learner in LEARNERS:
        model = make_pipeline(_encoder(numerical, categorical), _model(learner, seed)).fit(x, y)
        rows += [{"method": method, "learner": learner, "f1": float(f1_score(y_test, model.predict(frame), average="macro")),
                  "prauc": _pr_auc(model, frame, y_test), "ari": np.nan} for method, frame in filled.items()]
    encode = _encoder(numerical, categorical).fit(x)
    kmeans = KMeans(n_clusters=n_classes, n_init=10, random_state=seed).fit(encode.transform(x))
    reference = kmeans.predict(encode.transform(truth_test))
    rows += [{"method": method, "learner": "kmeans", "f1": np.nan, "prauc": np.nan,
              "ari": float(adjusted_rand_score(reference, kmeans.predict(encode.transform(frame))))} for method, frame in filled.items()]
    return [row | {"n_cells": len(ledger)} for row in rows]


def run(variant: str, seed: int, stage: str, only: Sequence[str] | None = None) -> None:
    methods = methods_of(stage, variant) if only is None else ("truth", *only)
    # a restricted run (timing, debugging) never lands where a finished unit is looked for
    base = E252_OUT if stage == "e252" else OUT / stage
    path = (base if only is None else base.with_name(f"{base.name}-subset")) / "csv" / f"{variant}_s{seed}.csv"
    if path.exists():
        print(f"SKIP {path.name}", flush=True)
        return
    warnings.filterwarnings("ignore")
    missforest.THREADS = THREADS
    block = block_of(variant)
    spec = DatasetSpec.from_name(variant, None)
    whole = prepare_dataset(spec)
    sibling = load_complete_sibling(spec)
    if sibling is None:
        raise SystemExit(f"{variant}: no complete sibling, no truth")
    n_classes = int(whole.frame[whole.label_column].nunique())
    run_dir = finished_runs(DEFAULT_ROOT, B2_ARM[block])[(variant, seed)]
    raw = dict(pd.read_csv(run_dir / "metrics" / "raw_fold_metrics.csv").set_index("fold").iterrows())
    origin = (e252_files(Item(variant, seed, block), methods, run_dir, DEFAULT_ROOT) if stage == "e252" else
              {m: (gpu_root(m, variant) / "fills", gpu_root(m, variant) / f"{variant}_s{seed}.csv") for m in GPU if m in methods})
    offline = {m: dict(pd.read_csv(record).set_index("fold").iterrows()) for m, (_, record) in origin.items()}
    rows: list[dict[str, object]] = []
    for k, fold in enumerate(build_folds(whole.frame, whole.label_column, 5, seed), start=1):
        files = {m: (read_fills(origin[m][0] / f"{variant}_s{seed}_fold{k}.csv"), offline[m][k]) for m in offline}
        found = fold_unit(fold_scaled(whole, fold), sibling, fold, _ledger(run_dir, k), raw[k], files, methods, seed, n_classes)
        rows += [{"variant": variant, "seed": seed, "fold": k, "block": block, "level": level_of(variant)} | row for row in found]
        print(f"fold {k}: checks passed ({', '.join(m for m in methods if m != 'truth')})", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    pd.DataFrame(rows).assign(host=socket.gethostname(), threads=f"blas=4 missforest={THREADS} forest=4").to_csv(partial, index=False)
    partial.rename(path)
    print(f"DONE {path}", flush=True)


def _tally_cell(scenario: pd.DataFrame, method: str, learner: str, measure: str, ratios: Sequence[float] = (0.25,)) -> str:
    """The median over variants of the mean B2 - method, then one better / none / worse count per test/train ratio."""
    side = scenario[scenario["learner"] == learner].set_index(["variant", "seed", "fold"])
    paired = pd.concat([side.loc[side["method"] == "b2", measure], side.loc[side["method"] == method, measure]],
                       axis=1, keys=["b2", "other"], join="inner").dropna()
    means: list[float] = []
    calls: dict[float, list[str]] = {ratio: [] for ratio in ratios}
    for _, group in paired.groupby(level="variant"):
        for ratio in ratios:
            mean, low, high = nadeau_bengio_interval(group["b2"] - group["other"], ratio)
            calls[ratio].append("better" if low > 0 else "worse" if high < 0 else "none")
        means.append(mean)
    return f"{np.median(means):+.4f} " + " · ".join(
        f"({one.count('better')}/{one.count('none')}/{one.count('worse')})" for one in calls.values()) if means else "—"


def tally_frame(rows: pd.DataFrame, methods: Sequence[str]) -> str:
    """Per scenario and method, per learner and measure: the median over variants of the mean B2 - method, and the
    variants whose Nadeau-Bengio 95% interval puts B2 higher / neither / lower."""
    out: list[str] = []
    head = [f"{learner} {measure}" for learner, measure in MEASURES]
    for (block, level), scenario in rows.groupby(["block", "level"], sort=True):
        out += [f"### Block {block} · {level} ({scenario['variant'].nunique()} variants)", "",
                "Median over variants of the mean B2 − method (positive: B2's fill reads better); B2 better / none / worse.", "",
                "| method | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"]
        for method in (m for m in methods if m in set(scenario["method"])):
            cells = [_tally_cell(scenario, method, learner, measure) for learner, measure in MEASURES]
            out.append(f"| {method} | " + " | ".join(cells) + " |")
        if block == 1 and "remasker" in set(scenario["method"]):
            out.append("\nReMasker's Block 1 medians run over its 8 numerical tables, not the 12 of the other methods.")
        out.append("")
    return "\n".join(out)


def drift(method: str, pairs: Sequence[tuple[str, int]], new_dir: Callable[[str], Path], old_dir: Path) -> str:
    """Ticket 120: the refit's drift from E236's recorded ``impute_score`` on the same (variant, seed, fold), as
    |E238 - E236| / |E236|, median and max per block; an item without its five finite pairs is named, never dropped."""
    key = f"{P}/baseline/{method}/impute_score"
    found: dict[int, list[float]] = {}
    short: list[str] = []
    for variant, seed in pairs:
        paths = [new_dir(variant) / f"{variant}_s{seed}.csv", old_dir / f"{variant}_s{seed}.csv"]
        frames = [pd.read_csv(path) for path in paths if path.exists()]
        if len(frames) < 2 or any(key not in frame.columns for frame in frames):
            short.append(f"{variant}_s{seed} (no pair)")
            continue
        merged = frames[0][["fold", key]].merge(frames[1][["fold", key]], on="fold", suffixes=("_new", "_old"))
        old = merged[f"{key}_old"].to_numpy(dtype=float)
        relative = np.abs(merged[f"{key}_new"].to_numpy(dtype=float) - old) / np.abs(old)
        finite = relative[np.isfinite(relative)]
        if len(finite) != 5:
            short.append(f"{variant}_s{seed} ({len(finite)} of 5 folds)")
        found.setdefault(block_of(variant), []).extend(finite.tolist())
    out = [f"### Drift of the {method} refits from E236's recorded impute_score (GPU nondeterminism; descriptive)", "",
           f"Relative |E238 − E236| / E236 per (seed, fold); {len(pairs)} items expected.", "",
           "| block | fold pairs | median | max |", "|---|---|---|---|"]
    out += [f"| {block} | {len(values)} | {np.median(values):.2e} | {np.max(values):.2e} |" for block, values in sorted(found.items())]
    out += ["", f"Without five finite fold pairs: {', '.join(short) or 'none'}.", ""]
    return "\n".join(out)


def tally(stage: str) -> None:
    csv_dir = OUT / stage / "csv"
    frames, missing = [], []
    for variant, seed in units():
        path = csv_dir / f"{variant}_s{seed}.csv"
        if not path.exists():
            missing.append(f"{variant} {seed}")
            continue
        frame = pd.read_csv(path)
        if set(frame["method"]) != set(methods_of(stage, variant)) or len(frame) != 5 * 4 * len(methods_of(stage, variant)):
            missing.append(f"{variant} {seed} (incomplete)")
        frames.append(frame)
    if missing:
        print(f"{stage}: {108 - len(missing)}/108 units; read refused until all exist. Missing: " + ", ".join(missing))
        raise SystemExit(3)
    shown = [m for m in STAGES[stage] if m not in ("b2",)] if stage == "preview" else ["remasker", "macode"]
    print(f"## E238 Front 2, {stage} (descriptive, no call)\n")
    print(tally_frame(pd.concat(frames, ignore_index=True), shown))
    method = DRIFT[stage]
    refits = [(v, s) for v, s in units() if method in methods_of(stage, v) and (method == "tabpfn" or block_of(v) == 1)]
    print(drift(method, refits, lambda variant: gpu_root(method, variant), E236_OFFLINE / method))


def input_coverage(root: Path) -> tuple[str, bool]:
    """Per method of E252, the units whose record and five fills exist: names, headers and folds only, no score."""
    runs = {block: finished_runs(root, arm) for block, arm in B2_ARM.items()}
    wanted: dict[str, int] = {}
    missing: dict[str, list[str]] = {}
    for variant, seed in units_e252():
        item = Item(variant, seed, block_of(variant))
        run_dir = runs[item.block].get((variant, seed))
        for method in methods_of("e252", variant)[1:]:  # the truth is the complete sibling
            wanted[method] = wanted.get(method, 0) + 1
            if run_dir is None or not b2_complete(run_dir, item):
                ok = False
            elif method in ("b2", NAIVE):
                ok = True
            else:
                try:
                    directory, record = e252_files(item, [method], run_dir, root)[method]
                    ok = _folds_complete(record, f"{P}/baseline/{method}/impute_score") and all(
                        method in pd.read_csv(directory / f"{item.name}_fold{k}.csv", nrows=0).columns for k in FOLDS)
                except FileNotFoundError:
                    ok = False
            if not ok:
                missing.setdefault(method, []).append(item.name)
    text = markdown(["method", "units with record and fills / expected"],
                    [[m, f"{n - len(missing.get(m, []))} / {n}"] for m, n in wanted.items()])
    return text + "".join(f"\n\nMissing, {m}: {', '.join(names)}." for m, names in missing.items()), not missing


def _unit_problem(path: Path, variant: str, seed: int) -> str | None:
    """Why a finished unit's CSV cannot be read; every (fold, learner, method) once, every measure finite."""
    if not path.exists():
        return "missing"
    frame = pd.read_csv(path)
    expected = sorted((k, learner, method) for k in FOLDS for learner in (*LEARNERS, "kmeans") for method in methods_of("e252", variant))
    if (sorted(zip(frame["fold"], frame["learner"], frame["method"])) != expected
            or not ((frame["variant"] == variant) & (frame["seed"] == seed)).all()):
        return "incomplete"
    clusters = frame["learner"] == "kmeans"
    finite = np.isfinite(frame.loc[clusters, "ari"]).all() and np.isfinite(frame.loc[~clusters, ["f1", "prauc"]].to_numpy(dtype=float)).all()
    return None if finite else "a measure is not finite"


def tally_e252(csv_dir: Path) -> tuple[str, int]:
    """The report and its exit code: 3, with the coverage only, while one of the 117 units cannot be read."""
    paths = {(v, s): csv_dir / f"{v}_s{s}.csv" for v, s in units_e252()}
    missing = {unit: why for unit, path in paths.items() if (why := _unit_problem(path, *unit))}
    rows = []
    for name in GROUPS.values():
        mine = [unit for unit in paths if GROUPS[level_of(unit[0])] == name]
        rows.append([name, f"{sum(unit not in missing for unit in mine)} / {len(mine)}"])
    out = ["## Coverage", "", markdown(["group", "units"], rows), ""]
    if missing:
        out += [f"**Not read:** {len(paths) - len(missing)} / {len(paths)} units; no score is shown until all exist. Not there: "
                + ", ".join(f"{v} {s} ({why})" for (v, s), why in missing.items()) + "."]
        return "\n".join(out), 3
    read = pd.concat([pd.read_csv(path) for path in paths.values()], ignore_index=True)
    out += ["Median over the group's variants of the mean B2 − method (positive: B2's fill reads better; every measure is "
            "higher-is-better), then B2 better / none / worse by the per-variant Nadeau–Bengio 95% interval over 15 (seed, fold) "
            "pairs at test/train 1/4 · the same at 2/7. Descriptive, no call. ReMasker: numerical tables only, not on MIMIC, so "
            "its medians run over fewer variants.", ""]
    groups = read["variant"].map(lambda v: GROUPS[level_of(v)])
    for name in GROUPS.values():
        scenario = read[groups == name]
        out += [f"## {name} ({scenario['variant'].nunique()} variants)", ""]
        out += [markdown(["B2 against", "variants", *(f"{learner} {measure}" for learner, measure in MEASURES)],
                         [[method, str(scenario.loc[scenario["method"] == method, "variant"].nunique()),
                           *(_tally_cell(scenario, method, learner, measure, RATIOS) for learner, measure in MEASURES)]
                          for method in STAGES["e252"] if method != "b2" and method in set(scenario["method"])]), ""]
    return "\n".join(out), 0


def _nudge(value: object, kind: object, by: float, swap: bool = False) -> object:
    """A number moved by ``by``; a category kept, or with ``swap`` changed ("hi" and "lo" trade, others go unknown)."""
    if kind == NUMERICAL:
        return float(str(value)) + by
    return {"hi": "lo", "lo": "hi"}.get(str(value), "nope") if swap else value


def _expect_failure(label: str, call: Any) -> None:
    try:
        call()
    except ValueError:
        return
    raise AssertionError(f"selftest: {label} was not refused")


def selftest() -> None:
    """Fabricated numerical, mixed and categorical tables through ``fold_unit``: the fold join on a shuffled fill
    file, the coverage assertion, the checks refusing a corrupted fill, ARI 1 for the truth, and the tally."""
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    n = 150
    signal = rng.normal(size=(n, 3))
    label = pd.Series(np.digitize(signal[:, 0] + signal[:, 1], [-0.5, 0.5]), name="class").astype(str)
    shapes = {"numerical": (["a", "b", "c", "d"], []), "mixed": (["a", "b"], ["u", "v"]), "categorical": ([], ["u", "v", "w"])}
    for name, (numerical, categorical) in shapes.items():
        complete = pd.DataFrame({column: signal[:, i % 3] + 0.3 * rng.normal(size=n) for i, column in enumerate(numerical)})
        for i, column in enumerate(categorical):
            complete[column] = np.where(signal[:, i % 2] > 0, "hi", "lo") if i < 2 else rng.choice(["x", "y", "z"], size=n)
        complete["class"] = label
        variant = complete.copy()
        features = [*numerical, *categorical]
        variant[features] = variant[features].mask(rng.random((n, len(features))) < 0.4)
        whole = PreparedDataset(frame=variant, label_column="class", categorical_columns=categorical,
                                numerical_columns=numerical, label_classes=sorted(set(label)), source_path=Path("x"),
                                splits_path=Path("y"), raw_numerical=variant[numerical].copy() if numerical else None)
        fold = build_folds(variant, "class", 5, 7001)[0]
        prepared = fold_scaled(whole, fold)
        truth = truth_frame(complete, prepared)
        test = prepared.frame.drop(columns=["class"]).iloc[np.asarray(fold.test_indices)].reset_index(drop=True)
        rows, columns = np.nonzero(test.isna().to_numpy())
        kinds = [NUMERICAL if test.columns[j] in numerical else CATEGORICAL for j in columns]
        at = truth.to_numpy(dtype=object)[np.asarray(fold.test_indices)[rows], columns]
        actual = [float(np.float32(a)) if kind == NUMERICAL else a for a, kind in zip(at, kinds)]
        order = rng.permutation(len(rows))  # the ledger is not row-major; the join must not care
        ledger = pd.DataFrame({"row": rows, "column": test.columns[columns], "kind": kinds, "population": "induced",
                               "actual": actual, "imputed": [_nudge(a, kind, 0.1) for a, kind in zip(actual, kinds)]}
                              ).iloc[order].reset_index(drop=True)
        train = prepared.frame.drop(columns=["class"]).iloc[np.asarray(fold.train_indices)].reset_index(drop=True)
        naive = mean_mode_baselines(train, numerical, categorical)
        knn = KnnImputer(numerical, categorical, n_neighbors=10)
        mean_mode = MeanModeImputer(numerical, categorical)
        knn.fit(train)
        mean_mode.fit(train)
        fills = fold_fills([knn, mean_mode], test, ledger)

        def score(fill: pd.Series) -> dict[str, float]:
            return dict(score_cells(ledger[KEYS].assign(imputed=fill.tolist()), naive).metrics)

        logged = pd.Series({f"{P}/impute_score": score(ledger["imputed"])["impute_score"],
                            f"{P}/baseline/knn10/impute_score": score(fills["knn10"])["impute_score"],
                            **{f"{P}/baseline/{NAIVE}/{m}": v for m, v in score(fills[NAIVE]).items() if m in ("mae_num_z", "acc_cat")}})
        tabpfn = ledger[KEYS].assign(tabpfn=np.array([_nudge(a, kind, -0.2) for a, kind in zip(ledger["actual"], ledger["kind"])], dtype=object))
        offline = pd.Series({f"{P}/baseline/tabpfn/impute_score": score(tabpfn["tabpfn"])["impute_score"]})
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "f.csv"
            tabpfn.sample(frac=1.0, random_state=1).assign(fold=1)[["fold", *KEYS, "tabpfn"]].to_csv(path, index=False, na_rep="nan")
            table = read_fills(path)
        methods = ("truth", NAIVE, "knn10", "b2", "tabpfn")

        def unit(led: pd.DataFrame = ledger, tab: pd.DataFrame = table) -> list[dict[str, object]]:
            return fold_unit(prepared, complete, fold, led, logged, {"tabpfn": (tab, offline)}, methods, 7001, 3)

        def broken(frame: pd.DataFrame, column: str) -> pd.DataFrame:
            frame = frame.copy()
            frame[column] = [_nudge(frame[column].iloc[0], frame["kind"].iloc[0], 1.0, swap=True), *frame[column].iloc[1:]]
            return frame

        found = pd.DataFrame(unit())
        assert len(found) == 4 * len(methods), name
        assert (found.query("method == 'truth' and learner == 'kmeans'")["ari"] == 1.0).all(), name
        assert found.query("learner != 'kmeans'")[["f1", "prauc"]].notna().all().all(), name
        _expect_failure(f"{name}: a ledger missing a gap", lambda: unit(led=ledger.iloc[1:]))
        _expect_failure(f"{name}: a fill file missing a cell", lambda: unit(tab=table.iloc[1:]))
        _expect_failure(f"{name}: a fill file whose actual is not the truth", lambda: unit(tab=broken(table, "actual")))
        _expect_failure(f"{name}: a corrupted B2 fill", lambda: unit(led=broken(ledger, "imputed")))
        _expect_failure(f"{name}: a corrupted TabPFN fill", lambda: unit(tab=broken(table, "tabpfn")))
        # E252 reads the classics' fills instead of refitting them: the same rows, and the same refusals
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "classics.csv"
            fills.assign(fold=1, knn5="0")[["fold", *KEYS, "knn5", "knn10"]].sample(frac=1.0, random_state=2).to_csv(path, index=False, na_rep="nan")
            stored = read_fills(path)

        def unit_from_files(tab: pd.DataFrame) -> pd.DataFrame:
            files = {"knn10": (tab, logged), "tabpfn": (table, offline)}
            return pd.DataFrame(fold_unit(prepared, complete, fold, ledger, logged, files, methods, 7001, 3))

        order_by = ["learner", "method"]
        pd.testing.assert_frame_equal(unit_from_files(stored).sort_values(order_by, ignore_index=True),
                                      found.sort_values(order_by, ignore_index=True), check_exact=True)
        _expect_failure(f"{name}: a corrupted classic's file", lambda: unit_from_files(broken(stored, "knn10")))
        _expect_failure(f"{name}: a classic's file missing a cell", lambda: unit_from_files(stored.iloc[1:]))
        print(f"selftest {name}: join, coverage, checks and ARI ok", flush=True)
    tallied: list[dict[str, object]] = []
    for v, made_up in enumerate(("t1_60nan", "t2_60nan", "t3_60nan")):
        for seed in SEEDS:
            for k in range(1, 6):
                jitter = 0.001 * ((seed + k) % 3)
                for method, value in (("b2", 0.8 + jitter), ("knn10", 0.7 + jitter * (v + 1)), ("ice", 0.8 + jitter)):
                    tallied += [{"variant": made_up, "seed": seed, "fold": k, "block": 1, "level": "60nan", "method": method,
                              "learner": learner, "f1": value, "prauc": value, "ari": value} for learner in (*LEARNERS, "kmeans")]
    text = tally_frame(pd.DataFrame(tallied), ["knn10", "ice"])
    assert "| knn10 | +0.0990 (3/0/0)" in text and "| ice | +0.0000 (0/3/0)" in text, text
    with tempfile.TemporaryDirectory() as scratch:
        new, old = Path(scratch) / "new", Path(scratch) / "old"
        key = f"{P}/baseline/tabpfn/impute_score"
        for directory, scale in ((new, 1.0), (old, 1.01)):
            directory.mkdir()
            for item in ("wdbc_60nan", "vehicle_60nan", "letter_80nan"):
                values = [0.5 * scale * (k if item != "letter_80nan" else 1) for k in range(1, 6)]
                if item == "vehicle_60nan" and directory == new:
                    values[2] = float("nan")
                pd.DataFrame({"fold": range(1, 6), key: values}).to_csv(directory / f"{item}_s7001.csv", index=False)
        (old / "letter_80nan_s7001.csv").unlink()
        text = drift("tabpfn", [("wdbc_60nan", 7001), ("vehicle_60nan", 7001), ("letter_80nan", 7001)], lambda v: new, old)
    assert "| 1 | 5 | 9.90e-03 | 9.90e-03 |" in text and "| 2 | 4 | 9.90e-03 | 9.90e-03 |" in text, text
    assert "vehicle_60nan_s7001 (4 of 5 folds), letter_80nan_s7001 (no pair)" in text and "3 items expected" in text, text
    print("selftest tally and drift ok")
    _selftest_e252()
    print("selftest e252 ok\nselftest passed")


def _selftest_one_unit(root: Path) -> None:
    """One mixed-table unit (no ReMasker) with every input in place: coverage counts it and stops counting what a missing
    piece spoils, and ``run`` hands each fold the ledger, record and fills of its own, writing under E252's root only."""
    here = sys.modules[__name__]
    item = Item("cmc_20nan", 7001, 1)
    run_dir = root / B2_ARMS[1] / item.name / "results" / item.variant / "20261223_000000"
    records = {"classics": run_dir / "metrics" / "raw_fold_metrics.csv", **{m: root / "e238-panel" / m / f"{item.name}.csv" for m in ("tabpfn", "macode")}}
    methods = {"classics": ("knn10", "hgb", "missforest", "ice"), "tabpfn": ("tabpfn",), "macode": ("macode",)}
    ledger = run_dir / "imputation" / "imputation_fold_4_cells.csv"
    for home, names in methods.items():
        fills = root / "e238-panel" / home / "fills"
        for directory in (fills, records[home].parent, ledger.parent):
            directory.mkdir(parents=True, exist_ok=True)
        keys = [f"{P}/baseline/{name}/impute_score" for name in names] + ([f"{P}/impute_score"] if home == "classics" else [])
        pd.DataFrame({"fold": [3, 1, 5, 2, 4], **{key: [0.3, 0.1, 0.5, 0.2, 0.4] for key in keys}}).to_csv(records[home], index=False)
        for k in FOLDS:
            pd.DataFrame({"fold": k, **dict.fromkeys(KEYS, "0"), "kind": NUMERICAL, **dict.fromkeys(names, f"{k}.5")}, index=[0]).to_csv(
                fills / f"{item.name}_fold{k}.csv", index=False)
            (run_dir / "imputation" / f"imputation_fold_{k}_cells.csv").touch()
    for name in ("cv_summary.json", "per_column_imputation.csv"):
        (run_dir / "metrics" / name).touch()
    with patch.object(here, "units_e252", lambda: [(item.variant, item.seed)]):
        text, ready = input_coverage(root)
        assert ready and text.count("| 1 / 1 |") == 8 and "remasker" not in text, text
        for path, spoilt in ((ledger, 8), (records["tabpfn"], 1), (records["classics"], 8), (root / "e238-panel" / "classics" / "fills" / f"{item.name}_fold2.csv", 4)):
            kept = path.read_bytes()
            path.unlink()
            text, ready = input_coverage(root)
            assert not ready and text.count("| 0 / 1 |") == spoilt, (path, text)
            path.write_bytes(kept)
        kept = records["macode"].read_bytes()
        pd.read_csv(records["macode"]).iloc[1:].to_csv(records["macode"], index=False)  # a fold short
        assert "Missing, macode: cmc_20nan_s7001." in input_coverage(root)[0]
        records["macode"].write_bytes(kept)

    calls: list[tuple[float, dict[str, tuple[float, float]], tuple[str, ...]]] = []

    def fake_unit(prepared: object, sibling: object, fold: object, ledger: object, logged: pd.Series,
                  files: Mapping[str, tuple[pd.DataFrame, pd.Series]], methods: tuple[str, ...], seed: int, n_classes: int) -> list[dict[str, object]]:
        assert (fold, ledger, seed, n_classes) == (len(calls) + 1, (run_dir, len(calls) + 1), 7001, 2)
        calls.append((float(logged[f"{P}/impute_score"]), {m: (float(table[m].iloc[0]), float(record[f"{P}/baseline/{m}/impute_score"]))
                                                           for m, (table, record) in files.items()}, methods))
        return [{"method": m} for m in methods]

    whole = argparse.Namespace(frame=pd.DataFrame({"class": [0, 1]}), label_column="class")
    threads = missforest.THREADS
    with (patch.multiple(here, DEFAULT_ROOT=root, E252_OUT=root / "e252", OUT=root / "e238", fold_unit=fake_unit, prepare_dataset=lambda spec: whole,
                         load_complete_sibling=lambda spec: whole.frame, build_folds=lambda *args: range(1, 6), fold_scaled=lambda dataset, fold: dataset,
                         _ledger=lambda run_dir, k: (run_dir, k)), contextlib.redirect_stdout(io.StringIO())):
        run(item.variant, item.seed, "e252")
    missforest.THREADS = threads
    read_from_files = [m for names in methods.values() for m in names]
    assert calls == [(k / 10, dict.fromkeys(read_from_files, (k + 0.5, k / 10)), ("truth", *CLASSICS, "b2", "tabpfn", "macode")) for k in FOLDS], calls
    written = pd.read_csv(root / "e252" / "csv" / f"{item.name}.csv")
    assert len(written) == 5 * 9 and not (root / "e238").exists() and (written["variant"] == item.variant).all(), written

    # the read is refused while the code differs from the commit, whatever the units
    with (patch.multiple(here, E252_OUT=root / "nowhere", provenance=lambda argv: ("# t\n\nRead now, 4 processes.", "not committed")),
          contextlib.redirect_stdout(io.StringIO()) as shown):
        try:
            main(["tally", "e252"])
        except SystemExit as stop:
            assert stop.code == "read refused: not committed" and not shown.getvalue(), stop
        else:
            raise AssertionError("selftest: uncommitted code was not refused")


def _selftest_e252() -> None:
    """The files' roots, what coverage asks of a unit, one pass of ``run``, and the tally on 117 fabricated units whose
    gaps to B2 are set by hand."""
    assert B2_ARM == B2_ARMS  # another arm's own ledgers and record would pass every check
    with tempfile.TemporaryDirectory() as scratch:
        root, run_dir = Path(scratch), Path(scratch) / "run"
        item = Item("letter_marf_60nan", 7001, 3)
        homes = {"tabpfn": "e238-panel/tabpfn", "remasker": "e238-slurm-letter/remasker", "macode": "e238-offline/macode",
                 "hgb": "e238-panel/classics"}
        for home in (*homes.values(), "e238-offline/tabpfn"):
            (root / home / "fills").mkdir(parents=True)
            for k in FOLDS if home != "e238-offline/tabpfn" else (1, 2):  # an unfinished set is never used
                (root / home / "fills" / f"{item.name}_fold{k}.csv").touch()
        records = {m: root / home / f"{item.name}.csv" for m, home in homes.items() if m != "hgb"}
        records["hgb"] = run_dir / "metrics" / "raw_fold_metrics.csv"
        assert e252_files(item, ("truth", NAIVE, "b2", *homes), run_dir, root) == {
            m: (root / home / "fills", records[m]) for m, home in homes.items()}
        try:
            e252_files(Item("letter_marf_60nan", 7002, 3), ["hgb"], run_dir, root)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("selftest: absent fills were not refused")
        text, ready = input_coverage(root)  # no B2 run at all
        assert not ready and "| b2 | 0 / 117 |" in text and "| remasker | 0 / 84 |" in text, text
        _selftest_one_unit(root / "one")

        # 15 differences whose mean is just inside the 1/4 margin, between the two margins, just outside the 2/7 one (t
        # quantile 2.1448, 14 df): none at both ratios, better at 1/4 only, better at both.
        noise = np.tile([-1.0, 1.0, -1.0, 1.0, 0.0], 3)
        quarter, sevenths = (noise.std(ddof=1) * 2.1448 * np.sqrt(1 / 15 + ratio) for ratio in (1 / 4, 2 / 7))
        inside, edge, outside = (0.01 * (noise + mean) for mean in (0.99 * quarter, (quarter + sevenths) / 2, 1.01 * sevenths))
        knn = {"MAR": 0.1, "MIMIC": 0.2, "20nan": 0.3, "40nan": 0.4}
        seen: dict[str, int] = {}
        for variant, seed in units_e252():
            group = GROUPS[level_of(variant)]
            place = [v for v, s in units_e252() if s == seed and GROUPS[level_of(v)] == group].index(variant)
            seen[group] = seen.get(group, 0) + 1
            rows = []
            for k in FOLDS:
                pair = 5 * SEEDS.index(seed) + k - 1
                gap = {"truth": -0.1, "knn10": knn[group], "ice": float(edge[pair]), "hgb": float(outside[pair]), NAIVE: float(inside[pair]), "missforest": 0.01 * (place + 1) ** 2,
                       "tabpfn": {0: 0.05, 1: -0.05, 2: -0.05}.get(place, 0.0)}  # B2 minus the method
                for method in methods_of("e252", variant):
                    for learner in (*LEARNERS, "kmeans"):
                        score = {m: 0.5 - gap.get(method, 0.0) for m in ("f1", "prauc", "ari")}
                        if (method, learner) == ("macode", "mlp"):
                            score["prauc"] = 0.25
                        for absent in (("f1", "prauc") if learner == "kmeans" else ("ari",)):
                            score[absent] = float("nan")
                        rows.append({"variant": variant, "seed": seed, "fold": k, "method": method, "learner": learner, **score})
            pd.DataFrame(rows).to_csv(root / f"{variant}_s{seed}.csv", index=False)
        assert seen == {"MAR": 12, "MIMIC": 9, "20nan": 48, "40nan": 48}
        text, code = tally_e252(root)
        sections = {part.split(" ", 1)[0]: part for part in text.split("\n## ")}
        n = {"MAR": 4, "MIMIC": 3, "20nan": 16, "40nan": 16}
        # medians of 0.01 * i^2 over i = 1..n: (4 + 9) / 2, 4, (64 + 81) / 2
        middle = {"MAR": "+0.0650", "MIMIC": "+0.0400", "20nan": "+0.7250", "40nan": "+0.7250"}
        ties = {"MAR": "-0.0250", "MIMIC": "-0.0500", "20nan": "+0.0000", "40nan": "+0.0000"}

        def line(method: str, count: int, *cells: str) -> str:
            return f"| {method} | {count} | " + " | ".join(cells * 7 if len(cells) == 1 else cells) + " |"

        assert code == 0, text
        for group, m in n.items():
            won, lost, even = f"({m}/0/0)", f"(0/0/{m})", f"+0.0000 (0/{m}/0) · (0/{m}/0)"
            mixed = f"(1/{m - 3}/2)"
            expected = [line("truth", m, f"-0.1000 {lost} · {lost}"), line("knn10", m, f"{knn[group]:+.4f} {won} · {won}"),
                        line("ice", m, f"{edge.mean():+.4f} {won} · (0/{m}/0)"), line("hgb", m, f"{outside.mean():+.4f} {won} · {won}"),
                        line(NAIVE, m, f"{inside.mean():+.4f} (0/{m}/0) · (0/{m}/0)"), line("missforest", m, f"{middle[group]} {won} · {won}"),
                        line("tabpfn", m, f"{ties[group]} {mixed} · {mixed}"),
                        line("macode", m, even, even, even, f"+0.2500 {won} · {won}", even, even, even)]
            if group != "MIMIC":
                r = {"MAR": 4, "20nan": 12, "40nan": 12}[group]
                expected.append(line("remasker", r, f"+0.0000 (0/{r}/0) · (0/{r}/0)"))
            assert f"{group} ({m} variants)" in sections[group], text
            for one in expected:
                assert one in sections[group], (one, sections[group])
        assert "| remasker |" not in sections["MIMIC"] and "| b2 |" not in text, text

        path = root / "mimic-wide-donor_tmatch_20nan_s7002.csv"
        good = pd.read_csv(path)
        for bad, why in ((None, "missing"), (good.iloc[:-1], "incomplete"), (pd.concat([good.iloc[1:], good.iloc[[1]]]), "incomplete"),
                         (good.assign(seed=7001), "incomplete"), (good.assign(variant="mimic-sofa-donor_tmatch_20nan"), "incomplete"),
                         (good.assign(prauc=good["prauc"].where(good.index != 0)), "a measure is not finite")):
            path.unlink()
            if bad is not None:
                bad.to_csv(path, index=False)
            text, code = tally_e252(root)
            assert code == 3 and "| MIMIC | 8 / 9 |" in text and "116 / 117 units" in text, text
            assert f"mimic-wide-donor_tmatch_20nan 7002 ({why})" in text and "+0." not in text and "knn10" not in text, text
            good.to_csv(path, index=False)


def main(argv: list[str]) -> None:
    if argv[:1] == ["--selftest"]:
        selftest()
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("units")
    listing.add_argument("--stage", choices=tuple(STAGES), default="preview")
    commands.add_parser("coverage")  # E252's
    one = commands.add_parser("run")
    one.add_argument("variant")
    one.add_argument("seed", type=int)
    one.add_argument("--stage", choices=tuple(STAGES), default="preview")
    one.add_argument("--methods", help=argparse.SUPPRESS)  # comma list, written under <stage>-subset/
    read = commands.add_parser("tally")
    read.add_argument("stage", choices=tuple(STAGES))
    args = parser.parse_args(argv)
    if args.command == "units":
        print("\n".join(f"{variant} {seed}" for variant, seed in (units_e252() if args.stage == "e252" else units())))
    elif args.command == "coverage":
        inputs, ready = input_coverage(DEFAULT_ROOT)
        ended = [f"{v} {s}" for v, s in units_e252() if (E252_OUT / "csv" / f"{v}_s{s}.csv").exists()]
        print(f"{inputs}\n\nE252 units with a CSV: {len(ended)} / {len(units_e252())}")
        raise SystemExit(0 if ready and len(ended) == len(units_e252()) else 3)
    elif args.command == "run":
        only = args.methods.split(",") if args.methods else None
        if only is not None and not set(only) <= set(STAGES["preview"]) | set(STAGES["full"]):
            raise SystemExit(f"unknown method in {args.methods}")
        run(args.variant, args.seed, args.stage, only)
    elif args.stage == "e252":
        head, refused = provenance(["e238_downstream.py", *argv])
        if refused:
            raise SystemExit(f"read refused: {refused}")
        # the panel's "Read <when> from commit <c>, command <argv>, <n> processes." without its own title and pool size
        origin = head.split("\n\n", 1)[1].rsplit(", ", 1)[0]
        text, code = tally_e252(E252_OUT / "csv")
        print(f"# E252: the short downstream reading on MAR, MIMIC transplants and MCAR 20/40nan (ticket 126)\n\n{origin}.\n\n{text}")
        raise SystemExit(code)
    else:
        tally(args.stage)


if __name__ == "__main__":
    main(sys.argv[1:])
