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
import socket  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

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
from scripts.explore.report import DEFAULT_ROOT, finished_runs, nadeau_bengio_interval  # noqa: E402
from src.embedder import as_category_strings  # noqa: E402
from src.training import missforest  # noqa: E402
from src.training.data import build_folds, fold_scaled, in_variant_dtypes, load_complete_sibling, prepare_dataset  # noqa: E402
from src.training.imputation_baselines import BaselineImputer, GradientBoostingImputer, KnnImputer, MeanModeImputer  # noqa: E402
from src.training.imputation_metrics import CATEGORICAL, NUMERICAL, mean_mode_baselines, score_cells  # noqa: E402
from src.training.linear_baselines import IceImputer  # noqa: E402
from src.training.missforest import MissForestImputer  # noqa: E402
from src.training.types import DatasetSpec, FoldSplit, PreparedDataset  # noqa: E402

OUT = Path(os.environ.get("E238_DOWNSTREAM_OUT", "/scratch/diogoneiss/explore/e238-offline/downstream"))
OFFLINE = Path("/scratch/diogoneiss/explore/e238-offline")
SLURM_LETTER = Path("/scratch/diogoneiss/explore/e238-slurm-letter")
E236_OFFLINE = Path("/scratch/diogoneiss/explore/e236-offline")  # E236's recorded TabPFN and ReMasker scores
THREADS = int(os.environ.get("IMPUTER_THREADS", "4"))
B2_ARM = {1: "e237-b1-b2", 2: "e236-b2-b2", 3: "e237-b3-b2"}
LEVELS = {1: ("60nan", "80nan"), 2: ("60nan", "80nan"), 3: ("probit_60nan",)}
# shortcut: cost order by rows x columns (splice first: hgb on 60 categorical columns), not measured; re-rank if a lane idles
DEAREST = ("splice", "letter", "texture", "pendigits", "wall-robot-navigation", "churn", "mfeat-zernike",
           "steel-plates-fault", "segment", "biodeg", "wdbc", "vehicle", "cmc", "climate-model-simulation-crashes",
           "tic-tac-toe", "diabetes")
CLASSICS = (NAIVE, "knn10", "hgb", "missforest", "ice")
GPU = ("tabpfn", "remasker", "macode")
STAGES = {"preview": ("truth", *CLASSICS, "b2", "tabpfn"), "full": ("truth", "b2", "remasker", "macode")}
DRIFT = {"preview": "tabpfn", "full": "remasker"}  # the refit whose drift from E236 each read reports
LEARNERS = ("logistic", "mlp", "forest")
MEASURES = (*((learner, measure) for learner in LEARNERS for measure in ("f1", "prauc")), ("kmeans", "ari"))
P = "impute/induced"


def block_of(variant: str) -> int:
    return 1 if table_of(variant) in PRIMARY else 3 if level_of(variant) == "probit_60nan" else 2


def units() -> list[tuple[str, int]]:
    tables = {1: PRIMARY, 2: SECONDARY, 3: SECONDARY}
    found = [(f"{table}_{level}", seed) for block, levels in LEVELS.items() for table in tables[block]
             for level in levels for seed in SEEDS]
    assert len(found) == 108 and set(map(table_of, (v for v, _ in found))) == set(DEAREST)
    return sorted(found, key=lambda unit: (DEAREST.index(table_of(unit[0])), unit[0], unit[1]))


def methods_of(stage: str, variant: str) -> tuple[str, ...]:
    return tuple(m for m in STAGES[stage] if m != "remasker" or numerical_only(table_of(variant)))


def gpu_root(method: str, variant: str) -> Path:
    """Where a GPU method's offline CSV and its ``fills/`` live: one root per unit, so a score and its fills are one fit."""
    if method != "remasker":
        return OFFLINE / method
    if block_of(variant) == 1:
        return OFFLINE / "remasker-b1"
    return SLURM_LETTER / "remasker" if table_of(variant) == "letter" else OFFLINE / "remasker"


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
    ``files`` holds each GPU method's fill table and its offline CSV row for this fold."""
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
        IceImputer(numerical, categorical)) if imputer.name in methods]
    for imputer in classics:
        imputer.fit(train)
    if classics:
        table = fold_fills(classics, test, ledger)
        fills |= {imputer.name: table[imputer.name].to_numpy(dtype=object) for imputer in classics}
    for method in (m for m in GPU if m in methods):
        fills[method] = joined(ledger, files[method][0], method, truth_at)
    for method, fill in fills.items():
        check(method, ledger, fill, naive, files[method][1] if method in GPU else logged)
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
    path = OUT / (stage if only is None else f"{stage}-subset") / "csv" / f"{variant}_s{seed}.csv"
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
    offline = {m: dict(pd.read_csv(gpu_root(m, variant) / f"{variant}_s{seed}.csv").set_index("fold").iterrows())
               for m in GPU if m in methods}
    rows: list[dict[str, object]] = []
    for k, fold in enumerate(build_folds(whole.frame, whole.label_column, 5, seed), start=1):
        files = {m: (read_fills(gpu_root(m, variant) / "fills" / f"{variant}_s{seed}_fold{k}.csv"), offline[m][k]) for m in offline}
        found = fold_unit(fold_scaled(whole, fold), sibling, fold, _ledger(run_dir, k), raw[k], files, methods, seed, n_classes)
        rows += [{"variant": variant, "seed": seed, "fold": k, "block": block, "level": level_of(variant)} | row for row in found]
        print(f"fold {k}: checks passed ({', '.join(m for m in methods if m != 'truth')})", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    pd.DataFrame(rows).assign(host=socket.gethostname(), threads=f"blas=4 missforest={THREADS} forest=4").to_csv(partial, index=False)
    partial.rename(path)
    print(f"DONE {path}", flush=True)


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
            cells = []
            for learner, measure in MEASURES:
                side = scenario[scenario["learner"] == learner].set_index(["variant", "seed", "fold"])
                paired = pd.concat([side.loc[side["method"] == "b2", measure], side.loc[side["method"] == method, measure]],
                                   axis=1, keys=["b2", "other"], join="inner").dropna()
                means, calls = [], []
                for _, group in paired.groupby(level="variant"):
                    mean, low, high = nadeau_bengio_interval(group["b2"] - group["other"])
                    means.append(mean)
                    calls.append("better" if low > 0 else "worse" if high < 0 else "none")
                cells.append(f"{np.median(means):+.4f} ({calls.count('better')}/{calls.count('none')}/{calls.count('worse')})"
                             if means else "—")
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
    print("selftest tally and drift ok\nselftest passed")


def main(argv: list[str]) -> None:
    if argv[:1] == ["--selftest"]:
        selftest()
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("units")
    one = commands.add_parser("run")
    one.add_argument("variant")
    one.add_argument("seed", type=int)
    one.add_argument("--stage", choices=tuple(STAGES), default="preview")
    one.add_argument("--methods", help=argparse.SUPPRESS)  # comma list, written under <stage>-subset/
    read = commands.add_parser("tally")
    read.add_argument("stage", choices=tuple(STAGES))
    args = parser.parse_args(argv)
    if args.command == "units":
        print("\n".join(f"{variant} {seed}" for variant, seed in units()))
    elif args.command == "run":
        only = args.methods.split(",") if args.methods else None
        if only is not None and not set(only) <= set(STAGES["preview"]) | set(STAGES["full"]):
            raise SystemExit(f"unknown method in {args.methods}")
        run(args.variant, args.seed, args.stage, only)
    else:
        tally(args.stage)


if __name__ == "__main__":
    main(sys.argv[1:])
