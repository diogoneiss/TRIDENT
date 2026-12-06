"""E209 (imputation-protocol/96): where on categorical columns does the default decoder lose? Descriptive, no call.

    uv run --python 3.11 python -B scripts/experiments/categorical_strata.py --units        # "<command> <arg> [<seed>]" lines
    uv run --python 3.11 python -B scripts/experiments/categorical_strata.py --lanes 4      # "<lane> <command> <arg> [<seed>]"
    OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T \\
      uv run --python 3.11 python -B scripts/experiments/categorical_strata.py run <variant> <seed>
    ... categorical_strata.py determined <table>               # once per table, on the complete sibling
    ... categorical_strata.py calibration <variant> <seed>     # beside: E188's KR ledgers, calibrated against not
    uv run --python 3.11 python -B scripts/experiments/categorical_strata.py --check        # files, joins, gates; no score
    uv run --python 3.11 python -B scripts/experiments/categorical_strata.py --tally        # descriptive tables, no verdict
    uv run --python 3.11 python -B scripts/experiments/categorical_strata.py --selftest     # fabricated data only

An extension of E61 (``categorical_deficit.py``, ticket 16) on the development tables only, ``kr-vs-kp`` and
``credit-g`` at 20–80nan, seeds 101/202/303, five folds. CPU only, on gorgona8, offline; nothing is written to the
store. Per fold, on the induced categorical cells:

- **The decoder's fills** are E184's K-arm ledgers: the run's headline (K at 20nan, KC from 40nan, ADR 0027). Gate:
  the ledger's fold ``impute_score`` equals the run's ``impute/induced/impute_score``.
- **TabPFN's and missForest's fills** are E174's per-cell files (``cells/`` ``tabpfn``, ``cells-mf/`` ``missforest``),
  joined by (row, column); their cell sets must equal the ledger's. missForest's drift against the run's logged
  missforest score is recorded, not gated (a different refit). E174's ``model`` column (H) is not read.
- **The other baselines** (mean_mode, knn5, knn10, hgb, lgbm, condexp, softimpute, ice) are refitted on the fold's
  training rows as ``metric_panel.main`` refits them. Gate: each refit's fold ``impute_score`` over all induced cells
  equals the run's logged ``impute/induced/baseline/<name>/impute_score`` within ``GATE_TOL``.

``run`` writes per-class rows (a column's rows sum to its per-column numbers: cells, correct and predicted counts per
method, the training fold's class share, cardinality, mode share and entropy) and a gate file carrying only drifts
and the thread setting it ran under (read from the environment, which must be set before numpy loads). The thread
setting is picked by the gate in the smoke, never by results. A NaN drift counts as a miss. ``--tally`` drops a
method from a table where it fails its gate on any fold (and says so); ``--check`` and ``--tally`` refuse if a unit
is missing or cut, if the decoder's gate fails on the primary read, or if the run units ran under mixed thread
settings. On the beside (calibration) read a miss drops that table's lines only. Each unit's rows file is written
before its gate file, both renamed into place, so a gate file marks a complete unit.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.training import lightgbm_baseline, missforest  # noqa: E402
from src.training.data import build_folds, load_complete_sibling, prepare_dataset  # noqa: E402
from src.training.imputation_baselines import BaselineImputer, fit_baseline_imputers  # noqa: E402
from src.training.imputation_metrics import CATEGORICAL, NUMERICAL, mean_mode_baselines, score_cells  # noqa: E402
from src.training.lightgbm_baseline import fit_lightgbm_imputers  # noqa: E402
from src.training.linear_baselines import fit_linear_imputers  # noqa: E402
from src.training.types import DatasetSpec  # noqa: E402

K_RESULTS = Path("/scratch/diogoneiss/trident-2026-11-19-sliced-loss/results")  # E184, gorgona8
E174 = Path("/scratch/diogoneiss/trident-2026-11-10-hybrid-thesis-seeds")  # cells/ and cells-mf/
KR_RESULTS = Path("/scratch/diogoneiss/trident-2026-11-23-uncalibrated-utility/results")  # E188's KR runs
OUT = Path(os.environ.get("STRATA_OUT", "/scratch2/diogoneiss/trident-2026-12-06-categorical-strata"))  # the smoke writes elsewhere
TABLES: tuple[str, ...] = ("kr-vs-kp", "credit-g")
LEVELS: tuple[int, ...] = (20, 40, 60, 80)
SEEDS: tuple[int, ...] = (101, 202, 303)
CAL_LEVELS: tuple[int, ...] = (40, 60, 80)
CAL_SEEDS: tuple[int, ...] = (2718, 6464, 7272)
CARDINALITY_TABLES: tuple[str, ...] = ("credit-g",)  # kr-vs-kp: 35 binary columns and one ternary, nothing to split
FOLDS = 5
# E182 found refits reproducing the logged score to 3e-6 on gorgona8 (except knn5, knn10 and ice on kr-vs-kp).
GATE_TOL = 1e-5
# n_jobs of lightgbm and of missforest's module (ICE subclasses it); metric_panel's 4 unless the smoke's gate says 8.
POOL_THREADS = int(os.environ.get("STRATA_POOL_THREADS", "4"))
FITTERS: Sequence[Callable[[pd.DataFrame, Sequence[str], Sequence[str]], list[BaselineImputer]]] = (
    fit_baseline_imputers, fit_lightgbm_imputers, fit_linear_imputers,
)
METHODS = ("tabpfn", "missforest", "mean_mode", "knn5", "knn10", "hgb", "lgbm", "condexp", "softimpute", "ice")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
# The determinedness oracle's model, fixed: a property of the complete table, not of any fold.
ORACLE_ITER, ORACLE_RATE, ORACLE_SEED = 200, 0.1, 0

Folds = list[tuple[np.ndarray, np.ndarray]]
Loaded = tuple[pd.DataFrame, list[str], list[str], Folds]


def _threads() -> str:
    return ",".join(f"{v.split('_')[0]}={os.environ.get(v, 'unset')}" for v in THREAD_VARS) + f",pool={POOL_THREADS}"


def _load(variant: str, seed: int) -> Loaded:
    """The variant's features (scaled as training saw them), column lists and the run's five folds."""
    dataset = prepare_dataset(DatasetSpec.from_name(variant, None))
    folds = [(np.asarray(f.train_indices), np.asarray(f.test_indices)) for f in build_folds(dataset.frame, dataset.label_column, FOLDS, seed)]
    return dataset.frame.drop(columns=[dataset.label_column]), list(dataset.numerical_columns), list(dataset.categorical_columns), folds


def _load_sibling(table: str) -> tuple[pd.DataFrame, list[str]]:
    """The complete table's features (label dropped: the imputers never see it) and its categorical columns."""
    spec = DatasetSpec.from_name(f"{table}_20nan", None)
    dataset = prepare_dataset(spec)
    sibling = load_complete_sibling(spec)
    if sibling is None:
        raise FileNotFoundError(f"{table}: no complete sibling")
    return sibling.drop(columns=[dataset.label_column]), list(dataset.categorical_columns)


# Rebound by --selftest only, to fabricated data.
LOAD: Callable[[str, int], Loaded] = _load
LOAD_SIBLING: Callable[[str], tuple[pd.DataFrame, list[str]]] = _load_sibling


def _read(path: Path) -> pd.DataFrame:
    # credit-g's category 'none' and any literal 'nan' must stay categories, not NA
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _run_dir(results: Path, variant: str, seed: int, arm: str) -> Path:
    found = sorted(p for p in (results / f"{variant}_s{seed}_{arm}" / variant).glob("*") if p.is_dir())
    if len(found) != 1:
        raise FileNotFoundError(f"{variant} s{seed} {arm}: {len(found)} run directories")
    return found[0]


def _logged(run: Path) -> pd.DataFrame:
    frame = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv")
    if sorted(frame["fold"].tolist()) != list(range(1, FOLDS + 1)):
        raise ValueError(f"{run}: folds {sorted(frame['fold'].tolist())}")
    return frame.sort_values("fold").reset_index(drop=True)


def _at(logged: pd.DataFrame, fold: int, key: str) -> float:
    return float(logged[key].to_numpy(dtype=float)[fold - 1])


def _cells(frame: pd.DataFrame, where: str) -> pd.DataFrame:
    """Typed scored cells: numbers as floats, categories as strings; refuses duplicated (row, column)."""
    if frame.duplicated(["row", "column"]).any():
        raise ValueError(f"{where}: duplicated (row, column)")
    out = frame.reset_index(drop=True).copy()
    out["row"] = out["row"].astype(int)
    numeric = out["kind"] == NUMERICAL
    for name in ("actual", "imputed"):
        out[name] = out[name].astype(object)
        out.loc[numeric, name] = out.loc[numeric, name].astype(float)
    return out


def _ledger(run: Path, fold: int, population: str) -> pd.DataFrame:
    frame = _read(run / "imputation" / f"imputation_fold_{fold}_cells.csv")
    return _cells(frame[frame["population"] == population], f"{run} fold {fold} {population}")


def _join(cells: pd.DataFrame, other: pd.DataFrame, column: str, where: str) -> list[object]:
    """``other``'s fills in ``cells``' order; the (row, column) sets and the categorical actuals must match."""
    other = other.assign(row=other["row"].astype(int))
    if other.duplicated(["row", "column"]).any():
        raise ValueError(f"{where}: duplicated (row, column)")
    merged = cells[["row", "column", "kind", "actual"]].merge(other, on=["row", "column"], how="outer", suffixes=("", "_o"), indicator=True)
    if (merged["_merge"] != "both").any() or len(merged) != len(cells):
        raise ValueError(f"{where}: cell sets differ ({int((merged['_merge'] != 'both').sum())} unmatched)")
    merged = cells[["row", "column", "kind", "actual"]].merge(other, on=["row", "column"], suffixes=("", "_o"))
    cat = (merged["kind"] == CATEGORICAL).to_numpy()
    if not (merged.loc[cat, "actual"].astype(str) == merged.loc[cat, "actual_o"]).all():
        raise ValueError(f"{where}: categorical actuals differ")
    if (merged[column].astype(str) == "").any():
        raise ValueError(f"{where}: an empty {column} fill")
    return [float(g) if k == NUMERICAL else str(g) for g, k in zip(merged[column], merged["kind"])]


def _score(cells: pd.DataFrame, naive: Mapping[str, float | str], fills: Sequence[object] | None = None) -> float:
    scored = cells.copy()
    if fills is not None:
        scored["imputed"] = np.asarray(list(fills), dtype=object)
    return float(score_cells(scored, naive).metrics.get("impute_score", float("nan")))


def _entropy(shares: np.ndarray) -> float:
    shares = shares[shares > 0]
    return float(-(shares * np.log(shares)).sum())


def class_rows(cells: pd.DataFrame, fills: Mapping[str, Sequence[object]], train: pd.DataFrame,
               naive: Mapping[str, float | str]) -> list[dict[str, object]]:
    """Per categorical column and class (the classes in the fold's cells, and the training mode): counts per method."""
    cat = (cells["kind"] == CATEGORICAL).to_numpy()
    part = cells[cat].reset_index(drop=True)
    guesses = {m: np.asarray(f, dtype=object)[cat].astype(str) for m, f in fills.items()}
    rows: list[dict[str, object]] = []
    for column, group in part.groupby("column", sort=True):
        index = group.index.to_numpy()
        actual = group["actual"].astype(str).to_numpy()
        shares = train[column].dropna().astype(str).value_counts(normalize=True)
        mode = str(naive[str(column)])
        common = {"column": column, "cardinality": len(shares), "mode_share": float(shares.max()),
                  "entropy": _entropy(shares.to_numpy(dtype=float)), "column_cells": len(group)}
        for label in sorted(set(actual) | {mode}):
            truth = actual == label
            row: dict[str, object] = {**common, "class": label, "is_mode": label == mode,
                                      "train_share": float(shares.get(label, 0.0)), "cells": int(truth.sum())}
            for method, guess in guesses.items():
                picked = guess[index] == label
                row[f"correct_{method}"] = int((picked & truth).sum())
                row[f"predicted_{method}"] = int(picked.sum())
            rows.append(row)
    return rows


def _gate(unit: str, fold: int, method: str, mine: float, logged: float, gated: bool) -> dict[str, object]:
    return {"unit": unit, "fold": fold, "method": method, "drift": abs(mine - logged), "gated": gated, "threads": _threads()}


def run(variant: str, seed: int) -> None:
    unit = f"{variant}_s{seed}"
    rows_path, gate_path = OUT / "run" / f"{unit}.csv", OUT / "run" / f"{unit}__gate.csv"
    if rows_path.exists() and gate_path.exists():
        print(f"SKIP {unit}", flush=True)
        return
    missforest.THREADS = POOL_THREADS
    lightgbm_baseline.THREADS = POOL_THREADS
    warnings.filterwarnings("ignore")
    started = time.time()
    features, numerical, categorical, folds = LOAD(variant, seed)
    run_dir = _run_dir(K_RESULTS, variant, seed, "K")
    logged = _logged(run_dir)
    rows: list[dict[str, object]] = []
    gates: list[dict[str, object]] = []
    for fold, (train_index, test_index) in enumerate(folds, start=1):
        train = features.iloc[train_index].reset_index(drop=True)
        test = features.iloc[test_index].reset_index(drop=True)
        naive = mean_mode_baselines(train, numerical, categorical)
        cells = _ledger(run_dir, fold, "induced")
        fills: dict[str, Sequence[object]] = {"decoder": list(cells["imputed"])}
        gates.append(_gate(unit, fold, "decoder", _score(cells, naive), _at(logged, fold, "impute/induced/impute_score"), True))
        where = f"{unit} fold {fold}"
        fills["tabpfn"] = _join(cells, _read(E174 / "cells" / unit / f"test_fold_{fold}.csv"), "tabpfn", f"{where} E174 cells")
        fills["missforest"] = _join(cells, _read(E174 / "cells-mf" / unit / f"test_fold_{fold}.csv"), "missforest", f"{where} E174 cells-mf")
        gates.append(_gate(unit, fold, "missforest", _score(cells, naive, fills["missforest"]),
                           _at(logged, fold, "impute/induced/baseline/missforest/impute_score"), False))
        positions = cells["row"].to_numpy(dtype=int)
        columns = test.columns.get_indexer(pd.Index(cells["column"]))
        hidden = np.zeros(test.shape, dtype=bool)
        hidden[positions, columns] = True
        cat = (cells["kind"] == CATEGORICAL).to_numpy()
        for fitter in FITTERS:
            for imputer in fitter(train, numerical, categorical):
                filled = imputer.impute(test, hidden).to_numpy(dtype=object)[positions, columns]
                if pd.isna(filled[cat]).any():
                    raise ValueError(f"{where}: {imputer.name} left a categorical cell empty")
                guesses = [float(g) if k == NUMERICAL else str(g) for g, k in zip(filled, cells["kind"])]
                fills[imputer.name] = guesses
                gates.append(_gate(unit, fold, imputer.name, _score(cells, naive, guesses),
                                   _at(logged, fold, f"impute/induced/baseline/{imputer.name}/impute_score"), True))
        missing = set(METHODS) - set(fills)
        if missing:
            raise ValueError(f"{where}: no fills for {sorted(missing)}")
        for row in class_rows(cells, fills, train, naive):
            rows.append({"variant": variant, "seed": seed, "fold": fold, **row})
    _write(rows, gates, rows_path, gate_path)
    gate = pd.DataFrame(gates)
    print(f"DONE {unit}: {len(rows)} class rows, gate misses {_misses(gate) or 'none'}, threads {_threads()}, "
          f"{time.time() - started:.0f} s", flush=True)


def calibration(variant: str, seed: int) -> None:
    """Beside: E188's KR run, its calibrated (headline) and uncalibrated fills of the same cells, same model."""
    unit = f"{variant}_s{seed}"
    rows_path, gate_path = OUT / "calibration" / f"{unit}.csv", OUT / "calibration" / f"{unit}__gate.csv"
    features, numerical, categorical, folds = LOAD(variant, seed)
    run_dir = _run_dir(KR_RESULTS, variant, seed, "KR")
    logged = _logged(run_dir)
    rows: list[dict[str, object]] = []
    gates: list[dict[str, object]] = []
    for fold, (train_index, _) in enumerate(folds, start=1):
        train = features.iloc[train_index].reset_index(drop=True)
        naive = mean_mode_baselines(train, numerical, categorical)
        cells = _ledger(run_dir, fold, "induced")
        loose = _ledger(run_dir, fold, "induced_uncalibrated").rename(columns={"imputed": "uncalibrated"})
        fills: dict[str, Sequence[object]] = {
            "decoder": list(cells["imputed"]),
            "uncalibrated": _join(cells, loose[["row", "column", "actual", "uncalibrated"]].astype({"actual": str}), "uncalibrated", f"{unit} fold {fold}")}
        gates.append(_gate(unit, fold, "decoder", _score(cells, naive), _at(logged, fold, "impute/induced/impute_score"), True))
        gates.append(_gate(unit, fold, "uncalibrated", _score(cells, naive, fills["uncalibrated"]),
                           _at(logged, fold, "impute/induced/uncalibrated/impute_score"), True))
        for row in class_rows(cells, fills, train, naive):
            rows.append({"variant": variant, "seed": seed, "fold": fold, **row})
    _write(rows, gates, rows_path, gate_path)
    print(f"DONE calibration {unit}: {len(rows)} class rows", flush=True)


def determined(table: str) -> None:
    """Per categorical column of the complete table: 5-fold accuracy of a fixed tree model from the other features,
    minus the column's mode share. An oracle property of the table, computed once; no fold-leakage claim."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import KFold

    features, categorical = LOAD_SIBLING(table)
    if features[categorical].isna().any().any():
        raise ValueError(f"{table}: the complete table has empty categorical cells")
    codes = pd.DataFrame({c: pd.factorize(features[c].astype(str))[0] if c in categorical else features[c].astype(float)
                          for c in features.columns})
    rows: list[dict[str, object]] = []
    for column in categorical:
        target = features[column].astype(str).to_numpy()
        others = [c for c in features.columns if c != column]
        x = codes[others].to_numpy(dtype=float)
        mask = np.array([c in categorical for c in others])
        guess = np.empty(len(target), dtype=object)
        for train, test in KFold(FOLDS, shuffle=True, random_state=0).split(x):
            labels = np.unique(target[train])
            if len(labels) == 1:  # a near-constant column can leave one class in a split
                guess[test] = labels[0]
                continue
            model = HistGradientBoostingClassifier(categorical_features=mask, max_iter=ORACLE_ITER, learning_rate=ORACLE_RATE,
                                                   random_state=ORACLE_SEED).fit(x[train], target[train])
            guess[test] = model.predict(x[test])
        shares = pd.Series(target).value_counts(normalize=True)
        accuracy = float(np.mean(guess == target))
        rows.append({"table": table, "column": column, "cardinality": len(shares), "accuracy": accuracy,
                     "mode_share": float(shares.max()), "determined": accuracy - float(shares.max()), "threads": _threads()})
    _save(pd.DataFrame(rows), OUT / "determined" / f"{table}.csv")
    print(f"DONE determined {table}: {len(rows)} columns", flush=True)


def _write(rows: list[dict[str, object]], gates: list[dict[str, object]], rows_path: Path, gate_path: Path) -> None:
    """Rows first, gate last, each renamed into place: a gate file marks a complete unit (a killed lane leaves none)."""
    _save(pd.DataFrame(rows), rows_path)
    _save(pd.DataFrame(gates), gate_path)


def _save(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path.with_suffix(".tmp"), index=False)
    os.replace(path.with_suffix(".tmp"), path)


def units() -> list[str]:
    main = [f"run {t}_{l}nan {s}" for t in TABLES for l in reversed(LEVELS) for s in SEEDS]
    return main + [f"determined {t}" for t in TABLES] + [f"calibration {t}_{l}nan {s}" for t in TABLES for l in CAL_LEVELS for s in CAL_SEEDS]


def lanes(queues: int) -> list[str]:
    """Round robin, dearest first (kr-vs-kp's refits, high levels); each (variant, seed) whole in one lane."""
    return [f"{k % queues + 1} {u}" for k, u in enumerate(units())]


def _files(kind: str) -> dict[str, tuple[Path, Path]]:
    names = ([f"{t}_{l}nan_s{s}" for t in TABLES for l in LEVELS for s in SEEDS] if kind == "run"
             else [f"{t}_{l}nan_s{s}" for t in TABLES for l in CAL_LEVELS for s in CAL_SEEDS])
    return {n: (OUT / kind / f"{n}.csv", OUT / kind / f"{n}__gate.csv") for n in names}


def _gates(kind: str) -> pd.DataFrame:
    files = _files(kind)
    gone = [n for n, (a, b) in files.items() if not (a.exists() and b.exists())]
    if gone:
        raise FileNotFoundError(f"{kind}: {len(gone)} of {len(files)} units missing, first {gone[0]}")
    gate = pd.concat([pd.read_csv(b) for _, b in files.values()], ignore_index=True)
    if gate.duplicated(["unit", "fold", "method"]).any() or gate.groupby("unit")["fold"].nunique().min() != FOLDS:
        raise ValueError(f"{kind}: duplicated or short gate rows")
    return gate


def _table(name: str) -> str:
    return re.sub(r"_\d+nan(_s\d+)?$", "", name)


def _misses(gate: pd.DataFrame) -> list[str]:
    """``table:method`` for each gated method whose refit missed the logged score on any fold of that table."""
    bad = gate[gate["gated"].astype(bool) & _over(gate["drift"])]
    return sorted({f"{_table(str(u))}:{m}" for u, m in zip(bad["unit"], bad["method"])})


def _over(drift: pd.Series) -> pd.Series:
    return ~(drift.astype(float) <= GATE_TOL)  # a NaN drift (no score on either side) is a miss, not a pass


def _refused(kind: str, dropped: Sequence[str]) -> bool:
    """Only the primary read is refused by a decoder miss; on the beside read a miss drops that table's lines."""
    return kind == "run" and any(d.endswith(":decoder") for d in dropped)


def check() -> int:
    """No score: units present, five folds each, rows whole, the gates (drift only) and the thread settings."""
    status = 0
    for kind in ("run", "calibration"):
        try:
            gate = _gates(kind)
            _rows(kind)
        except (FileNotFoundError, ValueError) as error:
            print(f"{kind}: {error}")
            status = 1
            continue
        threads = sorted(set(gate["threads"]))
        print(f"{kind}: {gate['unit'].nunique()} units, five folds each, rows whole; threads {threads}")
        if kind == "run" and len(threads) > 1:  # the beside read refits nothing, so threads cannot move it
            print(f"  {kind}: units ran under different thread settings; the read is refused")
            status = 1
        for method, g in gate.groupby("method", sort=False):
            gated = bool(g["gated"].astype(bool).all())
            bad = int(_over(g["drift"]).sum())
            print(f"  {method}: {'gated' if gated else 'recorded'}, max drift {g['drift'].max():.1e}, folds over {GATE_TOL:.0e} or NaN: {bad}")
        missed = _misses(gate)
        if _refused(kind, missed):
            print(f"  the decoder missed its gate: {missed}; the read is refused")
            status = 1
        elif missed:
            what = "their table" if kind == "run" else "the beside read, that table's lines"
            print(f"  dropped from {what} by the gate (as registered): {missed}")
    for table in TABLES:
        path = OUT / "determined" / f"{table}.csv"
        if not path.exists():
            print(f"determined {table}: missing")
            status = 1
            continue
        frame = pd.read_csv(path, keep_default_na=False)
        print(f"determined {table}: {len(frame)} columns, unique {frame['column'].is_unique}, threads {sorted(set(frame['threads']))}")
        if not frame["column"].is_unique or frame.empty:
            status = 1
    return status


def _rows(kind: str) -> pd.DataFrame:
    """Every unit's class rows, refused if a unit is short: folds 1–5, the same columns on each fold, and each
    column's class rows summing to its cells (a cut file fails one of the three)."""
    frames = []
    for name, (path, _) in _files(kind).items():
        frame = _read(path)
        for key in ("fold", "cells", "column_cells"):
            frame[key] = frame[key].astype(int)
        per = frame.groupby(["fold", "column"]).agg(cells=("cells", "sum"), column_cells=("column_cells", "first"))
        columns = {f: set(g["column"]) for f, g in frame.groupby("fold")}
        if (set(frame["fold"]) != set(range(1, FOLDS + 1)) or len({frozenset(c) for c in columns.values()}) != 1
                or not (per["cells"] == per["column_cells"]).all()):
            raise ValueError(f"{kind} {name}: rows file short or cut")
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    for name in rows.columns:
        if name.startswith(("correct_", "predicted_")) or name in ("seed", "cardinality"):
            rows[name] = rows[name].astype(int)
    rows["is_mode"] = rows["is_mode"] == "True"
    if rows.duplicated(["variant", "seed", "fold", "column", "class"]).any():
        raise ValueError(f"{kind}: duplicated class rows")
    return rows


def _load_rows(kind: str) -> tuple[pd.DataFrame, list[str]]:
    gate = _gates(kind)
    dropped = _misses(gate)
    if _refused(kind, dropped):
        raise SystemExit(f"{kind}: the decoder's gate failed; no read")
    if kind == "run" and gate["threads"].nunique() > 1:
        raise SystemExit(f"{kind}: units ran under different thread settings; no read")
    return _rows(kind), dropped


def _error(rows: pd.DataFrame, method: str) -> float:
    cells = int(rows["cells"].sum())
    return 1 - rows[f"correct_{method}"].sum() / cells if cells else float("nan")


def _strata(rows: pd.DataFrame, key: str, methods: Sequence[str]) -> None:
    print(f"\n  | {key} | cells | decoder error | " + " | ".join(f"− {m}" for m in methods) + f" | − {methods[0]} by seed |")
    print("  |" + "---|" * (len(methods) + 4))
    for stratum, g in rows.groupby(key, sort=True):
        mine = _error(g, "decoder")
        gaps = " | ".join(f"{mine - _error(g, m):+.3f}" for m in methods)
        by_seed = ", ".join(f"{_error(s, 'decoder') - _error(s, methods[0]):+.3f}" for _, s in g.groupby("seed"))
        print(f"  | {stratum} | {int(g['cells'].sum())} | {mine:.3f} | {gaps} | {by_seed} |")


def _mode_fill(rows: pd.DataFrame, methods: Sequence[str]) -> str:
    total = rows.drop_duplicates(["seed", "fold", "column"])["column_cells"].sum()
    mode = rows[rows["is_mode"]]
    return ", ".join(f"{m} {mode[f'predicted_{m}'].sum() / total:.2f}" for m in methods) + f"; truth {mode['cells'].sum() / total:.2f}"


def tally() -> int:
    # Everything is loaded and refused before the first line prints: the read happens once, never partly.
    rows, dropped = _load_rows("run")
    beside, cal_dropped = _load_rows("calibration")
    oracle = pd.concat([pd.read_csv(OUT / "determined" / f"{t}.csv", keep_default_na=False) for t in TABLES], ignore_index=True)
    oracle["tertile"] = oracle.groupby("table")["determined"].transform(
        lambda d: pd.qcut(d.rank(method="first"), 3, labels=["1 low", "2 mid", "3 high"]).astype(str))
    rows["table"] = rows["variant"].map(_table)
    oracle = oracle.rename(columns={"cardinality": "table_cardinality"})
    rows = rows.merge(oracle[["table", "column", "tertile", "table_cardinality"]], on=["table", "column"], how="left", validate="many_to_one")
    if rows["tertile"].isna().any():
        raise ValueError("a column has no determinedness")
    rows["class_stratum"] = np.where(rows["is_mode"], "majority (training mode)", "rare (other classes)")
    # the complete table's class count: a training fold at 80nan can miss a class and move a column between bins
    rows["cardinality_bin"] = pd.cut(rows["table_cardinality"].astype(int), [0, 2, 4, 1000], labels=["2", "3–4", "5+"]).astype(str)
    if dropped:
        print(f"Dropped by the gate (excluded from that table's every line): {dropped}")
    print("Descriptive only, no verdict. Error rate = 1 − correct / cells on induced categorical cells, pooled over seeds "
          "and folds; '− m' is the decoder's error rate minus method m's (negative: the decoder errs less).")
    for variant in [f"{t}_{level}nan" for t in TABLES for level in LEVELS]:
        part = rows[rows["variant"] == variant]
        methods = [m for m in METHODS if f"{_table(variant)}:{m}" not in dropped]
        print(f"\n## `{variant}`: {int(part['cells'].sum())} cells; share filled with the training mode: {_mode_fill(part, ['decoder', *methods])}")
        _strata(part, "class_stratum", methods)
        if variant.startswith(CARDINALITY_TABLES):
            _strata(part, "cardinality_bin", methods)
        _strata(part, "tertile", methods)
    print("\n## Determinedness (oracle, complete table): accuracy − mode share, per column")
    for table, g in oracle.groupby("table"):
        print(f"- `{table}`: " + ", ".join(f"{r.column} {r.determined:+.2f}" for r in g.sort_values("determined").itertuples()))
    print("\n## Beside, no call: E188's KR runs (seeds 2718/6464/7272, no TabPFN), calibrated (decoder) − uncalibrated")
    if cal_dropped:
        print(f"Dropped by the gate (that table's beside lines not printed): {cal_dropped}")
    beside["class_stratum"] = np.where(beside["is_mode"], "majority (training mode)", "rare (other classes)")
    for variant in [f"{t}_{level}nan" for t in TABLES for level in CAL_LEVELS]:
        part = beside[beside["variant"] == variant]
        if any(d.startswith(f"{_table(variant)}:") for d in cal_dropped):
            continue
        print(f"\n### `{variant}`: share filled with the training mode: {_mode_fill(part, ['decoder', 'uncalibrated'])}")
        _strata(part, "class_stratum", ["uncalibrated"])
    return 0


def selftest() -> None:
    """The whole main path on a fabricated table: run, calibration, determined, --check, --tally, a gate miss."""
    global LOAD, LOAD_SIBLING, K_RESULTS, E174, KR_RESULTS, OUT, TABLES, LEVELS, SEEDS, CAL_LEVELS, CAL_SEEDS, CARDINALITY_TABLES
    from src.training.imputation_baselines import score_baselines

    rng = np.random.default_rng(0)
    n = 80
    x1 = rng.normal(size=n)
    complete = pd.DataFrame({
        "c_bin": np.where(x1 > 0, "t", "f"),
        "c_none": rng.choice(["none", "a", "b"], n, p=[0.6, 0.3, 0.1]),
        "c_nan": rng.choice(["nan", "y"], n),  # a literal 'nan' category
        "c_const": ["k"] * (n - 1) + ["j"],
        "x1": x1, "x2": x1 + rng.normal(scale=0.3, size=n),
    })
    numerical, categorical = ["x1", "x2"], ["c_bin", "c_none", "c_nan", "c_const"]
    variant_frame = complete.copy().astype(object)
    gaps = rng.random(complete.shape) < 0.1
    variant_frame = variant_frame.mask(gaps)
    for c in numerical:
        variant_frame[c] = variant_frame[c].astype(float)
    order = rng.permutation(n)
    folds: Folds = [(np.setdiff1d(order, part), np.sort(part)) for part in np.array_split(order, FOLDS)]
    tmp = Path(tempfile.mkdtemp(prefix="strata_selftest_"))  # under $TMPDIR
    K_RESULTS, E174, KR_RESULTS, OUT = tmp / "k", tmp / "e174", tmp / "kr", tmp / "out"
    TABLES, LEVELS, SEEDS, CAL_LEVELS, CAL_SEEDS, CARDINALITY_TABLES = ("toy",), (40,), (1, 2), (40,), (1,), ("toy",)
    LOAD = lambda variant, seed: (variant_frame, numerical, categorical, folds)  # noqa: E731
    LOAD_SIBLING = lambda table: (complete, categorical)  # noqa: E731

    def fabricate(results: Path, arm: str, seed: int) -> None:
        run_dir = results / f"toy_40nan_s{seed}_{arm}" / "toy_40nan" / "20261206_000000"
        (run_dir / "imputation").mkdir(parents=True)
        (run_dir / "metrics").mkdir()
        logged = []
        for fold, (train_index, test_index) in enumerate(folds, start=1):
            train = variant_frame.iloc[train_index].reset_index(drop=True)
            test = variant_frame.iloc[test_index].reset_index(drop=True)
            naive = mean_mode_baselines(train, numerical, categorical)
            r, c = np.nonzero(test.notna().to_numpy() & (rng.random(test.shape) < 0.5))
            if fold == 1:  # the training mode of c_none absent from fold 1's cells: a zero-cell class row
                keep = ~((test.columns[c] == "c_none") & (test.to_numpy(dtype=object)[r, c] == naive["c_none"]))
                r, c = r[keep], c[keep]
            names = [str(test.columns[j]) for j in c.tolist()]
            kinds = [NUMERICAL if name in numerical else CATEGORICAL for name in names]
            actual: list[Any] = test.to_numpy(dtype=object)[r, c].tolist()
            imputed = [a if rng.random() < 0.6 else (float(a) + 0.5 if k == NUMERICAL else "zz") for a, k in zip(actual, kinds)]
            base = pd.DataFrame({"row": r, "column": names, "kind": kinds, "actual": actual, "imputed": imputed})
            loose = base.assign(imputed=[a if k == NUMERICAL else naive[col] for a, k, col in zip(actual, kinds, base["column"])])
            ledger = pd.concat([base.assign(population="induced"), base.head(5).assign(population="masked"),
                                loose.assign(population="induced_uncalibrated")])
            ledger.assign(confidence="").to_csv(run_dir / "imputation" / f"imputation_fold_{fold}_cells.csv", index=False)
            typed = _cells(base, "selftest")
            imputers = [i for fitter in FITTERS for i in fitter(train, numerical, categorical)]
            metrics = score_baselines(imputers, test, typed, naive).metrics
            tabpfn = [a if k == NUMERICAL else naive[col] for a, k, col in zip(actual, kinds, base["column"])]
            forest = list(actual)
            for folder, extra in (("cells", {"model": imputed, "tabpfn": tabpfn}), ("cells-mf", {"tabpfn": tabpfn, "missforest": forest})) * (arm == "K"):
                out = E174 / folder / f"toy_40nan_s{seed}"
                out.mkdir(parents=True, exist_ok=True)
                base[["row", "column", "kind", "actual"]].assign(**extra).sample(frac=1, random_state=fold).to_csv(out / f"test_fold_{fold}.csv", index=False)
            logged.append({"fold": fold, "impute/induced/impute_score": _score(typed, naive),
                           "impute/induced/uncalibrated/impute_score": _score(typed, naive, loose["imputed"].tolist()),
                           "impute/induced/baseline/missforest/impute_score": 0.0,
                           **{f"impute/induced/{k}": v for k, v in metrics.items() if k.endswith("/impute_score")}})
        pd.DataFrame(logged).to_csv(run_dir / "metrics" / "raw_fold_metrics.csv", index=False)

    for seed in SEEDS:
        fabricate(K_RESULTS, "K", seed)
    fabricate(KR_RESULTS, "KR", 1)
    assert _read(next(K_RESULTS.rglob("imputation_fold_1_cells.csv")))["actual"].isin(["none", "nan"]).any(), "'none'/'nan' lost"
    for line in units():
        command, *args = line.split()
        {"run": lambda a: run(a[0], int(a[1])), "calibration": lambda a: calibration(a[0], int(a[1])),
         "determined": lambda a: determined(a[0])}[command](args)
    assert check() == 0, "check failed on a clean fabricated study"
    rows, dropped = _load_rows("run")
    assert not dropped and set(rows["class"]) >= {"none", "nan"} and (rows["cells"] == 0).any()
    assert (rows["correct_missforest"] == rows["cells"]).all(), "E174's fills joined out of order"  # the fake forest is the truth
    # Per-class rows add up to the per-column cells, and the decoder's errors to the ledger's.
    per = rows.groupby(["variant", "seed", "fold", "column"]).agg(cells=("cells", "sum"), column_cells=("column_cells", "first"))
    assert (per["cells"] == per["column_cells"]).all()
    assert tally() == 0
    # A logged score off by 1e-3 on the decoder must fail check and refuse the read; a baseline's must drop only it.
    gate_path = OUT / "run" / "toy_40nan_s1__gate.csv"
    gate = pd.read_csv(gate_path)
    assert not list(OUT.rglob("*.tmp")), "a temporary file was left behind"
    gate.loc[(gate["method"] == "knn5") & (gate["fold"] == 2), "drift"] = 1e-3
    gate.loc[(gate["method"] == "hgb") & (gate["fold"] == 3), "drift"] = float("nan")  # NaN must miss, not pass
    gate.to_csv(gate_path, index=False)
    assert check() == 0 and _load_rows("run")[1] == ["toy:hgb", "toy:knn5"]
    assert tally() == 0
    # A beside (calibration) miss drops that table's beside lines only, as registered.
    cal_path = OUT / "calibration" / "toy_40nan_s1__gate.csv"
    cal = pd.read_csv(cal_path)
    cal.loc[(cal["method"] == "decoder") & (cal["fold"] == 1), "drift"] = 1e-3
    cal.to_csv(cal_path, index=False)
    assert check() == 0 and _load_rows("calibration")[1] == ["toy:decoder"] and tally() == 0
    # A cut rows file (a killed writer) must fail --check and refuse the read, before anything prints.
    rows_path = OUT / "run" / "toy_40nan_s1.csv"
    whole = rows_path.read_text()
    rows_path.write_text("".join(whole.splitlines(keepends=True)[:4]))
    assert check() == 1
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            tally()
        raise AssertionError("tally read a cut rows file")
    except ValueError:
        assert printed.getvalue() == "", "tally printed before refusing"
    rows_path.write_text(whole)
    assert check() == 0
    gate.loc[(gate["method"] == "decoder") & (gate["fold"] == 1), "drift"] = float("nan")
    gate.to_csv(gate_path, index=False)
    assert check() == 1
    try:
        with contextlib.redirect_stdout(printed):
            tally()
        raise AssertionError("tally read past a failed (NaN) decoder gate")
    except SystemExit:
        assert printed.getvalue() == "", "tally printed before refusing"
    # A ledger whose cells differ from E174's must be refused.
    broken = E174 / "cells" / "toy_40nan_s2" / "test_fold_3.csv"
    _read(broken).iloc[1:].to_csv(broken, index=False)
    (OUT / "run" / "toy_40nan_s2.csv").unlink()
    try:
        run("toy_40nan", 2)
        raise AssertionError("a short E174 file was joined")
    except ValueError:
        pass
    lines = lanes(4)
    assert len(lines) == len(units()) and {line.split()[0] for line in lines} <= {"1", "2", "3", "4"}
    print(f"selftest ok ({tmp})")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["run"] and len(argv) == 3:
        run(argv[1], int(argv[2]))
    elif argv[:1] == ["calibration"] and len(argv) == 3:
        calibration(argv[1], int(argv[2]))
    elif argv[:1] == ["determined"] and len(argv) == 2:
        determined(argv[1])
    elif argv == ["--units"]:
        print("\n".join(units()))
    elif argv[:1] == ["--lanes"] and len(argv) == 2:
        print("\n".join(lanes(int(argv[1]))))
    elif argv == ["--check"]:
        sys.exit(check())
    elif argv == ["--tally"]:
        sys.exit(tally())
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
