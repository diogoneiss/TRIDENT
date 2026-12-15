"""E208 (docs/tickets/imputation-protocol/95-hybrid-utility-prauc.md, T81), the downstream units: per (variant, seed),
the test fold's gaps filled five ways and a fixed classifier scored on each, as E147/E205 score imputers.

    uv run --python 3.11 python -B scripts/experiments/hybrid_utility.py run <state> <variant> <seed>   # <state>/csv/<variant>_s<seed>.csv
    uv run --python 3.11 python -B scripts/experiments/hybrid_utility.py --selftest

The fills of a fold's induced cells, all from ``hybrid_utility_cells.py``'s files (no TRIDENT or TabPFN fit here):

- ``naive``: the training rows' mean/mode;
- ``H``: the cells file's ``model`` column, asserted equal to H's own fold ledger, cell by cell;
- ``tabpfn``: the cells file's ``tabpfn`` column (TabPFN v2 refit on the fold's training rows, on medusa1);
- ``table_tabpfn``: ADR 0031 decision 6's blend, E89's ``table`` rule chosen on the fold's selection cells
  (``rules.table_rule``, applied with ``weights.apply`` as ``rules.scores`` does);
- ``truth``: the ledger's ``actual``.

The learners, the protocols (``complete``: fitted on truth-filled rows outside the test fold; ``own``: on the fill's
own rows) and PR AUC are E147's and E203's (``imputer_utility``, ``downstream_utility``), imported. Each row also
carries the fold's chosen numerical weight and categorical pick (NaN where the table has no cell of that kind), whether
the blend's fill equals TabPFN's or H's exactly, and this downstream step's host and BLAS thread settings (the H cells'
and refits' settings are in the chain's ``progress.log``). Run from the checkout root.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))
# downstream_utility exits at import without it; its OUT is never written here
os.environ.setdefault("DOWNSTREAM_OUT", str(Path(tempfile.gettempdir()) / "e208-unused"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from scripts.experiments import blend_weights as weights  # noqa: E402
from scripts.experiments import deployable_hybrid as e82  # noqa: E402
from scripts.experiments import downstream_utility as e146  # noqa: E402
from scripts.experiments import hybrid_selection_rules as rules  # noqa: E402
from scripts.experiments import hybrid_utility_cells as hu  # noqa: E402
from scripts.experiments import imputer_utility as iu  # noqa: E402
from scripts.experiments import tabpfn_blend as tb  # noqa: E402
from src.training.imputation_metrics import NUMERICAL, mean_mode_baselines  # noqa: E402

METHODS = ("naive", "H", "tabpfn", "table_tabpfn", "truth")
LEARNERS = iu.LEARNERS
PROTOCOLS = ("complete", "own")
ROWS = 5 * len(METHODS) * len(LEARNERS) * len(PROTOCOLS)  # rows per (variant, seed)
THREADS = {k: os.environ.get(k, "unset") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
Fold = tuple[np.ndarray, np.ndarray]  # (train indices, test indices) into the whole table


def fold_fills(test: pd.DataFrame, selection: pd.DataFrame, scales: dict[str, float],
               naive: dict[str, float | str]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """One fold's fills of its test cells and the table rule's choice, NaN for a kind the table lacks."""
    numerical, categorical = rules.table_rule(selection, scales)
    chosen = rules.rule_weights("table", selection, selection, scales)  # the pooled argument is unused by "table"
    assert all(chosen[str(c)] == (numerical if k == NUMERICAL else categorical)
               for c, k in selection.groupby("column")["kind"].first().items()), "rule_weights is not table_rule"
    fills = {"naive": test["column"].map(naive).to_numpy(dtype=object), "H": test["model"].to_numpy(dtype=object),
             "tabpfn": test["tabpfn"].to_numpy(dtype=object), "table_tabpfn": np.array(weights.apply(test, chosen, weights.EQUAL), dtype=object),
             "truth": test["actual"].to_numpy(dtype=object)}
    kinds = set(selection["kind"])
    # where the rule picks TabPFN whole, the blend's fill is TabPFN's exactly and the primary pair's difference is 0
    same = {m: float(all(a == b for a, b in zip(fills["table_tabpfn"], fills[m], strict=True))) for m in ("tabpfn", "H")}
    choice = {"numerical_weight": numerical if NUMERICAL in kinds else float("nan"),
              "categorical_pick": categorical if kinds - {NUMERICAL} else float("nan"),
              "n_num_cells": float((test["kind"] == NUMERICAL).sum()), "n_cat_cells": float((test["kind"] != NUMERICAL).sum()),
              "blend_is_tabpfn": same["tabpfn"], "blend_is_H": same["H"]}
    return fills, choice


def score(variant: str, seed: int, features: pd.DataFrame, labels: pd.Series, folds: list[Fold], numerical: list[str], categorical: list[str],
          tests: list[pd.DataFrame], selections: list[pd.DataFrame], scales: list[dict[str, float]]) -> pd.DataFrame:
    """The unit's rows: per fold, method, learner and protocol, PR AUC and macro-F1, with the fold's choice."""
    blank = features.to_numpy(dtype=object, copy=True)
    blocks = {m: blank.copy() for m in METHODS}
    per_fold: dict[int, dict[str, float]] = {}
    for ordinal, ((train_index, test_index), test, selection, scale) in enumerate(zip(folds, tests, selections, scales), start=1):
        frame = features.iloc[test_index].reset_index(drop=True)
        local, position = test["row"].to_numpy(dtype=int), features.columns.get_indexer(pd.Index(test["column"]))
        assert (position >= 0).all() and frame.isna().to_numpy().sum() == len(test) and frame.isna().to_numpy()[local, position].all(), \
            f"fold {ordinal}: the cells do not cover exactly the fold's gaps"
        naive = dict(mean_mode_baselines(features.iloc[train_index].reset_index(drop=True), numerical, categorical))
        fills, choice = fold_fills(test, selection, scale, naive)
        for method, values in fills.items():
            blocks[method][test_index[local], position] = values
            choice[f"impute_score_{method}"] = 0.0 if method == "truth" else tb._score(test.assign(imputed=values), naive)
        per_fold[ordinal] = choice
    tables: dict[str, pd.DataFrame] = {}
    for method, block in blocks.items():
        table = pd.DataFrame(block, columns=features.columns)
        assert not table.isna().any().any(), f"{method}: a gap is left unfilled"
        table[numerical] = table[numerical].astype(float)
        table[categorical] = table[categorical].astype(str)
        tables[method] = table
    rows: list[dict[str, object]] = []
    everything = np.arange(len(features))
    host = socket.gethostname()
    for ordinal, (_, test_index) in enumerate(folds, start=1):
        outside = np.setdiff1d(everything, test_index)
        y = labels.iloc[test_index]
        for learner in LEARNERS:
            complete = e146._learner(learner, seed, categorical, numerical).fit(tables["truth"].iloc[outside], labels.iloc[outside])
            for method in METHODS:
                for protocol in PROTOCOLS:
                    model = complete if protocol == "complete" or method == "truth" else (
                        e146._learner(learner, seed, categorical, numerical).fit(tables[method].iloc[outside], labels.iloc[outside]))
                    x = tables[method].iloc[test_index]
                    rows.append({"variant": variant, "seed": seed, "fold": ordinal, "method": method, "learner": learner, "protocol": protocol,
                                 "prauc": iu._pr_auc(model, x, y), "f1": float(f1_score(y, model.predict(x), average="macro")),
                                 "impute_score": per_fold[ordinal][f"impute_score_{method}"],
                                 **{k: v for k, v in per_fold[ordinal].items() if not k.startswith("impute_score_")}, "host": host, **THREADS})
    out = pd.DataFrame(rows)
    assert len(out) == ROWS and not out.duplicated(["fold", "method", "learner", "protocol"]).any(), len(out)
    return out


def unit_cells(state: Path, variant: str, seed: int) -> tuple[list[pd.DataFrame], list[pd.DataFrame], list[dict[str, float]]]:
    """The unit's five test-cell tables (checked against H's own fold ledgers), selection cells and column scales."""
    hu.use(state)  # rules._load and tb._ledger read this state directory
    where = state / "cells" / f"{variant}_s{seed}"
    missing = [f"{k}_fold_{f}.{x}" for f in range(1, 6) for k, x in (("test", "csv"), ("selection", "csv"), ("naive", "json"), ("scale", "json"))
               if not (where / f"{k}_fold_{f}.{x}").exists()]
    assert not missing, f"{variant} s{seed}: cells missing {missing}"
    tests, selections, scales = [], [], []
    for k in range(1, 6):
        test = rules._load(variant, seed, "test", k)
        ledger = e82._typed(tb._ledger(variant, seed, k, state), ("actual", "imputed"))  # H's own fold ledger, the run's induced cells
        assert ledger[["row", "column", "kind"]].equals(test[["row", "column", "kind"]]), f"fold {k}: the cells are not H's ledger's cells"
        assert list(ledger["actual"]) == list(test["actual"]) and list(ledger["imputed"]) == list(test["model"]), f"fold {k}: truth or H differs from H's ledger"
        tests.append(test)
        selections.append(rules._load(variant, seed, "selection", k))
        scales.append(json.loads((where / f"scale_fold_{k}.json").read_text()))
    return tests, selections, scales


def run(state: Path, variant: str, seed: int) -> None:
    from src.training.data import build_folds, prepare_dataset
    from src.training.types import DatasetSpec

    path = state / "csv" / f"{variant}_s{seed}.csv"
    if path.exists():
        print("SKIP", path.name)
        return
    warnings.filterwarnings("ignore")
    tests, selections, scales = unit_cells(state, variant, seed)
    dataset = prepare_dataset(DatasetSpec.from_name(variant, None))
    labels = dataset.frame[dataset.label_column].reset_index(drop=True)
    assert labels.notna().all(), "a label is missing"
    features = dataset.frame.drop(columns=[dataset.label_column]).reset_index(drop=True)
    numerical, categorical = list(dataset.numerical_columns), list(dataset.categorical_columns)
    folds = [(np.asarray(f.train_indices), np.asarray(f.test_indices)) for f in build_folds(dataset.frame, dataset.label_column, 5, seed)]
    table = score(variant, seed, features, labels, folds, numerical, categorical, tests, selections, scales)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print("DONE", path.name, flush=True)


SHAPES = ("numerical", "mixed", "categorical")  # spambase/vehicle/biodeg/kc2, credit-g, kr-vs-kp
WRONG = {"x": "y", "y": "x", "u": "v", "v": "u"}


def fabricated(seed: int, shape: str) -> pd.DataFrame:
    """A unit's rows on a fabricated table of one of ``SHAPES``: its cells written as ``hybrid_utility_cells.py`` and
    the run write them, read back through ``unit_cells``, scored, and back from a CSV."""
    rng = np.random.default_rng(seed)
    n = 200
    labels = pd.Series(rng.choice(["p", "q", "r"], size=n))
    signal = labels.map({"p": 0.0, "q": 1.0, "r": 2.0}).to_numpy()
    full = pd.DataFrame({"a": signal + rng.normal(0, 0.5, n), "b": rng.normal(0, 1, n), "c": signal * 0.5 + rng.normal(0, 1, n)})
    numerical, categorical = ["a", "b", "c"], []
    if shape != "numerical":
        full["d"] = np.where(signal > 0.5, "x", "y")
        full["e"] = np.where(signal > 1.5, "u", "v")
        categorical = ["d", "e"]
    if shape == "categorical":
        full, numerical = full[categorical], []
    holes = rng.random(full.shape) < 0.25
    features = full.mask(holes)
    order = rng.permutation(n)
    folds = [(np.setdiff1d(order, part), np.sort(part)) for part in np.array_split(order, 5)]
    tests: list[pd.DataFrame] = []
    selections: list[pd.DataFrame] = []
    for train_index, test_index in folds:
        records, chosen = [], []
        for r, c in zip(*np.nonzero(holes[test_index])):
            name, truth = features.columns[c], full.iloc[test_index[r], c]
            kind = NUMERICAL if name in numerical else "categorical"
            model: object = float(truth) + rng.normal(0, 0.1) if kind == NUMERICAL else truth
            other: object = float(truth) + rng.normal(0, 1.0) if kind == NUMERICAL else WRONG[str(truth)]
            records.append({"row": int(r), "column": name, "kind": kind, "actual": truth, "model": model, "tabpfn": other})
        observed = np.argwhere(~holes[train_index[:40]])
        for r, c in observed:
            name, truth = features.columns[c], full.iloc[train_index[r], c]
            kind = NUMERICAL if name in numerical else "categorical"
            chosen.append({"row": int(r), "column": name, "kind": kind, "actual": truth, "group": int(r) % 5,
                           "model": float(truth) + rng.normal(0, 0.1) if kind == NUMERICAL else truth,
                           "tabpfn": float(truth) + rng.normal(0, 1.0) if kind == NUMERICAL else WRONG[str(truth)]})
        tests.append(pd.DataFrame(records))
        selections.append(pd.DataFrame(chosen))
    variant, saved = "fab_60nan", hu.STATE
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp)
        cells, ledgers = state / "cells" / f"{variant}_s{seed}", state / "results" / f"{variant}_s{seed}" / variant / "20261206_000000" / "imputation"
        cells.mkdir(parents=True)
        ledgers.mkdir(parents=True)
        for k, (test, selection) in enumerate(zip(tests, selections), start=1):
            test.to_csv(cells / f"test_fold_{k}.csv", index=False)
            selection.to_csv(cells / f"selection_fold_{k}.csv", index=False)
            (cells / f"naive_fold_{k}.json").write_text("{}")
            (cells / f"scale_fold_{k}.json").write_text(json.dumps({c: 1.0 for c in numerical}))
            ledger = test[["row", "column", "kind", "actual"]].assign(imputed=test["model"], population="induced")
            pd.concat([ledger, ledger.head(2).assign(population="masked")]).to_csv(ledgers / f"imputation_fold_{k}_cells.csv", index=False)
        # run() end to end, with the dataset and its folds swapped for the fabricated ones
        dataset = SimpleNamespace(frame=features.assign(label=labels), label_column="label",
                                  numerical_columns=numerical, categorical_columns=categorical)
        split = [SimpleNamespace(train_indices=tr, test_indices=te) for tr, te in folds]
        with mock.patch("src.training.types.DatasetSpec.from_name", return_value=None), \
                mock.patch("src.training.data.prepare_dataset", return_value=dataset), \
                mock.patch("src.training.data.build_folds", return_value=split):
            run(state, variant, seed)
            again = io.StringIO()
            with contextlib.redirect_stdout(again):
                run(state, variant, seed)
        hu.use(saved)
        assert again.getvalue().startswith("SKIP"), "a finished unit was scored again"
        return pd.read_csv(state / "csv" / f"{variant}_s{seed}.csv")


def selftest() -> None:
    for shape in SHAPES:
        table = fabricated(3, shape)
        assert len(table) == ROWS and set(table["method"]) == set(METHODS) and np.isfinite(table["prauc"]).all()
        # the selection cells favour H throughout, so the table rule picks H whole and the blend is H's fill;
        # a kind the table lacks leaves its choice empty
        assert (table["numerical_weight"] == 1.0).all() if shape != "categorical" else table["numerical_weight"].isna().all()
        assert (table["categorical_pick"] == 1.0).all() if shape != "numerical" else table["categorical_pick"].isna().all()
        assert (table["blend_is_H"] == 1.0).all() and (table["blend_is_tabpfn"] == 0.0).all()
        key = ["fold", "learner", "protocol"]
        h = table[table["method"] == "H"].set_index(key)["prauc"]
        assert np.allclose(table[table["method"] == "table_tabpfn"].set_index(key)["prauc"], h, rtol=0, atol=0)
        truth = table[table["method"] == "truth"].pivot_table(index=["fold", "learner"], columns="protocol", values="prauc")
        assert np.allclose(truth["complete"], truth["own"], rtol=0, atol=0)
        assert (table.loc[table["method"] == "truth", "impute_score"] == 0).all() and (table["host"] == socket.gethostname()).all()
    mixed = pd.DataFrame({"column": ["a", "a", "d"], "kind": [NUMERICAL, NUMERICAL, "categorical"], "actual": [0.0, 1.0, "x"],
                          "model": [1.0, 0.0, "y"], "tabpfn": [0.0, 1.0, "x"], "row": [0, 1, 2]})
    fills, choice = fold_fills(mixed, mixed, {"a": 1.0}, {"a": 0.5, "d": "y"})
    assert choice["numerical_weight"] == 0.0 and choice["categorical_pick"] == 0.0 and list(fills["table_tabpfn"]) == [0.0, 1.0, "x"]
    assert choice["blend_is_tabpfn"] == 1.0 and choice["blend_is_H"] == 0.0
    print(f"selftest passed: {ROWS} rows a unit on an all-numerical, a mixed and an all-categorical fabricated table through run() "
          "(files to CSV, dataset and folds swapped in; a second run skips), "
          "the blend equal to H when the rule picks H, the truth's two protocols equal, the rule's choice when TabPFN is right")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["run"] and len(argv) == 4:
        run(Path(argv[1]), argv[2], int(argv[3]))
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
