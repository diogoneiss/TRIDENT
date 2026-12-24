"""E268 (ticket 134, the reviewer's X45): classifiers trained on imputed rows, not on complete ones. Descriptive, CPU only.

    uv run --python 3.11 python -B scripts/explore/e268_downstream.py units                 # the 192 "variant seed" units, dearest first
    uv run --python 3.11 python -B scripts/explore/e268_downstream.py run <variant> <seed>  # one CSV; prints seconds, never a score
    uv run --python 3.11 python -B scripts/explore/e268_downstream.py coverage
    uv run --python 3.11 python -B scripts/explore/e268_downstream.py tally                 # Markdown; refuses while a unit is missing

E238's downstream trains on complete rows and fills only the test fold. Here the training rows are filled too. The stored fills cover
each fold's test rows, so a training row takes the fill of the fold in which it was a test row. Each fold scales by its own training
rows: every fill goes back to raw units, and must meet the truth there, before the folds are joined. The classifiers standardise on
their own training rows, so no reading here compares with E238's, E252's or E265's; ``train=truth`` is refitted beside.
``own`` checks the join: hgb and knn10, fitted on the fold's training rows, fill its training and validation rows, all of which the
classifier trains on, as a user would do it.
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "DOWNSTREAM_THREADS", "IMPUTER_THREADS"):  # before numpy loads
    os.environ.setdefault(_variable, "1")
os.environ.setdefault("DOWNSTREAM_OUT", "/nonexistent")  # imputer_utility's import asks for it; nothing here writes there

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # type: ignore[import-untyped]  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # type: ignore[import-untyped]  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler  # type: ignore[attr-defined]  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import KEYS, NAIVE, fold_fills, read_fills  # noqa: E402
from scripts.experiments.imputer_utility import _pr_auc  # noqa: E402
from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.experiments.sliced_run import _ledger  # noqa: E402
from scripts.explore import e238_downstream as d  # noqa: E402
from scripts.explore.e236_read import PRIMARY, SEEDS, level_of  # noqa: E402
from scripts.explore.e238_panel import LABEL, Item  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.training.data import build_folds, fold_scaled, load_complete_sibling, prepare_dataset  # noqa: E402
from src.training.imputation_baselines import BaselineImputer, GradientBoostingImputer, KnnImputer  # noqa: E402
from src.training.imputation_metrics import CATEGORICAL, NUMERICAL, mean_mode_baselines  # noqa: E402
from src.training.types import DatasetSpec  # noqa: E402

OUT = Path(os.environ.get("E268_OUT", "/scratch/diogoneiss/explore/e268-downstream"))
MCAR = {"20nan": "MCAR, 20nan", "60nan": "MCAR, 60nan"}
LEVELS = {**MCAR, **d.MECHANISMS}
LEARNERS = ("logistic", "mlp", "forest", "hgbc")
NATIVE = "none"  # no imputation: hgbc reads the gaps itself
OWN = ("knn10", "hgb")
OWN_SEED = 7001
NAMES = {**LABEL, "hyperimpute": "HyperImpute (transductive)", "gain": "GAIN", "truth": "complete table", NATIVE: "no imputation"}


def units() -> list[tuple[str, int]]:
    found = [(f"{table}_{level}", seed) for level in MCAR for table in PRIMARY for seed in SEEDS]
    return sorted([*found, *d.units_e265()], key=lambda unit: (d.DEAREST_READERS.index(table_of(unit[0])), unit))


def methods_of(variant: str) -> tuple[str, ...]:
    """``e265``'s methods without the truth; not-MIWAE ran under MNAR only."""
    return tuple(m for m in d.methods_of("e265", variant) if m != "truth" and (m != "notmiwae_mean" or level_of(variant) not in MCAR))


def sources(variant: str, seed: int) -> tuple[Path, dict[str, tuple[Path, Path]], dict[str, str]]:
    """The B2 run, each other method's fills and record, and the methods absent. A method short of a fold is absent: the join needs all five."""
    item, methods = Item(variant, seed, 1), methods_of(variant)
    if level_of(variant) not in MCAR:
        run, files, absent = d.e265_sources(item, methods, DEFAULT_ROOT)
    else:
        run, absent = finished_runs(DEFAULT_ROOT, B2_ARMS[1]).get((variant, seed)), {}
        outside = [m for m in methods if m in ("hyperimpute", "gain")]
        files = {} if run is None else {**d.e252_files(item, [m for m in methods if m not in outside], run, DEFAULT_ROOT), **d.e258_files(item, outside, DEFAULT_ROOT)}
    if run is None or "b2" in absent:
        raise SystemExit(f"{variant} {seed}: no B2 run")
    return run, files, absent


def classifier(learner: str, seed: int, numerical: Sequence[str], categorical: Sequence[str]) -> Any:
    if learner == "hgbc":  # its own splits need no scale, and a gap is a value of its own
        codes = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)
        columns = ColumnTransformer([("cat", codes, list(categorical)), ("num", "passthrough", list(numerical))])
        return make_pipeline(columns, HistGradientBoostingClassifier(random_state=seed, categorical_features=list(range(len(categorical))) or None))
    columns = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical)), ("num", StandardScaler(), list(numerical))])
    return make_pipeline(columns, d._model(learner, seed))


def placed(base: pd.DataFrame, rows: np.ndarray[Any, Any], columns: Sequence[str], values: Sequence[object], numerical: Sequence[str]) -> pd.DataFrame:
    """The table with these cells replaced, by row position and column name."""
    block = base.to_numpy(dtype=object, copy=True)
    block[rows, base.columns.get_indexer(pd.Index(columns))] = np.array([*values, None], dtype=object)[:-1]
    frame = pd.DataFrame(block, columns=base.columns)
    for column in base.columns:
        frame[column] = frame[column].astype(float) if column in numerical else frame[column].where(frame[column].isna(), frame[column].astype(str))
    return frame


def raw_units(values: Sequence[object], cells: pd.DataFrame, mean: Mapping[str, float], scale: Mapping[str, float]) -> list[object]:
    return [float(str(v)) * scale[c] + mean[c] if kind == NUMERICAL else str(v) for v, c, kind in zip(values, cells["column"], cells["kind"])]


def run_unit(variant: str, seed: int, learners: Sequence[str] = LEARNERS) -> tuple[pd.DataFrame, dict[str, str]]:
    warnings.filterwarnings("ignore")
    spec = DatasetSpec.from_name(variant, None)
    whole, sibling = prepare_dataset(spec), load_complete_sibling(spec)
    if sibling is None:
        raise SystemExit(f"{variant}: no complete sibling")
    run, files, absent = sources(variant, seed)
    numerical, categorical = list(whole.numerical_columns), list(whole.categorical_columns)
    features = whole.frame.drop(columns=[whole.label_column]).reset_index(drop=True)
    labels = whole.frame[whole.label_column].reset_index(drop=True)
    truth = d.truth_frame(sibling, whole)  # its scale is undone here: the numbers come from the file
    truth[numerical] = sibling[numerical].to_numpy(dtype=float)
    logged = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv").set_index("fold")
    records = {m: pd.read_csv(record).set_index("fold") for m, (_, record) in files.items()}
    rows_of = {m: dict(table.iterrows()) for m, table in {"b2": logged, **records}.items()}  # fold -> its row
    folds = build_folds(whole.frame, whole.label_column, 5, seed)
    methods = ("b2", NAIVE, *files)
    where: dict[str, list[Any]] = {"row": [], "column": []}
    values: dict[str, list[object]] = {m: [] for m in methods}
    own: dict[tuple[str, int], pd.DataFrame] = {}
    for k, fold in enumerate(folds, start=1):
        scaled = fold_scaled(whole, fold)
        table = scaled.frame.drop(columns=[whole.label_column]).reset_index(drop=True)
        train_rows, test_rows = np.asarray(fold.train_indices), np.asarray(fold.test_indices)
        train, ledger = table.iloc[train_rows].reset_index(drop=True), _ledger(run, k)
        mean = dict(zip(numerical, scaled.scaler.mean_)) if numerical else {}
        scale = dict(zip(numerical, scaled.scaler.scale_)) if numerical else {}
        rows, columns = test_rows[ledger["row"].to_numpy(dtype=int)], ledger["column"].tolist()
        at = truth.to_numpy(dtype=object)[rows, truth.columns.get_indexer(pd.Index(columns))].tolist()
        back, spread = raw_units(ledger["actual"].tolist(), ledger, mean, scale), [scale.get(c, 1.0) for c in columns]
        # float32 on the way: the slack is relative to the z-score, which reaches thousands where censoring left a column little spread
        apart = [abs(float(str(a)) - float(str(b))) / s > 1e-5 + 1e-6 * abs(float(str(z))) if kind == NUMERICAL else a != b
                 for a, b, z, kind, s in zip(back, at, ledger["actual"], ledger["kind"], spread)]
        if any(apart):
            raise ValueError(f"fold {k}: {sum(apart)} cells do not come back to the truth in raw units")
        naive = mean_mode_baselines(train, numerical, categorical)
        for method in methods:
            fill = (ledger["imputed"].to_numpy(dtype=object) if method == "b2" else ledger["column"].map(naive).to_numpy(dtype=object) if method == NAIVE
                    else d.joined(ledger, read_fills(files[method][0] / f"{variant}_s{seed}_fold{k}.csv"), method, ledger["actual"].tolist()))
            d.check(method, ledger, fill, naive, rows_of[method if method in records else "b2"][k])
            values[method] += raw_units(fill.tolist(), ledger, mean, scale)
        where["row"] += rows.tolist()
        where["column"] += columns
        if seed == OWN_SEED:
            outside = np.setdiff1d(np.arange(len(features)), test_rows)
            frame = table.iloc[outside].reset_index(drop=True)
            gap_rows, gap_columns = np.nonzero(frame.isna().to_numpy())
            names = [str(frame.columns[c]) for c in gap_columns]
            cells = pd.DataFrame({"row": gap_rows, "column": names, "kind": [NUMERICAL if c in numerical else CATEGORICAL for c in names], "actual": np.nan})[KEYS]
            imputers: list[BaselineImputer] = [KnnImputer(numerical, categorical, n_neighbors=10), GradientBoostingImputer(numerical, categorical)]
            for imputer in imputers:
                imputer.fit(train)
            filled_rows = fold_fills(imputers, frame, cells)
            for name in OWN:
                own[(name, k)] = placed(truth, outside[gap_rows], names, raw_units(filled_rows[name].tolist(), cells, mean, scale), numerical)
    covered = np.zeros(features.shape, dtype=int)
    np.add.at(covered, (np.array(where["row"]), features.columns.get_indexer(pd.Index(where["column"]))), 1)
    if not (covered == features.isna().to_numpy()).all():
        raise ValueError("the five folds do not fill every gap once")
    tables = {"truth": truth, **{m: placed(truth, np.array(where["row"]), where["column"], values[m], numerical) for m in methods}}
    tables[NATIVE] = placed(truth, np.array(where["row"]), where["column"], [np.nan] * len(where["row"]), numerical)
    out: list[dict[str, object]] = []
    for k, fold in enumerate(folds, start=1):
        test_rows = np.asarray(fold.test_indices)
        outside = np.setdiff1d(np.arange(len(features)), test_rows)

        def read(train_on: pd.DataFrame, regime: str, tests: Sequence[str], learner: str) -> None:
            model = classifier(learner, seed, numerical, categorical).fit(train_on.iloc[outside], labels.iloc[outside])
            for name in tests:
                x, y = tables[name].iloc[test_rows], labels.iloc[test_rows]
                out.append({"variant": variant, "seed": seed, "fold": k, "train": regime, "method": name, "learner": learner,
                            "f1": float(f1_score(y, model.predict(x), average="macro")), "prauc": _pr_auc(model, x, y)})

        for learner in learners:
            read(truth, "truth", ("truth", *methods), learner)
            for method in (*methods, *((NATIVE,) if learner == "hgbc" else ())):
                read(tables[method], "filled", (method,), learner)
            for method in OWN if seed == OWN_SEED else ():
                read(own[(method, k)], "own", (method,), learner)
    return pd.DataFrame(out), absent


def run(variant: str, seed: int) -> None:
    path = OUT / "csv" / f"{variant}_s{seed}.csv"
    if path.exists():
        print(f"SKIP {path.name}")
        return
    started = time.time()
    frame, absent = run_unit(variant, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.assign(absent=" ".join(sorted(absent))).to_csv(path.with_suffix(".partial"), index=False)
    path.with_suffix(".partial").rename(path)
    print(f"DONE {path.name} {time.time() - started:.0f} s, absent {absent}")


def missing() -> list[str]:
    return [f"{v}_s{s}" for v, s in units() if not (OUT / "csv" / f"{v}_s{s}.csv").exists()]


def cell(frame: pd.DataFrame, a: tuple[str, str], b: tuple[str, str], learner: str, measure: str) -> str:
    """Median over variants of A - B, each a (train, method), and better / none / worse for A by Nadeau-Bengio at 1/4; higher is better."""
    side = frame[frame["learner"] == learner].set_index(["variant", "seed", "fold"])
    one, two = (side.loc[(side["train"] == train) & (side["method"] == method), measure] for train, method in (a, b))
    gap, means, calls = (one - two).dropna(), [], []
    for _, group in gap.groupby(level="variant"):
        middle, low, high = nadeau_bengio_interval(group, 0.25)
        means.append(middle)
        calls.append("better" if low > 0 else "worse" if high < 0 else "none")
    return f"{np.median(means):+.4f} ({'/'.join(str(calls.count(c)) for c in ('better', 'none', 'worse'))})" if means else "—"


def render(frame: pd.DataFrame) -> str:
    out = ["# E268: classifiers trained on imputed rows", "",
           "Descriptive (ticket 134). Median over the level's variants of the mean difference in macro-F1 or PR-AUC, then better / none / worse by the per-variant Nadeau–Bengio 95% interval at 1/4. "
           "Training rows carry the fill of the fold in which they were test rows. hgbc: gradient-boosted trees, which can also read the gaps themselves (no imputation). ReMasker runs on the 8 numerical tables only, so its medians under MCAR and MAR are over 8 variants, not 12.", ""]
    for level, title in LEVELS.items():
        one = frame[frame["variant"].map(level_of) == level]
        rivals = [m for m in dict.fromkeys(one["method"]) if m not in ("b2", "truth", NATIVE)]
        heads = [f"{learner} {measure}" for learner in LEARNERS for measure in ("f1", "prauc")]
        grid = [(learner, measure) for learner in LEARNERS for measure in ("f1", "prauc")]
        out += [f"## {title} ({one['variant'].nunique()} variants)", "", "B2 minus each, both training and test rows filled:", "",
                markdown(["B2 against", *heads], [[NAMES.get(m, m), *(cell(one, ("filled", "b2"), ("truth" if m == "truth" else "filled", m), *c) for c in grid)] for m in ("truth", *rivals, NATIVE)]), "",
                "Each method, trained on its fills minus trained on complete rows, the test rows filled alike:", "",
                markdown(["method", *heads], [[NAMES.get(m, m), *(cell(one, ("filled", m), ("truth", m), *c) for c in grid)] for m in ("b2", *rivals)]), "",
                f"The check on seed {OWN_SEED}: fills joined over folds minus the fills of the same method fitted on the fold's training rows:", "",
                markdown(["method", *heads], [[NAMES.get(m, m), *(cell(one[one["seed"] == OWN_SEED], ("filled", m), ("own", m), *c) for c in grid)] for m in OWN]), ""]
    absent = frame.loc[frame["absent"].fillna("") != "", ["variant", "seed", "absent"]].drop_duplicates()
    return "\n".join([*out, f"Left out of a unit for want of a fold: {absent.to_numpy().tolist() or 'none'}."]) + "\n"


def main(argv: list[str]) -> None:
    if argv == ["units"]:
        print("\n".join(f"{v} {s}" for v, s in units()))
    elif len(argv) == 3 and argv[0] == "run":
        run(argv[1], int(argv[2]))
    elif argv == ["coverage"]:
        print(f"{len(units()) - len(missing())} of {len(units())} units")
    elif argv == ["tally"]:
        if lost := missing():
            raise SystemExit(f"NOT READ: {len(lost)} units missing, e.g. {lost[:3]}")
        print(render(pd.concat([pd.read_csv(OUT / "csv" / f"{v}_s{s}.csv") for v, s in units()], ignore_index=True)), end="")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
