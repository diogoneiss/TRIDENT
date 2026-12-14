"""E230 (docs/tickets/imputation-protocol/115-strong-utility-h.md, T87): E203's comparison at H. By downstream PR AUC,
is H's fill ahead of the four strong imputers (missForest, condexp, SoftImpute, ICE), each refitted on E208's folds?

    uv run --python 3.11 python -B scripts/experiments/strong_utility_h_run.py --units        # "variant seed", dearest first
    uv run --python 3.11 python -B scripts/experiments/strong_utility_h_run.py --inputs       # E208's 66 units, no score
    uv run --python 3.11 python -B scripts/experiments/strong_utility_h_run.py run <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/strong_utility_h_run.py --check        # counts, no score
    uv run --python 3.11 python -B scripts/experiments/strong_utility_h_run.py --tally        # the one read
    uv run --python 3.11 python -B scripts/experiments/strong_utility_h_run.py --selftest

A unit is one (variant, seed) of E208 (ticket 95): its five folds' test cells (``hybrid_utility.unit_cells``, which
asserts them equal to H's own fold ledgers) are filled seven ways: ``naive`` (the training rows' mean/mode), ``H`` (the
ledger), missForest, condexp, SoftImpute and ICE (``imputer_utility._fitter`` on the fold's training rows, asked for
exactly the ledger's cells and cast as ``imputer_utility.run`` does), and ``truth``. E147/E203's learners and
protocols score each fill, as ``hybrid_utility.score`` does, into ``OUT/csv/<variant>_s<seed>.csv`` (140 rows). Nothing
is trained, nothing goes to MLflow and nothing under E208's state directory is written. ``run`` refuses any host but
medusa1, BLAS threads other than 4 and ``HYBRID_UTILITY_SMOKE``. ``--check`` and ``--tally`` print as E208's and
E203's did; the tally runs the check first and refuses unless it passes. Run from the checkout root.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))
# downstream_utility exits at import without it; its OUT is never written here
os.environ.setdefault("DOWNSTREAM_OUT", str(Path(tempfile.gettempdir()) / "e230-unused"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from scripts.experiments import downstream_utility as e146  # noqa: E402
from scripts.experiments import hybrid_utility as hy  # noqa: E402
from scripts.experiments import hybrid_utility_cells as hu  # noqa: E402
from scripts.experiments import hybrid_utility_prauc as hp  # noqa: E402
from scripts.experiments import imputer_prauc as e203  # noqa: E402
from scripts.experiments import imputer_utility as iu  # noqa: E402
from src.training import missforest  # noqa: E402
from src.training.imputation_baselines import BaselineImputer  # noqa: E402
from src.training.imputation_metrics import NUMERICAL, mean_mode_baselines  # noqa: E402

SOURCE = hu.STUDY_STATE  # E208's state on medusa1: read only
OUT = Path(os.environ.get("STRONG_UTILITY_H_OUT", "/scratch/diogoneiss/trident-2026-12-14-strong-utility-h"))
STRONG = ("missforest", "condexp", "softimpute", "ice")  # E203's four, imputer_prauc.STRONG
GROUPS = ("missforest", "linear")  # imputer_utility's groups that fit them
METHODS = ("naive", "H", *STRONG, "truth")
REPRODUCED = ("naive", "H", "truth")  # E208's CSVs hold these rows of every unit
LEARNERS, PROTOCOLS = hy.LEARNERS, hy.PROTOCOLS
ROWS = 5 * len(METHODS) * len(LEARNERS) * len(PROTOCOLS)
KEY = hp.KEY
MECHANISMS = hp.MECHANISMS
CONFIRMATION = "biodeg"  # ADR 0026; nomao is not among E208's variants
HOST = "medusa"  # medusa1's hostname, as E208's rows carry it
Fitter = Callable[[pd.DataFrame, Sequence[str], Sequence[str]], list[BaselineImputer]]
Unit = tuple[pd.DataFrame, pd.Series, list[hy.Fold], list[str], list[str], list[pd.DataFrame]]


def unit(variant: str, seed: int) -> Unit:
    """E208's unit read back: the table, labels, folds, columns and test cells (H's ledger), every check on the way."""
    from src.training.data import build_folds, prepare_dataset
    from src.training.types import DatasetSpec

    runs = hu.finished(variant, seed)
    assert len(runs) == 1 and hu.trained(variant, seed) and hu.celled(variant, seed), f"{variant} s{seed}: not one finished E208 unit"
    resolved = json.loads((runs[0] / "hyperparameters.json").read_text())
    assert (resolved["DECODE_CHECKPOINT"], resolved["DECODE_CALIBRATION"]) == ("loss", "none"), f"{variant} s{seed}: not H"
    tests, _, _ = hy.unit_cells(SOURCE, variant, seed)  # asserts each fold's cells, truth and H's fill equal H's own ledger
    dataset = prepare_dataset(DatasetSpec.from_name(variant, None))
    labels = dataset.frame[dataset.label_column].reset_index(drop=True)
    assert labels.notna().all(), "a label is missing"
    features = dataset.frame.drop(columns=[dataset.label_column]).reset_index(drop=True)
    folds = [(np.asarray(f.train_indices), np.asarray(f.test_indices)) for f in build_folds(dataset.frame, dataset.label_column, 5, seed)]
    for ordinal, ((_, test_index), test) in enumerate(zip(folds, tests, strict=True), start=1):
        gaps = features.iloc[test_index].isna().to_numpy()
        local, position = test["row"].to_numpy(dtype=int), features.columns.get_indexer(pd.Index(test["column"]))
        assert (position >= 0).all() and gaps.sum() == len(test) and gaps[local, position].all(), \
            f"{variant} s{seed} fold {ordinal}: the cells do not cover exactly the fold's gaps"
    return features, labels, folds, list(dataset.numerical_columns), list(dataset.categorical_columns), tests


def fills(features: pd.DataFrame, folds: list[hy.Fold], numerical: list[str], categorical: list[str],
          tests: list[pd.DataFrame], fitters: Sequence[Fitter]) -> list[dict[str, np.ndarray]]:
    """Per fold, the seven fills of the ledger's cells, in the ledger's order."""
    out = []
    for (train_index, test_index), cells in zip(folds, tests, strict=True):
        train = features.iloc[train_index].reset_index(drop=True)
        test = features.iloc[test_index].reset_index(drop=True)
        local, position = cells["row"].to_numpy(dtype=int), features.columns.get_indexer(pd.Index(cells["column"]))
        naive = dict(mean_mode_baselines(train, numerical, categorical))
        fold = {"naive": cells["column"].map(naive).to_numpy(dtype=object), "H": cells["model"].to_numpy(dtype=object),
                "truth": cells["actual"].to_numpy(dtype=object)}
        hidden = np.zeros(test.shape, dtype=bool)
        hidden[local, position] = True
        for fit in fitters:
            for imputer in fit(train, numerical, categorical):
                guesses = imputer.impute(test, hidden).to_numpy(dtype=object)[local, position]
                fold[imputer.name] = np.array([float(g) if kind == NUMERICAL else str(g) for g, kind in zip(guesses, cells["kind"])], dtype=object)
        assert set(fold) == set(METHODS), sorted(fold)
        out.append(fold)
    return out


def score(variant: str, seed: int, features: pd.DataFrame, labels: pd.Series, folds: list[hy.Fold], numerical: list[str],
          categorical: list[str], tests: list[pd.DataFrame], per_fold: list[dict[str, np.ndarray]]) -> pd.DataFrame:
    """The unit's rows, per fold, method, learner and protocol, PR AUC and macro-F1: ``hybrid_utility.score``'s loop."""
    blank = features.to_numpy(dtype=object, copy=True)
    blocks = {m: blank.copy() for m in METHODS}
    for (_, test_index), cells, fold in zip(folds, tests, per_fold, strict=True):
        local, position = cells["row"].to_numpy(dtype=int), features.columns.get_indexer(pd.Index(cells["column"]))
        for method in METHODS:
            blocks[method][test_index[local], position] = fold[method]
    tables: dict[str, pd.DataFrame] = {}
    for method, block in blocks.items():
        table = pd.DataFrame(block, columns=features.columns)
        assert not table.isna().any().any(), f"{method}: a gap is left unfilled"
        table[numerical] = table[numerical].astype(float)
        table[categorical] = table[categorical].astype(str)
        tables[method] = table
    for column in categorical:  # a fill the learner would read as a new category (say "1.0" for "1") stops the unit
        known = set(tables["truth"][column])
        for method in METHODS:
            assert set(tables[method][column]) <= known, f"{method}, {column}: a category the column does not have"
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
                                 "host": host, **hy.THREADS})
    out = pd.DataFrame(rows)
    assert len(out) == ROWS and not out.duplicated(["fold", "method", "learner", "protocol"]).any(), len(out)
    return out


def run(variant: str, seed: int) -> None:
    path = OUT / "csv" / f"{variant}_s{seed}.csv"
    if path.exists():
        print("SKIP", path.name)
        return
    assert not hu.SMOKE and variant in hu.VARIANTS and seed in hu.SEEDS, (variant, seed)
    assert socket.gethostname() == HOST, f"medusa1 only, not {socket.gethostname()}"
    assert set(hy.THREADS.values()) == {"4"} and iu.THREADS == 4, f"threads must be 4: {hy.THREADS}, IMPUTER_THREADS {iu.THREADS}"
    warnings.filterwarnings("ignore")
    missforest.THREADS = iu.THREADS
    start = time.time()
    features, labels, folds, numerical, categorical, tests = unit(variant, seed)
    per_fold = fills(features, folds, numerical, categorical, tests, [iu._fitter(g) for g in GROUPS])
    table = score(variant, seed, features, labels, folds, numerical, categorical, tests, per_fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")  # a killed unit leaves no CSV
    table.to_csv(part, index=False)
    part.replace(path)
    print(f"DONE {path.name} {time.time() - start:.0f} s", flush=True)


def inputs() -> int:
    """No score: every E208 unit read back through ``unit``, whose assertions are the check."""
    cells = 0
    for variant, seed in hu.units():
        features, _, _, _, categorical, tests = unit(variant, seed)
        cells += sum(len(t) for t in tests)
        for column in categorical:  # score()'s category check, on H's fill, ahead of the fits
            known = set(features[column].dropna().astype(str))
            for test in tests:
                part = test[test["column"] == column]
                assert set(part["model"].astype(str)) <= known | set(part["actual"].astype(str)), f"{variant} s{seed} {column}"
    print(f"E208 inputs: {len(hu.units())} of 66 units, each one finished H run (loss/none in hyperparameters.json) with its "
          f"selection and cells files; on every fold the test cells, truth and H's fill equal H's own ledger and cover exactly "
          f"the fold's gaps, and H's categorical fills are categories of their column; {cells} test cells in all")
    return 0


def _files(root: Path) -> dict[tuple[str, int], Path]:
    return {(v, s): root / "csv" / f"{v}_s{s}.csv" for v in hu.VARIANTS for s in hu.SEEDS}


def load(root: Path) -> pd.DataFrame:
    """Every unit's rows; refuses a missing, short or duplicated unit."""
    files = _files(root)
    missing = [p.name for p in files.values() if not p.exists()]
    assert not missing, f"{len(missing)} units missing: {missing[:3]}"
    frames = [pd.read_csv(p) for p in files.values()]
    for (variant, seed), frame in zip(files, frames):
        assert len(frame) == ROWS and set(frame["variant"]) == {variant} and set(frame["seed"]) == {seed}, (variant, seed, len(frame))
    data = pd.concat(frames, ignore_index=True)
    assert not data.duplicated(KEY).any(), "a row appears twice"
    data["mechanism"] = data["variant"].map(hu.mechanism)
    return data


def check(root: Path, source: Path) -> int:
    """No score: units, rows, methods, finite values, pairs, one host and thread setting; E208's rows reproduced (counts)."""
    files = _files(root)
    done = sum(p.exists() for p in files.values())
    print(f"units {done}/{len(files)}")
    if done < len(files):
        return 1
    data = load(root)
    assert set(data["method"]) == set(METHODS) and set(data["learner"]) == set(LEARNERS) and set(data["protocol"]) == set(PROTOCOLS)
    finite = bool(np.isfinite(data[["prauc", "f1"]].to_numpy(dtype=float)).all())
    print(f"rows {len(data)} ({ROWS} per unit); methods {sorted(set(data['method']))}; PR AUC and macro-F1 finite on every row: {finite}")
    counts = data.drop_duplicates(["variant", "seed", "fold"]).groupby("mechanism").size().to_dict()
    print("pairs per mechanism:", ", ".join(f"{m} {counts.get(m, 0)} (registered {hp.PAIRS[m]})" for m in MECHANISMS))
    threads = data[list(hy.THREADS)].astype(str).drop_duplicates()
    hosts = sorted(set(data["host"]))
    one = hosts == [HOST] and threads.to_dict("records") == [{k: "4" for k in hy.THREADS}]
    print(f"hosts {hosts}; thread settings {threads.to_dict('records')}: {'medusa1, threads 4' if one else 'NOT medusa1 at threads 4 alone'}")
    old = pd.concat([pd.read_csv(source / "csv" / f"{v}_s{s}.csv") for v, s in files], ignore_index=True)
    old = old[old["method"].isin(REPRODUCED)]
    both = data[data["method"].isin(REPRODUCED)].merge(old[KEY + ["prauc", "f1"]], on=KEY, suffixes=("", "_e208"), validate="one_to_one")
    gap = np.abs(both[["prauc", "f1"]].to_numpy(dtype=float) - both[["prauc_e208", "f1_e208"]].to_numpy(dtype=float))
    print(f"naive, H and truth rows equal to E208's on PR AUC and macro-F1: {int((gap == 0).all(axis=1).sum())}/{len(both)} "
          f"(of {len(old)} in E208's files); largest |difference| {gap.max():.2e}")
    ok = finite and one and len(both) == len(old) and all(counts.get(m, 0) == hp.PAIRS[m] for m in MECHANISMS)
    print("check", "passed" if ok else "FAILED")
    return 0 if ok else 1


def tier(calls: Sequence[str]) -> str:
    """E203's call per mechanism, on the four pairs' words (``hp._call``: higher, lower, no verdict)."""
    higher, lower = calls.count("higher"), calls.count("lower")
    return "leads" if higher >= 2 and lower == 0 else "trails" if lower >= 2 and higher == 0 else "neither"


def tally(root: Path, source: Path) -> dict[str, str]:
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        passed = check(root, source) == 0
    assert passed, "the check fails: no read\n" + printed.getvalue()
    data = load(root)
    words: dict[str, dict[tuple[str, str], str]] = {}
    for measure, protocol, title in (("prauc", "complete", "PR AUC (primary)"), ("f1", "complete", "macro-F1, the same fits (beside)"),
                                     ("prauc", "own", "PR AUC, learner fitted on each fill's own rows (beside, no call)")):
        print(f"\n## {title}: H − imputer, mean of logistic regression and the MLP, paired by (variant, seed, fold)")
        found: dict[tuple[str, str], str] = {}
        words[f"{measure}_{protocol}"] = found
        for mechanism in MECHANISMS:
            part = data[data["mechanism"] == mechanism]
            for imputer in STRONG:
                per_seed = hp._differences(part, "H", imputer, measure, protocol)
                if (measure, protocol) == ("prauc", "complete"):
                    assert sum(len(d) for d in per_seed) == hp.PAIRS[mechanism], (mechanism, imputer)
                found[mechanism, imputer] = hp._call(per_seed)[0]
                print(hp._line(f"{mechanism} − {imputer}", per_seed))
    pr, f1 = words["prauc_complete"], words["f1_complete"]
    calls: dict[str, str] = {}
    print("\n## Call per mechanism (PR AUC, the four strong imputers)")
    for mechanism in MECHANISMS:
        c = [pr[mechanism, imputer] for imputer in STRONG]
        calls[mechanism] = tier(c)
        print(f"- {mechanism}: H higher than {c.count('higher')}, lower than {c.count('lower')}, no verdict {c.count('no verdict')} "
              f"-> {calls[mechanism]} the strong tier")
    opposite = [k for k in pr if {pr[k], f1[k]} == {"higher", "lower"}]
    moved = [k for k in pr if pr[k] != f1[k] and k not in opposite]
    print("\n## PR AUC against macro-F1, the same twelve pairs (description)")
    print(f"- reversed (H higher on one measure, lower on the other): {opposite or 'none'}")
    print(f"- a call on one measure, no verdict on the other: {moved or 'none'}")
    print(f"\n## The primary without {CONFIRMATION} (ADR 0026's confirmation table; beside, no call)")
    rest = data[data["variant"].map(lambda v: not v.startswith(CONFIRMATION + "_"))]
    for mechanism in MECHANISMS:
        part = rest[rest["mechanism"] == mechanism]
        for imputer in STRONG:
            print(hp._line(f"{mechanism} − {imputer}", hp._differences(part, "H", imputer, "prauc", "complete")))
    levels = data[data["protocol"] == "complete"].groupby(["mechanism", "method"])["prauc"].mean().unstack(0)[list(MECHANISMS)]
    anchor = all(levels[m].idxmax() == "truth" and levels[m].idxmin() == "naive" for m in MECHANISMS)
    print("\n## Levels, mean PR AUC (complete) by mechanism and method (descriptive)")
    print(levels.round(4).to_string())
    print(f"Sanity anchor (E203's): the truth highest and the mean/mode fill lowest in every mechanism: "
          f"{'holds' if anchor else 'FAILS, the read is not trusted'}")
    return {**calls, "anchor": str(anchor), "reversed": str(opposite)}


def _fabricate(seed: int, shape: str) -> Unit:
    """A small table of one of hybrid_utility's shapes with E208-like test cells (H's fill near the truth)."""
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
    tests = []
    for _, test_index in folds:
        records = []
        for r, c in zip(*np.nonzero(holes[test_index])):
            name, truth = str(features.columns[c]), full.iloc[test_index[r], c]
            kind = NUMERICAL if name in numerical else "categorical"
            model: object = float(truth) + rng.normal(0, 0.1) if kind == NUMERICAL else truth
            records.append({"row": int(r), "column": name, "kind": kind, "actual": truth, "model": model})
        tests.append(pd.DataFrame(records))
    return features, labels, folds, numerical, categorical, tests


class _Copy:
    """A fake imputer that fills each hidden cell from a fixed table, named as one of the four."""

    def __init__(self, name: str, source: pd.DataFrame) -> None:
        self.name, self.source = name, source

    def fit(self, frame: pd.DataFrame) -> None:
        return None

    def impute(self, frame: pd.DataFrame, hidden: np.ndarray) -> pd.DataFrame:
        return self.source


def selftest() -> None:
    assert not hu.SMOKE, "run the selftest without HYBRID_UTILITY_SMOKE"
    assert STRONG == e203.STRONG and LEARNERS == e203.LEARNERS == iu.LEARNERS and PROTOCOLS == hp.PROTOCOLS
    assert list(hp.PAIRS.values()) == [180, 90, 60] and len(hu.units()) == 66 and ROWS == 140
    assert [tier(c) for c in (["higher"] * 2 + ["no verdict"] * 2, ["higher"] * 3 + ["lower"], ["lower"] * 2 + ["no verdict"] * 2,
                              ["lower"] * 4, ["higher", "lower", "no verdict", "no verdict"], ["higher"] + ["no verdict"] * 3)] == \
        ["leads", "neither", "trails", "trails", "neither", "neither"]
    template = None
    for shape in hy.SHAPES:
        features, labels, folds, numerical, categorical, tests = _fabricate(3, shape)
        real = fills(features, folds, numerical, categorical, tests, [iu._fitter(g) for g in GROUPS])  # the real four
        assert all(set(f) == set(METHODS) and all(len(v) == len(t) for v in f.values()) for f, t in zip(real, tests))
        table = score("fab_60nan", 3, features, labels, folds, numerical, categorical, tests, real)
        assert len(table) == ROWS and set(table["method"]) == set(METHODS) and np.isfinite(table[["prauc", "f1"]]).all().all()
        truth = table[table["method"] == "truth"].pivot_table(index=["fold", "learner"], columns="protocol", values="prauc")
        assert np.array_equal(truth["complete"], truth["own"])
        # a fake ICE returning the truth (and SoftImpute returning H's fill), through fills(), scores the truth's (H's) rows exactly
        swapped = []
        for (train_index, test_index), cells, f in zip(folds, tests, real):
            test = features.iloc[test_index].reset_index(drop=True)
            local, position = cells["row"].to_numpy(dtype=int), features.columns.get_indexer(pd.Index(cells["column"]))
            copies = []
            for column in ("actual", "model"):
                block = test.to_numpy(dtype=object, copy=True)
                block[local, position] = cells[column].to_numpy(dtype=object)
                copies.append(pd.DataFrame(block, columns=test.columns))

            def fake(*_: object, copies: list[pd.DataFrame] = copies) -> list[BaselineImputer]:
                return [_Copy("ice", copies[0]), _Copy("softimpute", copies[1]), _Copy("missforest", copies[0]), _Copy("condexp", copies[1])]

            made = fills(features, [(train_index, test_index)], numerical, categorical, [cells], [fake])[0]
            swapped.append({**f, "ice": made["ice"], "softimpute": made["softimpute"]})
        again = score("fab_60nan", 3, features, labels, folds, numerical, categorical, tests, swapped).set_index(["fold", "method", "learner", "protocol"])
        for copied, method in (("ice", "truth"), ("softimpute", "H")):
            for protocol in PROTOCOLS:
                a = again.xs((copied, protocol), level=("method", "protocol"))[["prauc", "f1"]].to_numpy()
                b = again.xs((method, protocol), level=("method", "protocol"))[["prauc", "f1"]].to_numpy()
                assert np.array_equal(a, b), (shape, copied, method, protocol)
        bad = [dict(f) for f in real]
        if categorical:
            bad[0]["missforest"] = np.array([g + ".0" if isinstance(g, str) else g for g in bad[0]["missforest"]], dtype=object)
            try:
                score("fab_60nan", 3, features, labels, folds, numerical, categorical, tests, bad)
            except AssertionError:
                pass
            else:
                raise AssertionError("a fill outside the column's categories was scored")
        template = table if shape == "numerical" else template
    assert template is not None
    # check and tally on fabricated rows for the 66 units: built to give leads, trails, neither, one reversal
    rng = np.random.default_rng(0)
    level = {"naive": 0.5, "H": 0.8, "truth": 0.95}
    shift = {"MCAR": {"missforest": 0.02, "condexp": 0.03, "softimpute": 0.04, "ice": 0.05},
             "MAR": {"missforest": -0.03, "condexp": -0.02, "softimpute": 0.0, "ice": 0.0},
             "MNAR": {"missforest": 0.03, "condexp": -0.03, "softimpute": 0.0, "ice": 0.0}}  # H − imputer
    with tempfile.TemporaryDirectory() as tmp:
        root, source = Path(tmp) / "e230", Path(tmp) / "e208"
        (root / "csv").mkdir(parents=True)
        (source / "csv").mkdir(parents=True)
        assert check(root, source) == 1, "an empty directory passed the check"
        for variant, seed in hu.units():
            frame = template.assign(variant=variant, seed=seed, host=HOST, **{k: 4 for k in hy.THREADS})
            for method in METHODS:
                rows = frame["method"] == method
                d = shift[hu.mechanism(variant)].get(method)
                base = level[method] if d is None else level["H"] - d
                noise = rng.normal(0, 0.002 if d else 0.01, int(rows.sum()))
                frame.loc[rows, "prauc"] = base + noise
                frame.loc[rows, "f1"] = base + (2 * d if method == "condexp" and hu.mechanism(variant) == "MAR" and d else 0) + noise
            frame.to_csv(root / "csv" / f"{variant}_s{seed}.csv", index=False)
            frame[frame["method"].isin(REPRODUCED)].to_csv(source / "csv" / f"{variant}_s{seed}.csv", index=False)
        assert check(root, source) == 0
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            found = tally(root, source)
        text = printed.getvalue()
        print(text)
        assert (found["MCAR"], found["MAR"], found["MNAR"]) == ("leads", "trails", "neither"), found
        assert found["anchor"] == "True" and found["reversed"] == "[('MAR', 'condexp')]", found
        assert all(f"{n} pairs" in text for n in (180, 90, 60, 165, 75, 45)), "the pair counts with and without biodeg"
        first = next(iter(_files(root).values()))
        saved = pd.read_csv(first)
        for broken, why in ((saved.assign(host=np.where(saved.index < 10, "gorgona8", saved["host"])), "a second host"),
                            (saved.assign(OMP_NUM_THREADS="unset"), "unset threads"), (saved.head(ROWS - 1), "a short unit")):
            broken.to_csv(first, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    status = check(root, source)
                except AssertionError:  # load() refuses a short unit outright
                    status = 1
                assert status == 1, f"the check passed {why}"
                try:
                    tally(root, source)
                except AssertionError:
                    pass
                else:
                    raise AssertionError(f"read with {why}")
        saved.to_csv(first, index=False)
        e208 = source / "csv" / first.name
        old = pd.read_csv(e208)
        old.assign(prauc=old["prauc"] + np.where(old.index == 0, 1e-6, 0.0)).to_csv(e208, index=False)
        reproduced = io.StringIO()
        with contextlib.redirect_stdout(reproduced):
            assert check(root, source) == 0
        assert f"{66 * 60 - 1}/{66 * 60}" in reproduced.getvalue() and "1.00e-06" in reproduced.getvalue(), reproduced.getvalue()
        old.to_csv(e208, index=False)
        pd.concat([saved, saved]).to_csv(first, index=False)
        try:
            load(root)
        except AssertionError:
            pass
        else:
            raise AssertionError("a duplicated unit was read")
    print("selftest passed: the tier rule as a truth table; on an all-numerical, a mixed and an all-categorical fabricated table "
          "the real missForest and linear fits fill every cell and score 140 rows; a fake imputer returning the truth (H's fill) "
          "scores the truth's (H's) rows exactly; a fill off the column's categories is refused; on fabricated rows for the 66 "
          "units the check, the reproduction count, the calls leads/trails/neither, one reversal, the anchor, the lines without "
          "biodeg, and the refusal of a second host, unset threads, a short and a duplicated unit")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv == ["--units"]:
        print("\n".join(f"{v} {s}" for v, s in hu.units()))
    elif argv == ["--inputs"]:
        sys.exit(inputs())
    elif argv[:1] == ["run"] and len(argv) == 3:
        run(argv[1], int(argv[2]))
    elif argv == ["--check"]:
        sys.exit(check(OUT, SOURCE))
    elif argv == ["--tally"]:
        tally(OUT, SOURCE)
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
