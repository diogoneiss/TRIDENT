"""E271 (ticket 137): TabPFN v3.5 held fixed, the way its predictions become fills varied. Exploration tables only.

    TABPFN_MODEL_CACHE_DIR=<weights> python -B scripts/explore/e271_routes.py run <out> <variant> <seed> [--folds 1,2] [--arms e8_alone_mean,e1_fed_near_1]
    ... gate <out> <reference fills dir> [<variant>_s<seed> ...]   the arm e8_alone_mean against the wrapper's own fills
    ... selftest                                                   no weights needed

``run`` writes ``<out>/<variant>_s<seed>.csv``, one row a fold, and the fills to ``<out>/fills/``. One arm is
``e<estimators>_<conditioning>_<readout>``:

- ``alone``: every other gap of the row stays NaN (this repository's wrapper). ``fed``: one pass over the columns in the table's
  order, each column's fills entering the rows the next columns are asked with (OTBench's adapter over ``tabpfn-extensions``).
- ``mean``: predictive mean, most probable class. ``median``: predictive median, most probable class. ``draw``: one draw of the
  predictive distribution. ``near``: OTBench's own, a number at temperature 1e-9 (inside the most probable bar), a class drawn from the
  untempered probabilities. ``draw`` and ``near`` have three repetitions, ``_1`` to ``_3``: average their scores, never their fills.

A column's predictor is fitted once per ensemble size, on the training rows where the column is observed, gaps left NaN: what the
wrapper does, and what ``density_`` of ``tabpfn-extensions`` 0.7.0 does. So the arms of one size differ in nothing but the rows
asked and the readout, and share each forward pass. ``--arms`` runs some of them (E273), with the fills the whole set gives.
"""

from __future__ import annotations

import argparse
import copy
import csv
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.backfill_baseline_imputers import FoldScorer, recompute_folds  # noqa: E402
from scripts.experiments.fold_fills_export import FoldScorers, read_fills, read_population  # noqa: E402
from src.embedder import as_category_strings  # noqa: E402
from src.training.imputation_baselines import BaselineImputer, MeanModeImputer  # noqa: E402
from src.training.tabpfn_baseline import PREDICT_ROWS, Factory, Kind, TabPFNImputer, tabpfn_factory  # noqa: E402

SIZES = (8, 1)
DRAWS = (1, 2, 3)
NEAR_ZERO = 1e-9  # OTBench's impute.temperature
ALONE = ("mean", "median", *(f"{kind}_{k}" for kind in ("near", "draw") for k in DRAWS))
FED = ("mean", *(f"near_{k}" for k in DRAWS))
READOUTS = {"alone": ALONE, "fed": FED}
ARMS = [f"e{size}_{how}_{readout}" for size in SIZES for how, readouts in READOUTS.items() for readout in readouts]


def sized(build: Factory, size: int) -> Factory:
    def factory(kind: Kind, categorical: list[int]) -> Any:
        estimator = build(kind, categorical)
        estimator.set_params(n_estimators=size)
        return estimator

    return factory


def read(prediction: NDArray[Any] | Mapping[str, Any], readout: str, rows: slice, key: Sequence[int]) -> NDArray[np.float64]:
    """One readout of a column's prediction (class probabilities, or the regressor's full output) on some of its rows."""
    kind, _, repetition = readout.partition("_")
    generator = int(np.random.SeedSequence([*key, int(repetition or 0)]).generate_state(1)[0])
    if isinstance(prediction, np.ndarray):
        chances = prediction[rows]
        if kind in ("mean", "median"):
            return np.asarray(chances.argmax(axis=1), dtype=float)
        torch.manual_seed(generator)
        drawn: torch.Tensor = torch.distributions.Categorical(probs=torch.as_tensor(chances)).sample()  # type: ignore[no-untyped-call]
        return np.asarray(drawn.numpy(), dtype=float)
    if kind in ("mean", "median"):
        return np.asarray(prediction[kind][rows], dtype=float)
    torch.manual_seed(generator)
    sample = prediction["criterion"].sample(prediction["logits"][rows], t=NEAR_ZERO if kind == "near" else 1.0)
    return np.asarray(sample.numpy(), dtype=float)


def ask(estimator: Any, rows: NDArray[np.float64], categorical: bool) -> NDArray[Any] | dict[str, Any]:
    parts = [rows[start:start + PREDICT_ROWS] for start in range(0, len(rows), PREDICT_ROWS)]
    if categorical:
        return np.concatenate([estimator.predict_proba(part) for part in parts])
    if getattr(estimator, "is_constant_target_", False):
        raise ValueError("constant target: ask for its mean instead")
    full = [estimator.predict(part, output_type="full") for part in parts]
    return {"mean": np.concatenate([f["mean"] for f in full]), "median": np.concatenate([f["median"] for f in full]),
            "logits": torch.cat([f["logits"].detach().float().cpu() for f in full]),
            "criterion": copy.deepcopy(full[0]["criterion"]).float().cpu()}


class Routes:
    """Every arm of one ensemble size on one fold. ``fills`` runs once per (frame, hidden) and serves each ``Arm``."""

    def __init__(self, size: int, wrapper: TabPFNImputer, key: Sequence[int], wanted: Sequence[str] = ARMS) -> None:
        self.size, self.wrapper, self.key = size, wrapper, [*key, size]
        self.readouts = {how: [r for r in readouts if f"e{size}_{how}_{r}" in wanted] for how, readouts in READOUTS.items()}
        self._last: tuple[tuple[int, bytes], dict[str, pd.DataFrame]] | None = None

    def fills(self, frame: pd.DataFrame, hidden: NDArray[np.bool_]) -> dict[str, pd.DataFrame]:
        key = id(frame), hidden.tobytes()
        if self._last is None or self._last[0] != key:
            state = np.random.get_state()
            try:
                with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []):
                    self._last = key, self._compute(frame, hidden | frame.isna().to_numpy())
            finally:
                np.random.set_state(state)
        return self._last[1]

    def _compute(self, frame: pd.DataFrame, missing: NDArray[np.bool_]) -> dict[str, pd.DataFrame]:
        w = self.wrapper
        base = w._matrix(frame, missing)
        arms = {(how, readout): base.copy() for how, readouts in self.readouts.items() for readout in readouts}
        fed = self.readouts["fed"]
        for position, column in enumerate(map(str, frame.columns)):
            j, fitted, classes = w._order.index(column), w._fitted[column], w._classes.get(column)
            asked = np.flatnonzero(missing[:, position])
            if not len(asked):
                continue
            if fitted.estimator is None or getattr(fitted.estimator, "is_constant_target_", False):
                constant = float(classes.index(str(fitted.constant))) if classes else float(fitted.constant)
                for matrix in arms.values():
                    matrix[asked, j] = constant
                continue
            blocks = [base[asked], *(arms["fed", readout][asked] for readout in fed)]
            stacked = np.concatenate(blocks)[:, fitted.features]
            predicted = ask(fitted.estimator, stacked, classes is not None)
            codes = np.asarray(fitted.estimator.classes_, dtype=float) if classes else None
            for (how, readout), matrix in arms.items():
                start = len(asked) * (0 if how == "alone" else 1 + fed.index(readout))
                values = read(predicted, readout, slice(start, start + len(asked)), [*self.key, j])
                matrix[asked, j] = values if codes is None else codes[values.astype(int)]
        return {f"e{self.size}_{how}_{readout}": self._frame(frame, missing, matrix) for (how, readout), matrix in arms.items()}

    def _frame(self, frame: pd.DataFrame, missing: NDArray[np.bool_], matrix: NDArray[np.float64]) -> pd.DataFrame:
        w, columns = self.wrapper, {}
        for position, column in enumerate(map(str, frame.columns)):
            gaps, guesses = missing[:, position], matrix[missing[:, position], w._order.index(column)]
            if column in w._classes:
                values: NDArray[Any] = as_category_strings(frame[column]).astype(object)
                values[gaps] = np.array(w._classes[column], dtype=object)[guesses.astype(int)]
            else:
                values = frame[column].to_numpy(dtype=float).copy()
                values[gaps] = guesses
            columns[column] = values
        return pd.DataFrame(columns, index=frame.index)


class Arm:
    def __init__(self, name: str, routes: Routes) -> None:
        self.name, self.routes = name, routes

    def fit(self, frame: pd.DataFrame) -> None:
        """Its ``Routes`` holds the fitted predictors."""

    def impute(self, frame: pd.DataFrame, hidden: NDArray[np.bool_]) -> pd.DataFrame:
        return self.routes.fills(frame, hidden)[self.name]


def fit_arms(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str], build: Factory, key: Sequence[int],
             wanted: Sequence[str] = ARMS) -> list[BaselineImputer]:
    arms: list[BaselineImputer] = []
    for size in SIZES:
        names = [name for name in ARMS if name in wanted and name.startswith(f"e{size}_")]
        if not names:
            continue
        wrapper = TabPFNImputer(numerical, categorical, sized(build, size), context_rows=None, max_classes=None)
        wrapper.fit(train)
        routes = Routes(size, wrapper, key, names)
        arms += [Arm(name, routes) for name in names]
    return arms


def run(out: Path, variant: str, seed: int, wanted: Sequence[int], names: Sequence[str] = ARMS) -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    path = out / f"{variant}_s{seed}{'' if len(wanted) == 5 else '_folds' + ''.join(map(str, wanted))}.csv"
    if path.exists():
        print(f"SKIP {path.name}: done", flush=True)
        return
    (out / "fills").mkdir(parents=True, exist_ok=True)
    build = tabpfn_factory("cuda" if torch.cuda.is_available() else "cpu", "v3.5")
    population, number, started = read_population(variant), 0, time.time()

    def fit(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> tuple[list[BaselineImputer], dict[str, float]]:
        naive = MeanModeImputer(numerical, categorical)
        naive.fit(train)
        return [naive, *(fit_arms(train, numerical, categorical, build, [seed, number], names) if number in wanted else [])], {}

    scorers = FoldScorers(fit, 5, out / "fills", path.stem, population=population, seed=seed)

    def factory(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> FoldScorer:
        nonlocal number
        number += 1
        score = scorers(train, numerical, categorical)

        def one(test: pd.DataFrame, cells: pd.DataFrame, naive: Mapping[str, float | str]) -> Mapping[str, float]:
            read_here = number in wanted and not cells.empty and bool((cells["population"] == population).all())
            return score(test, cells, naive) if read_here else {}

        return one

    folds = recompute_folds(variant, seed, 5, 0.2, [], fold_scorer=factory, on_fold=scorers.on_fold, fold_preprocessing="fold")
    folds = {fold: metrics for fold, metrics in folds.items() if fold in wanted}
    columns = sorted({key for metrics in folds.values() for key in metrics})
    with path.with_suffix(".partial").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "seed", "fold", *columns])
        writer.writerows([variant, seed, fold, *(metrics.get(column, "") for column in columns)] for fold, metrics in sorted(folds.items()))
    path.with_suffix(".partial").rename(path)
    peak = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0
    print(f"DONE {path.name}: {len(folds)} folds, {time.time() - started:.0f} s, peak {peak:.1f} GB", flush=True)


def gate(out: Path, reference: Path, stems: Sequence[str]) -> int:
    """The wrapper's arm must be the wrapper. Rows asked together move a fill slightly, so numbers agree within a tolerance."""
    bad = 0
    for path in sorted((out / "fills").glob("*.csv")):
        other = reference / path.name.replace("_folds" + path.stem[-1], "")
        if (stems and not path.stem.startswith(tuple(stems))) or not other.exists():
            continue
        a, b = read_fills(path), read_fills(other)
        if a[["row", "column"]].values.tolist() != b[["row", "column"]].values.tolist():
            raise ValueError(f"{path.name}: not the same cells")
        numbers = (a["kind"] == "numerical").to_numpy()
        ours, theirs = a["e8_alone_mean"].to_numpy(), b["tabpfn"].to_numpy()
        gap = np.abs(ours[numbers].astype(float) - theirs[numbers].astype(float))
        same = float((ours[~numbers] == theirs[~numbers]).mean()) if (~numbers).any() else 1.0
        ok = same >= 0.995 and (not len(gap) or float(np.quantile(gap, 0.99)) <= 0.05)
        bad += not ok
        print(f"{path.stem}: {len(a)} cells, scaled gap median {np.median(gap) if len(gap) else 0:.1e} p99 "
              f"{np.quantile(gap, 0.99) if len(gap) else 0:.1e}, same class {same:.4f}: {'ok' if ok else 'STOP'}")
    return bad


class _Fake:
    """Predicts the mean of the features it can see, so a fed row and a row left alone give different fills."""

    is_constant_target_ = False

    def __init__(self, kind: Kind) -> None:
        self.kind, self.n_estimators = kind, 0

    def set_params(self, n_estimators: int) -> None:
        self.n_estimators = n_estimators

    def fit(self, x: NDArray[np.float64], y: NDArray[Any]) -> None:
        assert not np.isnan(np.asarray(y, dtype=float)).any()
        self.classes_ = np.unique(y)

    def predict(self, x: NDArray[np.float64], output_type: str) -> dict[str, Any]:
        mean = np.nan_to_num(np.nanmean(np.column_stack([x, np.zeros(len(x))]), axis=1)) + 1
        return {"mean": mean, "median": mean + 0.5, "logits": torch.as_tensor(mean)[:, None], "criterion": _FakeBars()}

    def predict_proba(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.tile([0.6, 0.4], (len(x), 1))


class _FakeBars(torch.nn.Module):
    def sample(self, logits: torch.Tensor, t: float) -> torch.Tensor:
        return logits[:, 0] + (0.0 if t < 1 else torch.randn(len(logits)))


def selftest() -> None:
    rng = np.random.default_rng(0)
    full = pd.DataFrame({"a": rng.normal(size=60), "x": rng.choice(["p", "q"], 60), "b": rng.normal(size=60), "c": rng.normal(size=60)})
    train, test = full.iloc[:40].reset_index(drop=True), full.iloc[40:].reset_index(drop=True)
    test = test.mask(rng.random(test.shape) < 0.5)
    hidden = test.isna().to_numpy()
    arms = {arm.name: arm for arm in fit_arms(train, ["a", "b", "c"], ["x"], lambda kind, positions: _Fake(kind), [11, 1])}
    assert list(arms) == ARMS and len(ARMS) == 24
    got = {name: arm.impute(test, hidden) for name, arm in arms.items()}
    for name, filled in got.items():
        assert list(filled.columns) == list(test.columns) and not filled.isna().any().any(), name
        assert (filled.to_numpy(dtype=object)[~hidden] == test.to_numpy(dtype=object)[~hidden]).all(), f"{name}: an observed cell moved"
    alone, fed = got["e8_alone_mean"], got["e8_fed_mean"]
    both = hidden[:, 0] & hidden[:, 2]
    first = hidden[:, 0]
    assert np.allclose(alone.loc[first, "a"].astype(float), fed.loc[first, "a"].astype(float)), "nothing is fed to the first column"
    assert both.any() and not np.allclose(alone.loc[both, "b"].astype(float), fed.loc[both, "b"].astype(float)), "a's fills reach b"
    row = int(np.flatnonzero(both)[0])  # by hand: b's fed fill is 1 + the mean of a, c and x as the fed row holds them, and a zero
    code = {"p": 0.0, "q": 1.0}[str(fed.loc[row, "x"])]
    seen = [float(fed["a"].to_numpy()[row]), code, 0.0, *([] if hidden[row, 3] else [float(test["c"].to_numpy()[row])])]
    assert np.isclose(float(fed["b"].to_numpy()[row]), 1 + np.mean(seen)), "later columns stay NaN when an earlier one is asked"
    assert np.allclose(got["e8_alone_median"].loc[first, "a"].astype(float), alone.loc[first, "a"].astype(float) + 0.5)
    assert np.allclose(got["e8_alone_near_1"].loc[first, "a"].astype(float), alone.loc[first, "a"].astype(float))
    drawn = [tuple(got[f"e8_alone_near_{k}"].loc[hidden[:, 1], "x"]) for k in DRAWS]
    assert len(set(drawn)) > 1 and set(alone.loc[hidden[:, 1], "x"]) == {"p"}, "OTBench's classes are drawn, ours are the likeliest"
    again = fit_arms(train, ["a", "b", "c"], ["x"], lambda kind, positions: _Fake(kind), [11, 1])
    assert all(arm.impute(test, hidden).equals(got[arm.name]) for arm in again), "a rerun gives the same draws"
    some = ["e1_fed_near_2", "e8_alone_mean"]
    few = fit_arms(train, ["a", "b", "c"], ["x"], lambda kind, positions: _Fake(kind), [11, 1], some)
    assert {arm.name for arm in few} == set(some) and all(arm.impute(test, hidden).equals(got[arm.name]) for arm in few), "--arms changes no fill"
    print("selftest ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "gate", "selftest"))
    parser.add_argument("rest", nargs="*")
    parser.add_argument("--folds", default="1,2,3,4,5")
    parser.add_argument("--arms", default=",".join(ARMS))
    options = parser.parse_args()
    if unknown := set(options.arms.split(",")) - set(ARMS):
        parser.error(f"no such arms: {sorted(unknown)}")
    if options.command == "selftest":
        selftest()
    elif options.command == "run":
        out, variant, seed = options.rest
        run(Path(out), variant, int(seed), [int(fold) for fold in options.folds.split(",")], options.arms.split(","))
    else:
        sys.exit(1 if gate(Path(options.rest[0]), Path(options.rest[1]), options.rest[2:]) else 0)


if __name__ == "__main__":
    main()
