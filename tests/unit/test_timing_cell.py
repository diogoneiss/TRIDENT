"""E236's timing pass (scripts/explore/timing_cell.py): each stretch of a fold lands in its own bucket, on a fake clock
and stand-ins for the stage functions; no model is trained."""

import os
import time
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from scripts.explore import timing_cell
from src import models as _models
from src.training import decoding as _decoding, runner as _runner
from src.training.imputation_baselines import MeanModeImputer

# The fakes below take other arguments than the real stage functions.
models: Any = _models
decoding: Any = _decoding
runner: Any = _runner


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [0.0]
    monkeypatch.setattr(timing_cell, "_now", lambda: now[0])
    return now


def test_trident_buckets(monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    def tick(seconds: float) -> None:
        clock[0] += seconds

    def predict(model: object, data: object) -> None:
        tick(2)

    def population(*args: Any) -> pd.DataFrame:
        models.TridentDecoder.predict(None, None)
        tick(3)  # the per-cell frame
        return pd.DataFrame({"row": range(int(args[0]))})

    def induced(*args: object) -> Any:
        tick(5)  # encoding the gaps and the truth
        return decoding._score_population(6)

    def decoder(**kwargs: Any) -> SimpleNamespace:
        decoding._score_population(99)  # during training: not counted
        tick(100)
        decoding.BaselineScorer(None, [], [], None)
        tick(1)
        decoding._score_population(4)
        tick(50)  # scoring, excluded
        decoding._score_induced_missing(None)
        tick(20)
        return SimpleNamespace(result=SimpleNamespace(metrics={}))

    for owner, name, fake in [(runner, "train_pretrainer", lambda *a: tick(10)), (runner, "train_and_evaluate_decoder", decoder),
                              (decoding, "_score_population", population), (decoding, "_score_induced_missing", induced),
                              (models.TridentDecoder, "predict", predict)]:
        monkeypatch.setattr(owner, name, fake)
    timer = timing_cell.TridentClock()
    with timer.patched():
        for fold in (1, 2):
            runner.train_pretrainer()
            runner.train_and_evaluate_decoder(fold_ordinal=fold)
        rows = timer.rows()
        decoding.BaselineScorer(None, [], [], None)
        with pytest.raises(RuntimeError, match="second top-level"):
            decoding._score_population(4)
    assert decoding._score_population is population and runner.train_pretrainer is not None
    assert models.TridentDecoder.predict is predict
    assert sorted(rows) == [1, 2]
    for row in rows.values():
        assert row["pretrain_seconds"] == 10 and row["decode_train_seconds"] == 105  # the training-time call's 5 too
        assert row["fit_seconds"] == 115
        assert row["impute_window_seconds"] == (1 + 2 + 3) + (5 + 2 + 3) and row["predict_seconds"] == 4
        assert row["impute_seconds"] == 4 and row["total_seconds"] == 115 + 4  # the forward passes alone
        assert (row["n_cells_masked"], row["n_cells_induced"]) == (4, 6)
        assert not [key for key in row if "score" in key]


def test_offline_times_impute_and_fit(monkeypatch: pytest.MonkeyPatch, clock: list[float]) -> None:
    class Slow(MeanModeImputer):
        def impute(self, frame: pd.DataFrame, hidden: Any) -> pd.DataFrame:
            clock[0] += 7
            return super().impute(frame, hidden)

    def fit(train: pd.DataFrame, numerical: Any, categorical: Any) -> list[Slow]:
        clock[0] += 30
        imputer = Slow(numerical, categorical)
        imputer.fit(train)
        return [imputer]

    monkeypatch.setattr(timing_cell, "fit_tabpfn_imputers", fit)
    train = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [1.0, 1.0, 4.0]})
    cells = pd.DataFrame([{"row": 0, "column": "a", "kind": "numerical", "population": "masked", "actual": 0.0,
                           "imputed": 0.0, "confidence": float("nan"), "actual_original": 0.0}])
    score = timing_cell.offline_scorer("tabpfn")(train, ["a", "b"], [])
    metrics = score(train, cells, {"a": 1.0, "b": 2.0})
    assert dict(metrics) == {"fit_seconds": 30, "impute_seconds": 7, "n_cells": 1}  # no score leaves the fold
    with pytest.raises(ValueError, match="numerical-only"):
        timing_cell.offline_scorer("remasker")(train, ["a"], ["b"])


def test_exclusive_needs_every_poll_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    listings: list[list[str] | None] = [[], ["42, python, 900 MiB"], []]
    monkeypatch.setattr(timing_cell, "_others_on_card", lambda: listings.pop(0) if listings else [])
    with timing_cell.watched_card(every=0.01) as polls:
        while listings[1:]:
            time.sleep(0.001)
    assert polls[0] == polls[-1] == [] and ["42, python, 900 MiB"] in polls  # a job between start and end is seen


def test_others_on_card_needs_own_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    listing = ""

    def run(*args: Any, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(stdout=listing)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr("subprocess.run", run)
    listing = f"{os.getpid()}, python, 1 MiB\n7, other, 2 MiB\n"
    assert timing_cell._others_on_card() == ["7, other, 2 MiB"]
    listing = "7, other, 2 MiB\n"
    assert timing_cell._others_on_card() is None  # another card was read
