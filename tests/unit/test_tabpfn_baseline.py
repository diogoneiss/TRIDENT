"""The TabPFN v2 wrapper: column-wise, inductive, hidden cells kept out of the features.

The estimators are a duck-typed fake, so these tests need neither the ``tabpfn`` extra nor its
weights; the fake records what the wrapper hands it.
"""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.training import tabpfn_baseline
from src.training.tabpfn_baseline import TabPFNImputer, fit_tabpfn_imputers


class _Fake:
    def __init__(self, kind: str, categorical: list[int], log: list["_Fake"]) -> None:
        self.kind, self.categorical = kind, categorical
        self.fit_x: np.ndarray = np.empty(0)
        self.fit_y: np.ndarray = np.empty(0)
        self.predicted: list[np.ndarray] = []
        log.append(self)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "_Fake":
        self.fit_x, self.fit_y = x, y
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.predicted.append(x)
        return np.full(len(x), 1 if self.kind == "classifier" else 7.0)


def _factory(log: list[_Fake]) -> Any:
    return lambda kind, categorical: _Fake(kind, categorical, log)


def _mixed(rows: int = 60) -> pd.DataFrame:
    stream = np.random.default_rng(0)
    frame = pd.DataFrame({
        "a": stream.normal(size=rows),
        "b": stream.normal(size=rows),
        "x": stream.choice(["blue", "red"], size=rows),
    })
    frame.loc[[3, 9], "a"] = np.nan
    return frame


def test_fills_only_the_hidden_cells_with_the_estimator_of_their_column() -> None:
    frame, log = _mixed(), []
    imputer = TabPFNImputer(["a", "b"], ["x"], factory=_factory(log))
    before = frame.copy()
    imputer.fit(frame)
    hidden = np.zeros(frame.shape, dtype=bool)
    hidden[[0, 1], 1] = True
    hidden[[2], 2] = True
    filled = imputer.impute(frame, hidden)
    assert frame.equals(before), "the frame is never rewritten"
    assert list(filled.columns) == list(frame.columns)
    assert filled.loc[[0, 1], "b"].tolist() == [7.0, 7.0]
    assert filled.loc[2, "x"] == "red", "class 1 of the sorted training vocabulary"
    mean_a = float(frame["a"].mean())
    np.testing.assert_allclose(filled.loc[[3, 9], "a"].to_numpy(dtype=float), [mean_a, mean_a], err_msg="a gap nobody asked for keeps the column's constant")
    untouched = ~(hidden | frame.isna().to_numpy())
    np.testing.assert_array_equal(filled[["a", "b"]].to_numpy(dtype=float)[untouched[:, :2]], frame[["a", "b"]].to_numpy(dtype=float)[untouched[:, :2]])
    assert [f.kind for f in log] == ["regressor", "regressor", "classifier"]


def test_hidden_cells_enter_the_features_as_gaps_and_categories_as_indices() -> None:
    frame, log = _mixed(), []
    imputer = TabPFNImputer(["a", "b"], ["x"], factory=_factory(log))
    imputer.fit(frame)
    hidden = np.zeros(frame.shape, dtype=bool)
    hidden[0, 0] = True  # row 0's ``a`` is asked for
    hidden[0, 1] = True  # and its ``b`` is hidden too, so ``a``'s estimator must not see it
    imputer.impute(frame, hidden)
    by_target = {"a": log[0], "b": log[1], "x": log[2]}
    asked = by_target["a"].predicted[0]
    # ``a``'s features are b and x, in that order; b is hidden in row 0.
    assert np.isnan(asked[0, 0])
    assert asked[0, 1] == float(["blue", "red"].index(frame.loc[0, "x"]))
    assert by_target["a"].categorical == [1], "x is the second of a's features"
    assert by_target["x"].categorical == [], "x's own features are all numbers"
    assert not np.isnan(by_target["a"].fit_y).any(), "the context holds observed targets only"
    assert len(by_target["a"].fit_y) == 58


def test_the_context_is_capped_by_a_fixed_subsample() -> None:
    frame = _mixed(200)
    sizes = []
    for _ in range(2):
        log: list[_Fake] = []
        imputer = TabPFNImputer(["a", "b"], ["x"], factory=_factory(log), context_rows=50)
        imputer.fit(frame)
        sizes.append([f.fit_x.copy() for f in log])
    assert all(len(x) == 50 for x in sizes[0])
    for first, second in zip(*sizes):
        np.testing.assert_array_equal(first, second)


def test_a_column_of_many_categories_is_fitted_on_its_ten_commonest() -> None:
    # 12 categories: c00 and c01 once each, the others three times.
    labels = ["c00", "c01", *[f"c{k:02d}" for k in range(2, 12) for _ in range(3)]]
    frame, log = pd.DataFrame({"a": np.arange(len(labels), dtype=float), "x": labels}), []
    TabPFNImputer(["a"], ["x"], factory=_factory(log)).fit(frame)
    assert sorted(set(log[1].fit_y.tolist())) == list(range(2, 12)), "the codes stay the full vocabulary's"
    assert len(log[1].fit_x) == 30 and len(log[0].fit_x) == len(labels), "only the column itself loses its rare rows"


def test_a_one_class_column_is_filled_with_its_class_and_the_global_stream_is_untouched() -> None:
    frame = _mixed()
    frame["x"] = "blue"
    log: list[_Fake] = []
    imputer = TabPFNImputer(["a", "b"], ["x"], factory=_factory(log))
    np.random.seed(5)
    state = np.random.get_state()[1].copy()
    imputer.fit(frame)
    hidden = np.zeros(frame.shape, dtype=bool)
    hidden[4, 2] = True
    filled = imputer.impute(frame, hidden)
    assert filled.loc[4, "x"] == "blue"
    assert [f.kind for f in log] == ["regressor", "regressor"], "no estimator for a one-class column"
    np.testing.assert_array_equal(np.random.get_state()[1], state)


def test_the_frames_own_gaps_ride_along_so_the_induced_call_needs_no_pass_of_its_own() -> None:
    frame, log = _mixed(), []
    imputer = TabPFNImputer(["a", "b"], ["x"], factory=_factory(log))
    imputer.fit(frame)
    masked = np.zeros(frame.shape, dtype=bool)
    masked[[0, 1], 1] = True
    first = imputer.impute(frame, masked)
    calls = [len(f.predicted) for f in log]
    induced = frame.isna().to_numpy()
    second = imputer.impute(frame, induced)
    assert [len(f.predicted) for f in log] == calls, "the induced view was predicted with the masked one"
    assert calls == [1, 1, 0], "one predict per column that has anything to fill; x has nothing"
    assert second.loc[[3, 9], "a"].tolist() == [7.0, 7.0]
    assert first.loc[[0, 1], "b"].tolist() == [7.0, 7.0]
    # The stacked predict held a's gap rows under the gaps-only view: b observed there.
    asked_a = log[0].predicted[0]
    assert len(asked_a) == 2 and not np.isnan(asked_a[:, 0]).any()


def test_only_a_named_newer_version_lifts_v2s_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = 11_000
    frame = pd.DataFrame({"a": np.arange(rows, dtype=float), "x": [f"c{i % 12:02d}" for i in range(rows)]})
    fits: dict[str, list[_Fake]] = {"v2": [], "v3.5": []}
    monkeypatch.setattr(tabpfn_baseline, "tabpfn_factory", lambda device, version: _factory(fits[version]))
    fit_tabpfn_imputers(frame, ["a"], ["x"])
    fit_tabpfn_imputers(frame, ["a"], ["x"], "v3.5")
    assert [len(fake.fit_y) for fake in fits["v2"]] == [10_000, 11_000 // 12 * 10 + 8], "10,000 rows; the 10 commonest classes"
    assert [len(fake.fit_y) for fake in fits["v3.5"]] == [rows, rows]
    assert len(np.unique(fits["v3.5"][1].fit_y)) == 12
    fit_tabpfn_imputers(frame, ["a"], ["x"], "v3.5", context_rows=10_000)
    assert np.array_equal(fits["v3.5"][2].fit_y, fits["v2"][0].fit_y), "the capped arm's context is v2's, row for row"
    assert len(np.unique(fits["v3.5"][3].fit_y)) == 12, "the class cap stays lifted"


def test_a_newer_version_is_loaded_once_and_shared_by_every_estimator(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[str] = []
    weights = SimpleNamespace(inference_chunk_cells=0)

    class Estimator:
        def __init__(self, **options: Any) -> None:
            self.options = {"model_path": "weights", **options}
            self.model_path = self.options["model_path"]

        @classmethod
        def create_default_for_version(cls, version: str, **options: Any) -> "Estimator":
            return cls(**options)

    def initialize(model_path: str, which: str) -> tuple[list[object], list[object], None, object]:
        loads.append(model_path)
        return [weights], [object()], None, object()

    modules = {
        "tabpfn": SimpleNamespace(TabPFNRegressor=Estimator, TabPFNClassifier=Estimator),
        "tabpfn.constants": SimpleNamespace(ModelVersion=str),
        "tabpfn.base": SimpleNamespace(initialize_tabpfn_model=initialize, ModelSpecs=lambda *parts: parts),
    }
    monkeypatch.setattr("src.training.tabpfn_baseline.importlib.import_module", modules.__getitem__)
    build = tabpfn_baseline.tabpfn_factory("cpu", "v3.5")
    assert build("regressor", []).model_path is build("classifier", [0]).model_path and loads == ["weights"]
    assert tabpfn_baseline.tabpfn_factory("cpu", "v2")("regressor", []).model_path == "weights" and loads == ["weights"]
    assert weights.inference_chunk_cells == tabpfn_baseline.V35_CHUNK_CELLS
