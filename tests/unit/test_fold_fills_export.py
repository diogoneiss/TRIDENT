"""The offline runners' shared bits (scripts/experiments/fold_fills_export.py): the fold-preprocessing switch, the
fold count, and the per-cell fills export with its self-check, on a tiny synthetic fold; nothing is trained."""

import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from scripts.backfill_baseline_imputers import _cells, recompute_folds
from scripts.experiments import fold_fills_export as export
from scripts.experiments.fold_fills_export import FoldScorers, fold_preprocessing, read_fills
from scripts.explore import offline_mean_mode_check
from src.training.imputation_baselines import BaselineImputer, KnnImputer, MeanModeImputer, mean_mode_baselines

NUMERICAL, CATEGORICAL = ["a", "b"], ["c"]


def _frame(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=rows)
    return pd.DataFrame({"a": a, "b": 2 * a + rng.normal(scale=0.1, size=rows),
                         "c": np.where(a > 0, "up", "down").astype(object)})


def _population(test: pd.DataFrame, truth: pd.DataFrame, positions: NDArray[np.bool_], population: str) -> pd.DataFrame:
    numbers = {c: truth[c].to_numpy(dtype=float) for c in NUMERICAL}
    categories = {c: truth[c].astype(str).to_numpy() for c in CATEGORICAL}
    return _cells(positions, list(test.columns), numbers, categories, population)


@pytest.fixture
def fold() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A training fold, a test fold with real gaps (truth known), its induced cells and some masked cells."""
    train, truth = _frame(60, 1), _frame(20, 2)
    gaps = np.random.default_rng(3).random(truth.shape) < 0.3
    test = truth.mask(gaps)
    masked = (np.random.default_rng(4).random(truth.shape) < 0.2) & ~gaps
    return train, test, _population(test, truth, gaps, "induced"), _population(test, truth, masked, "masked")


def _fit(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> tuple[list[BaselineImputer], dict[str, float]]:
    imputers: list[BaselineImputer] = [MeanModeImputer(numerical, categorical), KnnImputer(numerical, categorical, n_neighbors=3)]
    for imputer in imputers:
        imputer.fit(train)
    return imputers, {"baseline/knn3/fit_seconds": 0.0}


def test_the_export_holds_exactly_the_induced_cells_and_rescores_to_the_logged_metric(fold, tmp_path: Path) -> None:
    train, test, induced, masked = fold
    scorers = FoldScorers(_fit, 5, tmp_path, "toy_s1")
    score = scorers(train, NUMERICAL, CATEGORICAL)
    naive = mean_mode_baselines(train, NUMERICAL, CATEGORICAL)
    score(test, masked, naive)
    assert not list(tmp_path.iterdir()), "the masked population is never exported"
    metrics = score(test, induced, naive)
    assert metrics["baseline/knn3/fit_seconds"] == 0.0 and "baseline/mean_mode/impute_score" in metrics
    table = read_fills(tmp_path / "toy_s1_fold1.csv")
    assert list(table.columns) == ["fold", "row", "column", "kind", "actual", "knn3"]
    assert set(zip(table["row"], table["column"])) == set(zip(induced["row"], induced["column"])) and len(table) == len(induced)
    assert (table["fold"] == 1).all() and set(table["kind"]) == {"numerical", "categorical"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["toy_s1_fold1.csv"]
    scorers.on_fold(1, dict(metrics))


def test_a_drifting_imputer_is_exported_as_scored(fold, tmp_path: Path) -> None:
    """A method whose every call differs (GPU nondeterminism) is exported from the scored call, not a second pass."""
    train, test, induced, _ = fold

    class Drifting(MeanModeImputer):
        name = "drift"
        calls = 0

        def impute(self, frame: pd.DataFrame, hidden: NDArray[np.bool_]) -> pd.DataFrame:
            out = super().impute(frame, hidden)
            Drifting.calls += 1
            out["a"] = out["a"] + 0.5 * Drifting.calls
            return out

    def fit(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> tuple[list[BaselineImputer], dict[str, float]]:
        imputers: list[BaselineImputer] = [MeanModeImputer(numerical, categorical), Drifting(numerical, categorical)]
        for imputer in imputers:
            imputer.fit(train)
        return imputers, {}

    score = FoldScorers(fit, 5, tmp_path, "toy_s1")(train, NUMERICAL, CATEGORICAL)
    score(test, induced, mean_mode_baselines(train, NUMERICAL, CATEGORICAL))
    assert Drifting.calls == 1 and (tmp_path / "toy_s1_fold1.csv").exists()


def test_a_corrupted_fills_file_fails_the_self_check(fold, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train, test, induced, _ = fold
    real = export.fold_fills

    def corrupted(methods: Sequence[BaselineImputer], frame: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
        table = real(methods, frame, cells)
        numerical = table["kind"] == "numerical"
        table.loc[numerical, "knn3"] = table.loc[numerical, "knn3"].astype(float) + 0.5
        return table

    monkeypatch.setattr(export, "fold_fills", corrupted)
    score = FoldScorers(_fit, 5, tmp_path, "toy_s1")(train, NUMERICAL, CATEGORICAL)
    with pytest.raises(ValueError, match="exported fills score"):
        score(test, induced, mean_mode_baselines(train, NUMERICAL, CATEGORICAL))
    assert not (tmp_path / "toy_s1_fold1.csv").exists()


def test_no_fills_directory_writes_nothing_and_the_fold_count_is_guarded(fold, tmp_path: Path) -> None:
    train, test, induced, _ = fold
    scorers = FoldScorers(_fit, 2, None, "toy_s1")
    scorers(train, NUMERICAL, CATEGORICAL)(test, induced, mean_mode_baselines(train, NUMERICAL, CATEGORICAL))
    with pytest.raises(RuntimeError, match="fold 1 scored by the scorer built for fold 2"):
        scorers(train, NUMERICAL, CATEGORICAL)
        scorers.on_fold(1, {})
    with pytest.raises(RuntimeError, match="fold 3 of 2"):
        scorers(train, NUMERICAL, CATEGORICAL)


@pytest.mark.parametrize("variable", ["MACODE_FOLD_PREPROCESSING", "NOTMIWAE_FOLD_PREPROCESSING", "REMASKER_FOLD_PREPROCESSING"])
def test_fold_preprocessing_is_table_or_fold_only(variable: str) -> None:
    assert fold_preprocessing(variable, {}) == "table"
    assert fold_preprocessing(variable, {variable: "fold"}) == "fold"
    for bad in ("Fold", "folds", ""):
        with pytest.raises(SystemExit, match=variable):
            fold_preprocessing(variable, {variable: bad})


@pytest.mark.parametrize(("module", "variable"), [("scripts.experiments.macode_run", "MACODE_FOLD_PREPROCESSING"),
                                                  ("scripts.experiments.notmiwae_run", "NOTMIWAE_FOLD_PREPROCESSING"),
                                                  ("scripts.experiments.classics_run", "CLASSICS_FOLD_PREPROCESSING")])
def test_a_runner_refuses_a_bad_value_before_it_fits(module: str, variable: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).parents[2])  # the runners refuse any other working directory first
    monkeypatch.setenv(variable, "Fold")
    monkeypatch.delitem(sys.modules, module, raising=False)
    with pytest.raises(SystemExit, match=variable):
        importlib.import_module(module)


def test_recompute_folds_refuses_an_unknown_fold_preprocessing() -> None:
    with pytest.raises(ValueError, match="fold_preprocessing must be one of"):
        recompute_folds("no-such-table_20nan", 1, 5, 0.2, [], fold_preprocessing="Fold")


def _run(arm: Path, variant: str, seed: int, rmse: Sequence[float]) -> None:
    run = arm / f"{variant}_s{seed}" / "results" / variant / "20261219_000000"
    (run / "metrics").mkdir(parents=True)
    (run / "metrics" / "cv_summary.json").write_text(json.dumps({}))
    pd.DataFrame({"fold": range(1, len(rmse) + 1), "impute/induced/impute_score": 0.9,
                  "impute/induced/baseline/mean_mode/impute_score": 1.0,
                  "impute/induced/baseline/mean_mode/rmse_num_z": rmse}).to_csv(run / "metrics" / "raw_fold_metrics.csv", index=False)


def test_the_mean_mode_check_flags_a_mismatch_and_what_it_could_not_check(tmp_path: Path) -> None:
    arm, offline = tmp_path / "arm", tmp_path / "offline"
    offline.mkdir()
    _run(arm, "toy_60nan", 7001, [0.5, 0.6])
    key = "impute/induced/baseline/mean_mode/rmse_num_z"
    pd.DataFrame({"variant": "toy_60nan", "seed": 7001, "fold": [1, 2], key: [0.5, 0.6]}).to_csv(offline / "toy_60nan_s7001.csv", index=False)
    pd.DataFrame({"variant": "lone_60nan", "seed": 7001, "fold": [1], key: [0.5]}).to_csv(offline / "lone_60nan_s7001.csv", index=False)
    assert offline_mean_mode_check.check(offline, [arm]) == ({}, {"lone_60nan": "no finished run in any arm"})
    pd.DataFrame({"variant": "toy_60nan", "seed": 7001, "fold": [1, 2], key: [0.5, 0.61]}).to_csv(offline / "toy_60nan_s7001.csv", index=False)
    mismatches, _ = offline_mean_mode_check.check(offline, [arm])
    assert "fold 2 mean_mode/rmse_num_z" in mismatches["toy_60nan"]
    assert offline_mean_mode_check.main([str(offline), str(arm)]) == 1


def test_a_masked_export_writes_the_masked_cells_and_nothing_for_induced(fold, tmp_path: Path) -> None:
    train, test, induced, masked = fold
    score = FoldScorers(_fit, 5, tmp_path, "toy_s1", population="masked")(train, NUMERICAL, CATEGORICAL)
    naive = mean_mode_baselines(train, NUMERICAL, CATEGORICAL)
    score(test, induced, naive)
    assert not list(tmp_path.iterdir()), "a masked export never writes the induced population"
    score(test, masked, naive)
    table = read_fills(tmp_path / "toy_s1_fold1.csv")
    assert set(zip(table["row"], table["column"])) == set(zip(masked["row"], masked["column"])) and len(table) == len(masked)
    with pytest.raises(RuntimeError, match="second masked call reached fold 1"):
        score(test, masked, naive)
    with pytest.raises(ValueError, match="population must be"):
        FoldScorers(_fit, 5, tmp_path, "toy_s1", population="Masked")


def test_read_population_is_induced_with_a_complete_sibling_and_masked_without() -> None:
    assert export.read_population("kc2_20nan") == "induced"
    assert export.read_population("mimic-cardio-toy_natural") == "masked"


def test_recompute_folds_exports_a_natural_variants_masked_cells_once_per_fold(tmp_path: Path) -> None:
    scorers = FoldScorers(_fit, 5, tmp_path, "toy_s7001", population=export.read_population("mimic-cardio-toy_natural"))
    folds = recompute_folds("mimic-cardio-toy_natural", 7001, 5, 0.2, [], fold_scorer=scorers, on_fold=scorers.on_fold,
                            fold_preprocessing="fold")
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"toy_s7001_fold{k}.csv" for k in range(1, 6)]
    assert all(not any(key.startswith("impute/induced/") for key in metrics) for metrics in folds.values())
    again = FoldScorers(_fit, 5, tmp_path / "again", "toy_s7001", population="masked")
    (tmp_path / "again").mkdir()
    with pytest.raises(RuntimeError, match="second masked call"):
        recompute_folds("mimic-cardio-toy_natural", 7001, 5, 0.2, [0.4], fold_scorer=again, fold_preprocessing="fold")

