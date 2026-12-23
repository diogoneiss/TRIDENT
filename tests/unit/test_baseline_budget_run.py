"""The tuned-baseline pass (scripts/experiments/baseline_budget_run.py) under fold preprocessing."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from scripts.backfill_baseline_imputers import recompute_folds  # noqa: E402
from scripts.experiments import baseline_budget_run  # noqa: E402
from src.training.tuned_baselines import grid  # noqa: E402

FLAG = "impute/masked/baseline/tuned_bar/fold_preprocessing_fold"
VARIANT = "credit-g_20nan"  # mixed columns


@pytest.mark.skipif(not (ROOT / f"datasets/processed_datasets/credit-g/{VARIANT}.csv").exists(), reason="the CSV is not tracked")
@pytest.mark.parametrize("mode", ["table", "fold"])
def test_the_folds_are_scaled_as_a_run_under_the_same_mode(mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(baseline_budget_run, "FOLD_PREPROCESSING", mode)
    monkeypatch.setattr(baseline_budget_run, "grid", lambda family: grid(family)[:1])
    assert baseline_budget_run.main(["--families", "knn", str(tmp_path), VARIANT, "7001"]) == 0
    rows = pd.read_csv(tmp_path / "csv_knn" / f"{VARIANT}_s7001.csv").set_index("fold")
    assert (FLAG in rows.columns) == (mode == "fold")
    for scaling in ("table", "fold"):
        run = recompute_folds(VARIANT, 7001, 5, 0.2, [], naive_only=True, fold_preprocessing=scaling)
        for population in ("masked", "induced"):
            key = f"impute/{population}/baseline/mean_mode/rmse_num_z"
            same = [rows.loc[fold, key] == pytest.approx(run[fold][key], rel=1e-9) for fold in run]
            assert all(same) if scaling == mode else not any(same)


def test_an_unknown_mode_stops_before_anything_is_fitted(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-B", "scripts/experiments/baseline_budget_run.py", str(tmp_path / "out"), VARIANT, "7001"],
        cwd=ROOT, env={**os.environ, "BUDGET_FOLD_PREPROCESSING": "folds"}, capture_output=True, text=True,
    )
    assert done.returncode != 0 and "BUDGET_FOLD_PREPROCESSING must be table or fold" in done.stderr
    assert not (tmp_path / "out").exists()
