"""The exploration report (scripts/explore/report.py) on fabricated run directories."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "explore"))

import report  # noqa: E402

from src.training.distribution_metrics import distribution_scores  # noqa: E402

BASELINES = {"size": 0.0, "colour": "red"}


def _cells(population: str = "induced") -> pd.DataFrame:
    rows = [
        {"row": i, "column": "size", "kind": "numerical", "population": population, "actual": a, "imputed": g}
        for i, (a, g) in enumerate(zip([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0], [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]))
    ]
    rows += [
        {"row": i, "column": "colour", "kind": "categorical", "population": population, "actual": a, "imputed": g}
        for i, (a, g) in enumerate(zip(["red", "red", "red", "blue", "blue", "green"], ["red", "red", "blue", "blue", "red", "red"]))
    ]
    return pd.DataFrame(rows)


def _column_wise_cells() -> pd.DataFrame:
    """The induced cells as the column-wise read filled them: every number exact, the categories as before."""
    cells = _cells("induced_column_wise")
    numerical = cells["kind"] == "numerical"
    cells.loc[numerical, "imputed"] = cells.loc[numerical, "actual"]
    return cells


def _naive(cells: pd.DataFrame) -> dict[str, float]:
    """The mean/mode fill's per-column MAE and error rate, as per_column_imputation.csv carries them."""
    size = cells[cells["column"] == "size"]["actual"].astype(float)
    colour = cells[cells["column"] == "colour"]["actual"]
    return {"size": float(np.mean(np.abs(size - 0.0))), "colour": float(np.mean(colour != "red"))}


def _write_run(
    root: Path, experiment: str, variant: str, seed: int, stamp: str, scores: list[float], *, induced: bool = True, finished: bool = True,
    column_wise: float | None = None,
) -> Path:
    """``column_wise``: the run also scored its induced gaps column-wise, that much below the headline score, with
    every numerical fill of that read exact."""
    run = root / experiment / f"{variant}_s{seed}" / "results" / variant / stamp
    (run / "metrics").mkdir(parents=True)
    (run / "imputation").mkdir()
    population = "induced" if induced else "masked"
    rows = []
    for fold, score in enumerate(scores, start=1):
        row = {"fold": fold, "impute/masked/impute_score": score + 0.1}
        p = f"impute/{population}"
        row |= {f"{p}/impute_score": score, f"{p}/rmse_num_z": 2 * score, f"{p}/mae_num_z": score, f"{p}/macro_f1_cat": 0.5}
        row |= {f"{p}/baseline/mean_mode/impute_score": 1.0, f"{p}/baseline/hgb/impute_score": 0.9}
        if column_wise is not None:
            row |= {"impute/induced/column_wise/impute_score": score - column_wise, "impute/induced/column_wise/mae_num_z": score / 2}
        rows.append(row)
        cells = _cells(population)
        if column_wise is not None:
            cells = pd.concat([cells, _column_wise_cells()], ignore_index=True)
        cells.to_csv(run / "imputation" / f"imputation_fold_{fold}_cells.csv", index=False)
    pd.DataFrame(rows).to_csv(run / "metrics" / "raw_fold_metrics.csv", index=False)
    naive = _naive(_cells())
    pd.DataFrame(
        [
            {"fold": fold, "population": population, "column": "size", "metric": "baseline/mean_mode/mae_num_z", "value": naive["size"]}
            for fold in range(1, len(scores) + 1)
        ]
        + [
            {"fold": fold, "population": population, "column": "colour", "metric": "baseline/mean_mode/acc_cat", "value": 1 - naive["colour"]}
            for fold in range(1, len(scores) + 1)
        ]
    ).to_csv(run / "metrics" / "per_column_imputation.csv", index=False)
    if finished:
        (run / "metrics" / "cv_summary.json").write_text("{}", encoding="utf-8")
    return run


def test_nadeau_bengio_inflates_the_variance_by_one_over_n_plus_the_test_train_ratio() -> None:
    diffs = np.array([0.01, -0.02, 0.03, 0.00, 0.02])
    mean, low, high = report.nadeau_bengio_interval(diffs)
    margin = t.ppf(0.975, 4) * np.sqrt((1 / 5 + 0.25) * diffs.var(ddof=1))
    plain = t.ppf(0.975, 4) * diffs.std(ddof=1) / np.sqrt(5)

    assert mean == pytest.approx(0.008)
    assert (low, high) == pytest.approx((0.008 - margin, 0.008 + margin))
    assert high - low > 2 * plain
    assert report.nadeau_bengio_interval([0.1] * 5) == pytest.approx((0.1, 0.1, 0.1))
    assert np.isnan(report.nadeau_bengio_interval([0.1])[1])


def test_dist_score_from_per_column_naive_distances_matches_distribution_scores() -> None:
    """The ledger carries no mean/mode fill, but a constant fill's distances are its per-column MAE and error rate."""
    cells = _cells()
    assert report.dist_score(cells, _naive(cells)) == pytest.approx(distribution_scores(cells, BASELINES)["dist_score"])


def test_the_newest_finished_run_is_read_per_variant_and_seed(tmp_path: Path) -> None:
    _write_run(tmp_path, "e", "mimic-sofa_natural", 11, "20261201_000000", [0.5] * 5)
    newest = _write_run(tmp_path, "e", "mimic-sofa_natural", 11, "20261202_000000", [0.4] * 5)
    _write_run(tmp_path, "e", "mimic-sofa_natural", 11, "20261203_000000", [0.3] * 5, finished=False)
    other = _write_run(tmp_path, "e", "mimic-sofa_natural", 12, "20261201_000000", [0.6] * 5)

    assert report.finished_runs(tmp_path, "e") == {("mimic-sofa_natural", 11): newest, ("mimic-sofa_natural", 12): other}


def test_a_variant_without_induced_cells_is_read_on_masked(tmp_path: Path) -> None:
    induced = _write_run(tmp_path, "e", "toy_60nan", 1, "20261201_000000", [0.5, 0.7])
    masked = _write_run(tmp_path, "e", "toy_natural", 1, "20261201_000000", [0.5, 0.7], induced=False)

    population, frame = report.fold_metrics(induced, 1)
    assert population == "induced"
    assert list(frame["model/impute_score"]) == [0.5, 0.7]
    assert list(frame["hgb/impute_score"]) == [0.9, 0.9]
    assert "missforest/impute_score" not in frame.columns
    expected = distribution_scores(_cells(), BASELINES)["dist_score"]
    assert list(frame["model/dist_score"]) == pytest.approx([expected, expected])
    assert report.fold_metrics(masked, 1)[0] == "masked"


def test_a_category_spelled_na_stays_a_category_and_a_missing_naive_row_blanks_only_dist(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "e", "toy_60nan", 1, "20261201_000000", [0.5])
    cells = _cells().replace({"blue": "NA", "green": "None"})
    cells.to_csv(run / "imputation" / "imputation_fold_1_cells.csv", index=False)
    assert report.fold_dist_scores(run, "induced") == {1: pytest.approx(distribution_scores(cells, BASELINES)["dist_score"])}

    per_column = pd.read_csv(run / "metrics" / "per_column_imputation.csv")
    per_column[per_column["column"] == "size"].to_csv(run / "metrics" / "per_column_imputation.csv", index=False)
    population, frame = report.fold_metrics(run, 1)
    assert "model/dist_score" not in frame.columns
    assert list(frame["model/impute_score"]) == [0.5]


def test_relative_changes_pair_folds_on_seed_and_fold_not_on_row_order() -> None:
    a = pd.DataFrame({"seed": [1, 1, 2], "fold": [1, 2, 1], "model/impute_score": [0.9, 0.5, 0.6], "model/macro_f1_cat": [0.5, 0.5, 0.5]})
    b = pd.DataFrame({"seed": [2, 1, 1, 3], "fold": [1, 2, 1, 1], "model/impute_score": [0.5, 0.5, 1.0, 9.0], "model/rmse_num_z": [1.0] * 4})

    changes, diffs = report.relative_changes(a, b)

    assert changes == {"impute_score": pytest.approx((2.0 - 2.0) / 2.0)}
    assert sorted(diffs) == pytest.approx([-0.1, 0.0, 0.1])


def test_better_means_lower_except_for_macro_f1() -> None:
    assert "better 2 / worse 1 of 3" in report.summarise("impute_score", [-0.05, -0.02, 0.03])
    assert "better 1 / worse 2 of 3" in report.summarise("macro_f1_cat", [-0.05, -0.02, 0.03])
    assert "better 0 / worse 0 of 2" in report.summarise("rmse_num_z", [0.005, float("nan"), -0.005])
    assert "p = 1" in report.summarise("impute_score", [0.0, 0.0])
    assert "no paired variant" in report.summarise("impute_score", [])


def test_the_cli_reports_and_compares_an_experiment_with_itself(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for seed in (1, 2):
        _write_run(tmp_path, "e", "toy_60nan", seed, "20261201_000000", [0.5, 0.6, 0.7, 0.8, 0.9])
    _write_run(tmp_path, "e", "toy_natural", 1, "20261201_000000", [0.5] * 5, induced=False)

    report.main(["e", "--against", "e", "--root", str(tmp_path)])
    out = capsys.readouterr().out

    assert "| toy_60nan | induced | 2 | 10 | model | 0.7000 |" in out
    assert "| toy_natural | masked | 1 | 5 | model |" in out
    assert "| toy_60nan | 10 | +0.0% |" in out
    assert "impute_score: median +0.00%, better 0 / worse 0 of 2 (>1%), Wilcoxon p = 1" in out


def test_an_experiment_without_finished_runs_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_run(tmp_path, "e", "toy_60nan", 1, "20261201_000000", [0.5], finished=False)
    report.main(["e", "--root", str(tmp_path)])
    assert "no finished runs" in capsys.readouterr().out


def test_the_column_wise_read_takes_the_model_from_its_own_keys_and_cells_and_the_baselines_from_induced(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "e", "toy_60nan", 1, "20261201_000000", [0.5, 0.7], column_wise=0.1)

    population, frame = report.fold_metrics(run, 1, read=report.COLUMN_WISE)

    assert population == "induced"  # the same cells: only the model's read changes
    assert list(frame["model/impute_score"]) == pytest.approx([0.4, 0.6])
    assert list(frame["model/mae_num_z"]) == pytest.approx([0.25, 0.35])
    assert "model/rmse_num_z" not in frame.columns  # never the headline's number under another read's name
    assert list(frame["hgb/impute_score"]) == [0.9, 0.9]
    # The per-column table has mean/mode rows for ``induced`` only; the column-wise cells are scored against them.
    expected = distribution_scores(_column_wise_cells(), BASELINES)["dist_score"]
    assert expected < distribution_scores(_cells(), BASELINES)["dist_score"]
    assert list(frame["model/dist_score"]) == pytest.approx([expected, expected])
    headline = report.fold_metrics(run, 1)[1]  # the same run on its headline: its own keys and its own cells
    assert list(headline["model/impute_score"]) == [0.5, 0.7]
    whole = distribution_scores(_cells(), BASELINES)["dist_score"]
    assert list(headline["model/dist_score"]) == pytest.approx([whole, whole])


def test_a_run_without_column_wise_scores_is_refused_and_one_without_induced_gaps_is_read_on_masked(tmp_path: Path) -> None:
    headline_only = _write_run(tmp_path, "e", "toy_60nan", 1, "20261201_000000", [0.5])
    natural = _write_run(tmp_path, "e", "toy_natural", 1, "20261201_000000", [0.5], induced=False)

    with pytest.raises(ValueError, match="score_column_wise"):
        report.fold_metrics(headline_only, 1, read=report.COLUMN_WISE)
    population, frame = report.fold_metrics(natural, 1, read=report.COLUMN_WISE)
    assert population == "masked" and list(frame["model/impute_score"]) == [0.5]

    calibrated = _write_run(tmp_path, "e", "toy_40nan", 1, "20261201_000000", [0.5], column_wise=0.1)
    raw = pd.read_csv(calibrated / "metrics" / "raw_fold_metrics.csv").assign(**{"impute/induced/uncalibrated/impute_score": 0.6})
    raw.to_csv(calibrated / "metrics" / "raw_fold_metrics.csv", index=False)
    with pytest.raises(ValueError, match="calibrated"):
        report.fold_metrics(calibrated, 1, read=report.COLUMN_WISE)
    assert list(report.fold_metrics(calibrated, 1)[1]["model/impute_score"]) == [0.5]


def test_the_cli_pairs_a_column_wise_read_with_a_headline_reference(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for seed in (1, 2):
        _write_run(tmp_path, "null", "toy_60nan", seed, "20261201_000000", [0.5, 0.6, 0.7, 0.8, 0.9], column_wise=0.07)
        _write_run(tmp_path, "b2", "toy_60nan", seed, "20261201_000000", [0.5, 0.6, 0.7, 0.8, 0.9])

    report.main(["null", "--against", "b2", "--root", str(tmp_path), "--read", "column_wise"])
    out = capsys.readouterr().out

    assert "## null (induced gaps read column-wise): fold means" in out
    assert "| toy_60nan | induced | 2 | 10 | model | 0.6300 |" in out
    assert "## null (induced gaps read column-wise) against b2: (A − B) / B of paired means" in out
    assert "| toy_60nan | 10 | -10.0% |" in out and "-0.0700 [-0.0700, -0.0700]" in out

    report.main(["null", "--against", "b2", "--root", str(tmp_path)])
    assert "## null against b2: (A − B) / B of paired means" in capsys.readouterr().out

    report.main(["b2", "--against", "null", "--root", str(tmp_path), "--against-read", "column_wise"])
    out = capsys.readouterr().out
    assert "## b2: fold means" in out
    assert "## b2 against null (induced gaps read column-wise): (A − B) / B of paired means" in out
    assert "| toy_60nan | 10 | +11.1% |" in out
