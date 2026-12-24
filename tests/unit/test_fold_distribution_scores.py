"""``dist_score`` and ``sw_score`` per fold: the shared computation, its failure path, the cache, the written fills and
one run whose CSV is compared with the panel's own ``item_unit``. Nothing here needs a GPU."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest
import torch

from scripts.backfill_baseline_imputers import recompute_folds
from scripts.experiments.fold_fills_export import FoldScorers, computed, read_fills
from scripts.explore import e238_panel
from src.training import baseline_cache, decoding, distribution_metrics
from src.training.baseline_cache import BaselineScorer
from src.training.data import dataset_directory
from src.training.distribution_metrics import fold_distribution_scores
from src.training.imputation_baselines import BaselineImputer, KnnImputer
from src.training.imputation_metrics import CATEGORICAL, NUMERICAL, mean_mode_baselines
from src.training.runner import run_training
from src.training.types import DatasetSpec, Hyperparameters, RuntimeOptions, TrainingRequest

SEED = 11
CLASSICS = [m for m in e238_panel.CLASSICS if m != "mean_mode"]


def _fold() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Mapping[str, float | str]]:
    rng = np.random.default_rng(0)
    def frame(rows: int) -> pd.DataFrame:
        x = rng.normal(size=rows)
        return pd.DataFrame({"x": x, "y": x + rng.normal(scale=0.3, size=rows), "c": np.where(x > 0, "up", "down").astype(object)})
    train, truth = frame(80), frame(40)
    gaps = rng.random(truth.shape) < 0.3
    cells = pd.DataFrame([{"row": r, "column": truth.columns[j], "kind": CATEGORICAL if j == 2 else NUMERICAL,
                           "population": "induced", "actual": truth.iat[r, j]} for r, j in np.argwhere(gaps)])
    return train, truth.mask(gaps), cells, mean_mode_baselines(train, ["x", "y"], ["c"])


def test_the_mean_mode_scores_one_the_truth_zero_and_a_failure_only_its_own_cell(capsys: pytest.CaptureFixture[str]) -> None:
    train, test, cells, naive = _fold()
    truth = cells["actual"].to_numpy(dtype=object)
    broken = truth.copy()
    broken[np.flatnonzero(cells["kind"] == NUMERICAL)[0]] = float("nan")
    state = np.random.get_state()[1].tolist()  # type: ignore[index,union-attr]
    scores = fold_distribution_scores(
        {"mean": cells["column"].map(naive).to_numpy(dtype=object), "truth": truth, "short": truth[:3], "nan": broken},
        cells, train, test, ["x", "y"], naive, SEED, 1)
    assert np.random.get_state()[1].tolist() == state  # type: ignore[index,union-attr]
    assert scores["mean/dist_score"] == pytest.approx(1.0) and scores["mean/sw_score"] == pytest.approx(1.0)
    assert scores["truth/dist_score"] == 0.0 and scores["truth/sw_score"] == 0.0
    assert all(np.isnan(scores[f"{name}/{score}"]) for name in ("short", "nan") for score in ("dist_score", "sw_score"))
    assert list(computed(scores)) == ["mean/dist_score", "mean/sw_score", "truth/dist_score", "truth/sw_score"]
    said = capsys.readouterr().out
    assert said.count("left empty") == 4 and "seed 11 fold 1 induced: short/sw_score left empty: " in said


def test_a_hit_gives_the_scores_and_fills_of_a_fit_whatever_the_cells_order(tmp_path: Path) -> None:
    train, test, cells, naive = _fold()
    first = BaselineScorer(train, ["x", "y"], ["c"], tmp_path)
    fitted = first.score(test, cells, naive, (SEED, 1))
    order = np.random.default_rng(1).permutation(len(cells))
    again = BaselineScorer(train, ["x", "y"], ["c"], tmp_path)
    cached = again.score(test, cells.iloc[order].reset_index(drop=True), naive, (SEED, 1))
    assert (first.hits, again.hits) == (0, 4)
    assert cached.distribution == fitted.distribution and len(fitted.distribution) == 2 * len(e238_panel.CLASSICS)
    assert list(cached.fills) == list(fitted.fills)
    for name, values in fitted.fills.items():
        assert cached.fills[name].tolist() == values[order].tolist()


def test_the_key_holds_the_version_and_the_draw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train, test, cells, naive = _fold()

    def hits(draw: tuple[int, int] | None) -> int:
        scorer = BaselineScorer(train, ["x", "y"], ["c"], tmp_path, families=("adr0007",))
        scorer.score(test, cells, naive, draw)
        return scorer.hits

    assert [hits((SEED, 1)), hits((SEED, 1)), hits((SEED, 2)), hits((12, 1)), hits(None)] == [0, 1, 0, 0, 0]
    monkeypatch.setattr(baseline_cache, "VERSION", baseline_cache.VERSION + 1)
    assert hits((SEED, 1)) == 0


def test_a_failed_score_is_not_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train, test, cells, naive = _fold()

    def fail(*args: object) -> object:
        raise MemoryError("no room")

    with monkeypatch.context() as patch:
        patch.setattr(distribution_metrics, "sw_distances", fail)
        scores = BaselineScorer(train, ["x", "y"], ["c"], tmp_path, families=("adr0007",)).score(test, cells, naive, (SEED, 1))
    assert np.isnan(scores.distribution["baseline/knn5/sw_score"]) and np.isfinite(scores.distribution["baseline/knn5/dist_score"])
    assert not list(tmp_path.iterdir())


def _request(variant: str, root: Path, folds: int = 5) -> TrainingRequest:
    hyperparameters = Hyperparameters.from_mapping(
        {"DIM": 8, "HIDDEN_DIM": 8, "HEADS": 2, "LAYERS": 1, "DIM_FEED": 8, "DROPOUT": 0.0, "EPOCHS_PRE": 0, "EPOCHS_DECODE": 1})
    return TrainingRequest(
        dataset=DatasetSpec.from_name(variant, None), hyperparameters=replace(hyperparameters, fold_preprocessing="fold"),
        runtime=RuntimeOptions(output_dir=root / "results", metrics_dir=root / "metrics", tracking_enabled=False,
                               baseline_cache_dir=root / "cache"),
        seed=SEED, cv_folds=folds, plot_losses=False, save_model=False, task="imputation")


def _run(variant: str, root: Path) -> Path:
    run_training(_request(variant, root))
    return sorted((root / "results" / variant).iterdir())[-1]


def _matches_the_panel(variant: str, run: Path) -> None:
    """The run's own columns against ``item_unit``, which rebuilds every fold and reads the ledgers and the fills."""
    fills = {method: run / "imputation" / "classics_fills" for method in CLASSICS}
    panel = e238_panel.item_unit(e238_panel.Task(e238_panel.Item(variant, SEED, 1), run, fills))
    assert not panel.problems
    raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv").set_index("fold")
    stem = f"impute/{e238_panel.population(variant)}"
    compared = 0
    for row in panel.rows:
        if row.method == "shuffled":
            continue
        assert row.check1 is None, (row.method, row.check1)
        key = stem if row.method == "b2" else f"{stem}/baseline/{row.method}"
        for score in ("dist_score", "sw_score"):
            assert raw.at[row.fold, f"{key}/{score}"] == pytest.approx(getattr(row, score), rel=1e-6), (row.method, row.fold, score)
            compared += 1
    assert compared == 5 * 2 * (len(CLASSICS) + 2)


def _offline_agrees(variant: str, run: Path) -> None:
    """An offline runner's CSV row (``FoldScorers`` with the folds' seed) against the run's own columns."""
    def fit(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> tuple[list[BaselineImputer], dict[str, float]]:
        imputer = KnnImputer(numerical, categorical, n_neighbors=5)
        imputer.fit(train)
        return [imputer], {}

    scorers = FoldScorers(fit, 5, None, variant, seed=SEED)
    folds = recompute_folds(variant, SEED, 5, 0.2, [], fold_scorer=scorers, on_fold=scorers.on_fold, fold_preprocessing="fold")
    raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv").set_index("fold")
    stem = f"impute/{e238_panel.population(variant)}/baseline/knn5"
    for fold, metrics in folds.items():
        for score in ("dist_score", "sw_score"):
            assert metrics[f"{stem}/{score}"] == pytest.approx(raw.at[fold, f"{stem}/{score}"], rel=1e-6)


@pytest.mark.integration
@pytest.mark.parametrize("variant", ["kc2_60nan", "credit-g_60nan", "mimic-sofa_natural"])
def test_a_runs_columns_are_the_panels_own(variant: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A numerical, a mixed and a MIMIC natural table, then the same run again answered by the cache."""
    if not (dataset_directory(DatasetSpec.from_name(variant, None).base_dataset_name) / f"{variant}.csv").exists():
        pytest.skip(f"{variant} is not on this machine")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    first = _run(variant, tmp_path / "a")
    _matches_the_panel(variant, first)
    _offline_agrees(variant, first)
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "cache").rename(tmp_path / "b" / "cache")
    monkeypatch.setattr(BaselineScorer, "_fitted", lambda *args: pytest.fail("a hit fitted an imputer"))
    second = _run(variant, tmp_path / "b")
    for name in [f"imputation/classics_fills/{variant}_s{SEED}_fold{k}.csv" for k in range(1, 6)]:
        assert (first / name).read_bytes() == (second / name).read_bytes()
    one, two = (pd.read_csv(run / "metrics" / "raw_fold_metrics.csv") for run in (first, second))
    scores = [c for c in one.columns if "/baseline/" in c or c.endswith(("/dist_score", "/sw_score"))]
    pdt.assert_frame_equal(one[scores], two[scores])


def test_a_failure_in_one_fold_leaves_a_blank_and_the_run_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    if not (dataset_directory("mimic-cardio-toy") / "mimic-cardio-toy_natural.csv").exists():
        pytest.skip("the tracked toy cohort is missing")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    scored = decoding.fold_distribution_scores

    def flaky(fills, cells, *rest):  # type: ignore[no-untyped-def]
        return scored({name: values[:1] for name, values in fills.items()} if rest[-1] == 2 else fills, cells, *rest)

    monkeypatch.setattr(decoding, "fold_distribution_scores", flaky)
    monkeypatch.setattr(decoding, "BaselineScorer", lambda *args: BaselineScorer(*args, families=("adr0007",)))
    run_training(_request("mimic-cardio-toy_natural", tmp_path, folds=3))
    run = next((tmp_path / "results" / "mimic-cardio-toy_natural").iterdir())
    raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv").set_index("fold")
    for score in ("dist_score", "sw_score"):
        assert raw[f"impute/masked/{score}"].isna().tolist() == [False, True, False]
        assert raw[f"impute/masked/baseline/knn5/{score}"].notna().all()
        assert f"impute/masked/{score}" not in json.loads((run / "metrics" / "cv_summary.json").read_text())["metrics"]
    assert "fold 2 masked: impute/masked/sw_score left empty: " in capsys.readouterr().out
    assert list(read_fills(run / "imputation" / "classics_fills" / f"mimic-cardio-toy_natural_s{SEED}_fold1.csv").columns) == [
        "fold", "row", "column", "kind", "actual", "knn5", "knn10", "hgb"]
