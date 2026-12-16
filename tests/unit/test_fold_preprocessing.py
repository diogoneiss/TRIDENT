"""``FOLD_PREPROCESSING`` (exploration, the C1 leak): under ``fold`` the imputation task fits its
numerical scaler and its categorical vocabulary on each fold's training rows only; under ``table``,
the default, nothing moves."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

import src.training.runner as runner
from src.embedder import TabularEmbedder
from src.training.decoding import train_and_evaluate_decoder
from src.training.pretraining import train_pretrainer
from src.training.tracking import BufferedFoldTracker
from src.training.types import (
    DatasetSpec,
    FoldSplit,
    Hyperparameters,
    RuntimeOptions,
    TrainingRequest,
)

ROWS = 60
TRAIN, VALIDATION, TEST = np.arange(0, 30), np.arange(30, 45), np.arange(45, 60)
TINY = {
    "DIM": 8, "HIDDEN_DIM": 4, "HEADS": 2, "LAYERS": 1, "DIM_FEED": 16, "DROPOUT": 0.0,
    "EPOCHS_PRE": 1, "BATCH": 16, "PROB_MASCARA": 0.5, "EPOCHS_DECODE": 2, "EVAL_MASK_RATE": 0.5,
}


def _complete() -> pd.DataFrame:
    """Numbers whose training rows sit far from the rest, a column constant on the training
    rows, and a colour ("violet") that only the validation and test rows hold."""
    index = np.arange(ROWS)
    return pd.DataFrame({
        "colour": np.where(index < 30, np.array(["red", "blue"])[index % 2], np.array(["red", "violet"])[index % 2]),
        "size": np.where(index < 30, index % 7, 100.0 + index % 7).astype(float),
        "flat": np.where(index < 30, 3.0, index).astype(float),
        "class": np.array(["yes", "no"])[index % 2],
    })


def _fabricate(root: Path) -> None:
    complete = _complete()
    gaps = complete.copy()
    gaps.loc[gaps.index % 6 == 1, "size"] = np.nan
    gaps.loc[gaps.index % 8 == 2, "colour"] = np.nan
    tables = root / "datasets" / "processed_datasets" / "foldtoy"
    tables.mkdir(parents=True)
    complete.to_csv(tables / "foldtoy_00nan.csv", index=False)
    gaps.to_csv(tables / "foldtoy_20nan.csv", index=False)
    (root / "datasets" / "categorical_columns").mkdir(parents=True)
    (root / "datasets" / "categorical_columns" / "foldtoy.txt").write_text("colour")


class _Stop(Exception):
    pass


def _first_fold_dataset(monkeypatch, tmp_path: Path, preprocessing: str, task: str = "imputation"):
    """The dataset a run hands its first fold's pre-training, from the fabricated table."""
    _fabricate(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRIDENT_DATASETS_ROOT", raising=False)
    monkeypatch.setattr(runner, "build_folds", lambda *args: [FoldSplit(TRAIN, VALIDATION, TEST)])
    seen = []

    def capture(dataset, fold, hyperparameters, device, tracker):
        seen.append(dataset)
        raise _Stop

    monkeypatch.setattr(runner, "train_pretrainer", capture)
    request = TrainingRequest(
        dataset=DatasetSpec.from_name("foldtoy_20nan", "class"),
        hyperparameters=Hyperparameters.from_mapping({**TINY, "FOLD_PREPROCESSING": preprocessing}),
        runtime=RuntimeOptions(output_dir=tmp_path / "results", metrics_dir=tmp_path / "metrics", tracking_enabled=False),
        seed=0, cv_folds=2, plot_losses=False, save_model=False, task=task,
    )
    with pytest.raises(_Stop):
        runner.run_training(request)
    return seen[0]


def _raw() -> pd.DataFrame:
    return pd.read_csv("datasets/processed_datasets/foldtoy/foldtoy_20nan.csv")[["size", "flat"]]


def test_under_table_the_fold_sees_the_whole_table_scaling_as_before(monkeypatch, tmp_path) -> None:
    dataset = _first_fold_dataset(monkeypatch, tmp_path, "table")
    today = StandardScaler().fit_transform(_raw())
    np.testing.assert_array_equal(dataset.frame[["size", "flat"]].to_numpy(), today)
    np.testing.assert_array_equal(dataset.scaler.mean_, np.nanmean(_raw().to_numpy(), axis=0))


def test_under_fold_the_scaler_is_fit_on_the_training_rows_and_only_applied_to_the_rest(monkeypatch, tmp_path) -> None:
    dataset = _first_fold_dataset(monkeypatch, tmp_path, "fold")
    raw = _raw()
    train = raw.iloc[TRAIN].to_numpy()
    np.testing.assert_allclose(dataset.scaler.mean_, np.nanmean(train, axis=0))
    np.testing.assert_allclose(dataset.scaler.scale_, [np.nanstd(train[:, 0]), 1.0])  # "flat" is constant there
    held_out = np.r_[VALIDATION, TEST]
    expected = (raw.iloc[held_out].to_numpy() - dataset.scaler.mean_) / dataset.scaler.scale_
    np.testing.assert_allclose(dataset.frame[["size", "flat"]].iloc[held_out].to_numpy(), expected)
    assert np.isfinite(dataset.frame["flat"]).all()
    assert dataset.frame.attrs["dataset_name"] == "foldtoy_20nan"
    assert dataset.raw_numerical is not None


def test_fold_preprocessing_is_refused_for_classification(monkeypatch, tmp_path) -> None:
    with pytest.raises(ValueError, match="FOLD_PREPROCESSING"):
        _first_fold_dataset(monkeypatch, tmp_path, "fold", task="classification")


def test_an_unseen_category_encodes_as_mask_only_when_asked() -> None:
    train = pd.DataFrame({"colour": ["red", "blue", np.nan], "size": [1.0, 2.0, 3.0]})
    held_out = pd.DataFrame({"colour": ["violet", "red"], "size": [1.0, 2.0]})
    fold = TabularEmbedder(train, ["colour"], ["size"], dimensao=4, hidden_dim=4, unseen_as_mask=True)
    encoded = fold.encode(held_out)
    mask_id = int(fold.label_encoders["colour"].transform(["[MASK]"])[0])
    red_id = int(fold.label_encoders["colour"].transform(["red"])[0])
    assert encoded.cat_indices[0].tolist() == [mask_id, red_id]
    assert not encoded.masked_positions.any()  # shown as [MASK], never a hole to score or learn
    with pytest.raises(ValueError):
        TabularEmbedder(train, ["colour"], ["size"], dimensao=4, hidden_dim=4).encode(held_out)


def test_under_fold_the_vocabulary_is_the_training_rows_and_the_decode_stage_runs(monkeypatch, tmp_path) -> None:
    """A category only the held-out rows hold is outside the vocabulary; the evaluation mask hides
    some of those cells in validation and test, and both stages still train and score."""
    dataset = _first_fold_dataset(monkeypatch, tmp_path, "fold")
    fold = FoldSplit(TRAIN, VALIDATION, TEST)
    hyperparameters = Hyperparameters.from_mapping({**TINY, "FOLD_PREPROCESSING": "fold", "PRETRAIN_OBJECTIVE": "value"})
    torch.manual_seed(0)
    np.random.seed(0)
    pretraining = train_pretrainer(dataset, fold, hyperparameters, torch.device("cpu"), BufferedFoldTracker())
    classes = set(pretraining.model.embedder.label_encoders["colour"].classes_)
    assert "violet" not in classes and {"red", "blue"} <= classes
    outcome = train_and_evaluate_decoder(
        dataset=dataset, fold=fold, pretraining=pretraining, hyperparameters=hyperparameters,
        device=torch.device("cpu"), tracker=BufferedFoldTracker(), seed=0, fold_ordinal=1,
        complete_sibling=_complete(),
    )
    assert all(np.isfinite(loss) for loss in outcome.validation_losses)
    cells = outcome.scored_cells
    hidden_violet = cells[(cells["column"] == "colour") & (cells["actual"] == "[MASK]")]
    assert len(hidden_violet) and (hidden_violet["imputed"] != "[MASK]").all()  # a miss, never a hit
    assert "impute/masked/impute_score" in outcome.result.metrics


def test_under_table_the_vocabulary_still_holds_every_category(monkeypatch, tmp_path) -> None:
    dataset = _first_fold_dataset(monkeypatch, tmp_path, "table")
    hyperparameters = Hyperparameters.from_mapping({**TINY, "EPOCHS_PRE": 0})
    pretraining = train_pretrainer(dataset, FoldSplit(TRAIN, VALIDATION, TEST), hyperparameters, torch.device("cpu"), BufferedFoldTracker())
    assert "violet" in set(pretraining.model.embedder.label_encoders["colour"].classes_)
    assert pretraining.model.embedder.unseen_as_mask is False


def test_the_flag_is_an_imputation_flag_table_by_default() -> None:
    from src.training.config import build_training_parser, resolve_training_request, validate_parsed_args

    parser = build_training_parser()
    imputation = ["--dataset_name", "vehicle_00nan", "--task", "imputation"]
    assert resolve_training_request(parser.parse_args(imputation)).hyperparameters.fold_preprocessing == "table"
    asked = resolve_training_request(parser.parse_args([*imputation, "--fold_preprocessing", "fold"]))
    assert asked.hyperparameters.fold_preprocessing == "fold"
    with pytest.raises(SystemExit, match="fold_preprocessing"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--fold_preprocessing", "fold"]))
    with pytest.raises(ValueError, match="fold preprocessing"):
        Hyperparameters.from_mapping({"FOLD_PREPROCESSING": "row"})
