"""A classification fold carries the validation reading of the epoch it kept (ADR 0029, decision 1)."""

import numpy as np

import src.training.runner as runner
from src.training.types import DatasetSpec, Hyperparameters, RuntimeOptions, TrainingRequest


def test_a_fold_carries_its_kept_epochs_validation_reading(monkeypatch, tmp_path) -> None:
    """``kept_epoch`` is the epoch of the lowest validation loss, the one whose weights the
    test is scored with, and the three validation numbers are read at that epoch. The test
    metrics are unchanged and never carry a validation key under ``test/``."""
    outcomes = []
    original = runner.train_and_evaluate_classifier

    def capture(*args, **kwargs):
        outcome = original(*args, **kwargs)
        outcomes.append(outcome)
        return outcome

    monkeypatch.setattr(runner, "train_and_evaluate_classifier", capture)
    request = TrainingRequest(
        dataset=DatasetSpec.from_name("vehicle_00nan", "class"),
        hyperparameters=Hyperparameters.from_mapping(
            {"DIM": 16, "HIDDEN_DIM": 8, "HEADS": 4, "LAYERS": 1, "DIM_FEED": 16, "EPOCHS_PRE": 1, "BATCH": 64, "EPOCH_FINE": 4}
        ),
        runtime=RuntimeOptions(output_dir=tmp_path / "results", metrics_dir=tmp_path / "metrics", tracking_enabled=False),
        seed=42,
        cv_folds=None,
        plot_losses=False,
        save_model=False,
    )

    result = runner.run_training(request)

    (fold,) = result.fold_results
    (outcome,) = outcomes
    assert fold.metrics["kept_epoch"] == int(np.argmin(outcome.validation_losses))
    for key in ("val_f1_macro", "val_f1_micro", "val_accuracy"):
        assert 0.0 <= float(fold.metrics[key]) <= 1.0
    assert {"accuracy", "f1_micro", "f1_macro"} <= set(fold.metrics)
    assert not any(key.startswith("test/val") for key in fold.metrics)


def test_the_classification_search_objective_is_refused_for_imputation() -> None:
    """The flag chooses between classification's test and validation splits (ADR 0029,
    decision 2); an imputation study ranks by --search_objective instead."""
    import pytest

    from src.training.cli import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--dataset_name", "vehicle_40nan", "--task", "imputation", "--classification_search_objective", "validation"])
    assert parse_args(["--dataset_name", "vehicle_40nan", "--classification_search_objective", "validation"]).classification_search_objective == "validation"


def test_exported_test_probabilities_reproduce_the_folds_macro_f1(tmp_path) -> None:
    """``--export_test_probabilities`` writes each fold's test rows, labels and class
    probabilities; their argmax is the prediction the fold was scored with, so a later
    threshold-free metric reads the same model."""
    from sklearn.metrics import average_precision_score, f1_score

    request = TrainingRequest(
        dataset=DatasetSpec.from_name("vehicle_00nan", "class"),
        hyperparameters=Hyperparameters.from_mapping(
            {"DIM": 16, "HIDDEN_DIM": 8, "HEADS": 4, "LAYERS": 1, "DIM_FEED": 16, "EPOCHS_PRE": 1, "BATCH": 64, "EPOCH_FINE": 2}
        ),
        runtime=RuntimeOptions(output_dir=tmp_path / "results", metrics_dir=tmp_path / "metrics", tracking_enabled=False),
        seed=42,
        cv_folds=2,
        plot_losses=False,
        save_model=False,
        export_test_probabilities=True,
    )

    result = runner.run_training(request)

    files = sorted((tmp_path / "metrics").rglob("test_probabilities_fold_*.npz"))
    assert len(files) == len(result.fold_results) == 2
    for path, fold in zip(files, result.fold_results):
        saved = np.load(path)
        probabilities = saved["test_probabilities"]
        assert probabilities.shape == (len(saved["test_indices"]), 4)
        assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
        f1 = f1_score(saved["test_labels"], probabilities.argmax(axis=1), average="macro")
        assert abs(f1 - float(fold.metrics["f1_macro"])) < 1e-12
        # every fold logs PR AUC, computed from these same probabilities
        labels = saved["test_labels"]
        expected = np.mean([average_precision_score(labels == c, probabilities[:, c]) for c in np.unique(labels)])
        assert abs(expected - float(fold.metrics["pr_auc"])) < 1e-6


def test_macro_average_precision_leaves_an_absent_class_out() -> None:
    from src.training.finetuning import macro_average_precision

    assert macro_average_precision(np.array([0, 1, 1]), np.eye(3)[[0, 1, 1]]) == 1.0
    # class 0: positives at ranks 1 and 3 -> AP (1 + 2/3) / 2; class 1: its one positive at rank 2 -> AP 1/2
    scores = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9]])
    assert abs(macro_average_precision(np.array([0, 1, 0]), scores) - ((1 + 2 / 3) / 2 + 1 / 2) / 2) < 1e-12
    assert np.isnan(macro_average_precision(np.array([0, 1, 0]), np.full((3, 2), np.nan)))
