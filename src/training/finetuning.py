"""Classifier fine-tuning and fold metric calculation."""

from dataclasses import replace
from typing import Any, Sequence

import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, log_loss, precision_score, recall_score  # type: ignore[attr-defined]
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

from src.models import TridentModel
from src.utils import preprocess_table

from .schedulers import StageScheduler, batches_per_epoch
from .types import FinetuningOutcome, FoldResult, FoldSplit, Hyperparameters, PreparedDataset, PretrainingOutcome, TrainingTracker


def _finetune_parameters(model: Any, hyperparameters: Hyperparameters) -> Any:
    """What fine-tuning's optimizer trains: every parameter at one rate, as every run before C1's arms;
    the head alone under ``FINETUNE_FREEZE_ENCODER all``; or two groups, the head at
    ``finetune_head_lr_scale`` and the encoder at ``finetune_encoder_lr_scale`` times the base rate."""
    base = hyperparameters.finetuning_learning_rate
    head = list(model.classifier.parameters())
    if hyperparameters.finetune_freeze_encoder == "all":
        return head if hyperparameters.finetune_head_lr_scale == 1.0 else [{"params": head, "lr": base * hyperparameters.finetune_head_lr_scale}]
    if hyperparameters.finetune_encoder_lr_scale == 1.0 and hyperparameters.finetune_head_lr_scale == 1.0:
        return model.parameters()
    encoder = [*model.embedder.parameters(), *model.transformer.parameters()]
    return [{"params": head, "lr": base * hyperparameters.finetune_head_lr_scale},
            {"params": encoder, "lr": base * hyperparameters.finetune_encoder_lr_scale}]


def macro_average_precision(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """PR AUC: one-vs-rest average precision of each class present in ``labels``, averaged; a class
    absent from the fold has no precision-recall curve and is left out (E202's definition). A diverged fold's
    non-finite probabilities give NaN, as they give a low F1, rather than stopping the run."""
    if not np.isfinite(probabilities).all():
        return float("nan")
    return float(np.mean([average_precision_score(labels == c, probabilities[:, c]) for c in np.unique(labels)]))


def build_fold_result(
    fold: int | str,
    dataset_name: str,
    expected_labels: np.ndarray,
    predicted_labels: np.ndarray,
    dataset_label_classes: Sequence[object] | None = None,
    probabilities: np.ndarray | None = None,
) -> FoldResult:
    """Build the legacy per-fold classification metric set; with ``probabilities`` (rows × encoded
    classes) it adds ``pr_auc``, the threshold-free measure of E202."""
    metrics: dict[str, float | int | str] = {
        "accuracy": accuracy_score(expected_labels, predicted_labels),
        "f1_micro": f1_score(expected_labels, predicted_labels, average="micro"),
        "f1_macro": f1_score(expected_labels, predicted_labels, average="macro"),
        "precision_micro": precision_score(
            expected_labels, predicted_labels, average="micro", zero_division=0
        ),
        "precision_macro": precision_score(
            expected_labels, predicted_labels, average="macro", zero_division=0
        ),
        "recall_micro": recall_score(expected_labels, predicted_labels, average="micro", zero_division=0
        ),
        "recall_macro": recall_score(expected_labels, predicted_labels, average="macro", zero_division=0
        ),
    }
    if probabilities is not None:
        metrics["pr_auc"] = macro_average_precision(expected_labels, probabilities)
    labels = (
        dataset_label_classes
        if dataset_label_classes is not None
        else np.unique(np.concatenate([expected_labels, predicted_labels]))
    )
    if len(labels) == 2:
        encoded_labels = (
            np.arange(len(dataset_label_classes)) if dataset_label_classes is not None else None
        )
        matrix = confusion_matrix(expected_labels, predicted_labels, labels=encoded_labels)
        metrics.update(
            {
                "confusion_matrix_tn": matrix[0, 0],
                "confusion_matrix_fp": matrix[0, 1],
                "confusion_matrix_fn": matrix[1, 0],
                "confusion_matrix_tp": matrix[1, 1],
            }
        )
    return FoldResult(fold=fold, dataset_name=dataset_name, metrics=metrics)


def labelled_rows(labels: np.ndarray, fraction: float) -> np.ndarray:
    """E136: the sorted positions of the training rows whose labels fine-tuning sees.

    A stratified draw fixed by the rows themselves (``random_state`` 0), so S, T and B of one fold see the same
    labelled rows; the run's seed enters through the fold split. ``fraction`` 1.0 keeps every row.
    """
    if fraction >= 1:
        return np.arange(len(labels))
    keep, _ = train_test_split(np.arange(len(labels)), train_size=fraction, stratify=labels, random_state=0)
    return np.sort(np.asarray(keep))


def train_and_evaluate_classifier(
    dataset: PreparedDataset,
    fold: FoldSplit,
    pretraining: PretrainingOutcome,
    hyperparameters: Hyperparameters,
    device: torch.device,
    tracker: TrainingTracker,
    export_test_probabilities: bool = False,
) -> FinetuningOutcome:
    """Fine-tune and evaluate the classifier using the legacy optimization loop."""
    train_frame = dataset.frame.iloc[fold.train_indices].reset_index(drop=True)
    validation_frame = dataset.frame.iloc[fold.validation_indices].reset_index(drop=True)
    test_frame = dataset.frame.iloc[fold.test_indices].reset_index(drop=True)
    train_labels = torch.tensor(train_frame[dataset.label_column].values, dtype=torch.long, device=device)
    validation_labels = torch.tensor(
        validation_frame[dataset.label_column].values, dtype=torch.long, device=device
    )
    test_labels = torch.tensor(test_frame[dataset.label_column].values, dtype=torch.long, device=device)

    processed_train = preprocess_table(
        train_frame.drop(columns=[dataset.label_column]), p_base=0.0, fine_tunning=True
    )
    processed_validation = preprocess_table(
        validation_frame.drop(columns=[dataset.label_column]), p_base=0.0, fine_tunning=True
    )
    processed_test = preprocess_table(
        test_frame.drop(columns=[dataset.label_column]), p_base=0.0, fine_tunning=True
    )

    # E136: fine-tuning sees a fixed stratified share of the training rows' labels; sliced after the token
    # replacement (which fits nothing) and before the class weights, which come from the kept labels alone.
    kept_rows = labelled_rows(train_labels.cpu().numpy(), hyperparameters.finetune_label_fraction)
    if len(kept_rows) < len(processed_train):
        processed_train = processed_train.iloc[kept_rows].reset_index(drop=True)
        train_labels = train_labels[torch.as_tensor(kept_rows, device=device)]
    # E138: the validation split scarce too, the same draw, so the kept epoch is chosen on few labels as well.
    if hyperparameters.finetune_scarce_validation == "on":
        kept_validation_rows = labelled_rows(validation_labels.cpu().numpy(), hyperparameters.finetune_label_fraction)
        if len(kept_validation_rows) < len(processed_validation):
            processed_validation = processed_validation.iloc[kept_validation_rows].reset_index(drop=True)
            validation_labels = validation_labels[torch.as_tensor(kept_validation_rows, device=device)]

    number_of_labels = len(dataset.label_classes)
    present_classes = np.unique(train_labels.cpu().numpy())
    class_weights_array = np.ones(number_of_labels, dtype=np.float32)
    if len(present_classes) > 0:
        computed_weights = compute_class_weight(
            class_weight="balanced", classes=present_classes, y=train_labels.cpu().numpy()
        )
        for label, weight in zip(present_classes, computed_weights):
            class_weights_array[label] = weight
    class_weights = torch.tensor(class_weights_array, dtype=torch.float32, device=device)
    model = TridentModel(
        embedder=pretraining.model.embedder,
        transformer=pretraining.model.transformer,
        num_labels=number_of_labels,
        class_weights=class_weights,
    ).to(device)
    # C1's channel probe (``FINETUNE_FREEZE_ENCODER all``): the encoder stays as pre-training left it,
    # in eval mode (no dropout) and out of the optimizer; the head alone trains.
    frozen = hyperparameters.finetune_freeze_encoder == "all"
    encoder = [*model.embedder.parameters(), *model.transformer.parameters()]
    if frozen:
        for parameter in encoder:
            parameter.requires_grad_(False)
    optimizer = optim.AdamW(
        _finetune_parameters(model, hyperparameters),
        lr=hyperparameters.finetuning_learning_rate,
        weight_decay=hyperparameters.finetuning_weight_decay,
    )
    scheduler = StageScheduler(
        optimizer,
        hyperparameters.finetune_lr_scheduler or hyperparameters.lr_scheduler,
        epochs=hyperparameters.finetuning_epochs,
        batches_per_epoch=batches_per_epoch(len(processed_train), hyperparameters.batch_size),
    )
    best_validation_loss = float("inf")
    best_model_state = None
    # The validation reading of the kept epoch (ADR 0029, decision 1); the last epoch's when
    # no epoch improved on infinity, which is the model the loop then keeps.
    kept_validation: dict[str, float | int] = {}
    last_validation: dict[str, float | int] = {}
    train_losses: list[float] = []
    validation_losses: list[float] = []

    # Fine-tuning re-uses the same rows every epoch, so encoding happens once.
    train_encoded = model.embedder.encode(processed_train, device)
    validation_encoded = model.embedder.encode(processed_validation, device)
    test_encoded = model.embedder.encode(processed_test, device)

    print("\n=== Starting Fine-Tuning (Classification) ===")
    for epoch in tqdm(range(hyperparameters.finetuning_epochs), desc="Fine-tuning epochs"):
        model.train()
        # C1's fix arm: the first ``finetune_freeze_epochs`` epochs train the head on a fixed encoder
        # (a frozen parameter gets no gradient, so AdamW leaves it alone, weight decay included).
        held = frozen or epoch < hyperparameters.finetune_freeze_epochs
        if hyperparameters.finetune_freeze_epochs and not frozen:
            for parameter in encoder:
                parameter.requires_grad_(not held)
        if held:
            model.embedder.eval()
            model.transformer.eval()
        # Drawn on the CPU generator, then moved once so batch slicing stays on device.
        indices = torch.randperm(len(processed_train)).to(device)
        # Accumulated on device in float64, so the per-batch losses are summed in
        # the same order and precision as before without a synchronisation each step.
        train_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        train_batch_count = 0
        for start in range(0, len(processed_train), hyperparameters.batch_size):
            batch_indices = indices[start : start + hyperparameters.batch_size]
            logits, loss = model(train_encoded[batch_indices], labels=train_labels[batch_indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.after_batch()
            train_loss_sum += loss.detach().double()
            train_batch_count += 1
        average_train_loss = (train_loss_sum / train_batch_count).item()
        train_losses.append(average_train_loss)

        model.eval()
        with torch.no_grad():
            validation_logits, validation_loss = model(
                validation_encoded, labels=validation_labels
            )
            validation_predictions = torch.argmax(validation_logits, dim=1)
        validation_loss_value = validation_loss.item()
        validation_losses.append(validation_loss_value)
        validation_expected = validation_labels.cpu().numpy()
        validation_predicted = validation_predictions.cpu().numpy()
        validation_f1_micro = float(f1_score(validation_expected, validation_predicted, average="micro"))
        validation_f1_macro = float(f1_score(validation_expected, validation_predicted, average="macro"))
        tracker.log_metrics(
            {
                "finetune/train_loss": float(average_train_loss),
                "finetune/val_loss": float(validation_loss_value),
                "finetune/val_f1_micro": validation_f1_micro,
                "finetune/val_f1_macro": validation_f1_macro,
                "finetune/learning_rate": scheduler.learning_rate,
            },
            step=epoch,
        )
        last_validation = {
            "val_f1_macro": validation_f1_macro,
            "val_f1_micro": validation_f1_micro,
            "val_accuracy": float(accuracy_score(validation_expected, validation_predicted)),
            "kept_epoch": epoch,
        }
        scheduler.after_epoch(validation_loss_value)
        if validation_loss_value < best_validation_loss:
            best_validation_loss = validation_loss_value
            best_model_state = {
                name: tensor.detach().clone() for name, tensor in model.state_dict().items()
            }
            kept_validation = last_validation

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    model.eval()
    with torch.no_grad():
        test_logits, test_loss = model(test_encoded, labels=test_labels)
        test_predictions = torch.argmax(test_logits, dim=1)
    readout = None
    if hyperparameters.c15_arm != "off":
        # C15's readouts: per-row probabilities of the kept model on the validation and test rows,
        # their unweighted log loss, and the kept state, so an analysis needs no retraining.
        with torch.no_grad():
            validation_probabilities = torch.softmax(model(validation_encoded, labels=validation_labels)[0], dim=1).cpu().numpy()
            test_probabilities = torch.softmax(test_logits, dim=1).cpu().numpy()
        classes = np.arange(number_of_labels)
        test_log_loss = float(log_loss(test_labels.cpu().numpy(), test_probabilities, labels=classes))
        val_log_loss = float(log_loss(validation_labels.cpu().numpy(), validation_probabilities, labels=classes))
        readout = {
            "arm": hyperparameters.c15_arm,
            "validation_indices": np.asarray(fold.validation_indices),
            "test_indices": np.asarray(fold.test_indices),
            "validation_labels": validation_labels.cpu().numpy(),
            "test_labels": test_labels.cpu().numpy(),
            "validation_probabilities": validation_probabilities,
            "test_probabilities": test_probabilities,
            "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
            "test_log_loss": test_log_loss,
            "val_log_loss": val_log_loss,
            "labelled_rows": int(len(train_labels)),
            "validation_rows": int(len(validation_labels)),
        }
    exported = None
    if export_test_probabilities:
        exported = {
            "test_indices": np.asarray(fold.test_indices),
            "test_labels": test_labels.cpu().numpy(),
            "test_probabilities": torch.softmax(test_logits, dim=1).cpu().numpy(),
        }
    result = build_fold_result(
        fold="single_split",
        dataset_name=dataset.frame.attrs.get("dataset_name", ""),
        expected_labels=test_labels.cpu().numpy(),
        predicted_labels=test_predictions.cpu().numpy(),
        dataset_label_classes=dataset.label_classes,
        probabilities=torch.softmax(test_logits, dim=1).cpu().numpy(),
    )
    tracker.log_metrics(
        {
            **{f"test/{name}": float(value) for name, value in result.metrics.items()},
            "test/loss": float(test_loss.item()),
        }
    )
    # Added after the test metrics are logged, so no validation number is logged as ``test/``.
    result = replace(result, metrics={**result.metrics, **(kept_validation or last_validation)})
    if readout is not None:
        result = replace(result, metrics={**result.metrics, "test_log_loss": test_log_loss, "val_log_loss": val_log_loss})
    return FinetuningOutcome(
        model=model,
        result=result,
        train_losses=train_losses,
        validation_losses=validation_losses,
        readout=readout,
        test_probabilities=exported,
    )
