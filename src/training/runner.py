"""Typed orchestration for TRIDENT training."""

import dataclasses
import time
from typing import Mapping

import numpy as np
import pandas as pd
import torch

from src.mlflow_utils import (
    BASELINE_CACHE_TAG,
    DECODE_PATIENCE_TAG,
    DECODE_FREEZE_EPOCHS_TAG,
    DECODE_ENCODER_LR_SCALE_TAG,
    DECODE_SW_WEIGHT_TAG,
    DECODE_HUBER_DELTA_TAG,
    DECODER_HEADS_TAG,
    DECODE_GAP_TOKEN_TAG,
    DECODE_CHECKPOINT_TAG,
    DECODE_METRIC_TAG,
    DECODE_CALIBRATION_TAG,
    DECODE_MASK_WEIGHTING_TAG,
    MASK_RULE_TAG,
    FOLD_PREPROCESSING_TAG,
    EMBEDDING_LOOKUP_TAG,
    MIN_STEPS_PER_EPOCH_TAG,
    TRAIN_ROWS_TAG,
    MEASURED_MISSING_RATE_TAG,
    PRETRAIN_OBJECTIVE_TAG,
    PRETRAIN_GAP_TOKEN_TAG,
    ENCODER_FINAL_NORM_TAG,
    FINETUNE_LABEL_FRACTION_TAG,
    FINETUNE_SCARCE_VALIDATION_TAG,
)
from src.utils import set_global_seed

from .artifacts import ArtifactWriter
from .config import logged_hyperparameters
from .data import build_folds, fold_scaled, load_complete_sibling, prepare_dataset
from .decoding import train_and_evaluate_decoder
from .environment import runtime_environment_tags
from .c15_inputs import fold_dataset
from .finetuning import train_and_evaluate_classifier
from .imputation_metrics import mean_mode_baselines, score_cells
from .pretraining import train_pretrainer
from .summary import compute_cv_summary, stage_timing_metrics, summarize_cross_validation
from .tracking import create_tracker
from .types import (
    CALIBRATION_MISSING_RATE,
    DecodingOutcome,
    FinetuningOutcome,
    FoldKey,
    FoldResult,
    FoldSplit,
    PreparedDataset,
    TrainingRequest,
    TrainingResult,
    task_spec,
)


def _resolve_calibration(
    request: TrainingRequest, dataset: PreparedDataset, complete_sibling: pd.DataFrame | None
) -> tuple[TrainingRequest, float]:
    """The request with ``auto`` resolved to the calibration the run applies, and the measured
    missing rate it was resolved by (ADR 0027).

    The rate is the share of the variant's feature cells that are missing, measured once per
    run on the whole table. Without a complete table there are no validation gaps to fit on, so
    the run keeps ``none`` whatever was asked, and every record of it (parameters, tag,
    hyperparameter file) says so, as the decode checkpoint's fallback does.
    """
    rate = float(dataset.frame.drop(columns=[dataset.label_column]).isna().to_numpy().mean())
    asked = request.hyperparameters.decode_calibration
    applied = asked
    if asked == "auto":
        applied = "gaps" if rate >= CALIBRATION_MISSING_RATE else "none"
        print(f"Measured missing rate {rate:.4f}: decode calibration 'auto' resolves to '{applied}'.")
    if applied == "gaps" and complete_sibling is None:
        print("No complete table to fit the calibration on: the decode calibration falls back to 'none'.")
        applied = "none"
    if applied != asked:
        request = dataclasses.replace(
            request, hyperparameters=dataclasses.replace(request.hyperparameters, decode_calibration=applied)
        )
    return request, rate


def _per_column_scores(
    dataset: PreparedDataset,
    fold: FoldSplit,
    scored_cells: pd.DataFrame,
    baseline_rows: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Each population's per-column errors, against this fold's own naive baseline, with
    every baseline imputer's per-column errors on the same cells beneath the model's."""
    features = dataset.frame.drop(columns=[dataset.label_column])
    train_frame = features.iloc[fold.train_indices].reset_index(drop=True)
    baselines = mean_mode_baselines(
        train_frame, dataset.numerical_columns, dataset.categorical_columns
    )
    # ``groupby`` keys are pandas scalars, not necessarily ``str``; the population column
    # holds strings, so naming that explicitly costs nothing and states the assumption.
    return {
        str(population): pd.concat(
            [score_cells(group, baselines).per_column, baseline_rows.get(str(population))],
            ignore_index=True,
        )
        for population, group in scored_cells.groupby("population", sort=True)
    }


def run_training(request: TrainingRequest) -> TrainingResult:
    """Run all folds and return raw folds plus the legacy aggregate metrics."""
    set_global_seed(request.seed)
    task = task_spec(request.task)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    dataset = prepare_dataset(request.dataset)
    if task.name == "imputation" and request.hyperparameters.c15_arm != "off":
        raise ValueError("C15_ARM is a classification setting; imputation runs keep it off")
    if task.name != "imputation" and request.hyperparameters.fold_preprocessing != "table":
        raise ValueError("FOLD_PREPROCESSING fold is an imputation setting; classification runs keep it table")
    if task.name != "imputation" and request.hyperparameters.decoder_mode != "standard":
        raise ValueError("DECODER_MODE is an imputation setting; classification runs keep it standard")
    # Read once per run, not per fold, and only when there is something to score against.
    complete_sibling = (
        load_complete_sibling(request.dataset) if task.name == "imputation" else None
    )
    if (
        task.name == "imputation"
        and complete_sibling is None
        and request.hyperparameters.decode_checkpoint == "induced"
    ):
        # The induced criterion scores the validation rows' own gaps against the complete
        # table (ADR 0015); without one there is nothing to score, so the run keeps the loss's
        # epoch and every record of it (parameters, tag, hyperparameter file) says so.
        print("No complete table to score the validation gaps against: the decode checkpoint falls back to the loss.")
        request = dataclasses.replace(
            request,
            hyperparameters=dataclasses.replace(request.hyperparameters, decode_checkpoint="loss"),
        )
    measured_missing_rate = None
    if task.name == "imputation":
        request, measured_missing_rate = _resolve_calibration(request, dataset, complete_sibling)
    folds = build_folds(dataset.frame, dataset.label_column, request.cv_folds, request.seed)
    artifacts = ArtifactWriter(request.runtime.output_dir, request.runtime.metrics_dir, request.dataset.dataset_name)
    tracker = create_tracker(
        request.runtime.tracking_enabled,
        request.runtime.tracking_run_role,
        mirror_runs=request.runtime.mirror_runs,
    )
    results: list[FoldResult] = []
    records = []
    # Per-column errors, gathered per fold and written once on the parent.
    # Narrowed from ``object`` now that ``_per_column_scores`` states what it returns; this
    # is what ``write_per_column_imputation`` has always required.
    per_column: dict[FoldKey, dict[str, pd.DataFrame]] = {}

    with tracker.parent_run(
        dataset_name=request.dataset.dataset_name,
        seed=request.seed,
        cv_folds=request.cv_folds,
        hyperparameters=logged_hyperparameters(request),
        lr_scheduler=request.hyperparameters.lr_scheduler,
        environment=runtime_environment_tags(device),
        extra_tags={
            **request.runtime.tracking_tags,
            PRETRAIN_OBJECTIVE_TAG: request.hyperparameters.pretraining_objective,
            PRETRAIN_GAP_TOKEN_TAG: request.hyperparameters.pretrain_gap_token,
            ENCODER_FINAL_NORM_TAG: request.hyperparameters.encoder_final_norm,
            **(
                {
                    BASELINE_CACHE_TAG: "off" if request.runtime.baseline_cache_dir is None else "on",
                    DECODE_PATIENCE_TAG: str(request.hyperparameters.decode_patience),
                    DECODE_FREEZE_EPOCHS_TAG: str(request.hyperparameters.decode_freeze_epochs),
                    DECODE_ENCODER_LR_SCALE_TAG: str(request.hyperparameters.decode_encoder_lr_scale),
                    DECODE_SW_WEIGHT_TAG: str(float(request.hyperparameters.decode_sw_weight)),
                    DECODE_HUBER_DELTA_TAG: str(float(request.hyperparameters.decode_huber_delta)),
                    DECODER_HEADS_TAG: request.hyperparameters.decoder_heads,
                    DECODE_GAP_TOKEN_TAG: request.hyperparameters.decode_gap_token,
                    DECODE_CHECKPOINT_TAG: request.hyperparameters.decode_checkpoint,
                    DECODE_METRIC_TAG: request.hyperparameters.decode_metric,
                    DECODE_CALIBRATION_TAG: request.hyperparameters.decode_calibration,
                    DECODE_MASK_WEIGHTING_TAG: request.hyperparameters.decode_mask_weighting,
                    MASK_RULE_TAG: request.hyperparameters.mask_rule,
                    FOLD_PREPROCESSING_TAG: request.hyperparameters.fold_preprocessing,
                    EMBEDDING_LOOKUP_TAG: request.hyperparameters.embedding_lookup,
                    MIN_STEPS_PER_EPOCH_TAG: str(request.hyperparameters.min_steps_per_epoch),
                    TRAIN_ROWS_TAG: str(request.hyperparameters.train_rows),
                    **(
                        {MEASURED_MISSING_RATE_TAG: f"{measured_missing_rate:.4f}"}
                        if measured_missing_rate is not None
                        else {}
                    ),
                }
                if task.name == "imputation"
                else {
                    FINETUNE_LABEL_FRACTION_TAG: str(request.hyperparameters.finetune_label_fraction),
                    FINETUNE_SCARCE_VALIDATION_TAG: request.hyperparameters.finetune_scarce_validation,
                }
            ),
        },
        task=task.name,
        config_source=request.config_source,
    ) as active_tracker:
        for ordinal, fold in enumerate(folds, start=1):
            if request.cv_folds is not None:
                print(f"\n==================== Running Fold {ordinal}/{request.cv_folds} ====================")
            with active_tracker.fold_run(
                fold=ordinal, cv_folds=request.cv_folds, dataset_name=request.dataset.dataset_name
            ) as fold_tracker:
                pretraining_started = time.perf_counter()
                # ``FOLD_PREPROCESSING fold``: this fold's numbers scaled by its training rows alone;
                # under ``table`` the very same dataset, untouched.
                prepared = (
                    fold_scaled(dataset, fold)
                    if request.hyperparameters.fold_preprocessing == "fold"
                    else dataset
                )
                # C15 (``C15_ARM``): the fold as its arm shows the gaps; the dataset itself when off.
                fold_data = fold_dataset(prepared, fold, request.hyperparameters.c15_arm)
                pretraining = train_pretrainer(
                    fold_data, fold, request.hyperparameters, device, fold_tracker
                )
                pretraining_seconds = time.perf_counter() - pretraining_started
                if request.hyperparameters.c15_arm != "off" and request.hyperparameters.pretraining_epochs > 0:
                    # C1's token geometry: the special tokens as pre-training left them (the readout
                    # below holds them as fine-tuning left them).
                    artifacts.metrics_dir.mkdir(parents=True, exist_ok=True)
                    tokens = {k: v.detach().cpu() for k, v in pretraining.model.embedder.special_embeddings.state_dict().items()}
                    torch.save(tokens, artifacts.metrics_dir / f"c1_tokens_pretrained_fold_{ordinal}.pt")
                    # And the whole encoder as pre-training left it, for drift readings against the kept state.
                    encoder = {f"{part}.{k}": v.detach().cpu() for part in ("embedder", "transformer")
                               for k, v in getattr(pretraining.model, part).state_dict().items()}
                    torch.save(encoder, artifacts.metrics_dir / f"c1_encoder_pretrained_fold_{ordinal}.pt")
                finetuning_started = time.perf_counter()
                # The two tasks produce different outcomes; the union states the contract
                # that already holds at runtime. Exhaustiveness (``assert_never``) waits on
                # the task enum, which cannot narrow a ``str`` comparison.
                finetuning: FinetuningOutcome | DecodingOutcome
                if task.name == "imputation":
                    finetuning = train_and_evaluate_decoder(
                        dataset=prepared,
                        fold=fold,
                        pretraining=pretraining,
                        hyperparameters=request.hyperparameters,
                        device=device,
                        tracker=fold_tracker,
                        seed=request.seed,
                        fold_ordinal=ordinal,
                        complete_sibling=complete_sibling,
                        score_null_path=request.score_null_path,
                        score_column_wise=request.score_column_wise,
                        score_induced_checkpoint=request.score_induced_checkpoint,
                        score_calibrated=request.score_calibrated,
                        score_masked_calibration=request.score_masked_calibration,
                        score_checkpoints=request.score_checkpoints,
                        score_remask=request.score_remask,
                        export_gap_fills=request.export_gap_fills,
                        score_search_objective=request.score_search_objective,
                        baseline_cache_dir=request.runtime.baseline_cache_dir,
                    )
                else:
                    finetuning = train_and_evaluate_classifier(
                        fold_data,
                        fold,
                        pretraining,
                        request.hyperparameters,
                        device,
                        fold_tracker,
                        export_test_probabilities=request.export_test_probabilities,
                    )
                finetuning_seconds = time.perf_counter() - finetuning_started
                # Both stages end with host-side ``.item()`` reads, so GPU work
                # has drained when the clock is read. Logged before plots and
                # model saving so the timing covers training only.
                fold_tracker.log_metrics(
                    stage_timing_metrics(pretraining_seconds, finetuning_seconds)
                )
                if request.plot_losses:
                    suffix = f"_fold_{ordinal}" if request.cv_folds is not None else ""
                    pretraining_plot = artifacts.write_loss_plot(
                        f"pretrain_losses{suffix}.png",
                        list(pretraining.train_losses),
                        list(pretraining.validation_losses),
                    )
                    # Named after the stage that produced the curves, so an imputation
                    # run's plot does not claim to be fine-tuning's.
                    finetuning_plot = artifacts.write_loss_plot(
                        f"{task.stage}_losses{suffix}.png",
                        list(finetuning.train_losses),
                        list(finetuning.validation_losses),
                    )
                    fold_tracker.log_artifact(str(pretraining_plot), artifact_path="plots")
                    fold_tracker.log_artifact(str(finetuning_plot), artifact_path="plots")
                # Narrowed on the outcome type rather than the task name: ``scored_cells``
                # belongs to the decode stage's outcome, and the decoder is exactly what
                # the imputation branch above produced. Same runs take this path as before,
                # but the attribute access is now checked instead of merely correlated.
                if isinstance(finetuning, DecodingOutcome):
                    suffix = f"_fold_{ordinal}" if request.cv_folds is not None else ""
                    preview_path, ledger_path = artifacts.write_imputation_preview(
                        f"imputation{suffix}",
                        finetuning.scored_cells,
                        seed=request.seed,
                        fold=ordinal,
                        scaler=prepared.scaler,
                        numerical_columns=dataset.numerical_columns,
                        decoder_mode=request.hyperparameters.decoder_mode,
                    )
                    fold_tracker.log_artifact(str(preview_path), artifact_path="imputation")
                    fold_tracker.log_artifact(str(ledger_path), artifact_path="imputation")
                    per_column[ordinal] = _per_column_scores(
                        prepared, fold, finetuning.scored_cells, finetuning.baseline_per_column
                    )
                    if finetuning.gap_fills is not None:
                        for path in artifacts.write_gap_fills(
                            f"imputation{suffix}",
                            finetuning.gap_fills,
                            fold,
                            scaler=prepared.scaler,
                            numerical_columns=dataset.numerical_columns,
                        ):
                            fold_tracker.log_artifact(str(path), artifact_path="imputation")
                if isinstance(finetuning, FinetuningOutcome) and finetuning.readout is not None:
                    artifacts.metrics_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(finetuning.readout, artifacts.metrics_dir / f"c15_readout_fold_{ordinal}.pt")
                if isinstance(finetuning, FinetuningOutcome) and finetuning.test_probabilities is not None:
                    artifacts.metrics_dir.mkdir(parents=True, exist_ok=True)
                    np.savez(artifacts.metrics_dir / f"test_probabilities_fold_{ordinal}.npz", **finetuning.test_probabilities)
                if request.save_model:
                    suffix = f"_fold_{ordinal}" if request.cv_folds is not None else ""
                    model_path = artifacts.save_model(f"final_model{suffix}.pt", finetuning.model)
                    fold_tracker.log_artifact(str(model_path), artifact_path="models")
                result = FoldResult(
                    fold=ordinal if request.cv_folds is not None else "single_split",
                    dataset_name=request.dataset.dataset_name,
                    metrics=finetuning.result.metrics,
                )
                results.append(result)
                records.append(fold_tracker.to_record(result))

        if per_column:
            active_tracker.log_artifact(
                str(artifacts.write_per_column_imputation(per_column)), artifact_path="metrics"
            )
        hyperparameters_path = artifacts.write_hyperparameters(request.hyperparameters, task)
        frame = artifacts.write_metrics(results)
        active_tracker.log_artifact(
            str(hyperparameters_path), artifact_path="parameters"
        )
        active_tracker.log_artifact(
            str(artifacts.results_dir / "metrics.csv"), artifact_path="metrics"
        )
        if request.cv_folds is not None:
            tracking_summary = summarize_cross_validation(records, task)
            artifact_paths = artifacts.write_cv_tracking_artifacts(
                records,
                tracking_summary,
                dataset,
                request.seed,
                request.cv_folds,
                task,
            )
            active_tracker.finalize_cross_validation(
                records, tracking_summary, dataset, artifact_paths
            )
        else:
            provenance_path = artifacts.write_tracking_provenance(
                dataset, request.seed, request.cv_folds
            )
            active_tracker.log_prepared_dataset(dataset)
            active_tracker.log_artifact(str(provenance_path), artifact_path="data")
            active_tracker.log_single_split_record(records[0])

    if request.cv_folds is not None and len(results) > 1:
        summary = compute_cv_summary(frame)
        print("\n=== Cross-Validation Results Summary ===")
        for name, statistics in summary.items():
            print(f"{name:<20}: {statistics['mean_std']}")
        print("=========================================\n")
        return TrainingResult(results, {name: float(statistics["mean"]) for name, statistics in summary.items()})
    return TrainingResult(results, {name: float(value) for name, value in results[0].metrics.items() if isinstance(value, (int, float))})
