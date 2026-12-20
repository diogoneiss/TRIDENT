"""Decode stage: train a decoder to reconstruct hidden cells, then score what it fills in.

The imputation task's counterpart to classifier fine-tuning. It reuses the encoder
pre-training produced, trains on masks re-rolled every epoch exactly as pre-training does,
and selects its checkpoint on a validation mask that never changes so that the loss moves
only when the model does. See ADR 0004.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from tqdm import tqdm

from src.embedder import EncodedTable, EpochMasker, as_category_strings
from src.training.mask_propensity import propensity_weights
from src.models import DecodedCells, TridentDecoder
from src.utils import preprocess_table

from .data import evaluation_mask, in_variant_dtypes
from .baseline_cache import BaselineScorer
from .calibration import Calibration, apply_calibration, fit_calibration
from .distribution_metrics import distribution_scores, naive_distances
from .imputation_metrics import (
    CATEGORICAL,
    CLASS_SCORE,
    NUMERICAL,
    _ratio,
    class_conditional_score,
    class_mean_mode_baselines,
    class_naive_errors,
    mean_mode_baselines,
    score_cells,
)
from .schedulers import StageScheduler, batches_per_epoch, training_batch_size, training_rows
from .types import (
    DEFAULT_DECODE_METRIC,
    DecodingOutcome,
    FoldResult,
    FoldSplit,
    Hyperparameters,
    PreparedDataset,
    PretrainingOutcome,
    TrainingTracker,
)


def train_and_evaluate_decoder(
    dataset: PreparedDataset,
    fold: FoldSplit,
    pretraining: PretrainingOutcome,
    hyperparameters: Hyperparameters,
    device: torch.device,
    tracker: TrainingTracker,
    seed: int,
    fold_ordinal: int,
    complete_sibling: pd.DataFrame | None = None,
    score_null_path: bool = False,
    score_search_objective: bool = False,
    baseline_cache_dir: Path | None = None,
    score_column_wise: bool = False,
    score_induced_checkpoint: bool = False,
    score_calibrated: bool = False,
    score_masked_calibration: bool = False,
    score_checkpoints: bool = False,
    score_remask: bool = False,
    export_gap_fills: bool = False,
) -> DecodingOutcome:
    """Train the decoder on this fold and score what it reconstructs on the test split.

    ``score_search_objective`` additionally scores the validation split, for a
    hyper-parameter search that must never rank trials on the test split (ADR 0005).
    """
    features = dataset.frame.drop(columns=[dataset.label_column])
    # ``fold_frame`` is the fold's whole training split, what the naive fills and the baseline
    # imputers are fit on; ``train_frame`` is what the model trains on, the same rows unless
    # ``TRAIN_ROWS`` caps them (mimic/15), so a capped run is scored in an uncapped run's units.
    fold_frame = features.iloc[fold.train_indices].reset_index(drop=True)
    train_frame = features.iloc[training_rows(fold.train_indices, hyperparameters.train_rows)].reset_index(drop=True)
    validation_frame = features.iloc[fold.validation_indices].reset_index(drop=True)
    # ``DECODE_METRIC impute_score_classcond`` (imputation-protocol/70): the naive fill each score
    # divides by is the mean or mode among the training rows of the scored row's own class.
    classwise = hyperparameters.decode_metric == CLASS_SCORE
    classes = dataset.frame[dataset.label_column].astype(str).to_numpy()
    class_baselines = (
        class_mean_mode_baselines(
            fold_frame, classes[fold.train_indices], dataset.numerical_columns, dataset.categorical_columns
        )
        if classwise
        else {}
    )
    validation_classes = (classes[fold.validation_indices], class_baselines) if classwise else None

    model = TridentDecoder(
        embedder=pretraining.model.embedder,
        transformer=pretraining.model.transformer,
        batched_heads=hyperparameters.decoder_heads == "batched",
        lambda_num=hyperparameters.lambda_num,
        sw_weight=hyperparameters.decode_sw_weight,
        huber_delta=hyperparameters.decode_huber_delta,
        numerical_head=hyperparameters.numerical_head,
        hl_bins=hyperparameters.hl_bins,
        # ``NUMERICAL_HEAD hl_gauss``: bins from the fold's training rows only, as encoded for the targets (NaN at a
        # gap). Encoded as pre-training encodes, without ``_clean``, whose draws would move every mask after it.
        hl_values=(
            pretraining.model.embedder.encode(fold_frame, device).num_values.cpu().numpy()
            if hyperparameters.numerical_head == "hl_gauss"
            else None
        ),
        row_attention=hyperparameters.row_attention,
    ).to(device)
    optimizer = optim.AdamW(
        _decode_parameters(model, hyperparameters),
        lr=hyperparameters.decode_learning_rate,
        weight_decay=hyperparameters.decode_weight_decay,
    )
    # E50: the pre-trained embedder and transformer, held fixed for the first epochs if asked.
    encoder = [*model.embedder.parameters(), *model.transformer.parameters()]
    train_batch = training_batch_size(len(train_frame), hyperparameters.batch_size, hyperparameters.min_steps_per_epoch)
    scheduler = StageScheduler(
        optimizer,
        hyperparameters.lr_scheduler,
        epochs=hyperparameters.decode_epochs,
        batches_per_epoch=batches_per_epoch(len(train_frame), train_batch),
    )

    # Clean targets never change, so they are encoded once per fold. The validation mask
    # is drawn once too: a re-rolled one would move the loss for reasons that have
    # nothing to do with the model, making checkpoint selection meaningless.
    embedder = model.embedder
    # What the model sees at a row's real gap: the [NULL] it stores, or [MASK] as the induced
    # scoring presents it (``DECODE_GAP_TOKEN``, T02 step 2). Applied to every input the decode
    # stage shows the model, never to the clean targets; the loss positions do not move.
    shown = embedder.gaps_as_mask if hyperparameters.decode_gap_token == "mask" else _as_is
    clean_train = embedder.encode(_clean(train_frame), device)
    clean_validation = embedder.encode(_clean(validation_frame), device)
    # ``ROW_ATTENTION axial_context``: the context rows are training rows with nothing hidden on purpose, their real
    # gaps shown as the stage shows them. Evaluation reads a fixed bank of them; each training batch reads rows drawn
    # outside it. Both draw from their own streams, so the masks and orders draw as they do under ``none``.
    row_view = None
    if hyperparameters.row_attention == "axial_context":
        if len(train_frame) - train_batch < 1:
            raise ValueError(
                "ROW_ATTENTION axial_context needs a training batch smaller than the training rows: "
                "lower BATCH or set MIN_STEPS_PER_EPOCH>=2"
            )
        row_view = shown(clean_train)
        bank_rows = np.random.default_rng([seed, fold_ordinal, 1]).choice(
            len(train_frame), size=min(hyperparameters.row_context_size, len(train_frame)), replace=False
        )
        model.set_row_context(row_view[torch.from_numpy(np.sort(bank_rows)).to(device)])
        context_stream = np.random.default_rng([seed, fold_ordinal, 0])
    hidden_validation = shown(
        embedder.encode(
            evaluation_mask(
                validation_frame, hyperparameters.eval_mask_rate, seed, fold_ordinal
            ),
            device,
        )
    )

    train_losses: list[float] = []
    validation_losses: list[float] = []
    best_validation_loss = float("inf")
    best_state = None
    best_epoch = 0
    # A second checkpoint, kept only as a diagnostic (``score_induced_checkpoint``): the epoch
    # whose validation rows' own gaps score best, against the complete sibling, where the
    # checkpoint above is the epoch of the lowest loss on the fixed validation mask. Watching it
    # costs one extra forward pass an epoch, in eval mode, so training draws nothing more.
    # ADR 0015: with ``DECODE_CHECKPOINT induced`` that second checkpoint is the one the run
    # keeps; without a complete sibling there are no gaps to score and the loss's epoch is kept.
    by_gaps = hyperparameters.decode_checkpoint == "induced" and complete_sibling is not None
    # E43: ``DECODE_CHECKPOINT masked`` keeps the epoch whose fixed validation mask scores best by
    # ``impute_score``. It reads observed cells only, so it needs no complete table: the criterion a
    # deployed model can use. ``score_checkpoints`` watches every criterion and scores the test
    # split at each one's epoch too, all on the trajectory the run trains anyway.
    by_mask = hyperparameters.decode_checkpoint == "masked"
    kept_criterion = "induced" if by_gaps else "masked" if by_mask else "loss"
    gap_score = None
    if (score_induced_checkpoint or score_checkpoints or by_gaps) and complete_sibling is not None:
        model.eval()
        gap_score = _ValidationGapScore(
            model, dataset, validation_frame, complete_sibling, fold.validation_indices,
            mean_mode_baselines(fold_frame, dataset.numerical_columns, dataset.categorical_columns),
            device, hyperparameters.decode_metric, validation_classes,
        )
    best_gap_score = float("inf")
    gap_state = None
    gap_epoch = 0
    mask_score = None
    if by_mask or score_checkpoints:
        model.eval()
        mask_score = _ValidationMaskScore(
            model, hidden_validation, clean_validation,
            mean_mode_baselines(fold_frame, dataset.numerical_columns, dataset.categorical_columns),
            hyperparameters.decode_metric, validation_classes,
        )
    best_mask_score = float("inf")
    mask_state = None
    mask_epoch = 0

    print("\n=== Starting Decoding (reconstructing hidden cells) ===")
    # Fresh masks every epoch, drawn as preprocess_table draws them, on tensors encoded once;
    # with ``DECODE_MASK_WEIGHTING propensity`` (E65), weighted towards where the fold's gaps fall.
    weights = (
        propensity_weights(train_frame, dataset.categorical_columns)
        if hyperparameters.decode_mask_weighting == "propensity"
        else None
    )
    train_masker = EpochMasker(embedder, train_frame, device, weights=weights, row_rates=hyperparameters.row_mask_rates)
    for epoch in tqdm(range(hyperparameters.decode_epochs), desc="Decode epochs"):
        if hyperparameters.decode_freeze_epochs:
            # A frozen parameter gets no gradient, so AdamW leaves it alone, weight decay included.
            for parameter in encoder:
                parameter.requires_grad_(epoch >= hyperparameters.decode_freeze_epochs)
        hidden_train = shown(train_masker.draw(hyperparameters.mask_probability))
        model.train()
        order_host = torch.randperm(len(train_frame))
        order = order_host.to(device)
        running = torch.zeros((), dtype=torch.float64, device=device)
        running_sliced = torch.zeros((), dtype=torch.float64, device=device) if hyperparameters.decode_sw_weight > 0 else None
        steps = 0
        for start in range(0, len(train_frame), train_batch):
            batch = order[start : start + train_batch]
            optimizer.zero_grad()
            if row_view is None:
                loss, parts = model(hidden_train[batch], clean_train[batch])
            else:
                row_context = _batch_context(
                    row_view, context_stream, order_host[start : start + train_batch].numpy(), hyperparameters.row_context_size
                )
                loss, parts = model(hidden_train[batch], clean_train[batch], row_context=row_context)
            loss.backward()
            optimizer.step()
            scheduler.after_batch()
            running += loss.detach().double()
            if running_sliced is not None and "sliced" in parts:
                running_sliced += parts["sliced"].double()
            steps += 1
        train_losses.append(float((running / max(steps, 1)).item()))
        # ``--decode_sw_weight`` (imputation-protocol/73): the term's own mean, inside the train loss above
        sliced = {} if running_sliced is None else {"decode/train_sliced": float((running_sliced / max(steps, 1)).item())}

        model.eval()
        with torch.no_grad():
            validation_loss, _ = model(hidden_validation, clean_validation)
        validation_losses.append(float(validation_loss.item()))
        tracker.log_metrics(
            {
                "decode/train_loss": train_losses[-1],
                "decode/val_loss": validation_losses[-1],
                "decode/learning_rate": scheduler.learning_rate,
                **sliced,
            },
            step=epoch,
        )
        scheduler.after_epoch(validation_losses[-1])
        if validation_losses[-1] < best_validation_loss:
            best_validation_loss = validation_losses[-1]
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            best_epoch = epoch
        if gap_score is not None:
            epoch_gap_score = gap_score.score(model)
            tracker.log_metrics({"decode/val_induced_score": epoch_gap_score}, step=epoch)
            if epoch_gap_score < best_gap_score:
                best_gap_score = epoch_gap_score
                gap_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
                gap_epoch = epoch
        if mask_score is not None:
            epoch_mask_score = mask_score.score(model)
            tracker.log_metrics({"decode/val_masked_score": epoch_mask_score}, step=epoch)
            if epoch_mask_score < best_mask_score:
                best_mask_score = epoch_mask_score
                mask_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
                mask_epoch = epoch
        # Early stopping only ends the loop: the checkpoint is the best epoch either way, counted
        # from the epoch the run's own criterion would keep.
        kept_epoch = gap_epoch if by_gaps else mask_epoch if by_mask else best_epoch
        if hyperparameters.decode_patience and epoch - kept_epoch >= hyperparameters.decode_patience:
            break

    kept_state = gap_state if by_gaps else mask_state if by_mask else best_state
    if kept_state is not None:
        model.load_state_dict(kept_state)
    model.eval()

    test_frame = features.iloc[fold.test_indices].reset_index(drop=True)
    baselines = mean_mode_baselines(
        fold_frame, dataset.numerical_columns, dataset.categorical_columns
    )
    # The baseline imputers, fit on this same training split, scored later on exactly
    # the cells the model is scored on (ADR 0007). Their numbers say whether the bar the
    # ranking score divides by is low, and whether a plain tabular imputer clears it. They
    # never depend on the model, so a run that shares this fold reuses them from the cache,
    # and the imputers are fit only if some population is not there.
    baseline_scorer = BaselineScorer(
        fold_frame, dataset.numerical_columns, dataset.categorical_columns, baseline_cache_dir
    )
    hidden_test = shown(
        embedder.encode(
            evaluation_mask(test_frame, hyperparameters.eval_mask_rate, seed, fold_ordinal), device
        )
    )
    raw_variant = (
        dataset.raw_numerical.iloc[fold.test_indices].reset_index(drop=True)
        if dataset.raw_numerical is not None
        else None
    )
    cells = _score_population(
        model, hidden_test, embedder.encode(_clean(test_frame), device), "masked", raw_variant
    )
    masked_test = cells

    metrics: dict[str, float | int | str] = {}
    if hyperparameters.decode_patience:
        metrics["decode/epochs_trained"] = len(train_losses)
    scored = score_cells(cells, baselines)
    metrics.update({f"impute/masked/{name}": value for name, value in scored.metrics.items()})
    # A run that ranks by the distributional score logs it for its own cells, beside ``impute_score``
    # (imputation-protocol/51); every other run's keys are as they were.
    distributional = hyperparameters.decode_metric == "dist_score"
    if distributional:
        metrics.update({f"impute/masked/{name}": value for name, value in distribution_scores(cells, baselines).items()})
    # Scored here, while ``cells`` holds the masked population alone: the induced cells
    # are appended to it further down.
    masked_baselines = baseline_scorer.score(test_frame, cells, baselines)
    metrics.update(
        {f"impute/masked/{name}": value for name, value in masked_baselines.metrics.items()}
    )
    baseline_per_column = {"masked": masked_baselines.per_column}
    test_classes = classes[fold.test_indices]
    if classwise:
        metrics.update(_class_conditional_scores("impute/masked", metrics, cells, test_classes, class_baselines, baselines))
    # Nominal is what was asked for; realised is what the masking helper actually hid,
    # which falls as missingness rises because it never hides an already-missing cell.
    eligible = int(hidden_test.masked_positions.numel() - _already_missing(test_frame))
    metrics["impute/masked/realised_rate"] = (
        len(cells) / eligible if eligible else 0.0
    )

    # Extra difficulties, scored on this same checkpoint. Diagnostics only: the primary
    # rate above is what validation selected on and what ranks the fold.
    clean_test = embedder.encode(_clean(test_frame), device)
    for extra in hyperparameters.eval_mask_rates_extra:
        at_rate = _score_population(
            model,
            shown(embedder.encode(evaluation_mask(test_frame, extra, seed, fold_ordinal), device)),
            clean_test,
            "masked",
        )
        prefix = f"impute/masked/rate_{round(extra * 100)}"
        metrics.update(
            {f"{prefix}/{name}": value for name, value in score_cells(at_rate, baselines).metrics.items()}
        )
        metrics.update(
            {
                f"{prefix}/{name}": value
                for name, value in baseline_scorer.score(test_frame, at_rate, baselines).metrics.items()
            }
        )

    # ADR 0027: under ``DECODE_CALIBRATION gaps`` the induced output is the calibrated one, fitted
    # on the validation rows' own gaps at the kept checkpoint. The runner has resolved ``auto``
    # already, and never leaves ``gaps`` on a run without a complete table. Checkpoint selection,
    # the masked population, the other checkpoints' readouts and the search objective stay
    # uncalibrated.
    calibrate = hyperparameters.decode_calibration == "gaps" and complete_sibling is not None
    raw_induced = None
    if complete_sibling is not None:
        raw_induced = _score_induced_missing(
            model, dataset, test_frame, complete_sibling, fold.test_indices, device
        )
        induced = raw_induced
        if calibrate:
            calibration = _validation_calibration(
                model, dataset, validation_frame, complete_sibling, fold.validation_indices, device, baselines
            )
            induced = apply_calibration(raw_induced, calibration, baselines)
            metrics.update(
                {
                    f"impute/induced/uncalibrated/{name}": value
                    for name, value in score_cells(raw_induced, baselines).metrics.items()
                }
            )
            metrics.update(_calibration_summary("impute/induced/calibration", calibration))
            if distributional:
                metrics.update(
                    {f"impute/induced/uncalibrated/{name}": value for name, value in distribution_scores(raw_induced, baselines).items()}
                )
        cells = pd.concat([cells, induced], ignore_index=True)
        scored_induced = score_cells(induced, baselines)
        metrics.update(
            {f"impute/induced/{name}": value for name, value in scored_induced.metrics.items()}
        )
        if distributional:
            metrics.update({f"impute/induced/{name}": value for name, value in distribution_scores(induced, baselines).items()})
        # The induced cells are the frame's own gaps, so the mask adds nothing here; one
        # code path for both populations all the same. The baselines are scored on the raw
        # cells: the same positions, and nothing of the model's guesses.
        induced_baselines = baseline_scorer.score(test_frame, raw_induced, baselines)
        metrics.update(
            {f"impute/induced/{name}": value for name, value in induced_baselines.metrics.items()}
        )
        baseline_per_column["induced"] = induced_baselines.per_column
        if classwise:
            metrics.update(
                _class_conditional_scores("impute/induced", metrics, raw_induced, test_classes, class_baselines, baselines)
            )
        if score_remask:
            # T36 (E75): the same gaps, filled by re-masking passes at the run's own checkpoint. A
            # diagnostic; under ADR 0027 its calibration is fitted on the validation gaps' passes.
            remasked = _remask_induced(
                model, dataset, test_frame, complete_sibling, fold.test_indices, device,
                hyperparameters.mask_probability, seed, fold_ordinal, "induced_remask",
            )
            cells = pd.concat([cells, remasked], ignore_index=True)
            metrics.update(
                {f"impute/induced/remask/{name}": value for name, value in score_cells(remasked, baselines).metrics.items()}
            )
            if calibrate:
                # The ledger's induced rows hold the calibrated guesses; the single pass the
                # passes are read against goes beside them, uncalibrated.
                cells = pd.concat([cells, raw_induced.assign(population="induced_uncalibrated")], ignore_index=True)
                remask_fit = fit_calibration(
                    _remask_induced(
                        model, dataset, validation_frame, complete_sibling, fold.validation_indices, device,
                        hyperparameters.mask_probability, seed, fold_ordinal, "induced_remask",
                    ),
                    baselines,
                )
                metrics.update(
                    {
                        f"impute/induced/remask_calibrated/{name}": value
                        for name, value in score_cells(apply_calibration(remasked, remask_fit, baselines), baselines).metrics.items()
                    }
                )
        if score_null_path:
            # The same gaps, left as the [NULL] the variant stores rather than swapped to
            # [MASK]. The head was never trained at a null position, so this measures
            # whether it transfers there. Diagnostic only; it never ranks a fold.
            through_null = _score_induced_missing(
                model, dataset, test_frame, complete_sibling, fold.test_indices, device, as_mask=False
            )
            cells = pd.concat([cells, through_null], ignore_index=True)
            metrics.update(
                {
                    f"impute/induced/null_token/{name}": value
                    for name, value in score_cells(through_null, baselines).metrics.items()
                }
            )
        if score_column_wise:
            # The same gaps asked one column at a time, that column's as [MASK] and every
            # other gap as the [NULL] the variant stores: the row shape the decode stage
            # trains on, where the headline shows every gap as [MASK] at once (task T02).
            # Diagnostic only; it never ranks a fold, and its baselines are the induced ones.
            column_wise = _score_induced_missing(
                model, dataset, test_frame, complete_sibling, fold.test_indices, device,
                column_wise=True,
            )
            cells = pd.concat([cells, column_wise], ignore_index=True)
            metrics.update(
                {
                    f"impute/induced/column_wise/{name}": value
                    for name, value in score_cells(column_wise, baselines).metrics.items()
                }
            )
        if gap_score is not None:
            metrics["decode/induced_checkpoint_epoch"] = gap_epoch
            metrics["decode/loss_checkpoint_epoch"] = best_epoch
        # Under the induced criterion the run's own checkpoint already is that epoch, so the
        # diagnostic family would repeat the headline; it is scored only under the loss.
        diagnose_gap_epoch = gap_state is not None and score_induced_checkpoint and not by_gaps
        if score_calibrated or diagnose_gap_epoch:
            # Diagnostics on the same trajectory (ticket imputation-token-shape/04): the test
            # split scored after calibrating on the validation rows' own gaps, and at the epoch
            # those gaps scored best. The run's own checkpoint is put back before anything else
            # reads the model.
            headline_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            # Under ADR 0027's calibration the headline already is this readout, so it is
            # scored only for an uncalibrated run.
            if score_calibrated and not calibrate:
                metrics.update(
                    _calibrated_scores(
                        "impute/induced/calibrated", model, dataset, validation_frame,
                        complete_sibling, fold.validation_indices, device, induced, baselines,
                    )
                )
            if diagnose_gap_epoch and gap_state is not None:
                model.load_state_dict(gap_state)
                model.eval()
                at_gap = _score_induced_missing(
                    model, dataset, test_frame, complete_sibling, fold.test_indices, device
                )
                metrics.update(
                    {
                        f"impute/induced/induced_checkpoint/{name}": value
                        for name, value in score_cells(at_gap, baselines).metrics.items()
                    }
                )
                masked_at_gap = _score_population(model, hidden_test, clean_test, "masked", raw_variant)
                metrics.update(
                    {
                        f"impute/masked/induced_checkpoint/{name}": value
                        for name, value in score_cells(masked_at_gap, baselines).metrics.items()
                    }
                )
                if score_calibrated:
                    metrics.update(
                        _calibrated_scores(
                            "impute/induced/induced_checkpoint_calibrated", model, dataset,
                            validation_frame, complete_sibling, fold.validation_indices, device,
                            at_gap, baselines,
                        )
                    )
            model.load_state_dict(headline_state)
            model.eval()

    if score_masked_calibration:
        # E47: the same calibration fitted on the fixed validation mask's cells at the run's own
        # checkpoint. They are observed cells, so a deployed model can fit it without a complete
        # table; applied to the test split's masked cells and, where there is a complete table,
        # to its raw induced output. A diagnostic: nothing else reads it.
        validation_masked = _score_population(model, hidden_validation, clean_validation, "masked")
        masked_fit = fit_calibration(validation_masked, baselines)
        metrics.update(
            {
                f"impute/masked/masked_calibrated/{name}": value
                for name, value in score_cells(apply_calibration(masked_test, masked_fit, baselines), baselines).metrics.items()
            }
        )
        if raw_induced is not None:
            metrics.update(
                {
                    f"impute/induced/masked_calibrated/{name}": value
                    for name, value in score_cells(apply_calibration(raw_induced, masked_fit, baselines), baselines).metrics.items()
                }
            )
        metrics.update(_calibration_summary("impute/induced/masked_calibrated", masked_fit))
        metrics["impute/induced/masked_calibrated/n_fit_cells"] = len(validation_masked)

    if mask_score is not None:
        metrics["decode/masked_checkpoint_epoch"] = mask_epoch
        metrics["decode/loss_checkpoint_epoch"] = best_epoch
    if score_checkpoints:
        # E43: the test split at the epoch each other criterion would keep, both populations,
        # without baselines (they never depend on the epoch). K's family is left to the older
        # diagnostic when it already scored it. The run's own checkpoint is put back after.
        diagnostic_states = {"loss": best_state, "induced": gap_state, "masked": mask_state}
        headline_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        for criterion, state in diagnostic_states.items():
            if criterion == kept_criterion or state is None:
                continue
            if criterion == "induced" and score_induced_checkpoint:
                continue
            model.load_state_dict(state)
            model.eval()
            if complete_sibling is not None:
                at_criterion = _score_induced_missing(
                    model, dataset, test_frame, complete_sibling, fold.test_indices, device
                )
                metrics.update(
                    {
                        f"impute/induced/{criterion}_checkpoint/{name}": value
                        for name, value in score_cells(at_criterion, baselines).metrics.items()
                    }
                )
                if score_remask:
                    remasked_at = _remask_induced(
                        model, dataset, test_frame, complete_sibling, fold.test_indices, device,
                        hyperparameters.mask_probability, seed, fold_ordinal, f"induced_remask_{criterion}_checkpoint",
                    )
                    cells = pd.concat([cells, remasked_at], ignore_index=True)
                    metrics.update(
                        {
                            f"impute/induced/{criterion}_checkpoint_remask/{name}": value
                            for name, value in score_cells(remasked_at, baselines).metrics.items()
                        }
                    )
            masked_at_criterion = _score_population(model, hidden_test, clean_test, "masked", raw_variant)
            metrics.update(
                {
                    f"impute/masked/{criterion}_checkpoint/{name}": value
                    for name, value in score_cells(masked_at_criterion, baselines).metrics.items()
                }
            )
        model.load_state_dict(headline_state)
        model.eval()

    # The search objective: the same masked-population score on the fixed validation
    # mask the checkpoint watched, so a search never ranks trials on the test split. Its
    # own family, logged and returned only when asked, so no ordinary or cross-validation
    # run ever carries a validation/ key and the cv/test summariser never sees one.
    validation_metrics: dict[str, float | int | str] = {}
    if score_search_objective:
        validation_cells = _score_population(
            model, hidden_validation, clean_validation, "masked"
        )
        validation_metrics = {
            f"validation/impute/masked/{name}": value
            for name, value in score_cells(validation_cells, baselines).metrics.items()
        }
        if distributional:
            validation_metrics.update(
                {f"validation/impute/masked/{name}": value for name, value in distribution_scores(validation_cells, baselines).items()}
            )
        if classwise:
            validation_metrics.update(
                _class_conditional_scores(
                    "validation/impute/masked", validation_metrics, validation_cells,
                    classes[fold.validation_indices], class_baselines, baselines,
                )
            )
        if complete_sibling is not None:
            # The validation rows' own gaps, scored against the complete table like the
            # induced test cells, for a search that ranks by the headline population
            # (ADR 0008). Scored for every trial whichever objective it ranks by: nothing
            # is drawn at random, and a study can then set both objectives side by side.
            validation_induced = _score_induced_missing(
                model, dataset, validation_frame, complete_sibling, fold.validation_indices, device
            )
            validation_metrics.update(
                {
                    f"validation/impute/induced/{name}": value
                    for name, value in score_cells(validation_induced, baselines).metrics.items()
                }
            )
            if distributional:
                validation_metrics.update(
                    {f"validation/impute/induced/{name}": value for name, value in distribution_scores(validation_induced, baselines).items()}
                )
            if classwise:
                validation_metrics.update(
                    _class_conditional_scores(
                        "validation/impute/induced", validation_metrics, validation_induced,
                        classes[fold.validation_indices], class_baselines, baselines,
                    )
                )
        tracker.log_metrics({name: float(value) for name, value in validation_metrics.items()})

    tracker.log_metrics({f"test/{name}": float(value) for name, value in metrics.items()})
    return DecodingOutcome(
        model=model,
        result=FoldResult(
            fold=fold_ordinal,
            dataset_name=dataset.frame.attrs.get("dataset_name", ""),
            metrics={**metrics, **validation_metrics},
        ),
        train_losses=train_losses,
        validation_losses=validation_losses,
        scored_cells=cells,
        baseline_per_column=baseline_per_column,
        gap_fills=_fill_gaps(model, features, fold, device) if export_gap_fills else None,
    )


def _class_conditional_scores(prefix: str, metrics, cells: pd.DataFrame, classes, class_baselines, baselines) -> dict[str, float]:
    """``<owner>/impute_score_classcond`` for the model scored under ``prefix`` and every baseline
    scored there, from the errors ``metrics`` already holds for them on ``cells``' positions. The
    class-conditional fill's two errors go beside them, so a reader can put any other method scored
    on the same cells on this scale."""
    if cells.empty:
        return {}
    n_numerical = int((cells["kind"] == NUMERICAL).sum())
    n_categorical = len(cells) - n_numerical
    naive = class_naive_errors(cells, classes, class_baselines, baselines)
    owners = [prefix, *sorted({key.rsplit("/", 1)[0] for key in metrics if key.startswith(f"{prefix}/baseline/")})]
    scores = {f"{prefix}/classcond_naive_rmse_num_z": naive[0]} if n_numerical else {}
    if n_categorical:
        scores[f"{prefix}/classcond_naive_error_cat"] = naive[1]
    for owner in owners:
        errors = {name: float(metrics[f"{owner}/{name}"]) for name in ("rmse_num_z", "acc_cat") if f"{owner}/{name}" in metrics}
        if len(errors) == bool(n_numerical) + bool(n_categorical):
            scores[f"{owner}/{CLASS_SCORE}"] = class_conditional_score(errors, n_numerical, n_categorical, *naive)
    return scores


# Rows asked in one pass by ``_fill_gaps``: the training split of a large table is several
# times a test split, the only thing the scoring ever asks at once.
_FILL_ROWS = 4096


def _context_rows(generator: np.random.Generator, rows: int, batch: np.ndarray, size: int) -> np.ndarray:
    """``ROW_ATTENTION axial_context``: min(size, rows - len(batch)) training rows drawn outside ``batch``."""
    pool = np.setdiff1d(np.arange(rows), batch, assume_unique=True)
    return generator.choice(pool, size=min(size, len(pool)), replace=False)


def _batch_context(view: EncodedTable, generator: np.random.Generator, batch: np.ndarray, size: int) -> EncodedTable:
    """The rows of ``view`` a training batch reads under ``axial_context``, never one of its own."""
    return view[torch.from_numpy(_context_rows(generator, len(view), batch, size)).to(view.cat_indices.device)]


def _fill_gaps(model, features: pd.DataFrame, fold: FoldSplit, device: torch.device) -> pd.DataFrame:
    """The kept checkpoint's fill for every gap of the table, whichever split its row is in.

    The gaps are shown as ``[MASK]``, as the induced scoring shows them. ``row`` is the row's
    position in the whole table, and ``imputed`` is in the scaled space the model works in, as
    in the cell ledger. There is no truth here and nothing is scored (``--export_gap_fills``). Under
    ``ROW_ATTENTION axial_context`` a training row may meet itself in the bank, where its gaps are blocked keys.
    """
    embedder = model.embedder
    cells: list[dict] = []
    for split, indices in (
        ("train", fold.train_indices),
        ("validation", fold.validation_indices),
        ("test", fold.test_indices),
    ):
        positions = np.asarray(indices, dtype=np.int64)
        for start in range(0, len(positions), _FILL_ROWS):
            rows = positions[start : start + _FILL_ROWS]
            frame = features.iloc[rows].reset_index(drop=True)
            if not bool(frame.isna().to_numpy().any()):
                continue
            hidden = embedder.encode(frame.mask(frame.isna(), "[MASK]"), device)
            with torch.no_grad():
                prediction = model.predict(hidden)
            mask = hidden.masked_positions
            for index, column in enumerate(embedder.categorical_columns):
                selected = mask[:, index]
                where = torch.nonzero(selected, as_tuple=False).squeeze(1).tolist()
                imputed = embedder.label_encoders[column].inverse_transform(
                    prediction.categorical_ids[index][selected].tolist()
                )
                confidence = prediction.categorical_confidence[index][selected].tolist()
                cells.extend(
                    {
                        "row": int(rows[at]), "split": split, "column": column, "kind": CATEGORICAL,
                        "imputed": str(value), "confidence": float(sure),
                    }
                    for at, value, sure in zip(where, imputed, confidence)
                )
            offset = len(embedder.categorical_columns)
            for index, column in enumerate(embedder.numerical_columns):
                selected = mask[:, offset + index]
                where = torch.nonzero(selected, as_tuple=False).squeeze(1).tolist()
                cells.extend(
                    {
                        "row": int(rows[at]), "split": split, "column": column, "kind": NUMERICAL,
                        "imputed": float(value), "confidence": float("nan"),
                    }
                    for at, value in zip(where, prediction.numerical_values[index][selected].tolist())
                )
    return pd.DataFrame(cells, columns=["row", "split", "column", "kind", "imputed", "confidence"])


def _score_induced_missing(
    model,
    dataset: PreparedDataset,
    frame: pd.DataFrame,
    complete_sibling: pd.DataFrame,
    rows,
    device: torch.device,
    as_mask: bool = True,
    column_wise: bool = False,
    prediction: DecodedCells | None = None,
) -> pd.DataFrame:
    """Score the cells the dataset is actually missing, against the complete sibling.

    These are the real imputation benchmark: a generator took them away, so their true
    value is known. By default they are shown to the model as ``[MASK]``, the token the
    decoder was trained to fill. With ``as_mask=False`` they keep the ``[NULL]`` the
    variant stores, which is the diagnostic path. With ``column_wise`` the gaps are asked
    one column at a time, that column's as ``[MASK]`` and every other gap as ``[NULL]``.
    ``rows`` are the positions of ``frame``'s rows in the whole table, so the sibling's
    truths line up with them. ``prediction``, when given, is scored in place of one pass over the
    gaps (T36's averaged passes).
    """
    hidden = frame.mask(frame.isna(), "[MASK]" if as_mask else "[NULL]")
    if column_wise:
        population = "induced_column_wise"
    else:
        population = "induced" if as_mask else "induced_null_token"

    truth = complete_sibling.iloc[rows].reset_index(drop=True)
    truth = in_variant_dtypes(
        truth[[column for column in frame.columns]].copy(),
        frame,
        dataset.categorical_columns,
    )
    # The sibling as it is stored, kept before the scaling below overwrites it: this is
    # the only place an induced cell's true value exists, the variant holding a gap.
    raw_truth = truth.copy()
    if dataset.scaler is not None and len(dataset.numerical_columns):
        # Into the same scaled space the variant lives in, using the variant's own scaler.
        truth[list(dataset.numerical_columns)] = dataset.scaler.transform(
            truth[list(dataset.numerical_columns)]
        )

    embedder = model.embedder
    encoded = embedder.encode(hidden, device)
    if not as_mask:
        # [NULL] cells are not [MASK] cells, so nothing would be selected for scoring.
        # Point the selection at the gaps explicitly, in the embedder's column order
        # (categorical, then numerical), not the file's: a table that interleaves the two
        # kinds would otherwise score cells that were never missing (critique D-1).
        order = list(embedder.categorical_columns) + list(embedder.numerical_columns)
        encoded = _select(encoded, torch.tensor(frame[order].isna().to_numpy(), device=device))
    # A category the variant never shows (the generator took its every occurrence) is
    # outside the embedder's vocabulary, so the head can never produce it and the encoder
    # cannot even index it. Such a cell is a miss by construction: its truth is encoded
    # as [NULL], which no prediction ever equals, and its recorded value is put back on
    # the scored cell so the artifact and the metrics see what was really there.
    encodable_truth, unseen = _within_vocabulary(_clean(truth), embedder)
    if column_wise:
        encoded_truth = embedder.encode(encodable_truth, device)
        shown = frame.mask(frame.isna(), "[NULL]")
        parts = []
        for column in [name for name in frame.columns if bool(frame[name].isna().any())]:
            asked = shown.copy()
            asked[column] = frame[column].mask(frame[column].isna(), "[MASK]")
            parts.append(
                _score_population(
                    model, embedder.encode(asked, device), encoded_truth, population, raw_truth
                )
            )
        scored = pd.concat(parts, ignore_index=True)
    else:
        scored = _score_population(
            model, encoded, embedder.encode(encodable_truth, device), population, raw_truth, prediction
        )
    for (row, column), value in unseen.items():
        hit = (scored["row"] == row) & (scored["column"] == column)
        scored.loc[hit, ["actual", "actual_original"]] = value
    return scored


# T36 (E75): how many re-masking passes fill each gap; fixed in imputation-protocol/28.
REMASK_PASSES = 20


def _remask_induced(
    model, dataset: PreparedDataset, frame: pd.DataFrame, complete_sibling: pd.DataFrame, rows,
    device: torch.device, p_base: float, seed: int, fold_ordinal: int, population: str,
) -> pd.DataFrame:
    """The frame's gaps filled from ``REMASK_PASSES`` passes, scored as ``_score_induced_missing``.

    Each pass shows the gaps as ``[MASK]`` and also hides a fresh draw of the row's observed cells,
    at the decode stage's own rate (``p_base`` times the row's observed share, as
    ``draw_dynamic_mask``; no cell is forced, since every scored row already holds a gap). A number
    is the mean of its passes and a category the most voted one, with the vote share as its
    ``confidence``. ``spread`` is the passes' standard deviation of a number, or one minus the vote
    share. The draws come from their own stream, seeded by the run's seed and the fold, so the
    global stream the later folds train on never moves.
    """
    embedder = model.embedder
    nulls = frame.isnull().to_numpy()
    rate = p_base * (1 - nulls.mean(axis=1, keepdims=True))
    masker = EpochMasker(embedder, frame, device)
    gaps = embedder.encode(frame.mask(frame.isna(), "[MASK]"), device).masked_positions
    generator = np.random.default_rng([seed, fold_ordinal])
    numbers, votes = [], []
    with torch.no_grad():
        for _ in range(REMASK_PASSES):
            hidden = (generator.random(nulls.shape) < rate) & ~nulls
            passed = model.predict(_select(embedder.gaps_as_mask(masker.apply(hidden)), gaps))
            numbers.append(passed.numerical_values.double().cpu())
            votes.append(passed.categorical_ids.cpu())
    values = torch.stack(numbers)  # (passes, numerical columns, rows)
    ids = torch.stack(votes)
    chosen = ids.mode(dim=0).values
    share = (ids == chosen).double().mean(dim=0)
    averaged = DecodedCells(
        categorical_ids=chosen.to(device),
        numerical_values=values.mean(dim=0).float().to(device),
        categorical_confidence=share.float().to(device),
    )
    cells = _score_induced_missing(model, dataset, frame, complete_sibling, rows, device, prediction=averaged)
    cells["population"] = population
    cells["spread"] = 1.0 - cells["confidence"]
    numerical = (cells["kind"] == NUMERICAL).to_numpy()
    position = {column: index for index, column in enumerate(embedder.numerical_columns)}
    spread = values.std(dim=0, unbiased=False).numpy()
    cells.loc[numerical, "spread"] = spread[
        cells.loc[numerical, "column"].map(position).to_numpy(dtype=np.int64),
        cells.loc[numerical, "row"].to_numpy(dtype=np.int64),
    ]
    return cells


def _within_vocabulary(frame: pd.DataFrame, embedder) -> tuple[pd.DataFrame, dict]:
    """The frame with every category the embedder never saw replaced by ``[NULL]``,
    and the (row, column) -> value map of what was replaced."""
    frame = frame.copy()
    unseen: dict[tuple[int, str], str] = {}
    for column in embedder.categorical_columns:
        known = set(embedder.label_encoders[column].classes_)
        values = as_category_strings(frame[column])
        outside = [row for row, value in enumerate(values) if value not in known]
        if not outside:
            continue
        for row in outside:
            unseen[(row, column)] = str(values[row])
        # ``get_loc`` returns a slice or a boolean mask when column labels repeat, and
        # ``iloc`` needs the positional int. Feature names are unique, so this always is
        # one; asserting states that rather than leaving ``iloc`` to fail obscurely if a
        # duplicated column ever reaches here.
        position = frame.columns.get_loc(column)
        assert isinstance(position, int)
        frame.iloc[outside, position] = "[NULL]"
        print(
            f"Warning: {len(outside)} induced cell(s) in '{column}' hold categories the "
            f"variant never shows ({sorted(set(values[row] for row in outside))}); scored "
            "as misses, since the decoder cannot produce them."
        )
    return frame, unseen


_SLICED_DIRECTIONS = 512


def _sliced_rows(numbers: torch.Tensor, categories: torch.Tensor, sizes, rows: torch.Tensor) -> torch.Tensor:
    """The rows ``sw_score`` compares, one vector each: the numbers as they are (feature-major in,
    scaled space) and each categorical column one-hot over its ``sizes`` ids plus one slot for an id
    outside them (a truth the variant never shows, a placeholder), divided by sqrt(2) so that a
    wrong category is as far as one scaled unit."""
    parts = [numbers[:, rows].T.double()]
    for index, size in enumerate(sizes):
        ids = categories[index, rows]
        ids = torch.where((ids >= 0) & (ids < size), ids + 1, torch.zeros_like(ids))
        parts.append(torch.nn.functional.one_hot(ids, size + 1).double() / math.sqrt(2.0))
    return torch.cat(parts, dim=1)


class _ValidationGapScore:
    """The validation rows' induced ``impute_score`` of the model's current weights, every epoch.

    Equal to ``score_cells`` on ``_score_induced_missing``'s cells for the same weights, which a
    test holds it to, without the per-call pandas work: the cells, their truths and the naive
    errors are fixed for the fold, so they are read once from one pass of the pandas path, and
    an epoch costs one forward pass and a few reductions.
    """

    def __init__(self, model, dataset, frame, complete_sibling, rows, baselines, device, metric: str = DEFAULT_DECODE_METRIC, classwise=None) -> None:
        cells = _score_induced_missing(model, dataset, frame, complete_sibling, rows, device)
        embedder = model.embedder
        self._hidden = embedder.encode(frame.mask(frame.isna(), "[MASK]"), device)
        numerical = cells[cells["kind"] == NUMERICAL]
        categorical = cells[cells["kind"] == CATEGORICAL]
        self._n_numerical, self._n_categorical = len(numerical), len(categorical)
        self._numerical = []
        for index, column in enumerate(embedder.numerical_columns):
            group = numerical[numerical["column"] == column]
            if len(group):
                self._numerical.append((
                    index,
                    torch.tensor(group["row"].to_numpy(dtype=np.int64), device=device),
                    torch.tensor(group["actual"].to_numpy(dtype=float), dtype=torch.float64, device=device),
                ))
        self._categorical = []
        for index, column in enumerate(embedder.categorical_columns):
            group = categorical[categorical["column"] == column]
            if len(group):
                classes = {str(name): position for position, name in enumerate(embedder.label_encoders[column].classes_)}
                # A category the variant never shows has no id; -1 matches no prediction, as the
                # pandas path scores it a miss.
                ids = [classes.get(str(value), -1) for value in group["actual"]]
                self._categorical.append((
                    index,
                    torch.tensor(group["row"].to_numpy(dtype=np.int64), device=device),
                    torch.tensor(ids, dtype=torch.long, device=device),
                ))
        self._naive_rmse = 0.0
        if self._n_numerical:
            naive = numerical["column"].map(baselines).to_numpy(dtype=float)
            self._naive_rmse = float(np.sqrt(np.mean((naive - numerical["actual"].to_numpy(dtype=float)) ** 2)))
        self._naive_error = 0.0
        if self._n_categorical:
            naive_labels = categorical["column"].map(baselines).to_numpy()
            self._naive_error = float(np.mean(naive_labels != categorical["actual"].to_numpy()))
        self._prepare_distribution(embedder, cells, baselines, metric)
        self._condition_on_class(cells, baselines, classwise)

    def _prepare_distribution(self, embedder, cells, baselines, metric: str) -> None:
        """What ``dist_score`` needs beside the cells, fixed for the fold: each numerical column's truths
        sorted (with equal counts the 1-D Wasserstein distance is the mean gap between sorted fills and
        sorted truths), each categorical column's truth frequencies over its ids, one more for a truth
        the variant never shows, and the naive fill's own distances."""
        self._metric = metric
        if metric == "sw_score":
            self._prepare_sliced(embedder, baselines)
        if metric != "dist_score":
            return
        self._sorted_truths = [torch.sort(truth).values for _, _, truth in self._numerical]
        self._truth_frequencies = []
        for index, rows, truth in self._categorical:
            size = len(embedder.label_encoders[embedder.categorical_columns[index]].classes_) + 1
            self._truth_frequencies.append(torch.bincount(truth + 1, minlength=size).double() / rows.numel())
        self._naive_wd, self._naive_tv = naive_distances(cells, baselines)

    def _prepare_sliced(self, embedder, baselines) -> None:
        """What ``sw_score`` needs, fixed for the fold (imputation-protocol/72): the rows holding a
        scored cell as they truly are, projected on fixed unit directions and sorted, and the
        mean/mode fill's own distance. The observed cells, and any gap that is not scored, are the
        same on both sides."""
        touched = [rows for _, rows, _ in (*self._numerical, *self._categorical)]
        if not touched:
            return
        n_rows = self._hidden.masked_positions.shape[0]
        self._sw_rows = torch.unique(torch.cat(touched))
        self._sw_sizes = [len(embedder.label_encoders[column].classes_) for column in embedder.categorical_columns]
        numbers = torch.nan_to_num(self._hidden.num_values.reshape(-1, n_rows).double())
        categories = self._hidden.cat_indices.reshape(-1, n_rows).clone()
        naive_numbers, naive_categories = numbers.clone(), categories.clone()
        for index, rows, truth in self._numerical:
            numbers[index, rows] = truth
            naive_numbers[index, rows] = float(baselines[embedder.numerical_columns[index]])
        for index, rows, truth in self._categorical:
            column = embedder.categorical_columns[index]
            classes = {str(name): position for position, name in enumerate(embedder.label_encoders[column].classes_)}
            categories[index, rows] = truth
            naive_categories[index, rows] = classes.get(str(baselines[column]), -1)
        width = numbers.shape[0] + sum(size + 1 for size in self._sw_sizes)
        drawn = np.random.default_rng(0).normal(size=(_SLICED_DIRECTIONS, width))
        self._sw_along = torch.tensor(drawn / np.linalg.norm(drawn, axis=1, keepdims=True), dtype=torch.float64, device=numbers.device).T
        self._sw_numbers, self._sw_categories = numbers, categories
        self._sw_truth = torch.sort(self._sliced_projection(numbers, categories), dim=0).values
        self._sw_naive = self._sliced_distance(naive_numbers, naive_categories)

    def _sliced_projection(self, numbers, categories) -> torch.Tensor:
        projected = _sliced_rows(numbers, categories, self._sw_sizes, self._sw_rows) @ self._sw_along
        # a NaN score never beats the best one, so the run would keep a wrong epoch in silence
        assert bool(torch.isfinite(projected).all()), "sw_score: a projected row is not finite"
        return projected

    def _sliced_distance(self, numbers, categories) -> float:
        return float((torch.sort(self._sliced_projection(numbers, categories), dim=0).values - self._sw_truth).abs().mean().item())

    def _sliced_score(self, prediction) -> float:
        numbers, categories = self._sw_numbers.clone(), self._sw_categories.clone()
        for index, rows, _ in self._numerical:
            numbers[index, rows] = prediction.numerical_values[index][rows].double()
        for index, rows, _ in self._categorical:
            categories[index, rows] = prediction.categorical_ids[index][rows]
        return _ratio(self._sliced_distance(numbers, categories), self._sw_naive)

    def _condition_on_class(self, cells, baselines, classwise) -> None:
        """``impute_score_classcond``: the same errors over the class-conditional fill's, so only the
        two naive errors move. ``classwise`` is the class of each row of the frame and the fold's
        class fills, or None for every other metric."""
        if classwise is not None and len(cells):
            classes, class_baselines = classwise
            self._naive_rmse, self._naive_error = class_naive_errors(cells, classes, class_baselines, baselines)

    def _distribution_score(self, prediction) -> float:
        total = self._n_numerical + self._n_categorical
        score = 0.0
        if self._n_numerical:
            distances = [
                float((torch.sort(prediction.numerical_values[index][rows].double()).values - truth).abs().mean().item())
                for (index, rows, _), truth in zip(self._numerical, self._sorted_truths)
            ]
            score += (self._n_numerical / total) * _ratio(float(np.mean(distances)), self._naive_wd)
        if self._n_categorical:
            variations = [
                0.5 * float(
                    (torch.bincount(prediction.categorical_ids[index][rows] + 1, minlength=len(frequencies)).double() / rows.numel() - frequencies)
                    .abs().sum().item()
                )
                for (index, rows, _), frequencies in zip(self._categorical, self._truth_frequencies)
            ]
            score += (self._n_categorical / total) * _ratio(float(np.mean(variations)), self._naive_tv)
        return score

    def score(self, model) -> float:
        with torch.no_grad():
            prediction = model.predict(self._hidden)
        total = self._n_numerical + self._n_categorical
        if not total:
            return 0.0
        if self._metric == "dist_score":
            return self._distribution_score(prediction)
        if self._metric == "sw_score":
            return self._sliced_score(prediction)
        score = 0.0
        if self._n_numerical:
            squared = sum(
                float(((prediction.numerical_values[index][rows].double() - truth) ** 2).sum().item())
                for index, rows, truth in self._numerical
            )
            rmse = float(np.sqrt(squared / self._n_numerical))
            score += (self._n_numerical / total) * _ratio(rmse, self._naive_rmse)
        if self._n_categorical:
            wrong = sum(
                int((prediction.categorical_ids[index][rows] != truth).sum().item())
                for index, rows, truth in self._categorical
            )
            score += (self._n_categorical / total) * _ratio(wrong / self._n_categorical, self._naive_error)
        return score


class _ValidationMaskScore(_ValidationGapScore):
    """The fixed validation mask's ``impute_score`` of the model's current weights, every epoch (E43).

    The cells the decode stage's validation loss is computed on, scored as ``score_cells`` scores
    ``_score_population``'s cells for the same weights, which a test holds it to. Their truths are
    observed values, so no complete table is needed. The cells, truths and naive errors are fixed
    for the fold and read once from one pass of the pandas path; an epoch costs one forward pass
    and a few reductions, scored as the gap score is.
    """

    def __init__(self, model, hidden, clean, baselines, metric: str = DEFAULT_DECODE_METRIC, classwise=None) -> None:
        cells = _score_population(model, hidden, clean, "masked")
        self._hidden = hidden
        embedder = model.embedder
        mask = hidden.masked_positions
        numerical = cells[cells["kind"] == NUMERICAL]
        categorical = cells[cells["kind"] == CATEGORICAL]
        self._n_numerical, self._n_categorical = len(numerical), len(categorical)
        self._categorical = []
        for index, _ in enumerate(embedder.categorical_columns):
            rows = torch.nonzero(mask[:, index], as_tuple=False).squeeze(1)
            if rows.numel():
                self._categorical.append((index, rows, clean.cat_indices[index][rows]))
        offset = len(embedder.categorical_columns)
        self._numerical = []
        for index, _ in enumerate(embedder.numerical_columns):
            rows = torch.nonzero(mask[:, offset + index], as_tuple=False).squeeze(1)
            if rows.numel():
                self._numerical.append((index, rows, clean.num_values[index][rows].double()))
        self._naive_rmse = 0.0
        if self._n_numerical:
            naive = numerical["column"].map(baselines).to_numpy(dtype=float)
            self._naive_rmse = float(np.sqrt(np.mean((naive - numerical["actual"].to_numpy(dtype=float)) ** 2)))
        self._naive_error = 0.0
        if self._n_categorical:
            naive_labels = categorical["column"].map(baselines).to_numpy()
            self._naive_error = float(np.mean(naive_labels != categorical["actual"].to_numpy()))
        self._prepare_distribution(embedder, cells, baselines, metric)
        self._condition_on_class(cells, baselines, classwise)


def _decode_parameters(model: TridentDecoder, hyperparameters: Hyperparameters):
    """What the decode stage's optimizer trains: every parameter at one rate, as every run before
    E50, or the embedder and transformer at ``decode_encoder_lr_scale`` times the heads' rate."""
    if hyperparameters.decode_encoder_lr_scale == 1.0:
        return model.parameters()
    encoder = [*model.embedder.parameters(), *model.transformer.parameters()]
    shared = {id(parameter) for parameter in encoder}
    return [
        {"params": [parameter for parameter in model.parameters() if id(parameter) not in shared]},
        {"params": encoder, "lr": hyperparameters.decode_learning_rate * hyperparameters.decode_encoder_lr_scale},
    ]


def _validation_calibration(
    model, dataset, validation_frame, complete_sibling, validation_rows, device, baselines
) -> Calibration:
    """The calibration fitted on the validation rows' own gaps, scored at the model's current weights."""
    validation_cells = _score_induced_missing(
        model, dataset, validation_frame, complete_sibling, validation_rows, device
    )
    return fit_calibration(validation_cells, baselines)


def _calibration_summary(prefix: str, calibration: Calibration) -> dict[str, float | int | str]:
    summary: dict[str, float | int | str] = {}
    if calibration.alpha:
        summary[f"{prefix}/mean_alpha"] = float(np.mean(list(calibration.alpha.values())))
    summary[f"{prefix}/n_thresholded_columns"] = sum(cut is not None for cut in calibration.threshold.values())
    return summary


def _calibrated_scores(
    prefix, model, dataset, validation_frame, complete_sibling, validation_rows, device, test_cells, baselines
) -> dict[str, float | int | str]:
    """The test cells scored after calibrating on the validation rows' own gaps at these weights."""
    calibration = _validation_calibration(
        model, dataset, validation_frame, complete_sibling, validation_rows, device, baselines
    )
    scores: dict[str, float | int | str] = {
        f"{prefix}/{name}": value
        for name, value in score_cells(apply_calibration(test_cells, calibration, baselines), baselines).metrics.items()
    }
    scores.update(_calibration_summary(prefix, calibration))
    return scores


def _as_is(encoded: EncodedTable) -> EncodedTable:
    return encoded


def _select(encoded, positions: torch.Tensor):
    """The same encoding, with these cells marked as the ones to reconstruct."""
    from dataclasses import replace

    return replace(encoded, masked_positions=positions)


def _already_missing(frame: pd.DataFrame) -> int:
    return int(frame.isna().to_numpy().sum())


def _score_population(
    model, hidden, truth, population: str, raw_truth=None, prediction: DecodedCells | None = None
) -> pd.DataFrame:
    """One row per cell the model was asked to fill, with the truth beside its guess."""
    embedder = model.embedder
    if prediction is None:
        with torch.no_grad():
            prediction = model.predict(hidden)
    mask = hidden.masked_positions
    rows: list[dict] = []

    for index, column in enumerate(embedder.categorical_columns):
        selected = mask[:, index]
        if not bool(selected.any()):
            continue
        where = torch.nonzero(selected, as_tuple=False).squeeze(1).tolist()
        encoder = embedder.label_encoders[column]
        actual = encoder.inverse_transform(truth.cat_indices[index][selected].tolist())
        imputed = encoder.inverse_transform(prediction.categorical_ids[index][selected].tolist())
        confidence = prediction.categorical_confidence[index][selected].tolist()
        rows.extend(
            {
                "row": row, "column": column, "kind": CATEGORICAL, "population": population,
                "actual": str(a), "imputed": str(p), "confidence": float(c),
                "actual_original": str(a),
            }
            for row, a, p, c in zip(where, actual, imputed, confidence)
        )

    offset = len(embedder.categorical_columns)
    for index, column in enumerate(embedder.numerical_columns):
        selected = mask[:, offset + index]
        if not bool(selected.any()):
            continue
        where = torch.nonzero(selected, as_tuple=False).squeeze(1).tolist()
        rows.extend(
            {
                "row": row, "column": column, "kind": NUMERICAL, "population": population,
                "actual": float(a), "imputed": float(p), "confidence": float("nan"),
                "actual_original": _exact(raw_truth, row, column),
            }
            for row, a, p in zip(
                where,
                truth.num_values[index][selected].tolist(),
                prediction.numerical_values[index][selected].tolist(),
            )
        )

    return pd.DataFrame(
        rows,
        columns=[
            "row", "column", "kind", "population",
            "actual", "imputed", "confidence", "actual_original",
        ],
    )


def _exact(raw_truth, row: int, column: str) -> float:
    """The number the frame holds before scaling; NaN when it was not kept.

    ``actual`` stays in the scaled float32 space the metrics compare in. This is the
    same cell as a person would read it, and it never reaches a metric.
    """
    if raw_truth is None or column not in raw_truth.columns:
        return float("nan")
    return float(raw_truth.at[row, column])


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame as the model should see it when nothing is being hidden on purpose."""
    return preprocess_table(frame.copy(), p_base=0.0, fine_tunning=True)
