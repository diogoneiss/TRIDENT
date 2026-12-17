"""Masked reconstruction pre-training stage."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.embedder import EncodedTable, EpochMasker, TabularEmbedder
from src.models import EmaTargetPretrainer, NormalizedEmbeddingPretrainer, TridentDecoder, TridentPretrainer
from src.transformer import TabularTransformerEncoder

from .schedulers import StageScheduler, batches_per_epoch, training_batch_size, training_rows
from .c15_inputs import blocked_position, has_indicator
from .types import FoldSplit, Hyperparameters, PreparedDataset, PretrainingOutcome, TrainingTracker


def _stage_model(
    embedder: TabularEmbedder,
    transformer: TabularTransformerEncoder,
    hyperparameters: Hyperparameters,
) -> nn.Module:
    """What the stage trains for its objective (ADR 0011). It hands over only the encoder.

    ``value`` trains fresh decoder heads on the hidden values with the decode stage's own
    loss; they are discarded with the stage, since the decode stage builds its own.
    """
    if hyperparameters.pretraining_objective == "value":
        return TridentDecoder(
            embedder,
            transformer,
            lambda_num=hyperparameters.lambda_num,
            batched_heads=hyperparameters.decoder_heads == "batched",
        )
    if hyperparameters.pretraining_objective == "embedding_normalized":
        return NormalizedEmbeddingPretrainer(embedder, transformer)
    if hyperparameters.pretraining_objective == "embedding_ema":
        return EmaTargetPretrainer(embedder, transformer)
    return TridentPretrainer(embedder, transformer)


def _as_is(encoded: EncodedTable) -> EncodedTable:
    return encoded


def train_pretrainer(
    dataset: PreparedDataset,
    fold: FoldSplit,
    hyperparameters: Hyperparameters,
    device: torch.device,
    tracker: TrainingTracker,
) -> PretrainingOutcome:
    """Train the masked reconstruction model using the legacy optimization loop."""
    feature_frame = dataset.frame.drop(columns=[dataset.label_column]).copy()
    train_frame = feature_frame.iloc[training_rows(fold.train_indices, hyperparameters.train_rows)].reset_index(drop=True)
    validation_frame = feature_frame.iloc[fold.validation_indices].reset_index(drop=True)

    # ``FOLD_PREPROCESSING fold``: the vocabulary is the fold's training rows' (all of them, as the
    # baselines see them, not a ``TRAIN_ROWS`` sample), and a category only other rows hold reads as [MASK].
    by_fold = hyperparameters.fold_preprocessing == "fold"
    embedder = TabularEmbedder(
        df=feature_frame.iloc[fold.train_indices] if by_fold else feature_frame,
        categorical_columns=dataset.categorical_columns,
        numerical_columns=dataset.numerical_columns,
        dimensao=hyperparameters.dimension,
        hidden_dim=hyperparameters.hidden_dimension,
        batched_lookup=hyperparameters.embedding_lookup == "batched",
        indicator_channel=has_indicator(hyperparameters.c15_arm),
        unseen_as_mask=by_fold,
        numerical_embedding=hyperparameters.numerical_embedding,
        ple_bins=hyperparameters.ple_bins,
    )
    transformer = TabularTransformerEncoder(
        d_model=embedder.dimensao,
        nhead=hyperparameters.heads,
        num_layers=hyperparameters.layers,
        dim_feedforward=hyperparameters.feedforward_dimension,
        dropout=hyperparameters.dropout,
        final_norm=hyperparameters.encoder_final_norm,
        activation=hyperparameters.activation,
        mode=hyperparameters.encoder_mode,
        decoder_layers=hyperparameters.mae_decoder_layers,
    )
    # C15's A5: the transformer object carries the block into fine-tuning, which reuses it.
    transformer.blocked_key = blocked_position(
        hyperparameters.c15_arm, list(dataset.categorical_columns), list(dataset.numerical_columns)
    )
    model = _stage_model(embedder, transformer, hyperparameters).to(device)

    def initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.xavier_uniform_(module.weight)

    model.apply(initialize_weights)
    # T13: the EMA teacher starts as the initialised student and is never in the optimiser's way.
    ema = model if isinstance(model, EmaTargetPretrainer) else None
    if ema is not None:
        ema.copy_teacher()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=hyperparameters.pretraining_learning_rate,
        weight_decay=hyperparameters.pretraining_weight_decay,
    )
    train_batch = training_batch_size(len(train_frame), hyperparameters.batch_size, hyperparameters.min_steps_per_epoch)
    scheduler = StageScheduler(
        optimizer,
        hyperparameters.lr_scheduler,
        epochs=hyperparameters.pretraining_epochs,
        batches_per_epoch=batches_per_epoch(len(train_frame), train_batch),
    )
    train_losses: list[float] = []
    validation_losses: list[float] = []

    print("\n=== Starting Pre-Training (new masks each epoch) ===")
    # The clean reconstruction targets never change, so they are encoded once per fold.
    original_train = embedder.encode(train_frame, device)
    original_validation = embedder.encode(validation_frame, device)
    # Fresh masks every epoch, drawn exactly as preprocess_table draws them but applied to
    # tensors encoded once per fold, so no epoch goes back through pandas.
    # ``MASK_RULE row`` reaches the training rows only; the validation mask keeps the dynamic rule.
    train_masker = EpochMasker(embedder, train_frame, device, row_rates=hyperparameters.row_mask_rates)
    validation_masker = EpochMasker(embedder, validation_frame, device)
    # What the model sees at a row's real gap (``PRETRAIN_GAP_TOKEN``): the [NULL] it stores,
    # or [MASK] as the decode stage shows it since ADR 0014. Applied to the corrupted inputs
    # only; the targets and the loss positions do not move, and nothing is drawn.
    shown = embedder.gaps_as_mask if hyperparameters.pretrain_gap_token == "mask" else _as_is
    if hyperparameters.pretrain_hole_token == "null":  # C1's arm T: holes tied to the gaps' [NULL]
        shown = embedder.holes_as_null
    if ema is not None:
        # T13: the teacher reads the clean row as the student reads its rows, a gap as [NULL]. The
        # raw encoding holds NaN at a numerical gap, which the transformer would spread to every
        # position; the other objectives read the target only at the masked cells and never meet it.
        original_train = train_masker.apply(np.zeros(train_frame.shape, dtype=bool))
        original_validation = validation_masker.apply(np.zeros(validation_frame.shape, dtype=bool))

    for epoch in tqdm(range(hyperparameters.pretraining_epochs), desc="Pre train epochs"):
        masked_train = shown(train_masker.draw(hyperparameters.mask_probability))
        masked_validation = shown(validation_masker.draw(hyperparameters.mask_probability))
        model.train()
        # Drawn on the CPU generator, then moved once so batch slicing stays on device.
        indices = torch.randperm(len(train_frame)).to(device)
        # Accumulated on device in float64, so the per-batch losses are summed in
        # the same order and precision as before without a synchronisation each step.
        train_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        train_steps = 0
        for start in range(0, len(train_frame), train_batch):
            batch_indices = indices[start : start + train_batch]
            optimizer.zero_grad()
            total_loss, _ = model(masked_train[batch_indices], original_train[batch_indices])
            total_loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update_teacher()
            scheduler.after_batch()
            train_loss_sum += total_loss.detach().double()
            train_steps += 1
        average_train_loss = (train_loss_sum / train_steps).item()
        train_losses.append(average_train_loss)

        model.eval()
        with torch.no_grad():
            validation_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            validation_steps = 0
            for start in range(0, len(validation_frame), hyperparameters.batch_size):
                batch = slice(start, start + hyperparameters.batch_size)
                total_loss, _ = model(masked_validation[batch], original_validation[batch])
                validation_loss_sum += total_loss.double()
                validation_steps += 1
            average_validation_loss = (validation_loss_sum / validation_steps).item()
            validation_losses.append(average_validation_loss)
        # Logged before the epoch-level schedules advance, so the value is the
        # rate this epoch actually trained at.
        tracker.log_metrics(
            {
                "pretrain/train_loss": float(average_train_loss),
                "pretrain/val_loss": float(average_validation_loss),
                "pretrain/learning_rate": scheduler.learning_rate,
            },
            step=epoch,
        )
        scheduler.after_epoch(average_validation_loss)

    return PretrainingOutcome(
        model=model,
        train_losses=train_losses,
        validation_losses=validation_losses,
    )
