"""Translation from legacy argparse namespaces to typed training requests."""

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any, Mapping

from .types import (
    CLASSIFICATION_SEARCH_OBJECTIVES,
    DEFAULT_BASELINE_CACHE_DIR,
    DECODE_CALIBRATIONS,
    DECODE_MASK_WEIGHTINGS,
    MASK_RULES,
    FOLD_PREPROCESSINGS,
    EMBEDDING_LOOKUPS,
    DECODE_CHECKPOINTS,
    DECODE_METRICS,
    DECODE_GAP_TOKENS,
    ENCODER_FINAL_NORMS,
    PRETRAIN_GAP_TOKENS,
    DECODER_HEADS,
    DEFAULT_TASK,
    LR_SCHEDULER_NAMES,
    PRETRAINING_OBJECTIVES,
    SEARCH_OBJECTIVE_POPULATIONS,
    SEARCH_SPACE_PROFILES,
    TASK_NAMES,
    DatasetSpec,
    Hyperparameters,
    RuntimeOptions,
    TrainingRequest,
    task_defaults,
)


# The command-line flags that override a configuration's values in ``load_hyperparameters``.
# A study builds each trial's namespace itself, so it copies these on, or a flag given to the
# study would silently not reach its trials.
CONFIGURATION_FLAGS: tuple[str, ...] = (
    "lr_scheduler", "decode_patience", "decoder_heads", "pretrain_objective", "decode_epochs",
    "decode_gap_token", "decode_checkpoint", "decode_metric", "pretrain_gap_token", "encoder_final_norm",
    "decode_calibration", "decode_freeze_epochs", "decode_encoder_lr_scale", "decode_mask_weighting",
    "embedding_lookup", "min_steps_per_epoch", "train_rows", "decode_sw_weight", "decode_huber_delta",
    "mask_rule", "mask_rate_min", "mask_rate_max",
    "fold_preprocessing",
)
# The row mask rule's three flags, applied together: their bounds are checked against each other.
MASK_RULE_FLAGS: tuple[str, ...] = ("mask_rule", "mask_rate_min", "mask_rate_max")


def load_hyperparameters(args: argparse.Namespace) -> tuple[Hyperparameters, str]:
    """The configuration a run trains with, and where it came from.

    The source is ``"override"`` (a programmatic mapping, as an Optuna trial passes),
    the repository-relative posix path of the file that was loaded, or ``"defaults"``.
    It is logged on every run as the ``config_source`` param so tuned and default runs
    can be told apart without a new tag (ADR 0005, decision 5).
    """
    hyperparameters, source = _load_base_hyperparameters(args)
    # ``--lr_scheduler`` wins over whatever the override mapping or JSON file said,
    # so one invocation can re-run any stored configuration under another schedule.
    lr_scheduler = getattr(args, "lr_scheduler", None)
    if lr_scheduler is not None:
        hyperparameters = dataclasses.replace(hyperparameters, lr_scheduler=lr_scheduler)
    # ``--decode_patience`` wins the same way.
    decode_patience = getattr(args, "decode_patience", None)
    if decode_patience is not None:
        hyperparameters = dataclasses.replace(hyperparameters, decode_patience=decode_patience)
    # ``--decoder_heads`` wins the same way.
    decoder_heads = getattr(args, "decoder_heads", None)
    if decoder_heads is not None:
        hyperparameters = dataclasses.replace(hyperparameters, decoder_heads=decoder_heads)
    # ``--pretrain_objective`` wins the same way (ADR 0011).
    pretraining_objective = getattr(args, "pretrain_objective", None)
    if pretraining_objective is not None:
        hyperparameters = dataclasses.replace(
            hyperparameters, pretraining_objective=pretraining_objective
        )
    # ``--decode_gap_token`` wins the same way (T02 step 2).
    decode_gap_token = getattr(args, "decode_gap_token", None)
    if decode_gap_token is not None:
        hyperparameters = dataclasses.replace(hyperparameters, decode_gap_token=decode_gap_token)
    # ``--encoder_final_norm`` wins the same way.
    encoder_final_norm = getattr(args, "encoder_final_norm", None)
    if encoder_final_norm is not None:
        hyperparameters = dataclasses.replace(hyperparameters, encoder_final_norm=encoder_final_norm)
    # ``--pretrain_gap_token`` wins the same way.
    pretrain_gap_token = getattr(args, "pretrain_gap_token", None)
    if pretrain_gap_token is not None:
        hyperparameters = dataclasses.replace(hyperparameters, pretrain_gap_token=pretrain_gap_token)
    # ``--decode_checkpoint`` wins the same way (ADR 0015).
    decode_checkpoint = getattr(args, "decode_checkpoint", None)
    if decode_checkpoint is not None:
        hyperparameters = dataclasses.replace(hyperparameters, decode_checkpoint=decode_checkpoint)
    # ``--decode_metric`` wins the same way (imputation-protocol/51).
    decode_metric = getattr(args, "decode_metric", None)
    if decode_metric is not None:
        hyperparameters = dataclasses.replace(hyperparameters, decode_metric=decode_metric)
    # ``--decode_calibration`` wins the same way (ADR 0027).
    decode_calibration = getattr(args, "decode_calibration", None)
    if decode_calibration is not None:
        hyperparameters = dataclasses.replace(hyperparameters, decode_calibration=decode_calibration)
    # ``--decode_freeze_epochs`` and ``--decode_encoder_lr_scale`` win the same way (E50), and so
    # do ``--decode_mask_weighting`` (E65), ``--decode_sw_weight`` (imputation-protocol/73) and ``--decode_huber_delta`` (99).
    for flag in ("decode_freeze_epochs", "decode_encoder_lr_scale", "embedding_lookup", "min_steps_per_epoch", "train_rows", "decode_sw_weight", "decode_huber_delta", "fold_preprocessing"):
        value = getattr(args, flag, None)
        if value is not None:
            hyperparameters = dataclasses.replace(hyperparameters, **{flag: value})
    # ``--mask_rule``, ``--mask_rate_min`` and ``--mask_rate_max`` win the same way, in one replace,
    # so ``--mask_rate_min 0.8 --mask_rate_max 0.9`` never meets the default maximum on the way, nor
    # ``--decode_mask_weighting propensity --mask_rule dynamic`` the default ``row``.
    mask_rule = {flag: getattr(args, flag) for flag in ("decode_mask_weighting", *MASK_RULE_FLAGS) if getattr(args, flag, None) is not None}
    if mask_rule:
        hyperparameters = dataclasses.replace(hyperparameters, **mask_rule)
    # ``--decode_epochs`` wins the same way (ADR 0013).
    decode_epochs = getattr(args, "decode_epochs", None)
    if decode_epochs is not None:
        hyperparameters = dataclasses.replace(hyperparameters, decode_epochs=decode_epochs)
    return hyperparameters, source


def _load_base_hyperparameters(args: argparse.Namespace) -> tuple[Hyperparameters, str]:
    task = getattr(args, "task", None) or DEFAULT_TASK
    # Beneath every source, so a key a source leaves out takes the task's value wherever the
    # run came from: a plain run, a promoted file, or an Optuna trial holding a knob (ADR 0013).
    defaults = task_defaults(task)
    override = getattr(args, "hyperparams_override", None)
    if override is not None:
        return Hyperparameters.from_mapping({**defaults, **override}), "override"

    dataset_name = getattr(args, "dataset_name")
    # The shared file names no task, so a promoted imputation configuration lives beside
    # it under a task-keyed name and is read first; the fallback keeps a variant with no
    # promoted configuration behaving as before. Classification never reads the
    # task-keyed file, so promoting an imputation result cannot retune it (ADR 0005).
    candidates = [hyperparameter_file(dataset_name, task)]
    if task != DEFAULT_TASK:
        candidates.append(hyperparameter_file(dataset_name, DEFAULT_TASK))
    for hyperparameters_path in candidates:
        if hyperparameters_path.exists():
            values = json.loads(hyperparameters_path.read_text())
            if isinstance(values, Mapping):
                return (
                    Hyperparameters.from_mapping({**defaults, **values}),
                    hyperparameters_path.as_posix(),
                )

    return Hyperparameters.from_mapping(defaults), "defaults"


def hyperparameter_file(dataset_name: str, task: str) -> Path:
    """Where a task's promoted configuration for a dataset variant lives.

    Classification keeps the shared ``<dataset>.json`` every run read before ADR 0005;
    any other task is keyed into the name, ``<dataset>.<task>.json``, beside it.
    """
    base_dataset_name = dataset_name.split("_", 1)[0]
    suffix = ".json" if task == DEFAULT_TASK else f".{task}.json"
    return Path("datasets/hiperparams") / base_dataset_name / f"{dataset_name}{suffix}"


def logged_hyperparameters(request: TrainingRequest) -> dict[str, object]:
    """The parameters this run actually used, under their config-file names."""
    return complete_configuration(request.hyperparameters, request.task)


def complete_configuration(values: Hyperparameters, task: str) -> dict[str, object]:
    """A task's full key set with resolved values, under the config-file names.

    Only the ones the task consumes: an imputation run has no classifier, so the
    fine-tuning rates and the label count would describe nothing, and a classification run
    has no decoder. A parameter recorded but never used misleads whoever reads the run
    later, which is exactly the complaint backlog item C3 makes about ``LABELS``. The
    same key set is what a promoted configuration file holds, so a promoted file names
    every value the task will train with, held ones included.
    """
    shared: dict[str, object] = {
        "DIM": values.dimension, "HIDDEN_DIM": values.hidden_dimension,
        "HEADS": values.heads, "LAYERS": values.layers,
        "DIM_FEED": values.feedforward_dimension, "DROPOUT": values.dropout,
        "EPOCHS_PRE": values.pretraining_epochs, "BATCH": values.batch_size,
        "LR_PRE": values.pretraining_learning_rate,
        "WEIGHT_DECAY_PRE": values.pretraining_weight_decay,
        "PROB_MASCARA": values.mask_probability,
        "LR_SCHEDULER": values.lr_scheduler,
    }
    if task == "imputation":
        return {
            **shared,
            "PRETRAIN_OBJECTIVE": values.pretraining_objective,
            "EPOCHS_DECODE": values.decode_epochs,
            "LR_DECODE": values.decode_learning_rate,
            "WEIGHT_DECAY_DECODE": values.decode_weight_decay,
            "LAMBDA_NUM": values.lambda_num,
            "EVAL_MASK_RATE": values.eval_mask_rate,
            "DECODE_PATIENCE": values.decode_patience,
            "DECODE_FREEZE_EPOCHS": values.decode_freeze_epochs,
            "DECODE_ENCODER_LR_SCALE": values.decode_encoder_lr_scale,
            "DECODE_SW_WEIGHT": values.decode_sw_weight,
            "DECODE_HUBER_DELTA": values.decode_huber_delta,
            "DECODE_MASK_WEIGHTING": values.decode_mask_weighting,
            "MASK_RULE": values.mask_rule,
            "MASK_RATE_MIN": values.mask_rate_min,
            "MASK_RATE_MAX": values.mask_rate_max,
            "FOLD_PREPROCESSING": values.fold_preprocessing,
            "EMBEDDING_LOOKUP": values.embedding_lookup,
            "MIN_STEPS_PER_EPOCH": values.min_steps_per_epoch,
            "TRAIN_ROWS": values.train_rows,
            "DECODER_HEADS": values.decoder_heads,
            "DECODE_GAP_TOKEN": values.decode_gap_token,
            "DECODE_CHECKPOINT": values.decode_checkpoint,
            "DECODE_METRIC": values.decode_metric,
            "DECODE_CALIBRATION": values.decode_calibration,
            "PRETRAIN_GAP_TOKEN": values.pretrain_gap_token,
            "ENCODER_FINAL_NORM": values.encoder_final_norm,
            "ACTIVATION": values.activation,
            "NUMERICAL_EMBEDDING": values.numerical_embedding,
            "PLE_BINS": values.ple_bins,
            "NUMERICAL_HEAD": values.numerical_head,
            "HL_BINS": values.hl_bins,
            "ENCODER_MODE": values.encoder_mode,
            "MAE_DECODER_LAYERS": values.mae_decoder_layers,
        }
    return {
        **shared,
        "EPOCH_FINE": values.finetuning_epochs,
        "LR_FINE": values.finetuning_learning_rate,
        "WEIGHT_DECAY_FINE": values.finetuning_weight_decay,
        "LABELS": values.labels,
    }


def resolve_training_request(args: argparse.Namespace) -> TrainingRequest:
    hyperparameters, config_source = load_hyperparameters(args)
    return TrainingRequest(
        dataset=DatasetSpec.from_name(args.dataset_name, getattr(args, "label_column", None)),
        hyperparameters=hyperparameters,
        runtime=RuntimeOptions(
            output_dir=Path(getattr(args, "output_dir", "results")),
            metrics_dir=Path(getattr(args, "metrics_dir", "metrics")),
            tracking_enabled=not getattr(args, "disable_mlflow", False),
            mirror_runs=not (
                getattr(args, "disable_mlflow", False) or getattr(args, "disable_mirror", False)
            ),
            # Programmatic only (set by opt.py), like ``hyperparams_override``.
            tracking_run_role=getattr(args, "mlflow_run_role", None) or "parent",
            tracking_tags=dict(getattr(args, "mlflow_tags", None) or {}),
            baseline_cache_dir=(
                None if getattr(args, "no_baseline_cache", False) else DEFAULT_BASELINE_CACHE_DIR
            ),
        ),
        seed=getattr(args, "seed", 42),
        cv_folds=getattr(args, "cv_folds", None),
        plot_losses=getattr(args, "plot_losses", False),
        save_model=getattr(args, "save_model", False),
        task=getattr(args, "task", None) or DEFAULT_TASK,
        score_null_path=getattr(args, "score_null_path", False),
        score_column_wise=getattr(args, "score_column_wise", False),
        score_induced_checkpoint=getattr(args, "score_induced_checkpoint", False),
        score_calibrated=getattr(args, "score_calibrated", False),
        score_masked_calibration=getattr(args, "score_masked_calibration", False),
        score_checkpoints=getattr(args, "score_checkpoints", False),
        score_remask=getattr(args, "score_remask", False),
        export_gap_fills=getattr(args, "export_gap_fills", False),
        export_test_probabilities=getattr(args, "export_test_probabilities", False),
        # Programmatic only (set by opt.py), like ``hyperparams_override``.
        score_search_objective=getattr(args, "score_search_objective", False),
        config_source=config_source,
    )


def validate_parsed_args(args: argparse.Namespace) -> argparse.Namespace:
    """Post-parse validation for mutually exclusive and dependent flags."""
    run_all = getattr(args, "all", False)
    dataset_name = getattr(args, "dataset_name", None)

    # Must specify exactly one of --all or --dataset_name.
    if not run_all and not dataset_name:
        raise SystemExit("error: one of --all or --dataset_name is required")

    # --limit and --nan_level only make sense with --all.
    if not run_all:
        if getattr(args, "limit", None) is not None:
            raise SystemExit("error: --limit can only be used with --all")
        if getattr(args, "nan_level", 0) != 0:
            raise SystemExit("error: --nan_level can only be used with --all")

    # The null-path diagnostic scores what a decoder reconstructs, and classification has
    # no decoder, so there would be nothing to score. Caught here rather than mid-run.
    if getattr(args, "score_null_path", False) and getattr(args, "task", DEFAULT_TASK) != "imputation":
        raise SystemExit("error: --score_null_path requires --task imputation")
    if getattr(args, "score_column_wise", False) and getattr(args, "task", DEFAULT_TASK) != "imputation":
        raise SystemExit("error: --score_column_wise requires --task imputation")
    for flag in ("score_induced_checkpoint", "score_calibrated", "score_masked_calibration", "score_checkpoints", "score_remask", "export_gap_fills"):
        if getattr(args, flag, False) and getattr(args, "task", DEFAULT_TASK) != "imputation":
            raise SystemExit(f"error: --{flag} requires --task imputation")
    if getattr(args, "export_test_probabilities", False) and getattr(args, "task", DEFAULT_TASK) != "classification":
        raise SystemExit("error: --export_test_probabilities requires --task classification")

    # One fold is not cross-validation: build_folds derives the validation ratio as
    # 0.1 / (1 - 1/cv_folds), which divides by zero at 1 (backlog B2). Omitting the flag
    # is the single-split mode, so the message points there rather than just refusing.
    cv_folds = getattr(args, "cv_folds", None)
    if cv_folds is not None and cv_folds < 2:
        raise SystemExit(
            "error: --cv_folds must be 2 or more; omit it to use the predefined split"
        )

    # --all is incompatible with --use_optuna.
    if run_all and getattr(args, "use_optuna", False):
        raise SystemExit("error: --all and --use_optuna are mutually exclusive")

    # The reduced profile holds the shared knobs and samples the decode stage; for
    # classification it would sample a space no one has asked to run (ADR 0005). Refused
    # here rather than mid-study, like --score_null_path.
    if (
        getattr(args, "search_space", None) == "reduced"
        and getattr(args, "task", DEFAULT_TASK) != "imputation"
    ):
        raise SystemExit("error: --search_space reduced requires --task imputation")

    # Only imputation has a decode stage to stop early.
    if (
        getattr(args, "decode_patience", None) is not None
        and getattr(args, "task", DEFAULT_TASK) != "imputation"
    ):
        raise SystemExit("error: --decode_patience requires --task imputation")
    for flag in ("decode_freeze_epochs", "decode_encoder_lr_scale", "decode_mask_weighting", "embedding_lookup", "min_steps_per_epoch", "train_rows", "decode_sw_weight", "decode_huber_delta", "fold_preprocessing", *MASK_RULE_FLAGS):
        if getattr(args, flag, None) is not None and getattr(args, "task", DEFAULT_TASK) != "imputation":
            raise SystemExit(f"error: --{flag} requires --task imputation")

    # Only imputation has a decode checkpoint to choose.
    if (
        getattr(args, "decode_checkpoint", None) is not None
        and getattr(args, "task", DEFAULT_TASK) != "imputation"
    ):
        raise SystemExit("error: --decode_checkpoint requires --task imputation")
    if getattr(args, "decode_metric", None) is not None and getattr(args, "task", DEFAULT_TASK) != "imputation":
        raise SystemExit("error: --decode_metric requires --task imputation")

    # Only imputation has an output to calibrate.
    if (
        getattr(args, "decode_calibration", None) is not None
        and getattr(args, "task", DEFAULT_TASK) != "imputation"
    ):
        raise SystemExit("error: --decode_calibration requires --task imputation")

    # Only imputation has a decode stage with gaps to show.
    if (
        getattr(args, "decode_gap_token", None) is not None
        and getattr(args, "task", DEFAULT_TASK) != "imputation"
    ):
        raise SystemExit("error: --decode_gap_token requires --task imputation")

    # Only imputation has a decode stage to size.
    if (
        getattr(args, "decode_epochs", None) is not None
        and getattr(args, "task", DEFAULT_TASK) != "imputation"
    ):
        raise SystemExit("error: --decode_epochs requires --task imputation")

    # Only imputation has validation populations to choose between; classification ranks
    # by macro F1 (ADR 0008). Refused here rather than mid-study.
    if (
        getattr(args, "search_objective", None) is not None
        and getattr(args, "task", DEFAULT_TASK) != "imputation"
    ):
        raise SystemExit("error: --search_objective requires --task imputation")
    # Classification's own choice between the test and the validation split (ADR 0029).
    if (
        getattr(args, "classification_search_objective", None) is not None
        and getattr(args, "task", DEFAULT_TASK) != DEFAULT_TASK
    ):
        raise SystemExit("error: --classification_search_objective requires --task classification")

    return args


def build_training_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TRIDENT: Training and evaluation of the model")

    # Dataset selection: --all and --dataset_name are mutually exclusive.
    dataset_group = parser.add_mutually_exclusive_group()
    dataset_group.add_argument("--dataset_name", type=str, default=None)
    dataset_group.add_argument(
        "--all",
        action="store_true",
        default=False,
        help="Run training on all available datasets.",
    )

    # Companion flags for --all mode.
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="When used with --all, run only the first N datasets (alphabetical).",
    )
    parser.add_argument(
        "--nan_level",
        type=int,
        default=0,
        choices=[0, 20, 40, 60, 80],
        help="When used with --all, select the missingness level (default: 0).",
    )

    parser.add_argument("--label_column", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--metrics_dir", type=str, default="metrics")
    parser.add_argument("--disable_mlflow", action="store_true")
    parser.add_argument(
        "--disable_mirror",
        action="store_true",
        help="Do not mirror the finished run into TRIDENT/mirror/<task> (ADR 0006).",
    )
    parser.add_argument(
        "--no_baseline_cache",
        action="store_true",
        help=(
            "Compute the baseline imputers' scores every time instead of reusing the ones "
            "cached under results/baseline_cache/ for the same fold and cells."
        ),
    )
    parser.add_argument("--plot_losses", action="store_true")
    parser.add_argument("--save_model", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv_folds", type=int, default=None)
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default=None,
        choices=LR_SCHEDULER_NAMES,
        help=(
            "Learning-rate schedule for both training stages. Overrides LR_SCHEDULER from the "
            "hyperparameter file. Default: cosine_legacy (the schedule of every run before ADR 0003) "
            "for classification, cosine for imputation (ADR 0013)."
        ),
    )
    parser.add_argument(
        "--decode_patience",
        type=int,
        default=None,
        help=(
            "Imputation only: stop the decode stage once its validation loss has not improved "
            "for this many epochs, keeping the best epoch. Overrides DECODE_PATIENCE from the "
            "hyperparameter file. Default: 0, every epoch trains."
        ),
    )
    parser.add_argument(
        "--decode_freeze_epochs",
        type=int,
        default=None,
        help=(
            "Imputation only: train only the decoder heads for this many decode epochs, the "
            "pre-trained embedder and transformer held fixed, then train everything (E50). "
            "Overrides DECODE_FREEZE_EPOCHS. Default: 0, every parameter trains from the start."
        ),
    )
    parser.add_argument(
        "--decode_encoder_lr_scale",
        type=float,
        default=None,
        help=(
            "Imputation only: the embedder's and transformer's learning rate in the decode stage "
            "as a fraction of the heads' (E50). Overrides DECODE_ENCODER_LR_SCALE. Default: 1.0, "
            "one learning rate for every parameter."
        ),
    )
    parser.add_argument(
        "--decode_sw_weight",
        type=float,
        default=None,
        help=(
            "Imputation only: the weight on a sliced Wasserstein term added to the decode stage's training loss, "
            "between the batch's rows holding a hidden cell as the model fills them (softmax probabilities for a "
            "category) and as they truly are, in sw_score's row layout (ticket imputation-protocol/73). The "
            "validation loss stays the reconstruction loss. Overrides DECODE_SW_WEIGHT. Default: 0.0, no term."
        ),
    )
    parser.add_argument(
        "--decode_huber_delta",
        type=float,
        default=None,
        help=(
            "Imputation only: above 0, the decode stage's numerical loss is twice the Huber loss at this delta, in the "
            "scaled units the model trains in: the squared error for a residual inside delta and linear beyond it. It "
            "is the loss on validation too, so the loss checkpoint, the plateau scheduler and patience read it; the "
            "logged mse stays the squared error (ticket imputation-protocol/99). Overrides DECODE_HUBER_DELTA. "
            "Default: 0.0, the squared error."
        ),
    )
    parser.add_argument(
        "--train_rows",
        type=int,
        default=None,
        help=(
            "Imputation only: the most training rows the pre-training and decode models see, a "
            "fixed-seed sample of each fold's training split (mimic/15). The baseline imputers, the "
            "naive fills and every validation and test row keep the whole fold, so the scores stay "
            "in an uncapped run's units. Overrides TRAIN_ROWS. Default: 0, every row, every run "
            "before it."
        ),
    )
    parser.add_argument(
        "--min_steps_per_epoch",
        type=int,
        default=None,
        help=(
            "Imputation only: the fewest optimizer steps a pre-training or decode epoch may take "
            "(T14). The training batch shrinks to floor(training rows / N) where BATCH would leave "
            "fewer; validation batches do not change. Overrides MIN_STEPS_PER_EPOCH. Default: 0, "
            "BATCH on every table, every run before it."
        ),
    )
    parser.add_argument(
        "--embedding_lookup",
        choices=EMBEDDING_LOOKUPS,
        default=None,
        help=(
            "Imputation only, for now: how the embedder reads its categorical tables (T06). "
            "'batched' reads them in one gather, faster on tables with many categorical "
            "columns, and differs from 'per_column' in the backward's rounding only. Overrides "
            "EMBEDDING_LOOKUP. Default: per_column, every run before it."
        ),
    )
    parser.add_argument(
        "--decode_mask_weighting",
        choices=DECODE_MASK_WEIGHTINGS,
        default=None,
        help=(
            "Imputation only: how the decode stage picks the training cells it hides each epoch "
            "(E65). 'propensity' weights them towards the rows where the training fold's own "
            "gaps fall, from a logistic model of each column's missingness on the others. "
            "Overrides DECODE_MASK_WEIGHTING. Default: uniform, every run before it."
        ),
    )
    parser.add_argument(
        "--mask_rule",
        choices=MASK_RULES,
        default=None,
        help=(
            "Imputation only: which cells the pre-training and decode stages hide in their training "
            "rows each epoch. 'row' draws each row's rate from U(MASK_RATE_MIN, MASK_RATE_MAX) and "
            "hides each observed cell at it (PROB_MASCARA ignored); validation and scored masks keep "
            "the dynamic rule. Not with --decode_mask_weighting propensity, which needs 'dynamic'. "
            "Overrides MASK_RULE. Default: row (ADR 0039, 2026-12-22); dynamic is every default before it."
        ),
    )
    parser.add_argument(
        "--mask_rate_min",
        type=float,
        default=None,
        help="Imputation only: the lowest per-row rate under --mask_rule row. Overrides MASK_RATE_MIN. Default: 0.15.",
    )
    parser.add_argument(
        "--mask_rate_max",
        type=float,
        default=None,
        help="Imputation only: the highest per-row rate under --mask_rule row (< 1). Overrides MASK_RATE_MAX. Default: 0.75.",
    )
    parser.add_argument(
        "--fold_preprocessing",
        choices=FOLD_PREPROCESSINGS,
        default=None,
        help=(
            "Imputation only: where the numerical scaler and the categorical vocabulary are fit. "
            "'fold' fits both on each fold's training rows, so no statistic of a validation or test "
            "row reaches the model; a category only those rows hold reads as [MASK]. Overrides "
            "FOLD_PREPROCESSING. Default: fold (ADR 0039, 2026-12-22); table is every default before it."
        ),
    )
    parser.add_argument(
        "--decode_epochs",
        type=int,
        default=None,
        help=(
            "Imputation only: how many epochs the decode stage trains. Overrides EPOCHS_DECODE "
            "from the hyperparameter file. Default: 750 since 2026-12-22 (ADR 0039), 450 from ADR 0013 "
            "to then, 150 before it."
        ),
    )
    parser.add_argument(
        "--encoder_final_norm",
        type=str,
        default=None,
        choices=ENCODER_FINAL_NORMS,
        help=(
            "How the encoder ends: 'none' (the default, every run before the choice) or 'layer', "
            "a LayerNorm after the last encoder layer, the usual closing of a pre-norm "
            "transformer. Both tasks. Overrides ENCODER_FINAL_NORM from the hyperparameter file."
        ),
    )
    parser.add_argument(
        "--pretrain_gap_token",
        type=str,
        default=None,
        choices=PRETRAIN_GAP_TOKENS,
        help=(
            "What the pre-training stage shows the model at a row's real gap: 'null' (the "
            "default, every run before the choice) shows the [NULL] token; 'mask' shows [MASK], "
            "as ADR 0014 does for the decode stage. A gap never enters the loss either way. "
            "Both tasks. Overrides PRETRAIN_GAP_TOKEN from the hyperparameter file."
        ),
    )
    parser.add_argument(
        "--decode_metric",
        type=str,
        default=None,
        choices=DECODE_METRICS,
        help=(
            "Imputation only: which score the decode stage's selections rank by, the epoch the "
            "'induced' and 'masked' checkpoints keep and the validation key a search ranks its "
            "trials by. 'impute_score' (the default, every run before the choice) is the "
            "cell-by-cell error ratio; 'dist_score' is the distributional score, the per-column "
            "Wasserstein distance and category total variation as a ratio to the mean/mode fill "
            "(imputation-protocol/51), and the run then logs it beside impute_score; "
            "'impute_score_classcond' is impute_score measured against the class-conditional "
            "mean/mode fill, the mean or mode among the training rows of the row's own class "
            "(imputation-protocol/70), logged beside impute_score for the model and its baselines; "
            "'sw_score' is the sliced Wasserstein distance between the validation rows as filled and as "
            "they truly are, over the mean/mode fill's (imputation-protocol/72): it ranks checkpoints "
            "only, is not logged, and a search cannot rank by it. Overrides "
            "DECODE_METRIC from the hyperparameter file."
        ),
    )
    parser.add_argument(
        "--decode_checkpoint",
        type=str,
        default=None,
        choices=DECODE_CHECKPOINTS,
        help=(
            "Imputation only: which decode epoch the run keeps. 'induced' (the default from ADR 0015 "
            "to 2026-12-22) keeps the epoch whose validation rows' own gaps score best against the "
            "complete table; 'loss' (the default, ADR 0039) keeps the epoch of the lowest loss on the "
            "fixed validation mask; 'masked' keeps the epoch whose fixed validation mask "
            "scores best by impute_score, which needs no complete table (E43). A variant without "
            "a complete table falls back from 'induced' to 'loss'. Overrides DECODE_CHECKPOINT "
            "from the hyperparameter file."
        ),
    )
    parser.add_argument(
        "--decode_calibration",
        type=str,
        default=None,
        choices=DECODE_CALIBRATIONS,
        help=(
            "Imputation only: whether the induced output is calibrated on the validation rows' "
            "own gaps at the kept checkpoint (numbers shrunk toward the training mean, unsure "
            "categories answered with the mode). 'auto' (the default from ADR 0027 to 2026-12-22) calibrates "
            "where the table misses at least 30%% of its feature cells; 'gaps' always does; "
            "'none' (the default, ADR 0039) never does. A variant without a complete table is "
            "never calibrated. The masked population is never calibrated. Overrides "
            "DECODE_CALIBRATION from the hyperparameter file."
        ),
    )
    parser.add_argument(
        "--decode_gap_token",
        type=str,
        default=None,
        choices=DECODE_GAP_TOKENS,
        help=(
            "Imputation only: what the decode stage shows the model at a row's real gap. 'mask' "
            "(the default since ADR 0014) shows [MASK], the token the induced scoring presents "
            "every gap as, so the stage trains on the row shape it is scored in; 'null' shows "
            "the [NULL] token, as every run before it. A gap never enters the loss either way. "
            "Overrides DECODE_GAP_TOKEN from the hyperparameter file."
        ),
    )
    parser.add_argument(
        "--decoder_heads",
        type=str,
        default=None,
        choices=DECODER_HEADS,
        help=(
            "How the decoder applies its per-column heads: 'batched' (the same arithmetic in a "
            "few operations, faster; the default since 2026-10-01, ADR 0012) or 'per_column' "
            "(one operation per column, which reproduces every earlier run to the last digit). "
            "Overrides DECODER_HEADS. Default: batched."
        ),
    )
    parser.add_argument(
        "--pretrain_objective",
        type=str,
        default=None,
        choices=PRETRAINING_OBJECTIVES,
        help=(
            "What pre-training reconstructs at a masked cell (ADR 0011). Overrides "
            "PRETRAIN_OBJECTIVE from the hyperparameter file. Default: embedding (the cell's "
            "clean embedding, as every run before ADR 0011) for classification, "
            "embedding_normalized for imputation (ADR 0013). embedding_ema (T13): the target is "
            "an EMA copy of the encoder's output on the clean row, layer-normalised."
        ),
    )
    parser.add_argument(
        "--task",
        type=str,
        default=DEFAULT_TASK,
        choices=TASK_NAMES,
        help=(
            "What to train. 'classification' predicts the label from the [CLS] token and is "
            "what every run did before ADR 0004. 'imputation' replaces the classifier with a "
            "decoder that reconstructs hidden cell values. Command line only: a per-dataset "
            "config choosing the task would make --all train different tasks per dataset."
        ),
    )
    parser.add_argument(
        "--score_null_path",
        action="store_true",
        help=(
            "Also score induced-missing cells with the model seeing [NULL] rather than "
            "[MASK], as a diagnostic. Requires --task imputation. Never ranks folds."
        ),
    )
    parser.add_argument(
        "--score_column_wise",
        action="store_true",
        help=(
            "Also score induced-missing cells one gap column at a time: that column's gaps "
            "as [MASK], every other gap as [NULL], the row shape the decode stage trains on. "
            "A diagnostic (task T02). Requires --task imputation. Never ranks folds."
        ),
    )
    parser.add_argument(
        "--score_induced_checkpoint",
        action="store_true",
        help=(
            "Also keep the decode epoch whose validation rows' own gaps score best (against the "
            "complete sibling) and score the test split there, as impute/*/induced_checkpoint/*. "
            "A diagnostic (ticket imputation-token-shape/04). Requires --task imputation."
        ),
    )
    parser.add_argument(
        "--score_calibrated",
        action="store_true",
        help=(
            "Also score the induced test cells after a calibration fitted on the validation "
            "rows' own gaps: numbers shrunk toward the training mean, low-confidence categories "
            "answered with the mode. As impute/induced/calibrated/*. A diagnostic (ticket "
            "imputation-token-shape/04). Requires --task imputation."
        ),
    )
    parser.add_argument(
        "--score_masked_calibration",
        action="store_true",
        help=(
            "Also score the test split after a calibration fitted on the fixed validation "
            "mask's cells at the run's own checkpoint: observed cells only, so it needs no "
            "complete table. As impute/induced/masked_calibrated/* and "
            "impute/masked/masked_calibrated/*. A diagnostic (E47). Requires --task imputation."
        ),
    )
    parser.add_argument(
        "--score_checkpoints",
        action="store_true",
        help=(
            "Also score the test split at the epoch every other decode checkpoint criterion "
            "would keep (loss, induced, masked), on the same trajectory, as "
            "impute/*/<criterion>_checkpoint/*. A diagnostic (E43). Requires --task imputation."
        ),
    )
    parser.add_argument(
        "--export_test_probabilities",
        action="store_true",
        help=(
            "Each fold also writes its kept model's test rows, labels and class probabilities "
            "(test_probabilities_fold_<k>.npz in the metrics directory), so a threshold-free metric "
            "such as PR AUC needs no retraining. Trains nothing differently. Requires --task classification."
        ),
    )
    parser.add_argument(
        "--export_gap_fills",
        action="store_true",
        help=(
            "Each fold also writes its kept checkpoint's fill for every gap of the table, "
            "training and validation rows included, and the fold's row partition "
            "(imputation_fold_<k>_gap_fills.csv and _partition.csv). For a table whose gaps "
            "have no truth (tickets/mimic/01). Scores nothing. Requires --task imputation."
        ),
    )
    parser.add_argument(
        "--score_remask",
        action="store_true",
        help=(
            "The opt-in uncertainty output (ADR 0030): fill the induced test cells from 20 passes "
            "that each also hide a fresh draw of the row's observed cells, and write each cell's "
            "spread to the ledger. A numerical cell's spread ranks its likely error (up to 60%% "
            "missing); it is not an interval. The fill stays the run's headline; the averaged "
            "fills, impute/induced/remask/* (remask_calibrated/* under ADR 0027, "
            "<criterion>_checkpoint_remask/* with --score_checkpoints), are diagnostics. Requires "
            "--task imputation."
        ),
    )
    parser.add_argument("--use_optuna", action="store_true")
    parser.add_argument("--n_trials", type=int, default=50)
    parser.add_argument("--retrain_best", action="store_true")
    parser.add_argument(
        "--promote_best",
        action="store_true",
        help=(
            "After an Optuna study, publish the winning configuration where the task's "
            "runs read it: datasets/hiperparams/<base>/<dataset>.json for classification, "
            "<dataset>.imputation.json for imputation (ADR 0005). Without it a study "
            "writes only inside its own results directory. Independent of --retrain_best."
        ),
    )
    parser.add_argument(
        "--search_space",
        type=str,
        default=None,
        choices=SEARCH_SPACE_PROFILES,
        help=(
            "Which hyperparameters an Optuna study samples (ADR 0005). 'full' samples every "
            "knob the task uses; 'reduced' samples only the decode-stage knobs, the mask "
            "rate and dropout, holding the rest at the task default. Unspecified resolves "
            "to 'reduced' for --task imputation and 'full' for classification; 'reduced' is "
            "defined only for the imputation task."
        ),
    )
    parser.add_argument(
        "--search_objective",
        type=str,
        default=None,
        choices=SEARCH_OBJECTIVE_POPULATIONS,
        help=(
            "Which validation population an imputation study ranks its trials by (ADR 0008): "
            "'masked', the cells hidden on the validation split, which every study before "
            "ADR 0008 used; or 'induced', the validation rows' own gaps scored against the "
            "complete _00nan sibling, the population the headline test score is on. "
            "Unspecified means 'masked'. 'induced' needs a variant with gaps."
        ),
    )
    parser.add_argument(
        "--classification_search_objective",
        type=str,
        default=None,
        choices=CLASSIFICATION_SEARCH_OBJECTIVES,
        help=(
            "What a classification study ranks its trials by (ADR 0029): 'test', the test "
            "macro F1 upstream ranks on, or 'validation', the validation macro F1 at each "
            "fold's kept epoch (val_f1_macro), so the test split never chooses. Unspecified "
            "means 'test'. Requires --task classification."
        ),
    )
    return parser
