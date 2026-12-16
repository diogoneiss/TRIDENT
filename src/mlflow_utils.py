"""
src/mlflow_utils.py
-------------------
Centralised MLflow utilities for TRIDENT.

Responsibilities:
  - Configure the tracking URI (SQLite by default, overridable via the
    MLFLOW_TRACKING_URI environment variable).
  - Get-or-create an MLflow experiment named after the dataset.
  - Build flat param / tag dictionaries ready for mlflow.log_params / set_tags.

Usage example (in train.py):
    from src.mlflow_utils import setup_mlflow, get_or_create_experiment, build_run_tags

    setup_mlflow()                                   # call once at startup
    exp_id = get_or_create_experiment(dataset_name)  # one experiment per dataset
    with mlflow.start_run(experiment_id=exp_id, run_name="...", tags=build_run_tags(...)):
        mlflow.log_params(hyperparameters)
        ...
"""

import os
import re
import mlflow
from mlflow.exceptions import MlflowException

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"

# Top-level experiment prefix so all TRIDENT experiments are grouped together
EXPERIMENT_PREFIX = "TRIDENT"
# Where the mirror experiments live (ADR 0006): one per task, ``TRIDENT/mirror/<task>``,
# holding a mirror run of every run in every experiment family.
MIRROR_EXPERIMENT_PREFIX = f"{EXPERIMENT_PREFIX}/mirror"

# Tag recording which learning-rate schedule a run trained with (ADR 0003).
# Runs created before the tag existed are backfilled by
# ``scripts/backfill_lr_scheduler_tag.py`` and additionally carry
# ``LR_SCHEDULER_BACKFILLED_TAG`` so provenance stays visible.
LR_SCHEDULER_TAG = "lr_scheduler"
LR_SCHEDULER_BACKFILLED_TAG = "lr_scheduler_backfilled"

# Which task a run trained (ADR 0004), and whether a hyper-parameter search produced it.
# Both are dense: every run kind carries a real value, so either can be filtered on
# without a gap swallowing runs. Runs recorded before the task existed are backfilled as
# "classification" and marked with TASK_BACKFILLED_TAG; is_optuna needs no such marker,
# because the store itself proves the value.
TASK_TAG = "task"
TASK_BACKFILLED_TAG = "task_backfilled"
IS_OPTUNA_TAG = "is_optuna"

# The machine a run trained on (ADR 0034): "windows" on Windows, the hostname elsewhere.
# Runs recorded before it are backfilled from gpu_name by ``scripts/backfill_host_tag.py``
# and marked with HOST_BACKFILLED_TAG.
HOST_TAG = "host"
HOST_BACKFILLED_TAG = "host_backfilled"
# Which search-space profile a study sampled (ADR 0005). Sparse: only Optuna runs carry
# it, and the dense is_optuna tag already gates any filter on it, so no backfill.
SEARCH_SPACE_TAG = "search_space"
# The metric an Optuna study and its trials were ranked by (ADR 0008), as the key the
# study read: `validation/impute/masked/impute_score`, `.../induced/...`, or `f1_macro`.
# Dense on every Optuna run; runs recorded before it existed are stamped with their
# task's default by `scripts/backfill_search_objective_tag.py` and marked with
# SEARCH_OBJECTIVE_BACKFILLED_TAG.
SEARCH_OBJECTIVE_TAG = "search_objective"
SEARCH_OBJECTIVE_BACKFILLED_TAG = "search_objective_backfilled"
# What pre-training regressed a masked cell onto (ADR 0011): ``embedding``, ``value`` or
# ``embedding_normalized``. On every parent run; runs recorded before it existed are
# stamped ``embedding`` by ``scripts/backfill_pretrain_objective_tag.py`` and marked with
# PRETRAIN_OBJECTIVE_BACKFILLED_TAG.
PRETRAIN_OBJECTIVE_TAG = "pretrain_objective"
PRETRAIN_OBJECTIVE_BACKFILLED_TAG = "pretrain_objective_backfilled"
# Whether an imputation run could reuse cached baseline-imputer scores ("on") or computed
# them all ("off"). Provenance only: a hit is the computation, so no comparison reads it and
# runs recorded before it are not backfilled.
BASELINE_CACHE_TAG = "baseline_cache"
# The decode stage's early-stopping patience on an imputation run, "0" when it trains every
# epoch. On every imputation parent and trial; runs recorded before it are stamped "0" by
# ``scripts/backfill_decode_patience_tag.py`` and marked DECODE_PATIENCE_BACKFILLED_TAG.
DECODE_PATIENCE_TAG = "decode_patience"
DECODE_PATIENCE_BACKFILLED_TAG = "decode_patience_backfilled"
# The decode stage's levers against washing out the pre-trained encoder (E50): the epochs that
# train the heads only, and the encoder's learning-rate scale. On every imputation parent and
# trial; runs recorded before them are stamped "0" and "1.0" by
# ``scripts/backfill_decode_encoder_tags.py`` and marked DECODE_ENCODER_BACKFILLED_TAG.
DECODE_FREEZE_EPOCHS_TAG = "decode_freeze_epochs"
DECODE_ENCODER_LR_SCALE_TAG = "decode_encoder_lr_scale"
DECODE_ENCODER_BACKFILLED_TAG = "decode_encoder_backfilled"
# The weight on the decode loss's sliced Wasserstein term (imputation-protocol/73), "0.0" when it is off. On every
# imputation parent and trial; runs recorded before it are stamped "0.0" by
# ``scripts/backfill_decode_sw_weight_tag.py`` and marked DECODE_SW_WEIGHT_BACKFILLED_TAG.
DECODE_SW_WEIGHT_TAG = "decode_sw_weight"
DECODE_SW_WEIGHT_BACKFILLED_TAG = "decode_sw_weight_backfilled"
# The delta of the decode stage's Huber numerical loss (imputation-protocol/99), "0.0" for the squared error. On every
# imputation parent and trial; runs recorded before it are stamped "0.0" by
# ``scripts/backfill_decode_huber_delta_tag.py`` and marked DECODE_HUBER_DELTA_BACKFILLED_TAG.
DECODE_HUBER_DELTA_TAG = "decode_huber_delta"
DECODE_HUBER_DELTA_BACKFILLED_TAG = "decode_huber_delta_backfilled"
# How the decode stage picked the training cells it hid (E65): "uniform" or "propensity". On every
# imputation parent and trial; runs recorded before it are stamped "uniform" by a backfill and
# marked DECODE_MASK_WEIGHTING_BACKFILLED_TAG.
DECODE_MASK_WEIGHTING_TAG = "decode_mask_weighting"
DECODE_MASK_WEIGHTING_BACKFILLED_TAG = "decode_mask_weighting_backfilled"
# How the training masks were drawn (``--mask_rule``): "dynamic" or "row". On every imputation parent
# and trial since the flag; a run without it is "dynamic". Exploration only, no backfill.
MASK_RULE_TAG = "mask_rule"
# How the embedder read its categorical tables (T06): "per_column" or "batched". On every
# imputation parent and trial; runs recorded before it are stamped "per_column" by a backfill and
# marked EMBEDDING_LOOKUP_BACKFILLED_TAG.
# Where an imputation run fit its scaler and categorical vocabulary: "table" or "fold" (exploration,
# the C1 leak). On every imputation parent and trial; a run recorded before it is "table".
FOLD_PREPROCESSING_TAG = "fold_preprocessing"
EMBEDDING_LOOKUP_TAG = "embedding_lookup"
EMBEDDING_LOOKUP_BACKFILLED_TAG = "embedding_lookup_backfilled"
MIN_STEPS_PER_EPOCH_TAG = "min_steps_per_epoch"
# The cap on the rows an imputation run's models trained on (``--train_rows``, mimic/15); "0" is
# every row, and so is a run recorded before the tag.
TRAIN_ROWS_TAG = "train_rows"
# How an imputation run's decoder applied its heads, "batched" (the default since ADR 0012) or
# "per_column". On every
# imputation parent and trial; runs recorded before it are stamped "per_column" by
# ``scripts/backfill_decoder_heads_tag.py`` and marked DECODER_HEADS_BACKFILLED_TAG.
DECODER_HEADS_TAG = "decoder_heads"
DECODER_HEADS_BACKFILLED_TAG = "decoder_heads_backfilled"
# What an imputation run's decode stage showed at a real gap, "null" (the default) or "mask"
# (T02 step 2). On every imputation parent and trial; runs recorded before it are stamped
# "null" by ``scripts/backfill_decode_gap_token_tag.py`` and marked
# DECODE_GAP_TOKEN_BACKFILLED_TAG.
DECODE_GAP_TOKEN_TAG = "decode_gap_token"
DECODE_GAP_TOKEN_BACKFILLED_TAG = "decode_gap_token_backfilled"
# Which decode epoch an imputation run kept, "induced" (the default since ADR 0015) or "loss";
# the value the run actually used, so a variant without a complete table records "loss". On
# every imputation parent and trial; runs recorded before it are stamped "loss" by
# ``scripts/backfill_decode_checkpoint_tag.py`` and marked DECODE_CHECKPOINT_BACKFILLED_TAG.
DECODE_CHECKPOINT_TAG = "decode_checkpoint"
DECODE_CHECKPOINT_BACKFILLED_TAG = "decode_checkpoint_backfilled"
# Which score an imputation run's decode selections ranked by, "impute_score" (the default) or
# "dist_score" (imputation-protocol/51). On every imputation parent and trial; runs recorded before
# it are stamped "impute_score" by ``scripts/backfill_decode_metric_tag.py`` and marked
# DECODE_METRIC_BACKFILLED_TAG.
DECODE_METRIC_TAG = "decode_metric"
DECODE_METRIC_BACKFILLED_TAG = "decode_metric_backfilled"
# Whether an imputation run's induced output was calibrated on the validation rows' own gaps,
# "gaps" or "none" (ADR 0027): the value the run actually used, so ``auto`` is recorded as what it
# resolved to, and a variant without a complete table records "none". On every imputation parent
# and trial; runs recorded before it are stamped "none" by
# ``scripts/backfill_decode_calibration_tag.py`` and marked DECODE_CALIBRATION_BACKFILLED_TAG.
DECODE_CALIBRATION_TAG = "decode_calibration"
DECODE_CALIBRATION_BACKFILLED_TAG = "decode_calibration_backfilled"
# The share of its feature cells the variant misses, measured by the run that resolved ``auto``.
MEASURED_MISSING_RATE_TAG = "measured_missing_rate"
# What a run's pre-training stage showed at a real gap, "null" (the default) or "mask". On
# every parent and trial of either task; runs recorded before it are stamped "null" by
# ``scripts/backfill_pretrain_gap_token_tag.py`` and marked PRETRAIN_GAP_TOKEN_BACKFILLED_TAG.
PRETRAIN_GAP_TOKEN_TAG = "pretrain_gap_token"
PRETRAIN_GAP_TOKEN_BACKFILLED_TAG = "pretrain_gap_token_backfilled"
# How a run's encoder ends, "none" (the default) or "layer" (a final LayerNorm). On every parent
# and trial of either task; runs recorded before it are stamped "none" by
# ``scripts/backfill_encoder_final_norm_tag.py`` and marked ENCODER_FINAL_NORM_BACKFILLED_TAG.
ENCODER_FINAL_NORM_TAG = "encoder_final_norm"
ENCODER_FINAL_NORM_BACKFILLED_TAG = "encoder_final_norm_backfilled"
# The share of the training labels fine-tuning saw, and whether the validation split was drawn the
# same way: "1.0" and "off" unless the label-scarce regime is on (ADR 0038). On every classification
# parent and trial; runs recorded before them are stamped "1.0" and "off" by
# ``scripts/backfill_finetune_label_tags.py`` and marked FINETUNE_LABEL_BACKFILLED_TAG.
FINETUNE_LABEL_FRACTION_TAG = "finetune_label_fraction"
FINETUNE_SCARCE_VALIDATION_TAG = "finetune_scarce_validation"
FINETUNE_LABEL_BACKFILLED_TAG = "finetune_label_backfilled"
# Whether a run is a mirror run (ADR 0006). Dense: "true" on every mirror run, "false" on
# every other run, because a mirror copies ``run_role`` verbatim and a cross-experiment
# query could not tell the copy from its source otherwise. Backfilled as "false" onto
# runs recorded before the tag existed by ``scripts/mirror_runs.py``.
IS_MIRROR_TAG = "is_mirror"
# The run a mirror run copies; its unique key inside the mirror experiment.
SOURCE_RUN_ID_TAG = "source_run_id"
# Marks a run some of whose baseline-imputer metrics (ADR 0007) were written after it
# finished, by ``scripts/backfill_baseline_imputers.py``, rather than by the run itself.
# Sparse: only runs the backfill wrote to carry it.
BASELINES_BACKFILLED_TAG = "baselines_backfilled"
# Marks a run whose gap to its best baseline (ADR 0007, decision 9) was written after it
# finished, by the same script. Its own marker, because two runs whose baselines were
# logged live got the gap backfilled all the same. Sparse, like the tag above.
BEST_BASELINE_GAP_BACKFILLED_TAG = "best_baseline_gap_backfilled"
# Marks a run whose missForest baselines (ADR 0016) were written after it finished, by
# the since-replaced ``scripts/backfill_missforest_baselines.py``, which also rewrote its
# best baseline and the gap to it wherever a missForest became the best (undone by ADR
# 0017's backfill). Sparse, like the tags above.
MISSFOREST_BACKFILLED_TAG = "missforest_backfilled"
# Marks a run brought to ADR 0017 after it finished by ``scripts/backfill_lgbm_baseline.py``:
# ``lgbm`` and the gap to missForest written, the best baseline chosen again without
# missForest. Sparse, like the tags above.
LGBM_BACKFILLED_TAG = "lgbm_backfilled"
# ADR 0021: the strong tier (the linear arms, ``baseline/best_strong`` and its gap), written onto
# runs recorded before it by ``scripts/backfill_strong_tier.py``.
STRONG_TIER_BACKFILLED_TAG = "strong_tier_backfilled"


def parse_missingness_percent(dataset_name: str) -> str:
    """Return the normalized percentage encoded by a ``_<n>nan`` suffix."""
    match = re.search(r"_(\d+)nan$", dataset_name)
    return str(int(match.group(1))) if match is not None else "unknown"


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def setup_mlflow(tracking_uri: str | None = None) -> str:
    """
    Configure the MLflow tracking URI.

    Priority order:
        1. ``tracking_uri`` argument (explicit).
        2. ``MLFLOW_TRACKING_URI`` environment variable.
        3. ``sqlite:///mlflow.db`` at the current working directory.

    Returns the URI that was set.
    """
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    mlflow.set_tracking_uri(uri)

    return uri


# ---------------------------------------------------------------------------
# Experiment management
# ---------------------------------------------------------------------------

def get_or_create_experiment(dataset_name: str) -> str:
    """
    Return the experiment_id for the given dataset, creating it if absent.

    Experiment name format: ``TRIDENT/<dataset_name>``
    (e.g. ``TRIDENT/vehicle``, ``TRIDENT/breast_cancer``).

    Parameters
    ----------
    dataset_name:
        The full dataset variant name (e.g. ``vehicle_20nan``).
        The *base* name (everything before the first ``_``) is used as the
        experiment sub-folder so that all NaN-percentage variants of the same
        dataset land in the same experiment.

    Returns
    -------
    str
        The MLflow experiment ID.
    """
    base_name = dataset_name.split("_")[0]
    experiment_name = f"{EXPERIMENT_PREFIX}/{base_name}"

    return _experiment_id(experiment_name)


def _experiment_id(experiment_name: str) -> str:
    """The id of the experiment of this name, created if absent."""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        try:
            return str(mlflow.create_experiment(experiment_name))
        except MlflowException:
            # Two runs starting in the same second both find no experiment; the second create is refused.
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                raise
    return str(experiment.experiment_id)


def mirror_experiment_name(task: str) -> str:
    """The mirror experiment for a task, e.g. ``TRIDENT/mirror/imputation``."""
    return f"{MIRROR_EXPERIMENT_PREFIX}/{task}"


def is_mirror_experiment(experiment_name: str) -> bool:
    """Whether an experiment holds mirror runs, so it is never mirrored itself."""
    return experiment_name.startswith(f"{MIRROR_EXPERIMENT_PREFIX}/")


def get_or_create_mirror_experiment(task: str) -> str:
    """Return the experiment_id of the task's mirror experiment, creating it if absent.

    Separate from ``get_or_create_experiment``, whose ``split("_")[0]`` on a dataset name
    cannot produce ``TRIDENT/mirror/<task>``. The task is the literal value of the
    ``task`` tag, so the experiment name and the tag can never disagree.
    """
    return _experiment_id(mirror_experiment_name(task))


# ---------------------------------------------------------------------------
# Parameter / tag helpers
# ---------------------------------------------------------------------------

def build_hyperparams_dict(
    DIM, HIDDEN_DIM, HEADS, LAYERS, DIM_FEED, DROPOUT,
    EPOCHS_PRE, BATCH, LR_PRE, WEIGHT_DECAY_PRE, PROB_MASCARA,
    EPOCH_FINE, LR_FINE, WEIGHT_DECAY_FINE, LABELS,
) -> dict:
    """
    Build a flat dict of all TRIDENT hyperparameters suitable for
    ``mlflow.log_params``.  Keys use the canonical names from the JSON
    hyperparameter files so they are consistent across runs.
    """
    return {
        "DIM": DIM,
        "HIDDEN_DIM": HIDDEN_DIM,
        "HEADS": HEADS,
        "LAYERS": LAYERS,
        "DIM_FEED": DIM_FEED,
        "DROPOUT": DROPOUT,
        "EPOCHS_PRE": EPOCHS_PRE,
        "BATCH": BATCH,
        "LR_PRE": LR_PRE,
        "WEIGHT_DECAY_PRE": WEIGHT_DECAY_PRE,
        "PROB_MASCARA": PROB_MASCARA,
        "EPOCH_FINE": EPOCH_FINE,
        "LR_FINE": LR_FINE,
        "WEIGHT_DECAY_FINE": WEIGHT_DECAY_FINE,
        "LABELS": LABELS,
    }


def build_run_tags(
    dataset_name: str,
    run_type: str = "train",
    seed: int | None = None,
    cv_folds: int | None = None,
    extra: dict | None = None,
) -> dict:
    """
    Build a flat dict of MLflow tags for a training run.

    Parameters
    ----------
    dataset_name:
        Full dataset variant name (e.g. ``vehicle_20nan``).
    run_type:
        One of ``"train"``, ``"optuna_study"``, ``"optuna_trial"``.
    seed:
        Random seed used for the run.
    cv_folds:
        Number of CV folds (``None`` means pre-defined single split).
    extra:
        Any additional key/value tags to merge in.

    Returns
    -------
    dict
        A flat string→string mapping suitable for ``mlflow.set_tags``.
    """
    tags: dict = {
        "dataset": dataset_name,
        "base_dataset": dataset_name.split("_")[0],
        "run_type": run_type,
        "cv_folds": str(cv_folds) if cv_folds is not None else "single_split",
    }
    if seed is not None:
        tags["seed"] = str(seed)
    if extra:
        tags.update({k: str(v) for k, v in extra.items()})
    return tags


def build_fold_tags(fold_idx: int, total_folds: int | None) -> dict:
    """
    Build tags for a per-fold child run.

    Parameters
    ----------
    fold_idx:
        Zero-based fold index.
    total_folds:
        Total number of folds, or ``None`` for a single-split run.
    """
    if total_folds is None:
        return {"fold": "single_split", "fold_index": "0"}
    return {
        "fold": str(fold_idx + 1),
        "fold_index": str(fold_idx),
        "total_folds": str(total_folds),
    }
