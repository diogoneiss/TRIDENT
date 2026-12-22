"""Immutable values exchanged between the training workflow stages."""

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, TypeAlias

# Learning-rate schedule names accepted by ``Hyperparameters.lr_scheduler`` and
# the ``--lr_scheduler`` flag. ``cosine_legacy`` is the schedule every run before
# ADR 0003 used, so it stays the default to keep old configs reproducible; the
# imputation task defaults to ``cosine`` instead (``task_defaults``, ADR 0013).
LR_SCHEDULER_NAMES: tuple[str, ...] = (
    "cosine_legacy",
    "cosine",
    "warmup_cosine",
    "constant",
    "plateau",
)
DEFAULT_LR_SCHEDULER = "cosine_legacy"

# What pre-training regresses a masked cell onto (ADR 0011), accepted by
# ``Hyperparameters.pretraining_objective`` and the ``--pretrain_objective`` flag.
# ``embedding`` is the cell's detached clean embedding, what every run before that decision
# trained on, so it stays the default for classification; the imputation task defaults to
# ``embedding_normalized`` (``task_defaults``, ADR 0013). ``value`` is the cell's value
# itself, through fresh decoder heads that the stage discards; ``embedding_normalized`` keeps
# the embedding target but layer-normalises it and reads the transformer through a predictor
# head.
PRETRAINING_OBJECTIVES: tuple[str, ...] = ("embedding", "value", "embedding_normalized", "embedding_ema")
DEFAULT_PRETRAINING_OBJECTIVE = "embedding"

# How the decoder applies its per-column heads, accepted by ``Hyperparameters.decoder_heads``
# and ``--decoder_heads``. ``batched`` regroups the per-column arithmetic into a few
# operations, 1.3x to 1.8x faster a decode epoch, and is the default by the user's decision of
# 2026-10-01 (ADR 0012) after a check found no detectable difference. ``per_column``, one small
# operation per column, is every run before that and reproduces them to the last digit.
DECODER_HEADS: tuple[str, ...] = ("per_column", "batched")
DEFAULT_DECODER_HEADS = "batched"

# What the decode stage shows the model at a row's real gap, accepted by
# ``Hyperparameters.decode_gap_token`` and ``--decode_gap_token``. ``null`` is the ``[NULL]``
# token every run before the choice showed (ADR 0004), and the dataclass default; ``mask`` shows
# the gap as ``[MASK]``, the token the induced scoring presents every gap as, so the decode stage
# trains on the row shape it is scored in. The imputation task defaults to ``mask``
# (``task_defaults``, ADR 0014). A gap has no truth, so it never enters the loss either way.
DECODE_GAP_TOKENS: tuple[str, ...] = ("null", "mask")
DEFAULT_DECODE_GAP_TOKEN = "null"

# What the pre-training stage shows the model at a row's real gap, accepted by
# ``Hyperparameters.pretrain_gap_token`` and ``--pretrain_gap_token``, for both tasks since
# pre-training is shared. ``null`` is the ``[NULL]`` token every run before the choice showed,
# and the default; ``mask`` shows ``[MASK]``, as ADR 0014 does for the decode stage. A gap has
# no truth, so it never enters the loss either way (ticket imputation-token-shape/06).
PRETRAIN_GAP_TOKENS: tuple[str, ...] = ("null", "mask")
DEFAULT_PRETRAIN_GAP_TOKEN = "null"

# How the encoder ends, accepted by ``Hyperparameters.encoder_final_norm`` and
# ``--encoder_final_norm``, for both tasks since the encoder is shared. ``none`` is every run
# before the choice and the default; ``layer`` adds a LayerNorm after the last encoder layer, the
# usual closing of a pre-norm transformer (T03).
ENCODER_FINAL_NORMS: tuple[str, ...] = ("none", "layer")
DEFAULT_ENCODER_FINAL_NORM = "none"

# TRIDENT v2 exploration (docs/exploration): the encoder FFN's activation, and how a numerical value
# becomes a token (``TabularEmbedder``). The first of each is every run before them and the default.
ACTIVATIONS: tuple[str, ...] = ("relu", "gelu")
NUMERICAL_EMBEDDINGS: tuple[str, ...] = ("linear", "ple", "periodic")
# The decoder's numerical heads (``TridentDecoder``): ``mse`` regresses the value, ``hl_gauss`` classifies it into bins.
NUMERICAL_HEADS: tuple[str, ...] = ("mse", "hl_gauss")
# T15: ``full`` attends over every token, as every run before it; ``mae`` attends over the shown cells
# only and restores the hidden ones before ``MAE_DECODER_LAYERS`` layers over all (``TabularTransformerEncoder``).
ENCODER_MODES: tuple[str, ...] = ("full", "mae")
# Exploration (``TridentDecoder``): ``none``, every run before it, reads one row at a time; ``axial_context`` adds a
# cross-row attention after the first encoder layer, each column reading the same column of training-fold rows;
# ``axial_context_ungated`` is that layer with plain residuals instead of gates initialised at 0.
ROW_ATTENTIONS: tuple[str, ...] = ("none", "axial_context", "axial_context_ungated")

# Which decode epoch an imputation run keeps, accepted by ``Hyperparameters.decode_checkpoint``
# and ``--decode_checkpoint``. ``loss`` is the epoch of the lowest loss on the fixed validation
# mask, every run before the choice and the dataclass default; ``induced`` is the epoch whose
# validation rows' own gaps score best against the complete sibling, the population the headline
# scores, which the imputation task defaults to (``task_defaults``, ADR 0015). A run with no
# complete sibling has no gaps to score and keeps the loss's epoch. ``masked`` is the epoch whose
# fixed validation mask scores best by ``impute_score`` (E43): it reads observed cells only, so
# it needs no complete table and is the criterion a deployed model can use.
DECODE_CHECKPOINTS: tuple[str, ...] = ("loss", "induced", "masked")
DEFAULT_DECODE_CHECKPOINT = "loss"
# Which score the decode stage's selections rank by, accepted by ``Hyperparameters.decode_metric``
# and ``--decode_metric``: the epoch the ``induced`` and ``masked`` checkpoints keep, and the
# validation key an imputation search ranks its trials by. ``impute_score`` is every run before the
# choice and the default (ADR 0025 decision 1); ``dist_score`` is the distributional score of
# ``src/training/distribution_metrics.py`` (imputation-protocol/51); ``impute_score_classcond`` is
# ``impute_score`` measured against the class-conditional mean/mode fill (imputation-protocol/70).
# ``sw_score`` (imputation-protocol/72) is the sliced Wasserstein distance between the validation rows
# as filled and as they truly are, over the mean/mode fill's: it ranks checkpoints only.
DECODE_METRICS: tuple[str, ...] = ("impute_score", "dist_score", "impute_score_classcond", "sw_score")
CHECKPOINT_ONLY_METRICS: tuple[str, ...] = ("sw_score",)
DEFAULT_DECODE_METRIC = "impute_score"

# Whether an imputation run's output is calibrated on the validation rows' own gaps
# (``src/training/calibration.py``), accepted by ``Hyperparameters.decode_calibration`` and
# ``--decode_calibration``. ``none`` is every run before ADR 0027 and the dataclass default;
# ``gaps`` calibrates the induced output at the kept checkpoint; ``auto`` calibrates where the
# table's measured missing rate reaches ``CALIBRATION_MISSING_RATE``, the imputation task's
# default (ADR 0027). The runner resolves ``auto`` to ``gaps`` or ``none`` once per run, and a run
# with no complete sibling has no gaps to fit on and keeps ``none``.
DECODE_CALIBRATIONS: tuple[str, ...] = ("none", "gaps", "auto")
DEFAULT_DECODE_CALIBRATION = "none"
# How the decode stage picks the training cells it hides each epoch (E65): "uniform", every run
# before it, or "propensity", weighted towards the rows where the fold's own gaps fall
# (``src/training/mask_propensity.py``).
DECODE_MASK_WEIGHTINGS: tuple[str, ...] = ("uniform", "propensity")
DEFAULT_DECODE_MASK_WEIGHTING = "uniform"
# Which cells the pre-training and decode stages hide in their TRAINING rows each epoch: "dynamic",
# every run before it (``PROB_MASCARA`` times the row's observed share, one cell at least), or "row",
# each row at its own rate ~ U(MASK_RATE_MIN, MASK_RATE_MAX) (``src/utils.py``'s ``draw_row_mask``).
# Validation and evaluation masks never follow it, so scores stay comparable across rules.
MASK_RULES: tuple[str, ...] = ("dynamic", "row")
DEFAULT_MASK_RULE = "dynamic"
# Where the imputation task fits its preprocessing (exploration, the C1 leak): "table", every run
# before it, scales the numbers and builds the categorical vocabulary on the whole table; "fold"
# fits both on each fold's training rows only (``fold_scaled``, ``TabularEmbedder(unseen_as_mask)``).
FOLD_PREPROCESSINGS: tuple[str, ...] = ("table", "fold")
DEFAULT_FOLD_PREPROCESSING = "table"
# How the embedder reads its categorical tables (T06): one lookup a column, every run before it,
# or one gather over all of them ("batched"), which differs in the backward's rounding only.
EMBEDDING_LOOKUPS: tuple[str, ...] = ("per_column", "batched")
DEFAULT_EMBEDDING_LOOKUP = "per_column"
# The cut ``auto`` calibrates at: the share of the feature cells a table is missing. It separates
# the benchmark's 20nan variants (about 0.2) from its 40nan and heavier ones (about 0.4 and up).
CALIBRATION_MISSING_RATE = 0.3

# Where runs keep the baseline imputers' cached scores unless told otherwise, relative to the
# checkout root every run starts from (ADR 0009). Never under a run's own output directory:
# the study runners give every cell its own, and a cache there would never be shared.
DEFAULT_BASELINE_CACHE_DIR = Path("results") / "baseline_cache"

# Tasks a training request can run (ADR 0004). ``classification`` is every run before
# that decision, so it stays the default; ``imputation`` trains the decode stage in
# place of the classifier. Each task declares the fold-ranking metric and the
# direction in which a fold is best: the pair travels together because best/worst
# selection inverts without the direction.
TASK_NAMES: tuple[str, ...] = ("classification", "imputation")
DEFAULT_TASK = "classification"

# Search-space profiles for a hyper-parameter search (ADR 0005). ``full`` samples every
# knob the task uses; ``reduced`` samples only the knobs that govern the task's own stage
# and the corruption it learns from, holding the rest at the task default. Only the
# imputation task defines ``reduced`` so far; the flag resolves per task when unspecified.
SEARCH_SPACE_PROFILES: tuple[str, ...] = ("full", "reduced")
# Which validation population an imputation search ranks its trials by (ADR 0008): the
# masked cells every study before it used, or the validation rows' own gaps, scored
# against the complete sibling like the induced test population.
SEARCH_OBJECTIVE_POPULATIONS: tuple[str, ...] = ("masked", "induced")
DEFAULT_SEARCH_OBJECTIVE_POPULATION = "masked"
# What a classification search ranks its trials by (ADR 0029): the test macro F1 upstream
# ranks on (the default), or the validation macro F1 at each fold's kept epoch.
CLASSIFICATION_SEARCH_OBJECTIVES: tuple[str, ...] = ("test", "validation")
CLASSIFICATION_VALIDATION_OBJECTIVE = "val_f1_macro"


def validation_objective_key(population: str, metric: str = DEFAULT_DECODE_METRIC) -> str:
    """The validation metric an imputation search ranks by, for a population and a decode metric."""
    if population not in SEARCH_OBJECTIVE_POPULATIONS:
        raise ValueError(
            f"Unknown search objective population {population!r}; expected one of "
            f"{SEARCH_OBJECTIVE_POPULATIONS}."
        )
    if metric not in DECODE_METRICS:
        raise ValueError(f"Unknown decode metric {metric!r}; expected one of {DECODE_METRICS}.")
    if metric in CHECKPOINT_ONLY_METRICS:
        raise ValueError(f"The decode metric {metric!r} ranks checkpoints only; a run does not log it for a search to rank by.")
    return f"validation/impute/{population}/{metric}"


@dataclass(frozen=True)
class TaskSpec:
    name: str
    ranking_metric: str
    direction: str
    # Metric prefix of the task's second training stage (``finetune`` or ``decode``).
    # Pre-training is shared, so a task's loss bands are the pre-training pair plus
    # this stage's pair.
    stage: str
    # What a hyper-parameter search ranks its trials by (ADR 0005). Not necessarily the
    # fold-ranking metric: the imputation task scores its search on the validation split
    # so the test split never chooses hyperparameters; classification keeps the
    # test-split macro F1 it always used. The direction is the ranking metric's.
    search_objective: str

    @property
    def loss_keys(self) -> tuple[str, ...]:
        return (
            "pretrain/train_loss",
            "pretrain/val_loss",
            f"{self.stage}/train_loss",
            f"{self.stage}/val_loss",
        )

    @property
    def ranking_metric_short_name(self) -> str:
        """The last path segment, used where slashes make poor keys (manifest JSON)."""
        return self.ranking_metric.rsplit("/", 1)[-1]


_TASK_SPECS: Mapping[str, TaskSpec] = {
    "classification": TaskSpec("classification", "f1_macro", "maximize", "finetune", "f1_macro"),
    "imputation": TaskSpec(
        "imputation",
        "impute/masked/impute_score",
        "minimize",
        "decode",
        "validation/impute/masked/impute_score",
    ),
}
CLASSIFICATION = _TASK_SPECS["classification"]
IMPUTATION = _TASK_SPECS["imputation"]


# What a task trains with where its configuration names no value, under the config-file
# names, layered beneath every source a run reads (the defaults, a promoted file, an override
# mapping) and beneath the flags. Classification has none, so it keeps the dataclass defaults
# below and stays bit-identical. Imputation trains the configuration study E30 found never
# worse than the old one on any of the 21 variants (ADR 0013), with its gaps shown as [MASK]
# in the decode stage, which study E32 found better on 11 of them and worse on none (ADR 0014),
# and its checkpoint chosen on the validation rows' own gaps, which E34 found better on 3 and
# worse on none (ADR 0015), and its output calibrated on those gaps at 40% missing and above,
# which E40 and E44 found never worse (ADR 0027).
_TASK_DEFAULTS: Mapping[str, Mapping[str, object]] = {
    "classification": {},
    "imputation": {
        "PRETRAIN_OBJECTIVE": "embedding_normalized",
        "EPOCHS_DECODE": 450,
        "LR_SCHEDULER": "cosine",
        "DECODE_GAP_TOKEN": "mask",
        "DECODE_CHECKPOINT": "induced",
        "DECODE_CALIBRATION": "auto",
    },
}


def task_defaults(task: str) -> Mapping[str, object]:
    """The values a task's runs take where their configuration names none."""
    task_spec(task)
    return _TASK_DEFAULTS[task]


def default_lr_scheduler(task: str) -> str:
    """The schedule a task's runs follow when neither a flag nor a configuration names one."""
    return str(task_defaults(task).get("LR_SCHEDULER", DEFAULT_LR_SCHEDULER))


def task_spec(name: str) -> TaskSpec:
    """Return the ranking contract for a task name, rejecting unknown names."""
    try:
        return _TASK_SPECS[name]
    except KeyError:
        raise ValueError(
            f"Unknown task {name!r}; expected one of {', '.join(TASK_NAMES)}"
        ) from None


#TODO store those defaults elsewhere
@dataclass(frozen=True)
class Hyperparameters:
    dimension: int = 128
    hidden_dimension: int = 16
    heads: int = 16
    layers: int = 2
    feedforward_dimension: int = 32
    dropout: float = 0.2
    pretraining_epochs: int = 300
    finetuning_epochs: int = 150

    batch_size: int = 256
    pretraining_learning_rate: float = 0.00034
    pretraining_weight_decay: float = 0.005
    mask_probability: float = 0.5
    finetuning_learning_rate: float = 0.001
    finetuning_weight_decay: float = 0.0019
    labels: int = 4
    lr_scheduler: str = DEFAULT_LR_SCHEDULER
    pretraining_objective: str = DEFAULT_PRETRAINING_OBJECTIVE

    # The decode stage, used only by the imputation task. Defaulted so that every config
    # written before that task existed keeps loading unchanged; the fine-tuning values are
    # mirrored because the decode stage is fine-tuning's counterpart.
    decode_epochs: int = 150
    decode_learning_rate: float = 0.001
    decode_weight_decay: float = 0.0019
    # Weight on the numerical reconstruction term, each term already averaged over its own
    # hidden cells.
    lambda_num: float = 1.0
    # Stop the decode stage once its validation loss has not improved for this many epochs;
    # 0, every run before it existed, trains every epoch. The checkpoint is the best epoch
    # either way, and the schedule still spans the configured epochs.
    decode_patience: int = 0
    # The decode stage's two levers against washing out the pre-trained encoder (T28, E50): the
    # first ``decode_freeze_epochs`` epochs train the heads only, the embedder and transformer
    # held fixed; and the encoder's learning rate is ``decode_encoder_lr_scale`` times the heads'.
    # 0 and 1.0 are every run before them.
    decode_freeze_epochs: int = 0
    decode_encoder_lr_scale: float = 1.0
    # imputation-protocol/73: the weight on a sliced Wasserstein term in the decode stage's training loss, between the
    # batch's rows as filled and as true (``TridentDecoder.sw_weight``). 0.0, every run before it, adds nothing.
    decode_sw_weight: float = 0.0
    # imputation-protocol/99: above 0, the decode stage's numerical loss is twice the Huber loss at this delta
    # (``TridentDecoder.huber_delta``). 0.0, every run before it, is the squared error.
    decode_huber_delta: float = 0.0
    decoder_heads: str = DEFAULT_DECODER_HEADS
    decode_gap_token: str = DEFAULT_DECODE_GAP_TOKEN
    decode_checkpoint: str = DEFAULT_DECODE_CHECKPOINT
    decode_metric: str = DEFAULT_DECODE_METRIC
    decode_calibration: str = DEFAULT_DECODE_CALIBRATION
    pretrain_gap_token: str = DEFAULT_PRETRAIN_GAP_TOKEN
    encoder_final_norm: str = DEFAULT_ENCODER_FINAL_NORM
    activation: str = "relu"
    numerical_embedding: str = "linear"
    # ``NUMERICAL_EMBEDDING ple``: the most bins per column, edges at the embedder rows' quantiles.
    ple_bins: int = 16
    numerical_head: str = "mse"
    # ``NUMERICAL_HEAD hl_gauss``: the most bins per column, edges from the fold's training rows.
    hl_bins: int = 64
    encoder_mode: str = "full"
    mae_decoder_layers: int = 1
    row_attention: str = "none"
    row_context_size: int = 512
    decode_mask_weighting: str = DEFAULT_DECODE_MASK_WEIGHTING
    mask_rule: str = DEFAULT_MASK_RULE
    mask_rate_min: float = 0.15
    mask_rate_max: float = 0.75
    fold_preprocessing: str = DEFAULT_FOLD_PREPROCESSING
    embedding_lookup: str = DEFAULT_EMBEDDING_LOOKUP
    # T14: the fewest optimizer steps a training epoch may take; the batch shrinks to fit.
    # 0, every run before it, keeps ``batch_size`` on every table.
    min_steps_per_epoch: int = 0
    # mimic/15: the most training rows the pre-training and decode models see, a fixed-seed
    # sample of the fold's training split; the baseline imputers and the naive fills keep the
    # whole split, and no scored row moves. 0, every run before it, trains on every row.
    train_rows: int = 0
    # C15 (docs/plans/2026-11-03-c15-mnar-prediction.md): which arm shows the gaps, and the readouts
    # it writes; ``off``, every run before it, changes nothing (``src/training/c15_inputs.py``).
    c15_arm: str = "off"
    # C1 (docs/plans/2026-11-04-c1-split.md): the token a pre-training hole shows. ``mask``, every run
    # before it, is the column's [MASK]; ``null`` ties the hole to the gap's [NULL] (arm T), the loss
    # still at ``masked_positions``.
    pretrain_hole_token: str = "mask"
    # C1's channel probe (docs/tickets/c1-split/04-channel-probe.md): ``all`` freezes the embedder and the
    # transformer through fine-tuning (eval mode, out of the optimizer), so only the head trains; ``off``,
    # every run before it, changes nothing.
    finetune_freeze_encoder: str = "off"
    # C1's fix arms (docs/tickets/c1-split/05-finetuning-fix.md), the fine-tuning analogues of the decode
    # stage's: the first ``finetune_freeze_epochs`` epochs train the head only; the encoder trains at
    # ``finetune_encoder_lr_scale`` times the base rate and the head at ``finetune_head_lr_scale`` times it.
    # The defaults (0, 1.0, 1.0) keep one optimizer group at one rate, as every run before them.
    finetune_freeze_epochs: int = 0
    finetune_encoder_lr_scale: float = 1.0
    finetune_head_lr_scale: float = 1.0
    # E135 (docs/tickets/c1-split/07-finetuning-scheduler.md): fine-tuning's own schedule name; "" (every
    # run before it) means ``lr_scheduler``, the schedule both stages share.
    finetune_lr_scheduler: str = ""
    # E136 (docs/tickets/c1-split/08-label-scarce.md): the share of the fold's training rows whose labels
    # fine-tuning sees, a stratified subsample fixed by the fold; 1.0 (every run before it) uses them all.
    # Pre-training, validation and test are untouched.
    finetune_label_fraction: float = 1.0
    # E138 (docs/tickets/c1-split/09-scarce-confirmation.md): "on" applies ``finetune_label_fraction`` to the
    # validation rows too (the same fixed stratified draw), so the kept epoch is chosen on scarce labels as well;
    # "off" (every run before it) keeps the whole validation split.
    finetune_scarce_validation: str = "off"
    # Nominal share of cells hidden when scoring. Nominal because the masking helper
    # scales it down by each row's null density: asking for 0.2 hides about 20% of a
    # complete variant but about 5% of an 80%-missing one.
    eval_mask_rate: float = 0.2
    # Extra nominal rates to score the test fold at, as diagnostics only. The primary rate
    # above is what validation and fold ranking use.
    eval_mask_rates_extra: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.lr_scheduler not in LR_SCHEDULER_NAMES:
            raise ValueError(
                f"Unknown learning-rate scheduler {self.lr_scheduler!r}; "
                f"expected one of {', '.join(LR_SCHEDULER_NAMES)}"
            )
        if self.decoder_heads not in DECODER_HEADS:
            raise ValueError(
                f"Unknown decoder heads {self.decoder_heads!r}; expected one of {', '.join(DECODER_HEADS)}"
            )
        if self.encoder_final_norm not in ENCODER_FINAL_NORMS:
            raise ValueError(
                f"Unknown encoder final norm {self.encoder_final_norm!r}; expected one of {', '.join(ENCODER_FINAL_NORMS)}"
            )
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation {self.activation!r}; expected one of {', '.join(ACTIVATIONS)}")
        if self.numerical_embedding not in NUMERICAL_EMBEDDINGS:
            raise ValueError(
                f"Unknown numerical embedding {self.numerical_embedding!r}; expected one of {', '.join(NUMERICAL_EMBEDDINGS)}"
            )
        if self.ple_bins < 1:
            raise ValueError(f"PLE_BINS counts bins, so it cannot be {self.ple_bins}")
        if self.numerical_head not in NUMERICAL_HEADS:
            raise ValueError(
                f"Unknown numerical head {self.numerical_head!r}; expected one of {', '.join(NUMERICAL_HEADS)}"
            )
        if self.hl_bins < 1:
            raise ValueError(f"HL_BINS counts bins, so it cannot be {self.hl_bins}")
        if self.numerical_head == "hl_gauss" and self.decode_huber_delta > 0:
            raise ValueError("NUMERICAL_HEAD hl_gauss trains on a cross-entropy, so DECODE_HUBER_DELTA must be 0")
        if self.encoder_mode not in ENCODER_MODES:
            raise ValueError(f"Unknown encoder mode {self.encoder_mode!r}; expected one of {', '.join(ENCODER_MODES)}")
        if self.mae_decoder_layers < 1:
            raise ValueError(f"MAE_DECODER_LAYERS counts layers, so it cannot be {self.mae_decoder_layers}")
        if self.encoder_mode == "mae" and self.c15_arm != "off":
            raise ValueError("ENCODER_MODE mae does not support a C15 arm")
        if self.row_attention not in ROW_ATTENTIONS:
            raise ValueError(f"Unknown row attention {self.row_attention!r}; expected one of {', '.join(ROW_ATTENTIONS)}")
        if self.row_context_size < 1:
            raise ValueError(f"ROW_CONTEXT_SIZE counts rows, so it cannot be {self.row_context_size}")
        if self.row_attention != "none":
            if self.pretraining_epochs > 0:
                raise ValueError(f"ROW_ATTENTION axial_context is single-stage: set EPOCHS_PRE=0 (got {self.pretraining_epochs})")
            if self.encoder_mode != "full":
                raise ValueError("ROW_ATTENTION axial_context needs ENCODER_MODE full")
            # DECODER_MODE lands with feat/decoder-null-query (58f430c); after that merge, read self.decoder_mode directly.
            if getattr(self, "decoder_mode", "standard") != "standard":
                raise ValueError("ROW_ATTENTION axial_context needs DECODER_MODE standard")
        if self.pretrain_gap_token not in PRETRAIN_GAP_TOKENS:
            raise ValueError(
                f"Unknown pre-training gap token {self.pretrain_gap_token!r}; expected one of {', '.join(PRETRAIN_GAP_TOKENS)}"
            )
        if self.decode_checkpoint not in DECODE_CHECKPOINTS:
            raise ValueError(
                f"Unknown decode checkpoint {self.decode_checkpoint!r}; expected one of {', '.join(DECODE_CHECKPOINTS)}"
            )
        if self.decode_metric not in DECODE_METRICS:
            raise ValueError(
                f"Unknown decode metric {self.decode_metric!r}; expected one of {', '.join(DECODE_METRICS)}"
            )
        if self.decode_calibration not in DECODE_CALIBRATIONS:
            raise ValueError(
                f"Unknown decode calibration {self.decode_calibration!r}; expected one of {', '.join(DECODE_CALIBRATIONS)}"
            )
        if self.decode_gap_token not in DECODE_GAP_TOKENS:
            raise ValueError(
                f"Unknown decode gap token {self.decode_gap_token!r}; expected one of {', '.join(DECODE_GAP_TOKENS)}"
            )
        if self.embedding_lookup not in EMBEDDING_LOOKUPS:
            raise ValueError(
                f"Unknown embedding lookup {self.embedding_lookup!r}; expected one of {', '.join(EMBEDDING_LOOKUPS)}"
            )
        if self.decode_mask_weighting not in DECODE_MASK_WEIGHTINGS:
            raise ValueError(
                f"Unknown decode mask weighting {self.decode_mask_weighting!r}; expected one of {', '.join(DECODE_MASK_WEIGHTINGS)}"
            )
        if self.mask_rule not in MASK_RULES:
            raise ValueError(f"Unknown mask rule {self.mask_rule!r}; expected one of {', '.join(MASK_RULES)}")
        if not 0 < self.mask_rate_min <= self.mask_rate_max < 1:
            raise ValueError(
                f"The row mask rates need 0 < MASK_RATE_MIN <= MASK_RATE_MAX < 1, not {self.mask_rate_min} and {self.mask_rate_max}"
            )
        if self.mask_rule == "row" and self.decode_mask_weighting == "propensity":
            raise ValueError("MASK_RULE row does not support DECODE_MASK_WEIGHTING propensity")
        if self.fold_preprocessing not in FOLD_PREPROCESSINGS:
            raise ValueError(
                f"Unknown fold preprocessing {self.fold_preprocessing!r}; expected one of {', '.join(FOLD_PREPROCESSINGS)}"
            )
        if self.decode_patience < 0:
            raise ValueError(f"The decode patience counts epochs, so it cannot be {self.decode_patience}")
        if not re.match(r"^(off|A1|A2|A3|A4:\d+|A5:[\w.]+)$", self.c15_arm):
            raise ValueError(f"Unknown C15 arm {self.c15_arm!r}; expected off, A1, A2, A3, A4:<draw> or A5:<column>")
        if self.finetune_lr_scheduler and self.finetune_lr_scheduler not in LR_SCHEDULER_NAMES:
            raise ValueError(f"Unknown fine-tuning schedule {self.finetune_lr_scheduler!r}; expected one of {', '.join(LR_SCHEDULER_NAMES)}")
        if self.finetune_freeze_epochs < 0:
            raise ValueError(f"The fine-tuning freeze counts epochs, so it cannot be {self.finetune_freeze_epochs}")
        if not 0 < self.finetune_label_fraction <= 1:
            raise ValueError(f"The fine-tuning label fraction must be in (0, 1], not {self.finetune_label_fraction}")
        if self.finetune_scarce_validation not in ("off", "on"):
            raise ValueError(f"Unknown scarce-validation setting {self.finetune_scarce_validation!r}; expected off or on")
        if not self.finetune_encoder_lr_scale > 0 or not self.finetune_head_lr_scale > 0:
            raise ValueError("The fine-tuning learning-rate scales must be positive")
        if self.finetune_freeze_encoder not in ("off", "all"):
            raise ValueError(f"Unknown fine-tuning freeze {self.finetune_freeze_encoder!r}; expected off or all")
        if self.pretrain_hole_token not in ("mask", "null"):
            raise ValueError(f"Unknown pre-training hole token {self.pretrain_hole_token!r}; expected mask or null")
        if self.pretrain_hole_token == "null" and self.pretrain_gap_token != "null":
            raise ValueError("PRETRAIN_HOLE_TOKEN null ties holes to the gaps' [NULL], so PRETRAIN_GAP_TOKEN must stay null")
        if self.min_steps_per_epoch < 0:
            raise ValueError(f"The minimum steps an epoch counts steps, so it cannot be {self.min_steps_per_epoch}")
        if self.train_rows < 0:
            raise ValueError(f"The training-row cap counts rows, so it cannot be {self.train_rows}")
        if self.decode_freeze_epochs < 0:
            raise ValueError(f"The decode freeze counts epochs, so it cannot be {self.decode_freeze_epochs}")
        if not self.decode_encoder_lr_scale > 0:
            raise ValueError(f"The encoder's learning-rate scale must be positive, not {self.decode_encoder_lr_scale}")
        if not (math.isfinite(self.decode_sw_weight) and self.decode_sw_weight >= 0):
            raise ValueError(f"The sliced Wasserstein weight must be finite and at least 0, not {self.decode_sw_weight}")
        if not (math.isfinite(self.decode_huber_delta) and self.decode_huber_delta >= 0):
            raise ValueError(f"The Huber delta must be finite and at least 0, not {self.decode_huber_delta}")
        if self.pretraining_objective not in PRETRAINING_OBJECTIVES:
            raise ValueError(
                f"Unknown pre-training objective {self.pretraining_objective!r}; "
                f"expected one of {', '.join(PRETRAINING_OBJECTIVES)}"
            )

    @property
    def row_mask_rates(self) -> tuple[float, float] | None:
        """The training maskers' ``row_rates``: (min, max) under ``MASK_RULE row``, else None."""
        return (self.mask_rate_min, self.mask_rate_max) if self.mask_rule == "row" else None

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "Hyperparameters":
        return cls(
            dimension=int(values.get("DIM", values.get("dimension", 128))),
            hidden_dimension=int(values.get("HIDDEN_DIM", values.get("hidden_dimension", 16))),
            heads=int(values.get("HEADS", values.get("heads", 16))),
            layers=int(values.get("LAYERS", values.get("layers", 2))),
            feedforward_dimension=int(values.get("DIM_FEED", values.get("feedforward_dimension", 32))),
            dropout=float(values.get("DROPOUT", values.get("dropout", 0.2))),
            pretraining_epochs=int(values.get("EPOCHS_PRE", values.get("pretraining_epochs", 300))),
            batch_size=int(values.get("BATCH", values.get("batch_size", 256))),
            pretraining_learning_rate=float(
                values.get("LR_PRE", values.get("pretraining_learning_rate", 0.00034))
            ),
            pretraining_weight_decay=float(
                values.get("WEIGHT_DECAY_PRE", values.get("pretraining_weight_decay", 0.005))
            ),
            mask_probability=float(values.get("PROB_MASCARA", values.get("mask_probability", 0.5))),
            finetuning_epochs=int(values.get("EPOCH_FINE", values.get("finetuning_epochs", 150))),
            finetuning_learning_rate=float(
                values.get("LR_FINE", values.get("finetuning_learning_rate", 0.001))
            ),
            finetuning_weight_decay=float(
                values.get("WEIGHT_DECAY_FINE", values.get("finetuning_weight_decay", 0.0019))
            ),
            labels=int(values.get("LABELS", values.get("labels", 4))),
            lr_scheduler=str(
                values.get("LR_SCHEDULER", values.get("lr_scheduler", DEFAULT_LR_SCHEDULER))
            ),
            pretraining_objective=str(
                values.get(
                    "PRETRAIN_OBJECTIVE",
                    values.get("pretraining_objective", DEFAULT_PRETRAINING_OBJECTIVE),
                )
            ),
            decode_epochs=int(values.get("EPOCHS_DECODE", values.get("decode_epochs", 150))),
            decode_learning_rate=float(
                values.get("LR_DECODE", values.get("decode_learning_rate", 0.001))
            ),
            decode_weight_decay=float(
                values.get("WEIGHT_DECAY_DECODE", values.get("decode_weight_decay", 0.0019))
            ),
            lambda_num=float(values.get("LAMBDA_NUM", values.get("lambda_num", 1.0))),
            decode_patience=int(values.get("DECODE_PATIENCE", values.get("decode_patience", 0))),
            decode_freeze_epochs=int(values.get("DECODE_FREEZE_EPOCHS", values.get("decode_freeze_epochs", 0))),
            decode_encoder_lr_scale=float(values.get("DECODE_ENCODER_LR_SCALE", values.get("decode_encoder_lr_scale", 1.0))),
            decode_sw_weight=float(values.get("DECODE_SW_WEIGHT", values.get("decode_sw_weight", 0.0))),
            decode_huber_delta=float(values.get("DECODE_HUBER_DELTA", values.get("decode_huber_delta", 0.0))),
            decode_mask_weighting=str(
                values.get("DECODE_MASK_WEIGHTING", values.get("decode_mask_weighting", DEFAULT_DECODE_MASK_WEIGHTING))
            ),
            mask_rule=str(values.get("MASK_RULE", values.get("mask_rule", DEFAULT_MASK_RULE))),
            mask_rate_min=float(values.get("MASK_RATE_MIN", values.get("mask_rate_min", 0.15))),
            mask_rate_max=float(values.get("MASK_RATE_MAX", values.get("mask_rate_max", 0.75))),
            fold_preprocessing=str(
                values.get("FOLD_PREPROCESSING", values.get("fold_preprocessing", DEFAULT_FOLD_PREPROCESSING))
            ),
            embedding_lookup=str(values.get("EMBEDDING_LOOKUP", values.get("embedding_lookup", DEFAULT_EMBEDDING_LOOKUP))),
            min_steps_per_epoch=int(values.get("MIN_STEPS_PER_EPOCH", values.get("min_steps_per_epoch", 0))),
            train_rows=int(values.get("TRAIN_ROWS", values.get("train_rows", 0))),
            c15_arm=str(values.get("C15_ARM", values.get("c15_arm", "off"))),
            pretrain_hole_token=str(values.get("PRETRAIN_HOLE_TOKEN", values.get("pretrain_hole_token", "mask"))),
            finetune_freeze_encoder=str(values.get("FINETUNE_FREEZE_ENCODER", values.get("finetune_freeze_encoder", "off"))),
            finetune_freeze_epochs=int(values.get("FINETUNE_FREEZE_EPOCHS", values.get("finetune_freeze_epochs", 0))),
            finetune_encoder_lr_scale=float(values.get("FINETUNE_ENCODER_LR_SCALE", values.get("finetune_encoder_lr_scale", 1.0))),
            finetune_head_lr_scale=float(values.get("FINETUNE_HEAD_LR_SCALE", values.get("finetune_head_lr_scale", 1.0))),
            finetune_lr_scheduler=str(values.get("FINETUNE_LR_SCHEDULER", values.get("finetune_lr_scheduler", ""))),
            finetune_label_fraction=float(values.get("FINETUNE_LABEL_FRACTION", values.get("finetune_label_fraction", 1.0))),
            finetune_scarce_validation=str(values.get("FINETUNE_SCARCE_VALIDATION", values.get("finetune_scarce_validation", "off"))),
            decoder_heads=str(
                values.get("DECODER_HEADS", values.get("decoder_heads", DEFAULT_DECODER_HEADS))
            ),
            decode_gap_token=str(
                values.get("DECODE_GAP_TOKEN", values.get("decode_gap_token", DEFAULT_DECODE_GAP_TOKEN))
            ),
            decode_checkpoint=str(
                values.get("DECODE_CHECKPOINT", values.get("decode_checkpoint", DEFAULT_DECODE_CHECKPOINT))
            ),
            decode_metric=str(values.get("DECODE_METRIC", values.get("decode_metric", DEFAULT_DECODE_METRIC))),
            decode_calibration=str(
                values.get("DECODE_CALIBRATION", values.get("decode_calibration", DEFAULT_DECODE_CALIBRATION))
            ),
            pretrain_gap_token=str(
                values.get("PRETRAIN_GAP_TOKEN", values.get("pretrain_gap_token", DEFAULT_PRETRAIN_GAP_TOKEN))
            ),
            encoder_final_norm=str(
                values.get("ENCODER_FINAL_NORM", values.get("encoder_final_norm", DEFAULT_ENCODER_FINAL_NORM))
            ),
            activation=str(values.get("ACTIVATION", values.get("activation", "relu"))),
            numerical_embedding=str(values.get("NUMERICAL_EMBEDDING", values.get("numerical_embedding", "linear"))),
            ple_bins=int(values.get("PLE_BINS", values.get("ple_bins", 16))),
            numerical_head=str(values.get("NUMERICAL_HEAD", values.get("numerical_head", "mse"))),
            hl_bins=int(values.get("HL_BINS", values.get("hl_bins", 64))),
            encoder_mode=str(values.get("ENCODER_MODE", values.get("encoder_mode", "full"))),
            mae_decoder_layers=int(values.get("MAE_DECODER_LAYERS", values.get("mae_decoder_layers", 1))),
            row_attention=str(values.get("ROW_ATTENTION", values.get("row_attention", "none"))),
            row_context_size=int(values.get("ROW_CONTEXT_SIZE", values.get("row_context_size", 512))),
            eval_mask_rate=float(values.get("EVAL_MASK_RATE", values.get("eval_mask_rate", 0.2))),
            eval_mask_rates_extra=tuple(
                float(rate)
                for rate in values.get(
                    "EVAL_MASK_RATES_EXTRA", values.get("eval_mask_rates_extra", ())
                )
            ),
        )


@dataclass(frozen=True)
class DatasetSpec:
    dataset_name: str
    base_dataset_name: str
    label_column: str

    @classmethod
    def from_name(cls, dataset_name: str, label_column: str | None) -> "DatasetSpec":
        return cls(
            dataset_name=dataset_name,
            base_dataset_name=dataset_name.split("_", 1)[0],
            label_column=label_column or "class",
        )


# How the top-level MLflow run of one training execution is recorded.
#   parent        one comparable training execution: a new top-level run with
#                 the full ADR 0002 record (summary, loss bands, artifacts,
#                 lineage, diagnostic children).
#   optuna_trial  one hyper-parameter search trial: logs a lightweight record
#                 (tags, parameters, final summary metrics) into the trial run
#                 the caller already has active, so trials never crowd the
#                 ``run_role = parent`` comparison table.
TRACKING_RUN_ROLES: tuple[str, ...] = ("parent", "optuna_trial")


@dataclass(frozen=True)
class RuntimeOptions:
    output_dir: Path = Path("results")
    metrics_dir: Path = Path("metrics")
    tracking_enabled: bool = True
    tracking_run_role: str = "parent"
    # Extra tags merged onto the top-level run, e.g. the study that produced a
    # retrained configuration.
    tracking_tags: Mapping[str, str] = field(default_factory=dict)
    # Mirror the finished run tree into ``TRIDENT/mirror/<task>`` (ADR 0006). On by the
    # user's explicit decision; ``--disable_mirror`` turns it off, and so does disabling
    # tracking, since there is then nothing to mirror.
    mirror_runs: bool = True
    # Where an imputation run reads and writes the baseline imputers' cached scores
    # (``src/training/baseline_cache.py``); None, from ``--no_baseline_cache``, computes
    # them every time. On by the user's decision of 2026-09-30: a hit is the computation.
    baseline_cache_dir: Path | None = DEFAULT_BASELINE_CACHE_DIR

    def __post_init__(self) -> None:
        if self.tracking_run_role not in TRACKING_RUN_ROLES:
            raise ValueError(
                f"Unknown tracking run role {self.tracking_run_role!r}; "
                f"expected one of {', '.join(TRACKING_RUN_ROLES)}"
            )


@dataclass(frozen=True)
class FoldSplit:
    train_indices: Sequence[int]
    validation_indices: Sequence[int]
    test_indices: Sequence[int]


@dataclass(frozen=True)
class PreparedDataset:
    frame: Any
    label_column: str
    categorical_columns: Sequence[str]
    numerical_columns: Sequence[str]
    label_classes: Sequence[Any]
    source_path: Path
    splits_path: Path
    # The scaler that produced ``frame``'s numerical columns, kept so a preview can show
    # a credit amount rather than a z-score. Retaining it does not move when scaling
    # happens; ``None`` when the dataset has no numerical columns.
    scaler: Any = None
    # ``frame``'s numerical columns as they were before scaling overwrote them, kept so a
    # preview can report a known truth exactly instead of one that round-tripped through
    # the model's float32 (ticket 0004). ``None`` when the dataset has no numerical
    # columns. Retaining it does not move when scaling happens.
    raw_numerical: Any = None


@dataclass(frozen=True)
class PretrainingOutcome:
    model: Any
    train_losses: Sequence[float]
    validation_losses: Sequence[float]


# How a fold identifies itself. Ordinarily its 1-based number, but the single-split path
# reports the literal ``"single_split"`` (``finetuning.py``), so anything keyed by fold has
# to admit both.
FoldKey: TypeAlias = int | str


@dataclass(frozen=True)
class FoldResult:
    fold: FoldKey
    dataset_name: str
    metrics: dict[str, float | int | str]


@dataclass(frozen=True)
class LoggedMetric:
    key: str
    value: float
    step: int | None


@dataclass(frozen=True)
class LoggedArtifact:
    path: Path
    artifact_path: str | None


@dataclass(frozen=True)
class FoldTrackingRecord:
    result: FoldResult
    metric_events: Sequence[LoggedMetric]
    artifacts: Sequence[LoggedArtifact]


@dataclass(frozen=True)
class MetricSummary:
    mean: float
    ci95_lower: float
    ci95_upper: float
    std: float
    minimum: float
    maximum: float
    fold_count: int


@dataclass(frozen=True)
class LossBand:
    step: int
    mean: float
    ci95_lower: float
    ci95_upper: float


@dataclass(frozen=True)
class CrossValidationSummary:
    metrics: Mapping[str, MetricSummary]
    loss_bands: Mapping[str, Sequence[LossBand]]
    diagnostic_roles: Mapping[FoldKey, str]
    # Wall-clock stage timings summarized across folds, keyed without the
    # ``time/`` prefix (``pretrain_seconds``, ``finetune_seconds``,
    # ``total_seconds``). Empty when the folds logged no timing events.
    timings: Mapping[str, MetricSummary] = field(default_factory=dict)
    # Per scored population (``impute/induced``), the baseline imputer whose mean
    # ``impute_score`` over the folds was lowest (ADR 0007). Empty for classification.
    best_baselines: Mapping[str, str] = field(default_factory=dict)
    # The same for the strong tier (ADR 0021): missForest and the linear arms.
    best_strong_baselines: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TrackingArtifactPaths:
    raw_fold_metrics_csv: Path
    summary_json: Path
    manifest_json: Path
    provenance_json: Path


@dataclass(frozen=True)
class FinetuningOutcome:
    model: Any
    result: FoldResult
    train_losses: Sequence[float]
    validation_losses: Sequence[float]
    # C15's readouts (per-row probabilities, the kept state); None unless C15_ARM is on.
    readout: dict[str, Any] | None = None
    # ``--export_test_probabilities``: the kept model's test rows, labels and class probabilities.
    test_probabilities: dict[str, Any] | None = None


@dataclass(frozen=True)
class DecodingOutcome:
    """What one fold's decode stage produced.

    ``scored_cells`` holds one row per cell the model was asked to fill on the test
    split, which is what both the imputation metrics and the preview artifacts read.
    """

    model: Any
    result: Any
    train_losses: Sequence[float]
    validation_losses: Sequence[float]
    scored_cells: Any
    # Per population (``masked``, ``induced``), every baseline imputer's per-column errors
    # in long form (``column``, ``metric``, ``value``), for the per-column artifact.
    baseline_per_column: Mapping[str, Any] = field(default_factory=dict)
    # ``--export_gap_fills``: one row per gap of the whole table, filled by this fold's model.
    gap_fills: Any = None


@dataclass(frozen=True)
class TrainingResult:
    fold_results: Sequence[FoldResult]
    mean_metrics: dict[str, float]


@dataclass(frozen=True)
class TrainingRequest:
    dataset: DatasetSpec
    hyperparameters: Hyperparameters
    runtime: RuntimeOptions
    seed: int
    cv_folds: int | None
    plot_losses: bool
    save_model: bool
    # Defaulted, so every existing construction site -- including the reviewed
    # vehicle_00nan regression fixture -- keeps meaning what it meant.
    task: str = DEFAULT_TASK
    score_null_path: bool = False
    # T02's diagnostic: score the induced cells one gap column at a time, the other gaps
    # left as [NULL], the row shape the decode stage trains on. Never ranks a fold.
    score_column_wise: bool = False
    # Diagnostics on the same decode trajectory (ticket imputation-token-shape/04): the test
    # split also scored at the epoch whose validation induced score is lowest, and after a
    # calibration fitted on the validation rows' own gaps. Neither ranks a fold.
    score_induced_checkpoint: bool = False
    score_calibrated: bool = False
    # E47's diagnostic: the test split also scored after a calibration fitted on the fixed
    # validation mask's cells, which are observed, so a deployed model could fit it. Never
    # ranks a fold.
    score_masked_calibration: bool = False
    # E43's diagnostic: the test split also scored at the epoch every other decode checkpoint
    # criterion would keep (``loss``, ``induced``, ``masked``), on the same trajectory. Never
    # ranks a fold.
    score_checkpoints: bool = False
    # T36's diagnostic (E75): the induced test cells also filled by re-masking passes, averaged, at
    # the run's checkpoint and at every other criterion's. Never ranks a fold.
    score_remask: bool = False
    # ``--export_gap_fills`` (tickets/mimic/01): each fold also writes its kept checkpoint's fill
    # for every gap of the table, training rows included, with the fold's partition. For a table
    # whose gaps have no truth, where a later reader judges the fills. Scores nothing.
    export_gap_fills: bool = False
    # ``--export_test_probabilities``: each classification fold also writes its kept model's
    # per-row test probabilities, so a threshold-free metric needs no retraining. Trains nothing differently.
    export_test_probabilities: bool = False
    # Programmatic only, set by a hyper-parameter search (ADR 0005): score the validation
    # split too, so the search ranks trials on it and never on the test split. No flag
    # reaches it, so an ordinary run never carries a validation score.
    score_search_objective: bool = False
    # Where the hyperparameters came from: "defaults", "override", or the
    # repository-relative path of the file that was loaded. Logged on every run as the
    # ``config_source`` param (ADR 0005, decision 5).
    config_source: str = "defaults"

    def __post_init__(self) -> None:
        if self.task not in TASK_NAMES:
            raise ValueError(
                f"Unknown task {self.task!r}; expected one of {', '.join(TASK_NAMES)}"
            )


class TrainingTracker(Protocol):
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log metrics at an optional training step."""
