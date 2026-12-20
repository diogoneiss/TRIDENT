from argparse import Namespace
import json
from pathlib import Path

import pytest

from src.training.config import (
    CONFIGURATION_FLAGS,
    build_training_parser,
    logged_hyperparameters,
    resolve_training_request,
    validate_parsed_args,
)
from src.training.types import DEFAULT_LR_SCHEDULER, Hyperparameters, RuntimeOptions, validation_objective_key


def test_legacy_namespace_uses_legacy_runtime_defaults() -> None:
    args = Namespace(
        dataset_name="vehicle_00nan",
        label_column="class",
        output_dir="results",
        seed=42,
        plot_losses=False,
        save_model=False,
        cv_folds=None,
    )

    request = resolve_training_request(args)

    assert request.runtime == RuntimeOptions(Path("results"), Path("metrics"), True)


def test_parser_exposes_runtime_options() -> None:
    args = build_training_parser().parse_args(
        ["--dataset_name", "vehicle_00nan", "--metrics_dir", "tmp/metrics", "--disable_mlflow"]
    )

    assert args.metrics_dir == "tmp/metrics"
    assert args.disable_mlflow is True


def test_legacy_namespace_accepts_hyperparameter_override() -> None:
    args = Namespace(dataset_name="vehicle_00nan", hyperparams_override={"DIM": 64})

    request = resolve_training_request(args)

    assert request.hyperparameters.dimension == 64


def test_parser_rejects_unknown_scheduler() -> None:
    with pytest.raises(SystemExit):
        build_training_parser().parse_args(
            ["--dataset_name", "vehicle_00nan", "--lr_scheduler", "linear"]
        )


def test_scheduler_defaults_to_legacy_when_flag_is_absent() -> None:
    args = build_training_parser().parse_args(["--dataset_name", "vehicle_00nan"])

    request = resolve_training_request(args)

    assert args.lr_scheduler is None
    assert request.hyperparameters.lr_scheduler == DEFAULT_LR_SCHEDULER == "cosine_legacy"


def test_scheduler_flag_overrides_hyperparameter_override_mapping() -> None:
    args = Namespace(
        dataset_name="vehicle_00nan",
        hyperparams_override={"DIM": 64, "LR_SCHEDULER": "plateau"},
        lr_scheduler="warmup_cosine",
    )

    request = resolve_training_request(args)

    assert request.hyperparameters.dimension == 64
    assert request.hyperparameters.lr_scheduler == "warmup_cosine"


def test_scheduler_flag_overrides_dataset_json_file(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_dir = tmp_path / "datasets" / "hiperparams" / "vehicle"
    config_dir.mkdir(parents=True)
    (config_dir / "vehicle_00nan.json").write_text(json.dumps({"DIM": 32, "LR_SCHEDULER": "cosine"}))

    from_file = resolve_training_request(Namespace(dataset_name="vehicle_00nan"))
    from_flag = resolve_training_request(
        Namespace(dataset_name="vehicle_00nan", lr_scheduler="constant")
    )

    assert from_file.hyperparameters.dimension == 32
    assert from_file.hyperparameters.lr_scheduler == "cosine"
    assert from_flag.hyperparameters.dimension == 32
    assert from_flag.hyperparameters.lr_scheduler == "constant"


def test_hyperparameters_reject_unknown_scheduler() -> None:
    with pytest.raises(ValueError, match="Unknown learning-rate scheduler"):
        Hyperparameters(lr_scheduler="linear")
    with pytest.raises(ValueError, match="Unknown learning-rate scheduler"):
        Hyperparameters.from_mapping({"LR_SCHEDULER": "linear"})


def test_mirroring_is_on_unless_a_run_asks_for_it_off() -> None:
    """ADR 0006, decision 4: default on by the user's explicit decision; ``--disable_mirror``
    and a tracking-disabled run both turn it off."""
    parser = build_training_parser()

    default = resolve_training_request(parser.parse_args(["--dataset_name", "vehicle_00nan"]))
    disabled = resolve_training_request(
        parser.parse_args(["--dataset_name", "vehicle_00nan", "--disable_mirror"])
    )
    untracked = resolve_training_request(
        parser.parse_args(["--dataset_name", "vehicle_00nan", "--disable_mlflow"])
    )

    assert default.runtime.mirror_runs is True
    assert disabled.runtime.mirror_runs is False
    assert untracked.runtime.mirror_runs is False
    assert resolve_training_request(Namespace(dataset_name="vehicle_00nan")).runtime.mirror_runs is True


def test_legacy_namespace_defaults_to_parent_tracking_without_extra_tags() -> None:
    request = resolve_training_request(Namespace(dataset_name="vehicle_00nan"))

    assert request.runtime.tracking_run_role == "parent"
    assert request.runtime.tracking_tags == {}


def test_legacy_namespace_accepts_programmatic_tracking_role_and_tags() -> None:
    args = Namespace(
        dataset_name="vehicle_00nan",
        mlflow_run_role="optuna_trial",
        mlflow_tags={"optuna_study_run_id": "abc"},
    )

    request = resolve_training_request(args)

    assert request.runtime.tracking_run_role == "optuna_trial"
    assert request.runtime.tracking_tags == {"optuna_study_run_id": "abc"}


def test_runtime_options_reject_unknown_tracking_role() -> None:
    with pytest.raises(ValueError, match="tracking run role"):
        RuntimeOptions(tracking_run_role="child")


def test_a_config_written_before_the_imputation_task_still_loads() -> None:
    """Every stored config predates the decode stage and must keep working untouched.

    These are the exact fifteen keys of datasets/hiperparams/vehicle/vehicle_00nan.json,
    which already lacks LR_SCHEDULER and loads today.
    """
    hyperparameters = Hyperparameters.from_mapping(
        {
            "DIM": 128, "HIDDEN_DIM": 16, "HEADS": 16, "LAYERS": 2, "DIM_FEED": 32,
            "DROPOUT": 0.2, "EPOCHS_PRE": 300, "BATCH": 256, "LR_PRE": 0.00034,
            "WEIGHT_DECAY_PRE": 0.005, "PROB_MASCARA": 0.5, "EPOCH_FINE": 150,
            "LR_FINE": 0.001, "WEIGHT_DECAY_FINE": 0.0019, "LABELS": 4,
        }
    )

    assert hyperparameters.dimension == 128
    assert hyperparameters.decode_epochs == 150
    assert hyperparameters.decode_learning_rate == 0.001
    assert hyperparameters.decode_weight_decay == 0.0019
    assert hyperparameters.lambda_num == 1.0
    assert hyperparameters.eval_mask_rate == 0.2
    assert hyperparameters.eval_mask_rates_extra == ()


def test_a_run_trains_classification_unless_it_is_asked_for_imputation() -> None:
    """Classification is what every run did before, so it is what a run does by default."""
    parser = build_training_parser()

    unasked = resolve_training_request(parser.parse_args(["--dataset_name", "vehicle_00nan"]))
    asked = resolve_training_request(
        parser.parse_args(["--dataset_name", "vehicle_00nan", "--task", "imputation"])
    )

    assert unasked.task == "classification"
    assert asked.task == "imputation"


def test_parser_rejects_unknown_task() -> None:
    with pytest.raises(SystemExit):
        build_training_parser().parse_args(
            ["--dataset_name", "vehicle_00nan", "--task", "regression"]
        )


def test_the_null_path_diagnostic_is_refused_without_the_imputation_task() -> None:
    """There is no decoder under classification, so there would be nothing to score.

    Refused when the arguments are read rather than hours later, mid-run.
    """
    parser = build_training_parser()
    with_classification = parser.parse_args(
        ["--dataset_name", "credit-g_20nan", "--score_null_path"]
    )
    with_imputation = parser.parse_args(
        ["--dataset_name", "credit-g_20nan", "--task", "imputation", "--score_null_path"]
    )

    with pytest.raises(SystemExit, match="score_null_path"):
        validate_parsed_args(with_classification)
    assert resolve_training_request(with_imputation).score_null_path is True


def test_the_column_wise_diagnostic_is_refused_without_the_imputation_task() -> None:
    """Like the null path: classification has no decoder, so nothing would be scored."""
    parser = build_training_parser()
    with_classification = parser.parse_args(
        ["--dataset_name", "credit-g_20nan", "--score_column_wise"]
    )
    with_imputation = parser.parse_args(
        ["--dataset_name", "credit-g_20nan", "--task", "imputation", "--score_column_wise"]
    )

    with pytest.raises(SystemExit, match="score_column_wise"):
        validate_parsed_args(with_classification)
    assert resolve_training_request(with_imputation).score_column_wise is True
    assert resolve_training_request(parser.parse_args(["--dataset_name", "credit-g_20nan"])).score_column_wise is False


def test_a_reduced_search_space_exists_only_for_imputation_until_someone_defines_it() -> None:
    """The reduced profile holds the shared knobs and samples the decode stage, so for
    classification it would sample a space no one has asked to run (ADR 0005, decision 1).

    Refused at parse time, like --score_null_path, rather than mid-study. Left unspecified,
    the flag stays unspecified so the study can resolve it per task.
    """
    parser = build_training_parser()
    with_classification = parser.parse_args(
        ["--dataset_name", "credit-g_20nan", "--search_space", "reduced"]
    )
    with_imputation = parser.parse_args(
        ["--dataset_name", "credit-g_20nan", "--task", "imputation", "--search_space", "reduced"]
    )
    unspecified = parser.parse_args(["--dataset_name", "credit-g_20nan"])

    with pytest.raises(SystemExit, match="search_space"):
        validate_parsed_args(with_classification)
    assert validate_parsed_args(with_imputation).search_space == "reduced"
    assert unspecified.search_space is None


def test_a_search_can_ask_a_request_for_its_validation_score_and_nothing_else_can() -> None:
    """Programmatic only, like the tracking role: no flag exists, so neither a command line
    nor a stored configuration can turn it on, and a run that does not mention it never
    scores its validation split (ADR 0005, decision 3).
    """
    parser = build_training_parser()
    plain = resolve_training_request(
        parser.parse_args(["--dataset_name", "credit-g_20nan", "--task", "imputation"])
    )
    asked = resolve_training_request(
        Namespace(dataset_name="credit-g_20nan", task="imputation", score_search_objective=True)
    )

    assert plain.score_search_objective is False
    assert asked.score_search_objective is True


def test_a_run_records_the_parameters_it_used_and_no_others() -> None:
    """A recorded parameter that did nothing misleads whoever reads the run later.

    An imputation run has no classifier, so the fine-tuning rates and the label count
    would describe nothing; a classification run has no decoder. Classification's own
    record is unchanged, so old and new runs still line up column for column.
    """
    parser = build_training_parser()
    classification = resolve_training_request(parser.parse_args(["--dataset_name", "credit-g_20nan"]))
    imputation = resolve_training_request(
        parser.parse_args(["--dataset_name", "credit-g_20nan", "--task", "imputation"])
    )

    for_classification = logged_hyperparameters(classification)
    for_imputation = logged_hyperparameters(imputation)

    assert set(for_classification) == {
        "DIM", "HIDDEN_DIM", "HEADS", "LAYERS", "DIM_FEED", "DROPOUT", "EPOCHS_PRE",
        "BATCH", "LR_PRE", "WEIGHT_DECAY_PRE", "PROB_MASCARA", "EPOCH_FINE", "LR_FINE",
        "WEIGHT_DECAY_FINE", "LABELS", "LR_SCHEDULER",
    }
    assert set(for_imputation) == {
        "DIM", "HIDDEN_DIM", "HEADS", "LAYERS", "DIM_FEED", "DROPOUT", "EPOCHS_PRE",
        "BATCH", "LR_PRE", "WEIGHT_DECAY_PRE", "PROB_MASCARA", "LR_SCHEDULER",
        "EPOCHS_DECODE", "LR_DECODE", "WEIGHT_DECAY_DECODE", "LAMBDA_NUM", "EVAL_MASK_RATE",
        "DECODE_PATIENCE", "DECODER_HEADS", "PRETRAIN_OBJECTIVE", "DECODE_GAP_TOKEN",
        "DECODE_CHECKPOINT", "DECODE_METRIC", "DECODE_CALIBRATION", "PRETRAIN_GAP_TOKEN", "ENCODER_FINAL_NORM",
        "DECODE_FREEZE_EPOCHS", "DECODE_ENCODER_LR_SCALE", "DECODE_MASK_WEIGHTING", "EMBEDDING_LOOKUP", "MIN_STEPS_PER_EPOCH", "TRAIN_ROWS",
        "DECODE_SW_WEIGHT", "DECODE_HUBER_DELTA", "MASK_RULE", "MASK_RATE_MIN", "MASK_RATE_MAX",
        "DECODE_SW_WEIGHT", "DECODE_HUBER_DELTA", "FOLD_PREPROCESSING",
        "ACTIVATION", "NUMERICAL_EMBEDDING", "PLE_BINS", "NUMERICAL_HEAD", "HL_BINS",
        "ACTIVATION", "NUMERICAL_EMBEDDING", "PLE_BINS", "ENCODER_MODE", "MAE_DECODER_LAYERS",
        "ROW_ATTENTION", "ROW_CONTEXT_SIZE",
    }


def test_a_single_cross_validation_fold_is_refused_with_a_way_forward() -> None:
    """Backlog B2: `--cv_folds 1` divided by zero several steps into the run.

    One fold is not cross-validation, and the validation ratio `build_folds` derives
    from it is `0.1 / (1 - 1/1)`. Refusing it when the arguments are read costs the
    user nothing, and the message names the mode they actually wanted: omitting the
    flag entirely runs the predefined split, which is the real single-split path.
    """
    parser = build_training_parser()
    single = parser.parse_args(["--dataset_name", "vehicle_00nan", "--cv_folds", "1"])
    two = parser.parse_args(["--dataset_name", "vehicle_00nan", "--cv_folds", "2"])
    predefined = parser.parse_args(["--dataset_name", "vehicle_00nan"])

    with pytest.raises(SystemExit, match="cv_folds"):
        validate_parsed_args(single)
    # The flag's legal values are untouched, and omitting it stays the split mode.
    assert validate_parsed_args(two).cv_folds == 2
    assert validate_parsed_args(predefined).cv_folds is None


def test_an_imputation_run_prefers_its_own_configuration_and_falls_back_to_the_shared_one(
    tmp_path, monkeypatch
) -> None:
    """The shared file names no task, so a promoted imputation configuration lives beside
    it under a task-keyed name (ADR 0005, decision 5).

    Imputation reads the task-keyed file first, then the shared one, then the defaults, so
    a variant with no promoted configuration behaves as it did before. Classification
    never reads the task-keyed file: that is the promise that promoting an imputation
    result cannot retune a classification run.
    """
    monkeypatch.chdir(tmp_path)
    config_dir = tmp_path / "datasets" / "hiperparams" / "vehicle"
    config_dir.mkdir(parents=True)
    shared = config_dir / "vehicle_00nan.json"
    task_keyed = config_dir / "vehicle_00nan.imputation.json"

    def request(task: str):
        return resolve_training_request(Namespace(dataset_name="vehicle_00nan", task=task))

    shared.write_text(json.dumps({"DIM": 32}))
    task_keyed.write_text(json.dumps({"DIM": 64}))
    assert request("imputation").hyperparameters.dimension == 64
    assert request("classification").hyperparameters.dimension == 32

    task_keyed.unlink()
    assert request("imputation").hyperparameters.dimension == 32
    assert request("classification").hyperparameters.dimension == 32

    shared.unlink()
    assert request("imputation").hyperparameters.dimension == 128
    assert request("classification").hyperparameters.dimension == 128


def test_every_request_says_where_its_configuration_came_from(tmp_path, monkeypatch) -> None:
    """A tuned run and a default run look alike in the store unless the run says which
    file it loaded, so the source travels on the request and is logged as a param.

    The path is relative to the repository and posix-style whatever the platform, so
    the same configuration reads the same in every store.
    """
    monkeypatch.chdir(tmp_path)
    config_dir = tmp_path / "datasets" / "hiperparams" / "vehicle"
    config_dir.mkdir(parents=True)

    assert resolve_training_request(Namespace(dataset_name="vehicle_00nan")).config_source == "defaults"

    (config_dir / "vehicle_00nan.json").write_text(json.dumps({"DIM": 32}))
    (config_dir / "vehicle_00nan.imputation.json").write_text(json.dumps({"DIM": 64}))
    classification = resolve_training_request(Namespace(dataset_name="vehicle_00nan"))
    imputation = resolve_training_request(Namespace(dataset_name="vehicle_00nan", task="imputation"))
    assert classification.config_source == "datasets/hiperparams/vehicle/vehicle_00nan.json"
    assert imputation.config_source == "datasets/hiperparams/vehicle/vehicle_00nan.imputation.json"

    # A programmatic override (an Optuna trial) wins over any file and says so.
    overridden = resolve_training_request(
        Namespace(dataset_name="vehicle_00nan", task="imputation", hyperparams_override={"DIM": 8})
    )
    assert overridden.config_source == "override"
    assert overridden.hyperparameters.dimension == 8


def test_the_search_objective_population_is_a_choice_only_imputation_offers() -> None:
    """A study may rank its trials by the validation split's induced gaps instead of its
    masked cells (ADR 0008). Classification ranks by macro F1 and has neither, so the flag
    is refused there at parse time; left unspecified it stays unspecified, and the study
    resolves it to the masked population every earlier study used.
    """
    parser = build_training_parser()
    with_classification = parser.parse_args(
        ["--dataset_name", "credit-g_20nan", "--search_objective", "induced"]
    )
    with_imputation = parser.parse_args(
        ["--dataset_name", "credit-g_20nan", "--task", "imputation", "--search_objective", "induced"]
    )
    unspecified = parser.parse_args(["--dataset_name", "credit-g_20nan"])

    with pytest.raises(SystemExit, match="search_objective"):
        validate_parsed_args(with_classification)
    assert validate_parsed_args(with_imputation).search_objective == "induced"
    assert unspecified.search_objective is None
    with pytest.raises(SystemExit):
        parser.parse_args(["--dataset_name", "credit-g_20nan", "--search_objective", "test"])


def test_classification_pretrains_on_the_embedding_target_unless_a_run_asks_for_another() -> None:
    """Every classification run before ADR 0011 regressed onto the clean embedding, so that
    stays its default (imputation's moved with ADR 0013).

    The flag wins over the configuration, as ``--lr_scheduler`` does, so one invocation can
    re-run any stored configuration under another objective.
    """
    parser = build_training_parser()
    classification = ["--dataset_name", "credit-g_20nan"]
    override = {"PRETRAIN_OBJECTIVE": "embedding_normalized"}

    default = resolve_training_request(parser.parse_args(classification))
    from_flag = resolve_training_request(
        parser.parse_args([*classification, "--pretrain_objective", "value"])
    )
    from_mapping = resolve_training_request(
        Namespace(dataset_name="credit-g_20nan", hyperparams_override=override)
    )
    flag_over_mapping = resolve_training_request(
        Namespace(
            dataset_name="credit-g_20nan", hyperparams_override=override, pretrain_objective="value"
        )
    )

    assert default.hyperparameters.pretraining_objective == "embedding"
    assert from_flag.hyperparameters.pretraining_objective == "value"
    assert from_mapping.hyperparameters.pretraining_objective == "embedding_normalized"
    assert flag_over_mapping.hyperparameters.pretraining_objective == "value"


def test_an_unknown_pretraining_objective_is_refused() -> None:
    with pytest.raises(SystemExit):
        build_training_parser().parse_args(
            ["--dataset_name", "vehicle_00nan", "--pretrain_objective", "contrastive"]
        )
    with pytest.raises(ValueError, match="Unknown pre-training objective"):
        Hyperparameters.from_mapping({"PRETRAIN_OBJECTIVE": "contrastive"})


def test_imputation_runs_share_the_baseline_cache_unless_told_not_to() -> None:
    """The cache lives at a fixed path under the checkout, never under a run's own output
    directory, which every study runner sets per cell."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation", "--output_dir", "cell/42"]

    shared = resolve_training_request(parser.parse_args(imputation))
    off = resolve_training_request(parser.parse_args([*imputation, "--no_baseline_cache"]))

    assert shared.runtime.baseline_cache_dir == Path("results") / "baseline_cache"
    assert off.runtime.baseline_cache_dir is None


def test_decode_patience_is_off_unless_an_imputation_run_asks_for_it() -> None:
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]

    default = resolve_training_request(parser.parse_args(imputation))
    from_flag = resolve_training_request(parser.parse_args([*imputation, "--decode_patience", "50"]))
    flag_over_mapping = resolve_training_request(
        Namespace(dataset_name="credit-g_20nan", hyperparams_override={"DECODE_PATIENCE": 20}, decode_patience=50)
    )

    assert default.hyperparameters.decode_patience == 0
    assert from_flag.hyperparameters.decode_patience == 50
    assert flag_over_mapping.hyperparameters.decode_patience == 50
    with pytest.raises(SystemExit, match="decode_patience"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--decode_patience", "5"]))
    with pytest.raises(ValueError, match="patience"):
        Hyperparameters(decode_patience=-1)


def test_decoder_heads_are_batched_unless_a_run_asks_for_the_per_column_path() -> None:
    """Batched by the user's decision of 2026-10-01 (ADR 0012); per_column reproduces earlier runs."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]

    default = resolve_training_request(parser.parse_args(imputation))
    per_column = resolve_training_request(parser.parse_args([*imputation, "--decoder_heads", "per_column"]))

    assert default.hyperparameters.decoder_heads == "batched"
    assert per_column.hyperparameters.decoder_heads == "per_column"
    with pytest.raises(SystemExit):
        parser.parse_args([*imputation, "--decoder_heads", "fused"])
    with pytest.raises(ValueError, match="decoder heads"):
        Hyperparameters.from_mapping({"DECODER_HEADS": "fused"})


def test_an_imputation_run_trains_the_configuration_e30_chose_unless_told_otherwise(
    tmp_path, monkeypatch
) -> None:
    """ADR 0013: where its configuration names no value, an imputation run pre-trains on the
    normalised embedding target, decodes for 450 epochs and follows the per-epoch cosine
    schedule, the configuration study E30 found never worse than the old one on any of the
    21 variants. Classification keeps the dataclass defaults, so it stays bit-identical.
    """
    monkeypatch.chdir(tmp_path)
    parser = build_training_parser()
    imputation = ["--dataset_name", "vehicle_00nan", "--task", "imputation"]

    default = resolve_training_request(parser.parse_args(imputation)).hyperparameters
    classification = resolve_training_request(
        parser.parse_args(["--dataset_name", "vehicle_00nan"])
    ).hyperparameters
    assert (default.pretraining_objective, default.decode_epochs, default.lr_scheduler) == (
        "embedding_normalized", 450, "cosine",
    )
    assert classification == Hyperparameters()

    # An override mapping (an Optuna trial, a study runner) gets the same values for every
    # key it leaves out, so a search holds a knob where a plain run would put it.
    overridden = resolve_training_request(
        Namespace(dataset_name="vehicle_00nan", task="imputation", hyperparams_override={"DIM": 64})
    ).hyperparameters
    assert (overridden.dimension, overridden.pretraining_objective, overridden.decode_epochs) == (
        64, "embedding_normalized", 450,
    )
    assert overridden.lr_scheduler == "cosine"

    # A value the file names wins over the task's default.
    config_dir = tmp_path / "datasets" / "hiperparams" / "vehicle"
    config_dir.mkdir(parents=True)
    (config_dir / "vehicle_00nan.imputation.json").write_text(json.dumps({"EPOCHS_DECODE": 200}))
    from_file = resolve_training_request(parser.parse_args(imputation)).hyperparameters
    assert (from_file.decode_epochs, from_file.pretraining_objective) == (200, "embedding_normalized")

    # The flags win over everything, so the old default stays one command away.
    old = resolve_training_request(
        parser.parse_args(
            [*imputation, "--pretrain_objective", "embedding", "--decode_epochs", "150",
             "--lr_scheduler", "cosine_legacy"]
        )
    ).hyperparameters
    assert (old.pretraining_objective, old.decode_epochs, old.lr_scheduler) == (
        "embedding", 150, "cosine_legacy",
    )
    with pytest.raises(SystemExit, match="decode_epochs"):
        validate_parsed_args(
            parser.parse_args(["--dataset_name", "vehicle_00nan", "--decode_epochs", "150"])
        )


def test_the_decode_stage_shows_gaps_as_mask_unless_a_run_asks_for_null() -> None:
    """ADR 0014: an imputation run shows a row's real gaps as [MASK] in the decode stage, the
    shape E32 found better on 11 of 21 variants and worse on none. ``--decode_gap_token null``
    is every run before it, one flag away; the flag is imputation's, and a mapping read without
    a task (the regression fixture) keeps the dataclass's ``null``."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]

    default = resolve_training_request(parser.parse_args(imputation))
    from_flag = resolve_training_request(parser.parse_args([*imputation, "--decode_gap_token", "mask"]))
    flag_over_mapping = resolve_training_request(
        Namespace(dataset_name="credit-g_20nan", task="imputation", hyperparams_override={"DECODE_GAP_TOKEN": "null"}, decode_gap_token="mask")
    )

    old = resolve_training_request(parser.parse_args([*imputation, "--decode_gap_token", "null"]))

    assert default.hyperparameters.decode_gap_token == "mask"
    assert old.hyperparameters.decode_gap_token == "null"
    assert from_flag.hyperparameters.decode_gap_token == "mask"
    assert flag_over_mapping.hyperparameters.decode_gap_token == "mask"
    assert Hyperparameters.from_mapping({}).decode_gap_token == "null"
    with pytest.raises(SystemExit, match="decode_gap_token"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--decode_gap_token", "mask"]))
    with pytest.raises(SystemExit):
        parser.parse_args([*imputation, "--decode_gap_token", "zero"])
    with pytest.raises(ValueError, match="gap token"):
        Hyperparameters.from_mapping({"DECODE_GAP_TOKEN": "zero"})


def test_the_selection_diagnostics_are_imputation_flags_and_off_unless_asked() -> None:
    """The induced checkpoint and the calibration are scored only when asked, and only where a
    decoder exists."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]
    for flag, field in (
        ("--score_induced_checkpoint", "score_induced_checkpoint"),
        ("--score_calibrated", "score_calibrated"),
        ("--score_masked_calibration", "score_masked_calibration"),
        ("--score_checkpoints", "score_checkpoints"),
        ("--score_remask", "score_remask"),
    ):
        assert getattr(resolve_training_request(parser.parse_args(imputation)), field) is False
        assert getattr(resolve_training_request(parser.parse_args([*imputation, flag])), field) is True
        with pytest.raises(SystemExit, match=flag.lstrip("-")):
            validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", flag]))


def test_the_decode_checkpoint_is_chosen_on_the_validation_gaps_unless_a_run_asks_for_the_loss() -> None:
    """ADR 0015: an imputation run keeps the decode epoch whose validation rows' own gaps score
    best, which E34 found better on 3 of 21 variants and worse on none. ``--decode_checkpoint
    loss`` is every run before it; a mapping read without a task keeps the dataclass's ``loss``,
    and classification has no decode stage to choose in."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]

    default = resolve_training_request(parser.parse_args(imputation)).hyperparameters
    old = resolve_training_request(parser.parse_args([*imputation, "--decode_checkpoint", "loss"])).hyperparameters

    assert default.decode_checkpoint == "induced"
    assert old.decode_checkpoint == "loss"
    assert Hyperparameters.from_mapping({}).decode_checkpoint == "loss"
    assert resolve_training_request(parser.parse_args(["--dataset_name", "credit-g_20nan"])).hyperparameters == Hyperparameters()
    with pytest.raises(SystemExit, match="decode_checkpoint"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--decode_checkpoint", "loss"]))
    # E43's deployable criterion, the fixed validation mask's score, is a choice a run can ask for.
    deployable = resolve_training_request(parser.parse_args([*imputation, "--decode_checkpoint", "masked"])).hyperparameters
    assert deployable.decode_checkpoint == "masked"
    with pytest.raises(SystemExit):
        parser.parse_args([*imputation, "--decode_checkpoint", "median"])
    with pytest.raises(ValueError, match="decode checkpoint"):
        Hyperparameters.from_mapping({"DECODE_CHECKPOINT": "median"})


def test_the_imputation_output_is_calibrated_by_the_missing_rate_unless_a_run_says_otherwise() -> None:
    """ADR 0027: imputation runs default to ``auto``, which the runner resolves by the table's
    measured missing rate. ``none`` is every run before it and the dataclass default, so a mapping
    read without a task keeps it, and classification has no output to calibrate."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]

    assert resolve_training_request(parser.parse_args(imputation)).hyperparameters.decode_calibration == "auto"
    for choice in ("none", "gaps"):
        asked = resolve_training_request(parser.parse_args([*imputation, "--decode_calibration", choice]))
        assert asked.hyperparameters.decode_calibration == choice
    assert Hyperparameters.from_mapping({}).decode_calibration == "none"
    assert resolve_training_request(parser.parse_args(["--dataset_name", "credit-g_20nan"])).hyperparameters == Hyperparameters()
    with pytest.raises(SystemExit, match="decode_calibration"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--decode_calibration", "gaps"]))
    with pytest.raises(SystemExit):
        parser.parse_args([*imputation, "--decode_calibration", "always"])
    with pytest.raises(ValueError, match="decode calibration"):
        Hyperparameters.from_mapping({"DECODE_CALIBRATION": "always"})


def test_the_decode_encoder_levers_are_imputation_flags_off_by_default() -> None:
    """E50: ``--decode_freeze_epochs`` and ``--decode_encoder_lr_scale`` default to every run
    before them (0 and 1.0), apply to imputation only, and refuse a negative freeze or a scale
    that is not positive."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]
    default = resolve_training_request(parser.parse_args(imputation)).hyperparameters
    assert (default.decode_freeze_epochs, default.decode_encoder_lr_scale) == (0, 1.0)
    asked = resolve_training_request(parser.parse_args([*imputation, "--decode_freeze_epochs", "100", "--decode_encoder_lr_scale", "0.1"]))
    assert (asked.hyperparameters.decode_freeze_epochs, asked.hyperparameters.decode_encoder_lr_scale) == (100, 0.1)
    for flag, value in (("--decode_freeze_epochs", "5"), ("--decode_encoder_lr_scale", "0.5")):
        with pytest.raises(SystemExit, match=flag.lstrip("-")):
            validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", flag, value]))
    with pytest.raises(ValueError, match="freeze"):
        Hyperparameters.from_mapping({"DECODE_FREEZE_EPOCHS": -1})
    with pytest.raises(ValueError, match="scale"):
        Hyperparameters.from_mapping({"DECODE_ENCODER_LR_SCALE": 0})


def test_the_sliced_wasserstein_weight_is_an_imputation_flag_off_by_default() -> None:
    """imputation-protocol/73: ``--decode_sw_weight`` defaults to 0.0 (no term), reaches the run when given, applies
    to imputation only, and refuses a negative or non-finite weight."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]
    assert resolve_training_request(parser.parse_args(imputation)).hyperparameters.decode_sw_weight == 0.0
    assert resolve_training_request(parser.parse_args([*imputation, "--decode_sw_weight", "0.3"])).hyperparameters.decode_sw_weight == 0.3
    assert Hyperparameters.from_mapping({"DECODE_SW_WEIGHT": 2}).decode_sw_weight == 2.0
    with pytest.raises(SystemExit, match="decode_sw_weight"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--decode_sw_weight", "0.3"]))
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="sliced Wasserstein weight"):
            Hyperparameters.from_mapping({"DECODE_SW_WEIGHT": bad})


def test_the_huber_delta_is_an_imputation_flag_off_by_default() -> None:
    """imputation-protocol/99: ``--decode_huber_delta`` defaults to 0.0 (the squared error), reaches the run when given,
    applies to imputation only, and refuses a negative or non-finite delta."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]
    assert resolve_training_request(parser.parse_args(imputation)).hyperparameters.decode_huber_delta == 0.0
    assert resolve_training_request(parser.parse_args([*imputation, "--decode_huber_delta", "0.1"])).hyperparameters.decode_huber_delta == 0.1
    assert Hyperparameters.from_mapping({"DECODE_HUBER_DELTA": 2}).decode_huber_delta == 2.0
    with pytest.raises(SystemExit, match="decode_huber_delta"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--decode_huber_delta", "0.1"]))
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Huber delta"):
            Hyperparameters.from_mapping({"DECODE_HUBER_DELTA": bad})


def test_pretraining_shows_gaps_as_null_unless_a_run_asks_for_mask() -> None:
    """``--pretrain_gap_token mask`` shows the real gaps as [MASK] to the pre-training stage.
    ``null`` is every run before it and stays the default for both tasks; pre-training is shared,
    so the flag is accepted for classification too, like ``--pretrain_objective``."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]
    classification = ["--dataset_name", "credit-g_20nan"]

    assert resolve_training_request(parser.parse_args(imputation)).hyperparameters.pretrain_gap_token == "null"
    assert resolve_training_request(parser.parse_args(classification)).hyperparameters == Hyperparameters()
    for args in (imputation, classification):
        asked = resolve_training_request(parser.parse_args([*args, "--pretrain_gap_token", "mask"]))
        assert asked.hyperparameters.pretrain_gap_token == "mask"
        assert validate_parsed_args(parser.parse_args([*args, "--pretrain_gap_token", "mask"])).pretrain_gap_token == "mask"
    with pytest.raises(SystemExit):
        parser.parse_args([*imputation, "--pretrain_gap_token", "zero"])
    with pytest.raises(ValueError, match="pre-training gap token"):
        Hyperparameters.from_mapping({"PRETRAIN_GAP_TOKEN": "zero"})


def test_the_encoder_has_no_final_norm_unless_a_run_asks_for_one() -> None:
    """``--encoder_final_norm layer`` closes the encoder with a LayerNorm (T03). ``none`` is
    every run before it and the default for both tasks; the encoder is shared, so the flag is
    accepted for classification too."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]
    classification = ["--dataset_name", "credit-g_20nan"]

    assert resolve_training_request(parser.parse_args(imputation)).hyperparameters.encoder_final_norm == "none"
    assert resolve_training_request(parser.parse_args(classification)).hyperparameters == Hyperparameters()
    for args in (imputation, classification):
        asked = parser.parse_args([*args, "--encoder_final_norm", "layer"])
        assert validate_parsed_args(asked).encoder_final_norm == "layer"
        assert resolve_training_request(asked).hyperparameters.encoder_final_norm == "layer"
    with pytest.raises(SystemExit):
        parser.parse_args([*imputation, "--encoder_final_norm", "rms"])
    with pytest.raises(ValueError, match="encoder final norm"):
        Hyperparameters.from_mapping({"ENCODER_FINAL_NORM": "rms"})


def test_the_decode_mask_weighting_is_an_imputation_flag_uniform_by_default() -> None:
    """E65: ``--decode_mask_weighting`` defaults to every run before it ("uniform"), takes
    "propensity", applies to imputation only, and refuses anything else."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]
    assert resolve_training_request(parser.parse_args(imputation)).hyperparameters.decode_mask_weighting == "uniform"
    asked = resolve_training_request(parser.parse_args([*imputation, "--decode_mask_weighting", "propensity"]))
    assert asked.hyperparameters.decode_mask_weighting == "propensity"
    with pytest.raises(SystemExit, match="decode_mask_weighting"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--decode_mask_weighting", "propensity"]))
    with pytest.raises(SystemExit):
        parser.parse_args([*imputation, "--decode_mask_weighting", "random"])
    with pytest.raises(ValueError, match="decode mask weighting"):
        Hyperparameters.from_mapping({"DECODE_MASK_WEIGHTING": "random"})


def test_the_mask_rule_is_an_imputation_flag_dynamic_by_default() -> None:
    """``--mask_rule`` defaults to every run before it ("dynamic"); its rates are applied together,
    so a pair above the default maximum resolves; it refuses bad bounds, propensity, and classification."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]
    default = resolve_training_request(parser.parse_args(imputation)).hyperparameters
    assert (default.mask_rule, default.mask_rate_min, default.mask_rate_max, default.row_mask_rates) == ("dynamic", 0.15, 0.75, None)
    asked = resolve_training_request(
        parser.parse_args([*imputation, "--mask_rule", "row", "--mask_rate_min", "0.8", "--mask_rate_max", "0.9"])
    ).hyperparameters
    assert asked.row_mask_rates == (0.8, 0.9)
    with pytest.raises(SystemExit, match="mask_rule"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--mask_rule", "row"]))
    with pytest.raises(SystemExit):
        parser.parse_args([*imputation, "--mask_rule", "random"])
    for low, high in ((0.0, 0.5), (0.6, 0.5), (0.2, 1.0)):
        with pytest.raises(ValueError, match="MASK_RATE_MIN"):
            Hyperparameters.from_mapping({"MASK_RATE_MIN": low, "MASK_RATE_MAX": high})
    with pytest.raises(ValueError, match="propensity"):
        Hyperparameters.from_mapping({"MASK_RULE": "row", "DECODE_MASK_WEIGHTING": "propensity"})


def test_the_embedding_lookup_is_an_imputation_flag_per_column_by_default() -> None:
    """T06: ``--embedding_lookup`` defaults to every run before it ("per_column"), takes "batched",
    applies to imputation only for now, and refuses anything else."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]
    assert resolve_training_request(parser.parse_args(imputation)).hyperparameters.embedding_lookup == "per_column"
    asked = resolve_training_request(parser.parse_args([*imputation, "--embedding_lookup", "batched"]))
    assert asked.hyperparameters.embedding_lookup == "batched"
    with pytest.raises(SystemExit, match="embedding_lookup"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--embedding_lookup", "batched"]))
    with pytest.raises(SystemExit):
        parser.parse_args([*imputation, "--embedding_lookup", "fused"])
    with pytest.raises(ValueError, match="embedding lookup"):
        Hyperparameters.from_mapping({"EMBEDDING_LOOKUP": "fused"})


def test_min_steps_per_epoch_is_an_imputation_flag_off_by_default() -> None:
    """T14: ``--min_steps_per_epoch`` defaults to every run before it (0), applies to imputation
    only, and refuses a negative count."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]
    assert resolve_training_request(parser.parse_args(imputation)).hyperparameters.min_steps_per_epoch == 0
    asked = resolve_training_request(parser.parse_args([*imputation, "--min_steps_per_epoch", "8"]))
    assert asked.hyperparameters.min_steps_per_epoch == 8
    with pytest.raises(SystemExit, match="min_steps_per_epoch"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--min_steps_per_epoch", "8"]))
    with pytest.raises(ValueError, match="minimum steps"):
        Hyperparameters.from_mapping({"MIN_STEPS_PER_EPOCH": -1})


def test_train_rows_is_an_imputation_flag_off_by_default() -> None:
    """mimic/15: ``--train_rows`` defaults to every run before it (0, every row), applies to
    imputation only, and refuses a negative count."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]
    assert resolve_training_request(parser.parse_args(imputation)).hyperparameters.train_rows == 0
    asked = resolve_training_request(parser.parse_args([*imputation, "--train_rows", "10000"]))
    assert asked.hyperparameters.train_rows == 10000
    with pytest.raises(SystemExit, match="train_rows"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--train_rows", "10000"]))
    with pytest.raises(ValueError, match="training-row cap"):
        Hyperparameters.from_mapping({"TRAIN_ROWS": -1})


def test_the_training_batch_shrinks_only_to_reach_the_minimum_steps() -> None:
    """T14: off keeps BATCH; on, a small table gets floor(rows / N) and so at least N steps, and a
    table with enough rows keeps BATCH."""
    from src.training.schedulers import batches_per_epoch, training_batch_size

    assert training_batch_size(640, 256, 0) == 256
    assert training_batch_size(640, 256, 8) == 80
    assert batches_per_epoch(640, training_batch_size(640, 256, 8)) == 8
    assert batches_per_epoch(645, training_batch_size(645, 256, 8)) >= 8
    assert training_batch_size(36000, 256, 8) == 256
    assert training_batch_size(5, 256, 8) == 1


def test_the_decode_metric_is_impute_score_unless_a_run_asks_for_the_distributional_one() -> None:
    """imputation-protocol/51: ``impute_score`` ranks the decode stage's selections on every run that
    does not ask (ADR 0025 decision 1); ``--decode_metric dist_score`` switches the checkpoint's
    score and a search's validation key, reaches a study's trials, and is imputation's alone."""
    parser = build_training_parser()
    imputation = ["--dataset_name", "credit-g_20nan", "--task", "imputation"]

    default = resolve_training_request(parser.parse_args(imputation)).hyperparameters
    asked = resolve_training_request(parser.parse_args([*imputation, "--decode_metric", "dist_score"])).hyperparameters

    assert (default.decode_metric, asked.decode_metric) == ("impute_score", "dist_score")
    assert Hyperparameters.from_mapping({"DECODE_METRIC": "dist_score"}).decode_metric == "dist_score"
    with pytest.raises(ValueError, match="decode metric"):
        Hyperparameters.from_mapping({"DECODE_METRIC": "energy"})
    with pytest.raises(SystemExit, match="decode_metric"):
        validate_parsed_args(parser.parse_args(["--dataset_name", "vehicle_00nan", "--decode_metric", "dist_score"]))
    assert "decode_metric" in CONFIGURATION_FLAGS
    assert validation_objective_key("induced") == "validation/impute/induced/impute_score"
    assert validation_objective_key("masked", "dist_score") == "validation/impute/masked/dist_score"
    assert Hyperparameters.from_mapping({"DECODE_METRIC": "impute_score_classcond"}).decode_metric == "impute_score_classcond"
    assert validation_objective_key("induced", "impute_score_classcond") == "validation/impute/induced/impute_score_classcond"
    with pytest.raises(ValueError, match="decode metric"):
        validation_objective_key("masked", "energy")
