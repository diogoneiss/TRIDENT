"""Every CLI flag, end to end, against a scratch MLflow store (T17).

A study's flag can pass every unit test and still crash a real run: study 04's cells trained five
folds and then failed while summarising them, because early stopping ends folds at different
epochs (fa38425). Each case here parses real arguments, runs ``train.main`` on a fabricated
two-type table for two folds of two epochs on the CPU, and checks only that the run finished,
recorded its flag and was mirrored. It reads no score.

A new flag either gets a case or an entry in ``EXEMPT`` with its reason;
``test_every_flag_is_covered_or_exempt`` fails otherwise.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from mlflow.tracking import MlflowClient

import train
from src.training.cli import parse_args
from src.training.config import build_training_parser

TABLE = "e2etoy"
VARIANT = f"{TABLE}_20nan"
ROWS = 120
TINY = {"DIM": 8, "HIDDEN_DIM": 4, "HEADS": 2, "LAYERS": 1, "DIM_FEED": 8, "EPOCHS_PRE": 2, "EPOCHS_DECODE": 2, "EPOCH_FINE": 2, "BATCH": 32}

# (case id, extra arguments, what the run must show). ``("tag", key, value)``: the parent's tag;
# ``("param", key, value)``: its parameter; ``("metrics",)``: metrics beyond the default run's;
# ``("file", glob)``: a file in the case's results or metrics directory; ``("no_mirror",)``: no mirror.
IMPUTATION_CASES: list[tuple[str, list[str], tuple[str, ...]]] = [
    ("lr_scheduler", ["--lr_scheduler", "warmup_cosine"], ("tag", "lr_scheduler", "warmup_cosine")),
    # study 04's crash: early stopping ends the two folds at different epochs
    ("decode_patience", ["--decode_patience", "1", "--decode_epochs", "6"], ("tag", "decode_patience", "1")),
    ("decode_freeze_epochs", ["--decode_freeze_epochs", "1", "--decode_epochs", "3"], ("tag", "decode_freeze_epochs", "1")),
    ("decode_encoder_lr_scale", ["--decode_encoder_lr_scale", "0.5"], ("tag", "decode_encoder_lr_scale", "0.5")),
    ("decode_sw_weight", ["--decode_sw_weight", "0.5"], ("tag", "decode_sw_weight", "0.5")),
    ("decode_huber_delta", ["--decode_huber_delta", "0.1"], ("tag", "decode_huber_delta", "0.1")),
    ("train_rows", ["--train_rows", "40"], ("tag", "train_rows", "40")),
    ("min_steps_per_epoch", ["--min_steps_per_epoch", "4"], ("tag", "min_steps_per_epoch", "4")),
    ("embedding_lookup", ["--embedding_lookup", "batched"], ("tag", "embedding_lookup", "batched")),
    ("decode_mask_weighting", ["--decode_mask_weighting", "propensity", "--mask_rule", "dynamic"], ("tag", "decode_mask_weighting", "propensity")),
    ("mask_rule", ["--mask_rule", "dynamic"], ("tag", "mask_rule", "dynamic")),
    ("mask_rate", ["--mask_rate_min", "0.2", "--mask_rate_max", "0.6"], ("param", "MASK_RATE_MAX", "0.6")),
    ("fold_preprocessing", ["--fold_preprocessing", "table"], ("tag", "fold_preprocessing", "table")),
    ("decode_epochs", ["--decode_epochs", "3"], ("param", "EPOCHS_DECODE", "3")),
    ("encoder_final_norm", ["--encoder_final_norm", "layer"], ("tag", "encoder_final_norm", "layer")),
    ("pretrain_gap_token", ["--pretrain_gap_token", "mask"], ("tag", "pretrain_gap_token", "mask")),
    ("decode_metric-dist", ["--decode_metric", "dist_score"], ("tag", "decode_metric", "dist_score")),
    ("decode_metric-classcond", ["--decode_metric", "impute_score_classcond"], ("tag", "decode_metric", "impute_score_classcond")),
    ("decode_metric-sw", ["--decode_metric", "sw_score"], ("tag", "decode_metric", "sw_score")),
    ("decode_checkpoint-loss", ["--decode_checkpoint", "loss"], ("tag", "decode_checkpoint", "loss")),
    ("decode_checkpoint-masked", ["--decode_checkpoint", "masked"], ("tag", "decode_checkpoint", "masked")),
    ("decode_calibration-gaps", ["--decode_calibration", "gaps"], ("tag", "decode_calibration", "gaps")),
    ("decode_calibration-none", ["--decode_calibration", "none"], ("tag", "decode_calibration", "none")),
    ("decode_gap_token", ["--decode_gap_token", "null"], ("tag", "decode_gap_token", "null")),
    ("decoder_heads", ["--decoder_heads", "per_column"], ("tag", "decoder_heads", "per_column")),
    ("pretrain_objective-embedding", ["--pretrain_objective", "embedding"], ("tag", "pretrain_objective", "embedding")),
    ("pretrain_objective-value", ["--pretrain_objective", "value"], ("tag", "pretrain_objective", "value")),
    ("pretrain_objective-ema", ["--pretrain_objective", "embedding_ema"], ("tag", "pretrain_objective", "embedding_ema")),
    ("score_null_path", ["--score_null_path"], ("metrics",)),
    ("score_column_wise", ["--score_column_wise"], ("metrics",)),
    ("score_induced_checkpoint", ["--score_induced_checkpoint", "--decode_checkpoint", "loss"], ("metrics",)),
    ("score_calibrated", ["--score_calibrated"], ("metrics",)),
    ("score_masked_calibration", ["--score_masked_calibration"], ("metrics",)),
    ("score_checkpoints", ["--score_checkpoints"], ("metrics",)),
    ("score_remask", ["--score_remask"], ("metrics",)),
    ("export_gap_fills", ["--export_gap_fills"], ("file", "**/*gap_fill*")),
    ("no_baseline_cache", ["--no_baseline_cache"], ("tag", "baseline_cache", "off")),
    ("disable_mirror", ["--disable_mirror"], ("no_mirror",)),
    ("plot_losses", ["--plot_losses"], ("file", "**/decode_losses_fold_*.png")),
    ("save_model", ["--save_model"], ("file", "**/final_model_fold_*.pt")),
]

# Classification-only flags.
CLASSIFICATION_CASES: list[tuple[str, list[str], tuple[str, ...]]] = [
    ("default-classification", [], ("tag", "task", "classification")),
    ("export_test_probabilities", ["--export_test_probabilities"], ("file", "**/test_probabilities_fold_*.npz")),
]

COVERED = {
    "--dataset_name", "--task", "--seed", "--cv_folds", "--output_dir", "--metrics_dir",
    *(argument for _, extra, _ in IMPUTATION_CASES + CLASSIFICATION_CASES for argument in extra if argument.startswith("--")),
}
EXEMPT = {
    "--all": "a driver over every dataset; each of its runs is one of the runs above",
    "--limit": "a driver option of --all",
    "--nan_level": "a driver option of --all",
    "--label_column": "the label's name; every case reads it from the default",
    "--disable_mlflow": "no store to check; test_training_tracking covers the disabled tracker",
    "--use_optuna": "Optuna studies: test_opt_tracking.py",
    "--n_trials": "Optuna studies: test_opt_tracking.py",
    "--retrain_best": "Optuna studies: test_opt_tracking.py",
    "--promote_best": "Optuna studies: test_opt_tracking.py",
    "--search_space": "Optuna studies: test_opt_tracking.py",
    "--search_objective": "Optuna studies: test_opt_tracking.py",
    "--classification_search_objective": "Optuna studies: test_opt_tracking.py",
}


def _fabricate(root: Path) -> None:
    """Three numerical and two categorical columns, binary label: a complete table and its row-aligned 20% gap sibling."""
    rng = np.random.default_rng(0)
    full = pd.DataFrame({
        "a": rng.normal(size=ROWS), "b": rng.normal(size=ROWS), "c": rng.normal(size=ROWS),
        "k": rng.choice(["x", "y", "z"], ROWS), "m": rng.choice(["p", "q"], ROWS),
        "class": rng.choice(["yes", "no"], ROWS),
    })
    gaps = full.copy()
    for column in "abckm":
        gaps.loc[rng.random(ROWS) < 0.2, column] = np.nan
    tables = root / "datasets" / "processed_datasets" / TABLE
    tables.mkdir(parents=True)
    full.to_csv(tables / f"{TABLE}_00nan.csv", index=False)
    gaps.to_csv(tables / f"{VARIANT}.csv", index=False)
    (root / "datasets" / "categorical_columns").mkdir(parents=True)
    (root / "datasets" / "categorical_columns" / f"{TABLE}.txt").write_text("k,m")
    configs = root / "datasets" / "hiperparams" / TABLE
    configs.mkdir(parents=True)
    for name in (f"{VARIANT}.imputation.json", f"{VARIANT}.json"):
        (configs / name).write_text(json.dumps(TINY))


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """One scratch checkout for the module: the table, its configurations and a SQLite store, all
    under a temporary directory the runs are started from; CUDA hidden so every case runs alike."""
    root = tmp_path_factory.mktemp("end_to_end")
    _fabricate(root)
    previous = mlflow.get_tracking_uri()
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        patch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(root / 'mlflow.db').as_posix()}")
        patch.delenv("TRIDENT_DATASETS_ROOT", raising=False)
        patch.setattr(torch.cuda, "is_available", lambda: False)
        yield root
        while mlflow.active_run() is not None:
            mlflow.end_run()
    mlflow.set_tracking_uri(previous)


def _run(root: Path, case: str, task: str, extra: list[str]) -> tuple[mlflow.entities.Run, list[Path]]:
    """Run one case and return its parent (the source, not the mirror) and its own output directories.
    The baseline cache stays shared (results/baseline_cache, whatever --output_dir says)."""
    outputs = [root / "results" / case, root / "metrics" / case]
    arguments = ["--dataset_name", VARIANT, "--task", task, "--cv_folds", "2", "--seed", "1",
                 "--output_dir", str(outputs[0]), "--metrics_dir", str(outputs[1]), *extra]
    train.main(parse_args(arguments))  # what train.py's __main__ does, validation included
    client = MlflowClient()
    experiments = [e.experiment_id for e in client.search_experiments()]
    parents = client.search_runs(
        experiments,
        f"tags.run_role = 'parent' and tags.is_mirror = 'false' and tags.task = '{task}'",
        order_by=["attributes.start_time DESC"], max_results=1,
    )
    running = client.search_runs(experiments, "attributes.status = 'RUNNING'")
    assert not running, [r.info.run_id for r in running]
    assert parents and parents[0].info.status == "FINISHED"
    return parents[0], outputs


def _mirrors(run_id: str) -> int:
    client = MlflowClient()
    experiments = [e.experiment_id for e in client.search_experiments()]
    return len(client.search_runs(experiments, f"tags.source_run_id = '{run_id}'"))


@pytest.fixture(scope="module")
def default_metrics(workspace: Path) -> set[str]:
    run, _ = _run(workspace, "default-imputation", "imputation", [])
    assert _mirrors(run.info.run_id) == 1
    return set(run.data.metrics)


CASES = [(c, "imputation", e, x) for c, e, x in IMPUTATION_CASES] + [(c, "classification", e, x) for c, e, x in CLASSIFICATION_CASES]


@pytest.mark.parametrize(("case", "task", "extra", "expect"), CASES, ids=[c for c, _, _, _ in CASES])
def test_each_flag_runs_end_to_end_and_is_recorded(
    workspace: Path, default_metrics: set[str], case: str, task: str, extra: list[str], expect: tuple[str, ...]
) -> None:
    run, outputs = _run(workspace, case, task, extra)
    kind = expect[0]
    if kind == "tag":
        assert run.data.tags.get(expect[1]) == expect[2]
    elif kind == "param":
        assert run.data.params.get(expect[1]) == expect[2]
    elif kind == "metrics":
        assert set(run.data.metrics) - default_metrics, "the flag added no metric"
    elif kind == "file":
        assert any(any(d.glob(expect[1])) for d in outputs), f"no {expect[1]} under {outputs}"
    if kind == "no_mirror":
        assert _mirrors(run.info.run_id) == 0
    else:
        assert _mirrors(run.info.run_id) == 1


def test_the_cli_refuses_a_flag_on_the_wrong_task() -> None:
    with pytest.raises(SystemExit, match="requires --task classification"):
        parse_args(["--dataset_name", VARIANT, "--task", "imputation", "--export_test_probabilities"])


def test_every_flag_is_covered_or_exempt() -> None:
    flags = {a.option_strings[0] for a in build_training_parser()._actions if a.option_strings and a.dest != "help"}
    assert not COVERED & set(EXEMPT), COVERED & set(EXEMPT)
    missing = flags - COVERED - set(EXEMPT)
    assert not missing, f"give these flags a case in IMPUTATION_CASES or a reason in EXEMPT: {sorted(missing)}"
    assert not (set(EXEMPT) - flags), f"EXEMPT names flags the parser no longer has: {sorted(set(EXEMPT) - flags)}"
