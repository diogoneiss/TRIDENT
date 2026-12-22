"""The named configurations of ADR 0039. configs/b2.json is the B2 that E237 ran, configs/v2.json with EPOCHS_PRE 0 and
EPOCHS_DECODE 750, and the imputation task's defaults; v1 and v2 resolve to what E236 ran whatever the defaults are."""

import json
from argparse import Namespace
from pathlib import Path

from src.training.config import resolve_training_request
from src.training.types import Hyperparameters, task_defaults

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _resolve(mapping: dict[str, object]) -> Hyperparameters:
    return Hyperparameters.from_mapping({**task_defaults("imputation"), **mapping})  # as config.py's override path


def test_b2_resolves_to_e237s_command() -> None:
    v2 = json.loads((CONFIGS / "v2.json").read_text())
    b2 = json.loads((CONFIGS / "b2.json").read_text())
    assert b2 == {**v2, "EPOCHS_PRE": 0, "EPOCHS_DECODE": 750}
    assert _resolve(b2) == _resolve({**v2, "EPOCHS_PRE": 0, "EPOCHS_DECODE": 750})
    hp = _resolve(b2)
    assert (hp.decode_checkpoint, hp.decode_calibration, hp.fold_preprocessing, hp.mask_rule) == (
        "loss", "none", "fold", "row")
    assert (hp.numerical_embedding, hp.ple_bins, hp.activation, hp.numerical_head, hp.encoder_mode) == (
        "ple", 16, "gelu", "mse", "full")
    assert (hp.pretraining_epochs, hp.decode_epochs, hp.decode_gap_token) == (0, 750, "mask")


def test_a_plain_imputation_run_trains_b2_on_every_table() -> None:
    b2 = _resolve(json.loads((CONFIGS / "b2.json").read_text()))
    assert _resolve({}) == b2
    # Variants that read a promoted file of their own until 2026-12-22, and one that never did.
    for variant in ("letter_20nan", "pendigits_probit_60nan", "spambase_20nan", "kr-vs-kp_20nan", "vehicle_60nan"):
        request = resolve_training_request(Namespace(dataset_name=variant, task="imputation"))
        assert (request.config_source, request.hyperparameters) == ("defaults", b2)


def test_v1_and_v2_do_not_move_with_the_defaults() -> None:
    """The imputation task defaults E236 ran over, before B2 became them."""
    before = {"PRETRAIN_OBJECTIVE": "embedding_normalized", "EPOCHS_DECODE": 450, "LR_SCHEDULER": "cosine",
              "DECODE_GAP_TOKEN": "mask", "DECODE_CHECKPOINT": "induced", "DECODE_CALIBRATION": "auto"}
    v1 = {"DECODE_CHECKPOINT": "loss", "DECODE_CALIBRATION": "none", "FOLD_PREPROCESSING": "fold"}  # v1.json as E236 read it
    assert _resolve(json.loads((CONFIGS / "v1.json").read_text())) == Hyperparameters.from_mapping({**before, **v1})
    v2 = json.loads((CONFIGS / "v2.json").read_text())
    assert _resolve(v2) == Hyperparameters.from_mapping({**before, **v2})
