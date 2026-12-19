"""configs/b2.json is the B2 that E237 ran (ADR 0039): configs/v2.json with EPOCHS_PRE 0 and EPOCHS_DECODE 750."""

import json
from pathlib import Path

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
