"""T15 exploration key ``ENCODER_MODE`` (``full``, every run before it; ``mae``) and ``MAE_DECODER_LAYERS``."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.embedder import TabularEmbedder
from src.models import TridentDecoder, _contextual
from src.training.decoding import train_and_evaluate_decoder
from src.training.pretraining import train_pretrainer
from src.training.tracking import BufferedFoldTracker
from src.training.types import Hyperparameters, task_defaults
from src.transformer import TabularTransformerEncoder
from src.utils import preprocess_table
from tests.unit.test_arch_embed import _dataset, _embedder, _fold, _frame


def _encoder(**kwargs: object) -> TabularTransformerEncoder:
    return TabularTransformerEncoder(d_model=8, nhead=2, num_layers=2, dim_feedforward=16, dropout=0.0, **kwargs)


def _shown(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame with its gaps as [NULL] and a few cells hidden as [MASK], of both kinds."""
    shown = preprocess_table(frame.copy(), fine_tunning=True).astype(object)
    shown.loc[5, "a"] = "[MASK]"
    shown.loc[[6, 7], "c"] = "[MASK]"
    return shown


def test_the_default_builds_draws_and_computes_what_it_did_before() -> None:
    frame = _frame()
    torch.manual_seed(0)
    plain = (_embedder(frame), _encoder())
    after_plain = torch.rand(1)
    torch.manual_seed(0)
    named = (_embedder(frame), _encoder(mode="full", decoder_layers=3))
    assert torch.equal(after_plain, torch.rand(1))
    assert list(plain[1].state_dict()) == list(named[1].state_dict())
    assert all(torch.equal(t, named[1].state_dict()[k]) for k, t in plain[1].state_dict().items())
    assert not hasattr(named[1], "decoder_layers")
    encoded = plain[0].encode(_shown(frame))
    with torch.no_grad():
        before = plain[1].eval()(plain[0](encoded))
        assert torch.equal(before, _contextual(named[0], named[1].eval(), encoded))


def test_mae_builds_the_same_encoder_then_its_decoder() -> None:
    torch.manual_seed(0)
    full = _encoder()
    torch.manual_seed(0)
    mae = _encoder(mode="mae", decoder_layers=2)
    assert all(torch.equal(t, mae.state_dict()[k]) for k, t in full.state_dict().items())
    assert len(mae.decoder_layers) == 2
    with pytest.raises(ValueError):
        mae(torch.randn(2, 4, 8))  # no unobserved tokens given: refused, never run unmasked


def test_unobserved_marks_every_mask_and_null_token_and_never_cls() -> None:
    frame = _frame()
    embedder = _embedder(frame)
    encoded = embedder.encode(_shown(frame))
    unobserved = embedder.unobserved(encoded)
    assert unobserved.shape == (40, 4)  # [CLS], c, a, b
    expected = np.zeros((40, 4), dtype=bool)
    expected[[6, 7], 1] = True  # c [MASK]
    expected[[3, 5], 2] = True  # a [NULL], a [MASK]
    assert np.array_equal(unobserved.numpy(), expected)
    # The decode stage's [MASK] view of the gaps hides the same tokens.
    assert torch.equal(embedder.unobserved(embedder.gaps_as_mask(encoded)), unobserved)


@pytest.mark.parametrize("mode", ["full", "mae"])
def test_mae_encoder_layers_never_read_a_hidden_token(mode: str) -> None:
    """Changing what sits at the hidden positions leaves the encoder stage's output at the shown ones
    untouched under ``mae``, and changes it under ``full`` (so the check can fail)."""
    torch.manual_seed(0)
    encoder = _encoder(mode=mode).eval()
    stage: list[torch.Tensor] = []
    encoder.layers[-1].register_forward_hook(lambda module, args, output: stage.append(output))
    x = torch.randn(3, 5, 8)
    unobserved = torch.zeros(3, 5, dtype=torch.bool)
    unobserved[0, [1, 3]] = True
    unobserved[2, 1:] = True
    other = x.clone()
    other[unobserved] = torch.randn(int(unobserved.sum()), 8) * 5
    with torch.no_grad():
        first, second = (encoder(view, unobserved=unobserved if mode == "mae" else None) for view in (x, other))
    shown = ~unobserved
    if mode == "mae":
        assert torch.allclose(stage[0][shown], stage[1][shown], atol=1e-6, rtol=0)
        # The hidden positions come back as their (normed) input, which the decoder reads.
        assert not torch.allclose(first[shown], second[shown])
    else:
        assert not torch.allclose(stage[0][shown], stage[1][shown])


def test_a_row_with_every_key_hidden_stays_finite() -> None:
    torch.manual_seed(0)
    encoder = _encoder(mode="mae", final_norm="layer")
    unobserved = torch.ones(2, 4, dtype=torch.bool)
    unobserved[1, 0] = False
    output = encoder(torch.randn(2, 4, 8), unobserved=unobserved)
    assert torch.isfinite(output).all()


def test_eighty_percent_missing_with_empty_rows_fills_finitely() -> None:
    stream = np.random.default_rng(1)
    frame = _frame()
    frame[["a", "b"]] = frame[["a", "b"]].mask(stream.random((40, 2)) < 0.8)
    frame["c"] = frame["c"].mask(stream.random(40) < 0.8)
    frame.loc[[0, 1], :] = np.nan  # rows with nothing shown
    embedder = _embedder(frame)
    torch.manual_seed(0)
    decoder = TridentDecoder(embedder, _encoder(mode="mae", decoder_layers=2))
    shown = frame.mask(frame.isna(), "[MASK]")
    with torch.no_grad():
        filled = decoder.predict(embedder.encode(shown))
    assert torch.isfinite(filled.numerical_values).all()
    assert torch.isfinite(filled.categorical_confidence).all()


@pytest.mark.parametrize("categorical, numerical", [(["c"], []), ([], ["a", "b"])])
def test_tables_of_one_kind_only_run_through_mae(categorical: list[str], numerical: list[str]) -> None:
    frame = _frame()[categorical + numerical]
    frame.loc[[2, 4], categorical + numerical] = np.nan
    embedder = TabularEmbedder(frame, categorical, numerical, dimensao=8, hidden_dim=4)
    encoded = embedder.encode(frame.mask(frame.isna(), "[MASK]"))
    unobserved = embedder.unobserved(encoded)
    assert unobserved.shape == (40, 1 + len(categorical + numerical))
    assert np.array_equal(unobserved[:, 1:].numpy(), frame.isna().to_numpy())
    torch.manual_seed(0)
    with torch.no_grad():
        filled = TridentDecoder(embedder, _encoder(mode="mae")).predict(encoded)
    assert torch.isfinite(filled.numerical_values).all() and torch.isfinite(filled.categorical_confidence).all()


def test_the_keys_are_configuration_keys_with_their_values_checked() -> None:
    values = Hyperparameters.from_mapping({"ENCODER_MODE": "mae", "MAE_DECODER_LAYERS": 2})
    assert (values.encoder_mode, values.mae_decoder_layers) == ("mae", 2)
    assert (Hyperparameters().encoder_mode, Hyperparameters().mae_decoder_layers) == ("full", 1)
    for bad in ({"ENCODER_MODE": "masked"}, {"MAE_DECODER_LAYERS": 0}, {"ENCODER_MODE": "mae", "C15_ARM": "A2"}):
        with pytest.raises(ValueError):
            Hyperparameters.from_mapping(bad)
    spec = importlib.util.spec_from_file_location("explore_cell", "scripts/explore/cell.py")
    assert spec is not None and spec.loader is not None
    cell = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cell)
    cell._check_keys({"ENCODER_MODE": "mae", "MAE_DECODER_LAYERS": 2})  # exits on an unknown key


def _exploration(**overrides: object) -> Hyperparameters:
    """``scripts/explore/cell.py``'s configuration at the exploration base, small."""
    return Hyperparameters.from_mapping({
        **dict(task_defaults("imputation")), **json.loads(Path("configs/v2.json").read_text()),
        "DIM": 16, "HIDDEN_DIM": 8, "HEADS": 2, "LAYERS": 1, "DIM_FEED": 32, "BATCH": 32,
        "MASK_RULE": "row", "ACTIVATION": "gelu", "ENCODER_MODE": "mae", "EPOCHS_DECODE": 2, **overrides,
    })


@pytest.mark.parametrize(
    "overrides",
    [
        {"NUMERICAL_EMBEDDING": "linear"},
        {"NUMERICAL_EMBEDDING": "ple", "PLE_BINS": 8, "MAE_DECODER_LAYERS": 2, "ENCODER_FINAL_NORM": "layer"},
    ],
)
def test_the_decode_stage_trains_mae_without_pre_training(overrides: dict[str, object]) -> None:
    values = _exploration(EPOCHS_PRE=0, **overrides)
    dataset, fold = _dataset(), _fold()
    torch.manual_seed(0)
    pretraining = train_pretrainer(dataset, fold, values, torch.device("cpu"), BufferedFoldTracker())
    assert pretraining.model.transformer.mode == "mae"
    decoded = train_and_evaluate_decoder(
        dataset=dataset, fold=fold, pretraining=pretraining, hyperparameters=values, device=torch.device("cpu"),
        tracker=BufferedFoldTracker(), seed=0, fold_ordinal=1,
    )
    assert np.isfinite(decoded.train_losses).all() and np.isfinite(decoded.validation_losses).all()
    fills = decoded.scored_cells.loc[decoded.scored_cells["kind"] == "numerical", "imputed"].to_numpy(dtype=float)
    assert fills.size and np.isfinite(fills).all()


@pytest.mark.parametrize("objective", ["embedding", "value", "embedding_ema"])
def test_pre_training_objectives_run_through_mae(objective: str) -> None:
    values = _exploration(EPOCHS_PRE=2, PRETRAIN_OBJECTIVE=objective)
    assert values.pretraining_objective == objective
    torch.manual_seed(0)
    outcome = train_pretrainer(_dataset(), _fold(), values, torch.device("cpu"), BufferedFoldTracker())
    assert np.isfinite(outcome.train_losses).all() and np.isfinite(outcome.validation_losses).all()
