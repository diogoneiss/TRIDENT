"""TRIDENT v2 exploration keys: ``ACTIVATION`` (the encoder FFN's) and ``NUMERICAL_EMBEDDING``
(``linear``, the value MLP every run before them; ``ple``; ``periodic``)."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.embedder import TabularEmbedder
from src.training.decoding import train_and_evaluate_decoder
from src.training.pretraining import train_pretrainer
from src.training.tracking import BufferedFoldTracker
from pathlib import Path

from src.training.types import FoldSplit, Hyperparameters, PreparedDataset, task_defaults
from src.transformer import TabularTransformerEncoder
from src.utils import preprocess_table

NUMERICAL = ["x", "copy_of_x"]


def _dataset(rows: int = 96) -> PreparedDataset:
    x = np.random.default_rng(0).normal(size=rows)
    frame = pd.DataFrame({"sign": np.where(x > 0, "p", "n"), "x": x, "copy_of_x": x, "class": (x > 0).astype(int)})
    frame.loc[[5, 9], "x"] = np.nan  # real gaps
    return PreparedDataset(
        frame=frame, raw_numerical=frame[NUMERICAL].copy(), label_column="class", categorical_columns=["sign"],
        numerical_columns=NUMERICAL, label_classes=np.array([0, 1]), source_path=Path("toy_00nan.csv"),
        splits_path=Path("toy_split.json"), scaler=StandardScaler().fit(frame[NUMERICAL]),
    )


def _fold(rows: int = 96) -> FoldSplit:
    every = np.arange(rows)
    return FoldSplit(train_indices=every[:72], validation_indices=every[72:], test_indices=every[72:])


def _hyperparameters(**overrides: object) -> Hyperparameters:
    return Hyperparameters.from_mapping({
        "DIM": 16, "HIDDEN_DIM": 8, "HEADS": 2, "LAYERS": 1, "DIM_FEED": 32, "DROPOUT": 0.0, "BATCH": 32,
        "PROB_MASCARA": 0.3, "LR_PRE": 0.01, "LR_SCHEDULER": "constant", **overrides,
    })


def _frame() -> pd.DataFrame:
    stream = np.random.default_rng(0)
    frame = pd.DataFrame({"a": stream.normal(size=40), "b": stream.normal(size=40), "c": stream.choice(["x", "y"], 40)})
    frame.loc[3, "a"] = np.nan
    return frame


def _embedder(frame: pd.DataFrame, **kwargs: object) -> TabularEmbedder:
    return TabularEmbedder(frame, ["c"], ["a", "b"], dimensao=8, hidden_dim=4, **kwargs)


def test_the_defaults_build_and_draw_what_they_did_before() -> None:
    """Explicit ``linear``/``relu`` are the defaults: the same parameters, the same draws, the same outputs."""
    frame = _frame()
    torch.manual_seed(0)
    plain = (_embedder(frame), TabularTransformerEncoder(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, dropout=0.0))
    after_plain = torch.rand(1)
    torch.manual_seed(0)
    named = (
        _embedder(frame, numerical_embedding="linear", ple_bins=16),
        TabularTransformerEncoder(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, dropout=0.0, activation="relu"),
    )
    assert torch.equal(after_plain, torch.rand(1))
    for old, new in zip(plain, named):
        assert list(old.state_dict()) == list(new.state_dict())
        assert all(torch.equal(t, new.state_dict()[k]) for k, t in old.state_dict().items())
    assert not any("ple" in k or "periodic" in k or "projection" in k for k in plain[0].state_dict())
    assert isinstance(plain[1].layers[0].ffn.activation, nn.ReLU)
    encoded = plain[0].encode(preprocess_table(frame.copy(), fine_tunning=True))
    with torch.no_grad():
        assert torch.equal(plain[1].eval()(plain[0](encoded)), named[1].eval()(named[0](encoded)))


def test_gelu_changes_the_activation_only() -> None:
    torch.manual_seed(0)
    relu = TabularTransformerEncoder(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, dropout=0.0)
    torch.manual_seed(0)
    gelu = TabularTransformerEncoder(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, dropout=0.0, activation="gelu")
    assert isinstance(gelu.layers[0].ffn.activation, nn.GELU)
    assert all(torch.equal(t, gelu.state_dict()[k]) for k, t in relu.state_dict().items())
    x = torch.randn(2, 3, 8)
    assert not torch.allclose(relu.eval()(x), gelu.eval()(x))


def test_ple_edges_come_from_the_embedder_rows_and_a_constant_column_gets_one_bin() -> None:
    frame = _frame()
    frame["b"] = 2.5
    embedder = _embedder(frame, numerical_embedding="ple", ple_bins=4)
    observed = frame["a"].dropna().to_numpy()
    used = embedder.ple_bins_used.tolist()
    assert used == [4, 1]
    edges = np.append(embedder.ple_lower[0, :4].numpy(), embedder.ple_lower[0, 3].item() + embedder.ple_width[0, 3].item())
    np.testing.assert_allclose(edges, np.quantile(observed, np.linspace(0, 1, 5)), rtol=1e-5)
    assert torch.all(embedder.ple_width > 0)
    # Values past the edges still encode, finitely, through the first and last bins.
    wide = frame.copy()
    wide.loc[0, "a"], wide.loc[1, "a"] = -100.0, 100.0
    tokens = embedder(embedder.encode(preprocess_table(wide, fine_tunning=True)))
    assert torch.isfinite(tokens).all()


@pytest.mark.parametrize("kind", ["ple", "periodic"])
def test_masked_and_null_cells_read_their_special_tokens(kind: str) -> None:
    frame = _frame()
    embedder = _embedder(frame, numerical_embedding=kind)
    shown = preprocess_table(frame.copy(), fine_tunning=True)  # row 3's gap is [NULL]
    shown["a"] = shown["a"].astype(object)
    shown.loc[5, "a"] = "[MASK]"
    tokens = embedder(embedder.encode(shown))
    assert tokens.shape == (40, 4, 8)  # [CLS], c, a, b
    position = embedder.pos_embedding_layer.weight[2]
    assert torch.equal(tokens[5, 2], embedder.special_embeddings["a_mask"] + position)
    assert torch.equal(tokens[3, 2], embedder.special_embeddings["a_null"] + position)
    assert not torch.equal(tokens[6, 2], tokens[7, 2])


def test_the_stage_builds_the_named_encoder_and_ple_edges_see_only_the_fold_training_rows() -> None:
    """Through ``train_pretrainer``: finite losses with real gaps, and under ``FOLD_PREPROCESSING fold``
    the edges ignore the held-out rows (here pushed far above every training value)."""
    dataset = _dataset()
    fold = _fold()
    dataset.frame.loc[fold.validation_indices, "copy_of_x"] += 50.0
    for overrides in ({"ACTIVATION": "gelu"}, {"NUMERICAL_EMBEDDING": "ple", "FOLD_PREPROCESSING": "fold"}, {"NUMERICAL_EMBEDDING": "periodic"}):
        torch.manual_seed(0)
        outcome = train_pretrainer(
            dataset, fold, _hyperparameters(EPOCHS_PRE=2, **overrides), torch.device("cpu"), BufferedFoldTracker()
        )
        assert np.isfinite(outcome.train_losses).all() and np.isfinite(outcome.validation_losses).all(), overrides
        embedder = outcome.model.embedder
        if "ACTIVATION" in overrides:
            assert isinstance(outcome.model.transformer.layers[0].ffn.activation, nn.GELU)
        if overrides.get("NUMERICAL_EMBEDDING") == "ple":
            column = NUMERICAL.index("copy_of_x")
            top = embedder.ple_lower[column, -1] + embedder.ple_width[column, -1]
            training = dataset.frame["copy_of_x"].iloc[fold.train_indices]
            assert top.item() == pytest.approx(training.max(), rel=1e-5)


def test_periodic_frequencies_keep_their_normal_draw_through_the_stage_initialisation() -> None:
    """The stage's Xavier pass reaches Linear and Embedding only, so the frequencies stay N(0, 1)."""
    dataset = _dataset()
    torch.manual_seed(0)
    outcome = train_pretrainer(
        dataset, _fold(), _hyperparameters(EPOCHS_PRE=0, NUMERICAL_EMBEDDING="periodic"), torch.device("cpu"), BufferedFoldTracker()
    )
    torch.manual_seed(0)
    fresh = TabularEmbedder(dataset.frame.drop(columns=["class"]), ["sign"], NUMERICAL, dimensao=16, hidden_dim=8, numerical_embedding="periodic")
    assert torch.equal(fresh.periodic_frequencies, outcome.model.embedder.periodic_frequencies)
    assert fresh.periodic_frequencies.shape == (2, 16)
    with torch.no_grad():
        tokens = fresh(fresh.encode(preprocess_table(dataset.frame.drop(columns=["class"]), fine_tunning=True)))
    assert tokens.shape == (96, 4, 16) and torch.isfinite(tokens).all()


def test_the_keys_are_configuration_keys_with_their_values_checked() -> None:
    values = Hyperparameters.from_mapping({"ACTIVATION": "gelu", "NUMERICAL_EMBEDDING": "ple", "PLE_BINS": 8})
    assert (values.activation, values.numerical_embedding, values.ple_bins) == ("gelu", "ple", 8)
    assert Hyperparameters() == Hyperparameters.from_mapping({})
    for bad in ({"ACTIVATION": "silu"}, {"NUMERICAL_EMBEDDING": "plr"}, {"PLE_BINS": 0}):
        with pytest.raises(ValueError):
            Hyperparameters.from_mapping(bad)


@pytest.mark.parametrize("objective", ["embedding_normalized", "embedding_ema"])
@pytest.mark.parametrize("kind", ["ple", "periodic"])
def test_an_exploration_cell_configuration_trains_through_both_stages(kind: str, objective: str) -> None:
    """What ``scripts/explore/cell.py`` runs (the imputation defaults under ``configs/v2.json``), small: both
    stages finish with finite losses and finite fills on a table with real gaps."""
    v2 = json.loads(Path("configs/v2.json").read_text())
    values = Hyperparameters.from_mapping({
        **dict(task_defaults("imputation")), **v2, "DIM": 16, "HIDDEN_DIM": 8, "HEADS": 2, "LAYERS": 1,
        "DIM_FEED": 32, "BATCH": 32, "EPOCHS_PRE": 2, "EPOCHS_DECODE": 2, "PRETRAIN_OBJECTIVE": objective,
        "NUMERICAL_EMBEDDING": kind, "ACTIVATION": "gelu", "PLE_BINS": 8,
    })
    dataset, fold = _dataset(), _fold()
    torch.manual_seed(0)
    pretraining = train_pretrainer(dataset, fold, values, torch.device("cpu"), BufferedFoldTracker())
    decoded = train_and_evaluate_decoder(
        dataset=dataset, fold=fold, pretraining=pretraining, hyperparameters=values, device=torch.device("cpu"),
        tracker=BufferedFoldTracker(), seed=0, fold_ordinal=1,
    )
    assert np.isfinite(pretraining.train_losses).all() and np.isfinite(decoded.train_losses).all()
    assert np.isfinite(decoded.validation_losses).all()
    cells = decoded.scored_cells
    fills = cells.loc[cells["kind"] == "numerical", "imputed"].to_numpy(dtype=float)
    assert fills.size and np.isfinite(fills).all()
