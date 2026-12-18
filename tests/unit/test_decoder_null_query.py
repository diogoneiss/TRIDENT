"""Exploration key ``DECODER_MODE``: ``standard``, every run before it, and ``null_query``.

Under ``null_query`` a real gap is a [NULL]_j key, a cell hidden from the model is a [MASK] that no
attention ever reads, and one learned [QUERY]_j per column reads the encoder's output through a
cross-attention that never reads column j's own position. The guarantee tested here: no prediction
at any cell depends on anything shown at a [MASK] position, and a [NULL] target carries no value
(a gap has none; [NULL]_j is a per-column constant).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import src.training.runner as runner
from src.embedder import EncodedTable, EpochMasker, TabularEmbedder
from src.models import TridentDecoder
from src.training.config import complete_configuration
from src.training.decoding import (
    _decode_parameters,
    _gap_view,
    _remask_induced,
    _score_induced_missing,
    _ValidationGapScore,
    train_and_evaluate_decoder,
)
from src.training.imputation_metrics import mean_mode_baselines
from src.training.pretraining import train_pretrainer
from src.training.tracking import BufferedFoldTracker
from src.training.types import DatasetSpec, Hyperparameters, RuntimeOptions, TrainingRequest
from src.transformer import QueryDecoder, TabularTransformerEncoder
from src.utils import preprocess_table
from test_mae_encoder import _exploration
from test_training_decoding import _complete_frame, _dataset, _fold, _hyperparameters, _run

CPU = torch.device("cpu")
NULL_QUERY = {"EPOCHS_PRE": 0, "DECODE_GAP_TOKEN": "null", "DECODER_MODE": "null_query"}


def _table() -> pd.DataFrame:
    """Both kinds, interleaved in file order (num, cat, num, cat), with real gaps of both kinds."""
    stream = np.random.default_rng(0)
    frame = pd.DataFrame({
        "a": stream.normal(size=24), "c": stream.choice(["x", "y", "z"], 24),
        "b": stream.normal(size=24), "d": stream.choice(["p", "q"], 24),
    })
    frame.loc[[1, 4], "a"] = np.nan
    frame.loc[[2, 4], "c"] = np.nan
    frame.loc[7, "d"] = np.nan
    return frame


def _embedder(frame: pd.DataFrame) -> TabularEmbedder:
    categorical = [column for column in ("c", "d") if column in frame]
    numerical = [column for column in ("a", "b") if column in frame]
    return TabularEmbedder(frame, categorical, numerical, dimensao=8, hidden_dim=4, numerical_embedding="ple", ple_bins=4)


def _decoder(embedder: TabularEmbedder, mode: str, dropout: float = 0.0, **kwargs: object) -> TridentDecoder:
    transformer = TabularTransformerEncoder(d_model=8, nhead=2, num_layers=2, dim_feedforward=16, dropout=dropout, activation="gelu")
    return TridentDecoder(embedder, transformer, decoder_mode=mode, **kwargs)  # type: ignore[arg-type]


def _shown(frame: pd.DataFrame) -> pd.DataFrame:
    """Real gaps as [NULL]; cells of both kinds hidden as [MASK], and row 10 hidden whole."""
    shown = preprocess_table(frame.copy(), fine_tunning=True).astype(object)
    shown.loc[0, "a"] = "[MASK]"
    shown.loc[[3, 5], "c"] = "[MASK]"
    shown.loc[6, "b"] = "[MASK]"
    shown.loc[10, :] = "[MASK]"
    return shown


def _outputs(model: TridentDecoder, shown: EncodedTable, clean: EncodedTable) -> list[torch.Tensor]:
    filled = model.predict(shown)
    loss, _ = model(shown, clean)
    return [filled.categorical_ids, filled.numerical_values, filled.categorical_confidence, loss]


def _mask_tokens(frame: pd.DataFrame, embedder: TabularEmbedder) -> torch.Tensor:
    """(rows, 1 + C, 1): True where ``_shown`` puts a [MASK], read from the shown table (not from ``hidden_keys``, the
    code under test), in the embedder's token order: [CLS], then categorical, then numerical."""
    order = list(embedder.categorical_columns) + list(embedder.numerical_columns)
    shown = torch.tensor((_shown(frame)[order] == "[MASK]").to_numpy(dtype=bool))
    return torch.nn.functional.pad(shown, (1, 0)).unsqueeze(-1)


def _with_noise(model: TridentDecoder, shown: EncodedTable, clean: EncodedTable, noise: torch.Tensor, seed: int) -> list[torch.Tensor]:
    """``_outputs`` with ``noise`` (finite: 0 * inf would be NaN) added to every token the embedder emits."""
    handle = model.embedder.register_forward_hook(lambda module, args, output: output + noise)
    try:
        torch.manual_seed(seed)
        return _outputs(model, shown, clean)
    finally:
        handle.remove()


def _views(frame: pd.DataFrame, embedder: TabularEmbedder) -> tuple[EncodedTable, EncodedTable]:
    return embedder.encode(_shown(frame)), embedder.encode(preprocess_table(frame.copy(), fine_tunning=True))


def test_the_default_builds_draws_and_computes_what_it_did_before() -> None:
    frame = _table()
    torch.manual_seed(0)
    plain = TridentDecoder(_embedder(frame), TabularTransformerEncoder(d_model=8, nhead=2, num_layers=2, dim_feedforward=16, dropout=0.0))
    after_plain = torch.rand(1)
    torch.manual_seed(0)
    named = TridentDecoder(
        _embedder(frame), TabularTransformerEncoder(d_model=8, nhead=2, num_layers=2, dim_feedforward=16, dropout=0.0),
        decoder_mode="standard",
    )
    assert torch.equal(after_plain, torch.rand(1))
    assert list(plain.state_dict()) == list(named.state_dict())
    assert all(torch.equal(tensor, named.state_dict()[key]) for key, tensor in plain.state_dict().items())
    assert not hasattr(named, "query_decoder")
    shown, clean = _views(frame, plain.embedder)
    with torch.no_grad():
        for first, second in zip(_outputs(plain.eval(), shown, clean), _outputs(named.eval(), shown, clean)):
            assert torch.equal(first, second)


def test_null_query_builds_the_standard_model_first_then_its_query_decoder() -> None:
    frame = _table()
    torch.manual_seed(0)
    standard = _decoder(_embedder(frame), "standard")
    torch.manual_seed(0)
    null_query = _decoder(_embedder(frame), "null_query")
    assert all(torch.equal(tensor, null_query.state_dict()[key]) for key, tensor in standard.state_dict().items())
    assert {key.split(".")[0] for key in null_query.state_dict()} - {key.split(".")[0] for key in standard.state_dict()} == {"query_decoder"}
    with pytest.raises(ValueError):
        _decoder(_embedder(frame), "query")
    with pytest.raises(ValueError):
        mae = TabularTransformerEncoder(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, mode="mae")
        TridentDecoder(_embedder(frame), mae, decoder_mode="null_query")


@pytest.mark.parametrize("mode", ["null_query", "standard"])
@pytest.mark.parametrize("train", [False, True])
def test_nothing_shown_at_a_mask_token_reaches_any_prediction(mode: str, train: bool) -> None:
    """The leak test with teeth: whatever the embedder emits at a [MASK] position, every prediction
    (every cell, not only the hidden ones) and the loss are bit for bit the same under ``null_query``;
    under ``standard`` they move, so the check can fail. In train mode, dropout draws the same masks
    from the same seed, so the claim holds there too."""
    frame = _table()
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _decoder(embedder, mode, dropout=0.1 if train else 0.0)
    model.train(train)
    shown, clean = _views(frame, embedder)
    noise = torch.randn(len(frame), 5, 8) * 10 * _mask_tokens(frame, embedder)
    assert bool(noise.any())
    with torch.set_grad_enabled(train):
        before = _with_noise(model, shown, clean, torch.zeros_like(noise), seed=1)
        after = _with_noise(model, shown, clean, noise, seed=1)
    same = all(torch.equal(first, second) for first, second in zip(before, after))
    assert same == (mode == "null_query")


def test_the_model_still_reads_the_observed_cells() -> None:
    """A change at an observed cell does move the hidden cells' predictions: the context is read."""
    frame = _table()
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _decoder(embedder, "null_query").eval()
    shown, clean = _views(frame, embedder)
    moved = _shown(frame)
    moved.loc[[0, 3, 5, 6], "d"] = moved.loc[[0, 3, 5, 6], "d"].map({"p": "q", "q": "p"})
    with torch.no_grad():
        before = model.predict(shown)
        after = model.predict(embedder.encode(moved))
    assert not torch.equal(before.numerical_values[:, [0, 6]], after.numerical_values[:, [0, 6]])


def test_a_hidden_cells_true_value_never_reaches_its_prediction() -> None:
    """The literal check, true by construction in either mode: a [MASK] cell's value is discarded when
    it is encoded. Kept for the record; the test above is the one that can fail."""
    frame = _table()
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _decoder(embedder, "null_query").eval()
    other = frame.copy()
    other.loc[0, "a"] = 1e3
    other.loc[3, "c"] = "z" if frame.loc[3, "c"] != "z" else "x"
    with torch.no_grad():
        first, second = (model.predict(embedder.encode(_shown(table))) for table in (frame, other))
    assert torch.equal(first.numerical_values, second.numerical_values)
    assert torch.equal(first.categorical_ids, second.categorical_ids)


def test_a_real_gaps_true_value_never_reaches_its_fill() -> None:
    """The inference side of the literal check, true by construction: a gap is shown as [NULL]_j, a per-column
    constant, so the complete sibling's truth there moves the score but never a fill."""
    dataset, fold = _dataset(), _fold()
    features = dataset.frame.drop(columns=[dataset.label_column])
    torch.manual_seed(0)
    model = _decoder(TabularEmbedder(features, ["colour", "shape"], ["size", "weight"], dimensao=8, hidden_dim=4), "null_query").eval()
    test_frame = features.iloc[fold.test_indices].reset_index(drop=True)
    sibling = _complete_frame()
    other = sibling.copy()
    other["size"] = other["size"] + 100.0
    other["colour"] = other["colour"].map({"red": "blue", "blue": "green", "green": "red"})
    with torch.no_grad():
        first, second = (
            _score_induced_missing(model, dataset, test_frame, truth, fold.test_indices, CPU) for truth in (sibling, other)
        )
    assert len(first) and first["imputed"].tolist() == second["imputed"].tolist()
    assert first["actual"].tolist() != second["actual"].tolist()


def test_the_query_of_column_j_never_reads_position_j_nor_a_hidden_key() -> None:
    torch.manual_seed(0)
    like = TabularTransformerEncoder(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, dropout=0.0, activation="gelu").layers[0]
    module = QueryDecoder(3, like).eval()  # type: ignore[arg-type]
    # The encoder's own sizes ("same DIM and HEADS").
    assert (module.attention.embed_dim, module.attention.num_heads, module.ffn.layer1.out_features) == (8, 2, 16)
    assert isinstance(module.ffn.activation, torch.nn.GELU)
    memory = torch.randn(2, 4, 8)
    hidden = torch.zeros(2, 4, dtype=torch.bool)
    with torch.no_grad():
        base = module(memory, hidden)
        assert base.shape == (2, 3, 8)
        for column in range(3):
            moved = memory.clone()
            moved[:, 1 + column] += torch.randn(2, 8) * 10
            out = module(moved, hidden)
            others = [k for k in range(3) if k != column]
            assert torch.equal(out[:, column], base[:, column])
            assert not torch.allclose(out[:, others], base[:, others])
        hidden[0, 2] = True
        hidden[1, 1:] = True  # every column hidden: only [CLS] is left to read
        base = module(memory, hidden)
        moved = memory.clone()
        moved[hidden] += torch.randn(int(hidden.sum()), 8) * 10
        assert torch.equal(module(moved, hidden), base)
        assert torch.isfinite(base).all()


def test_the_gap_view_shows_every_gap_as_a_null_key_selected_in_embedder_order() -> None:
    """The induced cells under ``null_query``: every gap a [NULL] (a key, never hidden), and the cells to
    fill exactly the gaps, in the embedder's order (categorical, then numerical), not the file's."""
    frame = _table()
    embedder = _embedder(frame)
    gaps = torch.tensor(frame[["c", "d", "a", "b"]].isna().to_numpy())
    null_ids, mask_ids = embedder._gap_ids(CPU)
    null = _gap_view(embedder, frame, CPU, null=True)
    assert torch.equal(null.masked_positions, gaps)
    assert torch.equal((null.cat_indices == null_ids).t(), gaps[:, :2])
    assert torch.equal(null.null_flags.t(), gaps[:, 2:]) and not null.mask_flags.any()
    assert not embedder.hidden_keys(null).any()
    # The standard view, as every run before it: every gap a [MASK], hidden as a key under null_query.
    masked = _gap_view(embedder, frame, CPU, null=False)
    assert torch.equal(masked.masked_positions, gaps)
    assert torch.equal(embedder.hidden_keys(masked), torch.nn.functional.pad(gaps, (1, 0)))
    assert torch.equal((masked.cat_indices == mask_ids).t(), gaps[:, :2])


@pytest.mark.parametrize("columns", [["c"], ["a"]])
def test_a_table_with_every_cell_hidden_stays_finite(columns: list[str]) -> None:
    """One column, every cell hidden: the diagonal and the [MASK] keys leave each query [CLS] alone."""
    frame = _table()[columns].dropna().reset_index(drop=True)
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _decoder(embedder, "null_query")
    shown = embedder.encode(frame.astype(object).mask(frame.notna(), "[MASK]"))
    loss, _ = model(shown, embedder.encode(frame))
    loss.backward()
    assert torch.isfinite(loss) and float(loss.detach()) > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    with torch.no_grad():
        filled = model.eval().predict(shown)
    assert torch.isfinite(filled.numerical_values).all() and torch.isfinite(filled.categorical_confidence).all()


def test_eighty_percent_missing_with_empty_rows_and_hidden_rows_stays_finite() -> None:
    stream = np.random.default_rng(1)
    frame = _table()
    frame[["a", "b"]] = frame[["a", "b"]].mask(stream.random((24, 2)) < 0.8)
    frame[["c", "d"]] = frame[["c", "d"]].mask(stream.random((24, 2)) < 0.8)
    frame.loc[[0, 1], :] = np.nan  # rows with nothing shown
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _decoder(embedder, "null_query")
    # Half the observed cells hidden, and every observed cell of rows 10 and 11: rows left with gaps and [CLS] only.
    hide = frame.notna() & (pd.DataFrame(stream.random(frame.shape), columns=frame.columns) < 0.5)
    hide.loc[[10, 11], :] = frame.loc[[10, 11], :].notna()
    shown = preprocess_table(frame.copy(), fine_tunning=True).astype(object).mask(hide, "[MASK]")
    clean = embedder.encode(preprocess_table(frame.copy(), fine_tunning=True))
    loss, _ = model(embedder.encode(shown), clean)
    loss.backward()
    assert torch.isfinite(loss) and bool(hide.to_numpy().any())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    with torch.no_grad():
        filled = model.eval().predict(_gap_view(embedder, frame, CPU, null=True))
    assert torch.isfinite(filled.numerical_values).all() and torch.isfinite(filled.categorical_confidence).all()


def test_both_modes_give_the_same_shapes_and_null_query_heads_agree_batched_or_not() -> None:
    frame = _table()
    embedder = _embedder(frame)
    shown, clean = _views(frame, embedder)
    torch.manual_seed(0)
    standard = _decoder(embedder, "standard").eval()
    torch.manual_seed(0)
    per_column = _decoder(embedder, "null_query").eval()
    batched = _decoder(embedder, "null_query", batched_heads=True).eval()
    batched.load_state_dict(per_column.state_dict())
    with torch.no_grad():
        assert standard._encode(shown).shape == per_column._encode(shown).shape == (24, 4, 8)
        first, second = standard.predict(shown), per_column.predict(shown)
        for name in ("categorical_ids", "numerical_values", "categorical_confidence"):
            assert getattr(first, name).shape == getattr(second, name).shape
        # every column hides a cell in ``_shown``, so the batched path is the one taken
        (loss, parts), (batched_loss, batched_parts) = per_column(shown, clean), batched(shown, clean)
    assert torch.allclose(loss, batched_loss, atol=1e-6)
    assert parts.keys() == batched_parts.keys()


def test_the_key_is_a_configuration_key_with_its_values_checked() -> None:
    assert Hyperparameters().decoder_mode == "standard"
    assert Hyperparameters.from_mapping(NULL_QUERY).decoder_mode == "null_query"
    refusals = {
        "unknown mode": {"DECODER_MODE": "query"},
        "pre-training": {**NULL_QUERY, "EPOCHS_PRE": 300},
        "gaps as [MASK]": {**NULL_QUERY, "DECODE_GAP_TOKEN": "mask"},
        "mae encoder": {**NULL_QUERY, "ENCODER_MODE": "mae"},
        "C15 arm": {**NULL_QUERY, "C15_ARM": "A1"},
    }
    for values in refusals.values():
        with pytest.raises(ValueError):
            Hyperparameters.from_mapping(values)
    with pytest.raises(ValueError, match="EPOCHS_PRE=0"):
        Hyperparameters.from_mapping({**NULL_QUERY, "EPOCHS_PRE": 300})
    with pytest.raises(ValueError, match="DECODE_GAP_TOKEN=null"):
        Hyperparameters.from_mapping({**NULL_QUERY, "DECODE_GAP_TOKEN": "mask"})
    # B2 resolves DECODE_GAP_TOKEN mask from the task defaults, so the run must name null.
    assert _exploration(**NULL_QUERY, ENCODER_MODE="full").decode_gap_token == "null"
    values = Hyperparameters.from_mapping(NULL_QUERY)
    assert complete_configuration(values, "imputation")["DECODER_MODE"] == "null_query"
    assert "DECODER_MODE" not in complete_configuration(values, "classification")
    spec = importlib.util.spec_from_file_location("explore_cell", "scripts/explore/cell.py")
    assert spec is not None and spec.loader is not None
    cell = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cell)
    cell._check_keys({"DECODER_MODE": "null_query", "DECODE_GAP_TOKEN": "null"})  # exits on an unknown key


def test_classification_refuses_a_decoder_mode(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runner, "prepare_dataset", lambda spec: None)  # refused before any data is read
    request = TrainingRequest(
        dataset=DatasetSpec.from_name("toy_00nan", "class"),
        hyperparameters=Hyperparameters.from_mapping(NULL_QUERY),
        runtime=RuntimeOptions(output_dir=tmp_path / "results", metrics_dir=tmp_path / "metrics", tracking_enabled=False),
        seed=0, cv_folds=2, plot_losses=False, save_model=False, task="classification",
    )
    with pytest.raises(ValueError, match="DECODER_MODE"):
        runner.run_training(request)


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_the_query_decoder_is_trained_with_the_heads(scale: float) -> None:
    frame = _table()
    torch.manual_seed(0)
    model = _decoder(_embedder(frame), "null_query")
    groups = _decode_parameters(model, Hyperparameters.from_mapping({**NULL_QUERY, "DECODE_ENCODER_LR_SCALE": scale}))
    trained = [parameter for group in groups for parameter in (group["params"] if isinstance(group, dict) else [group])]
    heads = trained if scale == 1.0 else list(groups[0]["params"])  # type: ignore[index]
    assert {id(p) for p in model.query_decoder.parameters()} <= {id(p) for p in heads}


def _induced_cells_are_the_gaps(decoded: object, frame: pd.DataFrame) -> None:
    cells = decoded.scored_cells  # type: ignore[attr-defined]
    induced = cells[cells["population"] == "induced"]
    gaps = {(row, column) for column in frame.columns for row in np.flatnonzero(frame[column].isna().to_numpy())}
    assert set(zip(induced["row"], induced["column"])) == gaps
    assert {"masked", "induced"} <= set(cells["population"])


def test_a_small_null_query_decode_stage_trains_and_scores_every_population_on_the_cpu(monkeypatch) -> None:
    dataset = _dataset()
    values = _hyperparameters(**NULL_QUERY, EPOCHS_DECODE=3)
    outcome, _ = _run(
        dataset=dataset, hyperparameters=values, sibling=_complete_frame(),
        score_column_wise=True, score_remask=True, score_null_path=True, export_gap_fills=True,
    )
    assert outcome.model.decoder_mode == "null_query"
    assert np.isfinite(outcome.train_losses).all() and np.isfinite(outcome.validation_losses).all()
    cells = outcome.scored_cells
    assert np.isfinite(cells.loc[cells["kind"] == "numerical", "imputed"].to_numpy(dtype=float)).all()
    features = dataset.frame.drop(columns=[dataset.label_column])
    _induced_cells_are_the_gaps(outcome, features.iloc[_fold().test_indices].reset_index(drop=True))
    assert {"induced_column_wise", "induced_remask", "induced_null_token"} <= set(cells["population"])
    assert len(outcome.gap_fills) == int(features.isna().to_numpy().sum())
    # The null path asks the same cells the same way as the headline under null_query.
    headline = cells[cells["population"] == "induced"]["imputed"].to_numpy()
    assert list(headline) == list(cells[cells["population"] == "induced_null_token"]["imputed"].to_numpy())
    # ``_fill_gaps`` reads the gaps as the headline does: the test rows' exported fills are its imputations.
    fold = _fold()
    fills = outcome.gap_fills[outcome.gap_fills["split"] == "test"]
    fills = fills.assign(row=np.searchsorted(fold.test_indices, fills["row"].to_numpy()))
    induced = cells[cells["population"] == "induced"]
    paired = induced.merge(fills, on=["row", "column"], suffixes=("", "_fill"))
    assert len(paired) == len(induced) == len(fills)
    numerical = (paired["kind"] == "numerical").to_numpy()
    np.testing.assert_allclose(
        paired["imputed"][numerical].to_numpy(dtype=float), paired["imputed_fill"][numerical].to_numpy(dtype=float), rtol=1e-6
    )
    assert paired["imputed"][~numerical].tolist() == paired["imputed_fill"][~numerical].tolist()
    # ``_remask_induced`` keeps the gaps as [NULL] keys: forcing them through the [MASK] view moves its fills.
    remasked = cells[cells["population"] == "induced_remask"]["imputed"].tolist()
    model = outcome.model.eval()
    test_frame = features.iloc[fold.test_indices].reset_index(drop=True)
    args = (model, dataset, test_frame, _complete_frame(), fold.test_indices, CPU, values.mask_probability, 42, 1, "induced_remask")
    assert _remask_induced(*args)["imputed"].tolist() == remasked
    apply = EpochMasker.apply
    monkeypatch.setattr(EpochMasker, "apply", lambda self, hidden: model.embedder.gaps_as_mask(apply(self, hidden)))
    assert _remask_induced(*args)["imputed"].tolist() != remasked


def test_the_b2_shape_with_null_query_trains_through_both_stages_and_keeps_the_induced_epoch() -> None:
    """``cell.py <exp> <variant> <seed> config=v2 EPOCHS_PRE=0 EPOCHS_DECODE=750 DECODER_MODE=null_query
    DECODE_GAP_TOKEN=null``, small: v2's fold preprocessing, PLE, GELU and row masks."""
    values = _exploration(**NULL_QUERY, ENCODER_MODE="full", PLE_BINS=8, DECODE_CHECKPOINT="induced")
    assert (values.numerical_embedding, values.fold_preprocessing, values.decoder_mode) == ("ple", "fold", "null_query")
    dataset, fold = _dataset(), _fold()
    torch.manual_seed(0)
    pretraining = train_pretrainer(dataset, fold, values, CPU, BufferedFoldTracker())
    tracker = BufferedFoldTracker()
    decoded = train_and_evaluate_decoder(
        dataset=dataset, fold=fold, pretraining=pretraining, hyperparameters=values, device=CPU,
        tracker=tracker, seed=0, fold_ordinal=1, complete_sibling=_complete_frame(),
    )
    assert np.isfinite(decoded.train_losses).all() and np.isfinite(decoded.validation_losses).all()
    features = dataset.frame.drop(columns=[dataset.label_column])
    _induced_cells_are_the_gaps(decoded, features.iloc[fold.test_indices].reset_index(drop=True))
    assert np.isfinite(decoded.scored_cells["imputed"].loc[decoded.scored_cells["kind"] == "numerical"].to_numpy(dtype=float)).all()
    # The induced checkpoint's per-epoch score reads the validation gaps as [NULL] keys, as the headline does.
    model, validation = decoded.model.eval(), features.iloc[fold.validation_indices].reset_index(drop=True)
    baselines = mean_mode_baselines(features.iloc[fold.train_indices], dataset.numerical_columns, dataset.categorical_columns)
    score = _ValidationGapScore(model, dataset, validation, _complete_frame(), fold.validation_indices, baselines, CPU)
    expected = _gap_view(model.embedder, validation, CPU, null=True)
    assert bool(expected.masked_positions.any())
    assert torch.equal(score._hidden.masked_positions, expected.masked_positions)
    assert not model.embedder.hidden_keys(score._hidden).any()
