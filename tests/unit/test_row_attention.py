"""Exploration key ``ROW_ATTENTION``: ``none``, every run before it, ``axial_context`` and ``axial_context_ungated``.

Under ``axial_context`` each query row, after the first encoder layer, reads the same token position of a set of
training-fold context rows through ``CrossRowAttention``; a context row unobserved at a position is not a key there.
The guarantees tested here: rows of a query batch never read each other, a training batch never reads itself, a
hidden cell's truth never reaches a prediction, and nothing shown at a context row's gap is read.

Every leak test opens both residual gates first: at their initial 0 the module is the identity, and every leak
test would pass vacuously. The ungated mode has none to open. Every test runs under both modes. Each "exactly 0.0" assertion is paired with a control showing the same harness moves.
"""

import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import src.training.decoding as decoding
import src.transformer
import src.training.runner as runner
from src.embedder import EncodedTable, TabularEmbedder
from src.models import TridentDecoder
from src.training.config import complete_configuration
from src.training.decoding import _batch_context, _score_induced_missing, train_and_evaluate_decoder
from src.training.pretraining import train_pretrainer
from src.training.tracking import BufferedFoldTracker
from src.training.types import DatasetSpec, Hyperparameters, RuntimeOptions, TrainingRequest, task_defaults
from src.transformer import CrossRowAttention, TabularTransformerEncoder
from src.utils import preprocess_table
from test_training_decoding import _complete_frame, _dataset, _fold, _hyperparameters, _pretrained, _run

CPU = torch.device("cpu")
GATED, UNGATED = "axial_context", "axial_context_ungated"
AXIAL: dict[str, object] = {"EPOCHS_PRE": 0, "ROW_ATTENTION": GATED}


@pytest.fixture(params=[GATED, UNGATED], autouse=True)
def mode(request, monkeypatch) -> str:
    """The mode ``AXIAL`` and ``_decoder`` build in this test."""
    monkeypatch.setitem(AXIAL, "ROW_ATTENTION", request.param)
    return str(request.param)


def _table(rows: int = 24, seed: int = 0) -> pd.DataFrame:
    """Both kinds, interleaved in file order (num, cat, num, cat), with real gaps of both kinds."""
    stream = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "a": stream.normal(size=rows), "c": stream.choice(["x", "y", "z"], rows),
        "b": stream.normal(size=rows), "d": stream.choice(["p", "q"], rows),
    })
    frame.loc[[1, 4], "a"] = np.nan
    frame.loc[[2, 4], "c"] = np.nan
    frame.loc[7, "d"] = np.nan
    return frame


def _embedder(frame: pd.DataFrame) -> TabularEmbedder:
    return TabularEmbedder(frame, ["c", "d"], ["a", "b"], dimensao=8, hidden_dim=4, numerical_embedding="ple", ple_bins=4)


def _decoder(embedder: TabularEmbedder, mode: str | None = None, dropout: float = 0.0, **kwargs: object) -> TridentDecoder:
    transformer = TabularTransformerEncoder(d_model=8, nhead=2, num_layers=2, dim_feedforward=16, dropout=dropout, activation="gelu")
    return TridentDecoder(embedder, transformer, row_attention=mode or AXIAL["ROW_ATTENTION"], **kwargs)  # type: ignore[arg-type]


def _open(model: TridentDecoder) -> TridentDecoder:
    if not model.row_attention.gated:
        assert not any("gate" in name for name, _ in model.row_attention.named_parameters())
        return model
    with torch.no_grad():
        model.row_attention.attention_gate.fill_(1.0)
        model.row_attention.ffn_gate.fill_(1.0)
    return model


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    return preprocess_table(frame.copy(), fine_tunning=True)


def _encode(embedder: TabularEmbedder, frame: pd.DataFrame) -> EncodedTable:
    """Real gaps as [NULL], nothing hidden on purpose: a context row as the decode stage shows one."""
    return embedder.encode(_clean(frame))


def _hidden(frame: pd.DataFrame) -> pd.DataFrame:
    """Real gaps as [NULL]; cells of both kinds hidden as [MASK]."""
    shown = _clean(frame).astype(object)
    shown.loc[0, "a"] = "[MASK]"
    shown.loc[[3, 5], "c"] = "[MASK]"
    shown.loc[6, "b"] = "[MASK]"
    return shown


def _predictions(model: TridentDecoder, data: EncodedTable, context: EncodedTable | None = None, seed: int = 1) -> list[torch.Tensor]:
    torch.manual_seed(seed)
    filled = model.predict(data, row_context=context)
    return [filled.categorical_ids, filled.numerical_values, filled.categorical_confidence]


def _perturb_row(frame: pd.DataFrame, row: int) -> pd.DataFrame:
    """Every observed cell of ``row`` moved: a number by 1e3, a category to another class."""
    moved = frame.copy()
    for column in ("a", "b"):
        if pd.notna(moved.loc[row, column]):
            moved.loc[row, column] = moved.loc[row, column] + 1e3
    for column, classes in (("c", ["x", "y", "z"]), ("d", ["p", "q"])):
        if pd.notna(moved.loc[row, column]):
            moved.loc[row, column] = classes[(classes.index(moved.loc[row, column]) + 1) % len(classes)]
    return moved


# ---------------------------------------------------------------------------------------------------- T0: config


def test_the_keys_are_configuration_keys_with_their_values_checked(mode: str) -> None:
    assert (Hyperparameters().row_attention, Hyperparameters().row_context_size) == ("none", 512)
    values = Hyperparameters.from_mapping({**AXIAL, "ROW_CONTEXT_SIZE": 64})
    assert (values.row_attention, values.row_context_size) == (mode, 64)
    for refused in ({"ROW_ATTENTION": "axial"}, {"ROW_CONTEXT_SIZE": 0}, {**AXIAL, "ENCODER_MODE": "mae"}):
        with pytest.raises(ValueError):
            Hyperparameters.from_mapping(refused)
    with pytest.raises(ValueError, match="EPOCHS_PRE=0"):
        Hyperparameters.from_mapping({**AXIAL, "EPOCHS_PRE": 300})
    assert complete_configuration(values, "imputation")["ROW_ATTENTION"] == mode
    assert complete_configuration(values, "imputation")["ROW_CONTEXT_SIZE"] == 64
    assert "ROW_ATTENTION" not in complete_configuration(values, "classification")
    spec = importlib.util.spec_from_file_location("explore_cell", "scripts/explore/cell.py")
    assert spec is not None and spec.loader is not None
    cell = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cell)
    cell._check_keys({"ROW_ATTENTION": mode, "ROW_CONTEXT_SIZE": 64})  # exits on an unknown key


def test_classification_refuses_row_attention(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runner, "prepare_dataset", lambda spec: None)  # refused before any data is read
    request = TrainingRequest(
        dataset=DatasetSpec.from_name("toy_00nan", "class"),
        hyperparameters=Hyperparameters.from_mapping(AXIAL),
        runtime=RuntimeOptions(output_dir=tmp_path / "results", metrics_dir=tmp_path / "metrics", tracking_enabled=False),
        seed=0, cv_folds=2, plot_losses=False, save_model=False, task="classification",
    )
    with pytest.raises(ValueError, match="ROW_ATTENTION"):
        runner.run_training(request)


def test_the_model_refuses_an_unknown_mode_a_mae_encoder_and_an_unset_context(mode: str) -> None:
    frame = _table()
    with pytest.raises(ValueError):
        _decoder(_embedder(frame), "axial")
    mae = TabularTransformerEncoder(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, mode="mae")
    with pytest.raises(ValueError):
        TridentDecoder(_embedder(frame), mae, row_attention=mode)
    model = _decoder(_embedder(frame))
    data = _encode(model.embedder, frame)
    with pytest.raises(ValueError, match="set_row_context"):
        model.eval().predict(data)
    # Training never falls back to the bank, which could hold the batch's own rows.
    model.set_row_context(data)
    with pytest.raises(ValueError, match="outside the batch"):
        model.train()(data, data)
    with pytest.raises(ValueError):
        _decoder(_embedder(frame), "none").set_row_context(data)


def test_the_decode_stage_refuses_a_batch_that_leaves_no_context_row() -> None:
    with pytest.raises(ValueError, match="BATCH"):
        _run(hyperparameters=_hyperparameters(**AXIAL, BATCH=32))  # 18 training rows: one batch holds them all


# ---------------------------------------------------------------------------------------------------- T1: none


def test_the_default_builds_draws_and_computes_what_it_did_before() -> None:
    frame = _table()
    torch.manual_seed(0)
    plain = TridentDecoder(_embedder(frame), TabularTransformerEncoder(d_model=8, nhead=2, num_layers=2, dim_feedforward=16, dropout=0.0))
    after_plain = torch.rand(1)
    torch.manual_seed(0)
    named = TridentDecoder(
        _embedder(frame), TabularTransformerEncoder(d_model=8, nhead=2, num_layers=2, dim_feedforward=16, dropout=0.0),
        row_attention="none",
    )
    assert torch.equal(after_plain, torch.rand(1))
    assert list(plain.state_dict()) == list(named.state_dict())
    assert all(torch.equal(tensor, named.state_dict()[key]) for key, tensor in plain.state_dict().items())
    assert not hasattr(named, "row_attention")
    shown, clean = plain.embedder.encode(_hidden(frame)), _encode(plain.embedder, frame)
    with torch.no_grad():
        for first, second in zip(_predictions(plain.eval(), shown), _predictions(named.eval(), shown)):
            assert torch.equal(first, second)
        assert torch.equal(plain(shown, clean)[0], named(shown, clean)[0])


def test_axial_builds_the_none_model_first_and_with_closed_gates_computes_what_it_computes(mode: str) -> None:
    """Pins the layer split: pre_norm, layers[0], the cross-row step, layers[1:], final_norm. Ungated, the step acts
    from initialisation; with its two output layers at 0 it is the identity too."""
    frame = _table()
    torch.manual_seed(0)
    plain = _decoder(_embedder(frame), "none").eval()
    torch.manual_seed(0)
    axial = _decoder(_embedder(frame)).eval()
    assert all(torch.equal(tensor, axial.state_dict()[key]) for key, tensor in plain.state_dict().items())
    assert {key.split(".")[0] for key in axial.state_dict()} - {key.split(".")[0] for key in plain.state_dict()} == {"row_attention"}
    shown, clean = plain.embedder.encode(_hidden(frame)), _encode(plain.embedder, frame)
    context = _encode(axial.embedder, _table(seed=3))
    axial.set_row_context(context)
    with torch.no_grad():
        if mode == UNGATED:
            assert not torch.equal(_predictions(plain, shown)[1], _predictions(axial, shown, context)[1])
            for tensor in (axial.row_attention.out.weight, axial.row_attention.ffn.layer2.weight, axial.row_attention.ffn.layer2.bias):
                tensor.zero_()
        for explicit in (context, None):
            for first, second in zip(_predictions(plain, shown), _predictions(axial, shown, explicit)):
                assert torch.equal(first, second)
            assert torch.equal(plain(shown, clean)[0], axial(shown, clean, row_context=explicit)[0])


# ---------------------------------------------------------------------------------------------------- T2: induction


def _check_rows_never_read_each_other(train: bool) -> None:
    frame = _table()
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _open(_decoder(embedder, dropout=0.1 if train else 0.0)).train(train)
    context = _encode(embedder, _table(rows=12, seed=5))
    model.set_row_context(context)
    explicit = context if train else None
    moved_row = 9
    with torch.set_grad_enabled(train):
        before = _predictions(model, embedder.encode(_hidden(frame)), explicit)
        after = _predictions(model, embedder.encode(_hidden(_perturb_row(frame, moved_row))), explicit)
    others = [row for row in range(len(frame)) if row != moved_row]
    for first, second in zip(before, after):
        assert torch.equal(first[:, others], second[:, others])
    assert not torch.equal(before[1][:, moved_row], after[1][:, moved_row])  # the moved row itself does move


@pytest.mark.parametrize("train", [False, True])
def test_a_query_row_never_reads_another_query_row(train: bool) -> None:
    _check_rows_never_read_each_other(train)


def test_the_context_is_read() -> None:
    """The control: one observed cell of one context row moves some query prediction."""
    frame = _table()
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _open(_decoder(embedder)).eval()
    context_frame = _table(rows=12, seed=5)
    shown = embedder.encode(_hidden(frame))
    with torch.no_grad():
        before = _predictions(model, shown, _encode(embedder, context_frame))
        context_frame.loc[0, "b"] = context_frame.loc[0, "b"] + 5.0
        after = _predictions(model, shown, _encode(embedder, context_frame))
    assert not torch.equal(before[1], after[1])


def _noise_at_context(model: TridentDecoder, query: EncodedTable, context: EncodedTable, where: torch.Tensor) -> list[list[torch.Tensor]]:
    """Predictions without, then with, noise added after the first layer at the context positions ``where`` (Bc, 1 + C)."""
    noise = torch.randn(len(context), where.shape[1], model.embedder.dimensao) * 10 * where.unsqueeze(-1)
    outputs = []
    for added in (torch.zeros_like(noise), noise):
        handle = model.transformer.layers[0].register_forward_hook(
            lambda module, args, output, added=added: output + added if output.shape[0] == len(context) else output
        )
        try:
            with torch.no_grad():
                outputs.append(_predictions(model, query, context))
        finally:
            handle.remove()
    return outputs


def test_the_context_cls_is_never_blocked_and_is_read() -> None:
    frame = _table()
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _open(_decoder(embedder)).eval()
    context = _encode(embedder, _table(rows=12, seed=5))
    assert not model.embedder.unobserved(context)[:, 0].any()
    cls = torch.zeros(len(context), 5, dtype=torch.bool)
    cls[:, 0] = True
    before, after = _noise_at_context(model, embedder.encode(_hidden(frame)), context, cls)
    assert not all(torch.equal(first, second) for first, second in zip(before, after))


def test_the_bank_cache_never_outlives_the_weights() -> None:
    """Evaluation caches the bank's first-layer states; after a weight change it reads fresh ones, as an explicit
    context (which bypasses the cache) does."""
    frame = _table()
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _open(_decoder(embedder)).eval()
    bank = _encode(embedder, _table(rows=12, seed=5))
    model.set_row_context(bank)
    query = embedder.encode(_hidden(frame))
    other = {key: tensor + 0.5 if tensor.is_floating_point() else tensor for key, tensor in model.state_dict().items()}
    with torch.no_grad():
        cached = _predictions(model, query)  # fills the cache
        model.train()
        for parameter in model.transformer.layers[0].parameters():
            parameter.add_(0.5)
        model.eval()
        moved = _predictions(model, query)
        assert not all(torch.equal(first, second) for first, second in zip(cached, moved))
        for first, second in zip(moved, _predictions(model, query, bank)):
            assert torch.equal(first, second)
        model.load_state_dict(other)
        for first, second in zip(_predictions(model, query), _predictions(model, query, bank)):
            assert torch.equal(first, second)


# ---------------------------------------------------------------------------------------------------- T3: targets


def _check_a_hidden_truth_never_reaches_a_prediction() -> None:
    """A training batch's hidden cell: changing its truth changes the loss (it is a target) and no prediction."""
    frame = _table()
    embedder = _embedder(frame)  # fitted once: a refit on the changed frame would move every PLE bin, leak or not
    torch.manual_seed(0)
    model = _open(_decoder(embedder)).eval()
    batch = np.arange(8)
    changed = frame.copy()
    changed.loc[0, "a"] = changed.loc[0, "a"] + 1e3  # row 0's ``a`` is hidden in ``_hidden``
    outputs = []
    for table in (frame, changed):
        context = _batch_context(_encode(embedder, table), np.random.default_rng(7), batch, size=len(table))
        shown = embedder.encode(_hidden(table).iloc[batch].reset_index(drop=True))
        clean = _encode(embedder, table.iloc[batch].reset_index(drop=True))
        with torch.no_grad():
            outputs.append((_predictions(model, shown, context), model(shown, clean, row_context=context)[0]))
    (first, first_loss), (second, second_loss) = outputs
    for one, other in zip(first, second):
        assert torch.equal(one, other)
    assert not torch.equal(first_loss, second_loss)


def test_a_hidden_cells_truth_never_reaches_any_prediction() -> None:
    _check_a_hidden_truth_never_reaches_a_prediction()


def _recorded_contexts(
    monkeypatch, size: int
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[EncodedTable], list[EncodedTable]]:
    """Each training step's (batch, context rows drawn), the context table it read, and the evaluation bank."""
    records: list[tuple[np.ndarray, np.ndarray]] = []
    contexts: list[EncodedTable] = []
    banks: list[EncodedTable] = []
    draw, read = decoding._context_rows, decoding._batch_context

    def recorder(generator: np.random.Generator, rows: int, batch: np.ndarray, size: int) -> np.ndarray:
        picked = draw(generator, rows, batch, size)
        records.append((batch.copy(), picked.copy()))
        return picked

    def reader(view: EncodedTable, generator: np.random.Generator, batch: np.ndarray, size: int) -> EncodedTable:
        contexts.append(read(view, generator, batch, size))
        return contexts[-1]

    real_bank = TridentDecoder.set_row_context
    monkeypatch.setattr(decoding, "_context_rows", recorder)
    monkeypatch.setattr(decoding, "_batch_context", reader)
    monkeypatch.setattr(TridentDecoder, "set_row_context", lambda self, bank: (banks.append(bank), real_bank(self, bank))[1])
    _run(hyperparameters=_hyperparameters(**AXIAL, BATCH=8, ROW_CONTEXT_SIZE=size))
    return records, contexts, banks


def _check_disjoint(records: list[tuple[np.ndarray, np.ndarray]], size: int, rows: int) -> None:
    assert records
    for batch, picked in records:
        assert not set(batch.tolist()) & set(picked.tolist())
        assert len(picked) == min(size, rows - len(batch)) == len(set(picked.tolist()))
        assert picked.min() >= 0 and picked.max() < rows


@pytest.mark.parametrize("size", [5, 100])
def test_a_training_batch_never_reads_its_own_rows(monkeypatch, size: int) -> None:
    records, contexts, banks = _recorded_contexts(monkeypatch, size)
    rows = len(_fold().train_indices)  # 18; batches of 8, 8 and 2
    assert len(records) == len(contexts) == 3 * 3  # every step of the three epochs
    _check_disjoint(records, size, rows)
    dataset = _dataset()
    features = dataset.frame.drop(columns=[dataset.label_column])
    embedder = _pretrained(dataset).model.embedder
    train_view = _encode(embedder, features.iloc[_fold().train_indices].reset_index(drop=True))
    # Each step's context: the drawn training rows exactly as stored, no cell hidden on purpose (only real gaps unobserved).
    for (_, picked), context in zip(records, contexts):
        assert torch.equal(_flat(context), _flat(train_view)[picked])
        assert torch.equal(embedder.unobserved(context), embedder.unobserved(train_view)[picked])
    # The evaluation bank: training rows, as many as asked for (or all), each once.
    (bank,) = banks
    assert len(bank) == min(size, rows)
    candidates = _flat(train_view)
    assert all(bool((candidates == row).all(1).any()) for row in _flat(bank))


def _flat(table: EncodedTable) -> torch.Tensor:
    return torch.cat([table.cat_indices.t().float(), torch.nan_to_num(table.num_values.t(), nan=-9.0)], 1)


# ---------------------------------------------------------------------------------------------------- T4: mutations


def _check_no_gap_of_a_context_row_is_read() -> None:
    """Noise added after the first layer at every context position showing a [MASK] or [NULL], read from the context
    frame itself (not from ``unobserved``, the code under test), moves no prediction."""
    frame = _table()
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _open(_decoder(embedder)).eval()
    context_frame = _table(rows=12, seed=5)
    context_frame.loc[[0, 3], "b"] = np.nan
    context_frame.loc[[1, 5], "d"] = np.nan
    shown = _clean(context_frame)
    context = embedder.encode(shown)
    order = ["c", "d", "a", "b"]
    gaps = torch.nn.functional.pad(torch.tensor(shown[order].isin(["[NULL]", "[MASK]"]).to_numpy()), (1, 0))
    assert bool(gaps.any())
    for first, second in zip(*_noise_at_context(model, embedder.encode(_hidden(frame)), context, gaps)):
        assert torch.equal(first, second)


def test_nothing_shown_at_a_context_rows_gap_is_read() -> None:
    _check_no_gap_of_a_context_row_is_read()


def test_mutation_unmasked_context_gaps_are_caught(monkeypatch) -> None:
    real = TridentDecoder._context_states

    def unmasked(self: TridentDecoder, context: EncodedTable | None) -> tuple[torch.Tensor, torch.Tensor]:
        states, blocked = real(self, context)
        return states, torch.zeros_like(blocked)

    monkeypatch.setattr(TridentDecoder, "_context_states", unmasked)
    with pytest.raises(AssertionError):
        _check_no_gap_of_a_context_row_is_read()


def test_mutation_a_batch_reading_itself_is_caught(monkeypatch) -> None:
    monkeypatch.setattr(
        decoding, "_context_rows", lambda generator, rows, batch, size: generator.choice(rows, size=min(size, rows), replace=False)
    )
    with pytest.raises(AssertionError):
        _check_a_hidden_truth_never_reaches_a_prediction()
    records, _, _ = _recorded_contexts(monkeypatch, 100)
    with pytest.raises(AssertionError):
        _check_disjoint(records, 100, len(_fold().train_indices))


def test_mutation_query_rows_reading_each_other_is_caught(monkeypatch) -> None:
    real = CrossRowAttention.forward

    def leaky(self: CrossRowAttention, query: torch.Tensor, context: torch.Tensor, blocked: torch.Tensor) -> torch.Tensor:
        open_rows = torch.zeros(query.shape[0], query.shape[1], dtype=torch.bool)
        return real(self, query, torch.cat([context, query]), torch.cat([blocked, open_rows]))

    monkeypatch.setattr(CrossRowAttention, "forward", leaky)
    for train in (False, True):
        with pytest.raises(AssertionError):
            _check_rows_never_read_each_other(train)


# ---------------------------------------------------------------------------------------------------- T5: robustness


class _Zero(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


def test_a_column_no_context_row_observes_reads_nothing_and_stays_finite(monkeypatch, mode: str) -> None:
    # SDPA never sees a position with every key blocked: the CPU kernel returns finite values there, but a GPU math
    # fallback gives NaN, which reaches the gradients even where the forward output is zeroed.
    real = torch.nn.functional.scaled_dot_product_attention

    def guarded(*args: torch.Tensor, attn_mask: torch.Tensor, **kwargs: object) -> torch.Tensor:
        assert bool(attn_mask.any(-1).all())
        return real(*args, attn_mask=attn_mask, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(src.transformer.F, "scaled_dot_product_attention", guarded)
    torch.manual_seed(0)
    module = CrossRowAttention(8, 2, 0.0, "gelu", gated=mode == GATED)
    query, context = torch.randn(4, 5, 8, requires_grad=True), torch.randn(6, 5, 8, requires_grad=True)
    blocked = torch.zeros(6, 5, dtype=torch.bool)
    blocked[:, 2] = True  # position 2: every context row missing
    blocked[[0, 1], 4] = True
    if mode == GATED:
        assert torch.equal(module(query, context, blocked), query)  # closed gates: the identity
        with torch.no_grad():
            module.attention_gate.fill_(1.0)
    ffn = module.ffn
    if mode == UNGATED:  # the attention alone, as the closed FFN gate leaves it
        module.ffn = _Zero()
    out = module(query, context, blocked)
    assert torch.equal(out[:, 2], query[:, 2])  # the residual alone there
    assert not torch.equal(out[:, 4], query[:, 4])
    module.ffn = ffn
    if mode == GATED:
        with torch.no_grad():
            module.ffn_gate.fill_(1.0)
    out = module(query, context, blocked)
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert all(torch.isfinite(tensor.grad).all() for tensor in (query, context, *module.parameters()) if tensor.grad is not None)
    moved = context.detach().clone()
    moved[:, 2] += 100.0
    moved[[0, 1], 4] += 100.0
    with torch.no_grad():
        assert torch.equal(module(query, moved, blocked), out)
    empty = torch.zeros(0, 5, 8)
    assert module(query, empty, torch.zeros(0, 5, dtype=torch.bool)) is query


@pytest.mark.parametrize("train", [False, True])
def test_empty_columns_hidden_rows_and_empty_rows_stay_finite(train: bool) -> None:
    frame = _table()
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _open(_decoder(embedder, dropout=0.1)).train(train)
    context_frame = _table(rows=12, seed=5)
    context_frame["a"] = np.nan  # a numerical column, and a categorical one, missing in every context row
    context_frame["c"] = np.nan
    context_frame.loc[3, :] = np.nan  # a context row with nothing observed
    hidden = _hidden(frame)
    hidden.loc[10, :] = "[MASK]"  # a query row with every cell hidden
    shown, clean = embedder.encode(hidden), _encode(embedder, frame)
    loss, _ = model(shown, clean, row_context=_encode(embedder, context_frame))
    if train:
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert torch.isfinite(loss)
    with torch.no_grad():
        filled = model.eval().predict(shown, row_context=_encode(embedder, context_frame))
    assert torch.isfinite(filled.numerical_values).all() and torch.isfinite(filled.categorical_confidence).all()


def test_eighty_percent_missing_stays_finite() -> None:
    stream = np.random.default_rng(1)
    frame = _table()
    frame[["a", "b"]] = frame[["a", "b"]].mask(stream.random((24, 2)) < 0.8)
    frame[["c", "d"]] = frame[["c", "d"]].mask(stream.random((24, 2)) < 0.8)
    frame.loc[[0, 1], :] = np.nan
    embedder = _embedder(_table())
    torch.manual_seed(0)
    model = _open(_decoder(embedder, dropout=0.1))
    hide = frame.notna() & (pd.DataFrame(stream.random(frame.shape), columns=frame.columns) < 0.5)
    shown = _clean(frame).astype(object).mask(hide, "[MASK]")
    batch = np.arange(12)
    context = _batch_context(_encode(embedder, frame), np.random.default_rng(0), batch, size=24)
    loss, _ = model(embedder.encode(shown.iloc[batch].reset_index(drop=True)), _encode(embedder, frame.iloc[batch].reset_index(drop=True)), row_context=context)
    loss.backward()
    assert torch.isfinite(loss) and bool(hide.to_numpy().any())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


# ---------------------------------------------------------------------------------------------------- T6: end to end


def _b2(**overrides: object) -> Hyperparameters:
    """configs/b2.json at the imputation task's defaults, small."""
    return Hyperparameters.from_mapping({
        **dict(task_defaults("imputation")), **json.loads(Path("configs/b2.json").read_text()),
        "DIM": 8, "HIDDEN_DIM": 4, "HEADS": 2, "LAYERS": 2, "DIM_FEED": 16, "BATCH": 8, "PLE_BINS": 4,
        "EPOCHS_DECODE": 3, "LR_DECODE": 0.01, **overrides,
    })


def test_a_small_b2_axial_decode_stage_trains_scores_every_population_and_keeps_test_rows_apart(mode: str) -> None:
    values = _b2(ROW_ATTENTION=mode, ROW_CONTEXT_SIZE=6)
    assert (values.row_attention, values.pretraining_epochs, values.decode_gap_token) == (mode, 0, "mask")
    dataset, fold = _dataset(), _fold()
    torch.manual_seed(0)
    pretraining = train_pretrainer(dataset, fold, values, CPU, BufferedFoldTracker())
    decoded = train_and_evaluate_decoder(
        dataset=dataset, fold=fold, pretraining=pretraining, hyperparameters=values, device=CPU,
        tracker=BufferedFoldTracker(), seed=0, fold_ordinal=1, complete_sibling=_complete_frame(),
        score_column_wise=True, score_remask=True, score_null_path=True, export_gap_fills=True,
    )
    assert np.isfinite(decoded.train_losses).all() and np.isfinite(decoded.validation_losses).all()
    cells = decoded.scored_cells
    assert {"masked", "induced", "induced_column_wise", "induced_remask", "induced_null_token"} <= set(cells["population"])
    assert np.isfinite(cells.loc[cells["kind"] == "numerical", "imputed"].to_numpy(dtype=float)).all()
    features = dataset.frame.drop(columns=[dataset.label_column])
    assert len(decoded.gap_fills) == int(features.isna().to_numpy().sum())
    model = decoded.model.eval()
    gates = model.row_attention
    assert gates.gated == (mode == GATED)
    if gates.gated:
        assert float(gates.attention_gate.detach().abs()) > 0 and float(gates.ffn_gate.detach().abs()) > 0  # they get gradient
    assert model._bank is not None and len(model._bank) == 6
    # ``--save_model`` pickles the whole model, the bank with it.
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    restored = torch.load(buffer, weights_only=False).eval()
    test_frame = features.iloc[fold.test_indices].reset_index(drop=True)
    args: tuple[object, ...] = (dataset, test_frame, _complete_frame(), fold.test_indices, CPU)
    with torch.no_grad():
        first = _score_induced_missing(model, *args)  # type: ignore[arg-type]
        assert first["imputed"].tolist() == _score_induced_missing(restored, *args)["imputed"].tolist()  # type: ignore[arg-type]
        # The real scoring path: one test row moved, every other test row's fills unchanged.
        moved_row = int(first["row"].iloc[0])
        moved = test_frame.copy()
        observed = [column for column in ("size", "weight") if pd.notna(moved.loc[moved_row, column])]
        moved.loc[moved_row, observed] = moved.loc[moved_row, observed] + 50.0
        moved.loc[moved_row, "shape"] = {"round": "square", "square": "round"}[moved.loc[moved_row, "shape"]]
        second = _score_induced_missing(model, dataset, moved, _complete_frame(), fold.test_indices, CPU)
    keep = first["row"] != moved_row
    for column in ("imputed", "confidence"):
        assert first[column][keep].astype(str).tolist() == second[column][keep].astype(str).tolist()
    # The control reads the confidence too: a category's class can stay while its probability moves.
    read = ["imputed", "confidence"]
    assert first.loc[~keep, read].astype(str).to_numpy().tolist() != second.loc[~keep, read].astype(str).to_numpy().tolist()


def test_the_cross_row_step_has_the_encoders_sizes_and_trains_with_the_heads() -> None:
    frame = _table()
    model = _decoder(_embedder(frame))
    module = model.row_attention
    assert (module.heads, module.ffn.layer1.out_features, module.dropout_p) == (2, 8, 0.0)  # FFN width DIM
    assert isinstance(module.ffn.activation, torch.nn.GELU)
    trained = decoding._decode_parameters(model, Hyperparameters.from_mapping(AXIAL))
    assert {id(p) for p in module.parameters()} <= {id(p) for p in trained}  # type: ignore[union-attr]


def test_only_the_ungated_step_trains_its_attention_from_the_first_step(mode: str) -> None:
    """Why the ungated mode exists: behind a gate at 0 the attention's own weights get an exactly zero gradient."""
    frame = _table()
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _decoder(embedder).train()
    model(embedder.encode(_hidden(frame)), _encode(embedder, frame), row_context=_encode(embedder, _table(rows=12, seed=5)))[0].backward()
    module = model.row_attention
    for layer in (module.wq, module.wk, module.wv, module.out, module.ffn.layer1, module.ffn.layer2):
        assert layer.weight.grad is not None
        assert bool(layer.weight.grad.abs().sum() > 0) == (mode == UNGATED)


def test_evaluation_in_chunks_is_exactly_one_pass(monkeypatch) -> None:
    """Frames over ``ROW_CHUNK`` rows are read in chunks against the bank; rows never mix, so nothing changes."""
    import src.models as models

    frame = _table()
    embedder = _embedder(frame)
    torch.manual_seed(0)
    model = _open(_decoder(embedder)).eval()
    model.set_row_context(_encode(embedder, _table(rows=12, seed=5)))
    shown = embedder.encode(_hidden(frame))
    with torch.no_grad():
        whole = _predictions(model, shown)
        monkeypatch.setattr(models, "ROW_CHUNK", 5)
        chunked = _predictions(model, shown)
    for first, second in zip(whole, chunked):
        assert first.shape == second.shape
        assert torch.allclose(first.float(), second.float(), rtol=0, atol=1e-6)  # BLAS may round by batch shape
