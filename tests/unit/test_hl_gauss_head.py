"""TRIDENT v2 exploration key ``NUMERICAL_HEAD``: ``mse``, the scalar head every run before it, or ``hl_gauss``, a
head over ``HL_BINS`` bins trained on HL-Gauss targets that fills a cell with its expected bin centre."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

import src.models as models
from src.embedder import EpochMasker, TabularEmbedder
from src.models import TridentDecoder, hl_gauss_support
from src.training.decoding import train_and_evaluate_decoder
from src.training.pretraining import train_pretrainer
from src.training.tracking import BufferedFoldTracker
from src.training.types import FoldSplit, Hyperparameters, PreparedDataset, task_defaults
from src.transformer import TabularTransformerEncoder
from src.utils import preprocess_table, set_global_seed

NUMERICAL = ["x", "count", "constant"]


def _frame() -> pd.DataFrame:
    stream = np.random.default_rng(0)
    frame = pd.DataFrame({
        "a": stream.lognormal(size=60), "b": stream.integers(0, 3, 60).astype(float), "c": stream.choice(["x", "y"], 60)
    })
    frame.loc[3, "a"] = np.nan
    return frame


def _decoder(frame: pd.DataFrame, seed: int = 0, **kwargs: object) -> TridentDecoder:
    torch.manual_seed(seed)
    embedder = TabularEmbedder(frame, ["c"], ["a", "b"], dimensao=8, hidden_dim=4)
    transformer = TabularTransformerEncoder(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, dropout=0.0)
    return TridentDecoder(embedder, transformer, **kwargs)  # type: ignore[arg-type]


def _views(decoder: TridentDecoder, frame: pd.DataFrame, every: int = 3):
    clean = decoder.embedder.encode(preprocess_table(frame.copy(), p_base=0.0, fine_tunning=True))
    hidden = np.zeros(frame.shape, dtype=bool)
    hidden[::every, :] = True
    hidden[3, 0] = False  # a real gap is never hidden
    return EpochMasker(decoder.embedder, frame, torch.device("cpu")).apply(hidden), clean


def _values(frame: pd.DataFrame) -> np.ndarray:
    return frame[["a", "b"]].to_numpy(dtype=np.float32).T


def test_the_default_head_builds_draws_and_computes_what_it_did_before() -> None:
    """``mse`` named explicitly is the default: the same parameters, buffers, draws, loss, gradients and fills.
    (The comparison with the code before the key was a one-off before/after script; see the commit message.)"""
    frame = _frame()
    plain = _decoder(frame, batched_heads=True)
    after_plain = torch.rand(3)
    named = _decoder(frame, batched_heads=True, numerical_head="mse", hl_bins=64)
    assert torch.equal(after_plain, torch.rand(3))
    assert list(plain.state_dict()) == list(named.state_dict())
    assert all(torch.equal(t, named.state_dict()[k]) for k, t in plain.state_dict().items())
    assert not any(k.startswith("hl_") for k in plain.state_dict())
    assert all(head[2].out_features == 1 for head in plain.numerical_heads.values())
    for decoder in (plain, named):
        hidden, clean = _views(decoder, frame)
        loss, _ = decoder(hidden, clean)
        loss.backward()
    assert torch.equal(_views(plain, frame)[0].num_values, _views(named, frame)[0].num_values)
    for (name, p), q in zip(plain.named_parameters(), named.parameters()):
        assert p.grad is None and q.grad is None or torch.equal(p.grad, q.grad), name
    with torch.no_grad():
        assert torch.equal(plain.eval().predict(clean).numerical_values, named.eval().predict(clean).numerical_values)


def test_the_bins_come_from_the_values_given_and_a_few_valued_column_gets_one_bin_per_value() -> None:
    stream = np.random.default_rng(1)
    values = np.stack([stream.lognormal(size=200), stream.integers(0, 2, 200), np.full(200, 3.0)]).astype(np.float32)
    values[0, :5] = np.nan
    support = hl_gauss_support(values, 16)
    assert support["bins_used"].tolist() == [16, 2, 1]
    assert support["smooth"].tolist() == [True, False, False]
    assert support["centres"][1, :2].tolist() == [0.0, 1.0]  # a 0/1 column decodes to its values exactly
    assert support["edges"][1, :3].tolist() == [-0.5, 0.5, 1.5]
    assert support["centres"][2, 0] == 3.0 and support["edges"][2, :2].tolist() == [2.5, 3.5]
    observed = values[0][np.isfinite(values[0])]
    edges = support["edges"][0]
    # equal widths between the 0.5% and 99.5% training quantiles, so the lognormal's far tail does not stretch them
    assert np.allclose(edges[[0, 16]], np.quantile(observed, [0.005, 0.995]), rtol=1e-5)
    assert np.allclose(np.diff(edges[:17]), (edges[16] - edges[0]) / 16, rtol=1e-4)
    assert np.all(edges[17:] == edges[16])  # padding repeats the last edge
    centres = support["centres"][0]
    inner = slice(1, 15)  # the end bins also hold the tails, so their means may sit past their edges
    assert np.all((centres[inner] >= edges[:-1][inner]) & (centres[inner] <= edges[1:][inner]))
    assert centres[15] >= edges[15] and centres[0] <= edges[1]


def test_the_hl_gauss_head_scores_its_bins_straight_from_the_context() -> None:
    frame = _frame()
    decoder = _decoder(frame, numerical_head="hl_gauss", hl_bins=16, hl_values=_values(frame))
    assert all(
        isinstance(head, torch.nn.Linear) and (head.in_features, head.out_features) == (8, 16)
        for head in decoder.numerical_heads.values()
    )


def test_the_target_sums_to_one_and_peaks_at_the_bin_holding_the_value() -> None:
    frame = _frame()
    decoder = _decoder(frame, numerical_head="hl_gauss", hl_bins=16, hl_values=_values(frame))
    edges, used = decoder.hl_edges, decoder.hl_bins_used
    assert used.tolist() == [16, 3] and decoder.hl_smooth.tolist() == [True, True]  # 3 values: smoothed
    probe = torch.tensor([float(edges[0, 5] + edges[0, 6]) / 2, float(edges[0, 0]) - 10.0, 1.0, 2.0])
    columns = torch.tensor([0, 0, 1, 1])
    target = decoder._hl_target(probe, columns)
    assert torch.allclose(target.sum(-1), torch.ones(4))
    assert target.argmax(-1).tolist() == [5, 0, 1, 2]  # a value below the support counts as its lowest bin
    assert (target[2:, :3] > 0).all()  # HL-Gauss spreads over the neighbouring values of a 3-valued column
    assert (target[:, 3:][columns[:, None].expand(-1, 13) == 1] == 0).all()  # no mass on padding


def test_the_expected_value_of_a_one_hot_logit_is_that_bins_centre() -> None:
    frame = _frame()
    decoder = _decoder(frame, numerical_head="hl_gauss", hl_bins=16, hl_values=_values(frame))
    out = torch.full((2, 16), -1e4)
    out[0, 7] = out[1, 2] = 0.0
    value, logits = decoder._numerical_output(out, torch.tensor([0, 1]))
    assert logits is not None and torch.isinf(logits[1, 3:]).all()
    assert torch.allclose(value, torch.stack([decoder.hl_centres[0, 7], decoder.hl_centres[1, 2]]))


@pytest.mark.parametrize("sw_weight", [0.0, 0.5])
def test_the_batched_and_per_column_heads_agree_under_hl_gauss(sw_weight: float) -> None:
    frame = _frame()
    pair = [
        _decoder(frame, batched_heads=batched, numerical_head="hl_gauss", hl_bins=16, hl_values=_values(frame), sw_weight=sw_weight)
        for batched in (False, True)
    ]
    losses = []
    for decoder in pair:
        hidden, clean = _views(decoder, frame)
        loss, parts = decoder(hidden, clean)
        loss.backward()
        losses.append(loss)
        assert torch.isfinite(loss) and {"cross_entropy", "mse", "hl_cross_entropy"} <= set(parts)
    assert torch.allclose(losses[0], losses[1], atol=1e-5)
    for (name, p), q in zip(pair[0].named_parameters(), pair[1].parameters()):
        assert (p.grad is None) == (q.grad is None), name
        assert p.grad is None or torch.allclose(p.grad, q.grad, atol=1e-5), name
    with torch.no_grad():
        filled = pair[1].eval().predict(clean).numerical_values
    assert torch.isfinite(filled).all()
    assert (filled >= pair[1].hl_centres.min(-1).values.unsqueeze(-1)).all()


def test_the_keys_are_configuration_keys_with_their_values_checked() -> None:
    values = Hyperparameters.from_mapping({"NUMERICAL_HEAD": "hl_gauss", "HL_BINS": 32})
    assert (values.numerical_head, values.hl_bins) == ("hl_gauss", 32)
    assert (Hyperparameters().numerical_head, Hyperparameters().hl_bins) == ("mse", 64)
    for bad in ({"NUMERICAL_HEAD": "quantile"}, {"HL_BINS": 0}, {"NUMERICAL_HEAD": "hl_gauss", "DECODE_HUBER_DELTA": 1.0}):
        with pytest.raises(ValueError):
            Hyperparameters.from_mapping(bad)
    with pytest.raises(ValueError):
        _decoder(_frame(), numerical_head="hl_gauss", hl_values=_values(_frame()), huber_delta=1.0)


def _dataset(rows: int = 96) -> PreparedDataset:
    stream = np.random.default_rng(0)
    x = stream.normal(size=rows)
    frame = pd.DataFrame({
        "sign": np.where(x > 0, "p", "n"), "x": x, "count": stream.integers(0, 4, rows).astype(float),
        "constant": np.ones(rows), "class": (x > 0).astype(int),
    })
    frame.loc[[5, 9], "x"] = np.nan  # real gaps
    frame.loc[[7, 30], "count"] = np.nan
    frame.loc[80, "x"] = 40.0  # a validation and test outlier, far past the training rows' support
    return PreparedDataset(
        frame=frame, raw_numerical=frame[NUMERICAL].copy(), label_column="class", categorical_columns=["sign"],
        numerical_columns=NUMERICAL, label_classes=np.array([0, 1]), source_path=Path("toy_00nan.csv"),
        splits_path=Path("toy_split.json"), scaler=StandardScaler().fit(frame[NUMERICAL]),
    )


@pytest.mark.parametrize("sw_weight", [0.0, 0.5])
@pytest.mark.parametrize("kind", ["linear", "ple"])
def test_an_exploration_cell_configuration_decodes_with_the_hl_gauss_head(
    kind: str, sw_weight: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``scripts/explore/cell.py``'s base (``configs/v2.json``, row masking, no pre-training), small: the decode stage
    finishes with finite losses and finite fills on a table with real gaps, and the bins see only training rows."""
    v2 = json.loads(Path("configs/v2.json").read_text())
    values = Hyperparameters.from_mapping({
        **dict(task_defaults("imputation")), **v2, "DIM": 16, "HIDDEN_DIM": 8, "HEADS": 2, "LAYERS": 1,
        "DIM_FEED": 32, "BATCH": 32, "EPOCHS_PRE": 0, "EPOCHS_DECODE": 3, "MASK_RULE": "row",
        "NUMERICAL_EMBEDDING": kind, "ACTIVATION": "gelu", "PLE_BINS": 8, "NUMERICAL_HEAD": "hl_gauss", "HL_BINS": 16,
        "DECODE_SW_WEIGHT": sw_weight,
    })
    seen: list[np.ndarray] = []
    real = models.hl_gauss_support
    monkeypatch.setattr(models, "hl_gauss_support", lambda v, bins: (seen.append(v), real(v, bins))[1])
    dataset, fold = _dataset(), FoldSplit(np.arange(72), np.arange(72, 96), np.arange(72, 96))
    set_global_seed(0)
    pretraining = train_pretrainer(dataset, fold, values, torch.device("cpu"), BufferedFoldTracker())
    decoded = train_and_evaluate_decoder(
        dataset=dataset, fold=fold, pretraining=pretraining, hyperparameters=values, device=torch.device("cpu"),
        tracker=BufferedFoldTracker(), seed=0, fold_ordinal=1,
    )
    assert len(seen) == 1 and seen[0].shape == (3, 72)  # the fold's training rows, nothing else
    assert np.nanmax(seen[0][0]) < 40.0
    assert np.isnan(seen[0][0, [5, 9]]).all() and np.isnan(seen[0][1, [7, 30]]).all()  # gaps stay out of the bins
    assert decoded.model.hl_bins_used.tolist() == [16, 4, 1]
    assert {"hl_edges", "hl_centres", "hl_bins_used", "hl_smooth"} <= set(decoded.model.state_dict())
    assert np.isfinite(decoded.train_losses).all() and np.isfinite(decoded.validation_losses).all()
    cells = decoded.scored_cells
    fills = cells.loc[cells["kind"] == "numerical", "imputed"].to_numpy(dtype=float)
    assert fills.size and np.isfinite(fills).all()
