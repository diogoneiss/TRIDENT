"""``--decode_huber_delta`` (imputation-protocol/99): above 0 the decode stage's numerical loss is twice the Huber loss
at that delta, the squared error inside it and linear beyond; the ``mse`` metric stays the squared error."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.embedder import EncodedTable, TabularEmbedder
from src.models import TridentDecoder
from src.transformer import TabularTransformerEncoder
from src.utils import preprocess_table

CATEGORICAL = ["colour"]
NUMERICAL = ["size", "weight"]


def _frame(rows: int = 48) -> pd.DataFrame:
    index = np.arange(rows)
    return pd.DataFrame(
        {
            "size": (index % 7).astype(float),
            "colour": np.array(["red", "blue", "green"], dtype=object)[index % 3],
            "weight": (index % 5).astype(float) * 3,
        }
    )


def _models(frame: pd.DataFrame, deltas: tuple[float, ...], batched: bool = False) -> tuple[list[TridentDecoder], EncodedTable, EncodedTable]:
    """One decoder per delta, all with the same weights, and one batch that hides a cell in every column."""
    torch.manual_seed(0)
    embedder = TabularEmbedder(frame, CATEGORICAL, NUMERICAL, dimensao=8, hidden_dim=4)
    transformer = TabularTransformerEncoder(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, dropout=0.0)
    models = [TridentDecoder(embedder, transformer, huber_delta=delta, batched_heads=batched) for delta in deltas]
    for model in models[1:]:
        model.load_state_dict(models[0].state_dict())
    np.random.seed(0)
    device = torch.device("cpu")
    hidden = embedder.encode(preprocess_table(frame.copy(), p_base=0.4, fine_tunning=False), device)
    clean = embedder.encode(preprocess_table(frame.copy(), p_base=0.0, fine_tunning=True), device)
    assert bool(hidden.masked_positions.any(dim=0).all())
    for model in models:
        model.eval()
    return models, hidden, clean


def test_the_numerical_sums_are_the_squared_error_and_twice_the_huber_loss() -> None:
    """Residuals 0.05, 0.5 and 2 at delta 0.1: the first inside (its square), the others linear (2 delta |r| - delta^2)."""
    predicted, expected = torch.zeros(3), torch.tensor([0.05, 0.5, -2.0])
    frame = _frame()
    (off, on), _, _ = _models(frame, (0.0, 0.1))
    squared, loss = off._numerical_sums(predicted, expected)
    assert loss is squared and squared.item() == pytest.approx(0.0025 + 0.25 + 4.0)
    squared, loss = on._numerical_sums(predicted, expected)
    assert squared.item() == pytest.approx(4.2525)
    assert loss.item() == pytest.approx(0.0025 + (0.1 - 0.01) + (0.4 - 0.01))


@pytest.mark.parametrize("batched", [False, True])
def test_off_is_the_squared_error_and_the_metric_never_changes(batched: bool) -> None:
    """At 0 the loss is the cross-entropy plus the logged mse, exactly; a delta wider than every residual gives the
    same loss; a narrow one a smaller loss; the logged mse is the same number at every delta."""
    frame = _frame()
    (off, wide, narrow), hidden, clean = _models(frame, (0.0, 1e6, 0.05), batched)
    with torch.no_grad():
        (loss_off, metrics_off), (loss_wide, metrics_wide), (loss_narrow, metrics_narrow) = (
            model(hidden, clean) for model in (off, wide, narrow)
        )
    assert torch.equal(loss_off, metrics_off["cross_entropy"] + off.lambda_num * metrics_off["mse"])
    assert loss_wide.item() == pytest.approx(loss_off.item(), rel=1e-6)
    assert loss_narrow.item() < loss_off.item()
    assert torch.equal(metrics_off["mse"], metrics_wide["mse"]) and torch.equal(metrics_off["mse"], metrics_narrow["mse"])


def test_both_head_paths_give_the_same_huber_loss() -> None:
    frame = _frame()
    (per_column,), hidden, clean = _models(frame, (0.1,))
    (batched,), _, _ = _models(frame, (0.1,), batched=True)
    batched.load_state_dict(per_column.state_dict())
    with torch.no_grad():
        (loss_a, metrics_a), (loss_b, metrics_b) = per_column(hidden, clean), batched(hidden, clean)
    assert loss_b.item() == pytest.approx(loss_a.item(), abs=1e-5)
    assert metrics_b["mse"].item() == pytest.approx(metrics_a["mse"].item(), abs=1e-5)
