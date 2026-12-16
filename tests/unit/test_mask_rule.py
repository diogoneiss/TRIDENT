"""``MASK_RULE``: the training masks' rule, "dynamic" (every run before it) or "row".

"dynamic" must stay ``draw_dynamic_mask`` draw for draw, stream position included. "row" draws each
row's rate from U(min, max), never hides a gap, hides one cell in a row it left whole, and shows one
again in a row of two or more observed cells it hid entirely.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.embedder import EpochMasker, TabularEmbedder
from src.utils import draw_dynamic_mask, draw_row_mask

CATEGORICAL = ["colour", "shape"]
NUMERICAL = ["size", "weight"]


def _frame(rows: int = 60) -> pd.DataFrame:
    """Two of each column type, interleaved, with gaps and one all-gap row (as test_epoch_masker's)."""
    index = np.arange(rows)
    frame = pd.DataFrame({
        "size": (index % 7).astype(float) - 3.0,
        "colour": np.array(["red", "blue", "green", "red"], dtype=object)[index % 4],
        "weight": (index % 5).astype(float) / 4,
        "shape": np.array(["round", "square", "star"], dtype=object)[index % 3],
    })
    frame.loc[index % 6 == 0, "colour"] = np.nan
    frame.loc[index % 9 == 0, "size"] = np.nan
    frame.loc[5, ["size", "colour", "weight", "shape"]] = np.nan
    return frame


def _nulls(rows: int = 2000, columns: int = 40, rate: float = 0.5, seed: int = 0) -> np.ndarray:
    nulls = np.random.default_rng(seed).random((rows, columns)) < rate
    nulls[0] = True  # nothing observed
    nulls[1] = True
    nulls[1, 3] = False  # one observed cell
    return nulls


def _masker(row_rates: tuple[float, float] | None = None) -> tuple[EpochMasker, np.ndarray, np.ndarray]:
    frame = _frame()
    embedder = TabularEmbedder(frame, CATEGORICAL, NUMERICAL, dimensao=8, hidden_dim=4)
    order = np.array([frame.columns.get_loc(column) for column in CATEGORICAL + NUMERICAL])
    return EpochMasker(embedder, frame, torch.device("cpu"), row_rates=row_rates), frame.isnull().to_numpy(), order


@pytest.mark.parametrize("row_rates", ["omitted", None])
def test_the_dynamic_rule_is_draw_dynamic_mask_draw_for_draw(row_rates: object) -> None:
    frame = _frame()
    embedder = TabularEmbedder(frame, CATEGORICAL, NUMERICAL, dimensao=8, hidden_dim=4)
    masker = (
        EpochMasker(embedder, frame, torch.device("cpu"))
        if row_rates == "omitted"
        else EpochMasker(embedder, frame, torch.device("cpu"), row_rates=None)
    )
    order = np.array([frame.columns.get_loc(column) for column in CATEGORICAL + NUMERICAL])
    for seed in range(5):
        np.random.seed(seed)
        expected = draw_dynamic_mask(frame.isnull().to_numpy(), 0.3)
        after_old = np.random.rand()
        np.random.seed(seed)
        drawn = masker.draw(0.3)
        assert np.array_equal(drawn.masked_positions.numpy(), expected[:, order])
        assert np.random.rand() == after_old  # the stream stands where the old path left it


def test_the_row_rule_reaches_the_tensors_and_ignores_p_base() -> None:
    masker, nulls, order = _masker((0.2, 0.6))
    np.random.seed(7)
    expected = draw_row_mask(nulls, 0.2, 0.6)
    for p_base in (0.05, 0.9):
        np.random.seed(7)
        assert np.array_equal(masker.draw(p_base).masked_positions.numpy(), expected[:, order])


def test_the_row_rule_with_propensity_weights_is_refused() -> None:
    frame = _frame()
    embedder = TabularEmbedder(frame, CATEGORICAL, NUMERICAL, dimensao=8, hidden_dim=4)
    with pytest.raises(ValueError, match="propensity"):
        EpochMasker(embedder, frame, torch.device("cpu"), weights=np.ones(frame.shape), row_rates=(0.2, 0.6))


def test_the_row_rule_never_hides_a_gap_and_is_seeded() -> None:
    nulls = _nulls()
    np.random.seed(11)
    first = draw_row_mask(nulls, 0.15, 0.75)
    np.random.seed(11)
    again = draw_row_mask(nulls, 0.15, 0.75)
    assert first.dtype == bool and first.shape == nulls.shape
    assert not (first & nulls).any()
    assert np.array_equal(first, again)
    np.random.seed(12)
    assert not np.array_equal(first, draw_row_mask(nulls, 0.15, 0.75))


@pytest.mark.parametrize("low, high", [(0.15, 0.75), (0.3, 0.3), (0.05, 0.2)])
def test_the_row_rates_average_inside_their_bounds(low: float, high: float) -> None:
    nulls = _nulls(columns=60, rate=0.2)
    np.random.seed(3)
    mask = draw_row_mask(nulls, low, high)
    observed = (~nulls).sum(axis=1)
    rows = observed >= 30  # wide rows: the floor and the un-hide barely move them
    shares = mask[rows].sum(axis=1) / observed[rows]
    assert abs(shares.mean() - (low + high) / 2) < 0.01
    # Rates differ by row: the shares spread at least as a uniform over the interval does
    # (binomial noise only widens them), and a fixed rate spreads by that noise alone.
    assert shares.std() > 0.9 * (high - low) / np.sqrt(12)
    if low == high:
        assert shares.std() < 1.5 * np.sqrt(low * (1 - low) / observed[rows].mean())


def test_a_row_left_whole_hides_one_cell() -> None:
    nulls = _nulls()
    np.random.seed(0)
    mask = draw_row_mask(nulls, 1e-6, 1e-6)
    observed = (~nulls).sum(axis=1)
    assert not mask[0].any()  # nothing observed, nothing hidden
    assert mask[1, 3] and mask[1].sum() == 1  # a lone observed cell is hidden, never shown again
    assert np.array_equal(mask.sum(axis=1), np.minimum(observed, 1))


def test_a_row_hidden_whole_shows_one_cell_again() -> None:
    nulls = _nulls()
    np.random.seed(0)
    mask = draw_row_mask(nulls, 0.999999, 0.999999)
    observed = (~nulls).sum(axis=1)
    assert mask[1, 3] and mask[1].sum() == 1
    several = observed >= 2
    assert np.array_equal(mask[several].sum(axis=1), observed[several] - 1)
