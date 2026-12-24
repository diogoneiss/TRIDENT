"""A distributional score for imputed cells, read beside ``impute_score`` (imputation-protocol/51).

``impute_score`` asks how far each fill is from its truth. This asks whether a column's fills are
distributed as its truths are, which a fill shrunk to the centre fails while scoring well cell by
cell (ADR 0025 decision 4). Per column: the 1-D Wasserstein distance between fills and truths, in
scaled units, for numbers; the total variation between their category frequencies for categories.
Both are the offline panel's (``scripts/experiments/metric_panel.py``: ``wasserstein``, ``tv``).
``dist_score`` puts each kind as a ratio to the mean/mode fill's own distance and weights the two by
their cells, as ``impute_score`` does: the naive fill scores 1, a perfect one 0.

It is marginal, one column at a time: it does not see a row's joint distribution, and a fill drawn at
random from the right distribution scores well. So it is read beside ``impute_score``, never alone.
``score_cells`` is untouched (ADR 0025).

``sw_score`` is the joint counterpart: the sliced 1-Wasserstein distance between the rows holding a
scored cell, as filled and as they truly are, over the mean/mode fill's own. ``Encoder`` says how a
row is laid out. ``fold_distribution_scores`` gives both scores for every imputer of a fold; the runs,
the offline runners and the panel (``scripts/explore/e238_panel.py``) all share this code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import wasserstein_distance

from src.embedder import as_category_strings

from .imputation_metrics import CATEGORICAL, NUMERICAL, _ratio

FloatArray = NDArray[np.float64]
ObjectArray = NDArray[np.object_]
DIRECTIONS = 2048  # 128 against 256 moved a fold of kc2_20nan by up to 0.03
CHUNK = 256  # directions projected at a time: an n x 256 block, never n x 2048


def naive_distances(cells: pd.DataFrame, baselines: Mapping[str, float | str]) -> tuple[float, float]:
    """The mean/mode fill's own distances, averaged over the columns of each kind: a constant fill is
    a point mass, so its Wasserstein distance is the truths' mean absolute deviation from it and its
    total variation the share of truths that are not the mode."""
    numerical = cells[cells["kind"] == NUMERICAL]
    categorical = cells[cells["kind"] == CATEGORICAL]
    numbers = [
        float(np.mean(np.abs(group["actual"].to_numpy(dtype=float) - float(baselines[str(column)]))))
        for column, group in numerical.groupby("column", sort=True)
    ]
    categories = [
        float(np.mean(group["actual"].astype(str).to_numpy() != str(baselines[str(column)])))
        for column, group in categorical.groupby("column", sort=True)
    ]
    return (float(np.mean(numbers)) if numbers else 0.0, float(np.mean(categories)) if categories else 0.0)


def distribution_scores(cells: pd.DataFrame, baselines: Mapping[str, float | str]) -> dict[str, float]:
    """``wd_num_z``, ``tv_cat`` and ``dist_score`` of scored cells carrying ``actual`` and ``imputed``."""
    numerical = cells[cells["kind"] == NUMERICAL]
    categorical = cells[cells["kind"] == CATEGORICAL]
    total = len(numerical) + len(categorical)
    if not total:
        return {}
    naive_wd, naive_tv = naive_distances(cells, baselines)
    metrics: dict[str, float] = {}
    score = 0.0
    if len(numerical):
        metrics["wd_num_z"] = float(
            np.mean(
                [
                    wasserstein_distance(group["imputed"].to_numpy(dtype=float), group["actual"].to_numpy(dtype=float))
                    for _, group in numerical.groupby("column", sort=True)
                ]
            )
        )
        score += (len(numerical) / total) * _ratio(metrics["wd_num_z"], naive_wd)
    if len(categorical):
        variations = []
        for _, group in categorical.groupby("column", sort=True):
            actual = group["actual"].astype(str).to_numpy()
            imputed = group["imputed"].astype(str).to_numpy()
            variations.append(
                0.5 * float(sum(abs(np.mean(imputed == label) - np.mean(actual == label)) for label in np.union1d(actual, imputed)))
            )
        metrics["tv_cat"] = float(np.mean(variations))
        score += (len(categorical) / total) * _ratio(metrics["tv_cat"], naive_tv)
    metrics["dist_score"] = score
    return metrics


def directions(seed: int, fold: int, width: int, count: int = DIRECTIONS) -> NDArray[np.float64]:
    """``count`` unit vectors, the same for every imputer of the fold."""
    drawn = np.random.default_rng([seed, fold]).normal(size=(count, width))
    return np.asarray(drawn / np.linalg.norm(drawn, axis=1, keepdims=True), dtype=np.float64)


class Encoder:
    """The test rows holding a scored cell as SW sees them: the observed cells in the fold's standardized space, real
    gaps left in those rows at 0 (numbers) or an all-zero block (categories) on every version, each categorical column
    one-hot over the training fold's categories plus an ``unseen`` slot, divided by sqrt 2. Numbers first, then the
    categorical blocks, in feature order (``sliced_run``'s layout)."""

    def __init__(self, train: pd.DataFrame, test: pd.DataFrame, numerical: Sequence[str], cells: pd.DataFrame) -> None:
        local = cells["row"].to_numpy(dtype=int)
        position = np.asarray(test.columns.get_indexer(pd.Index(cells["column"])))
        is_number = np.array([c in set(numerical) for c in test.columns])
        self.rows = np.unique(local)
        self.at = np.searchsorted(self.rows, local)
        part = test.iloc[self.rows]
        gaps = part.isna().to_numpy()
        scored = np.zeros_like(gaps)
        scored[self.at, position] = True
        self.leftover = int((gaps & ~scored).sum())
        numbers, categories = np.flatnonzero(is_number), np.flatnonzero(~is_number)
        slot = np.zeros(len(test.columns), dtype=int)
        slot[numbers], slot[categories] = np.arange(len(numbers)), np.arange(len(categories))
        names = [str(c) for c in test.columns]
        self.numbers = np.nan_to_num(part[[names[j] for j in numbers]].to_numpy(dtype=float), nan=0.0)  # scored cells overwritten
        self.vocab = [sorted(set(as_category_strings(train[names[j]])[train[names[j]].notna().to_numpy()])) for j in categories]
        self.codes = np.zeros((len(self.rows), len(categories)), dtype=np.int64)
        for i, j in enumerate(categories):
            self.codes[:, i] = self._codes(i, as_category_strings(part[names[j]]))
        self.codes[gaps[:, categories]] = -1
        self.cell_number, self.cell_slot = is_number[position], slot[position]
        self.width = len(numbers) + sum(len(v) + 1 for v in self.vocab)

    def _codes(self, i: int, values: NDArray[np.str_] | ObjectArray) -> NDArray[np.int64]:
        codes = np.asarray(pd.Categorical(np.asarray(values, dtype=str), categories=self.vocab[i]).codes, dtype=np.int64)
        codes[codes < 0] = len(self.vocab[i])  # the unseen slot
        return codes

    def fill(self, values: ObjectArray) -> tuple[FloatArray, NDArray[np.int64]]:
        numbers, codes = self.numbers.copy(), self.codes.copy()
        here = self.cell_number
        numbers[self.at[here], self.cell_slot[here]] = values[here].astype(float)
        for i in range(len(self.vocab)):
            here = ~self.cell_number & (self.cell_slot == i)
            codes[self.at[here], i] = self._codes(i, values[here])
        return numbers, codes

    def unseen(self, values: ObjectArray) -> int:
        codes = self.fill(values)[1]
        return int(sum((codes[:, i] == len(names)).sum() for i, names in enumerate(self.vocab)))

    def encode(self, values: ObjectArray) -> FloatArray:
        numbers, codes = self.fill(values)
        blocks = [numbers]
        for i, names in enumerate(self.vocab):
            hot = np.zeros((len(codes), len(names) + 1))
            valid = codes[:, i] >= 0
            hot[np.flatnonzero(valid), codes[valid, i]] = 1.0 / np.sqrt(2.0)
            blocks.append(hot)
        return np.asarray(np.hstack(blocks), dtype=np.float64)


def sw_distances(versions: Mapping[str, FloatArray], truth: FloatArray, along: FloatArray) -> dict[str, float]:
    """``sliced_run.sliced`` of every version against the truth, the truth's sorted projections computed once per
    chunk of directions (equal chunks, so the mean of chunk means is the mean)."""
    total = dict.fromkeys(versions, 0.0)
    for start in range(0, len(along), CHUNK):
        block = along[start:start + CHUNK]
        reference = np.sort(truth @ block.T, axis=0)
        for name, rows in versions.items():
            total[name] += float(np.abs(np.sort(rows @ block.T, axis=0) - reference).sum())
    return {name: value / (truth.shape[0] * len(along)) for name, value in total.items()}


def fold_distribution_scores(
    fills: Mapping[str, ObjectArray], cells: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame,
    numerical: Sequence[str], baselines: Mapping[str, float | str], seed: int, fold: int,
) -> dict[str, float]:
    """``<name>/dist_score`` and ``<name>/sw_score`` of each imputer's fills, given in ``cells``' order.

    ``seed`` and ``fold`` draw the directions, the same for every imputer of the fold. Read beside the
    errors, never ranked on: a score that cannot be computed is NaN and its reason is printed, so it
    never stops a run.
    """
    if cells.empty:
        return {}
    population = str(cells["population"].iloc[0]) if "population" in cells else "cells"

    def empty(what: str, reason: object) -> float:
        why = f"{type(reason).__name__}: {reason}" if isinstance(reason, Exception) else str(reason)
        print(f"WARNING seed {seed} fold {fold} {population}: {what} left empty: {why}", flush=True)
        return float("nan")

    scores: dict[str, float] = {}
    sw: dict[str, float] = {}
    versions: dict[str, FloatArray] = {}
    try:
        encoder = Encoder(train, test, numerical, cells)
        truth = encoder.encode(cells["actual"].to_numpy(dtype=object))
        naive = encoder.encode(cells["column"].map(baselines).to_numpy(dtype=object))
        for name, values in fills.items():
            try:
                versions[name] = encoder.encode(values)
            except Exception as error:
                empty(f"{name}/sw_score", error)
        sw = sw_distances({**versions, "": naive}, truth, directions(seed, fold, encoder.width))
    except Exception as error:
        empty("every sw_score", error)
    for name, values in fills.items():
        try:
            dist = distribution_scores(cells.assign(imputed=values), baselines)["dist_score"]
            scores[f"{name}/dist_score"] = dist if np.isfinite(dist) else empty(f"{name}/dist_score", f"it is {dist}")
        except Exception as error:
            scores[f"{name}/dist_score"] = empty(f"{name}/dist_score", error)
        scores[f"{name}/sw_score"] = float("nan")
        if name in sw:
            ratio = _ratio(sw[name], sw[""])
            scores[f"{name}/sw_score"] = ratio if np.isfinite(ratio) else empty(f"{name}/sw_score", f"it is {ratio}")
    return scores
