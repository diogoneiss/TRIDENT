"""Exploration: a missingness model on top of a trained B2, without retraining (docs/exploration/2026-12-23-mechanism-tilt.md).

B2 learns only from observed cells, so its fill is E[x_j | rest, observed]. If a cell goes missing by self-masking,
logit P(missing | x_j) = w_j x_j + c_j (not-MIWAE's model), and the residual given the rest is normal with variance v_j,
then the hidden values are the observed ones tilted by exp(w_j x_j):

    E[x_j | rest, missing] = E[x_j | rest, observed] + w_j v_j,      logit P(missing_j | rest) = w_j B2_j(rest) + const.

So w_j is the slope of a logistic regression of "is j missing" on B2's own prediction of j, and v_j is B2's squared error on
observed cells hidden from it, both on the fold's validation rows. No true value of a gap is used.

    uv run --python 3.11 python -B scripts/explore/tilt_cell.py run <experiment> <variant> <seed> [key=value ...]   (as cell.py)
    uv run --python 3.11 python -B scripts/explore/tilt_cell.py read <experiment>
"""

from __future__ import annotations

import importlib
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

sys.path.insert(0, str(Path.cwd()))

from sklearn.linear_model import LogisticRegression  # noqa: E402

from src.training.distribution_metrics import distribution_scores  # noqa: E402
from src.training.imputation_metrics import mean_mode_baselines, score_cells  # noqa: E402

OUT = Path("/scratch/diogoneiss/explore")
Floats = NDArray[np.float64]


def predictions(model: Any, frame: pd.DataFrame, device: torch.device) -> Floats:
    """B2's guess of every numerical cell with that cell's whole column hidden, the row's real gaps shown as [MASK]."""
    embedder = model.embedder
    shown = frame.astype(object).mask(frame.isna(), "[MASK]")
    out = []
    for index, column in enumerate(embedder.numerical_columns):
        asked = shown.copy()
        asked[column] = "[MASK]"
        with torch.no_grad():
            out.append(model.predict(embedder.encode(asked, device)).numerical_values[index].cpu().numpy())
    return np.stack(out, axis=1).astype(np.float64)


def tilt(guess: Floats, values: Floats) -> tuple[float, float]:
    """(w, v) of one column from validation rows: B2's hidden guesses, and the values with NaN at the gaps."""
    missing = np.isnan(values)
    if missing.sum() < 5 or (~missing).sum() < 5:
        return 0.0, 0.0
    fit: Any = LogisticRegression(C=1.0).fit(guess[:, None], missing)
    return float(fit.coef_[0, 0]), float(np.mean((values[~missing] - guess[~missing]) ** 2))


def run(argv: list[str]) -> None:
    from scripts.explore import cell

    runner: Any = importlib.import_module("src.training.runner")

    experiment, variant, seed = argv[0], argv[1], int(argv[2])
    target = OUT / experiment / "tilt"
    target.mkdir(parents=True, exist_ok=True)
    trained = runner.train_and_evaluate_decoder

    def dump(**kw: Any) -> Any:
        outcome = trained(**kw)
        dataset, fold = kw["dataset"], kw["fold"]
        features = dataset.frame.drop(columns=[dataset.label_column])
        numerical = list(outcome.model.embedder.numerical_columns)
        train, validation = (features.iloc[rows].reset_index(drop=True) for rows in (fold.train_indices, fold.validation_indices))
        cells = outcome.scored_cells
        record = {
            "numerical": numerical,
            "cells": cells[cells["population"] == "induced"].reset_index(drop=True),
            "baselines": dict(mean_mode_baselines(train, dataset.numerical_columns, dataset.categorical_columns)),
            "extremes": {c: (float(train[c].min()), float(train[c].max())) for c in numerical},
        }
        for name, frame in (("validation", validation), ("train", train)):
            record[name] = (predictions(outcome.model, frame, kw["device"]), frame[numerical].to_numpy(dtype=np.float64))
        (target / f"{variant}_s{seed}_f{kw['fold_ordinal']}.pkl").write_bytes(pickle.dumps(record))
        return outcome

    runner.train_and_evaluate_decoder = dump
    cell.main(argv)


def scored(record: dict[str, Any], split: str = "validation") -> list[dict[str, float | str]]:
    """impute_score and its companions of B2, B2 with the tilt, and the LOD reference (told the side by the truth)."""
    cells, guess_values = record["cells"], record[split]
    shifts = {}
    for index, column in enumerate(record["numerical"]):
        w, v = tilt(guess_values[0][:, index], guess_values[1][:, index])
        shifts[column] = (w, v)
    number = (cells["kind"] == "numerical").to_numpy()
    base = cells["imputed"].to_numpy(dtype=object)
    lod, tilted, sign = base.copy(), base.copy(), {}
    for column, (w, v) in shifts.items():
        here = number & (cells["column"] == column).to_numpy()
        if not here.any():
            continue
        observed_mean = float(record["baselines"][column])
        side = float(np.sign(cells.loc[here, "actual"].astype(float).mean() - observed_mean))
        sign[column] = float(np.sign(w) == side)
        tilted[here] = base[here].astype(float) + w * v
        lod[here] = record["extremes"][column][int(side > 0)]
    rows: list[dict[str, float | str]] = []
    for name, fill in (("b2", base), ("tilt", tilted), ("lod", lod)):
        filled = cells.assign(imputed=fill)
        scores = {**score_cells(filled, record["baselines"]).metrics, **distribution_scores(filled, record["baselines"])}
        rows.append({"arm": name, "w_sign": float(np.mean(list(sign.values()))) if sign else float("nan"),
                     "shift": float(np.mean([abs(w * v) for w, v in shifts.values()])),
                     **{k: float(scores[k]) for k in ("impute_score", "dist_score", "mae_num_z") if k in scores}})
    return rows


def read(experiment: str) -> None:
    rows = []
    for path in sorted((OUT / experiment / "tilt").glob("*.pkl")):
        variant, fold = path.stem.rsplit("_f", 1)
        rows += [{"variant": variant, "fold": int(fold), **r} for r in scored(pickle.loads(path.read_bytes()))]
    frame = pd.DataFrame(rows)
    print(frame.drop(columns="fold").groupby(["variant", "arm"], sort=False).mean().round(4).to_string())
    print(frame.groupby("variant")["fold"].nunique().to_string())


def selftest() -> None:
    """The formula on data that follow its model, then the same data with uniform gaps."""
    rng = np.random.default_rng(0)
    mean, noise = rng.normal(size=40_000), rng.normal(scale=0.7, size=40_000)
    # Drawn as the model says: observed x | rest is N(mean, 0.49), and the hidden ones are its tilt by w = 1.5.
    odds = 1.5 * mean + 1.5**2 * 0.49 / 2 - 0.5
    missing = rng.random(40_000) < 1 / (1 + np.exp(-odds))
    x = mean + noise + 1.5 * 0.49 * missing
    w, v = tilt(mean, np.where(missing, np.nan, x))
    assert abs(w - 1.5) < 0.05 and abs(w * v - 1.5 * 0.49) < 0.03, (w, v)
    w, v = tilt(mean, np.where(rng.random(40_000) < 0.4, np.nan, mean + noise))
    assert abs(w * v) < 0.03, (w, v)
    print("selftest ok")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "run":
        run(sys.argv[2:])
    elif mode == "read":
        read(sys.argv[2])
    elif mode == "selftest":
        selftest()
    else:
        sys.exit(__doc__)
