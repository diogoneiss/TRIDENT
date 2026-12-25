"""Part 2: sentinel test. Replace every gap cell's truth by a sentinel; outputs must be bit-identical.
Part 2b: replace held-out rows' OBSERVED cells by a sentinel in the TARGET array only is not separable (same Z),
so instead count which rows any .fit target can come from (train & ~M) -- by reading -- and test that perturbing the
observed cells of held-out rows changes predictions only for held-out rows (inputs), not the fitted models:
predictions on TRAIN-row gaps must be unchanged for single-pass and two_stage stage... (chain: same).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

REPO = Path("<repo>")
ROOT = REPO / "results" / "explore-pilots-2026-12-22"
sys.path.insert(0, str(REPO / "docs/reviews/2026-12-22-null-mask-scripts/pilot"))
from ruler_on_pilot_cells import KW, chain, two_stage  # noqa: E402

HERE = Path(__file__).parent
variant, fold, seed = "elec5kp_nsc2p0_s21_60nan", 1, 21
base = variant.split("_", 1)[0]
complete_frame = pd.read_csv(ROOT / "data" / base / f"{base}_00nan.csv")
variant_frame = pd.read_csv(ROOT / "data" / base / f"{variant}.csv")
features = [c for c in complete_frame.columns if c != "class"]
complete = complete_frame[features].to_numpy(float)
gaps = variant_frame[features].isna().to_numpy()
rows = np.load(HERE / f"rows_{variant}_fold{fold}.npy")
train = np.ones(len(complete), bool)
train[rows[rows >= 0]] = False


def single(Z: np.ndarray) -> dict[int, np.ndarray]:
    flags = gaps.astype(float)
    shown = np.where(gaps, np.nan, Z)
    out = {}
    for j in range(len(features)):
        others = [c for c in range(len(features)) if c != j]
        x = np.hstack([shown[:, others], flags[:, others]])
        fit = np.where(train & ~gaps[:, j])[0]
        out[j] = np.zeros(len(Z))
        out[j][gaps[:, j]] = HistGradientBoostingRegressor(**KW).fit(x[fit], Z[fit, j]).predict(x[gaps[:, j]])
    return out


def run_all(Z: np.ndarray) -> dict[str, dict[int, np.ndarray]]:
    return {
        "chain(sweeps=3,keep=2)": chain(Z, gaps, train, np.random.default_rng([seed, fold]), sweeps=3, keep=2),
        "two_stage mean": two_stage(Z, gaps, train, np.random.default_rng([seed, fold, 1]), draw=False),
        "two_stage draw": two_stage(Z, gaps, train, np.random.default_rng([seed, fold, 2]), draw=True),
        "single pass (b0)": single(Z),
    }


ref = run_all(complete)
# (a) every gap truth -> sentinel
for label, sentinel in (("1e9", 1e9), ("NaN", np.nan)):
    Zs = np.where(gaps, sentinel, complete)
    try:
        alt = run_all(Zs)
    except Exception as exc:  # a NaN target would raise
        print(f"gap truths -> {label}: raised {type(exc).__name__}: {exc}")
        continue
    for name in ref:
        same = all(np.array_equal(ref[name][j], alt[name][j]) for j in ref[name])
        print(f"gap truths -> {label}: {name}: bit-identical {same}")

# (b) observed cells of held-out rows -> shifted. Fitted models must not move: predictions at TRAIN-row gaps identical.
Zt = complete.copy()
held_obs = (~train)[:, None] & ~gaps
Zt[held_obs] = Zt[held_obs] * 3.0 + 7.0
alt = run_all(Zt)
for name in ref:
    same_train = all(np.array_equal(ref[name][j][train], alt[name][j][train]) for j in ref[name])
    moved_test = any(not np.array_equal(ref[name][j][~train], alt[name][j][~train]) for j in ref[name])
    print(f"held-out rows' observed cells perturbed: {name}: train-row gap predictions identical {same_train}; held-out predictions moved {moved_test}")
