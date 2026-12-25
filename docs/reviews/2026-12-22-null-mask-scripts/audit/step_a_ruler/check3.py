"""Part 3 sizes and the one misplaced position of the twin (fold 1, position 367)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

REPO = Path("<repo>")
ROOT = REPO / "results" / "explore-pilots-2026-12-22"
sys.path.insert(0, str(REPO / "docs/reviews/2026-12-22-null-mask-scripts/pilot"))
from ruler_on_pilot_cells import KW, ledgers  # noqa: E402

HERE = Path(__file__).parent
SEED = 21


def load(variant):
    base = variant.split("_", 1)[0]
    cf = pd.read_csv(ROOT / "data" / base / f"{base}_00nan.csv")
    vf = pd.read_csv(ROOT / "data" / base / f"{variant}.csv")
    features = [c for c in cf.columns if c != "class"]
    drivers = json.loads((ROOT / "data" / base / f"{variant}.nsc.json").read_text())["drivers"]
    return cf, vf, features, drivers


def ref_folds(vf):
    labels = LabelEncoder().fit_transform(vf["class"])
    out = []
    for trval, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(vf, labels):
        a, b = next(StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED).split(vf.iloc[trval], labels[trval]))
        out.append((trval[a], trval[b], test))
    return out


for variant in ("elec5kp_nsc2p0_s21_60nan", "elec5kp_nsc0p0_s21_60nan"):
    cf, vf, features, drivers = load(variant)
    gaps = vf[features].isna().to_numpy()
    print(f"\n== {variant}: observed target cells per column available for fitting (mean over the 5 folds)")
    rows = []
    for tr, val, test in ref_folds(vf):
        obs_model = (~gaps[tr]).sum(axis=0)
        obs_ruler = (~gaps[np.concatenate([tr, val])]).sum(axis=0)
        rows.append((obs_model, obs_ruler))
    m = np.mean([r[0] for r in rows], axis=0)
    r = np.mean([r[1] for r in rows], axis=0)
    for j, c in enumerate(features):
        print(f"   {c:<10} real model's training split {m[j]:7.1f} | ruler, all non-test rows {r[j]:7.1f} ({r[j] / m[j] - 1:+.1%}) | "
              f"chain / stage 1 (80% of them, expected) {0.8 * r[j]:7.1f} ({0.8 * r[j] / m[j] - 1:+.1%})")
    print(f"   rows: real model 3500 train + 500 validation; ruler 4000 (+{4000 / 3500 - 1:.1%}); chain and stage 1 fit on about 3200 ({3200 / 3500 - 1:+.1%})")

# The misplaced position
variant = "elec5kp_nsc0p0_s21_60nan"
cf, vf, features, drivers = load(variant)
complete = cf[features].to_numpy(float)
gaps = vf[features].isna().to_numpy()
print("\n== twin, fold 1, position 367: script row 1854, true row 1856")
print(pd.concat([cf.iloc[[1854, 1856]], vf.iloc[[1854, 1856]]], keys=["complete", "variant"]).to_string())
run = next((ROOT / "runs" / "pilot-b2" / f"{variant}_s{SEED}" / "results" / variant).iterdir())
led = ledgers(run)[1]
print(led[led["row"] == 367].to_string())
print("paired columns:", list(drivers))

# effect on pilot-b0, fold 1: the script's mask and row against the true ones
rows_script = np.load(HERE / f"rows_{variant}_fold1.npy")
test_true = ref_folds(vf)[0][2]
ind = led[(led["population"] == "induced") & (led["kind"] == "numerical") & led["column"].isin(list(drivers))]


def b0(test_rows_):
    train = np.ones(len(complete), bool)
    train[test_rows_] = False
    flags = gaps.astype(float)
    shown = np.where(gaps, np.nan, complete)
    out = {}
    for j in range(len(features)):
        others = [c for c in range(len(features)) if c != j]
        x = np.hstack([shown[:, others], flags[:, others]])
        fit = np.where(train & ~gaps[:, j])[0]
        out[j] = np.zeros(len(complete))
        out[j][gaps[:, j]] = HistGradientBoostingRegressor(**KW).fit(x[fit], complete[fit, j]).predict(x[gaps[:, j]])
    return out


def rmse(answer, rows_):
    se = []
    for column in ind["column"].unique():
        cells = ind[ind["column"] == column]
        truth = cells["actual_original_units"].astype(float).to_numpy()
        scaled = cells["actual"].astype(float).to_numpy()
        slope, intercept = np.polyfit(truth, scaled, 1)
        imp = slope * answer[features.index(column)][rows_[cells["row"].to_numpy()]] + intercept
        se.append((imp - scaled) ** 2)
    return float(np.sqrt(np.concatenate(se).mean())), int(sum(len(s) for s in se))


a = rmse(b0(rows_script), rows_script)
b = rmse(b0(test_true), test_true)
print(f"pilot-b0, twin, fold 1, paired columns: RMSE with the script's rows {a[0]:.6f}, with the true rows {b[0]:.6f} ({a[0] / b[0] - 1:+.4%}), {a[1]} cells")
