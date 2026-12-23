"""Controls the ledgers cannot give: (i) re-derive pilot-b0t and check it against its ledger, (ii) a bagged
indicator-only arm (BAG fits, each on a random 80% of the fit rows, mean prediction) to separate ensembling from
chaining, (iii) the chain stream by stream, checked against the pilot-chain5 ledger (mean of 5).
CPU only (scikit-learn HistGradientBoosting). Writes control_<variant>.csv in the scratch dir; reads the repo only.

usage: python -B control.py <repo> <out_dir> <variant> [max_folds]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

repo, out, variant = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
max_folds = int(sys.argv[4]) if len(sys.argv) > 4 else 5
sys.path.insert(0, str(repo / "docs" / "reviews" / "2026-12-22-null-mask-scripts"))
from nsc_odds_analogue import KW, chain  # noqa: E402  (read-only import, run with -B)

BAG, STREAMS = 50, 5
root = repo / "results" / "explore-pilots-2026-12-22"
slope, draw = variant.split("_nsc")[1].split("_")[0], int(variant.split("_s")[1].split("_")[0])
seed = draw
MECH = ["date", "transfer", "nswprice", "vicprice", "nswdemand", "vicdemand"]

complete_frame = pd.read_csv(root / "data" / "elec5kp" / "elec5kp_00nan.csv")
features = [c for c in complete_frame.columns if c != "class"]
complete = complete_frame[features].to_numpy(float)
gaps = pd.read_csv(root / "data" / "elec5kp" / f"{variant}.csv")[features].isna().to_numpy()
observed = np.where(gaps, np.nan, complete)
flags = gaps.astype(float)
cells = pd.read_csv(out / "cells.csv", dtype={"slope": str})
cells = cells[(cells["slope"] == slope) & (cells["draw"] == draw)]

encoded = LabelEncoder().fit_transform(complete_frame["class"].to_numpy())
folds = []
for rest, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(encoded)), encoded):
    keep, _val = next(StratifiedShuffleSplit(n_splits=1, test_size=0.1 / 0.8, random_state=seed).split(np.zeros(len(rest)), encoded[rest]))
    folds.append((rest[keep], test))

frames = []
for fold in range(1, max_folds + 1):
    started = time.time()
    train_rows, test_rows = folds[fold - 1]
    train = np.zeros(len(complete), bool)
    train[train_rows] = True
    part = cells[cells["fold"] == fold].copy()
    at_row = test_rows[part["row"].to_numpy()]
    single, bag = {}, {}
    for column in MECH:
        j = features.index(column)
        others = [c for c in range(len(features)) if c != j]
        x = np.hstack([observed[:, others], flags[:, others]])
        fit = np.where(train & ~gaps[:, j])[0]
        target = np.where(gaps[:, j])[0]
        single[j] = np.zeros(len(complete))
        single[j][target] = HistGradientBoostingRegressor(**KW).fit(x[fit], complete[fit, j]).predict(x[target])
        bag[j] = np.zeros(len(complete))
        rng = np.random.default_rng([seed, fold, 9000, j])
        for _ in range(BAG):
            sub = fit[rng.random(len(fit)) >= 0.2]
            bag[j][target] += HistGradientBoostingRegressor(**KW).fit(x[sub], complete[sub, j]).predict(x[target]) / BAG
    t_bag = time.time() - started
    streams = [chain(complete, gaps, train, np.random.default_rng([seed, fold, stream])) for stream in range(STREAMS)]
    answers = {"re_b0t": single, "b0t_bag": bag, "re_chain5": {j: sum(s[j] for s in streams) / STREAMS for j in range(len(features))}}
    answers |= {f"chain_s{k}": streams[k] for k in range(STREAMS)}
    for name, answer in answers.items():
        imputed = np.empty(len(part))
        for column in MECH:
            sel = (part["column"] == column).to_numpy()
            a, b = np.polyfit(part.loc[sel, "actual_original_units"].to_numpy(float), part.loc[sel, "actual"].to_numpy(float), 1)
            imputed[sel] = a * answer[features.index(column)][at_row[sel]] + b
        part[f"imp_{name}"] = imputed
    print(f"{variant} fold {fold}: max |re_b0t - ledger b0t| {np.abs(part['imp_re_b0t'] - part['imp_b0t']).max():.2e}, "
          f"max |re_chain5 - ledger chain5| {np.abs(part['imp_re_chain5'] - part['imp_chain5']).max():.2e}, "
          f"bag {t_bag:.0f}s, total {time.time() - started:.0f}s", flush=True)
    frames.append(part)
    pd.concat(frames, ignore_index=True).to_csv(out / f"control_{variant}.csv", index=False)
