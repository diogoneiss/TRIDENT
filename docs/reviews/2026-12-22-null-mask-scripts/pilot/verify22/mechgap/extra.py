"""Extra adversarial checks. usage: python -B extra.py <repo> <out_dir>"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
cells = pd.read_csv(out / "cells.csv", dtype={"slope": str})
ARMS = ["b2", "null", "chain5", "b0t"]
MECH = ["date", "transfer", "nswprice", "vicprice", "nswdemand", "vicdemand"]
for arm in ARMS:
    cells[f"err_{arm}"] = cells[f"imp_{arm}"] - cells["actual"]
CONTRASTS = [("chain5", "null"), ("chain5", "b0t"), ("b0t", "null"), ("null", "b2"), ("chain5", "b2")]


def nb(values, ratio=0.25):
    v = np.asarray(values, float)
    n = len(v)
    m = v.mean()
    margin = student.ppf(0.975, n - 1) * np.sqrt((1 / n + ratio) * v.var(ddof=1))
    return m, m - margin, m + margin


def fmt(values):
    m, lo, hi = nb(values)
    return f"{np.expm1(m):+.1%} [{np.expm1(lo):+.1%}, {np.expm1(hi):+.1%}]"


print("# A. Share of the pooled squared error (all six columns, mechanism variant) by column, and in the largest cells\n")
mech = cells[cells["slope"] == "2p0"]
for arm in ARMS:
    sq = mech[f"err_{arm}"] ** 2
    by = sq.groupby(mech["column"]).sum() / sq.sum()
    top = np.sort(sq.to_numpy())[::-1]
    print(f"- {arm}: " + ", ".join(f"{c} {by[c]:.0%}" for c in MECH) + f"; top 36 cells (0.1%) {top[:36].sum() / top.sum():.0%}, top 360 (1%) {top[:360].sum() / top.sum():.0%}")
tw = cells[cells["slope"] == "0p0"]
for arm in ("null", "chain5"):
    sq = tw[f"err_{arm}"] ** 2
    by = sq.groupby(tw["column"]).sum() / sq.sum()
    top = np.sort(sq.to_numpy())[::-1]
    print(f"- twin {arm}: " + ", ".join(f"{c} {by[c]:.0%}" for c in MECH) + f"; top 360 (1%) {top[:360].sum() / top.sum():.0%}")

print("\n# B. Column-balanced contrast: per fold, the mean over the six columns of log(RMSE_a / RMSE_b); net of twin\n")
subsets = {"all": cells, "partner missing": cells[cells["partner_missing"]], "partner seen": cells[~cells["partner_missing"]]}
for kind in ("rmse", "mae"):
    for a, b in CONTRASTS:
        for name, part in subsets.items():
            def m(e):
                return np.sqrt(np.mean(e**2)) if kind == "rmse" else np.mean(np.abs(e))
            per = part.groupby(["slope", "draw", "fold", "column"]).apply(lambda g: np.log(m(g[f"err_{a}"].to_numpy()) / m(g[f"err_{b}"].to_numpy())))
            d = per.groupby(level=[0, 1, 2]).mean()
            mech_d, twin_d = d.xs("2p0", level=0), d.xs("0p0", level=0)
            net = mech_d - twin_d.reindex(mech_d.index)
            print(f"- {kind} {a} vs {b}, {name}: mechanism {fmt(mech_d)}, twin {fmt(twin_d)}, net {fmt(net)}, folds net<0 {int((net < 0).sum())}/10")

print("\n# C. Winsorised RMSE: squared errors capped per (variant, fold, column) at the reference-free 99th percentile of the four arms' pooled |error|\n")
w = cells.copy()
cap = w.groupby(["slope", "draw", "fold", "column"])[[f"err_{a}" for a in ARMS]].transform(lambda s: s.abs().quantile(0.99)).max(axis=1)
for arm in ARMS:
    w[f"err_{arm}"] = w[f"err_{arm}"].clip(-cap, cap)
wsub = {"all": w, "partner missing": w[w["partner_missing"]], "partner seen": w[~w["partner_missing"]]}
for a, b in CONTRASTS:
    for name, part in wsub.items():
        d = part.groupby(["slope", "draw", "fold"]).apply(lambda g: np.log(np.sqrt(np.mean(g[f"err_{a}"] ** 2)) / np.sqrt(np.mean(g[f"err_{b}"] ** 2))))
        mech_d, twin_d = d.xs("2p0", level=0), d.xs("0p0", level=0)
        net = mech_d - twin_d.reindex(mech_d.index)
        print(f"- {a} vs {b}, {name}: mechanism {fmt(mech_d)}, twin {fmt(twin_d)}, net {fmt(net)}, folds net<0 {int((net < 0).sum())}/10")

print("\n# D. Point masses in the complete table, and the transfer column split by whether the truth is the modal value\n")
complete = pd.read_csv(repo / "results" / "explore-pilots-2026-12-22" / "data" / "elec5kp" / "elec5kp_00nan.csv")
for c in MECH:
    vc = complete[c].value_counts(normalize=True)
    print(f"- {c}: modal value {vc.index[0]} holds {vc.iloc[0]:.1%} of rows; {complete[c].nunique()} distinct; skew {complete[c].skew():+.2f}; kurtosis {complete[c].kurt():+.1f}")
for c in ("transfer", "vicprice", "vicdemand"):
    mode = complete[c].value_counts().index[0]
    part = cells[(cells["column"] == c)].copy()
    part["at_mode"] = np.isclose(part["actual_original_units"], mode)
    for (slope, pm, at_mode), g in part.groupby(["slope", "partner_missing", "at_mode"]):
        print(f"  - {c} slope {slope} partner_missing {pm} truth at mode {at_mode}: n {len(g)}, truth mean {g['actual'].mean():+.2f}, RMSE "
              + ", ".join(f"{a} {np.sqrt((g[f'err_{a}'] ** 2).mean()):.3f}" for a in ARMS)
              + "; bias " + ", ".join(f"{a} {g[f'err_{a}'].mean():+.3f}" for a in ARMS))

print("\n# E. Composition: the mechanism's scored cells are not the twin's. Truth mean/SD (ledger units) by variant and partner state\n")
print(cells.groupby(["slope", "partner_missing", "column"])["actual"].agg(["size", "mean", "std"]).round(3).to_string())
print("\nledger unit / complete-table SD unit (scale_to_common), mean by variant and column: >1 means the ledger's unit is smaller than the complete table's SD")
print((1 / cells.groupby(["slope", "column"])["scale_to_common"].mean()).round(3).unstack(0).to_string())
