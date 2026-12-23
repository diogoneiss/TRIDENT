"""(1) Is the twin a matched control on partner-missing cells? Reweight the twin's cells, per column, to the mechanism
variant's distribution of the truth (bins of the complete table's values, the modal value its own bin) and recompute.
(2) Where the pooled squared-error gap sits. usage: python -B reweight.py <repo> <out_dir>"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
cells = pd.read_csv(out / "cells.csv", dtype={"slope": str})
bag = pd.concat([pd.read_csv(p, dtype={"slope": str}) for p in sorted(out.glob("control_elec5kp_*.csv"))], ignore_index=True)
cells = cells.merge(bag[["slope", "draw", "fold", "row", "column", "imp_b0t_bag"]].rename(columns={"imp_b0t_bag": "imp_bag"}),
                    on=["slope", "draw", "fold", "row", "column"], validate="one_to_one")
ARMS = ["b2", "null", "b0t", "bag", "chain5"]
for arm in ARMS:
    cells[f"err_{arm}"] = (cells[f"imp_{arm}"] - cells["actual"]) * cells["scale_to_common"]  # complete-table SD units
complete = pd.read_csv(repo / "results" / "explore-pilots-2026-12-22" / "data" / "elec5kp" / "elec5kp_00nan.csv")
MECH = ["date", "transfer", "nswprice", "vicprice", "nswdemand", "vicdemand"]
CONTRASTS = [("chain5", "null"), ("chain5", "b0t"), ("chain5", "bag"), ("b0t", "null"), ("null", "b2")]

cells["bin"] = -1
for column in MECH:
    values = complete[column]
    mode = values.value_counts().index[0]
    has_mode = values.value_counts(normalize=True).iloc[0] > 0.05
    edges = np.unique(np.quantile(values[~np.isclose(values, mode)] if has_mode else values, np.linspace(0, 1, 11)))
    sel = cells["column"] == column
    truth = cells.loc[sel, "actual_original_units"].to_numpy(float)
    bins = np.clip(np.searchsorted(edges, truth, side="right") - 1, 0, len(edges) - 2)
    if has_mode:
        bins = np.where(np.isclose(truth, mode), 99, bins)
    cells.loc[sel, "bin"] = bins


def fmt(values, ratio=0.25):
    v = np.asarray(values, float)
    n, m = len(v), v.mean()
    margin = student.ppf(0.975, n - 1) * np.sqrt((1 / n + ratio) * v.var(ddof=1))
    return f"{np.expm1(m):+.1%} [{np.expm1(m - margin):+.1%}, {np.expm1(m + margin):+.1%}]"


def wrmse(err, w):
    return np.sqrt(np.sum(w * err**2) / np.sum(w))


def wmae(err, w):
    return np.sum(w * np.abs(err)) / np.sum(w)


print("# 1. Twin reweighted to the mechanism variant's truth distribution (per column and draw), errors in complete-table SD units\n")
for state, label in ((True, "partner missing"), (False, "partner seen"), (None, "all")):
    part = cells if state is None else cells[cells["partner_missing"] == state]
    mech, twin = part[part["slope"] == "2p0"], part[part["slope"] == "0p0"].copy()
    target = mech.groupby(["draw", "column", "bin"]).size() / mech.groupby("draw").size()
    source = twin.groupby(["draw", "column", "bin"]).size() / twin.groupby("draw").size()
    ratio = (target / source).rename("w")
    missing_mass = float(target[~target.index.isin(source.index)].groupby(level=0).sum().max()) if (~target.index.isin(source.index)).any() else 0.0
    twin = twin.join(ratio, on=["draw", "column", "bin"])
    twin["w"] = twin["w"].fillna(0.0)
    ess = twin.groupby(["draw", "fold"])["w"].apply(lambda w: w.sum() ** 2 / (w**2).sum())
    n = twin.groupby(["draw", "fold"]).size()
    print(f"## {label}: effective sample size of the twin's weights per fold: mean {ess.mean():.0f} of {n.mean():.0f} cells "
          f"(min {ess.min():.0f}); mechanism mass in bins the twin lacks: {missing_mass:.2%}; max weight {twin['w'].max():.1f}")
    print(f"   weighted twin truth mean per column (ledger units) vs mechanism: "
          + ", ".join(f"{c} {np.average(twin.loc[twin['column'] == c, 'actual'], weights=twin.loc[twin['column'] == c, 'w']):+.2f}/{mech.loc[mech['column'] == c, 'actual'].mean():+.2f}" for c in MECH))
    for kind, f in (("rmse", wrmse), ("mae", wmae)):
        for a, b in CONTRASTS:
            dm = mech.groupby(["draw", "fold"]).apply(lambda g: np.log(f(g[f"err_{a}"].to_numpy(), np.ones(len(g))) / f(g[f"err_{b}"].to_numpy(), np.ones(len(g)))))
            dt = twin.groupby(["draw", "fold"]).apply(lambda g: np.log(f(g[f"err_{a}"].to_numpy(), np.ones(len(g))) / f(g[f"err_{b}"].to_numpy(), np.ones(len(g)))))
            dw = twin.groupby(["draw", "fold"]).apply(lambda g: np.log(f(g[f"err_{a}"].to_numpy(), g["w"].to_numpy()) / f(g[f"err_{b}"].to_numpy(), g["w"].to_numpy())))
            net_w = dm - dw
            print(f"- {kind} {a} vs {b}: mechanism {fmt(dm)}; twin as is {fmt(dt)}, net {fmt(dm - dt)}; twin reweighted {fmt(dw)}, net {fmt(net_w)} ({int((net_w < 0).sum())}/10 folds < 0)")
    # bias of each arm on the reweighted twin: what selection on the truth alone does
    bias_t = {a: np.mean([abs(np.average(g[f"err_{a}"], weights=g["w"])) for _, g in twin[twin["w"] > 0].groupby("column")]) for a in ARMS}
    bias_m = {a: np.mean([abs(g[f"err_{a}"].mean()) for _, g in mech.groupby("column")]) for a in ARMS}
    print("   mean over columns of |bias|, complete-table SD units: mechanism " + ", ".join(f"{a} {v:.3f}" for a, v in bias_m.items())
          + "; reweighted twin " + ", ".join(f"{a} {v:.3f}" for a, v in bias_t.items()) + "\n")

print("# 2. Where the pooled squared-error gap sits (ledger units, mechanism variant and twin, all 10 folds pooled)\n")
raw = pd.read_csv(out / "cells.csv", dtype={"slope": str}).merge(
    bag[["slope", "draw", "fold", "row", "column", "imp_b0t_bag"]].rename(columns={"imp_b0t_bag": "imp_bag"}), on=["slope", "draw", "fold", "row", "column"])
for arm in ARMS:
    raw[f"sq_{arm}"] = (raw[f"imp_{arm}"] - raw["actual"]) ** 2
for slope in ("2p0", "0p0"):
    p = raw[raw["slope"] == slope]
    for a, b in [("chain5", "null"), ("chain5", "b0t"), ("b0t", "null"), ("null", "b2")]:
        gap = p[f"sq_{a}"] - p[f"sq_{b}"]
        total = gap.sum()
        by_state = gap.groupby(p["partner_missing"]).sum()
        by_col = gap.groupby(p["column"]).sum()
        heavy = gap[p["column"].isin(["vicprice", "nswprice"])].sum()
        print(f"- slope {slope}, {a} - {b}: SSE gap {total:+.0f} ({total / p[f'sq_{b}'].sum():+.1%} of the reference's SSE); "
              f"partner missing {by_state.get(True, 0) / total:.0%}, partner seen {by_state.get(False, 0) / total:.0%}; "
              f"vicprice+nswprice {heavy / total:.0%}; by column " + ", ".join(f"{c} {by_col[c] / total:.0%}" for c in MECH))
