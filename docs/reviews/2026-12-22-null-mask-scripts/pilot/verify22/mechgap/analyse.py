"""Contrasts from cells.csv. usage: python -B analyse.py <out_dir>"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

out = Path(sys.argv[1])
cells = pd.read_csv(out / "cells.csv", dtype={"slope": str})
ARMS = ["b2", "null", "chain5", "b0t"]
for arm in ARMS:
    cells[f"err_{arm}"] = cells[f"imp_{arm}"] - cells["actual"]
MECH = ["date", "transfer", "nswprice", "vicprice", "nswdemand", "vicdemand"]
PAIRS = {"nswdemand:vicdemand": ["nswdemand", "vicdemand"], "date:transfer": ["date", "transfer"], "nswprice:vicprice": ["nswprice", "vicprice"]}
HEAVY = ["vicprice", "nswprice"]
CONTRASTS = [("chain5", "null"), ("chain5", "b0t"), ("b0t", "null"), ("null", "b2"), ("chain5", "b2")]


def nb(values, ratio=0.25):
    v = np.asarray(values, float)
    n = len(v)
    m = v.mean()
    margin = student.ppf(0.975, n - 1) * np.sqrt((1 / n + ratio) * v.var(ddof=1))
    return m, m - margin, m + margin


def fmt(values, ratio=0.25):
    m, lo, hi = nb(values, ratio)
    return f"{np.expm1(m):+.1%} [{np.expm1(lo):+.1%}, {np.expm1(hi):+.1%}]"


def metric(err: np.ndarray, kind: str) -> float:
    return float(np.sqrt(np.mean(err**2))) if kind == "rmse" else float(np.mean(np.abs(err)))


def fold_log_ratios(frame: pd.DataFrame, a: str, b: str, kind: str, scale: bool = False) -> pd.Series:
    """per (slope, draw, fold): log(metric_a / metric_b) on frame's cells."""
    rows = {}
    for key, part in frame.groupby(["slope", "draw", "fold"]):
        s = part["scale_to_common"].to_numpy() if scale else 1.0
        rows[key] = np.log(metric(part[f"err_{a}"].to_numpy() * s, kind) / metric(part[f"err_{b}"].to_numpy() * s, kind))
    return pd.Series(rows)


def contrast(frame: pd.DataFrame, a: str, b: str, kind: str = "rmse", scale: bool = False):
    d = fold_log_ratios(frame, a, b, kind, scale)
    mech, twin = d.xs("2p0", level=0), d.xs("0p0", level=0)
    twin = twin.reindex(mech.index)
    assert len(mech) == 10 and twin.notna().all()
    return mech, twin, mech - twin


def line(label: str, frame: pd.DataFrame, a: str, b: str, kind: str = "rmse", scale: bool = False) -> str:
    mech, twin, net = contrast(frame, a, b, kind, scale)
    n_mech = int((frame["slope"] == "2p0").sum())
    n_twin = int((frame["slope"] == "0p0").sum())
    neg = int((net < 0).sum())
    return f"| {label} | {a} vs {b} | {kind} | {n_mech}/{n_twin} | {fmt(mech)} | {fmt(twin)} | {fmt(net)} | {neg}/10 |"


HEAD = "| cells | contrast | metric | n cells mech/twin | mechanism | twin | net of twin, NB 95% | folds net<0 |\n|---|---|---|---|---|---|---|---|"
subsets = {"all": cells, "partner missing": cells[cells["partner_missing"]], "partner seen": cells[~cells["partner_missing"]]}

print("# 0. Reproduction of the reported numbers (my own code, RMSE)\n")
print(HEAD)
for a, b in CONTRASTS:
    for name, part in subsets.items():
        print(line(name, part, a, b))

print("\n# 1. Net of twin by partner state, RMSE and MAE\n")
print(HEAD)
for kind in ("rmse", "mae"):
    for a, b in CONTRASTS:
        for name in ("all", "partner missing", "partner seen"):
            print(line(name, subsets[name], a, b, kind))

print("\n# 1b. Interaction: (net on partner missing) - (net on partner seen), RMSE and MAE\n")
for kind in ("rmse", "mae"):
    for a, b in CONTRASTS:
        _, _, nm = contrast(subsets["partner missing"], a, b, kind)
        _, _, ns = contrast(subsets["partner seen"], a, b, kind)
        print(f"- {a} vs {b} {kind}: {fmt(nm - ns)}")

print("\n# 1c. Sensitivity of the NB factor (0.25 -> 1000/3500 = 0.2857) and per draw (5 pairs, factor 1/5 + 0.25)\n")
for a, b in CONTRASTS:
    for name in ("all", "partner missing", "partner seen"):
        _, _, net = contrast(subsets[name], a, b)
        per_draw = "; ".join(f"draw {draw}: {fmt(net.xs(draw, level=0))}" for draw in (21, 22))
        print(f"- {a} vs {b}, {name}: factor 0.2857 {fmt(net, 1000 / 3500)}; {per_draw}")

print("\n# 1d. Same, with errors rescaled to a common unit (complete table's SD per column) before pooling columns\n")
print(HEAD)
for a, b in CONTRASTS:
    for name in ("all", "partner missing", "partner seen"):
        print(line(name + " (common units)", subsets[name], a, b, "rmse", True))

print("\n# 2. Per column, per pair, and without the heavy-tailed columns (partner state computed on all six columns)\n")
print(HEAD)
groups = {**{c: [c] for c in MECH}, **PAIRS, "without vicprice,nswprice": [c for c in MECH if c not in HEAVY],
          "without nswprice:vicprice and transfer": ["date", "nswdemand", "vicdemand"]}
for kind in ("rmse", "mae"):
    for a, b in [("chain5", "null"), ("chain5", "b0t"), ("null", "b2"), ("b0t", "null")]:
        for gname, cols in groups.items():
            for name in ("all", "partner missing", "partner seen"):
                part = subsets[name]
                print(line(f"{gname} / {name}", part[part["column"].isin(cols)], a, b, kind))

print("\n# 3. Bias on partner-missing cells (ledger's standardised units), pooled over the 10 folds; per column signed bias\n")
for slope in ("2p0", "0p0"):
    for name in ("partner missing", "partner seen"):
        part = subsets[name][subsets[name]["slope"] == slope]
        table = part.groupby("column")[[f"err_{a}" for a in ARMS]].mean().reindex(MECH)
        table.insert(0, "truth mean", part.groupby("column")["actual"].mean())
        table.insert(0, "n", part.groupby("column").size())
        print(f"## slope {slope}, {name}: signed bias per column (mean imputed - actual)\n")
        print(table.round(3).to_string())
        pooled = {a: part[f"err_{a}"].mean() for a in ARMS}
        absb = {a: table[f"err_{a}"].abs().mean() for a in ARMS}
        print("\npooled signed bias: " + ", ".join(f"{a} {v:+.3f}" for a, v in pooled.items()))
        print("mean over columns of |column bias|: " + ", ".join(f"{a} {v:.3f}" for a, v in absb.items()) + "\n")

print("# 3b. Per-fold bias as the reader computes it (mean over the 10 folds), partner missing, slope 2.0, with NB interval of paired differences\n")
part = subsets["partner missing"]
rows = []
for key, fold in part.groupby(["slope", "draw", "fold"]):
    per_col = fold.groupby("column")[[f"err_{a}" for a in ARMS]].mean()
    rows.append({"slope": key[0], "draw": key[1], "fold": key[2], **{f"bias_{a}": fold[f"err_{a}"].mean() for a in ARMS},
                 **{f"abs_{a}": per_col[f"err_{a}"].abs().mean() for a in ARMS}})
bias = pd.DataFrame(rows).set_index(["slope", "draw", "fold"])
for slope in ("2p0", "0p0"):
    b = bias.xs(slope, level=0)
    print(f"slope {slope}: " + ", ".join(f"{a}: bias {b[f'bias_{a}'].mean():+.3f}, abs {b[f'abs_{a}'].mean():.3f}" for a in ARMS))
b2p, b0p = bias.xs("2p0", level=0), bias.xs("0p0", level=0).reindex(bias.xs("2p0", level=0).index)
for a, bb in CONTRASTS:
    d = b2p[f"abs_{a}"] - b2p[f"abs_{bb}"]
    m, lo, hi = nb(d)
    dn = d - (b0p[f"abs_{a}"] - b0p[f"abs_{bb}"])
    m2, lo2, hi2 = nb(dn)
    print(f"- abs bias {a} - {bb}: mechanism {m:+.3f} [{lo:+.3f}, {hi:+.3f}]; net of twin {m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}]")

print("\n# 3c. MSE = bias^2 + error variance, per column, partner-missing cells, slope 2.0 (pooled over folds)\n")
part = subsets["partner missing"]
for slope in ("2p0", "0p0"):
    p = part[part["slope"] == slope]
    rows = []
    for column, g in p.groupby("column"):
        row = {"column": column, "n": len(g)}
        for a in ARMS:
            e = g[f"err_{a}"]
            row |= {f"mse_{a}": (e**2).mean(), f"bias2_{a}": e.mean() ** 2, f"var_{a}": e.var(ddof=0)}
        rows.append(row)
    t = pd.DataFrame(rows).set_index("column").reindex(MECH)
    print(f"## slope {slope}\n")
    print(t.round(3).to_string())
    tot = t.drop(columns="n").multiply(t["n"], axis=0).sum() / t["n"].sum()
    print("\ncell-weighted over columns (bias2 is the within-column bias^2): " + ", ".join(f"{k} {v:.3f}" for k, v in tot.items()))
    for a, bb in [("chain5", "null"), ("chain5", "b0t"), ("b0t", "null"), ("null", "b2")]:
        dm, dbias, dvar = tot[f"mse_{a}"] - tot[f"mse_{bb}"], tot[f"bias2_{a}"] - tot[f"bias2_{bb}"], tot[f"var_{a}"] - tot[f"var_{bb}"]
        print(f"- {a} - {bb}: dMSE {dm:+.4f} = d bias^2 {dbias:+.4f} ({dbias / dm:.0%}) + d var {dvar:+.4f} ({dvar / dm:.0%})")
    print()

print("# 3d. How concentrated is the squared error? share of each arm's total squared error in its top 1% of cells, slope 2.0\n")
p = cells[cells["slope"] == "2p0"]
for column, g in p.groupby("column"):
    print(f"- {column} (n={len(g)}): " + ", ".join(
        f"{a} {np.sort(g[f'err_{a}'].to_numpy() ** 2)[-max(1, len(g) // 100):].sum() / (g[f'err_{a}'] ** 2).sum():.0%}" for a in ARMS))

print("\n# 4. Full fold table of net log-ratios, RMSE, partner missing\n")
tab = pd.DataFrame({f"{a} vs {b}": contrast(subsets["partner missing"], a, b)[2] for a, b in CONTRASTS})
print(tab.round(3).to_string())
print("\nAdditivity check (chain5 vs null) - (chain5 vs b0t) - (b0t vs null), max abs:",
      float((tab["chain5 vs null"] - tab["chain5 vs b0t"] - tab["b0t vs null"]).abs().max()))
