"""Reads control_<variant>.csv (bag.py). usage: python -B bag_analyse.py <out_dir>"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

out = Path(sys.argv[1])
cells = pd.concat([pd.read_csv(p, dtype={"slope": str}) for p in sorted(out.glob("control_elec5kp_*.csv"))], ignore_index=True)
print("cells", len(cells), "folds", cells.groupby(["slope", "draw"])["fold"].nunique().to_dict())
print("max |re-derived b0t - ledger b0t|:", float((cells["imp_re_b0t"] - cells["imp_b0t"]).abs().max()))
cells = cells.rename(columns={"imp_b0t_bag": "imp_bag"})
ARMS = ["b2", "null", "b0t", "bag", "chain5"]
for arm in ARMS:
    cells[f"err_{arm}"] = cells[f"imp_{arm}"] - cells["actual"]
HEAVY = ["vicprice", "nswprice"]


def fmt(values, ratio=0.25):
    v = np.asarray(values, float)
    n, m = len(v), v.mean()
    margin = student.ppf(0.975, n - 1) * np.sqrt((1 / n + ratio) * v.var(ddof=1))
    return f"{np.expm1(m):+.1%} [{np.expm1(m - margin):+.1%}, {np.expm1(m + margin):+.1%}]"


subsets = {"all": cells, "partner missing": cells[cells["partner_missing"]], "partner seen": cells[~cells["partner_missing"]]}
subsets |= {f"{k}, without vicprice/nswprice": v[~v["column"].isin(HEAVY)] for k, v in list(subsets.items())}
print("\n| cells | contrast | metric | n pairs | mechanism | twin | net of twin | folds net<0 |\n|---|---|---|---|---|---|---|---|")
for kind in ("rmse", "mae"):
    for a, b in [("bag", "b0t"), ("chain5", "bag"), ("chain5", "b0t"), ("bag", "null"), ("b0t", "null"), ("chain5", "null")]:
        for name, part in subsets.items():
            def m(e):
                return np.sqrt(np.mean(e**2)) if kind == "rmse" else np.mean(np.abs(e))
            d = part.groupby(["slope", "draw", "fold"]).apply(lambda g: np.log(m(g[f"err_{a}"].to_numpy()) / m(g[f"err_{b}"].to_numpy())))
            mech, twin = d.xs("2p0", level=0), d.xs("0p0", level=0)
            both = mech.index.intersection(twin.index)
            net = mech.loc[both] - twin.loc[both]
            print(f"| {name} | {a} vs {b} | {kind} | {len(both)} | {fmt(mech)} | {fmt(twin)} | {fmt(net)} | {int((net < 0).sum())}/{len(net)} |")
print("\nbias on partner-missing cells (mean over columns of |column bias|, pooled over folds):")
p = cells[cells["partner_missing"]]
for slope in ("2p0", "0p0"):
    g = p[p["slope"] == slope].groupby("column")[[f"err_{a}" for a in ARMS]].mean()
    print(f"slope {slope}: " + ", ".join(f"{a} {g[f'err_{a}'].abs().mean():.3f}" for a in ARMS))
