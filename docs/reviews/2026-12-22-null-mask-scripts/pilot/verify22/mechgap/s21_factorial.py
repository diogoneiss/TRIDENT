"""Draw 21 only (5 pairs): the single-stream chain (pilot-chain) and its single-pass partner (pilot-b0), both fitted on
4,000 rows by ruler_on_pilot_cells.py, against the 3,500-row arms. Separates averaging from chaining as far as the
ledgers allow. usage: python -B s21_factorial.py <repo> <out_dir>"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
root = repo / "results" / "explore-pilots-2026-12-22" / "runs"
cells = pd.read_csv(out / "cells.csv", dtype={"slope": str})
cells = cells[cells["draw"] == 21].copy()
extra = []
for slope in ("2p0", "0p0"):
    variant = f"elec5kp_nsc{slope}_s21_60nan"
    for arm, experiment in (("chain1", "pilot-chain"), ("b0", "pilot-b0")):
        runs = sorted((root / experiment / f"{variant}_s21" / "results" / variant).iterdir())
        run = [r for r in runs if (r / "metrics" / "cv_summary.json").exists()][-1]
        for ledger in sorted((run / "imputation").glob("imputation_fold_*_cells.csv")):
            fold = int(re.search(r"_fold_(\d+)_cells", ledger.name)[1])
            frame = pd.read_csv(ledger)
            frame = frame[(frame["population"] == "induced") & (frame["kind"] == "numerical")][["row", "column", "actual", "imputed"]]
            frame = frame.assign(slope=slope, fold=fold, arm=arm)
            extra.append(frame)
extra = pd.concat(extra)
for arm in ("chain1", "b0"):
    part = extra[extra["arm"] == arm].rename(columns={"imputed": f"imp_{arm}", "actual": f"actual_{arm}"}).drop(columns="arm")
    before = len(cells)
    cells = cells.merge(part, on=["slope", "fold", "row", "column"], how="left", validate="one_to_one")
    assert len(cells) == before and cells[f"imp_{arm}"].notna().all(), arm
    assert np.allclose(cells["actual"], cells[f"actual_{arm}"], atol=1e-6), arm
ARMS = ["b2", "null", "b0", "b0t", "chain1", "chain5"]
for arm in ARMS:
    cells[f"err_{arm}"] = cells[f"imp_{arm}"] - cells["actual"]


def fmt(values, ratio=0.25):
    v = np.asarray(values, float)
    n, m = len(v), v.mean()
    margin = student.ppf(0.975, n - 1) * np.sqrt((1 / n + ratio) * v.var(ddof=1))
    return f"{np.expm1(m):+.1%} [{np.expm1(m - margin):+.1%}, {np.expm1(m + margin):+.1%}]"


subsets = {"all": cells, "partner missing": cells[cells["partner_missing"]], "partner seen": cells[~cells["partner_missing"]]}
print("draw 21, 5 fold pairs; chain1 and b0 fit on 4,000 rows, b0t and chain5 on 3,500\n")
print("| cells | contrast | metric | mechanism | twin | net of twin |\n|---|---|---|---|---|---|")
for kind in ("rmse", "mae"):
    for a, b in [("chain1", "b0"), ("chain5", "chain1"), ("b0t", "b0"), ("chain5", "b0t"), ("chain1", "null"), ("chain5", "null"), ("b0", "null"), ("b0t", "null")]:
        for name, part in subsets.items():
            def m(e):
                return np.sqrt(np.mean(e**2)) if kind == "rmse" else np.mean(np.abs(e))
            d = part.groupby(["slope", "fold"]).apply(lambda g: np.log(m(g[f"err_{a}"].to_numpy()) / m(g[f"err_{b}"].to_numpy())))
            mech, twin = d.xs("2p0", level=0), d.xs("0p0", level=0)
            print(f"| {name} | {a} vs {b} | {kind} | {fmt(mech)} | {fmt(twin)} | {fmt(mech - twin)} |")
print("\nbias on partner-missing cells, mechanism variant (mean over columns of |column bias|, pooled over the 5 folds):")
p = subsets["partner missing"]
for slope in ("2p0", "0p0"):
    g = p[p["slope"] == slope].groupby("column")[[f"err_{a}" for a in ARMS]].mean()
    print(f"slope {slope}: " + ", ".join(f"{a} {g[f'err_{a}'].abs().mean():.3f}" for a in ARMS))
