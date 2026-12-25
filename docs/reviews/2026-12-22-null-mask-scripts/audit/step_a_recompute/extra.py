import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist
ROOT = Path(sys.argv[1]); BASE = "elec5kp"
MECH, TWIN = f"{BASE}_nsc2p0_s21_60nan", f"{BASE}_nsc0p0_s21_60nan"
ARMS = {"chain": ("pilot-chain", "induced"), "null": ("pilot-null", "induced_column_wise"), "b2": ("pilot-b2", "induced"), "b0": ("pilot-b0", "induced")}
drv = json.loads((ROOT / "data" / BASE / f"{MECH}.nsc.json").read_text(encoding="utf-8"))["drivers"]
def load(variant, arm, k):
    exp, pop = ARMS[arm]
    run = next((ROOT / "runs" / exp / f"{variant}_s21" / "results" / variant).iterdir())
    df = pd.read_csv(run / "imputation" / f"imputation_fold_{k}_cells.csv")
    df = df[(df["population"] == pop) & (df["kind"] == "numerical") & df["column"].isin(list(drv))]
    return df.set_index(["row", "column"])[["actual", "imputed"]].sort_index()
cells = {}
for v in (MECH, TWIN):
    for k in range(1, 6):
        f = load(v, "b2", k)[["actual"]].copy()
        for a in ARMS: f[a] = load(v, a, k)["imputed"]
        s = set(f.index); f = f.reset_index()
        f["pm"] = [(r, drv[c]) in s for r, c in zip(f["row"], f["column"])]
        cells[(v, k)] = f
def lr(v, a, b, sub=lambda f: f):
    return np.array([np.log(np.sqrt(np.mean((sub(cells[(v, k)])[a] - sub(cells[(v, k)])["actual"]) ** 2)) / np.sqrt(np.mean((sub(cells[(v, k)])[b] - sub(cells[(v, k)])["actual"]) ** 2))) for k in range(1, 6)])
def fmt(d, ratio=0.25):
    d = np.asarray(d); m = d.mean(); q = tdist.ppf(0.975, len(d) - 1)
    h = q * np.sqrt((1 / len(d) + ratio) * d.var(ddof=1)); hp = q * np.sqrt(d.var(ddof=1) / len(d))
    return f"{np.expm1(m):+.1%} [{np.expm1(m-h):+.1%}, {np.expm1(m+h):+.1%}] | plain [{np.expm1(m-hp):+.1%}, {np.expm1(m+hp):+.1%}]"
print("net of twin by partner state, chain vs null")
for name, flag in (("missing", True), ("seen", False)):
    sub = lambda f, flag=flag: f[f["pm"] == flag]
    print(f"  partner {name}: mech {fmt(lr(MECH,'chain','null',sub))} ; twin {fmt(lr(TWIN,'chain','null',sub))} ; net {fmt(lr(MECH,'chain','null',sub)-lr(TWIN,'chain','null',sub))}")
    for a, b in (("b0", "null"), ("chain", "b0"), ("null", "b2"), ("chain", "b2")):
        print(f"     {a} vs {b}: mech {fmt(lr(MECH,a,b,sub))} ; twin {fmt(lr(TWIN,a,b,sub))} ; net {fmt(lr(MECH,a,b,sub)-lr(TWIN,a,b,sub))}")
print("\nNB with test/train = 1000/3500 (the real model's gradient rows; validation 10% held out):")
for v in (MECH,):
    print("  chain vs null", fmt(lr(v, 'chain', 'null'), ratio=1000/3500))
# which interval multiplier makes the upper bound hit zero
d = lr(MECH, 'chain', 'null'); m = d.mean(); s2 = d.var(ddof=1); q = tdist.ppf(0.975, 4)
print(f"  mean {m:.5f} sd {np.sqrt(s2):.5f}; the upper bound reaches zero at an inflation factor (1/n + rho) = {(m/q)**2/s2:.3f} (plain 0.2, NB 0.45)")
print("\nper-column cell counts and partner-missing share, mech / twin")
for v in (MECH, TWIN):
    allc = pd.concat(cells[(v, k)] for k in range(1, 6))
    print(v, allc.groupby("column")["pm"].agg(["size", "mean"]).round(3).to_dict("index"))
# per-column, partner state, pooled over folds: RMSE chain / null
print("\npooled over folds, per column x partner state: rmse chain, null, ratio-1 (mech | twin)")
for c in drv:
    line = f"  {c:10s}"
    for v in (MECH, TWIN):
        allc = pd.concat(cells[(v, k)] for k in range(1, 6)); 
        for flag in (True, False):
            p = allc[(allc["column"] == c) & (allc["pm"] == flag)]
            rc = np.sqrt(np.mean((p["chain"] - p["actual"]) ** 2)); rn = np.sqrt(np.mean((p["null"] - p["actual"]) ** 2))
            line += f" | {'miss' if flag else 'seen'} n={len(p)} {rc:.3f}/{rn:.3f} {rc/rn-1:+.1%}"
    print(line)
# spike share in complete table
comp = pd.read_csv(ROOT / "data" / BASE / f"{BASE}_00nan.csv")
print("\nshare of rows at the modal value per paired column (complete table):", {c: round(float(comp[c].value_counts(normalize=True).iloc[0]), 3) for c in drv})
# the largest cells: how much of the chain-null SSE difference sits in the 20 largest |actual| cells of the mechanism variant
allc = pd.concat([cells[(MECH, k)].assign(fold=k) for k in range(1, 6)], ignore_index=True)
allc["dse"] = (allc["chain"] - allc["actual"]) ** 2 - (allc["null"] - allc["actual"]) ** 2
tot = allc["dse"].sum()
top = allc.reindex(allc["actual"].abs().sort_values(ascending=False).index)
for n in (10, 50, 180):
    print(f"top {n} cells by |actual| carry {top['dse'].head(n).sum()/tot:+.1%} of SSE_chain - SSE_null; by fold {top.head(n)['fold'].value_counts().sort_index().to_dict()} by column {top.head(n)['column'].value_counts().to_dict()}")
print("per fold: SSE diff/N", {k: round(float(g['dse'].mean()), 4) for k, g in allc.groupby('fold')})
