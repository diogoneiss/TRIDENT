import sys, numpy as np, pandas as pd
from scipy.stats import t as student
c = pd.read_pickle(sys.argv[1])
MECH = ["date", "transfer", "nswprice", "vicprice", "nswdemand", "vicdemand"]
def nb(d, rho=0.25):
    d = np.asarray(d, float); n = len(d); m, s = d.mean(), d.std(ddof=1)
    h = student.ppf(0.975, n - 1) * s * np.sqrt(1 / n + rho); return m, m - h, m + h
def f(d):
    m, lo, hi = nb(d); return f"{100*np.expm1(m):+.1f}% [{100*np.expm1(lo):+.1f}, {100*np.expm1(hi):+.1f}] ({int((np.asarray(d)<0).sum())}/{len(d)}<0) sd={100*np.std(d,ddof=1):.2f}"
def lr(x, a, b, stat="rmse"):
    if stat == "rmse":
        g = x.assign(la=x[f"e_{a}"]**2, lb=x[f"e_{b}"]**2).groupby(["draw", "fold"])[["la", "lb"]].mean(); return (0.5*np.log(g.la/g.lb)).sort_index()
    g = x.assign(la=x[f"e_{a}"].abs(), lb=x[f"e_{b}"].abs()).groupby(["draw", "fold"])[["la", "lb"]].mean(); return np.log(g.la/g.lb).sort_index()
M, T = c[c.slope == "2p0"], c[c.slope == "0p0"]
print("# A. headlines")
for a, b in (("chain5", "null"), ("null", "b2"), ("chain5", "b2")):
    dm, dt = lr(M, a, b), lr(T, a, b)
    print(a, "vs", b, "| mech", f(dm), "| twin", f(dt), "| net", f(dm.values - dt.values))
    dm, dt = lr(M[M.pm], a, b), lr(T[T.pm], a, b)
    print("   pm: mech", f(dm), "| twin", f(dt), "| net", f(dm.values - dt.values))
    dm, dt = lr(M, a, b, "mae"), lr(T, a, b, "mae")
    print("   MAE: mech", f(dm), "| twin", f(dt), "| net", f(dm.values - dt.values))

print("\n# B. fold scale per column: sd of original units per 1 standardized unit (slope of orig on actual), mech vs twin")
rows = []
for (s, d, fo, col), g in c.groupby(["slope", "draw", "fold", "column"]):
    sl, ic = np.polyfit(g.actual, g.orig, 1)
    rows.append((s, d, fo, col, sl, ic))
sc = pd.DataFrame(rows, columns=["slope", "draw", "fold", "column", "scale", "center"])
piv = sc.pivot_table(index=["draw", "fold", "column"], columns="slope", values=["scale", "center"])
piv["scale_ratio_mech_over_twin"] = piv[("scale", "2p0")] / piv[("scale", "0p0")]
print(piv.groupby("column").agg(["mean", "min", "max"]).round(4).to_string())

print("\n# C. tail: share of each arm's SSE on the 36 largest null-SE cells, mech and twin")
for nm, X in (("mech", M), ("twin", T)):
    k = (X.e_null**2).nlargest(36).index
    top = X.loc[k]
    print(nm, "null share", round(float((top.e_null**2).sum() / (X.e_null**2).sum()), 3), "cols", top.column.value_counts().to_dict(), "pm", int(top.pm.sum()),
          "truth min/med/max", round(top.actual.min(), 1), round(top.actual.median(), 1), round(top.actual.max(), 1),
          "mean imp", {a: round(float(top[f"e_{a}"].add(top.actual).mean()), 2) for a in ("b2", "null", "b0t", "chain5")}, "mean truth", round(top.actual.mean(), 2))
    print("   vicprice share of null SSE:", round(float((X[X.column == "vicprice"].e_null**2).sum() / (X.e_null**2).sum()), 3),
          "| SSE share per column", (X.assign(se=X.e_null**2).groupby("column").se.sum() / (X.e_null**2).sum()).round(3).to_dict())
    print("   cell count per column", X.column.value_counts().to_dict())

print("\n# D. original-units RMSE (unscaled) pooled per fold, vicprice and all: is the tail weight a scaling effect?")
c2 = c.merge(sc, on=["slope", "draw", "fold", "column"])
for a in ("b2", "null", "chain5"):
    c2[f"eo_{a}"] = c2[f"e_{a}"] * c2["scale"]
# standardise by the COMPLETE-table sd per column (same unit in mech and twin)
import os
comp = pd.read_csv(sys.argv[2])
sdc = comp[MECH].std()
for a in ("b2", "null", "chain5"):
    c2[f"e_{a}"] = c2[f"eo_{a}"] / c2.column.map(sdc)
M2, T2 = c2[c2.slope == "2p0"], c2[c2.slope == "0p0"]
print("  common unit (complete-table SD):")
for a, b in (("chain5", "null"), ("null", "b2"), ("chain5", "b2")):
    dm, dt = lr(M2, a, b), lr(T2, a, b)
    print("  ", a, "vs", b, "| mech", f(dm), "| twin", f(dt), "| net", f(dm.values - dt.values))
    dm, dt = lr(M2[M2.pm], a, b), lr(T2[T2.pm], a, b)
    print("      pm: mech", f(dm), "| twin", f(dt), "| net", f(dm.values - dt.values))
for nm, X in (("mech", M2), ("twin", T2)):
    print("  ", nm, "SSE share per column, common unit", (X.assign(se=X.e_null**2).groupby("column").se.sum() / (X.e_null**2).sum()).round(3).to_dict())
