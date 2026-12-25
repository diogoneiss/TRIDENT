"""(1) Is the null arm's MCAR cost a point-mass effect? (2) what does averaging two Transformers buy? Reads cells.pkl + the complete table."""
import sys
import numpy as np, pandas as pd
from scipy.stats import t as student
cells = pd.read_pickle(sys.argv[1])
complete = pd.read_csv("results/explore-pilots-2026-12-22/data/elec5kp/elec5kp_00nan.csv")
MECH = ["date", "transfer", "nswprice", "vicprice", "nswdemand", "vicdemand"]
pct = lambda x: 100 * np.expm1(x)
def nb(d, rho=0.25):
    d = np.asarray(d, float); n = len(d); m, s = d.mean(), d.std(ddof=1); h = student.ppf(0.975, n-1)*s*np.sqrt(1/n+rho)
    return f"{pct(m):+5.1f}% [{pct(m-h):+5.1f}, {pct(m+h):+5.1f}] {int((d<0).sum())}/{n} folds<0"
def lr(c, a, b, stat="rmse"):
    la, lb = (c[a]**2, c[b]**2) if stat == "rmse" else (c[a].abs(), c[b].abs())
    g = pd.DataFrame({"draw": c.draw, "fold": c.fold, "la": la, "lb": lb}).groupby(["draw", "fold"])[["la", "lb"]].mean()
    return ((0.5 if stat == "rmse" else 1.0) * np.log(g.la / g.lb)).sort_index()

modes = {c: complete[c].mode().iloc[0] for c in MECH}; share = {c: float((complete[c] == modes[c]).mean()) for c in MECH}
print("share of table rows at the column's modal value:", {c: round(s, 3) for c, s in share.items()})
orig = np.array([complete[c].to_numpy()[r] for r, c in zip(cells.trow, cells.column)])
cells["at_mode"] = [(share[c] > 0.05) and (v == modes[c]) for c, v in zip(cells.column, orig)]
mech, twin = cells[cells.slope == "2p0"], cells[cells.slope == "0p0"]
print("scored cells at a point mass: twin %.1f%%, mechanism %.1f%%" % (100*twin.at_mode.mean(), 100*mech.at_mode.mean()))

print("\n# 1. null vs b2, by whether the truth sits on a point mass (transfer, vicprice, vicdemand have one)")
for name, c in (("twin", twin), ("mechanism", mech)):
    for stat in ("rmse", "mae"):
        print(f"{name} {stat}: all cells {nb(lr(c,'e_null','e_b2',stat))} | at-mode cells only {nb(lr(c[c.at_mode],'e_null','e_b2',stat))} | all but at-mode cells {nb(lr(c[~c.at_mode],'e_null','e_b2',stat))} | the three columns without a point mass {nb(lr(c[c.column.isin(['date','nswprice','nswdemand'])],'e_null','e_b2',stat))}")
    d = c.e_null**2 - c.e_b2**2
    print(f"   {name}: share of the SSE gap (null - b2) on at-mode cells: {100*d[c.at_mode].sum()/d.sum():.0f}% (they are {100*c.at_mode.mean():.0f}% of cells and {100*(c.e_b2[c.at_mode]**2).sum()/(c.e_b2**2).sum():.1f}% of B2's SSE)")
    am = c[c.at_mode]
    print(f"   {name}, at-mode cells: RMSE b2 {np.sqrt((am.e_b2**2).mean()):.3f} null {np.sqrt((am.e_null**2).mean()):.3f} chain5 {np.sqrt((am.e_chain5**2).mean()):.3f} b0t {np.sqrt((am.e_b0t**2).mean()):.3f} | MAE b2 {am.e_b2.abs().mean():.3f} null {am.e_null.abs().mean():.3f} chain5 {am.e_chain5.abs().mean():.3f} b0t {am.e_b0t.abs().mean():.3f}")
print("net of twin, null vs b2, excluding at-mode cells in both variants: RMSE", nb(lr(mech[~mech.at_mode],'e_null','e_b2').values - lr(twin[~twin.at_mode],'e_null','e_b2').values), "| MAE", nb(lr(mech[~mech.at_mode],'e_null','e_b2','mae').values - lr(twin[~twin.at_mode],'e_null','e_b2','mae').values))
print("ruler vs null excluding at-mode cells: mech", nb(lr(mech[~mech.at_mode],'e_chain5','e_null')), "| twin", nb(lr(twin[~twin.at_mode],'e_chain5','e_null')), "| net", nb(lr(mech[~mech.at_mode],'e_chain5','e_null').values - lr(twin[~twin.at_mode],'e_chain5','e_null').values))
print("ruler vs null on at-mode cells: mech", nb(lr(mech[mech.at_mode],'e_chain5','e_null')), "| twin", nb(lr(twin[twin.at_mode],'e_chain5','e_null')))

print("\n# 2. What averaging buys a Transformer: the mean of the B2 and null-arm fills (two different single models, same cells)")
for c in (cells,):
    c["e_avg"] = 0.5 * (c.e_b2 + c.e_null)
mech, twin = cells[cells.slope == "2p0"], cells[cells.slope == "0p0"]
for a, b in (("e_avg", "e_b2"), ("e_avg", "e_null"), ("e_chain5", "e_avg"), ("e_chain5", "e_null"), ("e_chain5", "e_b2")):
    for sub, f in (("all", lambda x: x), ("pm", lambda x: x[x.pm]), ("ps", lambda x: x[~x.pm])):
        dm, dt = lr(f(mech), a, b), lr(f(twin), a, b)
        print(f"{a[2:]} vs {b[2:]} | {sub}: mech {nb(dm)} | twin {nb(dt)} | net {nb(dm.values - dt.values)}")
print("error correlation between the two Transformers on the twin: %.3f; mechanism: %.3f" % (np.corrcoef(twin.e_b2, twin.e_null)[0,1], np.corrcoef(mech.e_b2, mech.e_null)[0,1]))
print("error correlation ruler vs null on the twin: %.3f; ruler vs b2: %.3f" % (np.corrcoef(twin.e_chain5, twin.e_null)[0,1], np.corrcoef(twin.e_chain5, twin.e_b2)[0,1]))
# theoretical gain from averaging K equally good models with pairwise error correlation r: MSE_K/MSE_1 = r + (1-r)/K
for nm, r in (("twin", np.corrcoef(twin.e_b2, twin.e_null)[0,1]),):
    for K in (2, 5, 10, 50):
        print(f"   if K null-arm seeds had the same pairwise error correlation as b2/null on the {nm} ({r:.3f}): RMSE change from averaging K = {100*(np.sqrt(r+(1-r)/K)-1):+.1f}%")
