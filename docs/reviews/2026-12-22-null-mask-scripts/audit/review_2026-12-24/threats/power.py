import sys, numpy as np, pandas as pd
from scipy.stats import t as student
cells = pd.read_pickle(sys.argv[1])
mech, twin = cells[cells.slope == "2p0"].reset_index(drop=True), cells[cells.slope == "0p0"].reset_index(drop=True)
def lr(c, a, b, how):
    ea, eb = c[f"e_{a}"].to_numpy(), c[f"e_{b}"].to_numpy()
    if how == "mae":
        g = pd.DataFrame({"draw": c.draw, "fold": c.fold, "la": np.abs(ea), "lb": np.abs(eb)}).groupby(["draw", "fold"]).mean(); return np.log(g.la/g.lb).sort_index().values
    if how == "colbal":
        g = pd.DataFrame({"draw": c.draw, "fold": c.fold, "column": c.column, "la": ea**2, "lb": eb**2}).groupby(["draw", "fold", "column"]).mean()
        return (0.5*np.log(g.la/g.lb)).groupby(["draw", "fold"]).mean().sort_index().values
    la, lb = ea**2, eb**2
    if how == "wins999":
        cap = np.quantile(lb, 0.999); la, lb = np.minimum(la, cap), np.minimum(lb, cap)
    g = pd.DataFrame({"draw": c.draw, "fold": c.fold, "la": la, "lb": lb}).groupby(["draw", "fold"]).mean(); return (0.5*np.log(g.la/g.lb)).sort_index().values
k9, k19 = student.ppf(0.975, 9) * np.sqrt(1/10 + 0.25), student.ppf(0.975, 19) * np.sqrt(1/20 + 0.25)
print("paired SD of the 10 fold log-ratios, and the NB half-width it implies with 10 pairs (2 seeds) and 20 pairs (4 seeds); 5.5 assumed SD 1-2%")
for a, b in (("null", "b2"), ("chain5", "null")):
    for how in ("rmse", "mae", "wins999", "colbal"):
        dm, dt = lr(mech, a, b, how), lr(twin, a, b, how); dn = dm - dt
        print(f"{a} vs {b} {how:8s}: absolute mean {100*dm.mean():+.1f} SD {100*dm.std(ddof=1):.1f} (hw10 {100*k9*dm.std(ddof=1):.1f}, hw20 {100*k19*dm.std(ddof=1):.1f}) | twin mean {100*dt.mean():+.1f} SD {100*dt.std(ddof=1):.1f} | primary (net) mean {100*dn.mean():+.1f} SD {100*dn.std(ddof=1):.1f} (hw10 {100*k9*dn.std(ddof=1):.1f}) | mean/SD abs {abs(dm.mean())/dm.std(ddof=1):.1f}, net {abs(dn.mean())/dn.std(ddof=1):.1f}")
