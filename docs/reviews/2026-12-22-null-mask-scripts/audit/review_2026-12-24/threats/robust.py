"""Robustness of the three headline contrasts to estimator perturbations. Reads cells.pkl only."""
import sys, itertools
import numpy as np, pandas as pd
from scipy.stats import t as student, binomtest, wilcoxon

cells = pd.read_pickle(sys.argv[1])
MECH = ["date", "transfer", "nswprice", "vicprice", "nswdemand", "vicdemand"]
PAIRS = {"date:transfer": ["date", "transfer"], "price": ["nswprice", "vicprice"], "demand": ["nswdemand", "vicdemand"]}
CONTRASTS = [("chain5", "null"), ("null", "b2"), ("chain5", "b2")]
SUBSETS = {"all": lambda c: np.ones(len(c), bool), "pm": lambda c: c.pm.to_numpy(), "ps": lambda c: ~c.pm.to_numpy()}
RHO = 0.25

def nb(d, rho=RHO):
    d = np.asarray(d, float); n = len(d)
    m, s = d.mean(), d.std(ddof=1)
    h = student.ppf(0.975, n - 1) * s * np.sqrt(1 / n + rho)
    return m, m - h, m + h

def fmt(d):
    m, lo, hi = nb(d)
    return f"{100*np.expm1(m):+5.1f}% [{100*np.expm1(lo):+5.1f}, {100*np.expm1(hi):+5.1f}]"

def verdict(d):
    m, lo, hi = nb(d)
    return "-" if hi < 0 else "+" if lo > 0 else "0"

def fold_logratio(c, a, b, stat="rmse", keep=None, cap=None):
    """per (draw, fold) log(stat_a / stat_b); keep = boolean mask; cap = (cap value per cell) for winsorising squared error."""
    if keep is not None:
        c = c[keep]
    ea, eb = c[f"e_{a}"].to_numpy(), c[f"e_{b}"].to_numpy()
    if stat == "rmse":
        la, lb = ea**2, eb**2
        if cap is not None:
            cp = cap[keep] if keep is not None else cap
            la, lb = np.minimum(la, cp), np.minimum(lb, cp)
    else:
        la, lb = np.abs(ea), np.abs(eb)
    g = pd.DataFrame({"draw": c.draw.to_numpy(), "fold": c.fold.to_numpy(), "la": la, "lb": lb}).groupby(["draw", "fold"])[["la", "lb"]].mean()
    out = np.log(g.la / g.lb)
    return (0.5 * out if stat == "rmse" else out).sort_index()

def col_balanced(c, a, b, how="mean", keep=None):
    if keep is not None:
        c = c[keep]
    g = pd.DataFrame({"draw": c.draw.to_numpy(), "fold": c.fold.to_numpy(), "column": c.column.to_numpy(), "la": c[f"e_{a}"].to_numpy()**2, "lb": c[f"e_{b}"].to_numpy()**2}).groupby(["draw", "fold", "column"])[["la", "lb"]].mean()
    lr = 0.5 * np.log(g.la / g.lb)
    return (lr.groupby(["draw", "fold"]).mean() if how == "mean" else lr.groupby(["draw", "fold"]).median()).sort_index()

mech, twin = cells[cells.slope == "2p0"].reset_index(drop=True), cells[cells.slope == "0p0"].reset_index(drop=True)

def trim_mask(c, key, q):
    """drop the top q share of cells by key, within the variant (both draws pooled)."""
    return key <= np.quantile(key, 1 - q)

rows = []
def add(name, a, b, sub, dm, dt):
    dn = dm.values - dt.values
    rows.append({"contrast": f"{a} vs {b}", "subset": sub, "perturbation": name,
                 "mech": fmt(dm), "twin": fmt(dt), "net": fmt(dn), "vm": verdict(dm), "vt": verdict(dt), "vn": verdict(dn),
                 "sign_m": int((dm < 0).sum()), "sign_t": int((dt < 0).sum()), "sign_n": int((dn < 0).sum()),
                 "pm_": np.expm1(dm.mean()), "pt_": np.expm1(dt.mean()), "pn_": np.expm1(dn.mean())})

for a, b in CONTRASTS:
    for sub, f in SUBSETS.items():
        km, kt = f(mech), f(twin)
        add("rmse (headline)", a, b, sub, fold_logratio(mech, a, b, keep=km), fold_logratio(twin, a, b, keep=kt))
        add("mae", a, b, sub, fold_logratio(mech, a, b, "mae", km), fold_logratio(twin, a, b, "mae", kt))
        for q in (0.001, 0.01):
            # by the reference arm's squared error (favours the reference)
            add(f"drop top {q:.1%} by ref SE", a, b, sub,
                fold_logratio(mech, a, b, keep=km & trim_mask(mech, mech[f"e_{b}"].to_numpy()**2, q)),
                fold_logratio(twin, a, b, keep=kt & trim_mask(twin, twin[f"e_{b}"].to_numpy()**2, q)))
            # by the arm's squared error (favours the arm) -- the mirror image
            add(f"drop top {q:.1%} by arm SE", a, b, sub,
                fold_logratio(mech, a, b, keep=km & trim_mask(mech, mech[f"e_{a}"].to_numpy()**2, q)),
                fold_logratio(twin, a, b, keep=kt & trim_mask(twin, twin[f"e_{a}"].to_numpy()**2, q)))
            # symmetric: by the larger of the two arms' squared errors
            sm = np.maximum(mech[f"e_{a}"].to_numpy()**2, mech[f"e_{b}"].to_numpy()**2); st = np.maximum(twin[f"e_{a}"].to_numpy()**2, twin[f"e_{b}"].to_numpy()**2)
            add(f"drop top {q:.1%} by max(arm,ref) SE", a, b, sub, fold_logratio(mech, a, b, keep=km & trim_mask(mech, sm, q)), fold_logratio(twin, a, b, keep=kt & trim_mask(twin, st, q)))
            # model-free: by |truth|
            add(f"drop top {q:.1%} by |truth|", a, b, sub,
                fold_logratio(mech, a, b, keep=km & trim_mask(mech, np.abs(mech.actual.to_numpy()), q)),
                fold_logratio(twin, a, b, keep=kt & trim_mask(twin, np.abs(twin.actual.to_numpy()), q)))
            # winsorise both arms' squared error at the reference's quantile
            capm = np.full(len(mech), np.quantile(mech[f"e_{b}"].to_numpy()**2, 1 - q)); capt = np.full(len(twin), np.quantile(twin[f"e_{b}"].to_numpy()**2, 1 - q))
            add(f"winsorise at ref SE {1-q:.1%}", a, b, sub, fold_logratio(mech, a, b, keep=km, cap=capm), fold_logratio(twin, a, b, keep=kt, cap=capt))
        add("column-balanced mean", a, b, sub, col_balanced(mech, a, b, keep=km), col_balanced(twin, a, b, keep=kt))
        add("per-column median", a, b, sub, col_balanced(mech, a, b, "median", km), col_balanced(twin, a, b, "median", kt))
        for col in MECH:
            add(f"leave out {col}", a, b, sub, fold_logratio(mech, a, b, keep=km & (mech.column != col).to_numpy()), fold_logratio(twin, a, b, keep=kt & (twin.column != col).to_numpy()))
        for name, cols in PAIRS.items():
            add(f"leave out pair {name}", a, b, sub, fold_logratio(mech, a, b, keep=km & (~mech.column.isin(cols)).to_numpy()), fold_logratio(twin, a, b, keep=kt & (~twin.column.isin(cols)).to_numpy()))
        for d in (21, 22):
            add(f"draw {d} alone (n=5)", a, b, sub, fold_logratio(mech, a, b, keep=km & (mech.draw == d).to_numpy()), fold_logratio(twin, a, b, keep=kt & (twin.draw == d).to_numpy()))

res = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 2000); pd.set_option("display.max_colwidth", 60)
for (c, s), part in res.groupby(["contrast", "subset"], sort=False):
    print(f"\n## {c} | {s}")
    print(part[["perturbation", "mech", "sign_m", "twin", "sign_t", "net", "sign_n"]].to_string(index=False))

print("\n\n# SURVIVAL: over all perturbations (excluding the two per-draw n=5 rows), how often the NB interval keeps the headline's verdict")
core = res[~res.perturbation.str.startswith("draw")]
for (c, s), part in core.groupby(["contrast", "subset"], sort=False):
    head = part.iloc[0]
    line = []
    for k, v, p in (("mech", "vm", "pm_"), ("twin", "vt", "pt_"), ("net", "vn", "pn_")):
        same = (part[v] == head[v]).sum()
        flips = part.loc[part[v] != head[v], "perturbation"].tolist()
        line.append(f"{k}: headline {head[v]} kept {same}/{len(part)}, point range [{100*part[p].min():+.1f}%, {100*part[p].max():+.1f}%]" + (f" ; changes under: {flips}" if flips else ""))
    print(f"\n{c} | {s}\n   " + "\n   ".join(line))

print("\n\n# SIGN and WILCOXON tests on the 10 fold log-ratios (two-sided; folds are not independent, descriptive only)")
for a, b in CONTRASTS:
    for sub, f in SUBSETS.items():
        dm, dt = fold_logratio(mech, a, b, keep=f(mech)), fold_logratio(twin, a, b, keep=f(twin)); dn = dm.values - dt.values
        out = []
        for nm, d in (("mech", dm.values), ("twin", dt.values), ("net", dn)):
            k = int((d < 0).sum())
            out.append(f"{nm}: {k}/10 negative, sign p={binomtest(k, 10, 0.5).pvalue:.3f}, wilcoxon p={wilcoxon(d).pvalue:.3f}")
        print(f"{a} vs {b} | {sub}: " + " | ".join(out))
res.to_pickle(sys.argv[2])
