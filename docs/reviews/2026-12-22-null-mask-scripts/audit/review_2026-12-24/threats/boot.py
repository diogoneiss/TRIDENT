"""Row-clustered bootstrap (table rows, both draws and both variants move together; models fixed), cell-level
bootstrap within fold, tail anatomy, fresh-vs-repeated cells, per-column twin tax. Reads cells.pkl only."""
import sys
import numpy as np, pandas as pd
cells = pd.read_pickle(sys.argv[1])
MECH = ["date", "transfer", "nswprice", "vicprice", "nswdemand", "vicdemand"]
CONTRASTS = [("chain5", "null"), ("null", "b2"), ("chain5", "b2")]
mech, twin = cells[cells.slope == "2p0"].reset_index(drop=True), cells[cells.slope == "0p0"].reset_index(drop=True)
SUB = {"all": lambda c: np.ones(len(c), bool), "pm": lambda c: c.pm.to_numpy(), "ps": lambda c: ~c.pm.to_numpy()}
REPS = 4000
pct = lambda x: 100 * np.expm1(x)
def q(x): lo, hi = np.quantile(x, [0.025, 0.975]); return f"[{pct(lo):+5.1f}, {pct(hi):+5.1f}]"

def acc(c, a, b, keep, stat):
    c = c[keep]
    key = ((c.draw.to_numpy() - 21) * 5 + c.fold.to_numpy() - 1)
    la = c[f"e_{a}"].to_numpy(); lb = c[f"e_{b}"].to_numpy()
    la, lb = (la**2, lb**2) if stat == "rmse" else (np.abs(la), np.abs(lb))
    A = np.zeros((5000, 10)); B = np.zeros((5000, 10))
    np.add.at(A, (c.trow.to_numpy(), key), la); np.add.at(B, (c.trow.to_numpy(), key), lb)
    return A, B

def stat_of(A, B, w, stat):
    r = np.log((w * A).sum(0) / (w * B).sum(0))
    return (0.5 if stat == "rmse" else 1.0) * r.mean()

print("# 1. Row-clustered bootstrap over the 5,000 table rows (a row carries its cells in both draws and both variants; models fixed; 4000 reps; percentile 95%)")
print("#    This is cell-sampling uncertainty only: it answers 'would another sample of rows scored by THESE fitted models agree', not 'would refitted models agree'.")
rng = np.random.default_rng(7)
W = np.stack([np.bincount(rng.integers(0, 5000, 5000), minlength=5000) for _ in range(REPS)]).astype(float)
for stat in ("rmse", "mae"):
    for a, b in CONTRASTS:
        for sub, f in SUB.items():
            Am, Bm = acc(mech, a, b, f(mech), stat); At, Bt = acc(twin, a, b, f(twin), stat)
            one = np.ones((5000, 1))
            pm_, pt_ = stat_of(Am, Bm, one, stat), stat_of(At, Bt, one, stat)
            bm = np.array([stat_of(Am, Bm, w[:, None], stat) for w in W]); bt = np.array([stat_of(At, Bt, w[:, None], stat) for w in W])
            print(f"{stat} {a} vs {b} | {sub}: mech {pct(pm_):+5.1f}% {q(bm)} P(<0)={np.mean(bm<0):.3f} | twin {pct(pt_):+5.1f}% {q(bt)} P(<0)={np.mean(bt<0):.3f} | net {pct(pm_-pt_):+5.1f}% {q(bm-bt)} P(<0)={np.mean(bm-bt<0):.3f}")

print("\n# 2. Anatomy of the tail: the 36 cells (0.1%) with the largest squared error of the null arm, mechanism variant")
top = mech.assign(se=mech.e_null**2).nlargest(36, "se")
print("by column:", top.column.value_counts().to_dict(), "| by (draw, fold):", top.groupby(["draw", "fold"]).size().to_dict())
print("distinct table rows:", top.trow.nunique(), "| distinct (table row, column):", top[["trow", "column"]].drop_duplicates().shape[0], "| partner missing:", int(top.pm.sum()), "of 36")
both = mech.groupby(["trow", "column"]).draw.nunique()
print("of those (row, column) cells, scored in both draws:", int((both.reindex(pd.MultiIndex.from_frame(top[['trow','column']].drop_duplicates())) == 2).sum()))
print("truth (fold sd units) of the 36: min %.1f median %.1f max %.1f" % (top.actual.min(), top.actual.median(), top.actual.max()))
for arm in ("b2", "null", "chain5", "b0t"):
    print(f"   {arm}: share of its own total SSE on these 36 cells {100*(top[f'e_{arm}']**2).sum()/(mech[f'e_{arm}']**2).sum():.1f}% | RMSE on them {np.sqrt((top[f'e_{arm}']**2).mean()):.2f} | mean imputed {top[f'imp_{arm}'].mean():+.2f} vs mean truth {top.actual.mean():+.2f}")
for a, b in CONTRASTS:
    r = 0.5 * np.log((top[f"e_{a}"]**2).sum() / (top[f"e_{b}"]**2).sum())
    rest = mech.drop(top.index); rr = 0.5 * np.log((rest[f"e_{a}"]**2).sum() / (rest[f"e_{b}"]**2).sum()); allr = 0.5 * np.log((mech[f"e_{a}"]**2).sum() / (mech[f"e_{b}"]**2).sum())
    wins = int((np.abs(top[f"e_{a}"]) < np.abs(top[f"e_{b}"])).sum())
    print(f"   {a} vs {b}: pooled RMSE ratio on the 36 cells {pct(r):+.1f}% ({wins}/36 cells better), on the other 35,964 {pct(rr):+.1f}%, on all {pct(allr):+.1f}%")
# single-row influence on the pooled ratio
for a, b in CONTRASTS:
    A = mech.groupby("trow")[[f"e_{a}", f"e_{b}"]].apply(lambda g: pd.Series({"a": (g[f"e_{a}"]**2).sum(), "b": (g[f"e_{b}"]**2).sum()}))
    full = 0.5 * np.log(A.a.sum() / A.b.sum()); loo = 0.5 * np.log((A.a.sum() - A.a) / (A.b.sum() - A.b))
    print(f"   {a} vs {b}: pooled {pct(full):+.2f}%; leave-one-table-row-out range [{pct(loo.min()):+.2f}%, {pct(loo.max()):+.2f}%]; rows whose removal moves it by more than 0.5 pt: {int((np.abs(pct(loo)-pct(full))>0.5).sum())}")

print("\n# 3. Cell-level win rate (share of cells where the arm's |error| is smaller), mechanism / twin")
for a, b in CONTRASTS:
    for sub, f in SUB.items():
        m, t = mech[f(mech)], twin[f(twin)]
        print(f"{a} vs {b} | {sub}: mech {100*np.mean(np.abs(m[f'e_{a}'])<np.abs(m[f'e_{b}'])):.1f}% | twin {100*np.mean(np.abs(t[f'e_{a}'])<np.abs(t[f'e_{b}'])):.1f}%")

print("\n# 4. Draw 22: cells of the table that draw 21 also scored ('repeated') vs cells draw 21 never scored ('fresh'), mechanism variant")
s21 = set(zip(mech[mech.draw == 21].trow, mech[mech.draw == 21].column)); d22 = mech[mech.draw == 22].copy()
d22["fresh"] = [(r, c) not in s21 for r, c in zip(d22.trow, d22.column)]
print("draw 22 cells:", len(d22), "fresh:", int(d22.fresh.sum()), "| fresh share partner-missing:", round(d22[d22.fresh].pm.mean(), 3), "repeated:", round(d22[~d22.fresh].pm.mean(), 3), "| mean truth fresh %.2f repeated %.2f" % (d22[d22.fresh].actual.mean(), d22[~d22.fresh].actual.mean()))
from scipy.stats import t as student
def nb(d, rho=0.25):
    d = np.asarray(d); n = len(d); m, s = d.mean(), d.std(ddof=1); h = student.ppf(0.975, n-1)*s*np.sqrt(1/n+rho); return f"{pct(m):+5.1f}% [{pct(m-h):+5.1f}, {pct(m+h):+5.1f}]"
for a, b in CONTRASTS:
    for name, part in (("fresh", d22[d22.fresh]), ("repeated", d22[~d22.fresh])):
        g = part.assign(la=part[f"e_{a}"]**2, lb=part[f"e_{b}"]**2).groupby("fold")[["la", "lb"]].mean()
        d = 0.5 * np.log(g.la / g.lb)
        ga = part.assign(la=part[f"e_{a}"].abs(), lb=part[f"e_{b}"].abs()).groupby("fold")[["la", "lb"]].mean(); dmae = np.log(ga.la / ga.lb)
        print(f"{a} vs {b} | draw 22 {name} cells (n={len(part)}): RMSE {nb(d)} ({int((d<0).sum())}/5) | MAE {nb(dmae)} ({int((dmae<0).sum())}/5)")
# correlation of per-cell loss differences across draws on the repeated cells
m21 = mech[mech.draw == 21].set_index(["trow", "column"]); m22 = mech[mech.draw == 22].set_index(["trow", "column"])
j = m21.join(m22, lsuffix="_21", rsuffix="_22", how="inner")
print("repeated (table row, column) cells:", len(j))
for a, b in CONTRASTS:
    d21 = j[f"e_{a}_21"]**2 - j[f"e_{b}_21"]**2; d22_ = j[f"e_{a}_22"]**2 - j[f"e_{b}_22"]**2
    a21 = j[f"e_{a}_21"].abs() - j[f"e_{b}_21"].abs(); a22 = j[f"e_{a}_22"].abs() - j[f"e_{b}_22"].abs()
    print(f"   {a} vs {b}: correlation across draws of the per-cell loss difference: squared {np.corrcoef(d21, d22_)[0,1]:.2f}, absolute {np.corrcoef(a21, a22)[0,1]:.2f}, Spearman abs {pd.Series(a21.values).corr(pd.Series(a22.values), method='spearman'):.2f}")
for arm in ("b2", "null", "chain5"):
    print(f"   {arm}: correlation across draws of the per-cell error itself: {np.corrcoef(j[f'e_{arm}_21'], j[f'e_{arm}_22'])[0,1]:.2f}")

print("\n# 5. The null arm's cost on the MCAR twin (null vs b2, slope 0), per column and by partner state")
for stat in ("rmse", "mae"):
    for col in MECH + ["ALL"]:
        t = twin if col == "ALL" else twin[twin.column == col]
        out = []
        for sub, f in SUB.items():
            p = t[f(t)]
            la, lb = (p.e_null**2, p.e_b2**2) if stat == "rmse" else (p.e_null.abs(), p.e_b2.abs())
            g = pd.DataFrame({"draw": p.draw, "fold": p.fold, "la": la, "lb": lb}).groupby(["draw", "fold"])[["la", "lb"]].mean()
            d = (0.5 if stat == "rmse" else 1.0) * np.log(g.la / g.lb)
            out.append(f"{sub} {nb(d)} {int((d>0).sum())}/10 worse")
        print(f"{stat} {col}: " + " | ".join(out))
tt = twin.assign(d=twin.e_null**2 - twin.e_b2**2)
print("share of the twin's SSE gap (null - b2) by column:", (100 * tt.groupby("column").d.sum() / tt.d.sum()).round(0).to_dict(), "| by partner state: pm %.0f%%, ps %.0f%%" % (100*tt[tt.pm].d.sum()/tt.d.sum(), 100*tt[~tt.pm].d.sum()/tt.d.sum()))
top_t = tt.assign(se=np.maximum(tt.e_null**2, tt.e_b2**2)).nlargest(36, "se")
print("twin: share of the SSE gap carried by the 36 largest-error cells: %.0f%%; by the 360 largest: %.0f%%" % (100*top_t.d.sum()/tt.d.sum(), 100*tt.assign(se=np.maximum(tt.e_null**2, tt.e_b2**2)).nlargest(360, "se").d.sum()/tt.d.sum()))
