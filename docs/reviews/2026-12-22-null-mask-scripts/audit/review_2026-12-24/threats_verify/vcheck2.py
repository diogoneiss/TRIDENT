import sys, numpy as np, pandas as pd
from scipy.stats import t as student
c = pd.read_pickle(sys.argv[1]); comp = pd.read_csv(sys.argv[2])
MECH = ["date", "transfer", "nswprice", "vicprice", "nswdemand", "vicdemand"]
def nb(d, rho=0.25):
    d = np.asarray(d, float); n = len(d); m, s = d.mean(), d.std(ddof=1)
    h = student.ppf(0.975, n - 1) * s * np.sqrt(1 / n + rho); return m, m - h, m + h
def f(d):
    m, lo, hi = nb(d); return f"{100*np.expm1(m):+.1f}% [{100*np.expm1(lo):+.1f}, {100*np.expm1(hi):+.1f}] ({int((np.asarray(d)<0).sum())}/{len(d)}<0)"
def lr(x, a, b, stat="rmse"):
    if stat == "rmse":
        g = x.assign(la=x[f"e_{a}"]**2, lb=x[f"e_{b}"]**2).groupby(["draw", "fold"])[["la", "lb"]].mean(); return (0.5*np.log(g.la/g.lb)).sort_index()
    g = x.assign(la=x[f"e_{a}"].abs(), lb=x[f"e_{b}"].abs()).groupby(["draw", "fold"])[["la", "lb"]].mean(); return np.log(g.la/g.lb).sort_index()
M, T = c[c.slope == "2p0"].copy(), c[c.slope == "0p0"].copy()
# at-mode: truth in original units equals the complete table's modal value of the column
modes = {col: comp[col].mode().iloc[0] for col in MECH}
print("modes", modes, {col: round(float((comp[col] == modes[col]).mean()), 3) for col in MECH})
for X in (M, T):
    X["atmode"] = np.isclose(X.orig, X.column.map(modes), rtol=0, atol=1e-9)
print("# F6 at-mode share mech/twin", round(M.atmode.mean(), 3), round(T.atmode.mean(), 3))
for nm, X in (("mech", M), ("twin", T)):
    A = X[X.atmode]
    print(nm, "at-mode RMSE", {a: round(float(np.sqrt((A[f'e_{a}']**2).mean())), 3) for a in ("b2", "null", "chain5", "b0t")}, "MAE", {a: round(float(A[f'e_{a}'].abs().mean()), 3) for a in ("b2", "null", "chain5", "b0t")},
          "share of b2 SSE", round(float((A.e_b2**2).sum() / (X.e_b2**2).sum()), 4))
    print("   chain5 vs null at-mode", f(lr(A, "chain5", "null")), "| not at-mode", f(lr(X[~X.atmode], "chain5", "null")))
    print("   chain5 vs null MAE at-mode", f(lr(A, "chain5", "null", "mae")), "| chain5 vs b2 MAE at-mode", f(lr(A, "chain5", "b2", "mae")))
    # per column at-mode
    for col in ("transfer", "vicprice", "vicdemand"):
        B = A[A.column == col]
        print("     ", col, "n", len(B), "RMSE", {a: round(float(np.sqrt((B[f'e_{a}']**2).mean())), 3) for a in ("b2", "null", "chain5", "b0t")}, "mean truth", round(B.actual.mean(), 2), "mean imp chain5", round((B.e_chain5 + B.actual).mean(), 2), "b2", round((B.e_b2 + B.actual).mean(), 2))
# same question conditioning on the PREDICTION rather than the truth: cells where b2's fill is within 0.1 fold-SD of the mode
print("\n# F9 fresh cells (draw 22 cells whose (table row, column) was not scored in draw 21); need table rows -> use orig value + column + ... rows are fold-local; rebuild table row via StratifiedKFold")
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
enc = LabelEncoder().fit_transform(comp["class"].to_numpy())
tr = {}
for d in (21, 22):
    tests = [te for _, te in StratifiedKFold(5, shuffle=True, random_state=d).split(np.zeros(5000), enc)]
    for fo in range(1, 6): tr[(d, fo)] = tests[fo - 1]
for X in (M, T):
    X["trow"] = [tr[(d, fo)][r] for d, fo, r in zip(X.draw, X.fold, X.row)]
    # check mapping
    chk = np.abs(X.orig.to_numpy() - np.array([comp[col].to_numpy()[t] for col, t in zip(X.column, X.trow)])).max()
    print("   max |orig - table| =", chk)
s21 = set(zip(M[M.draw == 21].trow, M[M.draw == 21].column))
D22 = M[M.draw == 22].copy(); D22["rep"] = [(t, col) in s21 for t, col in zip(D22.trow, D22.column)]
print("   draw22 cells", len(D22), "fresh", int((~D22.rep).sum()), "overlap share", round(D22.rep.mean(), 3))
for a, b in (("chain5", "null"), ("null", "b2"), ("chain5", "b2")):
    print("  ", a, "vs", b, "fresh", f(lr(D22[~D22.rep], a, b)), "| repeated", f(lr(D22[D22.rep], a, b)), "| fresh MAE", f(lr(D22[~D22.rep], a, b, "mae")))
print("   fresh pm share", round(D22[~D22.rep].pm.mean(), 3), "rep", round(D22[D22.rep].pm.mean(), 3))
print("\n# F8 per column null vs b2 mech")
for col in MECH:
    print("  ", col, "mech", f(lr(M[M.column == col], "null", "b2")), "| twin", f(lr(T[T.column == col], "null", "b2")))
print("   leave out demand pair: mech", f(lr(M[~M.column.isin(['nswdemand','vicdemand'])], "null", "b2")))
print("\n# F5 avg of two transformers")
for X in (M, T): X["e_avg"] = (X.e_b2 + X.e_null) / 2
for a, b in (("avg", "null"), ("avg", "b2"), ("chain5", "avg")):
    print("  ", a, "vs", b, "mech", f(lr(M, a, b)), "| twin", f(lr(T, a, b)))
print("   err corr b2/null twin", round(np.corrcoef(T.e_b2, T.e_null)[0, 1], 4), "mech", round(np.corrcoef(M.e_b2, M.e_null)[0, 1], 4))
# correlation without the tail: drop top 0.1% |truth|
k = T.actual.abs() <= T.actual.abs().quantile(0.999)
print("   same on twin after dropping top 0.1% |truth|", round(np.corrcoef(T.e_b2[k], T.e_null[k])[0, 1], 4), "; spearman", round(T[["e_b2", "e_null"]].corr(method="spearman").iloc[0, 1], 4))
# correlation of prediction *differences from a common reference*: (imp_b2 - imp_chain5) vs (imp_null - imp_chain5) not meaningful; instead variance of (e_b2 - e_null)
print("   twin: rms(e_b2 - e_null) / rms(e_b2) =", round(float(np.sqrt(((T.e_b2 - T.e_null)**2).mean()) / np.sqrt((T.e_b2**2).mean())), 3))
print("\n# F3 twin null vs b2 lower bounds on trims")
se = T.e_b2**2
for nm, keep in (("drop top1% ref SE", se <= se.quantile(0.99)), ("leave out nswprice", T.column != "nswprice"), ("leave out vicprice", T.column != "vicprice")):
    print("  ", nm, f(lr(T[keep], "null", "b2")))
print("   MAE", f(lr(T, "null", "b2", "mae")))
