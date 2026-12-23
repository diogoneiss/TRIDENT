"""Addendum: MAE, tail influence, mask overlap, and a row-cluster bootstrap of the deciding contrast."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as student
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

ROOT = Path(sys.argv[1]); RUNS, DATA = ROOT / "runs", ROOT / "data" / "elec5kp"
MECH = list(json.loads((DATA / "elec5kp_nsc2p0_s21_60nan.nsc.json").read_text())["drivers"])
complete = pd.read_csv(DATA / "elec5kp_00nan.csv")
enc = LabelEncoder().fit_transform(complete["class"].to_numpy())
POP = {"pilot-null": "induced_column_wise"}

def load(exp, slope):
    out = []
    for d in (21, 22):
        v = f"elec5kp_nsc{slope}_s{d}_60nan"
        run = next((RUNS / exp / f"{v}_s{d}" / "results" / v).iterdir())
        tests = [te for _, te in StratifiedKFold(5, shuffle=True, random_state=d).split(np.zeros(5000), enc)]
        for fold in range(1, 6):
            c = pd.read_csv(run / "imputation" / f"imputation_fold_{fold}_cells.csv")
            c = c[(c.population == POP.get(exp, "induced")) & (c.kind == "numerical") & c.column.isin(MECH)][["row", "column", "actual", "imputed"]].copy()
            c["draw"], c["fold"], c["trow"] = d, fold, tests[fold - 1][c["row"].to_numpy()]
            out.append(c)
    return pd.concat(out, ignore_index=True)

def pair(a, b, slope):
    m = load(a, slope).merge(load(b, slope), on=["draw", "fold", "row", "column", "trow"], suffixes=("_a", "_b"), validate="one_to_one")
    assert len(m) == 36000 and (m.actual_a == m.actual_b).all()
    m["ea"], m["eb"] = m.imputed_a - m.actual_a, m.imputed_b - m.actual_b
    return m

def nb(d, ratio=0.25):
    d = np.asarray(d, float); n = len(d)
    mg = student.ppf(0.975, n - 1) * np.sqrt((1 / n + ratio) * d.var(ddof=1))
    return "%+.1f%% [%+.1f%%, %+.1f%%]" % tuple(100 * np.expm1(x) for x in (d.mean(), d.mean() - mg, d.mean() + mg))

def lr(m, how="rmse"):
    f = (lambda e: np.sqrt(np.mean(e ** 2))) if how == "rmse" else (lambda e: np.mean(np.abs(e)))
    g = m.groupby(["draw", "fold"])
    return np.log(g["ea"].apply(f) / g["eb"].apply(f))

mech, twin = pair("pilot-chain5", "pilot-null", "2p0"), pair("pilot-chain5", "pilot-null", "0p0")
print("ruler vs null MAE: mechanism", nb(lr(mech, "mae")), "| twin", nb(lr(twin, "mae")), "| net", nb(lr(mech, "mae") - lr(twin, "mae")))
for name, a, b in (("null vs b2", "pilot-null", "pilot-b2"), ("ruler vs b2", "pilot-chain5", "pilot-b2"), ("ruler vs b0t", "pilot-chain5", "pilot-b0t")):
    mm, tt = pair(a, b, "2p0"), pair(a, b, "0p0")
    print(f"{name} MAE: mechanism", nb(lr(mm, "mae")), "| twin", nb(lr(tt, "mae")), "| net", nb(lr(mm, "mae") - lr(tt, "mae")))

# tail influence on the deciding RMSE contrast
for q in (0.999, 0.99):
    cut = mech["actual_a"].abs().quantile(q)
    print(f"ruler vs null RMSE, mechanism, dropping cells with |truth| above its {q:.1%} quantile ({cut:.2f} sd): {nb(lr(mech[mech.actual_a.abs() <= cut]))}")
sse = (mech.eb ** 2).sort_values(ascending=False)
print(f"share of the null arm's squared error in its 1% largest cells: {sse.head(len(sse) // 100).sum() / sse.sum():.1%}; in 0.1%: {sse.head(len(sse) // 1000).sum() / sse.sum():.1%}")
print("kurtosis of scored truths per column (standardised units):", {c: round(float(g.actual_a.kurt()), 1) for c, g in mech.groupby("column")})

# overlap of the two draws' scored cells
for label, m in (("mechanism", mech), ("twin", twin)):
    s = {d: set(zip(g.trow, g.column)) for d, g in m.groupby("draw")}
    print(f"{label}: scored (table row, column) cells in both draws {len(s[21] & s[22])} of {len(s[21])} ({len(s[21] & s[22]) / len(s[21]):.1%})")
    t = {d: {(r, f) for r, f in zip(g.trow, g.fold)} for d, g in m.groupby("draw")}

# row-cluster bootstrap, models held fixed: resample the 5,000 table rows, recompute the mean of 10 fold log-ratios
rng = np.random.default_rng(0)
def boot(m, reps=2000):
    keys = m.groupby(["draw", "fold"]).ngroup().to_numpy(); trow = m.trow.to_numpy()
    sa, sb = (m.ea ** 2).to_numpy(), (m.eb ** 2).to_numpy()
    A = np.zeros((5000, 10)); B = np.zeros((5000, 10)); N = np.zeros((5000, 10))
    np.add.at(A, (trow, keys), sa); np.add.at(B, (trow, keys), sb); np.add.at(N, (trow, keys), 1)
    out = np.empty(reps)
    for i in range(reps):
        w = np.bincount(rng.integers(0, 5000, 5000), minlength=5000)[:, None]
        out[i] = np.mean(0.5 * np.log((w * A).sum(0) / (w * B).sum(0)))
    point = np.mean(0.5 * np.log(A.sum(0) / B.sum(0)))
    return point, out, (A, B)
pm, bm, (Am, Bm) = boot(mech); pt, bt, (At, Bt) = boot(twin)
q = lambda x: "[%+.1f%%, %+.1f%%]" % tuple(100 * np.expm1(np.quantile(x, [0.025, 0.975])))
print(f"row-cluster bootstrap (models fixed, 2000 reps), ruler vs null: mechanism {100*np.expm1(pm):+.1f}% {q(bm)}; twin {100*np.expm1(pt):+.1f}% {q(bt)}")
# joint bootstrap of the net (same resampled rows for both variants)
rng = np.random.default_rng(1); net = np.empty(2000)
for i in range(2000):
    w = np.bincount(rng.integers(0, 5000, 5000), minlength=5000)[:, None]
    net[i] = np.mean(0.5 * np.log((w * Am).sum(0) / (w * Bm).sum(0))) - np.mean(0.5 * np.log((w * At).sum(0) / (w * Bt).sum(0)))
print(f"   net of twin {100*np.expm1(pm-pt):+.1f}% {q(net)}; share of bootstrap nets below zero {np.mean(net < 0):.3f}")
