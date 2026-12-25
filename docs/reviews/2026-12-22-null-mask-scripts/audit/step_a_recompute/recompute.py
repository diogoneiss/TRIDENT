import json, sys, glob, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist, wilcoxon

ROOT = Path(sys.argv[1])
BASE = "elec5kp"
MECH, TWIN = f"{BASE}_nsc2p0_s21_60nan", f"{BASE}_nsc0p0_s21_60nan"
ARMS = {"chain": ("pilot-chain", "induced"), "null": ("pilot-null", "induced_column_wise"),
        "b2": ("pilot-b2", "induced"), "b0": ("pilot-b0", "induced"),
        "2sm": ("pilot-2s-mean", "induced"), "2sd": ("pilot-2s-draw", "induced"), "nullh": ("pilot-null", "induced")}
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

def drivers(variant):
    return json.loads((ROOT / "data" / BASE / f"{variant}.nsc.json").read_text(encoding="utf-8"))["drivers"]

def load(variant, arm):
    exp, pop = ARMS[arm]
    stamps = list((ROOT / "runs" / exp / f"{variant}_s21" / "results" / variant).iterdir())
    assert len(stamps) == 1, stamps
    out = {}
    cols = list(drivers(variant))
    for k in range(1, 6):
        f = stamps[0] / "imputation" / f"imputation_fold_{k}_cells.csv"
        df = pd.read_csv(f)
        df = df[(df["population"] == pop) & (df["kind"] == "numerical") & df["column"].isin(cols)]
        df = df[["row", "column", "actual", "imputed"]].copy()
        assert not df.duplicated(["row", "column"]).any()
        assert np.isfinite(df[["actual", "imputed"]].to_numpy()).all()
        out[k] = df.set_index(["row", "column"]).sort_index()
    return out

def nb(d, ratio=0.25):
    d = np.asarray(d, float); n = len(d); m = d.mean(); s2 = d.var(ddof=1)
    q = tdist.ppf(0.975, n - 1)
    h = q * np.sqrt((1 / n + ratio) * s2)
    hp = q * np.sqrt(s2 / n)
    return m, m - h, m + h, m - hp, m + hp

def fmt(d, plain=False):
    m, lo, hi, plo, phi = nb(d)
    s = f"{np.expm1(m):+.1%} [{np.expm1(lo):+.1%}, {np.expm1(hi):+.1%}]"
    if plain:
        s += f" | plain t [{np.expm1(plo):+.1%}, {np.expm1(phi):+.1%}]"
    return s

def rmse(e): return float(np.sqrt(np.mean(np.square(e))))

cells = {}
for variant in (MECH, TWIN):
    drv = drivers(variant)
    print(f"\n######## {variant}  drivers={drv}")
    data = {arm: load(variant, arm) for arm in ARMS}
    for k in range(1, 6):
        ref = data["b2"][k]
        frame = pd.DataFrame({"actual": ref["actual"]})
        worst = 0.0
        for arm in ARMS:
            a = data[arm][k]
            assert a.index.equals(ref.index), (variant, k, arm, len(a), len(ref))
            worst = max(worst, float(np.abs(a["actual"].to_numpy() - ref["actual"].to_numpy()).max()))
            frame[arm] = a["imputed"]
        scored = set(frame.index)
        frame = frame.reset_index()
        frame["partner_missing"] = [(r, drv[c]) in scored for r, c in zip(frame["row"], frame["column"])]
        frame["fold"] = k
        cells[(variant, k)] = frame
        print(f"fold {k}: {len(frame)} cells, same (row, column) in all arms, max |actual diff| = {worst:.2e}, partner missing {frame['partner_missing'].mean():.1%}")

def per_fold(variant, arm, sub=None):
    out = []
    for k in range(1, 6):
        f = cells[(variant, k)]
        if sub is not None:
            f = sub(f)
        out.append(rmse(f[arm] - f["actual"]))
    return np.array(out)

def lr(variant, a, b, sub=None, measure=rmse):
    out = []
    for k in range(1, 6):
        f = cells[(variant, k)]
        if sub is not None:
            f = sub(f)
        out.append(np.log(measure(f[a] - f["actual"]) / measure(f[b] - f["actual"])))
    return np.array(out)

print("\n==== per-fold RMSE, paired columns pooled ====")
for variant in (MECH, TWIN):
    for arm in ARMS:
        r = per_fold(variant, arm)
        print(f"{variant:28s} {arm:6s} " + " ".join(f"{x:.4f}" for x in r) + f"  mean {r.mean():.4f}")

print("\n==== headline contrasts (NB 95%, plain paired t beside) ====")
for a, b in (("chain", "null"), ("chain", "b2"), ("b0", "null"), ("chain", "b0"), ("null", "b2"), ("2sm", "null"), ("2sd", "null"), ("b0", "b2"), ("nullh", "b2"), ("chain", "nullh")):
    for variant in (MECH, TWIN):
        d = lr(variant, a, b)
        print(f"{a:6s} vs {b:6s} {variant:28s} {fmt(d, True)}   log-ratios " + " ".join(f"{x:+.4f}" for x in d))
    net = lr(MECH, a, b) - lr(TWIN, a, b)
    print(f"{a:6s} vs {b:6s} NET of twin                  {fmt(net, True)}   diffs " + " ".join(f"{x:+.4f}" for x in net))

print("\n==== chain vs null by partner state ====")
for variant in (MECH, TWIN):
    for name, sub in (("partner missing", lambda f: f[f["partner_missing"]]), ("partner seen", lambda f: f[~f["partner_missing"]])):
        d = lr(variant, "chain", "null", sub)
        share = sum(len(sub(cells[(variant, k)])) for k in range(1, 6)) / sum(len(cells[(variant, k)]) for k in range(1, 6))
        print(f"{variant:28s} {name:16s} share {share:.0%}  {fmt(d, True)}   " + " ".join(f"{x:+.4f}" for x in d))
for a, b in (("chain", "b2"), ("b0", "null"), ("chain", "b0")):
    for name, sub in (("partner missing", lambda f: f[f["partner_missing"]]), ("partner seen", lambda f: f[~f["partner_missing"]])):
        print(f"{a} vs {b} MECH {name:16s} {fmt(lr(MECH, a, b, sub), True)}")

print("\n==== chain vs null per column (MECH and TWIN) ====")
cols = list(drivers(MECH))
for variant in (MECH, TWIN):
    allc = pd.concat([cells[(variant, k)] for k in range(1, 6)])
    N = len(allc)
    tot_c = float(((allc["chain"] - allc["actual"]) ** 2).sum()); tot_n = float(((allc["null"] - allc["actual"]) ** 2).sum())
    print(f"-- {variant}: pooled over folds RMSE chain {np.sqrt(tot_c/N):.4f} null {np.sqrt(tot_n/N):.4f} ratio {np.sqrt(tot_c/tot_n)-1:+.1%}; MSE diff {(tot_c-tot_n)/N:+.4f}")
    for c in cols:
        d = lr(variant, "chain", "null", lambda f, c=c: f[f["column"] == c])
        part = allc[allc["column"] == c]
        sc = float(((part["chain"] - part["actual"]) ** 2).sum()); sn = float(((part["null"] - part["actual"]) ** 2).sum())
        print(f"   {c:10s} n={len(part):5d} sd(actual)={part['actual'].std():.3f} kurt={part['actual'].kurt():8.1f} rmse chain {np.sqrt(sc/len(part)):.4f} null {np.sqrt(sn/len(part)):.4f} | {fmt(d, True)} | folds<0: {(d<0).sum()}/5 | share of null SSE {sn/tot_n:.1%} | share of (SSE_chain-SSE_null) {(sc-sn)/(tot_c-tot_n):+.1%} | MSE contribution {(sc-sn)/N:+.4f}")

print("\n==== chain vs null: column subsets ====")
subsets = {
    "all six": cols,
    "without vicprice,nswprice": [c for c in cols if c not in ("vicprice", "nswprice")],
    "only vicprice,nswprice": ["vicprice", "nswprice"],
}
for c in cols:
    subsets[f"without {c}"] = [x for x in cols if x != c]
for name, keep in subsets.items():
    for variant in (MECH, TWIN):
        d = lr(variant, "chain", "null", lambda f, keep=keep: f[f["column"].isin(keep)])
        print(f"{name:28s} {variant:28s} {fmt(d, True)}  folds<0 {(d<0).sum()}/5")
    net = lr(MECH, "chain", "null", lambda f, keep=keep: f[f["column"].isin(keep)]) - lr(TWIN, "chain", "null", lambda f, keep=keep: f[f["column"].isin(keep)])
    print(f"{name:28s} NET                          {fmt(net, True)}")
    for st, sub in (("missing", True), ("seen", False)):
        d = lr(MECH, "chain", "null", lambda f, keep=keep, sub=sub: f[f["column"].isin(keep) & (f["partner_missing"] == sub)])
        print(f"{name:28s} MECH partner {st:8s}        {fmt(d, True)}")

print("\n==== chain vs null: other summaries on MECH ====")
mae = lambda e: float(np.mean(np.abs(e)))
for variant in (MECH, TWIN):
    print(f"{variant} MAE log-ratio: {fmt(lr(variant, 'chain', 'null', measure=mae), True)}")
    # mean over columns of per-column log-ratio per fold (equal weight per column)
    d = np.mean([lr(variant, "chain", "null", lambda f, c=c: f[f["column"] == c]) for c in cols], axis=0)
    print(f"{variant} equal-weight-per-column mean log RMSE ratio: {fmt(d, True)}")
    d = np.median([lr(variant, "chain", "null", lambda f, c=c: f[f["column"] == c]) for c in cols], axis=0)
    print(f"{variant} median-over-columns log RMSE ratio per fold: {fmt(d, True)}")
d = lr(MECH, "chain", "null")
print("leave-one-fold-out (MECH chain vs null, NB with n=4, ratio 0.25):")
for i in range(5):
    dd = np.delete(d, i)
    print(f"   drop fold {i+1}: {fmt(dd, True)}")
try:
    print("Wilcoxon signed-rank two-sided p (5 folds):", wilcoxon(d).pvalue, " sign: ", (d < 0).sum(), "of 5 negative")
except Exception as e:
    print("wilcoxon", e)
m, lo, hi, plo, phi = nb(d)
s = d.std(ddof=1)
tstat_nb = m / np.sqrt((1/5 + 0.25) * s**2); tstat = m / np.sqrt(s**2/5)
print(f"NB t = {tstat_nb:.3f}, p = {2*tdist.sf(abs(tstat_nb), 4):.4f}; plain t = {tstat:.3f}, p = {2*tdist.sf(abs(tstat), 4):.4f}")

print("\n==== tail concentration (MECH), share of SSE in top 1% of cells by squared error ====")
allc = pd.concat([cells[(MECH, k)] for k in range(1, 6)])
for arm in ("chain", "null", "b2", "b0"):
    se = ((allc[arm] - allc["actual"]) ** 2).to_numpy()
    top = np.sort(se)[::-1]
    print(f"{arm}: top 1% cells carry {top[: len(top)//100].sum()/top.sum():.1%}; top 0.1% {top[: len(top)//1000].sum()/top.sum():.1%}; max |err| {np.sqrt(top[0]):.2f}")
# trimmed: drop cells whose |actual| > 5 (fold-standardised)
for thr in (10, 5, 3):
    d = lr(MECH, "chain", "null", lambda f, thr=thr: f[f["actual"].abs() <= thr])
    dt = lr(TWIN, "chain", "null", lambda f, thr=thr: f[f["actual"].abs() <= thr])
    kept = np.mean(allc["actual"].abs() <= thr)
    print(f"cells with |actual| <= {thr} (kept {kept:.2%}): MECH {fmt(d, True)} ; TWIN {fmt(dt)} ; NET {fmt(d - dt)}")

# cell-level stats on error signs
print("\n==== bias (signed mean error) per column, MECH, pooled folds ====")
for c in cols:
    part = allc[allc["column"] == c]
    print(f"  {c:10s} " + " ".join(f"{arm} {float((part[arm]-part['actual']).mean()):+.3f}" for arm in ("chain", "null", "b2", "b0")))
