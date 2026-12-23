"""Independent recomputation of the 10-pair step-A read (does not import nsc_read)."""
import glob
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

ROOT = sys.argv[1]
DATA = f"{ROOT}/data/elec5kp"
ARMS = {"b2": ("pilot-b2", "induced"), "null": ("pilot-null", "induced_column_wise"), "chain5": ("pilot-chain5", "induced"), "b0t": ("pilot-b0t", "induced")}
DRAWS = (21, 22)
HEAVY = {"vicprice", "nswprice"}
np.set_printoptions(linewidth=200, precision=4, suppress=True)


def nb(d, ratio=0.25):
    d = np.asarray(d, float)
    n = len(d)
    m = d.mean()
    h = tdist.ppf(0.975, n - 1) * np.sqrt((1 / n + ratio) * d.var(ddof=1))
    return m, m - h, m + h


def fmt(d, ratio=0.25):
    m, lo, hi = nb(d, ratio)
    return f"{np.expm1(m):+.1%} [{np.expm1(lo):+.1%}, {np.expm1(hi):+.1%}]"


# ---------- tables ----------
complete = pd.read_csv(f"{DATA}/elec5kp_00nan.csv")
features = [c for c in complete.columns if c != "class"]
print("complete rows", len(complete), "features", features, "class counts", complete["class"].value_counts().to_dict())
tables, drivers = {}, {}
for slope in ("2p0", "0p0"):
    for draw in DRAWS:
        v = f"elec5kp_nsc{slope}_s{draw}_60nan"
        frame = pd.read_csv(f"{DATA}/{v}.csv")
        side = json.load(open(f"{DATA}/{v}.nsc.json", encoding="utf-8"))
        tables[v], drivers[v] = frame, side["drivers"]
        assert len(frame) == 5000 and list(frame.columns) == list(complete.columns)
        assert (frame["class"] == complete["class"]).all()
        gaps = frame[features].isna()
        obs_equal = all(np.allclose(frame[c][~gaps[c]].astype(float), complete[c][~gaps[c]].astype(float), rtol=0, atol=1e-12) for c in features)
        print(v, "seed", side["seed"], "slope", side["slope"], "observed cells equal complete:", obs_equal,
              "| miss rate:", {c: round(float(gaps[c].mean()), 3) for c in features})
assert len({json.dumps(d, sort_keys=True) for d in drivers.values()}) == 1
DRV = drivers["elec5kp_nsc2p0_s21_60nan"]
MECH = list(DRV)
print("pairs identical across the four sidecars:", DRV)
for slope in ("2p0", "0p0"):
    a, b = (tables[f"elec5kp_nsc{slope}_s{d}_60nan"][features].isna().to_numpy() for d in DRAWS)
    print(f"slope {slope}: masks of draw 21 and 22 agree on {float((a == b).mean()):.3f} of cells (independent 60% would be 0.52)")
    for d in DRAWS:
        g = tables[f"elec5kp_nsc{slope}_s{d}_60nan"]
        out = {}
        for c, drv in DRV.items():
            z = (complete[drv] - complete[drv].mean()) / complete[drv].std()
            m = g[c].isna()
            out[c] = round(float(z[m].mean() - z[~m].mean()), 2)
        print(f"  slope {slope} draw {d}: mean driver z (gap rows minus seen rows) per column: {out}")

# ---------- folds ----------
enc = LabelEncoder().fit_transform(complete["class"].to_numpy())


def folds_of(seed):
    out = []
    for rest, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(enc)), enc):
        keep, val = next(StratifiedShuffleSplit(n_splits=1, test_size=0.1 / 0.8, random_state=seed).split(np.zeros(len(rest)), enc[rest]))
        out.append((rest[keep], rest[val], test))
    return out


FOLDS = {s: folds_of(s) for s in DRAWS}
for s in DRAWS:
    print("seed", s, "fold sizes (train, val, test):", [(len(a), len(b), len(c)) for a, b, c in FOLDS[s]])
print("test-fold overlap seed 21 vs 22 (Jaccard, fold k vs k):", [round(len(set(FOLDS[21][k][2]) & set(FOLDS[22][k][2])) / len(set(FOLDS[21][k][2]) | set(FOLDS[22][k][2])), 3) for k in range(5)])


# ---------- ledgers ----------
def ledger(arm, variant, seed, fold):
    exp, pop = ARMS[arm]
    paths = glob.glob(f"{ROOT}/runs/{exp}/{variant}_s{seed}/results/{variant}/*/imputation/imputation_fold_{fold}_cells.csv")
    assert len(paths) == 1, (arm, variant, fold, paths)
    f = pd.read_csv(paths[0], dtype=str, keep_default_na=False)
    f = f[(f["population"] == pop) & (f["kind"] == "numerical") & f["column"].isin(MECH)]
    out = pd.DataFrame({"row": f["row"].astype(int), "column": f["column"], "actual": f["actual"].astype(float), "imputed": f["imputed"].astype(float)})
    if "actual_original_units" in f.columns:
        out["orig"] = f["actual_original_units"].astype(float)
    return out.set_index(["row", "column"]).sort_index()


rows = []
cells_all = []
for slope in ("2p0", "0p0"):
    for draw in DRAWS:
        v = f"elec5kp_nsc{slope}_s{draw}_60nan"
        gaps = tables[v][features].isna().to_numpy()
        for fold in range(1, 6):
            led = {a: ledger(a, v, draw, fold) for a in ARMS}
            base = led["b2"]
            for a in ARMS:
                assert led[a].index.equals(base.index), (v, fold, a, "cells differ")
                assert np.allclose(led[a]["actual"], base["actual"], atol=1e-6), (v, fold, a, "truths differ")
                assert led[a].index.is_unique
            train, val, test = FOLDS[draw][fold - 1]
            pos = base.index.get_level_values(0).to_numpy()
            col = base.index.get_level_values(1).to_numpy()
            at_row = test[pos]
            at_col = np.array([features.index(c) for c in col])
            truth = complete[features].to_numpy(float)[at_row, at_col]
            assert np.allclose(truth, base["orig"], rtol=1e-6, atol=1e-9), (v, fold, "ledger truth is not the complete table at my rebuilt test rows")
            assert gaps[at_row, at_col].all()
            n_gaps_test = int(gaps[test][:, [features.index(c) for c in MECH]].sum())
            assert n_gaps_test == len(base), (v, fold, n_gaps_test, len(base))
            # unit = standardisation on the 3,500 training rows' observed values
            obs = np.where(gaps, np.nan, complete[features].to_numpy(float))
            for c in MECH:
                j = features.index(c)
                mu, sd = np.nanmean(obs[train, j]), np.nanstd(obs[train, j])
                sel = col == c
                assert np.allclose((truth[sel] - mu) / sd, base["actual"].to_numpy()[sel], rtol=1e-3, atol=1e-3), (v, fold, c, "unit")
            scored = set(zip(pos, col))
            pm = np.array([(r, DRV[c]) in scored for r, c in zip(pos, col)])
            pm2 = gaps[at_row, [features.index(DRV[c]) for c in col]]
            assert (pm == pm2).all()
            frame = pd.DataFrame({"slope": slope, "draw": draw, "fold": fold, "column": col, "pm": pm, "actual": base["actual"].to_numpy(), "tablerow": at_row})
            for a in ARMS:
                frame[a] = led[a]["imputed"].to_numpy()
            cells_all.append(frame)
C = pd.concat(cells_all, ignore_index=True)
print("\nall ledgers: 5 folds per run, identical cells and truths across the 4 arms, truths = complete table at rebuilt test rows, unit = 3,500-row scale, every test-row gap scored: OK")
print("cells per (slope, draw):", C.groupby(["slope", "draw"]).size().to_dict(), "| partner-missing share:", C.groupby("slope")["pm"].mean().round(3).to_dict())
# same test rows for variant and twin by construction (same seed, same labels)


def rmse(frame, arm):
    return float(np.sqrt(np.mean((frame[arm] - frame["actual"]) ** 2)))


def per_fold(arm, ref, slope, subset="all", drop=()):
    f = C[(C["slope"] == slope) & ~C["column"].isin(drop)]
    if subset == "pm":
        f = f[f["pm"]]
    elif subset == "ps":
        f = f[~f["pm"]]
    out = f.groupby(["draw", "fold"]).apply(lambda g: np.log(rmse(g, arm) / rmse(g, ref)), include_groups=False)
    return out.sort_index()


print("\n================ reproduction of the reported numbers ================")
for arm, ref in (("chain5", "null"), ("null", "b2"), ("chain5", "b2"), ("chain5", "b0t"), ("b0t", "null")):
    print(f"\n--- {arm} vs {ref}")
    for subset in ("all", "pm", "ps"):
        m, tw = per_fold(arm, ref, "2p0", subset), per_fold(arm, ref, "0p0", subset)
        print(f"  {subset:3s}: mech {fmt(m)} | twin {fmt(tw)} | net {fmt(m - tw)}")
    m, tw = per_fold(arm, ref, "2p0", drop=HEAVY), per_fold(arm, ref, "0p0", drop=HEAVY)
    print(f"  without vicprice/nswprice: mech {fmt(m)} | twin {fmt(tw)} | net {fmt(m - tw)}")
    m, tw = per_fold(arm, ref, "2p0", "pm", drop=HEAVY), per_fold(arm, ref, "0p0", "pm", drop=HEAVY)
    print(f"  without heavy, partner missing: mech {fmt(m)} | twin {fmt(tw)} | net {fmt(m - tw)}")

print("\n================ the deciding contrast, taken apart ================")
d = per_fold("chain5", "null", "2p0")
tw = per_fold("chain5", "null", "0p0")
print("per-fold exp(log ratio)-1, mechanism variant:", {k: f"{np.expm1(x):+.1%}" for k, x in d.items()})
print("per-fold, twin:", {k: f"{np.expm1(x):+.1%}" for k, x in tw.items()})
print("folds in favour of the ruler:", int((d < 0).sum()), "of", len(d), "| twin:", int((tw < 0).sum()))
for draw in DRAWS:
    print(f"draw {draw} alone (5 pairs): mech {fmt(d.loc[draw])} | twin {fmt(tw.loc[draw])} | net {fmt(d.loc[draw] - tw.loc[draw])}")
print("10 pairs, test/train ratio 1000/3500:", fmt(d, 1000 / 3500), "| 1000/4000 (reader):", fmt(d, 0.25), "| naive t, no correction:", fmt(d, 0.0))
print("variance factor if the two draws are treated as separate 5-fold CVs averaged (per-draw NB var / 2):")
vs = [(1 / 5 + 0.25) * d.loc[k].var(ddof=1) for k in DRAWS]
se = np.sqrt(sum(vs) / 4)
for df in (8, 4):
    h = tdist.ppf(0.975, df) * se
    print(f"   df={df}: {np.expm1(d.mean()):+.1%} [{np.expm1(d.mean() - h):+.1%}, {np.expm1(d.mean() + h):+.1%}]")
print("pooled-over-all-cells RMSE ratio (not per fold):", f"{rmse(C[C.slope == '2p0'], 'chain5') / rmse(C[C.slope == '2p0'], 'null') - 1:+.1%}",
      "| mean RMSE arm/ref:", round(np.mean([rmse(g, 'chain5') for _, g in C[C.slope == '2p0'].groupby(['draw', 'fold'])]), 4),
      round(np.mean([rmse(g, 'null') for _, g in C[C.slope == '2p0'].groupby(['draw', 'fold'])]), 4))
print("\nper column, mechanism variant, chain5 vs null (10 pairs each) and its twin:")
for c in MECH:
    f = C[C["column"] == c]
    one = {}
    for slope in ("2p0", "0p0"):
        g = f[f["slope"] == slope].groupby(["draw", "fold"]).apply(lambda x: np.log(rmse(x, "chain5") / rmse(x, "null")), include_groups=False)
        one[slope] = g
    sq = C[C.slope == "2p0"].assign(e=lambda x: (x["null"] - x["actual"]) ** 2)
    share = sq[sq.column == c]["e"].sum() / sq["e"].sum()
    print(f"  {c:10s} mech {fmt(one['2p0'])} | twin {fmt(one['0p0'])} | net {fmt(one['2p0'] - one['0p0'])} | share of null's squared error {share:.0%}")
print("\nMAE on the deciding contrast (not the rule's metric):")
for slope in ("2p0", "0p0"):
    g = C[C.slope == slope].groupby(["draw", "fold"]).apply(lambda x: np.log(np.mean(np.abs(x["chain5"] - x["actual"])) / np.mean(np.abs(x["null"] - x["actual"]))), include_groups=False)
    print("  slope", slope, fmt(g))

print("\n================ step C bar arithmetic ================")
gap_log = d.mean()
print(f"gap (mean log ratio) {gap_log:+.4f} = {np.expm1(gap_log):+.2%}; half on the log scale = {np.expm1(gap_log / 2):+.2%}; arithmetic half of -7.2% = {np.expm1(gap_log) / 2:+.2%}")
m_, lo_, hi_ = nb(d)
print(f"half of the interval's ends: [{np.expm1(lo_ / 2):+.2%}, {np.expm1(hi_ / 2):+.2%}]")
M = C[C.slope == "2p0"]
for arm in ("null", "chain5", "b2", "b0t"):
    e = (M[arm] - M["actual"]) ** 2
    print(f"  {arm:6s} pooled MSE all {e.mean():.4f} | pm {e[M.pm].mean():.4f} (share of cells {M.pm.mean():.0%}, share of squared error {e[M.pm].sum() / e.sum():.0%}) | ps {e[~M.pm].mean():.4f}")
# required partner-missing gain when partner-seen cells stay at the null arm's level, per fold
need = []
for (draw, fold), g in M.groupby(["draw", "fold"]):
    e = (g["null"] - g["actual"]) ** 2
    tot, pmse = e.sum(), e[g.pm].sum()
    target = np.exp(gap_log / 2) ** 2  # MSE factor on all cells
    need.append(np.sqrt(max(1 - (1 - target) * tot / pmse, 0)) - 1)
print(f"with partner-seen cells held at the null arm's error, closing half the all-cell gap needs RMSE on partner-missing cells of {np.mean(need):+.2%} vs null (per-fold range {min(need):+.2%}..{max(need):+.2%})")
pmgap = per_fold("chain5", "null", "2p0", "pm").mean()
print(f"the ruler's own gain on those cells is {np.expm1(pmgap):+.2%}: the requirement is {np.log1p(np.mean(need)) / pmgap:.0%} of it")
need_full = []
for (draw, fold), g in M.groupby(["draw", "fold"]):
    e = (g["null"] - g["actual"]) ** 2
    ec = (g["chain5"] - g["actual"]) ** 2
    need_full.append(1 - ec[g.pm].sum() / e[g.pm].sum())
ruler_only_pm = []
for (draw, fold), g in M.groupby(["draw", "fold"]):
    e = (g["null"] - g["actual"]) ** 2
    ec = (g["chain5"] - g["actual"]) ** 2
    hybrid = np.sqrt((ec[g.pm].sum() + e[~g.pm].sum()) / e.sum())
    ruler_only_pm.append(np.log(hybrid))
print(f"a hybrid 'ruler on partner-missing cells, null arm on partner-seen cells' would score {fmt(ruler_only_pm)} vs null on all cells = {np.mean(ruler_only_pm) / gap_log:.0%} of the gap")
print("relative to B2: null vs b2", fmt(per_fold("null", "b2", "2p0")), "| target for the candidate vs b2:", f"{np.expm1(per_fold('null', 'b2', '2p0').mean() + gap_log / 2):+.2%}")
print("\nalternative (post hoc) bars:")
print("  net of twin, all cells:", fmt(d - tw), "half =", f"{np.expm1((d - tw).mean() / 2):+.2%}")
a, b = per_fold("chain5", "null", "2p0", "pm"), per_fold("chain5", "null", "0p0", "pm")
print("  partner missing:", fmt(a), "half =", f"{np.expm1(a.mean() / 2):+.2%}", "| net of twin:", fmt(a - b), "half =", f"{np.expm1((a - b).mean() / 2):+.2%}")
a, b = per_fold("chain5", "null", "2p0", "ps"), per_fold("chain5", "null", "0p0", "ps")
print("  partner seen:", fmt(a), "| twin", fmt(b), "| net:", fmt(a - b))
print("  null vs b2 partner seen, twin:", fmt(per_fold("null", "b2", "0p0", "ps")), "| mech:", fmt(per_fold("null", "b2", "2p0", "ps")))
print("  chain5 vs b2 partner seen, twin:", fmt(per_fold("chain5", "b2", "0p0", "ps")), "| mech:", fmt(per_fold("chain5", "b2", "2p0", "ps")))

print("\n================ twin tax ================")
tax = per_fold("null", "b2", "0p0")
print("null vs b2 on the twin:", fmt(tax), "per fold:", {k: f"{np.expm1(x):+.1%}" for k, x in tax.items()})
for draw in DRAWS:
    print(f"  draw {draw} alone: {fmt(tax.loc[draw])}")
m, lo, hi = nb(tax)
se = (hi - m) / tdist.ppf(0.975, 9)
print(f"  NB standard error on the log scale {se:.4f}; half-width {hi - m:.4f}; one-sided p that the true tax is <= 1%: {tdist.cdf((np.log(1.01) - m) / se, 9):.3f}")
print(f"  with a true tax of 0, chance that the point estimate lands above +1%: {1 - tdist.cdf(np.log(1.01) / se, 9):.2f}")
print("  chain5 vs b2 on the twin:", fmt(per_fold("chain5", "b2", "0p0")), "| b0t vs b2 on the twin:", fmt(per_fold("b0t", "b2", "0p0")))
print("  b2 vs b2 noise floor: not available here (one B2 run per table)")
C.to_pickle(sys.argv[2])
