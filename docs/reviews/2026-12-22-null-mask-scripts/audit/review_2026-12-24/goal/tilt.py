"""Verifier's check of C4(i) at its cheapest: per (column, partner state) offsets on B2's fills, fitted on the test fold's
hidden OBSERVED cells ('masked'), (a) unweighted = the reviewer's B2+offset, (b) weighted by the ORACLE odds of the column's
gap at the partner's TRUE value (the identity's tilt; not deployable for partner-missing cells), (c) the same weights
Rao-Blackwellised on the column's own value, (d) ceiling: the fold's true induced bias per (column, state) removed (cheats).
Post hoc, cells already read many times."""
import sys, re, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
ROOT = Path(sys.argv[1]); RUNS, DATA = ROOT/"runs", ROOT/"data"/"elec5kp"
CLIP = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
def nb(d, ratio=0.25):
    d = np.asarray(d, float); n = len(d); se = np.sqrt((1/n+ratio)*d.var(ddof=1)); return d.mean(), tdist.ppf(0.975, n-1)*se
def fmt(d):
    m, hw = nb(d); return f"{np.expm1(m):+6.1%} [{np.expm1(m-hw):+6.1%},{np.expm1(m+hw):+6.1%}] ({int((np.asarray(d)<0).sum())}/{len(d)}<0)"
def folds(labels, seed):
    enc = LabelEncoder().fit_transform(labels); out = []
    for rest, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(enc)), enc):
        keep, _ = next(StratifiedShuffleSplit(n_splits=1, test_size=0.1/0.8, random_state=seed).split(np.zeros(len(rest)), enc[rest]))
        out.append((rest[keep], test))
    return out
def led(arm, v, draw):
    run = sorted((RUNS/arm/f"{v}_s{draw}"/"results"/v).glob("*"))[-1]
    return {int(re.search(r"fold_(\d+)", p.name)[1]): pd.read_csv(p) for p in sorted((run/"imputation").glob("*_cells.csv"))}
full = pd.read_csv(DATA/"elec5kp_00nan.csv"); feats = [c for c in full.columns if c != "class"]
rows = []; diag = []
for slope, draw in itertools.product(("2p0","0p0"), (21,22)):
    v = f"elec5kp_nsc{slope}_s{draw}_60nan"; var = pd.read_csv(DATA/f"{v}.csv")
    drivers = json.loads((DATA/f"{v}.nsc.json").read_text())["drivers"]
    gap = var[feats].isna()
    # oracle propensity of column j's gap at the partner's complete value, every row
    odds = {}
    for j, k in drivers.items():
        clf = HistGradientBoostingClassifier(max_iter=60, max_depth=3, learning_rate=0.1, random_state=0).fit(full[[k]].to_numpy(), gap[j].to_numpy())
        p = np.clip(clf.predict_proba(full[[k]].to_numpy())[:, 1], CLIP, 1-CLIP); odds[j] = p/(1-p)
    b2 = led("pilot-b2", v, draw); nul = led("pilot-null", v, draw); ch = led("pilot-chain5", v, draw)
    F = folds(full["class"].to_numpy(), draw)
    for f in sorted(b2):
        d = b2[f]; test = F[f-1][1]
        ind = d[(d.population=="induced") & d.column.isin(drivers)].copy(); msk = d[(d.population=="masked") & d.column.isin(drivers)].copy()
        for x in (ind, msk):
            x["g"] = test[x.row.to_numpy()]
            ok = np.isclose([full.at[g, c] for g, c in zip(x.g, x.column)], x.actual_original_units.astype(float), rtol=1e-6, atol=1e-9).mean()
            assert ok > 0.999, (v, f, ok)
            x["pm"] = [bool(gap.at[g, drivers[c]]) for g, c in zip(x.g, x.column)]
        assert all(gap.at[g, c] for g, c in zip(ind.g, ind.column)) and not any(gap.at[g, c] for g, c in zip(msk.g, msk.column))
        msk["res"] = msk.actual - msk.imputed
        msk["w"] = [odds[c][g] for g, c in zip(msk.g, msk.column)]
        # Rao-Blackwellised weight: E[odds | own value], fitted per column on every row of the table where the column is seen, by partner state
        msk["wrb"] = np.nan
        for (c, pm), gdf in msk.groupby(["column", "pm"]):
            sel = (~gap[c].to_numpy()) & (gap[drivers[c]].to_numpy() == pm)
            reg = HistGradientBoostingRegressor(max_iter=60, max_depth=3, loss="poisson", random_state=0).fit(full.loc[sel, [c]].to_numpy(), odds[c][sel])
            msk.loc[gdf.index, "wrb"] = reg.predict(full.loc[gdf.g.to_numpy(), [c]].to_numpy())
        def offs(wcol):
            out = {}
            for key, g in msk.groupby(["column", "pm"]):
                w = np.ones(len(g)) if wcol is None else g[wcol].to_numpy()
                out[key] = float((w*g.res).sum()/w.sum())
                if wcol == "w": diag.append(dict(slope=slope, draw=draw, fold=f, column=key[0], pm=key[1], n=len(g), ess=w.sum()**2/(w**2).sum()))
            return out
        ind["e"] = ind.imputed - ind.actual
        ceil = (-ind.groupby(["column", "pm"]).e.mean()).to_dict()
        key = list(zip(ind.row, ind.column)); pm = ind.pm.to_numpy(); base = ind.imputed.to_numpy()
        ap = lambda s: base + np.array([s.get((c, p), 0.0) for c, p in zip(ind.column, ind.pm)])
        fills = {"b2": base, "b2+offset": ap(offs(None)), "b2+tilt(real odds)": ap(offs("w")), "b2+tilt(RB odds)": ap(offs("wrb")), "b2+ceiling offset": ap(ceil)}
        o_plain, o_rb = offs(None), offs("wrb")
        fills["b2+tilt(RB) pm, plain ps"] = base + np.array([(o_rb if p else o_plain).get((c, p), 0.0) for c, p in zip(ind.column, ind.pm)])
        fills["null"] = nul[f][nul[f].population=="induced_column_wise"].set_index(["row","column"]).imputed.reindex(key).to_numpy()
        fills["ruler"] = ch[f][ch[f].population=="induced"].set_index(["row","column"]).imputed.reindex(key).to_numpy()
        act = ind.actual.to_numpy(); col = ind.column.to_numpy()
        for name, imp in fills.items():
            for sub, m in (("all", np.ones(len(ind), bool)), ("pm", pm), ("ps", ~pm)):
                e = imp[m]-act[m]
                rows.append(dict(arm=name, slope=slope, draw=draw, fold=f, sub=sub, rmse=np.sqrt((e**2).mean()), mae=np.abs(e).mean(),
                                 absbias=pd.DataFrame(dict(e=e, c=col[m])).groupby("c").e.mean().abs().mean()))
R = pd.DataFrame(rows).set_index(["arm","slope","draw","fold","sub"]).sort_index(); R.to_csv("tilt_fold_stats.csv")
D = pd.DataFrame(diag); print("ESS of the real-odds weights per (column, state) group, mean over folds:"); print(D.groupby(["slope","pm"])[["n","ess"]].mean().round(1).to_string())
def con(a, b, slope, sub, m="rmse"):
    A = R.xs((a, slope), level=("arm","slope")).xs(sub, level="sub")[m]; B = R.xs((b, slope), level=("arm","slope")).xs(sub, level="sub")[m]; return np.log(A/B)
for a in ("b2+offset", "b2+tilt(real odds)", "b2+tilt(RB odds)", "b2+tilt(RB) pm, plain ps", "b2+ceiling offset", "null", "ruler"):
    print(f"{a:26s} vs b2  | mech all {fmt(con(a,'b2','2p0','all'))} pm {fmt(con(a,'b2','2p0','pm'))} ps {fmt(con(a,'b2','2p0','ps'))} | twin all {fmt(con(a,'b2','0p0','all'))}")
for a in ("b2+offset", "b2+tilt(real odds)", "b2+tilt(RB odds)", "b2+tilt(RB) pm, plain ps", "b2+ceiling offset"):
    print(f"{a:26s} vs null| mech all {fmt(con(a,'null','2p0','all'))} pm {fmt(con(a,'null','2p0','pm'))} | mae all {fmt(con(a,'null','2p0','all','mae'))}")
print(R.groupby(["arm","slope","sub"]).absbias.mean().unstack(["slope","sub"]).round(3).to_string())
print(R.groupby(["arm","slope","sub"]).rmse.mean().unstack(["slope","sub"]).round(3).to_string())
