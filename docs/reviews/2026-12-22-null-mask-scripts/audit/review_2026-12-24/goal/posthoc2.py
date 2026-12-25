"""(1) the per-(column, partner-state) offset on B2, rerun on the positional-pair ledgers (elec5k, draw 21) and per draw;
(2) a composite arm: ruler fills on partner-missing cells, B2 fills on partner-seen cells, read on step C's three clauses."""
import sys, re, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist
ROOT = Path(sys.argv[1]); RUNS = ROOT/"runs"
def nb(d, ratio=0.25):
    d = np.asarray(d, float); n = len(d); se = np.sqrt((1/n+ratio)*d.var(ddof=1)); return d.mean(), tdist.ppf(0.975, n-1)*se
def fmt(d, ratio=0.25):
    m, hw = nb(d, ratio); return f"{np.expm1(m):+6.1%} [{np.expm1(m-hw):+6.1%},{np.expm1(m+hw):+6.1%}] ({int((np.asarray(d)<0).sum())}/{len(d)}<0)"
def led(arm, base, slope, draw):
    v = f"{base}_nsc{slope}_s{draw}_60nan"
    run = sorted((RUNS/arm/f"{v}_s{draw}"/"results"/v).glob("*"))[-1]
    drivers = json.loads((ROOT/"data"/base/f"{v}.nsc.json").read_text())["drivers"]
    return {int(re.search(r"fold_(\d+)", p.name)[1]): pd.read_csv(p) for p in sorted((run/"imputation").glob("*_cells.csv"))}, drivers
def st(act, imp, col):
    e = imp-act; return np.sqrt((e**2).mean()), np.abs(e).mean(), pd.DataFrame(dict(e=e, c=col)).groupby("c").e.mean().abs().mean()
def build(base, draws, ruler):
    rows = []
    for slope, draw in itertools.product(("2p0","0p0"), draws):
        b2, drivers = led("pilot-b2", base, slope, draw); nul, _ = led("pilot-null", base, slope, draw); ch, _ = led(ruler, base, slope, draw)
        for f in sorted(b2):
            d = b2[f]; ind = d[(d.population=="induced") & d.column.isin(drivers)].copy(); msk = d[(d.population=="masked") & d.column.isin(drivers)].copy()
            gaps = set(zip(d[d.population=="induced"].row, d[d.population=="induced"].column))
            for x in (ind, msk): x["pm"] = [(r, drivers[c]) in gaps for r, c in zip(x.row, x.column)]
            msk["res"] = msk.actual - msk.imputed
            s = msk.groupby(["column","pm"]).res.mean().to_dict()
            key = list(zip(ind.row, ind.column)); pm = ind.pm.to_numpy()
            fills = {"b2": ind.imputed.to_numpy()}
            fills["b2+offset"] = fills["b2"] + np.array([s.get((c, p), 0.0) for c, p in zip(ind.column, ind.pm)])
            fills["null"] = nul[f][(nul[f].population=="induced_column_wise")].set_index(["row","column"]).imputed.reindex(key).to_numpy()
            fills["ruler"] = ch[f][(ch[f].population=="induced")].set_index(["row","column"]).imputed.reindex(key).to_numpy()
            fills["composite(ruler on pm, b2 on ps)"] = np.where(pm, fills["ruler"], fills["b2"])
            fills["composite(ruler on pm, null on ps)"] = np.where(pm, fills["ruler"], fills["null"])
            for name, imp in fills.items():
                assert np.isfinite(imp).all(), name
                for sub, m in (("all", np.ones(len(ind), bool)), ("pm", pm), ("ps", ~pm)):
                    r, a, b = st(ind.actual.to_numpy()[m], imp[m], ind.column.to_numpy()[m])
                    rows.append(dict(arm=name, slope=slope, draw=draw, fold=f, sub=sub, rmse=r, mae=a, absbias=b))
    return pd.DataFrame(rows).set_index(["arm","slope","draw","fold","sub"]).sort_index()
def con(R, a, b, slope, sub, m="rmse"):
    A = R.xs((a, slope), level=("arm","slope")).xs(sub, level="sub")[m]; B = R.xs((b, slope), level=("arm","slope")).xs(sub, level="sub")[m]
    return np.log(A/B)
print("#### positional pairs (elec5k, draw 21, 5 pairs; ruler = single-stream pilot-chain)")
P = build("elec5k", (21,), "pilot-chain")
for a, ref in (("b2+offset","b2"), ("null","b2"), ("b2+offset","null"), ("ruler","b2")):
    print(f"{a:10s} vs {ref:5s} rmse | mech all {fmt(con(P,a,ref,'2p0','all'))} pm {fmt(con(P,a,ref,'2p0','pm'))} ps {fmt(con(P,a,ref,'2p0','ps'))} | twin {fmt(con(P,a,ref,'0p0','all'))}")
    print(f"{'':19s} mae  | mech all {fmt(con(P,a,ref,'2p0','all','mae'))} pm {fmt(con(P,a,ref,'2p0','pm','mae'))} | twin {fmt(con(P,a,ref,'0p0','all','mae'))}")
print(P.groupby(["arm","slope","sub"]).absbias.mean().unstack(["slope","sub"]).round(3).to_string())
print("\n#### dependent pairs (elec5kp, draws 21+22, 10 pairs; ruler = pilot-chain5)")
D = build("elec5kp", (21,22), "pilot-chain5")
for a, ref in (("b2+offset","b2"), ("b2+offset","null")):
    for dr in (21, 22):
        sel = lambda s: s[s.index.get_level_values("draw")==dr]
        print(f"{a} vs {ref} draw {dr} alone: mech all {fmt(sel(con(D,a,ref,'2p0','all')))} twin {fmt(sel(con(D,a,ref,'0p0','all')))}")
    print(f"{a} vs {ref} at NB 2/7: mech all {fmt(con(D,a,ref,'2p0','all'), 2/7)} twin {fmt(con(D,a,ref,'0p0','all'), 2/7)}")
print("\n## step C clauses on constructed arms")
BAR = -0.0373
for a, base in (("composite(ruler on pm, b2 on ps)", "b2"), ("composite(ruler on pm, null on ps)", "null"), ("ruler", "b2"), ("b2+offset", "b2"), ("null", "b2")):
    c1 = con(D, a, "null", "2p0", "all"); c2 = con(D, a, "b2", "0p0", "all"); c3 = con(D, a, base, "2p0", "ps")
    m1 = c1.mean(); m2, hw2 = nb(c2); m3, hw3 = nb(c3)
    print(f"{a:36s} | clause1 vs null {fmt(c1)} mean log {m1:+.4f} -> {'pass' if m1 <= BAR else 'FAIL'} | clause2 twin vs b2 {fmt(c2)} -> {'pass' if abs(np.expm1(m2)) <= 0.01 or m2 < 0 else 'FAIL'}{' (No-Go clause: >1% worse, zero excluded)' if np.expm1(m2) > 0.01 and m2-hw2 > 0 else ''} | clause3 ps vs {base} {fmt(c3)} -> {'pass' if (m3-hw3) <= 0 <= (m3+hw3) or m3 < 0 else 'FAIL'}")
    print(f"{'':36s} | vs b2 mech all {fmt(con(D,a,'b2','2p0','all'))}; pm absbias {D.xs((a,'2p0'),level=('arm','slope')).xs('pm',level='sub').absbias.mean():.3f}")
