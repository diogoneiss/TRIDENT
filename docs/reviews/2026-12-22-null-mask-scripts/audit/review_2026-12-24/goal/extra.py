import sys, re, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist
ROOT = Path(sys.argv[1]); RUNS = ROOT/"runs"; base = "elec5kp"
def nb(d, ratio=0.25):
    d = np.asarray(d, float); n = len(d); se = np.sqrt((1/n+ratio)*d.var(ddof=1)); return d.mean(), tdist.ppf(0.975, n-1)*se
def fmt(d):
    m, hw = nb(d); return f"{np.expm1(m):+6.1%} [{np.expm1(m-hw):+6.1%},{np.expm1(m+hw):+6.1%}] ({int((np.asarray(d)<0).sum())}/{len(d)}<0)"
def led(arm, slope, draw):
    v = f"{base}_nsc{slope}_s{draw}_60nan"
    run = sorted((RUNS/arm/f"{v}_s{draw}"/"results"/v).glob("*"))[-1]
    drivers = json.loads((ROOT/"data"/base/f"{v}.nsc.json").read_text())["drivers"]
    return {int(re.search(r"fold_(\d+)", p.name)[1]): pd.read_csv(p) for p in sorted((run/"imputation").glob("*_cells.csv"))}, drivers
rows = []
for slope, draw in itertools.product(("2p0","0p0"), (21,22)):
    L = {a: led(a, slope, draw)[0] for a in ("pilot-b2","pilot-null","pilot-chain5","pilot-b0t")}; drivers = led("pilot-b2", slope, draw)[1]
    for f in sorted(L["pilot-b2"]):
        d = L["pilot-b2"][f]; ind = d[(d.population=="induced") & d.column.isin(drivers)].copy()
        gaps = set(zip(d[d.population=="induced"].row, d[d.population=="induced"].column))
        pm = np.array([(r, drivers[c]) in gaps for r, c in zip(ind.row, ind.column)]); key = list(zip(ind.row, ind.column))
        g = lambda arm, pop: L[arm][f][L[arm][f].population==pop].set_index(["row","column"]).imputed.reindex(key).to_numpy()
        F = {"b2": ind.imputed.to_numpy(), "null": g("pilot-null","induced_column_wise"), "ruler": g("pilot-chain5","induced"), "b0t": g("pilot-b0t","induced")}
        F["route(null on pm, b2 on ps)"] = np.where(pm, F["null"], F["b2"])
        F["avg(b2, ruler)"] = (F["b2"]+F["ruler"])/2; F["avg(null, ruler)"] = (F["null"]+F["ruler"])/2; F["avg(b2, b0t)"] = (F["b2"]+F["b0t"])/2
        act = ind.actual.to_numpy()
        for name, imp in F.items():
            for sub, m in (("all", np.ones(len(ind), bool)), ("pm", pm), ("ps", ~pm)):
                e = imp[m]-act[m]; rows.append(dict(arm=name, slope=slope, draw=draw, fold=f, sub=sub, rmse=np.sqrt((e**2).mean()),
                    absbias=pd.DataFrame(dict(e=e, c=ind.column.to_numpy()[m])).groupby("c").e.mean().abs().mean()))
R = pd.DataFrame(rows).set_index(["arm","slope","draw","fold","sub"]).sort_index()
def con(a, b, slope, sub):
    A = R.xs((a, slope), level=("arm","slope")).xs(sub, level="sub").rmse; B = R.xs((b, slope), level=("arm","slope")).xs(sub, level="sub").rmse; return np.log(A/B)
for a, refs in (("route(null on pm, b2 on ps)", ("b2","null")), ("avg(b2, ruler)", ("ruler","b2")), ("avg(null, ruler)", ("ruler",)), ("avg(b2, b0t)", ("b0t","b2"))):
    for ref in refs:
        print(f"{a:28s} vs {ref:5s} | mech all {fmt(con(a,ref,'2p0','all'))} pm {fmt(con(a,ref,'2p0','pm'))} | twin all {fmt(con(a,ref,'0p0','all'))}")
print(R.groupby(["arm","slope","sub"]).absbias.mean().unstack(["slope","sub"]).round(3).to_string())
