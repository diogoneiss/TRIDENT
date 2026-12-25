"""Post-hoc pattern-conditional shift on B2's own fills, fitted only on the fold's hidden OBSERVED cells (population 'masked'),
applied to the induced cells. No induced truth is used to fit. Compared against B2, the null arm and the ruler on the same cells."""
import sys, re, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist
ROOT = Path(sys.argv[1]); RUNS, DATA = ROOT/"runs", ROOT/"data"/"elec5kp"
def nb(d, ratio=0.25):
    d = np.asarray(d, float); n = len(d); se = np.sqrt((1/n+ratio)*d.var(ddof=1)); return d.mean(), tdist.ppf(0.975, n-1)*se
def led(arm, slope, draw):
    v = f"elec5kp_nsc{slope}_s{draw}_60nan"
    run = sorted((RUNS/arm/f"{v}_s{draw}"/"results"/v).glob("*"))[-1]
    drivers = json.loads((DATA/f"{v}.nsc.json").read_text())["drivers"]
    return {int(re.search(r"fold_(\d+)", p.name)[1]): pd.read_csv(p) for p in sorted((run/"imputation").glob("*_cells.csv"))}, drivers
def st(act, imp, col):
    e = imp-act; df = pd.DataFrame(dict(e=e, c=col))
    return np.sqrt((e**2).mean()), np.abs(e).mean(), df.groupby("c").e.mean().abs().mean()
rows = []; diag = []
for slope, draw in itertools.product(("2p0","0p0"), (21,22)):
    b2, drivers = led("pilot-b2", slope, draw); nul, _ = led("pilot-null", slope, draw); ch, _ = led("pilot-chain5", slope, draw)
    for f in sorted(b2):
        d = b2[f]; ind = d[(d.population=="induced") & d.column.isin(drivers)].copy(); msk = d[(d.population=="masked") & d.column.isin(drivers)].copy()
        gaps = set(zip(d[d.population=="induced"].row, d[d.population=="induced"].column))
        hid = set(zip(d[d.population=="masked"].row, d[d.population=="masked"].column))
        for x in (ind, msk):
            x["pm"] = [(r, drivers[c]) in gaps for r, c in zip(x.row, x.column)]
            x["phid"] = [(r, drivers[c]) in hid for r, c in zip(x.row, x.column)]
        msk["res"] = msk.actual - msk.imputed
        diag.append(dict(slope=slope, draw=draw, fold=f, n_masked=len(msk), n_pm=int(msk.pm.sum()), n_phid=int(msk.phid.sum()),
                         res_pm=msk[msk.pm].res.mean(), res_ps=msk[~msk.pm].res.mean(), res_ps_vis=msk[~msk.pm & ~msk.phid].res.mean()))
        # shifts: per column x partner state (mean), with shrinkage n/(n+k)
        def shifts(kind, k=0.0):
            out = {}
            for (c, pm), g in msk.groupby(["column", "pm"]):
                r = g.res.to_numpy()
                m = np.mean(r) if kind == "mean" else np.median(r)
                out[(c, pm)] = m * len(r)/(len(r)+k)
            return out
        variants = {"b2": None, "b2+shift(mean)": shifts("mean"), "b2+shift(mean,k=20)": shifts("mean", 20.0), "b2+shift(median)": shifts("median"),
                    "b2+shift(pm only,k=20)": {k_: (v if k_[1] else 0.0) for k_, v in shifts("mean", 20.0).items()}}
        n_ind = nul[f]; n_ind = n_ind[(n_ind.population=="induced_column_wise") & n_ind.column.isin(drivers)].set_index(["row","column"]).imputed
        c_ind = ch[f]; c_ind = c_ind[(c_ind.population=="induced") & c_ind.column.isin(drivers)].set_index(["row","column"]).imputed
        key = list(zip(ind.row, ind.column))
        fills = {name: (ind.imputed.to_numpy() if s is None else ind.imputed.to_numpy() + np.array([s.get((c, pm), 0.0) for c, pm in zip(ind.column, ind.pm)])) for name, s in variants.items()}
        fills["null"] = n_ind.reindex(key).to_numpy(); fills["ruler"] = c_ind.reindex(key).to_numpy()
        for name, imp in fills.items():
            for sub, m in (("all", np.ones(len(ind), bool)), ("pm", ind.pm.to_numpy()), ("ps", ~ind.pm.to_numpy())):
                r, a, b = st(ind.actual.to_numpy()[m], imp[m], ind.column.to_numpy()[m])
                rows.append(dict(arm=name, slope=slope, draw=draw, fold=f, sub=sub, rmse=r, mae=a, absbias=b))
R = pd.DataFrame(rows).set_index(["arm","slope","draw","fold","sub"]).sort_index()
D = pd.DataFrame(diag); print(D.groupby("slope")[["n_masked","n_pm","n_phid","res_pm","res_ps","res_ps_vis"]].mean().round(3).to_string())
def con(a, b, slope, sub, m="rmse"):
    A = R.xs((a, slope), level=("arm","slope")).xs(sub, level="sub")[m]; B = R.xs((b, slope), level=("arm","slope")).xs(sub, level="sub")[m]
    return np.log(A/B)
def fmt(d):
    m, hw = nb(d); return f"{np.expm1(m):+6.1%} [{np.expm1(m-hw):+6.1%},{np.expm1(m+hw):+6.1%}]"
for m in ("rmse", "mae"):
  print(f"\n== {m}: arm vs reference, 10 pairs, NB")
  for a in [x for x in R.index.get_level_values("arm").unique() if x.startswith("b2+")]:
    for ref in ("b2", "null", "ruler"):
        print(f"{a:26s} vs {ref:6s} | mech all {fmt(con(a,ref,'2p0','all',m))} pm {fmt(con(a,ref,'2p0','pm',m))} ps {fmt(con(a,ref,'2p0','ps',m))} | twin all {fmt(con(a,ref,'0p0','all',m))} | net all {fmt(con(a,ref,'2p0','all',m)-con(a,ref,'0p0','all',m))}")
print("\n== abs bias (mean over columns), by arm"); print(R.groupby(["arm","slope","sub"]).absbias.mean().unstack(["slope","sub"]).round(3).to_string())
print("\n== RMSE by arm"); print(R.groupby(["arm","slope","sub"]).rmse.mean().unstack(["slope","sub"]).round(3).to_string())
R.to_csv("posthoc_fold_stats.csv")
