import sys, glob, json, re, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist, nct

ROOT = Path(sys.argv[1])
RUNS, DATA = ROOT / "runs", ROOT / "data" / "elec5kp"
DRAWS = (21, 22)

def nb(d, ratio=0.25):
    d = np.asarray(d, float); n = len(d)
    se = np.sqrt((1/n + ratio) * d.var(ddof=1))
    return d.mean(), se, tdist.ppf(0.975, n-1) * se

def ledgers(arm, slope, draw):
    v = f"elec5kp_nsc{slope}_s{draw}_60nan"
    run = sorted((RUNS / arm / f"{v}_s{draw}" / "results" / v).glob("*"))[-1]
    out = {}
    for p in sorted((run / "imputation").glob("imputation_fold_*_cells.csv")):
        f = int(re.search(r"_fold_(\d+)_cells", p.name)[1])
        out[f] = pd.read_csv(p)
    drivers = json.loads((DATA / f"{v}.nsc.json").read_text())["drivers"]
    return out, drivers

def cells(arm, slope, draw, pop):
    led, drivers = ledgers(arm, slope, draw)
    out = {}
    for f, d in led.items():
        ind = d[(d.population == "induced") & d.column.isin(drivers)]
        gaps = set(zip(ind.row, ind.column))
        x = d[(d.population == pop) & d.column.isin(drivers)].copy()
        x["pm"] = [(r, drivers[c]) in gaps for r, c in zip(x.row, x.column)]
        out[f] = x[["row", "column", "actual", "imputed", "pm"]].reset_index(drop=True)
    return out, drivers

POP = {"pilot-b2": "induced", "pilot-null": "induced_column_wise", "pilot-chain5": "induced", "pilot-b0t": "induced"}

def stats(x):
    e = x.imputed - x.actual
    ab = np.mean([abs((g.imputed - g.actual).mean()) for _, g in x.groupby("column")])
    return dict(rmse=np.sqrt((e**2).mean()), mae=e.abs().mean(), absbias=ab)

rows = []
for arm, slope, draw in itertools.product(POP, ("2p0", "0p0"), DRAWS):
    cs, _ = cells(arm, slope, draw, POP[arm])
    for f, x in cs.items():
        for sub, part in (("all", x), ("pm", x[x.pm]), ("ps", x[~x.pm])):
            rows.append(dict(arm=arm, slope=slope, draw=draw, fold=f, sub=sub, n=len(part), **stats(part)))
R = pd.DataFrame(rows).set_index(["arm", "slope", "draw", "fold", "sub"]).sort_index()
R.to_csv("fold_stats.csv")

def contrast(a, b, slope, sub, m="rmse", log=True):
    A = R.xs((a, slope), level=("arm", "slope")).xs(sub, level="sub")[m]
    B = R.xs((b, slope), level=("arm", "slope")).xs(sub, level="sub")[m]
    return (np.log(A / B) if log else A - B)

def show(name, d, log=True):
    m, se, hw = nb(d)
    df = len(d) - 1
    mde80 = (tdist.ppf(0.975, df) + tdist.ppf(0.80, df)) * se
    if log:
        print(f"{name:58s} {np.expm1(m):+7.1%} [{np.expm1(m-hw):+6.1%},{np.expm1(m+hw):+6.1%}]  SE(log) {se*100:4.2f}pt  halfwidth {hw*100:4.2f}pt  MDE80 {mde80*100:4.2f}pt  sd_paired {np.std(d, ddof=1)*100:4.2f}pt")
    else:
        print(f"{name:58s} {m:+.3f} [{m-hw:+.3f},{m+hw:+.3f}]  SE {se:.3f}  halfwidth {hw:.3f}  MDE80 {mde80:.3f}")
    return m, se

print("== log-RMSE contrasts, 10 pairs, NB 1/4")
for a, b in (("pilot-chain5", "pilot-null"), ("pilot-null", "pilot-b2"), ("pilot-chain5", "pilot-b2"), ("pilot-b0t", "pilot-null"), ("pilot-chain5", "pilot-b0t")):
    for slope in ("2p0", "0p0"):
        for sub in ("all", "pm", "ps"):
            show(f"{a} vs {b} nsc{slope} {sub}", contrast(a, b, slope, sub))
    for sub in ("all", "pm", "ps"):
        show(f"{a} vs {b} NET {sub}", contrast(a, b, "2p0", sub) - contrast(a, b, "0p0", sub))
print("== abs-bias differences (mean over columns of |bias|), partner missing")
for a, b in (("pilot-chain5", "pilot-null"), ("pilot-null", "pilot-b2"), ("pilot-chain5", "pilot-b2"), ("pilot-chain5", "pilot-b0t"), ("pilot-b0t", "pilot-null")):
    show(f"{a} - {b} nsc2p0 pm absbias", contrast(a, b, "2p0", "pm", "absbias", log=False), log=False)
    show(f"{a} - {b} NET pm absbias", contrast(a, b, "2p0", "pm", "absbias", log=False) - contrast(a, b, "0p0", "pm", "absbias", log=False), log=False)
print(R.groupby(["arm", "slope", "sub"])[["rmse", "mae", "absbias"]].mean().round(3).to_string())
