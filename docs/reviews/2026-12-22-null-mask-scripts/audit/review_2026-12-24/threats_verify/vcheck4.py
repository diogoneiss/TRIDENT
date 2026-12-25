import sys, json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import t as student
ROOT = Path(sys.argv[1]); MECH = ["date", "transfer", "nswprice", "vicprice", "nswdemand", "vicdemand"]
def nb(d, rho=0.25):
    d = np.asarray(d, float); n = len(d); m, s = d.mean(), d.std(ddof=1)
    h = student.ppf(0.975, n - 1) * s * np.sqrt(1 / n + rho); return f"{100*np.expm1(m):+.1f}% [{100*np.expm1(m-h):+.1f}, {100*np.expm1(m+h):+.1f}] ({int((d<0).sum())}/{n}<0)"
res = {}
for s in ("2p0", "0p0"):
    r = {k: [] for k in ("cw_vs_b2", "joint_vs_b2", "cw_vs_joint")}
    for d in (21, 22):
        v = f"elec5kp_nsc{s}_s{d}_60nan"
        nd = next((ROOT / "runs/pilot-null" / f"{v}_s{d}" / "results" / v).iterdir()); bd = next((ROOT / "runs/pilot-b2" / f"{v}_s{d}" / "results" / v).iterdir())
        for fo in range(1, 6):
            n = pd.read_csv(nd / "imputation" / f"imputation_fold_{fo}_cells.csv"); b = pd.read_csv(bd / "imputation" / f"imputation_fold_{fo}_cells.csv")
            f = lambda x, pop: x[(x.population == pop) & x.column.isin(MECH)].set_index(["row", "column"]).sort_index()
            cw, jo, b2 = f(n, "induced_column_wise"), f(n, "induced"), f(b, "induced")
            assert (cw.index == b2.index).all() and (jo.index == b2.index).all()
            rm = lambda x: np.sqrt(((x.imputed - x.actual)**2).mean())
            r["cw_vs_b2"].append(np.log(rm(cw) / rm(b2))); r["joint_vs_b2"].append(np.log(rm(jo) / rm(b2))); r["cw_vs_joint"].append(np.log(rm(cw) / rm(jo)))
    res[s] = {k: np.array(x) for k, x in r.items()}
    print(s, {k: nb(x) for k, x in res[s].items()})
for k in ("cw_vs_b2", "joint_vs_b2"):
    print("net", k, nb(res["2p0"][k] - res["0p0"][k]))
