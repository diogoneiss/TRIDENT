import sys, json, numpy as np, pandas as pd
from pathlib import Path
c = pd.read_pickle(sys.argv[1]); ROOT = Path(sys.argv[2]); comp = pd.read_csv(ROOT / "data/elec5kp/elec5kp_00nan.csv")
MECH = ["date", "transfer", "nswprice", "vicprice", "nswdemand", "vicdemand"]
# 1. tail share in common units (dependent pairs)
rows = []
for (s, d, fo, col), g in c.groupby(["slope", "draw", "fold", "column"]):
    rows.append((s, d, fo, col, np.polyfit(g.actual, g.orig, 1)[0]))
sc = pd.DataFrame(rows, columns=["slope", "draw", "fold", "column", "scale"])
c = c.merge(sc, on=["slope", "draw", "fold", "column"]); sdc = comp[MECH].std()
c["u_null"] = c.e_null * c.scale / c.column.map(sdc)
for s in ("2p0", "0p0"):
    X = c[c.slope == s]
    for nm, e in (("fold unit", X.e_null), ("common unit", X.u_null)):
        se = e**2; print(s, nm, "top-36 share of null SSE", round(float(se.nlargest(36).sum() / se.sum()), 3), "| vicprice share", round(float(se[X.column == "vicprice"].sum() / se.sum()), 3), "| pooled RMSE", round(float(np.sqrt(se.mean())), 3))
print("fold SD / complete-table SD, mean over folds:"); print((sc.assign(r=sc.scale / sc.column.map(sdc)).pivot_table(index="column", columns="slope", values="r")).round(3).to_string())
# why: the observed (kept) values of the column in the masked table vs complete
for v in ("elec5kp_nsc2p0_s21_60nan", "elec5kp_nsc0p0_s21_60nan", "elec5kp_nsc2p0_s22_60nan"):
    t = pd.read_csv(ROOT / "data/elec5kp" / f"{v}.csv")
    print(v, "SD of observed / SD complete:", {col: round(float(t[col].std() / comp[col].std()), 3) for col in MECH}, "| top-50 complete values still observed:", {col: int(t[col].notna()[comp[col].nlargest(50).index].sum()) for col in ("vicprice", "nswprice")})
# 2. positional design (the gate's pairs), draw 21 only: fold scale mech vs twin, and SSE share, from pilot-b2 ledgers
compk = pd.read_csv(ROOT / "data/elec5k/elec5k_00nan.csv")
drv = json.loads((ROOT / "data/elec5k/elec5k_nsc2p0_s21_60nan.nsc.json").read_text())["drivers"]
out = {}
for s in ("2p0", "0p0"):
    v = f"elec5k_nsc{s}_s21_60nan"; fr = []
    for exp, pop in (("pilot-b2", "induced"), ("pilot-null", "induced_column_wise")):
        rd = next((ROOT / "runs" / exp / f"{v}_s21" / "results" / v).iterdir())
        for fo in range(1, 6):
            x = pd.read_csv(rd / "imputation" / f"imputation_fold_{fo}_cells.csv"); x = x[(x.population == pop) & x.column.isin(list(drv))]
            x = x.assign(fold=fo, arm=exp); fr.append(x)
    out[s] = pd.concat(fr)
for s, X in out.items():
    b = X[X.arm == "pilot-b2"]
    scl = b.groupby(["fold", "column"]).apply(lambda g: np.polyfit(g.actual, g.actual_original_units, 1)[0]).groupby("column").mean()
    se = (b.imputed - b.actual)**2
    print("positional", s, "fold SD / complete SD:", (scl / compk[list(drv)].std()).round(3).to_dict(), "| B2 SSE share per column:", (se.groupby(b.column).sum() / se.sum()).round(3).to_dict(), "| top-0.1% share", round(float(se.nlargest(int(len(se) * 0.001)).sum() / se.sum()), 3))
