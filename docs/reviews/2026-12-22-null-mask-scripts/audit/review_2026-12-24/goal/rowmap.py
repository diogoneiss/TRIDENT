import sys, re, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(sys.argv[1]); v = "elec5kp_nsc2p0_s22_60nan"
run = sorted((ROOT/"runs"/"pilot-b2"/f"{v}_s22"/"results"/v).glob("*"))[-1]
full = pd.read_csv(ROOT/"data"/"elec5kp"/"elec5kp_00nan.csv"); nsc = pd.read_csv(ROOT/"data"/"elec5kp"/f"{v}.csv")
print(full.shape, list(full.columns)); print(nsc.isna().mean().round(3).to_dict())
print("complete rows:", int(nsc.drop(columns=[c for c in nsc.columns if c not in full.columns[:8]]).notna().all(axis=1).sum()) if True else 0)
feat = [c for c in nsc.columns if nsc[c].isna().any()]
print("cols with gaps:", feat, "complete rows over them:", int(nsc[feat].notna().all(axis=1).sum()), "rows with exactly one gap:", int((nsc[feat].isna().sum(axis=1)==1).sum()))
print(nsc[feat].isna().sum(axis=1).value_counts().sort_index().to_dict())
rows = {}
for p in sorted((run/"imputation").glob("*_cells.csv")):
    d = pd.read_csv(p); f = int(re.search(r"fold_(\d+)", p.name)[1])
    rows[f] = set(d.row)
    ind = d[d.population=="induced"]
    # does row index the full table? compare actual_original_units to full table at (row, column)
    ok = np.mean([np.isclose(full.loc[r, c], a, rtol=1e-5, atol=1e-6) for r, c, a in zip(ind.row, ind.column, ind.actual_original_units)])
    isnan = np.mean([pd.isna(nsc.loc[r, c]) for r, c in zip(ind.row, ind.column)])
    print(f, len(rows[f]), min(rows[f]), max(rows[f]), "row indexes full table:", ok, "cell is NaN in variant:", isnan, "masked:", (d.population=="masked").sum())
print("disjoint folds:", sum(len(s) for s in rows.values()), len(set().union(*rows.values())))
print(json.load(open(run/"hyperparameters.json")) if (run/"hyperparameters.json").exists() else "")
