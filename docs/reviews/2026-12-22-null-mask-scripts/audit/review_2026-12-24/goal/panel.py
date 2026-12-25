import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist
ROOT = Path(sys.argv[1])
def nb(d, ratio=0.25):
    d = np.asarray(d, float); n = len(d); se = np.sqrt((1/n+ratio)*d.var(ddof=1)); hw = tdist.ppf(0.975, n-1)*se; return d.mean(), d.mean()-hw, d.mean()+hw
MECH = ["date","transfer","nswprice","vicprice","nswdemand","vicdemand"]
for slope in ("2p0","0p0"):
    fm, pc = [], []
    for draw in (21,22):
        v = f"elec5kp_nsc{slope}_s{draw}_60nan"
        run = sorted((ROOT/"runs"/"pilot-b2"/f"{v}_s{draw}"/"results"/v).glob("*"))[-1]
        a = pd.read_csv(run/"metrics"/"raw_fold_metrics.csv"); a["draw"] = draw; fm.append(a)
        b = pd.read_csv(run/"metrics"/"per_column_imputation.csv"); b["draw"] = draw; pc.append(b)
    fm, pc = pd.concat(fm), pd.concat(pc)
    print(f"\n### nsc{slope}: headline impute_score (all 8 columns, lower is better), B2 vs each panel baseline, 10 pairs, NB 1/4")
    b2 = fm["impute/induced/impute_score"].to_numpy()
    print(f"B2 mean {b2.mean():.4f}")
    for base in ("hgb","lgbm","missforest","condexp","softimpute","ice","knn10","mean_mode"):
        col = f"impute/induced/baseline/{base}/impute_score"
        if col not in fm: continue
        o = fm[col].to_numpy(); m, lo, hi = nb(np.log(b2/o))
        print(f"  vs {base:10s} mean {o.mean():.4f}  B2 relative {np.expm1(m):+6.1%} [{np.expm1(lo):+6.1%},{np.expm1(hi):+6.1%}]  B2 better in {int((b2<o).sum())}/10 folds")
    bar = np.minimum(fm["impute/induced/baseline/hgb/impute_score"], fm["impute/induced/baseline/lgbm/impute_score"]).to_numpy()
    m, lo, hi = nb(np.log(b2/bar)); print(f"  vs per-fold best of hgb/lgbm (oracle 'bar'): {np.expm1(m):+6.1%} [{np.expm1(lo):+6.1%},{np.expm1(hi):+6.1%}]")
    p = pc[(pc.population=="induced") & pc.column.isin(MECH)]
    w = p.pivot_table(index=["draw","fold","column"], columns="metric", values="value")
    print("  mechanism columns, pooled RMSE per fold (cells-weighted mean of squared per-column RMSE):")
    def pooled(prefix):
        r = w[f"{prefix}rmse_num_z"]; n = w["n_num_cells"]
        return np.sqrt((r**2*n).groupby(level=["draw","fold"]).sum()/n.groupby(level=["draw","fold"]).sum())
    b2r = pooled("")
    for base in ("hgb","lgbm","missforest","ice","mean_mode"):
        o = pooled(f"baseline/{base}/"); m, lo, hi = nb(np.log(b2r/o))
        print(f"    B2 {b2r.mean():.3f} vs {base:10s} {o.mean():.3f}: B2 relative {np.expm1(m):+6.1%} [{np.expm1(lo):+6.1%},{np.expm1(hi):+6.1%}]  B2 better in {int((b2r<o).sum())}/10")
