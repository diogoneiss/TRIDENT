import pandas as pd, numpy as np, json
from pathlib import Path
root = Path("results/explore-pilots-2026-12-22/runs")
def run(exp, v):
    return next((root/exp/f"{v}_s21"/"results"/v).iterdir())
for exp in ["pilot-b2","pilot-null","pilot-b0","pilot-chain","pilot-2s-mean"]:
    try:
        ra, rb = run(exp,"elec5k_nsc0p0_s21_60nan"), run(exp,"elec5kp_nsc0p0_s21_60nan")
    except Exception as e:
        print(exp, "missing", e); continue
    print("==", exp, ra.name, rb.name)
    ha = json.loads((ra/"hyperparameters.json").read_text()); hb = json.loads((rb/"hyperparameters.json").read_text())
    diff = {k:(ha.get(k),hb.get(k)) for k in set(ha)|set(hb) if ha.get(k)!=hb.get(k)}
    print("  hyperparameter differences:", diff)
    for fold in range(1,6):
        a = pd.read_csv(ra/"imputation"/f"imputation_fold_{fold}_cells.csv"); b = pd.read_csv(rb/"imputation"/f"imputation_fold_{fold}_cells.csv")
        if fold==1: print("  populations", a.population.value_counts().to_dict(), b.population.value_counts().to_dict())
        for pop in a.population.unique():
            x = a[(a.population==pop)&(a.kind=="numerical")]; y = b[(b.population==pop)&(b.kind=="numerical")]
            m = x.merge(y, on=["row","column"], suffixes=("_a","_b"))
            print(f"  fold {fold} {pop}: n {len(x)} {len(y)} merged {len(m)} max|d actual| {np.abs(m.actual_a-m.actual_b).max():.2e} max|d imputed| {np.abs(m.imputed_a-m.imputed_b).max():.3e} rmse_a {np.sqrt(((m.imputed_a-m.actual_a)**2).mean()):.4f} rmse_b {np.sqrt(((m.imputed_b-m.actual_b)**2).mean()):.4f} corr err {np.corrcoef(m.imputed_a-m.actual_a, m.imputed_b-m.actual_b)[0,1]:.4f}")
