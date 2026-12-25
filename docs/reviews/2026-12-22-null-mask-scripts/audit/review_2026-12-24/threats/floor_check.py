import pandas as pd, numpy as np, json
from pathlib import Path
root = Path("results/explore-pilots-2026-12-22")
a = pd.read_csv(root/"data/elec5k/elec5k_nsc0p0_s21_60nan.csv")
b = pd.read_csv(root/"data/elec5kp/elec5kp_nsc0p0_s21_60nan.csv")
print(a.shape, b.shape, list(a.columns)==list(b.columns))
print("identical NaN mask:", (a.isna().values==b.isna().values).all(), "mask agreement", (a.isna().values==b.isna().values).mean())
print("identical values:", a.equals(b))
ca = pd.read_csv(root/"data/elec5k/elec5k_00nan.csv"); cb = pd.read_csv(root/"data/elec5kp/elec5kp_00nan.csv")
print("complete identical:", ca.equals(cb))
for f in ["data/elec5k/elec5k_nsc0p0_s21_60nan.nsc.json","data/elec5kp/elec5kp_nsc0p0_s21_60nan.nsc.json","data/elec5k/elec5k_nsc2p0_s21_60nan.nsc.json","data/elec5kp/elec5kp_nsc2p0_s21_60nan.nsc.json"]:
    print(f, json.loads((root/f).read_text()))
