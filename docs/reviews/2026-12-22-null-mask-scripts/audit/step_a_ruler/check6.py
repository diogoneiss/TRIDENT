"""Direct check on disk: the pilot-b0 twin fold-1 ledger at position 367 is the prediction for row 1854, not 1856."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
REPO = Path("<repo>")
ROOT = REPO / "results" / "explore-pilots-2026-12-22"
sys.path.insert(0, str(REPO / "docs/reviews/2026-12-22-null-mask-scripts/pilot"))
from ruler_on_pilot_cells import KW, ledgers
HERE = Path(__file__).parent
variant = "elec5kp_nsc0p0_s21_60nan"
cf = pd.read_csv(ROOT / "data/elec5kp/elec5kp_00nan.csv"); vf = pd.read_csv(ROOT / f"data/elec5kp/{variant}.csv")
features = [c for c in cf.columns if c != "class"]
complete = cf[features].to_numpy(float); gaps = vf[features].isna().to_numpy()
rows = np.load(HERE / f"rows_{variant}_fold1.npy")
train = np.ones(len(complete), bool); train[rows] = False
b2 = ledgers(next((ROOT / "runs/pilot-b2" / f"{variant}_s21/results" / variant).iterdir()))[1]
b0 = ledgers(next((ROOT / "runs/pilot-b0" / f"{variant}_s21/results" / variant).iterdir()))[1]
flags = gaps.astype(float); shown = np.where(gaps, np.nan, complete)
for column in ("date", "nswprice", "vicdemand", "transfer"):
    j = features.index(column); others = [c for c in range(len(features)) if c != j]
    x = np.hstack([shown[:, others], flags[:, others]]); fit = np.where(train & ~gaps[:, j])[0]
    model = HistGradientBoostingRegressor(**KW).fit(x[fit], complete[fit, j])
    cells = b2[(b2["population"] == "induced") & (b2["column"] == column)]
    slope, intercept = np.polyfit(cells["actual_original_units"].astype(float), cells["actual"].astype(float), 1)
    p54, p56 = (slope * model.predict(x[[r]])[0] + intercept for r in (1854, 1856))
    disk = float(b0[(b0["row"] == 367) & (b0["column"] == column)]["imputed"].iloc[0])
    actual = float(b0[(b0["row"] == 367) & (b0["column"] == column)]["actual"].iloc[0])
    print(f"{column}: on disk {disk:.6f} | prediction for row 1854 {p54:.6f} | for row 1856 (the true row, same model) {p56:.6f} | actual {actual:.6f}")
