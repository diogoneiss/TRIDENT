"""Compare my recomputed mean-of-5 chain and b0t with the stored pilot-chain5 / pilot-b0t ledgers."""
import numpy as np, pandas as pd
from common import *
feats = None
for variant, seed in VARIANTS:
    cf, vf = load(variant); feats = [c for c in cf.columns if c != "class"]
    C = cf[feats].to_numpy(float); G = vf[feats].isna().to_numpy(); obs = np.where(G, np.nan, C)
    folds = my_folds(vf["class"].to_numpy(), seed)
    for fold in range(1, 6):
        p = OUT / "streams" / f"{variant}_f{fold}.npz"
        if not p.exists():
            continue
        z = np.load(p); tr = folds[fold - 1][0]
        mean5 = z["per"].mean(0)
        col = z["col"]; truth = z["truth"]; scaled = z["scaled"]
        out = {}
        for name, ans in (("pilot-chain5", mean5), ("pilot-b0t", z["b0t"])):
            L = ledger(name, variant, seed, fold)
            assert (L["row"].to_numpy() == z["row"]).all() and (L["column"].to_numpy() == np.array(feats)[col]).all()
            stored = L["imputed"].astype(float).to_numpy()
            mine_poly = np.empty(len(ans)); mine_train = np.empty(len(ans))
            for j in np.unique(col):
                m = col == j
                s, i = np.polyfit(truth[m], scaled[m], 1)
                mine_poly[m] = s * ans[m] + i
                mu, sd = np.nanmean(obs[tr, j]), np.nanstd(obs[tr, j])
                mine_train[m] = (ans[m] - mu) / sd
            out[name] = (np.abs(mine_poly - stored).max(), np.abs(mine_train - stored).max(), np.abs(mine_train - mine_poly).max() , np.sqrt(np.mean((stored-scaled)**2)), np.sqrt(np.mean((mine_train-scaled)**2)))
        print(f"{variant} f{fold}: " + " | ".join(f"{k}: max|mine(polyfit map)-stored|={a:.2e}, max|mine(train scaler)-stored|={b:.2e}, max|polyfit-train map|={c:.2e}, RMSE all num cols stored={r1:.6f} train-scaler={r2:.6f}" for k, (a, b, c, r1, r2) in out.items()))
