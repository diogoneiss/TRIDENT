"""Per-stream predictions of the ruler's chain for one variant/fold, recomputed with MY folds; saved to scratch.
Imports chain and KW read-only from the repo scripts (no write_run is called)."""
import sys, time
import numpy as np, pandas as pd
from common import *
sys.path.insert(0, str(REPO / "docs/reviews/2026-12-22-null-mask-scripts"))
from nsc_odds_analogue import KW, chain  # noqa
from sklearn.ensemble import HistGradientBoostingRegressor

STREAMS = int(sys.argv[4]) if len(sys.argv) > 4 else 5

def cells_of(variant, seed, fold, te, feats):
    L = ledger("pilot-b2", variant, seed, fold)
    x = L[(L["population"] == "induced") & (L["kind"] == "numerical")].copy()
    return x, te[x["row"].to_numpy()], np.array([feats.index(c) for c in x["column"]])

def main(variant, seed, fold):
    out = OUT / "streams" / f"{variant}_f{fold}.npz"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        return
    cf, vf = load(variant)
    feats = [c for c in cf.columns if c != "class"]
    C = cf[feats].to_numpy(float); G = vf[feats].isna().to_numpy()
    tr, va, te = my_folds(vf["class"].to_numpy(), seed)[fold - 1]
    train = np.zeros(len(C), bool); train[tr] = True
    x, ar, ac = cells_of(variant, seed, fold, te, feats)
    t0 = time.time()
    per = []
    for s in range(STREAMS):
        one = chain(C, G, train, np.random.default_rng([seed, fold, s]))
        full = np.column_stack([one[j] for j in range(len(feats))])
        per.append(full[ar, ac])
    obs = np.where(G, np.nan, C); flags = G.astype(float)
    b0 = np.zeros(len(ar))
    for j in range(len(feats)):
        others = [c for c in range(len(feats)) if c != j]
        X = np.hstack([obs[:, others], flags[:, others]])
        fit = np.where(train & ~G[:, j])[0]
        pred = np.zeros(len(C)); pred[G[:, j]] = HistGradientBoostingRegressor(**KW).fit(X[fit], C[fit, j]).predict(X[G[:, j]])
        m = ac == j
        b0[m] = pred[ar[m]]
    np.savez(out, per=np.array(per), b0t=b0, row=x["row"].to_numpy(), col=ac, at_row=ar,
             truth=x["actual_original_units"].astype(float).to_numpy(), scaled=x["actual"].astype(float).to_numpy())
    print(f"{variant} fold {fold}: {STREAMS} streams in {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
