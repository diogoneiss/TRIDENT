"""Gated single-index tilt on a B2 analogue (NaN-aware HGB), exploration tables only; nothing written under the repo.
usage: gate.py <repo_root> <base> <n_seeds> <folds_csv> <outdir>"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

repo, base, n_seeds, fold_list, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(v) for v in sys.argv[4].split(",")], sys.argv[5]
sys.path.insert(0, os.path.join(repo, "datasets"))
from generate_mnar import tilted
from generate_mar_family import family
root = os.path.join(repo, "datasets", "processed_datasets", base)
complete = pd.read_csv(os.path.join(root, f"{base}_00nan.csv"))
features = [c for c in complete.columns if c != "class"]
X = complete[features].to_numpy(float)
mar, ctl = family(complete, set(), 0.6, (1.5,))[:2]
variants = {
    "mcar_60nan": pd.read_csv(os.path.join(root, f"{base}_60nan.csv"))[features].isna().to_numpy(),
    "probit_60nan": tilted(complete, 0.6)[features].isna().to_numpy(),
    "probit2p0_60nan": tilted(complete, 0.6, slope=2.0)[features].isna().to_numpy(),
    "marf_60nan": mar[1.5][features].isna().to_numpy(),
    "marfctl_60nan": ctl[features].isna().to_numpy(),
}
HGB = dict(max_iter=120, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=1.0, early_stopping=False)
CLF = dict(max_iter=60, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=1.0, early_stopping=False)

def ll(p, m):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-(np.log(p[m]).sum() + np.log(1 - p[~m]).sum()) / len(m))

def one(variant, seed, fold, tr, te, j):
    mask = variants[variant]
    xo = np.where(mask, np.nan, X)
    cm, cs = np.nanmean(xo[tr], 0), np.nanstd(xo[tr], 0)
    cs = np.where(cs > 0, cs, 1.0)
    xs = (X - cm) / cs
    ctx = np.where(mask, np.nan, xs)
    others = [k for k in range(X.shape[1]) if k != j]
    Z = xs[:, [k for k in others if not mask[tr, k].any()]]
    obs_tr, mis_tr, mis_te = tr[~mask[tr, j]], tr[mask[tr, j]], te[mask[te, j]]
    if len(mis_te) == 0 or len(mis_tr) < 30 or len(obs_tr) < 30 or np.std(xs[obs_tr, j]) == 0:
        return None
    rng = np.random.default_rng([seed, fold, j])
    y = xs[obs_tr, j]
    f3 = np.arange(len(obs_tr)) % 3; rng.shuffle(f3)
    oof, pm_tr, pm_te = np.zeros(len(obs_tr)), np.zeros(len(mis_tr)), np.zeros(len(mis_te))
    for f in range(3):
        m = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(ctx[obs_tr[f3 != f]][:, others], y[f3 != f])
        oof[f3 == f] = m.predict(ctx[obs_tr[f3 == f]][:, others])
        pm_tr += m.predict(ctx[mis_tr][:, others]) / 3
        pm_te += m.predict(ctx[mis_te][:, others]) / 3
    truth = xs[mis_te, j]
    # single-index logistic: M ~ mu0 over all training rows
    mu = np.concatenate([oof, pm_tr]); mm = np.concatenate([np.zeros(len(oof), bool), np.ones(len(pm_tr), bool)])
    rows = np.concatenate([obs_tr, mis_tr])
    lr = LogisticRegression(C=1e6, max_iter=500).fit(mu[:, None], mm)
    b = float(lr.coef_[0, 0])
    ll_base = ll(np.full(len(mm), mm.mean()), mm)
    ll_mu_in = ll(lr.predict_proba(mu[:, None])[:, 1], mm)
    lr_stat = 2 * len(mm) * (ll_base - ll_mu_in)
    g3 = np.arange(len(mm)) % 3; rng.shuffle(g3)
    p_mu, p_ctx = np.zeros(len(mm)), np.zeros(len(mm))
    for f in range(3):
        a, t = g3 != f, g3 == f
        p_mu[t] = LogisticRegression(C=1.0, max_iter=500).fit(mu[a, None], mm[a]).predict_proba(mu[t, None])[:, 1]
        p_ctx[t] = (LogisticRegression(C=1.0, max_iter=500).fit(np.column_stack([mu[a], Z[rows[a]]]), mm[a]).predict_proba(np.column_stack([mu[t], Z[rows[t]]]))[:, 1] if Z.shape[1] else p_mu[t])
    ll_mu, ll_ctx = ll(p_mu, mm), ll(p_ctx, mm)
    # empirical-CGF tilt of the held-out residuals (winsorised 1/99)
    r = y - oof
    lo, hi = np.quantile(r, [0.01, 0.99]); rw = np.clip(r, lo, hi)
    def delta(bb):
        w = np.exp(bb * (rw - rw.max() if bb > 0 else rw - rw.min()))
        return float((w * rw).sum() / w.sum() - rw.mean()), float(w.sum() ** 2 / (w ** 2).sum() / len(w))
    d, ess = delta(b)
    s0 = float(np.std(r))
    fills = {"hgb": pm_te, "tilt": pm_te + d, "gauss": pm_te + b * s0 ** 2, "const": pm_te - (pm_te - truth).mean()}
    return {"variant": variant, "seed": seed, "fold": fold, "col": j, "n": len(mis_te), "b": b, "lr": lr_stat, "ess": ess,
            "d": d, "s0": s0, "ll_base": ll_base, "ll_mu": ll_mu, "ll_ctx": ll_ctx,
            "mean_sse": float((truth ** 2).sum()),
            **{f"sse_{k}": float(((v - truth) ** 2).sum()) for k, v in fills.items()},
            **{f"se_{k}": float((v - truth).sum()) for k, v in fills.items()},
            **{f"sae_{k}": float(np.abs(v - truth).sum()) for k, v in fills.items()}}

tasks = []
for variant in variants:
    for seed in range(1, n_seeds + 1):
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
            if fold in fold_list:
                tasks += [(variant, seed, fold, tr, te, j) for j in range(X.shape[1])]
res = [r for r in Parallel(n_jobs=11)(delayed(one)(*t) for t in tasks) if r is not None]
pd.DataFrame(res).to_csv(os.path.join(outdir, f"gate2_{base}.csv"), index=False)
print(base, len(res), "rows")
