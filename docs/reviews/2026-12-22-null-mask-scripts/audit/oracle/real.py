"""The same shifts on two exploration tables (kc2, spambase), mechanisms drawn in memory with the repo's own
generator (datasets/generate_mnar.tilted, seed 1060, slope 0.5 = <base>_probit_60nan) and the repo's MCAR file.
Nothing is written under the repo. usage: real.py <repo_root> <base> <n_seeds>"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import sim  # noqa: E402

repo, base, n_seeds = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, os.path.join(repo, "datasets"))
from generate_mnar import tilted  # noqa: E402  (pure function; reads and writes nothing)

root = os.path.join(repo, "datasets", "processed_datasets", base)
complete = pd.read_csv(os.path.join(root, f"{base}_00nan.csv"))
features = [c for c in complete.columns if c != "class"]
X = complete[features].to_numpy(float)
from generate_mar_family import family  # noqa: E402  (pure; SEED 4060, slope 1.5 = <base>_marf_60nan)
variants = {
    **({"marf_60nan": family(complete, set(), 0.6, (1.5,))[0][1.5][features].isna().to_numpy()} if base == "kc2" else {}),
    "probit_60nan": tilted(complete, 0.6)[features].isna().to_numpy(),
    "mcar_60nan": pd.read_csv(os.path.join(root, f"{base}_60nan.csv"))[features].isna().to_numpy(),
}
HGB = dict(sim.HGB)


def one(variant, seed, fold, tr, te, j):
    mask = variants[variant]
    xo = np.where(mask, np.nan, X)
    cm, cs = np.nanmean(xo[tr], 0), np.nanstd(xo[tr], 0)
    cs = np.where(cs > 0, cs, 1.0)
    xs = (X - cm) / cs
    ctx = np.where(mask, np.nan, xs)
    others = [k for k in range(X.shape[1]) if k != j]
    obs_tr, mis_tr, mis_te = tr[~mask[tr, j]], tr[mask[tr, j]], te[mask[te, j]]
    if len(mis_te) == 0 or len(obs_tr) < 30 or np.std(xs[obs_tr, j]) == 0:
        return None
    rng = np.random.default_rng([seed, fold, j])
    y = xs[obs_tr, j]
    folds = np.arange(len(obs_tr)) % 3
    rng.shuffle(folds)
    oof, pm_tr, pm_te = np.zeros(len(obs_tr)), np.zeros(len(mis_tr)), np.zeros(len(mis_te))
    for f in range(3):
        m = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(ctx[obs_tr[folds != f]][:, others], y[folds != f])
        oof[folds == f] = m.predict(ctx[obs_tr[folds == f]][:, others])
        pm_tr += m.predict(ctx[mis_tr][:, others]) / 3
        pm_te += m.predict(ctx[mis_te][:, others]) / 3
    truth = xs[mis_te, j]
    a_true, b_true = sim.probit_fit(xs[tr, j], mask[tr, j])
    s0 = float(np.std(y - oof))
    fills = {"mean": np.zeros(len(mis_te)), "hgb": pm_te, "const": pm_te - (pm_te - truth).mean()}
    bags = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    sup = np.zeros(len(mis_te))
    fm = np.arange(len(mis_tr)) % 3
    rng.shuffle(fm)
    for f in range(bags):
        keep = mis_tr[fm != f] if bags > 1 else mis_tr
        sup += HistGradientBoostingRegressor(random_state=seed, **HGB).fit(ctx[keep][:, others], xs[keep, j]).predict(ctx[mis_te][:, others]) / bags
    fills["sup_m1"] = sup
    fills["oracle_ab"] = sim.shifted(pm_te, sim.selection_fit(y, oof, pm_tr, fixed_ab=(a_true, b_true)))
    par = sim.selection_fit(y, oof, pm_tr)
    fills["est_ab"] = sim.shifted(pm_te, par)
    fills["est_pat"], a_pat = sim.pattern_route(oof, pm_tr, pm_te, s0)
    return {"variant": variant, "seed": seed, "fold": fold, "col": j, "n": len(mis_te), "a_true": a_true,
            "a_hat": float(par[0]), "a_pat": a_pat,
            "sse": {k: float(((v - truth) ** 2).sum()) for k, v in fills.items()},
            "se": {k: float((v - truth).sum()) for k, v in fills.items()}}


tasks = []
for variant in variants:
    for seed in range(1, n_seeds + 1):
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
            tasks += [(variant, seed, fold, tr, te, j) for j in range(X.shape[1])]
res = [r for r in Parallel(n_jobs=10)(delayed(one)(*t) for t in tasks) if r is not None]
json.dump(res, open(os.path.join(here, f"real_{base}.json"), "w"))
df = pd.DataFrame(res)
print(f"## {base}: {X.shape[0]} rows, {X.shape[1]} numerical columns, {n_seeds} seed(s) x 5 folds")
for variant, g in df.groupby("variant"):
    rows = []
    for (seed, fold), h in g.groupby(["seed", "fold"]):
        n = h["n"].sum()
        rm = {k: np.sqrt(sum(d[k] for d in h["sse"]) / n) for k in h["sse"].iloc[0]}
        bi = {k: sum(d[k] for d in h["se"]) / n for k in h["se"].iloc[0]}
        rows.append({**{f"rmse_{k}": v for k, v in rm.items()}, **{f"bias_{k}": v for k, v in bi.items()}})
    t = pd.DataFrame(rows)
    print(f"\n### {variant}: hgb RMSE(z) {t.rmse_hgb.mean():.3f}, impute_score-like hgb/mean {np.mean(t.rmse_hgb / t.rmse_mean):.3f}; "
          f"signed bias mean-fill {t.bias_mean.mean():+.3f}, hgb {t.bias_hgb.mean():+.3f}")
    for k in ("const", "sup_m1", "oracle_ab", "est_ab", "est_pat"):
        rel = t[f"rmse_{k}"] / t.rmse_hgb - 1
        print(f"- {k}: {rel.mean():+.1%} (fold min {rel.min():+.1%}, max {rel.max():+.1%}; better on {int((rel < 0).sum())}/{len(rel)} folds); bias {t[f'bias_{k}'].mean():+.3f}")
    print(f"- a_true: mean {g.a_true.mean():+.3f}; a_hat: mean {g.a_hat.mean():+.3f}, sd {g.a_hat.std():.3f}, at the +-4 bound {np.mean(np.abs(g.a_hat) > 3.99):.0%}; "
          f"a_pat: mean {g.a_pat.mean():+.3f}, sd {g.a_pat.std():.3f}")
