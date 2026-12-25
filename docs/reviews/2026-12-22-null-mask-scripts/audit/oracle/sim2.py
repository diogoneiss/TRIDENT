"""Second pass (after review): three additions on the same tables and draws as sim.py.
  sup_m1     : HGB trained on the TRAIN rows' missing cells with their truth: a direct estimate of E[x | ctx, M=1]
               (infeasible; a flexible ceiling that is not restricted to location shifts)
  blind_rand : pattern-blind context: each gap refilled with a random draw from the column's observed train values
  est_prop   : selection likelihood whose index carries a context propensity term, a*x + b + d*probit(pi_hat(ctx)):
               the proposal's form (the propensity head absorbs what the context explains of the mask)
"""
from __future__ import annotations

import json
import os
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import sim  # noqa: E402  (sets the thread caps)

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor  # noqa: E402

N, D, HGB = sim.N, sim.D, sim.HGB


def selection_fit_prop(x_obs, m_obs, g_obs, m_mis, g_mis):
    s0 = float(np.std(x_obs - m_obs)) + 1e-6

    def unpack(p):
        a, b, d, c0, c1, ls = p
        return a, b, d, c0, c1, np.exp(ls)

    def nll(p):
        a, b, d, c0, c1, sg = unpack(p)
        mu_o, mu_m = c0 + c1 * m_obs, c0 + c1 * m_mis
        lo = norm.logpdf(x_obs, mu_o, sg) + norm.logcdf(-(a * x_obs + b + d * g_obs))
        lm = norm.logcdf((a * mu_m + b + d * g_mis) / np.sqrt(1 + a * a * sg * sg))
        return -(lo.sum() + lm.sum())

    best = None
    for a0 in (0.0, 0.5, -0.5):
        r = minimize(nll, x0=[a0, 0.0, 1.0, 0.0, 1.0, np.log(s0)], method="L-BFGS-B",
                     bounds=[(-4, 4), (-8, 8), (-5, 5), (-3, 3), (-3, 3), (np.log(s0) - 2, np.log(s0) + 2)])
        if best is None or r.fun < best.fun:
            best = r
    return unpack(best.x)


def shifted_prop(m, g, params):
    a, b, d, c0, c1, sg = params
    mu = c0 + c1 * m
    s = np.sqrt(1 + a * a * sg * sg)
    t = (a * mu + b + d * g) / s
    return mu + sg * (a * sg / s) * np.exp(norm.logpdf(t) - norm.logcdf(t))


def run_config2(mech, pct, slope, seed, skew):
    # identical stream and draws to sim.run_config up to the SNIS call
    rng = np.random.default_rng([seed, int(pct * 100), int(slope * 100), {"mcar": 0, "probit": 1, "marf": 2, "cross": 3}[mech], int(skew)])
    cov, r2 = sim.make_cov(np.random.default_rng([seed, 99]))
    g = rng.multivariate_normal(np.zeros(D), cov, size=N)
    x = sim.transform(g, skew)
    mask, info, pi_true = sim.draw_masks(x, mech, pct, slope, rng)
    test = np.zeros(N, dtype=bool)
    test[rng.choice(N, size=N // 5, replace=False)] = True
    train = ~test
    xo = np.where(mask, np.nan, x)
    cm, cs = np.nanmean(xo[train], 0), np.nanstd(xo[train], 0)
    xs_true = (x - cm) / cs
    ctx = np.where(mask, np.nan, xs_true)
    sn = sim.snis_fills(x, mask, np.flatnonzero(test), cov, info, skew, rng)
    sn = {k: (v - cm) / cs for k, v in sn.items()}
    ctx_rand = ctx.copy()
    for k in range(D):
        pool = xs_true[train & ~mask[:, k], k]
        gaps = np.flatnonzero(mask[:, k])
        ctx_rand[gaps, k] = rng.choice(pool, size=len(gaps))

    names = ("mean", "hgb", "const", "sup_m1", "est_ab", "est_pat", "est_prop", "blind_rand", "nanaware")
    fills = {k: np.full((N, D), np.nan) for k in names}
    cols = []
    for j in info["cols"]:
        others = [k for k in range(D) if k != j]
        obs_tr = np.flatnonzero(train & ~mask[:, j])
        mis_tr = np.flatnonzero(train & mask[:, j])
        mis_te = np.flatnonzero(test & mask[:, j])
        if len(mis_te) == 0 or len(obs_tr) < 30:
            continue
        y = xs_true[obs_tr, j]
        folds = np.arange(len(obs_tr)) % 3
        rng.shuffle(folds)
        oof, p_mis_tr, p_mis_te = np.zeros(len(obs_tr)), np.zeros(len(mis_tr)), np.zeros(len(mis_te))
        for f in range(3):
            model = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(ctx[obs_tr[folds != f]][:, others], y[folds != f])
            oof[folds == f] = model.predict(ctx[obs_tr[folds == f]][:, others])
            p_mis_tr += model.predict(ctx[mis_tr][:, others]) / 3
            p_mis_te += model.predict(ctx[mis_te][:, others]) / 3
        truth = xs_true[mis_te, j]
        s0 = float(np.std(y - oof))
        fills["mean"][mis_te, j] = 0.0
        fills["hgb"][mis_te, j] = p_mis_te
        fills["const"][mis_te, j] = p_mis_te - (p_mis_te - truth).mean()
        fills["sup_m1"][mis_te, j] = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(
            ctx[mis_tr][:, others], xs_true[mis_tr, j]).predict(ctx[mis_te][:, others])
        par_e = sim.selection_fit(y, oof, p_mis_tr)
        fills["est_ab"][mis_te, j] = sim.shifted(p_mis_te, par_e)
        fills["est_pat"][mis_te, j], a_pat = sim.pattern_route(oof, p_mis_tr, p_mis_te, s0)
        # cross-fitted context propensity pi_hat(X_-j, M_-j)
        tr, te = np.flatnonzero(train), np.flatnonzero(test)
        mj = mask[:, j].astype(int)
        cf = np.arange(len(tr)) % 3
        rng.shuffle(cf)
        pih = np.zeros(N)
        for f in range(3):
            clf = HistGradientBoostingClassifier(random_state=seed, **HGB).fit(ctx[tr[cf != f]][:, others], mj[tr[cf != f]])
            pih[tr[cf == f]] = clf.predict_proba(ctx[tr[cf == f]][:, others])[:, 1]
            pih[te] += clf.predict_proba(ctx[te][:, others])[:, 1] / 3
        gl = norm.ppf(np.clip(pih, 0.01, 0.99))
        par_p = selection_fit_prop(y, oof, gl[obs_tr], p_mis_tr, gl[mis_tr])
        fills["est_prop"][mis_te, j] = shifted_prop(p_mis_te, gl[mis_te], par_p)
        fills["blind_rand"][mis_te, j] = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(
            ctx_rand[obs_tr][:, others], y).predict(ctx_rand[mis_te][:, others])
        fills["nanaware"][mis_te, j] = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(
            ctx[obs_tr][:, others], y).predict(ctx[mis_te][:, others])
        a_true, _ = sim.probit_fit(xs_true[train, j], mask[train, j])
        cols.append({"col": j, "a_true": a_true, "a_hat": float(par_e[0]), "a_pat": a_pat, "a_prop": float(par_p[0]),
                     "d_prop": float(par_p[2])})
    scored = test[:, None] & mask
    out = {"mech": mech, "pct": pct, "slope": slope, "seed": seed, "skew": skew, "cols": cols, "rmse": {}, "bias": {}}
    for name, f in {**fills, **sn}.items():
        ok = scored & ~np.isnan(f)
        if ok.any():
            err = (f - xs_true)[ok]
            out["rmse"][name] = float(np.sqrt(np.mean(err**2)))
            out["bias"][name] = float(err.mean())
    return out


def main():
    which = sys.argv[1]
    seeds = [1, 2, 3, 4, 5]
    if which == "gauss":
        base = [("mcar", 0.6, 0.0, False), ("probit", 0.6, 0.5, False), ("marf", 0.6, 1.5, False), ("cross", 0.6, 2.0, False)]
    else:
        base = [("mcar", 0.6, 0.0, True), ("probit", 0.6, 0.5, True), ("marf", 0.6, 1.5, True)]
    cfg = [(m, p, s, seed, k) for (m, p, s, k) in base for seed in seeds]
    t0 = time.time()
    res = Parallel(n_jobs=10)(delayed(run_config2)(*c) for c in cfg)
    json.dump(res, open(os.path.join(here, f"res2_{which}.json"), "w"))
    print(f"{which}: {len(res)} configs in {time.time() - t0:.0f}s")
    from collections import defaultdict
    from scipy import stats
    groups = defaultdict(list)
    for r in res:
        groups[(r["mech"], r["slope"], r["pct"], r["skew"])].append(r)
    meth = ["const", "sup_m1", "est_ab", "est_pat", "est_prop", "lim_sel", "bayes"]
    print("| mech | slope | rate | skew | hgb RMSE | " + " | ".join(meth) + " | nanaware vs blind_rand | bayes vs lim_sel | a_true | a_prop mean (sd) | d_prop mean |")
    print("|---|---|---|---|---|" + "---|" * (len(meth) + 5))

    def cell(v):
        v = np.asarray(v)
        h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        return f"{v.mean():+.1%} [{v.mean() - h:+.1%}, {v.mean() + h:+.1%}]"

    for key in sorted(groups):
        rs = groups[key]
        row = [key[0], f"{key[1]:g}", f"{key[2]:g}", str(key[3]), f"{np.mean([r['rmse']['hgb'] for r in rs]):.3f}"]
        row += [cell([r["rmse"][m] / r["rmse"]["hgb"] - 1 for r in rs]) for m in meth]
        row.append(cell([r["rmse"]["nanaware"] / r["rmse"]["blind_rand"] - 1 for r in rs]))
        row.append(cell([r["rmse"]["bayes"] / r["rmse"]["lim_sel"] - 1 for r in rs]))
        ap = np.array([c["a_prop"] for r in rs for c in r["cols"]])
        row += [f"{np.mean([c['a_true'] for r in rs for c in r['cols']]):+.3f}", f"{ap.mean():+.3f} ({ap.std():.3f})",
                f"{np.mean([c['d_prop'] for r in rs for c in r['cols']]):+.2f}"]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
