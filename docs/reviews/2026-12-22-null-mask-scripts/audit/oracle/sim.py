"""Oracle ceiling for mechanism-aware correction (items 3 and 4). CPU only, synthetic Gaussian tables.

Mechanisms are the repo's, literally (datasets/generate_mnar.py, generate_mar_family.py): every column loses exactly
round(n*pct) cells by weighted sampling without replacement.
  mcar   : uniform weights
  probit : weights Phi(slope * z_j), z standardised on the complete table (self-masking)
  marf   : round(0.3*d) driver columns never masked; weights sigmoid(1.5 * score_j), score a random combination of drivers
  cross  : weights Phi(slope * z_p(j)), p(j) another column that is itself masked the same way (cross-column MNAR)

Fills compared on the truly missing cells of the 20% test rows (scaled by the train fold's observed mean/sd):
  mean      : observed train mean
  hgb       : B2 analogue. NaN-aware HistGradientBoosting trained on rows where the target is observed (3-fold bag)
  naive     : hgb + closed-form gap, treating hgb's prediction and out-of-fold residual sd as (mu, sigma), true (a, b)
  oracle_ab : selection-model fit with (a, b) fixed at the probit fit of the mask on the TRUE values; (c0, c1, sigma) free
  est_ab    : the same with (a, b) estimated from observed data alone (full selection likelihood)
  const     : hgb + the per-column constant that truth says is best (mean error on the scored cells): a ceiling for shifts
  lim_sel   : population limit of the MAR-trained regressor, E[x_j | x_obs, M_-j, M_j=0], true covariance (SNIS)
  bayes     : E[x_j | x_obs, M], true covariance and true inclusion curve (SNIS): the ceiling for anything
  mar_ideal : E[x_j | x_obs], true covariance, mask ignored
Item 4 (single fits, same hyper-parameters):
  blind     : hgb on mean-filled context, no indicators
  nanaware  : hgb on NaN context (sees M_-j)
  pihat_in  : nanaware + pi_hat(X_-j, M_-j) as an extra input (cross-fitted classifier)
  ipw_hat   : nanaware with sample weights 1/(1-pi_hat), clipped at 10, stabilised
  ipw_true  : nanaware with sample weights 1/(1-pi_true), the true per-cell inclusion probability (uses the hidden law)
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import brentq, minimize
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

N, D, K_SNIS = 3000, 10, 1200
HGB = dict(max_iter=120, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=1.0,
           early_stopping=False)
SKEW_S = 0.6


def make_cov(rng):
    h = rng.permutation(np.linspace(0.15, 0.9, D))  # communalities
    load = rng.standard_normal((D, 3))
    load = load / np.linalg.norm(load, axis=1, keepdims=True) * np.sqrt(h)[:, None]
    cov = load @ load.T + np.diag(1 - h)
    r2 = 1 - 1 / (np.diag(np.linalg.inv(cov)))
    return cov, r2


def transform(g, skew):
    """Latent Gaussian -> table values; odd columns lognormal when skew (exactly standardised)."""
    x = g.copy()
    if skew:
        s = SKEW_S
        m, v = np.exp(s * s / 2), (np.exp(s * s) - 1) * np.exp(s * s)
        x[..., 1::2] = (np.exp(s * g[..., 1::2]) - m) / np.sqrt(v)
    return x


def inverse(x, skew):
    g = x.copy()
    if skew:
        s = SKEW_S
        m, v = np.exp(s * s / 2), (np.exp(s * s) - 1) * np.exp(s * s)
        g[..., 1::2] = np.log(np.maximum(x[..., 1::2] * np.sqrt(v) + m, 1e-300)) / s
    return g


def standardise(v):
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def draw_masks(x, mech, pct, slope, rng):
    """Returns mask (True = missing) and, per column, (weights array, tau) so that inclusion ~ 1-exp(-tau*w)."""
    n, d = x.shape
    count = int(round(n * pct))
    mask = np.zeros((n, d), dtype=bool)
    info = {"mech": mech, "slope": slope, "pct": pct, "cm": x.mean(0), "cs": x.std(0)}
    z = (x - info["cm"]) / info["cs"]
    weights = np.ones((n, d))
    cols = list(range(d))
    if mech == "marf":
        nd = max(1, round(0.3 * d))
        drivers = sorted(rng.choice(d, size=nd, replace=False).tolist())
        info["drivers"] = drivers
        cols = [j for j in range(d) if j not in drivers]
        for j in cols:
            score = standardise(z[:, drivers] @ rng.standard_normal(nd))
            weights[:, j] = 1 / (1 + np.exp(-1.5 * score))
    elif mech == "probit":
        weights = norm.cdf(slope * z)
    elif mech == "cross":
        perm = rng.permutation(d)
        partner = np.empty(d, dtype=int)
        partner[perm] = np.roll(perm, 1)
        info["partner"] = partner
        weights = norm.cdf(slope * z[:, partner])
    taus = np.zeros(d)
    for j in cols:
        w = weights[:, j]
        hidden = rng.choice(n, size=count, replace=False, p=w / w.sum())
        mask[hidden, j] = True
        taus[j] = brentq(lambda t: np.mean(-np.expm1(-t * w)) - pct, 1e-9, 1e6)
    info["taus"], info["cols"] = taus, cols
    pi_true = -np.expm1(-taus[None, :] * weights)
    pi_true[:, [j for j in range(d) if j not in cols]] = 0.0
    return mask, info, pi_true


def mask_loglik_samples(xs, mrow, info):
    """log P(mask row | sampled complete rows xs (K, d)) under the inclusion curve; columns never masked skipped."""
    mech = info["mech"]
    if mech in ("mcar", "marf"):
        return np.zeros(xs.shape[0]), None
    z = (xs - info["cm"]) / info["cs"]
    arg = z if mech == "probit" else z[:, info["partner"]]
    pi = np.clip(-np.expm1(-info["taus"][None, :] * norm.cdf(info["slope"] * arg)), 1e-12, 1 - 1e-12)
    ll = np.where(mrow[None, :], np.log(pi), np.log1p(-pi)).sum(1)
    return ll, pi


def snis_fills(x, mask, test_rows, cov, info, skew, rng):
    """bayes, lim_sel, mar_ideal for every missing cell of the test rows, in table units."""
    d = x.shape[1]
    g_all = inverse(x, skew)
    out = {k: np.full(x.shape, np.nan) for k in ("bayes", "lim_sel", "mar_ideal")}
    for i in test_rows:
        m = mask[i]
        if not m.any():
            continue
        o = ~m
        if o.any():
            soo = cov[np.ix_(o, o)]
            smo = cov[np.ix_(m, o)]
            sol = np.linalg.solve(soo, smo.T).T
            mu_c = sol @ g_all[i, o]
            cov_c = cov[np.ix_(m, m)] - sol @ smo.T
        else:
            mu_c, cov_c = np.zeros(m.sum()), cov
        chol = np.linalg.cholesky(cov_c + 1e-10 * np.eye(m.sum()))
        gs = np.tile(g_all[i], (K_SNIS, 1))
        gs[:, m] = mu_c + rng.standard_normal((K_SNIS, m.sum())) * 1.0 @ chol.T
        xs = transform(gs, skew)
        xs[:, o] = x[i, o]
        ll, pi = mask_loglik_samples(xs, m, info)
        w = np.exp(ll - ll.max())
        w /= w.sum()
        out["mar_ideal"][i, m] = xs[:, m].mean(0)
        out["bayes"][i, m] = w @ xs[:, m]
        if pi is None:
            out["lim_sel"][i, m] = out["bayes"][i, m]
        else:
            # flip the factor that carries column j's own indicator: for probit it is pi[:, j]; for cross it is the
            # factor of column j (whose argument is the partner's value)
            for j in np.flatnonzero(m):
                wj = w * (1 - pi[:, j]) / pi[:, j]
                wj /= wj.sum()
                out["lim_sel"][i, j] = wj @ xs[:, j]
    return out


def probit_fit(xv, mv):
    """Probit of the mask on a value: returns (a, b)."""
    def nll(p):
        eta = p[0] * xv + p[1]
        return -(norm.logcdf(eta[mv]).sum() + norm.logcdf(-eta[~mv]).sum())
    r = minimize(nll, x0=[0.0, norm.ppf(np.clip(mv.mean(), 1e-3, 1 - 1e-3))], method="BFGS")
    return float(r.x[0]), float(r.x[1])


def selection_fit(x_obs, m_obs, m_mis, fixed_ab=None):
    """Heckman-type likelihood: x ~ N(c0 + c1*m, sigma^2), P(missing | x) = Phi(a*x + b).
    Observed rows contribute N(x) * (1 - Phi(a*x+b)); missing rows Phi((a*mu + b)/sqrt(1 + a^2 sigma^2))."""
    s0 = float(np.std(x_obs - m_obs)) + 1e-6
    q = len(m_mis) / (len(m_mis) + len(m_obs))

    def unpack(p):
        if fixed_ab is None:
            a, b, c0, c1, ls = p
        else:
            (a, b), (c0, c1, ls) = fixed_ab, p
        return a, b, c0, c1, np.exp(ls)

    def nll(p):
        a, b, c0, c1, sg = unpack(p)
        mu_o, mu_m = c0 + c1 * m_obs, c0 + c1 * m_mis
        lo = norm.logpdf(x_obs, mu_o, sg) + norm.logcdf(-(a * x_obs + b))
        lm = norm.logcdf((a * mu_m + b) / np.sqrt(1 + a * a * sg * sg))
        return -(lo.sum() + lm.sum())

    best = None
    starts = [0.0, 0.5, -0.5] if fixed_ab is None else [None]
    for a0 in starts:
        x0 = [0.0, 1.0, np.log(s0)] if fixed_ab is not None else [a0, norm.ppf(np.clip(q, 1e-3, 1 - 1e-3)), 0.0, 1.0, np.log(s0)]
        bounds = [(-3, 3), (-3, 3), (np.log(s0) - 2, np.log(s0) + 2)] if fixed_ab is not None else \
            [(-4, 4), (-8, 8), (-3, 3), (-3, 3), (np.log(s0) - 2, np.log(s0) + 2)]
        r = minimize(nll, x0=x0, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return unpack(best.x)


def shifted(m, params):
    a, b, c0, c1, sg = params
    mu = c0 + c1 * m
    s = np.sqrt(1 + a * a * sg * sg)
    t = (a * mu + b) / s
    lam = np.exp(norm.logpdf(t) - norm.logcdf(t))
    return mu + sg * (a * sg / s) * lam


def pattern_route(oof, p_mis_tr, p_mis_te, s0):
    """Uses only how the mask tracks the prediction: probit of M on the prediction gives alpha = a/s, beta = b/s;
    no residual-shape term. fill = m0 + sigma*rho*phi(t)/(q(1-q)), rho = alpha*sigma, t = alpha*mu + beta."""
    alpha, beta = probit_fit(np.concatenate([oof, p_mis_tr]),
                             np.concatenate([np.zeros(len(oof), bool), np.ones(len(p_mis_tr), bool)]))
    rho = float(np.clip(alpha * s0, -0.95, 0.95))
    mu = p_mis_te.copy()
    for _ in range(5):
        t = alpha * mu + beta
        mu = p_mis_te + s0 * rho * np.exp(norm.logpdf(t) - norm.logcdf(-t))
    t = alpha * mu + beta
    fill = mu + s0 * rho * np.exp(norm.logpdf(t) - norm.logcdf(t))
    return fill, float(alpha / np.sqrt(max(1 - (alpha * s0) ** 2, 0.05)))


def run_config(mech, pct, slope, seed, skew, item4):
    rng = np.random.default_rng([seed, int(pct * 100), int(slope * 100), {"mcar": 0, "probit": 1, "marf": 2, "cross": 3}[mech], int(skew)])
    cov, r2 = make_cov(np.random.default_rng([seed, 99]))
    g = rng.multivariate_normal(np.zeros(D), cov, size=N)
    x = transform(g, skew)
    mask, info, pi_true = draw_masks(x, mech, pct, slope, rng)
    test = np.zeros(N, dtype=bool)
    test[rng.choice(N, size=N // 5, replace=False)] = True
    train = ~test
    # the fold scaler: observed train cells
    xo = np.where(mask, np.nan, x)
    cm, cs = np.nanmean(xo[train], 0), np.nanstd(xo[train], 0)
    xs_true = (x - cm) / cs
    ctx = np.where(mask, np.nan, xs_true)
    ctx_fill = np.where(mask, 0.0, xs_true)
    sn = snis_fills(x, mask, np.flatnonzero(test), cov, info, skew, rng)
    sn = {k: (v - cm) / cs for k, v in sn.items()}

    fills = {k: np.full((N, D), np.nan) for k in
             ("mean", "hgb", "naive", "oracle_ab", "est_ab", "est_pat", "const", "blind", "nanaware", "pihat_in", "ipw_hat", "ipw_true")}
    cols_out = []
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
        oof = np.zeros(len(obs_tr))
        p_mis_tr, p_mis_te = np.zeros(len(mis_tr)), np.zeros(len(mis_te))
        for f in range(3):
            model = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(ctx[obs_tr[folds != f]][:, others], y[folds != f])
            oof[folds == f] = model.predict(ctx[obs_tr[folds == f]][:, others])
            p_mis_tr += model.predict(ctx[mis_tr][:, others]) / 3
            p_mis_te += model.predict(ctx[mis_te][:, others]) / 3
        truth = xs_true[mis_te, j]
        fills["mean"][mis_te, j] = 0.0
        fills["hgb"][mis_te, j] = p_mis_te
        fills["const"][mis_te, j] = p_mis_te - (p_mis_te - truth).mean()
        # oracle (a, b): probit of the mask on the true scaled values, train rows
        a_true, b_true = probit_fit(xs_true[train, j], mask[train, j])
        s0 = float(np.std(y - oof))
        s = np.sqrt(1 + a_true**2 * s0**2)
        t = (a_true * p_mis_te + b_true) / s
        qq = norm.cdf(t)
        fills["naive"][mis_te, j] = p_mis_te + s0 * (a_true * s0 / s) * norm.pdf(t) / (qq * (1 - qq))
        par_o = selection_fit(y, oof, p_mis_tr, fixed_ab=(a_true, b_true))
        fills["oracle_ab"][mis_te, j] = shifted(p_mis_te, par_o)
        par_e = selection_fit(y, oof, p_mis_tr)
        fills["est_ab"][mis_te, j] = shifted(p_mis_te, par_e)
        fills["est_pat"][mis_te, j], a_pat = pattern_route(oof, p_mis_tr, p_mis_te, s0)
        resid = y - oof
        rec = {"col": j, "r2_full": float(r2[j]), "a_true": a_true, "b_true": b_true, "a_hat": float(par_e[0]),
               "b_hat": float(par_e[1]), "a_pat": a_pat, "resid_skew": float(np.mean(((resid - resid.mean()) / resid.std()) ** 3)),
               "hgb_bias": float((p_mis_te - truth).mean()), "hgb_mse": float(((p_mis_te - truth) ** 2).mean()),
               "mean_bias": float((0.0 - truth).mean()), "n": int(len(mis_te))}
        if item4:
            tr = np.flatnonzero(train)
            te = np.flatnonzero(test)
            mj = mask[:, j].astype(int)
            cf = np.arange(len(tr)) % 3
            rng.shuffle(cf)
            pih = np.zeros(N)
            for f in range(3):
                clf = HistGradientBoostingClassifier(random_state=seed, **HGB).fit(ctx[tr[cf != f]][:, others], mj[tr[cf != f]])
                pih[tr[cf == f]] = clf.predict_proba(ctx[tr[cf == f]][:, others])[:, 1]
                pih[te] += clf.predict_proba(ctx[te][:, others])[:, 1] / 3
            pih = np.clip(pih, 1e-3, 1 - 1e-3)
            rec["pihat_auc_like"] = float(np.corrcoef(pih[tr], mj[tr])[0, 1])
            base = HistGradientBoostingRegressor(random_state=seed, **HGB)
            fills["blind"][mis_te, j] = base.fit(ctx_fill[obs_tr][:, others], y).predict(ctx_fill[mis_te][:, others])
            fills["nanaware"][mis_te, j] = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(ctx[obs_tr][:, others], y).predict(ctx[mis_te][:, others])
            aug = np.column_stack([ctx[:, others], pih])
            fills["pihat_in"][mis_te, j] = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(aug[obs_tr], y).predict(aug[mis_te])
            w_hat = np.minimum(1 / (1 - pih[obs_tr]), 10.0)
            w_hat = w_hat / w_hat.mean()
            fills["ipw_hat"][mis_te, j] = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(ctx[obs_tr][:, others], y, sample_weight=w_hat).predict(ctx[mis_te][:, others])
            w_true = 1 / (1 - np.clip(pi_true[obs_tr, j], 0, 0.99))
            w_true = w_true / w_true.mean()
            fills["ipw_true"][mis_te, j] = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(ctx[obs_tr][:, others], y, sample_weight=w_true).predict(ctx[mis_te][:, others])
            rec["ess_hat"] = float(w_hat.sum() ** 2 / (w_hat**2).sum() / len(w_hat))
            rec["ess_true"] = float(w_true.sum() ** 2 / (w_true**2).sum() / len(w_true))
        cols_out.append(rec)

    scored = test[:, None] & mask
    out = {"mech": mech, "pct": pct, "slope": slope, "seed": seed, "skew": skew, "cols": cols_out, "rmse": {}, "bias": {},
           "rmse_tier": {}}
    allf = {**fills, **sn}
    tiers = {"low": r2 < 0.4, "mid": (r2 >= 0.4) & (r2 < 0.7), "high": r2 >= 0.7}
    for name, f in allf.items():
        ok = scored & ~np.isnan(f)
        if not ok.any():
            continue
        err = (f - xs_true)[ok]
        out["rmse"][name] = float(np.sqrt(np.mean(err**2)))
        out["bias"][name] = float(err.mean())
        for tn, tc in tiers.items():
            okt = ok & tc[None, :]
            if okt.any():
                out["rmse_tier"][f"{name}|{tn}"] = float(np.sqrt(np.mean((f - xs_true)[okt] ** 2)))
    return out


def main():
    which = sys.argv[1]
    seeds = [1, 2, 3, 4, 5]
    configs = []
    if which == "main":
        for mech, slope in (("mcar", 0.0), ("probit", 0.5), ("marf", 1.5), ("cross", 0.5)):
            for pct in (0.2, 0.4, 0.6, 0.8):
                configs += [(mech, pct, slope, s, False, False) for s in seeds]
    elif which == "dial":
        for slope in (0.25, 1.0, 2.0):
            configs += [("probit", 0.6, slope, s, False, False) for s in seeds]
        configs += [("cross", 0.6, 2.0, s, False, False) for s in seeds]
    elif which == "skew":
        for mech, slope in (("mcar", 0.0), ("probit", 0.5), ("marf", 1.5)):
            for pct in (0.2, 0.6):
                configs += [(mech, pct, slope, s, True, False) for s in seeds]
    elif which == "item4":
        for mech, slope in (("mcar", 0.0), ("probit", 0.5), ("marf", 1.5), ("cross", 0.5), ("cross", 2.0)):
            for pct in (0.6, 0.8):
                if mech == "cross" and slope == 2.0 and pct == 0.8:
                    continue  # a context column can be all-NaN among observed-target rows; sklearn's binning fails
                configs += [(mech, pct, slope, s, False, True) for s in seeds]
    t0 = time.time()
    res = Parallel(n_jobs=10)(delayed(run_config)(*c) for c in configs)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, f"res_{which}.json"), "w") as fh:
        json.dump(res, fh)
    print(f"{which}: {len(res)} configs in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
