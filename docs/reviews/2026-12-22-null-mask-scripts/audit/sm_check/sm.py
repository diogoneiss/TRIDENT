"""TRIDENT-SM's selection likelihood, in its smallest form, to test three claims:
(1) under MCAR a_j -> 0 with the L2 penalty; (2) it recovers the tilt under self-masking;
(3) what w_j = 0 does under MAR.  Model per column: X | c ~ N(alpha + beta*c, s^2) (complete data),
P(M=1 | x) = sigmoid(a*x + b); observed cell: -log N - log(1 - pi(x)); gap: -log GH-integral.
Loss is the per-cell mean plus lam * a^2.  Fill for a gap: E[X | c, M=1] by the same quadrature.
Baseline ("B2 analogue"): OLS of x on c over observed cells.  Not B2; a linear-Gaussian toy.
"""
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit

T, W = np.polynomial.hermite.hermgauss(15)
N = 4000
RHO = 0.6
LAMS = (0.0, 0.1, 0.5)


def standardise(x):
    return (x - x.mean()) / x.std()


def residual(kind, rng):
    if kind == "gauss":
        return rng.standard_normal(N)
    if kind == "lognormal":
        return standardise(np.exp(rng.standard_normal(N)))
    raise ValueError(kind)


def table(kind, mech, rng):
    c = rng.standard_normal(N)
    x = standardise(RHO * c + np.sqrt(1 - RHO**2) * residual(kind, rng))
    if mech == "mcar":
        score = np.zeros(N)
    elif mech.startswith("self"):
        score = float(mech[4:]) * x
    elif mech.startswith("mar"):
        score = float(mech[3:]) * c
    # intercept calibrated to 60% missing
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expit(score + mid).mean() < 0.6 else (lo, mid)
    m = rng.random(N) < expit(score + lo)
    return c, x, m


def nodes(mu, s):
    return mu[:, None] + np.sqrt(2) * s * T[None, :]


def loss(theta, c, x, m, lam):
    alpha, beta, log_s, a, b = theta
    s = np.exp(log_s)
    mu = alpha + beta * c
    obs = ~m
    nll = 0.5 * np.log(2 * np.pi) + log_s + (x[obs] - mu[obs]) ** 2 / (2 * s * s)
    l_obs = nll - log_expit(-(a * x[obs] + b))
    p_mis = (W[None, :] * expit(a * nodes(mu[m], s) + b)).sum(1) / np.sqrt(np.pi)
    l_mis = -np.log(np.clip(p_mis, 1e-300, None))
    return (l_obs.sum() + l_mis.sum()) / N + lam * a * a


def fit(c, x, m, lam):
    obs = ~m
    beta0, alpha0 = np.polyfit(c[obs], x[obs], 1)
    s0 = np.std(x[obs] - alpha0 - beta0 * c[obs])
    b0 = np.log(m.mean() / (1 - m.mean()))
    best = None
    for a0 in (0.0, 0.5, -0.5):
        res = minimize(loss, [alpha0, beta0, np.log(s0), a0, b0], args=(c, x, m, lam), method="L-BFGS-B",
                       bounds=[(None, None), (None, None), (-3, 2), (-6, 6), (-12, 12)])
        if best is None or res.fun < best.fun:
            best = res
    return best.x, (alpha0, beta0)


def fill(theta, c):
    alpha, beta, log_s, a, b = theta
    xq = nodes(alpha + beta * c, np.exp(log_s))
    w = W[None, :] * expit(a * xq + b)
    return (w * xq).sum(1) / w.sum(1)


def run(kind, mech, reps, seed):
    out = {lam: [] for lam in LAMS}
    for r in range(reps):
        rng = np.random.default_rng(seed + r)
        c, x, m = table(kind, mech, rng)
        for lam in LAMS:
            theta, (alpha0, beta0) = fit(c, x, m, lam)
            base = alpha0 + beta0 * c[m]
            sm = fill(theta, c[m])
            rmse = lambda f: np.sqrt(np.mean((f - x[m]) ** 2))
            out[lam].append((theta[3], 100 * (rmse(sm) / rmse(base) - 1), np.mean(base - x[m]), np.mean(sm - x[m])))
    return out


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    print(f"n={N}, 60% missing, context R2={RHO**2:.2f}, {reps} replicates; median [min, max]")
    print("residual  mechanism  lam   a_hat                      RMSE change vs OLS-on-observed (%)   signed bias base -> SM")
    for kind in ("gauss", "lognormal"):
        for mech in ("mcar", "self0.65", "self2.0", "mar1.5"):
            res = run(kind, mech, reps, 100)
            for lam in LAMS:
                v = np.array(res[lam])
                q = lambda k: f"{np.median(v[:, k]):+.2f} [{v[:, k].min():+.2f}, {v[:, k].max():+.2f}]"
                print(f"{kind:9s} {mech:9s} {lam:<4}  {q(0):26s} {q(1):36s} {np.median(v[:, 2]):+.2f} -> {np.median(v[:, 3]):+.2f}")
