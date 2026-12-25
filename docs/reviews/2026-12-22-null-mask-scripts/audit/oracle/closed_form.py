"""Item 2: closed form (probit) and numerical (logistic, repo's fixed-count curve) selection gaps.

X | ctx ~ N(mu, sigma^2); M = 1 (missing) w.p. pi(x).  Marginal X standardised: mu ~ N(0, R2), sigma^2 = 1 - R2.
Reports: E[X|ctx,M=1] - E[X|ctx,M=0] pooled over the missing cells, and the relative RMSE ceiling
1 - sqrt(E[V1] / E[V1 + gap^2]) for an imputer that returns E[X|ctx,M=0] versus one that returns E[X|ctx,M=1].
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(120)
GH_W = GH_W / GH_W.sum()


def probit_closed(a, b, mu, sigma):
    s = np.sqrt(1 + a * a * sigma * sigma)
    rho = a * sigma / s
    t = (a * mu + b) / s
    q = norm.cdf(t)
    l1 = norm.pdf(t) / q
    l0 = norm.pdf(t) / (1 - q)
    e1 = mu + sigma * rho * l1
    e0 = mu - sigma * rho * l0
    v1 = sigma**2 * (1 - rho**2 * (t * l1 + l1**2))
    v0 = sigma**2 * (1 - rho**2 * (l0**2 - t * l0))
    return q, e1, e0, v1, v0


def numeric(pi, mu, sigma):
    x = mu + sigma * GH_X
    p = pi(x)
    q = np.sum(GH_W * p)
    e1 = np.sum(GH_W * p * x) / q
    e0 = np.sum(GH_W * (1 - p) * x) / (1 - q)
    v1 = np.sum(GH_W * p * (x - e1) ** 2) / q
    v0 = np.sum(GH_W * (1 - p) * (x - e0) ** 2) / (1 - q)
    return q, e1, e0, v1, v0


def pooled(pi, r2):
    """Pool over mu ~ N(0, r2), weighting each context by its missing probability."""
    sigma = np.sqrt(1 - r2)
    mus = np.sqrt(r2) * GH_X if r2 > 0 else np.array([0.0])
    ws = GH_W if r2 > 0 else np.array([1.0])
    rows = np.array([numeric(pi, m, sigma) for m in mus])
    q, e1, e0, v1, v0 = rows.T
    wm = ws * q
    wm = wm / wm.sum()
    gap = e1 - e0
    mean_gap = np.sum(wm * gap)
    ceiling = 1 - np.sqrt(np.sum(wm * v1) / np.sum(wm * (v1 + gap**2)))
    # how much of the gap^2 a single constant per column would remove
    const = 1 - np.sqrt(np.sum(wm * (v1 + (gap - mean_gap) ** 2)) / np.sum(wm * (v1 + gap**2)))
    sd0 = np.sqrt(np.sum(ws * (1 - q) * v0) / np.sum(ws * (1 - q)))
    return np.sum(ws * q), mean_gap, ceiling, const, sd0


def solve_b(make_pi, rate):
    return brentq(lambda b: pooled(make_pi(b), 0.0)[0] - rate, -30, 30)


def main():
    # 0. Monte-Carlo check of the closed form
    rng = np.random.default_rng(0)
    a, b, mu, sigma = 0.5, 0.3, 0.4, 0.8
    x = mu + sigma * rng.standard_normal(4_000_000)
    m = rng.random(x.size) < norm.cdf(a * x + b)
    q, e1, e0, v1, v0 = probit_closed(a, b, mu, sigma)
    print("MC check  closed:", np.round([q, e1, e0, v1, v0], 4))
    print("MC check  sample:", np.round([m.mean(), x[m].mean(), x[~m].mean(), x[m].var(), x[~m].var()], 4))
    qn = numeric(lambda v: norm.cdf(a * v + b), mu, sigma)
    print("MC check quadrat:", np.round(qn, 4))

    print("\n## A. True probit  P(M=1|x) = Phi(a*z + b), b set so the marginal rate holds")
    print("| a | rate | R2 | mean gap E1-E0 (sd units) | gap / resid sd0 | RMSE ceiling | of which a per-column constant gets |")
    print("|---|---|---|---|---|---|---|")
    for a in (0.25, 0.5, 1.0, 2.0):
        for rate in (0.2, 0.6, 0.8):
            b = solve_b(lambda b_, a=a: (lambda v: norm.cdf(a * v + b_)), rate)
            for r2 in (0.0, 0.3, 0.6, 0.9):
                q, g, c, k, sd0 = pooled(lambda v: norm.cdf(a * v + b), r2)
                print(f"| {a} | {rate} | {r2} | {g:+.3f} | {g / sd0:.3f} | {c:.1%} | {k:.1%} |")

    print("\n## B. Logistic  P(M=1|x) = sigmoid(a*z + b)")
    print("| a | rate | R2 | mean gap | RMSE ceiling | constant gets |")
    print("|---|---|---|---|---|---|")
    for a in (0.85, 1.5, 3.0):
        for rate in (0.2, 0.6, 0.8):
            b = solve_b(lambda b_, a=a: (lambda v: 1 / (1 + np.exp(-(a * v + b_)))), rate)
            for r2 in (0.0, 0.3, 0.6, 0.9):
                q, g, c, k, sd0 = pooled(lambda v: 1 / (1 + np.exp(-(a * v + b))), r2)
                print(f"| {a} | {rate} | {r2} | {g:+.3f} | {c:.1%} | {k:.1%} |")

    print("\n## C. The repo's generator: fixed count, weights Phi(slope*z); inclusion ~ 1 - exp(-tau * Phi(slope*z))")
    # validate the inclusion approximation against the literal sampler
    n = 2000
    z = np.random.default_rng(1).standard_normal(n)
    z = (z - z.mean()) / z.std()
    for slope, rate in ((0.5, 0.2), (0.5, 0.6), (0.5, 0.8), (2.0, 0.6)):
        w = norm.cdf(slope * z)
        count = int(round(n * rate))
        hits = np.zeros(n)
        reps = 1500
        g = np.random.default_rng(2)
        for _ in range(reps):
            hits[g.choice(n, size=count, replace=False, p=w / w.sum())] += 1
        emp = hits / reps
        tau = brentq(lambda t: np.mean(1 - np.exp(-t * w)) - rate, 1e-6, 1e4)
        approx = 1 - np.exp(-tau * w)
        # effective probit by least squares on the probit scale
        ok = (emp > 0.005) & (emp < 0.995)
        A = np.column_stack([z[ok], np.ones(ok.sum())])
        ae, be = np.linalg.lstsq(A, norm.ppf(emp[ok]), rcond=None)[0]
        print(f"slope {slope} rate {rate}: tau {tau:.3f}; max |empirical - approx| {np.abs(emp - approx).max():.3f} "
              f"(MC se ~{np.sqrt(0.25 / reps):.3f}); inclusion at z=-2/0/+2: "
              f"{1 - np.exp(-tau * norm.cdf(-2 * slope)):.3f}/{1 - np.exp(-tau * 0.5):.3f}/{1 - np.exp(-tau * norm.cdf(2 * slope)):.3f}; "
              f"effective probit a {ae:.3f} b {be:.3f} (nominal a {slope}, b 0)")

    print("\n| slope | rate | R2 | mean gap | gap / resid sd0 | RMSE ceiling | constant gets |")
    print("|---|---|---|---|---|---|---|")
    for slope in (0.25, 0.5, 1.0, 2.0):
        for rate in (0.2, 0.4, 0.6, 0.8):
            tau = brentq(lambda t: pooled(lambda v: -np.expm1(-t * norm.cdf(slope * v)), 0.0)[0] - rate, 1e-6, 1e4)
            for r2 in (0.0, 0.3, 0.6, 0.9):
                q, g, c, k, sd0 = pooled(lambda v: -np.expm1(-tau * norm.cdf(slope * v)), r2)
                print(f"| {slope} | {rate} | {r2} | {g:+.3f} | {g / sd0:.3f} | {c:.1%} | {k:.1%} |")


if __name__ == "__main__":
    main()
