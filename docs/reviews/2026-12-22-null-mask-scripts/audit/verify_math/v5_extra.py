import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
rng = np.random.default_rng(3)
print("=== A1 rerun: driver visible, odds-weighted vs unweighted binned minimiser, by bin count (central 98% of bins)")
N = 4_000_000
x1 = rng.standard_normal(N); x2 = 0.6 * x1 + 0.8 * rng.standard_normal(N)
a = brentq(lambda a: expit(a + 1.5 * x1[:300000]).mean() - .6, -20, 20); pi = expit(a + 1.5 * x1); obs = rng.random(N) >= pi
odds = pi / (1 - pi)
for nb in (50, 200, 1000):
    b = np.searchsorted(np.quantile(x1, np.linspace(0, 1, nb + 1)[1:-1]), x1)[obs]
    u = np.bincount(b, weights=x2[obs], minlength=nb) / np.bincount(b, minlength=nb)
    w = np.bincount(b, weights=odds[obs] * x2[obs], minlength=nb) / np.bincount(b, weights=odds[obs], minlength=nb)
    k = slice(int(.01 * nb), int(.99 * nb)); cnt = np.bincount(b, minlength=nb)
    print(f"  {nb} bins: max |diff| central {np.abs(u - w)[k].max():.4f}, count-weighted mean |diff| {np.sum(cnt * np.abs(u - w)) / cnt.sum():.4f}")
print("=== free design, abandon rule 3 (pattern arm): close the split unless >=2% better on BOTH probit2p0 variants, or if >1% worse on EITHER MCAR twin; 2 seeds averaged (assumed sds)")
R = 400000
for sd, sdk in [(1.0, 5.0), (1.5, 5.0), (2.0, 5.0), (1.5, 1.5)]:
    for lab, eff in [("true effect 0", 0.0), ("true gain 2% on probit2p0", -2.0), ("true gain 4% on probit2p0", -4.0)]:
        # variants: kc2_60 (ctl), spam_60 (ctl), kc2_p2, spam_p2 ; mean of 2 seeds
        sds = np.array([sdk, sd, sdk, sd]) / np.sqrt(2); e = np.array([0, 0, eff, eff])
        d = e + sds * rng.standard_normal((R, 4))
        closed_ctl = (d[:, :2] > 1).any(1); closed_gain = ~((d[:, 2:] <= -2).all(1))
        print(f"  sd {sd}% kc2 {sdk}% {lab:28s}: closed by MCAR clause {closed_ctl.mean():.3f} | closed by gain clause {closed_gain.mean():.3f} | split closed {(closed_ctl | closed_gain).mean():.3f}")
print("=== LR gate design effect, closed form: var ratio of a two-group mean contrast with weights w on group 0")
for n1, n0, w in [(1800, 300, 5.0), (1800, 300, 6.25)]:
    # weighted pseudo-LL treats group 0 as n0*w obs; true variance of contrast ~ 1/n0 + 1/n1; naive ~ 1/(w n0) + 1/n1
    de = (1 / n0 + 1 / n1) / (1 / (w * n0) + 1 / n1)
    from scipy.stats import chi2
    print(f"  n1={n1} n0={n0} w={w}: design effect {de:.2f} -> P(LR>10.83) under H0 = {chi2.sf(10.83 / de, 1):.3f}; '2n' form (x n_cells/sum w = {(n0+n1)/(n1+w*n0):.2f}) -> {chi2.sf(10.83 / (de * (n0+n1)/(n1+w*n0)), 1):.3f}")
