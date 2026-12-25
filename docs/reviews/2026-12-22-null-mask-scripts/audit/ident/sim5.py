import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from scipy.stats import norm, skew
rng = np.random.default_rng(1)
n = 4000
gx, gw = np.polynomial.hermite_e.hermegauss(80)
gw = gw / gw.sum()
def fit(xo, nm, b0):
    def nll(p):
        mu, ls, a, b = p; s = np.exp(ls)
        ll = norm.logpdf(xo, mu, s) + np.log(np.clip(1 - expit(a + b * xo), 1e-300, None))
        pm = np.sum(gw * expit(a + b * (mu + s * gx)))
        return -(ll.sum() + nm * np.log(max(pm, 1e-300))) / (len(xo) + nm)
    best = None
    for b in b0:
        r = minimize(nll, [xo.mean(), np.log(xo.std()), logit(0.6), b], method="BFGS")
        if best is None or r.fun < best.fun: best = r
    return best
for label, draw in [("Gaussian", lambda: rng.standard_normal(n)), ("exp(1)-1 (skew 2)", lambda: rng.exponential(1.0, n) - 1.0),
                    ("lognormal(0,.5) std (skew 1.75)", lambda: (lambda v: (v - v.mean()) / v.std())(rng.lognormal(0, 0.5, n))),
                    ("gamma(8) std (skew .7)", lambda: (lambda v: (v - v.mean()) / v.std())(rng.gamma(8.0, 1.0, n)))]:
    bs, sh, gain = [], [], []
    for rep in range(12):
        x = draw(); m = rng.random(n) < 0.6; xo = x[~m]
        r = fit(xo, int(m.sum()), [0.0, -2.0, 2.0])
        r0 = fit(xo, int(m.sum()), [0.0])
        mu, ls, a, b = r.x; s = np.exp(ls); grid = mu + s * gx
        wm = gw * expit(a + b * grid); imp = np.sum(wm * grid) / np.sum(wm)
        bs.append(b); sh.append((imp - xo.mean()) / xo.std()); gain.append((r0.fun - r.fun) * n)
    print(f"   loglik gain over the b=0 start, total nats: median {np.median(gain):.2f} max {np.max(gain):.2f}")
    print(f"{label:34s} b_hat median {np.median(bs):+.2f} [min {np.min(bs):+.2f}, max {np.max(bs):+.2f}] | implied (mean of missing - mean of observed) median {np.median(sh):+.3f} SD (truth 0), range [{np.min(sh):+.3f},{np.max(sh):+.3f}]")
