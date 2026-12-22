"""Finding 0: weight D = pi_k * r on the one-token law with sampler rate h. Own quadrature, nsc_toy grid."""
import sys
import numpy as np
from scipy.stats import norm
sys.path.insert(0, sys.argv[1])
import nsc_toy as T

XJ, XK, GRID = T.XJ, T.XK, T.GRID
def laws(rho, slope, rate=0.6):
    g = T.density(rho)
    a = norm.ppf(rate) * np.sqrt(1 + slope**2)
    pi_j = norm.cdf(a + slope * XK); pi_k = norm.cdf(a + slope * XJ)
    r = ((g * pi_j).sum(1) / (g * (1 - pi_j)).sum(1))[:, None]
    return g, pi_j, pi_k, r
for rho, slope in ((0.6, 2.0), (0.6, 1.0), (0.3, 0.5), (0.9, 2.0)):
    g, pi_j, pi_k, r = laws(rho, slope)
    asked = T.mean_j(g * pi_j * pi_k)
    ref = T.case(rho, slope)
    print(f"rho {rho} slope {slope}: asked {asked:+.4f} (toy {ref['asked']:+.4f}); toy one token {ref['one token']:+.4f}; two tokens*r {T.mean_j(g*(1-pi_j)*pi_k*r):+.4f}")
    for h in (1.0, 0.75, 0.45, 0.15):
        one = g * (1 - pi_j) * (pi_k + h * (1 - pi_k))
        d = T.mean_j(one * pi_k * r)
        fix = T.mean_j(one * r * pi_k / (pi_k + h * (1 - pi_k)))
        print(f"    h {h:4.2f}: unweighted {T.mean_j(one):+.4f} | D as written {d:+.4f} (err {d-asked:+.4f}) | corrected {fix:+.4f} (err {fix-asked:+.1e})")
# density ratio target / D-weighted law at a few x_j, slope 2, h .45
g, pi_j, pi_k, r = laws(0.6, 2.0)
h = 0.45
t = (g * pi_j * pi_k).sum(1); t /= t.sum()
dl = (g * (1 - pi_j) * (pi_k + h * (1 - pi_k)) * pi_k * r).sum(1); dl /= dl.sum()
i0 = int(np.argmin(np.abs(GRID)))
for v in (-1, 0, 1, 2):
    i = int(np.argmin(np.abs(GRID - v)))
    pk = norm.cdf(norm.ppf(0.6) * np.sqrt(5) + 2 * GRID)
    print(f"x_j={v:+d}: target/Dlaw (norm at 0) {t[i]/dl[i]/(t[i0]/dl[i0]):.3f} ; 1/(pi_k+h(1-pi_k)) norm {(pk[i0]+h*(1-pk[i0]))/(pk[i]+h*(1-pk[i])):.3f}")
# posterior mean of the row rate given the visible pattern, p ~ U(.15,.75)
x, w = np.polynomial.legendre.leggauss(64); p = 0.45 + 0.30 * x; w = w / 2
for a_, b_ in ((0, 2), (0, 4), (0, 5), (0, 9), (2, 0), (0, 0)):
    print(f"E[p | {a_} hidden, {b_} visible, partner hidden] = {(w*p**(a_+1)*(1-p)**b_).sum()/(w*p**a_*(1-p)**b_).sum():.3f}")
