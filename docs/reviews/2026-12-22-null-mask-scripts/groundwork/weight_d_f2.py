"""Finding 2: one pair (j,k) + two never-missing context columns the sampler also hides, row rate p ~ U(.15,.75).
Inference pattern: partner a gap, both context cells visible. Exact enumeration, 17 levels."""
import numpy as np
from scipy.stats import norm

def run(slope=2.0, ctx=0.2, L=17, mcar=False):
    grid = np.linspace(-3.6, 3.6, L)
    S = np.full((4, 4), ctx); S[0, 1] = S[1, 0] = 0.6; np.fill_diagonal(S, 1.0)
    X = np.stack(np.meshgrid(grid, grid, grid, grid, indexing="ij"))  # j,k,c1,c2
    g = np.exp(-0.5 * np.einsum("a...,ab,b...->...", X, np.linalg.inv(S), X)); g /= g.sum()
    s = 0.0 if mcar else slope
    a = norm.ppf(0.6) * np.sqrt(1 + s**2)
    pj, pk = norm.cdf(a + s * X[1]), norm.cdf(a + s * X[0])
    xj = X[0]; sd = np.sqrt((g * xj**2).sum())
    r = (g * pj).sum(1, keepdims=True) / (g * (1 - pj)).sum(1, keepdims=True)  # r(x_j, c1, c2)
    nodes, wq = np.polynomial.legendre.leggauss(48); ps = 0.45 + 0.30 * nodes; wq = wq / 2
    cells = g * pj * pk
    def bias(weight_of_p, nvis=2):
        # training instances: M_j=0, partner unseen, nvis context visible (2 -> predict from (c1,c2); 0 -> scalar)
        num = den = 0; ess_n = ess_d = ess_c = 0
        for p, w in zip(ps, wq):
            patt = (1 - p) ** nvis * p ** (2 - nvis)
            for gap in (1, 0):
                base = g * (1 - pj) * (pk if gap else (1 - pk) * p) * patt * w
                wt = weight_of_p(p, gap)
                ax = (0, 1) if nvis == 2 else (0, 1, 2, 3)
                num = num + (base * wt * xj).sum(ax); den = den + (base * wt).sum(ax)
                ess_n += (base * wt).sum(); ess_d += (base * wt**2).sum(); ess_c += base.sum()
        pred = num / den
        b = ((cells.sum((0, 1)) * pred).sum() if nvis == 2 else pred * cells.sum()) - (cells * xj).sum()
        return b / cells.sum() / sd, ess_n**2 / (ess_d * ess_c)
    hpost = {2: (wq * ps * (1 - ps) ** 2).sum() / (wq * (1 - ps) ** 2).sum(), 0: (wq * ps**3).sum() / (wq * ps**2).sum()}
    forms = {
        "no weight": lambda p, gap, n: 1.0 + 0 * pk,
        "D as written": lambda p, gap, n: pk * r,
        "realised row rate": lambda p, gap, n: r * pk / (pk + p * (1 - pk)),
        "E[p|pattern]": lambda p, gap, n: r * pk / (pk + hpost[n] * (1 - pk)),
        "gap-only": lambda p, gap, n: r * gap + 0 * pk,
        "marginal 0.45": lambda p, gap, n: r * pk / (pk + 0.45 * (1 - pk)),
    }
    print(f"slope {s} ctx {ctx}: target {(cells*xj).sum()/cells.sum()/sd:+.3f}")
    for name, f in forms.items():
        b2, e2 = bias(lambda p, gap: f(p, gap, 2), 2); b0, e0 = bias(lambda p, gap: f(p, gap, 0), 0)
        print(f"    {name:<18} both context visible: bias {b2:+.4f} ESS {e2:.3f} | both hidden: bias {b0:+.4f} ESS {e0:.3f}")
run(2.0, 0.2); run(1.0, 0.2); run(2.0, 0.5); run(mcar=True)
