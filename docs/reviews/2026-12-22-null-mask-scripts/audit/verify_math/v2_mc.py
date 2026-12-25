"""Independent MC checks: (A) minimiser invariance and its boundary, (D2) literal sampler curve, (F) shape-identified selection, (H) go-rule operating characteristics."""
import sys, numpy as np
from scipy.stats import norm
from scipy.special import expit, logit
from scipy.optimize import brentq, minimize
rng = np.random.default_rng(20261222)
which = sys.argv[1:] or ["A", "D2", "F", "H"]

def bins_of(v, nb=50):
    return np.searchsorted(np.quantile(v, np.linspace(0, 1, nb + 1)[1:-1]), v)
def bmean(b, y, w, nb=50):
    return np.bincount(b, weights=w * y, minlength=nb) / np.bincount(b, weights=w, minlength=nb)

if "A" in which:
    N = 3_000_000
    print("=== A1. MAR with driver x1 (logit = a + 1.5 x1, 60%); training mask hides x1 w.p. 0.45; proxy x3 always visible")
    x1 = rng.standard_normal(N); x3 = 0.7 * x1 + np.sqrt(.51) * rng.standard_normal(N); x2 = 0.6 * x1 + 0.8 * rng.standard_normal(N)
    a = brentq(lambda a: expit(a + 1.5 * x1[:200000]).mean() - .6, -20, 20); pi = expit(a + 1.5 * x1); m2 = rng.random(N) < pi
    h1 = rng.random(N) < 0.45; obs = ~m2
    b1, b3 = bins_of(x1), bins_of(x3)
    one = np.ones(N); odds = pi / (1 - pi); ipw = 1 / (1 - pi)
    # context F: x1 visible (bin x1). context P: x1 hidden (bin x3).
    F = obs & ~h1; P = obs & h1
    fF_u, fF_w = bmean(b1[F], x2[F], one[F]), bmean(b1[F], x2[F], odds[F])
    print(f"  context with driver visible: max |weighted - unweighted| binned minimiser = {np.nanmax(np.abs(fF_u - fF_w)):.3f} (within-bin weight variation only; ->0 as bins shrink)")
    fP_u, fP_o, fP_i = bmean(b3[P], x2[P], one[P]), bmean(b3[P], x2[P], odds[P]), bmean(b3[P], x2[P], ipw[P])
    tgt = bmean(b3[m2], x2[m2], one[m2]); cnt = np.bincount(b3[m2], minlength=50) / m2.sum()
    print(f"  context with driver hidden (x3 only): bias vs E[x2|x3,M2=1]: unweighted {np.sum(cnt*(fP_u-tgt)):+.3f}, full-row odds {np.sum(cnt*(fP_o-tgt)):+.3f}, full-row 1/(1-pi) {np.sum(cnt*(fP_i-tgt)):+.3f}")
    print("  => a full-row propensity (E65's) is NOT input-measurable on masked training contexts; it is at test contexts where the driver is always visible (marf)")
    print("=== A2. co-missingness: M3 ~ logistic(a+2 x2); M2 ~ logistic(a2 + 2*(M3-.6)) (so M2 _||_ x2 | M3); value head in ADR-0014 view cannot see M3 fully")
    N = 3_000_000
    x1 = rng.standard_normal(N); x2 = 0.6 * x1 + 0.8 * rng.standard_normal(N)
    a3 = brentq(lambda a: expit(a + 2 * x2[:200000]).mean() - .6, -20, 20); m3 = rng.random(N) < expit(a3 + 2 * x2)
    a2 = brentq(lambda a: expit(a + 2 * (m3[:200000] - .6)).mean() - .6, -20, 20); p2 = expit(a2 + 2 * (m3 - .6)); m2 = rng.random(N) < p2
    b1 = bins_of(x1); one = np.ones(N); obs = ~m2
    tgt_blind = bmean(b1[m2], x2[m2], one[m2])                          # best pattern-blind fill for scored cells
    for h in (0.45, 1.0):   # h: prob that an observed x3 is hidden; 1.0 = fully pattern-blind
        shown_mask3 = m3 | (rng.random(N) < h)
        tr = obs & shown_mask3                                          # training rows whose col-3 token is [MASK]
        te = m2 & m3                                                    # test rows that show [MASK]_3 because of a real gap
        f_u = bmean(b1[tr], x2[tr], one[tr]); f_w = bmean(b1[tr], x2[tr], (p2 / (1 - p2))[tr])
        f_aware = bmean(b1[obs & m3], x2[obs & m3], one[obs & m3])
        tau = bmean(b1[te], x2[te], one[te]); c = np.bincount(b1[te], minlength=50) / te.sum()
        r = lambda f: np.sqrt(np.mean((f[b1[te]] - x2[te]) ** 2))
        print(f"  hide rate of x3 {h}: on rows (M2=1,M3=1): bias unweighted {np.sum(c*(f_u-tau)):+.3f} RMSE {r(f_u):.3f} | odds-weighted with pi(M3) {np.sum(c*(f_w-tau)):+.3f} RMSE {r(f_w):.3f} | pattern-aware {np.sum(c*(f_aware-tau)):+.3f} RMSE {r(f_aware):.3f}")
    print("  => a propensity that reads M_-j is not measurable in the all-[MASK] view, so there loss-IPW DOES move the minimiser (toward the pattern-aware fill)")

if "D2" in which:
    print("=== D2. literal fixed-count sampler (generate_mnar.tilted logic) vs 1-exp(-tau*Phi(slope z)); n=2000, 1500 redraws")
    n = 2000
    for slope, pct in [(0.5, .2), (0.5, .6), (0.5, .8), (2.0, .6)]:
        z = rng.standard_normal(n); z = (z - z.mean()) / z.std(); w = norm.cdf(slope * z); p = w / w.sum(); k = int(round(n * pct)); hits = np.zeros(n)
        R = 1500
        for _ in range(R):
            hits[rng.choice(n, size=k, replace=False, p=p)] += 1
        emp = hits / R
        tau = brentq(lambda t: np.mean(-np.expm1(-t * w)) - pct, 1e-6, 1e4); ap = -np.expm1(-tau * w)
        # effective probit fit to the empirical inclusion (weighted LS on probit scale over the central 98%)
        ok = (emp > .01) & (emp < .99); co = np.polyfit(z[ok], norm.ppf(emp[ok]), 1)
        # truth-side moments: E[z|M=1]-E[z|M=0]
        gap = (emp * z).sum() / emp.sum() - ((1 - emp) * z).sum() / (1 - emp).sum(); gap_ap = (ap * z).sum() / ap.sum() - ((1 - ap) * z).sum() / (1 - ap).sum()
        print(f"  slope {slope} pct {pct}: tau {tau:.2f} | max|emp-approx| {np.abs(emp-ap).max():.3f} (MC se ~{np.sqrt(.25/R):.3f}) | effective probit slope {co[0]:.2f} intercept {co[1]:+.2f} | marginal gap E[z|M=1]-E[z|M=0]: sampler {gap:.3f} approx {gap_ap:.3f}")

if "F" in which:
    print("=== F. shape-identified selection (Gaussian outcome x logistic self-mask, no shadow) under MCAR 60%, n=4000: profile likelihood in b")
    gx, gw_ = np.polynomial.hermite_e.hermegauss(80); gw_ = gw_ / gw_.sum()
    grid_b = np.linspace(-3, 3, 25)
    def prof(xo, nm, b):
        def nll(p):
            mu, ls, a = p; s = np.exp(ls)
            ll = norm.logpdf(xo, mu, s).sum() - np.logaddexp(0, a + b * xo).sum()
            pm = np.sum(gw_ * expit(a + b * (mu + s * gx)))
            return -(ll + nm * np.log(max(pm, 1e-300)))
        best = np.inf; arg = None
        for st in ([xo.mean(), np.log(xo.std()), logit(.6)], [xo.mean() + 0.5 * np.sign(b) * xo.std(), np.log(xo.std()) + .1, logit(.6) - b * xo.mean()]):
            r = minimize(nll, st, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-6, "fatol": 1e-9})
            if r.fun < best: best, arg = r.fun, r.x
        mu, ls, a = arg; s = np.exp(ls); g = mu + s * gx; wm = gw_ * expit(a + b * g)
        return -best, (np.sum(wm * g) / np.sum(wm) - xo.mean()) / xo.std()
    for label, draw, reps in [("Gaussian", lambda: rng.standard_normal(4000), 10), ("exp(1)-1", lambda: rng.exponential(1., 4000) - 1., 5), ("lognormal(0,.5) std", lambda: (lambda v: (v - v.mean()) / v.std())(rng.lognormal(0, .5, 4000)), 5)]:
        out = []
        for _ in range(reps):
            x = draw(); m = rng.random(4000) < .6; xo = x[~m]
            res = [prof(xo, int(m.sum()), b) for b in grid_b]
            ll = np.array([r[0] for r in res]); i = int(np.argmax(ll)); i0 = int(np.argmin(np.abs(grid_b)))
            out.append((grid_b[i], ll[i] - ll[i0], res[i][1], np.ptp(ll[np.abs(grid_b) <= 1.5])))
        o = np.array(out)
        print(f"  {label:20s}: b_hat on grid: min {o[:,0].min():+.2f} max {o[:,0].max():+.2f} (values {np.round(o[:,0],2).tolist()}) | LL gain over b=0, nats: median {np.median(o[:,1]):.2f} max {o[:,1].max():.2f} | implied (missing mean - obs mean)/sd: median {np.median(o[:,2]):+.2f} range [{o[:,2].min():+.2f},{o[:,2].max():+.2f}] | LL range over |b|<=1.5: median {np.median(o[:,3]):.2f}")

if "H" in which:
    print("=== H. operating characteristics of the two go rules (per-variant paired delta ~ N(effect, sd); kc2 variants sd 5%)")
    R = 200000
    # within-line: 12 variants. idx: 0 kc2_60 (ctl,kc2), 1 spam_60 (ctl), 2 trand (ctl), 3 kc2_probit, 4 spam_probit, 5 kc2_probit2, 6 spam_probit2, 7 spam_marf, 8 cg_marf, 9 xcol, 10 natural, 11 tmatch
    kc2 = np.array([0, 3, 5]); ctl = np.array([0, 1, 2]); targ = np.array([3, 4, 5, 6, 9, 10])
    def wl(effect_t, effect_o, sd, mode):
        sds = np.full(12, sd); sds[kc2] = 5.0
        eff = np.full(12, effect_o); eff[targ] = effect_t; eff[ctl] = 0.0
        d = eff + sds * rng.standard_normal((2, R, 12))
        def passes(x):
            keep = (np.median(x, axis=1) <= -1) & (x.max(axis=1) <= 3)
            tg = np.median(x[:, targ], axis=1) <= -2
            c = (x[:, ctl] <= 1).all(axis=1)
            return keep, tg, c
        k1, t1, c1 = passes(d[0]); k2, t2, c2 = passes(d[1])
        same = ((np.sign(d[0][:, targ]) == np.sign(d[1][:, targ])) & (d[1][:, targ] < 0)).sum(axis=1) >= 5
        full = k1 & t1 & c1 & k2 & t2 & c2 & same
        return f"keep-rule(seed11) {k1.mean():.3f} | +targeted>=2% {(k1&t1).mean():.3f} | +controls {(k1&t1&c1).mean():.3f} | both seeds + sign clause (GO) {full.mean():.4f}"
    for sd in (1.0, 2.0):
        print(f"  within-line, sd {sd}%: null: {wl(0,0,sd,0)}")
        print(f"  within-line, sd {sd}%: targeted -2%, others 0: {wl(-2,0,sd,0)}")
        print(f"  within-line, sd {sd}%: targeted -4%, others 0: {wl(-4,0,sd,0)}")
        print(f"  within-line, sd {sd}%: ALL non-control -2%: {wl(-2,-2,sd,0)}")
    import itertools
    for n in (4, 6, 8):
        print(f"  exact Wilcoxon signed-rank minimum two-sided p at n={n}: {2/2**n:.4f}")
