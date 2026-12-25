"""Identification checks for 'Caminho 1'. Population minimisers approximated by binned means, n large."""
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import brentq, minimize
from scipy.stats import norm

rng = np.random.default_rng(0)
N = 2_000_000
NB = 60

def intercept(lin, rate):
    return brentq(lambda a: expit(a + lin).mean() - rate, -40, 40)

def binned(ctx, nb=NB):
    q = np.quantile(ctx, np.linspace(0, 1, nb + 1)[1:-1])
    return np.searchsorted(q, ctx)

def wmean_by(bins, y, w, nb=NB):
    num = np.bincount(bins, weights=w * y, minlength=nb)
    den = np.bincount(bins, weights=w, minlength=nb)
    return num / den

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

print("=== SIM 1: self-masking (logit pi = a + b*x2), x1 always observed (shadow), 60% missing, rho=0.6")
print("    also MAR (logit pi = a + c*x1) to show what the shadow/self-masking assumption does when it is false")
rho = 0.6
x1 = rng.standard_normal(N)
x2 = rho * x1 + np.sqrt(1 - rho**2) * rng.standard_normal(N)
bins = binned(x1)
def run(name, lin):
    a = intercept(lin, 0.6)
    pi = expit(a + lin)
    m = rng.random(N) < pi
    obs = ~m
    one = np.ones(N)
    tau = wmean_by(bins[m], x2[m], one[m])                 # E[x2 | x1, M=1]  (target)
    plain = wmean_by(bins[obs], x2[obs], one[obs])           # E[x2 | x1, M=0]  (value head)
    pistar = np.bincount(bins, weights=m.astype(float), minlength=NB) / np.bincount(bins, minlength=NB)
    # (a) IPW with context-only propensity: weight is constant inside a context -> same minimiser
    w_ctx = 1.0 / (1.0 - pistar[bins])
    ipw_ctx = wmean_by(bins[obs], x2[obs], w_ctx[obs])
    # oracle odds of the VALUE itself (only meaningful under self-masking)
    odds_val = pi / (1 - pi)
    oracle = wmean_by(bins[obs], x2[obs], odds_val[obs])
    # identity: E[1/(1-pi(X2)) | x1, M=0] = 1/(1-pistar(x1))
    lhs = wmean_by(bins[obs], (1 / (1 - pi))[obs], one[obs]); rhs = 1 / (1 - pistar)
    # shadow-estimated exponential tilt: find (a,b) with E[exp(a+b x2)|x1,M=0] = pistar/(1-pistar) for every bin
    target = np.log(pistar / (1 - pistar))
    def obj(p):
        e = wmean_by(bins[obs], np.exp(np.clip(p[0] + p[1] * x2[obs], -30, 30)), one[obs])
        return np.sum((np.log(e) - target) ** 2)
    est = minimize(obj, [0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-10}).x
    tilt = wmean_by(bins[obs], x2[obs], np.exp(est[1] * x2[obs]))
    s0sq = wmean_by(bins[obs], x2[obs] ** 2, one[obs]) - plain**2
    gauss = plain + est[1] * s0sq
    cnt = np.bincount(bins[m], minlength=NB); wgt = cnt / cnt.sum()
    def cell(pred):  # RMSE on the truly missing cells
        return rmse(pred[bins[m]], x2[m])
    def bias(pred):
        return float(np.sum(wgt * (pred - tau)))
    print(f"{name:28s} bias vs target: plain {bias(plain):+.3f} | ctxIPW {bias(ipw_ctx):+.3f} | max|ctxIPW-plain| {np.abs(ipw_ctx-plain).max():.1e}"
          f" | oracle value-odds {bias(oracle):+.3f} | shadow-tilt(b_hat={est[1]:+.2f}) {bias(tilt):+.3f} | plain+b*s0^2 {bias(gauss):+.3f}")
    print(f"{'':28s} cell RMSE on M=1: target-mean {cell(tau):.3f} | plain {cell(plain):.3f} | shadow-tilt {cell(tilt):.3f}"
          f" | identity max rel err {np.abs(lhs/rhs-1).max():.1e} | mean s0^2 {s0sq.mean():.3f}")
run("MCAR (b=0)", 0 * x2)
for b in (0.5, 1.0, 2.0, 3.4):
    run(f"self-mask logit slope {b}", b * x2)
run("MAR on x1 (c=1.0)", 1.0 * x1)
run("MAR on x1 (c=2.0)", 2.0 * x1)

print()
print("=== SIM 2: MAR with a missing driver. x1 drives M2 (logit=a+2*x1); x1 itself MCAR-missing 40%; x3 always observed.")
N2 = N
z = rng.standard_normal((N2, 3))
C = np.array([[1, .6, .5], [.6, 1, .5], [.5, .5, 1]])
X = z @ np.linalg.cholesky(C).T
x1, x2, x3 = X.T
m1 = rng.random(N2) < 0.4
lin = 2.0 * x1
m2 = rng.random(N2) < expit(intercept(lin, 0.6) + lin)
b3 = binned(x3)
one = np.ones(N2)
tgt = m1 & m2
tau = wmean_by(b3[tgt], x2[tgt], one[tgt])                         # E[x2 | x3, M1=1, M2=1]
moo = wmean_by(b3[m1 & ~m2], x2[m1 & ~m2], one[m1 & ~m2])           # E[x2 | x3, M1=1, M2=0]  (pattern-aware one-at-a-time)
blind = wmean_by(b3[~m2], x2[~m2], one[~m2])                        # E[x2 | x3, M2=0], x1 hidden (pattern-blind)
# full-context odds: P(M2=1 | x1, x3) estimated on rows with x1 observed (2-D bins), applied as loss weight to x1-hidden training rows
b1 = binned(x1, 40); b3b = binned(x3, 40); key = b1 * 40 + b3b
both = ~m1
p_full = np.bincount(key[both], weights=m2[both].astype(float), minlength=1600) / np.maximum(np.bincount(key[both], minlength=1600), 1)
odds_full = p_full[key] / np.clip(1 - p_full[key], 1e-3, None)
tr = ~m1 & ~m2                                                      # rows where x1 and x2 observed; x1 hidden from the value head
w_full = wmean_by(b3[tr], x2[tr], odds_full[tr])
# context-only odds (function of x3 only) -> no change
p_ctx = np.bincount(b3, weights=m2.astype(float), minlength=NB) / np.bincount(b3, minlength=NB)
w_ctx = wmean_by(b3[tr], x2[tr], (p_ctx[b3] / (1 - p_ctx[b3]))[tr])
ipw_full = wmean_by(b3[tr], x2[tr], (1 + odds_full)[tr])            # the proposal's 1/(1-pi) = 1 + odds
cnt = np.bincount(b3[tgt], minlength=NB); wgt = cnt / cnt.sum()
for nm, pr in [("one-at-a-time, pattern-aware (M1=1,M2=0)", moo), ("pattern-blind (x1 hidden)", blind), ("ctx-only odds weights", w_ctx),
               ("full-context ODDS weights pi/(1-pi)", w_full), ("full-context 1/(1-pi) weights", ipw_full)]:
    print(f"  {nm:44s} bias {np.sum(wgt*(pr-tau)):+.3f}  cell RMSE {rmse(pr[b3[tgt]], x2[tgt]):.3f}")
print(f"  {'target conditional mean':44s} bias +0.000  cell RMSE {rmse(tau[b3[tgt]], x2[tgt]):.3f}")
w = odds_full[tr]; print(f"  ESS/n of full-context odds weights on training cells: {(w.sum()**2/(w**2).sum())/len(w):.3f}; max/mean {w.max()/w.mean():.1f}")

print()
print("=== SIM 3: cross-column MNAR. M3 depends on x2 (logit=a+2*x2, 60%); x2 has MCAR gaps (30%); x1 always observed.")
m2c = rng.random(N2) < 0.3
lin = 2.0 * x2
m3 = rng.random(N2) < expit(intercept(lin, 0.6) + lin)
bb = binned(x1)
for hide in (0.15, 0.45, 0.75):
    tgt = m2c & m3                                                  # x2 missing, x3 missing: context = (x1, M3=1)
    tau = wmean_by(bb[tgt], x2[tgt], one[tgt])
    aware = wmean_by(bb[~m2c & m3], x2[~m2c & m3], one[~m2c & m3])  # E[x2 | x1, M3=1, M2=0]
    # pattern-blind: x3 shown as [MASK] either because it is a gap or because it was hidden (prob `hide`)
    h3 = rng.random(N2) < hide
    inv = ~m2c & (m3 | h3)
    blind = wmean_by(bb[inv], x2[inv], one[inv])
    cnt = np.bincount(bb[tgt], minlength=NB); wgt = cnt / cnt.sum()
    print(f"  hide rate {hide:.2f}: pattern-aware bias {np.sum(wgt*(aware-tau)):+.3f} RMSE {rmse(aware[bb[tgt]], x2[tgt]):.3f} |"
          f" unified-token bias {np.sum(wgt*(blind-tau)):+.3f} RMSE {rmse(blind[bb[tgt]], x2[tgt]):.3f} | share of training [MASK]_3 that are real gaps {m3[inv].mean():.2f}")

print()
print("=== SIM 4: weight dispersion under the repo's generator (Phi(slope*z) weights, fixed count, no replacement), n=2000")
n = 2000
zz = np.sort(rng.standard_normal(n))
for pct in (0.6, 0.8):
    for slope in (0.5, 1.0, 2.0):
        wts = norm.cdf(slope * zz); wts /= wts.sum()
        hits = np.zeros(n)
        R = 300
        for _ in range(R):
            hits[rng.choice(n, size=int(round(n * pct)), replace=False, p=wts)] += 1
        pi = np.clip(hits / R, 1e-3, 1 - 1e-3)
        # smooth inclusion prob by local average
        k = 50; pis = np.convolve(pi, np.ones(k) / k, mode="same")[k:-k]; zc = zz[k:-k]
        pobs = 1 - pis
        odds = pis / pobs
        def ess(w):  # over observed cells (prob of being a training cell = pobs)
            return (np.sum(pobs * w) ** 2 / np.sum(pobs * w**2)) / np.sum(pobs)
        clip = np.minimum(odds, 10 * np.sum(pobs * odds) / np.sum(pobs))
        # implied local logit slope of the inclusion probability at the centre
        mid = np.abs(zc) < 0.5
        bl = np.polyfit(zc[mid], logit(pis[mid]), 1)[0]
        print(f"  {int(pct*100)}% slope {slope}: pi range [{pis.min():.2f},{pis.max():.2f}] | local logit slope {bl:.2f} | ESS/n odds {ess(odds):.2f},"
              f" 1/(1-pi) {ess(1/pobs):.2f}, odds clipped@10x-mean {ess(clip):.2f} | max odds/mean {odds.max()/(np.sum(pobs*odds)/np.sum(pobs)):.0f}")

print()
print("=== SIM 5: a shape-identified selection term (Gaussian outcome + logistic self-masking, no shadow) under MCAR with skewed data")
n = 4000
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(60)
for label, draw in [("Gaussian data", lambda: rng.standard_normal(n)), ("skewed data (exp-1)", lambda: rng.exponential(1.0, n) - 1.0), ("lognormal(0,0.75) std", lambda: (lambda v: (v - v.mean()) / v.std())(rng.lognormal(0, 0.75, n)))]:
    bs, shifts = [], []
    for rep in range(20):
        x = draw(); m = rng.random(n) < 0.6; xo = x[~m]; nm = m.sum()
        def nll(p):
            mu, ls, a, b = p; s = np.exp(ls)
            ll_obs = norm.logpdf(xo, mu, s) + np.log1p(-expit(a + b * xo) + 1e-12)
            grid = mu + s * gh_x
            pm = np.sum(gh_w * expit(a + b * grid)) / np.sqrt(2 * np.pi)
            return -(ll_obs.sum() + nm * np.log(pm + 1e-12))
        r = minimize(nll, [xo.mean(), np.log(xo.std()), logit(0.6), 0.0], method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-7})
        mu, ls, a, b = r.x; s = np.exp(ls); grid = mu + s * gh_x
        wm = gh_w * expit(a + b * grid); imp = np.sum(wm * grid) / np.sum(wm)
        bs.append(b); shifts.append(imp - xo.mean())
    print(f"  {label:24s}: b_hat mean {np.mean(bs):+.2f} (sd {np.std(bs):.2f}); model's implied mean of missing minus observed mean {np.mean(shifts):+.3f} SD-units (truth 0; sd {np.std(shifts):.3f})")

print()
print("=== ARITHMETIC: BCE label under S dependent on M (all gaps in S w.p. q, observed w.p. p). MCAR pi=0.6")
for q, p in [(0.45, 0.45), (1.0, 0.45), (1.0, 0.15), (1.0, 0.75)]:
    post = 0.6 * q / (0.6 * q + 0.4 * p)
    print(f"  q={q}, p={p}: P(M_j=1 | j in S) = {post:.3f} (mechanism propensity 0.600); odds multiplied by q/p = {q/p:.2f}")
