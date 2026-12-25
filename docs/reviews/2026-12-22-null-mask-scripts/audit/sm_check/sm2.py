"""Extensions of sm.py: (A) weakly predictive context (R2 0.04) with w = 0; (B) heteroscedastic skew;
(C) the context term w*c in the selection head (the proposed MAR ablation)."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
import sm

def loss_w(theta, c, x, m, lam):
    alpha, beta, log_s, a, b, w = theta
    s = np.exp(log_s); mu = alpha + beta * c; obs = ~m
    nll = 0.5*np.log(2*np.pi) + log_s + (x[obs]-mu[obs])**2/(2*s*s)
    l_obs = nll - log_expit(-(a*x[obs] + w*c[obs] + b))
    p = (sm.W[None,:]*expit(a*sm.nodes(mu[m], s) + (w*c[m])[:,None] + b)).sum(1)/np.sqrt(np.pi)
    return (l_obs.sum() - np.log(np.clip(p,1e-300,None)).sum())/len(x) + lam*a*a

def fit_w(c, x, m, lam):
    obs = ~m
    beta0, alpha0 = np.polyfit(c[obs], x[obs], 1); s0 = np.std(x[obs]-alpha0-beta0*c[obs]); b0 = np.log(m.mean()/(1-m.mean()))
    best = None
    for a0 in (0.0, 0.5, -0.5):
        r = minimize(loss_w, [alpha0, beta0, np.log(s0), a0, b0, 0.0], args=(c,x,m,lam), method="L-BFGS-B",
                     bounds=[(None,None),(None,None),(-3,2),(-6,6),(-12,12),(-12,12)])
        if best is None or r.fun < best.fun: best = r
    return best.x, (alpha0, beta0)

def fill_w(th, c):
    alpha, beta, log_s, a, b, w = th
    xq = sm.nodes(alpha+beta*c, np.exp(log_s)); wt = sm.W[None,:]*expit(a*xq + (w*c)[:,None] + b)
    return (wt*xq).sum(1)/wt.sum(1)

def hetero_table(mech, rng):
    c = rng.standard_normal(sm.N)
    e = sm.standardise(np.exp(rng.standard_normal(sm.N)))
    x = sm.standardise(sm.RHO*c + np.sqrt(1-sm.RHO**2)*e*np.exp(0.5*c))
    score = np.zeros(sm.N) if mech == "mcar" else float(mech[4:])*x
    lo, hi = -20., 20.
    for _ in range(60):
        mid = (lo+hi)/2; lo, hi = (mid, hi) if expit(score+mid).mean() < 0.6 else (lo, mid)
    return c, x, rng.random(sm.N) < expit(score+lo)

def report(tag, rows):
    v = np.array(rows); q = lambda k: f"{np.median(v[:,k]):+.2f} [{v[:,k].min():+.2f}, {v[:,k].max():+.2f}]"
    print(f"{tag:44s} a_hat {q(0):26s} RMSE% {q(1):30s} bias {np.median(v[:,2]):+.2f} -> {np.median(v[:,3]):+.2f}")

def one(c, x, m, lam, with_w):
    th, (a0, b0) = (fit_w if with_w else sm.fit)(c, x, m, lam)
    base = a0 + b0*c[m]; f = (fill_w if with_w else sm.fill)(th, c[m])
    r = lambda g: np.sqrt(np.mean((g-x[m])**2))
    return th[3], 100*(r(f)/r(base)-1), np.mean(base-x[m]), np.mean(f-x[m])

REPS = 6
print("A. weak context (R2 0.04), w = 0")
sm.RHO = 0.2
for kind in ("gauss", "lognormal"):
    for mech in ("mcar", "self0.65"):
        for lam in (0.0, 0.1):
            report(f"{kind} {mech} lam={lam}", [one(*sm.table(kind, mech, np.random.default_rng(200+r)), lam, False) for r in range(REPS)])
sm.RHO = 0.6
print("B. heteroscedastic lognormal residual (scale exp(0.5c)), R2 nominal 0.36, w = 0")
for mech in ("mcar", "self0.65"):
    for lam in (0.0, 0.1):
        report(f"hetero {mech} lam={lam}", [one(*hetero_table(mech, np.random.default_rng(300+r)), lam, False) for r in range(REPS)])
print("C. selection head with the context term w*c free")
for kind in ("gauss", "lognormal"):
    for mech in ("mcar", "self0.65", "self2.0", "mar1.5"):
        for lam in (0.0, 0.1):
            report(f"{kind} {mech} lam={lam} (w free)", [one(*sm.table(kind, mech, np.random.default_rng(400+r)), lam, True) for r in range(REPS)])
