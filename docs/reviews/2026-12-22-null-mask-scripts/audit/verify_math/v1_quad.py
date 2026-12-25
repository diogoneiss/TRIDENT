"""Independent quadrature checks (no MC noise): tilt/dial identity, oracle closed form and ceilings, SIM3, ESS, trilemma."""
import numpy as np
from scipy.stats import norm
from scipy.special import expit, logit
from scipy.optimize import brentq, minimize

gz, gw = np.polynomial.hermite_e.hermegauss(80); gw = gw / gw.sum()   # nodes for mu ~ N(0, R2)
T = np.linspace(-9, 9, 4001)                                           # standardised residual grid
PT = norm.pdf(T); PT /= PT.sum()

def calib_logistic(b, rate):
    xs = np.linspace(-9, 9, 6001); px = norm.pdf(xs); px /= px.sum()
    a = brentq(lambda a: (px * expit(a + b * xs)).sum() - rate, -60, 60)
    return lambda x: expit(a + b * x)

def calib_repo(slope, rate):
    xs = np.linspace(-9, 9, 6001); px = norm.pdf(xs); px /= px.sum()
    tau = brentq(lambda t: (px * -np.expm1(-t * norm.cdf(slope * xs))).sum() - rate, 1e-6, 1e4)
    return lambda x: -np.expm1(-tau * norm.cdf(slope * x))

def world(link, R2):
    s = np.sqrt(1 - R2); mu = np.sqrt(R2) * gz if R2 > 0 else np.zeros_like(gz)
    X = mu[:, None] + s * T[None, :]
    P = link(X)
    q = (PT * P).sum(1)
    E1 = (PT * P * X).sum(1) / q
    E0 = (PT * (1 - P) * X).sum(1) / (1 - q)
    V1 = (PT * P * X**2).sum(1) / q - E1**2
    V0 = (PT * (1 - P) * X**2).sum(1) / (1 - q) - E0**2
    return dict(s=s, mu=mu, X=X, P=P, q=q, E1=E1, E0=E0, V1=V1, V0=V0)

def evalfill(w, fill):
    wk = gw * w["q"]; wk = wk / wk.sum()
    mse = (wk * (w["V1"] + (fill - w["E1"])**2)).sum()
    bias = (wk * (fill - w["E1"])).sum()
    return np.sqrt(mse), bias

print("=== B. dial/tilt: is the slope of logit P(M=1|c) on mu0(c) equal to the self-masking slope? and how good is the resulting fill?")
print("link, R2 | true b | pop. logistic slope on mu0 | slope on true mu | RMSE: base, oracle | share of oracle gain kept: gauss-form b_hat*s0^2, empirical-CGF tilt at b_hat, best constant | residual bias gauss/tilt (base bias)")
for name, mk in [("logistic b=0.5", lambda: calib_logistic(0.5, .6)), ("logistic b=0.85", lambda: calib_logistic(0.85, .6)), ("logistic b=2.0", lambda: calib_logistic(2.0, .6)), ("logistic b=3.4", lambda: calib_logistic(3.4, .6)),
                 ("repo slope0.5 60%", lambda: calib_repo(0.5, .6)), ("repo slope2.0 60%", lambda: calib_repo(2.0, .6)), ("repo slope0.5 20%", lambda: calib_repo(0.5, .2)), ("repo slope0.5 80%", lambda: calib_repo(0.5, .8))]:
    link = mk()
    for R2 in (0.3, 0.6):
        w = world(link, R2)
        def nll(p, u):
            z = p[0] + p[1] * u
            return -(gw * (w["q"] * -np.logaddexp(0, -z) + (1 - w["q"]) * -np.logaddexp(0, z))).sum()
        bh = minimize(nll, [0, 0.1], args=(w["E0"],), method="BFGS").x[1]
        bmu = minimize(nll, [0, 0.1], args=(w["mu"],), method="BFGS").x[1]
        wo = gw * (1 - w["q"]); wo /= wo.sum()
        s0sq = (wo * w["V0"]).sum()
        # pooled observed residual law r = x - E0(mu)
        R = (w["X"] - w["E0"][:, None]); D = (gw[:, None] * PT[None, :] * (1 - w["P"])); D /= D.sum()
        lo, hi = np.interp([0.01, 0.99], np.cumsum(D.ravel()[np.argsort(R.ravel())]), np.sort(R.ravel()))
        Rw = np.clip(R, lo, hi)
        e = np.exp(bh * (Rw - Rw.max()))
        delta = (D * e * Rw).sum() / (D * e).sum() - (D * Rw).sum()
        base, bb = evalfill(w, w["E0"]); orc, _ = evalfill(w, w["E1"])
        g, bg = evalfill(w, w["E0"] + bh * s0sq); t, bt = evalfill(w, w["E0"] + delta)
        wk = gw * w["q"]; wk /= wk.sum(); cst = (wk * (w["E1"] - w["E0"])).sum(); c, _ = evalfill(w, w["E0"] + cst)
        share = lambda v: (base - v) / (base - orc)
        print(f"{name:18s} R2={R2} | b_hat(mu0)={bh:.3f} b_hat(mu)={bmu:.3f} | RMSE base {base:.4f} oracle {orc:.4f} (ceiling {100*(1-orc/base):.1f}%) | kept: gauss {share(g):.2f} tilt {share(t):.2f} const {share(c):.2f} | bias {bg:+.3f}/{bt:+.3f} ({bb:+.3f}) | mean gap {cst:.3f} s0^2 {s0sq:.3f}")

print()
print("=== B2. MAR truth (logit = a + c*x1, rho=.6): what the single-index dial returns")
rho = 0.6
for c in (1.0, 2.0):
    # mu0(x1) = rho*x1 exactly (MAR), residual var 1-rho^2, so slope on mu0 = c/rho
    bh = c / rho; shift = bh * (1 - rho**2)
    print(f" c={c}: b_hat = c/rho = {bh:.2f}; shift = b_hat*s0^2 = {shift:+.3f} SD; RMSE {np.sqrt(1-rho**2+shift**2):.3f} vs plain {np.sqrt(1-rho**2):.3f}")

print()
print("=== D. oracle closed form (probit self-masking) vs quadrature, and ceilings for the repo's curve")
a_, b_, mu_, sg_ = 0.5, 0.3, 0.4, 0.8
s_ = np.sqrt(1 + a_**2 * sg_**2); r_ = a_ * sg_ / s_; t_ = (a_ * mu_ + b_) / s_; q_ = norm.cdf(t_)
x = mu_ + sg_ * T; p = norm.cdf(a_ * x + b_)
qn = (PT * p).sum(); E1n = (PT * p * x).sum() / qn; E0n = (PT * (1 - p) * x).sum() / (1 - qn); V1n = (PT * p * x * x).sum() / qn - E1n**2
l1 = norm.pdf(t_) / q_
print(f" closed q,E1,E0,V1 = {q_:.4f},{mu_+sg_*r_*l1:.4f},{mu_-sg_*r_*norm.pdf(t_)/(1-q_):.4f},{sg_**2*(1-r_**2*(t_*l1+l1**2)):.4f} | quadrature {qn:.4f},{E1n:.4f},{E0n:.4f},{V1n:.4f}")
for lab, mk in [("true probit a=.5 60%", None), ("repo slope .5 60%", lambda: calib_repo(.5, .6)), ("repo slope .5 20%", lambda: calib_repo(.5, .2)), ("repo slope .5 80%", lambda: calib_repo(.5, .8)), ("logistic .85 60%", lambda: calib_logistic(.85, .6)), ("logistic 1.5 60%", lambda: calib_logistic(1.5, .6))]:
    if mk is None:
        xs = np.linspace(-9, 9, 6001); px = norm.pdf(xs); px /= px.sum()
        b0 = brentq(lambda b: (px * norm.cdf(0.5 * xs + b)).sum() - .6, -20, 20); link = lambda x: norm.cdf(0.5 * x + b0)
    else:
        link = mk()
    out = []
    for R2 in (0.0, 0.3, 0.6, 0.9):
        w = world(link, R2); base, _ = evalfill(w, w["E0"]); orc, _ = evalfill(w, w["E1"])
        wk = gw * w["q"]; wk /= wk.sum(); gap = (wk * (w["E1"] - w["E0"])).sum(); c, _ = evalfill(w, w["E0"] + gap)
        out.append(f"R2 {R2}: gap {gap:.3f} ceiling {100*(1-orc/base):.1f}% const {100*(1-c/base):.1f}%")
    print(f" {lab:22s} " + " | ".join(out))

print()
print("=== E. SIM3 (cross-column): X2|x1 ~ N(.6 x1,.64), M3 ~ logistic(a+2 x2) 60%, M2 MCAR; unified token at col 3 with hide rate h")
link = calib_logistic(2.0, .6); w = world(link, 0.36)
for h in (0.15, 0.45, 0.75, 0.464):
    kap = w["q"] / (w["q"] + (1 - w["q"]) * h)
    blind = kap * w["E1"] + (1 - kap) * w["E0"]
    r, bz = evalfill(w, blind); ro, _ = evalfill(w, w["E1"])
    print(f" h={h}: unified bias {bz:+.3f} RMSE {r:.3f} | pattern-aware RMSE {ro:.3f} (+{100*(r/ro-1):.1f}%) | mean E1-E0 {(gw*w['q']*(w['E1']-w['E0'])).sum()/(gw*w['q']).sum():.3f}")

print()
print("=== G. Kish ESS over observed cells, logistic MAR on a N(0,1) driver")
xs = np.linspace(-10, 10, 20001); px = norm.pdf(xs); px /= px.sum()
for slope in (0.75, 1.5, 3.0):
    row = []
    for rate in (.2, .4, .6, .8):
        a = brentq(lambda a: (px * expit(a + slope * xs)).sum() - rate, -80, 80); pi = expit(a + slope * xs); po = px * (1 - pi)
        ess = lambda wt: (po * wt).sum()**2 / (po * wt**2).sum() / po.sum()
        row.append(f"{int(rate*100)}%: {ess(1/(1-pi)):.2f}|{ess(pi/(1-pi)):.2f}")
    print(f" slope {slope}: " + "  ".join(row))

print()
print("=== trilemma arithmetic: E[p^g], p~U(.15,.75) vs fixed p=.45")
for g in (2, 4, 5, 6, 12, 16, 34):
    print(f" g={g}: E[p^g]={(0.75**(g+1)-0.15**(g+1))/((g+1)*0.6):.3e}  0.45^g={0.45**g:.3e}")
print(" purity kappa: 60% ->", 0.6/(0.6+0.4*0.45), " 20% ->", 0.2/(0.2+0.8*0.45))
print(" E[p^2(1-p)]/E[p(1-p)] (effective hide rate of a 3rd cell given one hidden, one visible):", ((0.75**3-0.15**3)/1.8-(0.75**4-0.15**4)/2.4)/(0.45-(0.75**3-0.15**3)/1.8))
