"""Sim A: Kish ESS of loss weights 1/(1-pi) and pi/(1-pi) over OBSERVED cells of one column.

Denominator everywhere: n_obs = number of observed cells of the column (only they carry loss).
ESS = (sum w)^2 / sum w^2.  Caps: 'ncap' clips the mean-1 normalised weight; 'rcap' clips the raw weight.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(20261221)
N, D = 40000, 8


def ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum() / len(w))


def ncap(w, cap):
    w = w / w.mean()
    for _ in range(20):  # iterate so the capped weight is still mean 1
        w = np.minimum(w, cap)
        w = w / w.mean()
    return np.minimum(w, cap)


def context(n, d, rho=0.3):
    common = rng.normal(size=(n, 1))
    return np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.normal(size=(n, d))


def std(v):
    return (v - v.mean()) / v.std()


def fit_pihat(features, m):
    model = LogisticRegression(C=0.1, max_iter=500).fit(features, m.astype(int))
    return np.clip(model.predict_proba(features)[:, 1], 1e-6, 1 - 1e-6)


def row(label, pi_true, m, features):
    obs = ~m
    pihat = fit_pihat(features, m)
    out = [label, f"{m.mean():.2f}"]
    for name, pi in (("true", pi_true), ("fit", pihat)):
        p = np.clip(pi[obs], 1e-9, 1 - 1e-9)
        for wname, w in (("inv", 1 / (1 - p)), ("odds", p / (1 - p))):
            cells = [ess(w)] + [ess(ncap(w, c)) for c in (5, 10, 20)] + [ess(np.minimum(w, c)) for c in (5, 10, 20)]
            out.append(" ".join(f"{c:.2f}" for c in cells))
    # E65's own weight, pi/mean(pi): a sampling probability, bounded
    out.append(f"{ess(pihat[obs]):.2f}")
    return out


HEADER = ("mechanism | rate | TRUE pi 1/(1-pi) [none n5 n10 n20 r5 r10 r20] | TRUE pi odds [same] | "
          "FITTED 1/(1-pi) [same] | FITTED odds [same] | E65 weight pi-hat (none)")
print("ESS / n_obs.  n = normalised cap (on mean-1 weight), r = raw cap (on the weight itself).")
print(HEADER)

X = context(N, D)
s = std(X @ rng.normal(size=D))

# (i) Bernoulli logistic MAR: logit pi = a + b s
for b in (0.75, 1.5, 3.0):
    for r in (0.2, 0.4, 0.6, 0.8):
        a = brentq(lambda a_: (1 / (1 + np.exp(-(a_ + b * s)))).mean() - r, -30, 30)
        pi = 1 / (1 + np.exp(-(a + b * s)))
        m = rng.random(N) < pi
        print(" | ".join(row(f"logistic MAR b={b}", pi, m, X)))

# (ii) the repo's generator: exactly round(n r) cells, drawn without replacement with weights sigmoid(b s).
# Inclusion probability by Rosen's approximation pi_i = 1 - exp(-t w_i), sum pi = count (checked below by Monte Carlo).
def rosen(w, count):
    t = brentq(lambda t_: (1 - np.exp(-t_ * w)).sum() - count, 1e-9, 1e9)
    return 1 - np.exp(-t * w)

for b in (0.75, 1.5, 3.0):
    for r in (0.2, 0.4, 0.6, 0.8):
        w = 1 / (1 + np.exp(-b * s))
        count = int(round(N * r))
        pi = rosen(w, count)
        hidden = rng.choice(N, size=count, replace=False, p=w / w.sum())
        m = np.zeros(N, dtype=bool)
        m[hidden] = True
        print(" | ".join(row(f"repo fixed-count MAR b={b}", pi, m, X)))

# (iii) probit self-masking: pi = Phi(a + b x_j); x_j has R^2 = rho2 on the context; pi-hat sees the context only
for rho2 in (0.1, 0.5):
    xj = np.sqrt(rho2) * s + np.sqrt(1 - rho2) * rng.normal(size=N)
    for b in (0.5, 1.0, 2.0):
        for r in (0.2, 0.4, 0.6, 0.8):
            a = brentq(lambda a_: norm.cdf(a_ + b * xj).mean() - r, -30, 30)
            pi = norm.cdf(a + b * xj)
            m = rng.random(N) < pi
            print(" | ".join(row(f"probit self-mask b={b} R2={rho2}", pi, m, X)))

# pure MCAR Bernoulli, fitted pi-hat on n = 40000, d = 8 (large n/d: the benign case)
for r in (0.2, 0.4, 0.6, 0.8):
    pi = np.full(N, r)
    m = rng.random(N) < pi
    print(" | ".join(row("MCAR n=40000 d=8", pi, m, X)))

# Rosen check: n = 2000, 400 draws
n = 2000
ss = std(rng.normal(size=n))
w = 1 / (1 + np.exp(-1.5 * ss))
count = 1200
hits = np.zeros(n)
for _ in range(400):
    hits[rng.choice(n, size=count, replace=False, p=w / w.sum())] += 1
approx = rosen(w, count)
print(f"\nRosen check (n=2000, 60%, b=1.5, 400 draws): max |MC - approx| = {np.abs(hits / 400 - approx).max():.3f}, "
      f"pi range [{approx.min():.2f}, {approx.max():.2f}]")
