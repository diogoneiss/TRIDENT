"""Sim C: minibatch-gradient variance, importance WEIGHTING (uniform draw, loss times w) against importance
SAMPLING (draw proportional to w, plain loss), same target objective.
Sim D: does weighting move the fitted predictor? well-specified vs misspecified regression, MAR / MCAR / self-masking.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(7)


def std(v):
    return (v - v.mean()) / v.std()


# ---------------------------------------------------------------- Sim C
print("=== Sim C: trace of the per-sample gradient covariance (divide by batch size B for a minibatch) ===")
N, D = 200000, 5
Z = rng.normal(size=(N, D))
beta = rng.normal(size=D)
s = std(Z @ rng.normal(size=D))
print("rate slope weight | ESS/n_obs | trVar IW / trVar unweighted | trVar IS / trVar unweighted | IW / IS   (theta = half-trained; then at the weighted optimum)")
for hetero in (False, True):
    noise = rng.normal(size=N) * (np.where(s > 0, 1.5, 0.5) if hetero else 1.0)  # hetero: noisier where pi is high
    Y = Z @ beta + noise
    for r in (0.6, 0.8):
        for b in (1.5,):
            a = brentq(lambda a_: (1 / (1 + np.exp(-(a_ + b * s)))).mean() - r, -30, 30)
            pi = 1 / (1 + np.exp(-(a + b * s)))
            obs = rng.random(N) >= pi
            z, y, p = Z[obs], Y[obs], pi[obs]
            for name, w in (("E65 pi", p), ("1/(1-pi)", 1 / (1 - p)), ("odds", p / (1 - p)), ("odds ncap5", None)):
                if w is None:
                    w = p / (1 - p)
                    w = w / w.mean()
                    for _ in range(20):
                        w = np.minimum(w, 5.0); w = w / w.mean()
                w = w / w.mean()
                out = []
                theta_opt = np.linalg.lstsq(z * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
                for theta in (0.5 * beta, theta_opt):
                    g = (z @ theta - y)[:, None] * z
                    sq = (g ** 2).sum(1)
                    G1, Gw = g.mean(0), (w[:, None] * g).mean(0)
                    v_un = sq.mean() - G1 @ G1
                    v_iw = (w ** 2 * sq).mean() - Gw @ Gw
                    v_is = (w * sq).mean() - Gw @ Gw
                    out.append(f"{v_iw / v_un:6.2f} {v_is / v_un:6.2f} {v_iw / v_is:5.2f}")
                ess = w.sum() ** 2 / (w ** 2).sum() / len(w)
                print(f"{'hetero' if hetero else 'homo  '} {r:.1f} {b} {name:11s} | {ess:.2f} | half-trained: {out[0]} | at optimum: {out[1]}")

# Monte Carlo confirmation, one configuration: B = 64
r, b = 0.8, 1.5
Y = Z @ beta + rng.normal(size=N)
a = brentq(lambda a_: (1 / (1 + np.exp(-(a_ + b * s)))).mean() - r, -30, 30)
pi = 1 / (1 + np.exp(-(a + b * s)))
obs = rng.random(N) >= pi
z, y, p = Z[obs], Y[obs], pi[obs]
w = p / (1 - p); w = w / w.mean()
theta = 0.5 * beta
g = (z @ theta - y)[:, None] * z
B, R = 64, 20000
n = len(w)
iw = np.empty((R, D)); isamp = np.empty((R, D)); hajek = np.empty((R, D))
idx_u = rng.integers(0, n, size=(R, B))
idx_w = rng.choice(n, size=(R, B), p=w / w.sum())
for k in range(R):
    iu = idx_u[k]
    iw[k] = (w[iu, None] * g[iu]).mean(0)
    hajek[k] = (w[iu, None] * g[iu]).sum(0) / w[iu].sum()
    isamp[k] = g[idx_w[k]].mean(0)
target = (w[:, None] * g).mean(0)
print(f"\nMC, odds weights, 80% missing, B=64, {R} minibatches: trVar IW {iw.var(0).sum():.3f}, self-normalised IW {hajek.var(0).sum():.3f} "
      f"(bias norm {np.linalg.norm(hajek.mean(0) - target):.3f} vs |target| {np.linalg.norm(target):.3f}), IS {isamp.var(0).sum():.3f}")

# ---------------------------------------------------------------- Sim D
print("\n=== Sim D: excess MSE on the MISSING cells (mean over 300 replications; SE in brackets) ===")


def wls(F, y, w):
    sw = np.sqrt(w)
    return np.linalg.lstsq(F * sw[:, None], y * sw, rcond=None)[0]


def feats(z, degree):
    return np.column_stack([z ** k for k in range(degree + 1)])


def ncap(w, cap=20.0):
    w = w / w.mean()
    for _ in range(20):
        w = np.minimum(w, cap); w = w / w.mean()
    return w


def run(mechanism, rate, n=1500, reps=300):
    res = {}
    for rep in range(reps):
        z = rng.normal(size=n)
        mu = z + 0.5 * z ** 2
        y = mu + 0.5 * rng.normal(size=n)
        if mechanism == "MAR":
            a = brentq(lambda a_: (1 / (1 + np.exp(-(a_ + 1.5 * z)))).mean() - rate, -30, 30)
            pi = 1 / (1 + np.exp(-(a + 1.5 * z)))
        elif mechanism == "MCAR":
            pi = np.full(n, rate)
        else:  # self-masking probit on y
            ys = std(y)
            a = brentq(lambda a_: norm.cdf(a_ + 1.0 * ys).mean() - rate, -30, 30)
            pi = norm.cdf(a + 1.0 * ys)
        m = rng.random(n) < pi
        # pi-hat: logistic on (z, z^2, + 6 noise columns): the noise columns give MCAR its spurious spread
        Xp = np.column_stack([z, z ** 2, rng.normal(size=(n, 6))])
        ph = np.clip(LogisticRegression(C=0.1, max_iter=500).fit(Xp, m.astype(int)).predict_proba(Xp)[:, 1], 1e-4, 1 - 1e-4)
        o = ~m
        weights = {"unweighted": np.ones(o.sum()), "E65 pi-hat": ph[o], "1/(1-pi-hat)": ncap(1 / (1 - ph[o])), "odds pi-hat": ncap(ph[o] / (1 - ph[o]))}
        if mechanism == "self":
            pt = np.clip(pi[o], 1e-6, 1 - 1e-6)
            weights["odds TRUE pi(y) (oracle)"] = ncap(pt / (1 - pt))
        for model, degree in (("flexible (cubic, well specified)", 3), ("misspecified (linear)", 1)):
            Fo, Fm = feats(z[o], degree), feats(z[m], degree)
            for name, w in weights.items():
                pred = Fm @ wls(Fo, y[o], w)
                # truth on the missing cells: their own y (self-masking shifts it away from mu)
                res.setdefault((model, name), []).append((np.mean((pred - y[m]) ** 2), np.mean(pred - y[m])))
    print(f"-- {mechanism}, {int(rate * 100)}% missing, n={n}")
    for (model, name), v in res.items():
        v = np.array(v)
        print(f"   {model:34s} {name:26s} MSE on missing {v[:, 0].mean():.3f} ({v[:, 0].std() / np.sqrt(len(v)):.3f})   signed bias {v[:, 1].mean():+.3f}")


for mech, rate in (("MAR", 0.6), ("MAR", 0.8), ("MCAR", 0.6), ("MCAR", 0.8), ("self", 0.6)):
    run(mech, rate)
print("(noise floor of the MSE under MAR/MCAR: 0.25)")
