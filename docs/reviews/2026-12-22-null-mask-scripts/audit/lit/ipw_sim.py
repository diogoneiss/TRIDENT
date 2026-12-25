"""Toy check of loss-IPW for imputation: ESS at high missing rates, well- vs mis-specified model,
MAR vs self-masking MNAR. CPU, seconds."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor

rng = np.random.default_rng(0)

def intercept(z, slope, rate):
    return brentq(lambda a: expit(a + slope * z).mean() - rate, -40, 40)

def ess(w):
    return w.sum() ** 2 / (w ** 2).sum() / len(w)

print("== Kish ESS fraction of the OBSERVED cells (true propensities; z~N(0,1) driver)")
print("rate slope | ESS odds  ESS 1/(1-pi) | clipped@p95: odds  1/(1-pi) | max/median odds")
z = rng.standard_normal(400_000)
for rate in (0.3, 0.6, 0.8):
    for slope in (0.0, 1.0, 2.0, 3.0):
        a = intercept(z, slope, rate)
        pi = expit(a + slope * z)                 # P(missing)
        obs = rng.random(len(z)) > pi
        odds = pi[obs] / (1 - pi[obs]); ipw = 1 / (1 - pi[obs])
        c = lambda w: np.minimum(w, np.quantile(w, 0.95))
        print(f"{rate:.1f}  {slope:.1f}  | {ess(odds):.3f}     {ess(ipw):.3f}        | {ess(c(odds)):.3f}  {ess(c(ipw)):.3f} | {odds.max()/np.median(odds):9.1f}")

def run(mech, rate, slope, n=4000, reps=40):
    out = {}
    for rep in range(reps):
        r = np.random.default_rng(1000 + rep)
        x1 = r.standard_normal(n)
        x2 = 0.5 * x1 ** 2 + x1 + 0.5 * r.standard_normal(n)     # nonlinear truth
        drv = x1 if mech == "MAR" else (x2 - x2.mean()) / x2.std()
        a = intercept(drv, slope, rate)
        miss = r.random(n) < expit(a + slope * drv)
        X = x1[:, None]
        # propensity from what is observable (x1 only), as an estimated head would have
        ph = LogisticRegression(C=1.0).fit(X, miss).predict_proba(X)[:, 1]
        ph = np.clip(ph, 1e-3, 1 - 1e-3)
        o = ~miss
        ws = {"none": np.ones(o.sum()),
              "odds": ph[o] / (1 - ph[o]),
              "1/(1-pi)": 1 / (1 - ph[o])}
        for wn, w in ws.items():
            w = np.minimum(w, np.quantile(w, 0.95)); w = w / w.mean()
            for mn, mk in (("linear", lambda: LinearRegression()),
                           ("flexible", lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1))):
                m = mk().fit(X[o], x2[o], sample_weight=w)
                p = m.predict(X[miss])
                out.setdefault((mn, wn), []).append((np.sqrt(np.mean((p - x2[miss]) ** 2)), np.mean(p - x2[miss])))
    return {k: np.mean(v, axis=0) for k, v in out.items()}

print("\n== RMSE on the truly missing cells (bias in brackets); n=4000, 40 reps, weights clipped at p95")
for mech in ("MAR", "SELF-MNAR"):
    for rate in (0.3, 0.6, 0.8):
        res = run(mech, rate, 2.0)
        line = f"{mech:9s} rate={rate} slope=2 | "
        for mn in ("linear", "flexible"):
            line += mn + ": " + "  ".join(f"{wn} {res[(mn, wn)][0]:.3f}[{res[(mn, wn)][1]:+.2f}]" for wn in ("none", "odds", "1/(1-pi)")) + " | "
        print(line)
