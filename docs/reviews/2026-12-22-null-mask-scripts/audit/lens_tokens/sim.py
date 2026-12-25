"""Lens: token shape. Three small checks, CPU, numpy/sklearn only."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

rng = np.random.default_rng(0)

print("== A. P(a training row has the all-[MASK] test shape) when S is drawn independently of M")
print("   row rate q ~ U(0.15, 0.75) per cell (B2's range), g = number of real gaps in the row: E[q^g]")
qs = rng.uniform(0.15, 0.75, 2_000_000)
for d, miss in [(10, 0.2), (10, 0.6), (20, 0.2), (20, 0.6), (20, 0.8), (57, 0.6)]:
    g = round(d * miss)
    print(f"   d={d:3d} missing={miss:.0%} g={g:3d}  P(S contains every gap) = {np.mean(qs ** g):.2e}")

print("== A2. K random [MASK]/[NULL] partitions of the gaps: passes until every gap was [MASK] at least once (prob 0.99)")
for q in (0.15, 0.45, 0.75):
    for g in (4, 12, 34):
        # P(all g gaps covered in K passes) = (1-(1-q)^K)^g >= 0.99
        K = 1
        while (1 - (1 - q) ** K) ** g < 0.99:
            K += 1
        print(f"   q={q:.2f} gaps={g:3d}: K={K:3d} passes; mean passes in which a given gap is read = {q*K:.1f}")

print("== B. Loss weights that are a function of the value head's own context")


def sig(z):
    return 1 / (1 + np.exp(-z))


def one(mech, slope, n=4000, seed=0):
    r = np.random.default_rng(seed)
    x1 = r.normal(size=n)
    x2 = np.sin(2 * x1) + 0.5 * x1 + 0.5 * r.normal(size=n)
    driver = x1 if mech == "mar" else (x2 - x2.mean()) / x2.std()
    # intercept set so that about 60% of x2 is missing
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sig(mid + slope * driver).mean() < 0.6:
            lo = mid
        else:
            hi = mid
    m = r.random(n) < sig(lo + slope * driver)
    obs = ~m
    c = x1[:, None]
    pi = LogisticRegression(C=1e3).fit(c, m).predict_proba(c)[:, 1]  # pi-hat(context), as the proposal's head
    w_ipw = np.clip(1 / (1 - pi), None, 20)[obs]  # the proposal's 1/(1-pi), clipped
    w_odds = np.clip(pi / (1 - pi), None, 20)[obs]  # the density ratio missing/observed (Shannon et al.)
    out = {}
    for name, make in (("linear", LinearRegression), ("flexible", lambda: HistGradientBoostingRegressor(max_iter=200, random_state=0))):
        for wn, w in (("none", None), ("1/(1-pi)", w_ipw), ("pi/(1-pi)", w_odds)):
            f = make().fit(c[obs], x2[obs], sample_weight=w)
            e = f.predict(c[m]) - x2[m]
            out[(name, wn)] = (np.sqrt(np.mean(e**2)), np.mean(e))
    ess = w_ipw.sum() ** 2 / (w_ipw**2).sum() / obs.sum()
    ess_o = w_odds.sum() ** 2 / (w_odds**2).sum() / obs.sum()
    return out, ess, ess_o


for mech, slope in (("mcar", 0.0), ("mar", 1.5), ("mar", 3.0), ("self", 1.5), ("self", 3.0)):
    runs = [one("mar" if mech == "mcar" else mech, slope, seed=s) for s in range(30)]
    keys = runs[0][0].keys()
    print(f"   mechanism={mech} slope={slope}: 60% of x2 missing; ESS share of observed rows: 1/(1-pi) {np.mean([r[1] for r in runs]):.2f}, pi/(1-pi) {np.mean([r[2] for r in runs]):.2f}")
    for k in keys:
        rm = np.array([r[0][k][0] for r in runs])
        bi = np.array([r[0][k][1] for r in runs])
        print(f"      {k[0]:8s} weights {k[1]:10s} RMSE on the gaps {rm.mean():.4f} (sd over 30 draws {rm.std():.4f})  signed bias {bi.mean():+.4f}")

print("== C. What a BCE head at [MASK] positions is trained to output when gaps and observed cells enter S at different rates")
print("   target = pi*q_gap / (pi*q_gap + (1-pi)*q_obs)")
for pi in (0.2, 0.6, 0.8):
    for q_gap, q_obs in ((0.45, 0.45), (1.0, 0.45), (0.0, 0.45), (0.2, 0.6)):
        t = pi * q_gap / (pi * q_gap + (1 - pi) * q_obs)
        print(f"   pi={pi:.1f} q_gap={q_gap:.2f} q_obs={q_obs:.2f} -> head's target {t:.3f}")
