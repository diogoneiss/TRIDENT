"""Lens: token shape. Small checks, CPU, numpy only."""
import numpy as np

rng = np.random.default_rng(0)
print("== A. P(a training row has the all-[MASK] test shape) when S is drawn independently of M", flush=True)
qs = rng.uniform(0.15, 0.75, 1_000_000)
for d, miss in [(10, 0.2), (10, 0.6), (20, 0.2), (20, 0.6), (20, 0.8), (57, 0.6)]:
    g = round(d * miss)
    print(f"   d={d:3d} missing={miss:.0%} g={g:3d}  E[q^g], q~U(0.15,0.75) = {np.mean(qs ** g):.2e}")
print("== A2. K random [MASK]/[NULL] partitions: passes until every gap of a row was [MASK] at least once (prob 0.99)")
for q in (0.15, 0.45, 0.75):
    for g in (4, 12, 34):
        K = 1
        while (1 - (1 - q) ** K) ** g < 0.99:
            K += 1
        print(f"   q={q:.2f} gaps={g:3d}: K={K:3d}")


def sig(z):
    return 1 / (1 + np.exp(-z))


def logistic_fit(x, y, steps=30):
    X = np.column_stack([np.ones_like(x), x])
    b = np.zeros(2)
    for _ in range(steps):
        p = sig(X @ b)
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        b += np.linalg.solve(H, X.T @ (y - p))
    return sig(X @ b)


def wfit_linear(x, y, w):
    X = np.column_stack([np.ones_like(x), x])
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def one(mech, slope, n=4000, seed=0, bins=30):
    r = np.random.default_rng(seed)
    x1 = r.normal(size=n)
    x2 = np.sin(2 * x1) + 0.5 * x1 + 0.5 * r.normal(size=n)
    driver = x1 if mech == "mar" else (x2 - x2.mean()) / x2.std()
    lo, hi = -10.0, 10.0
    for _ in range(50):  # intercept for 60% missing
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sig(mid + slope * driver).mean() < 0.6 else (lo, mid)
    m = r.random(n) < sig(lo + slope * driver)
    o = ~m
    pi = np.clip(logistic_fit(x1, m.astype(float)), 1e-4, 1 - 1e-4)  # pi-hat(context)
    weights = {"none": np.ones(n), "1/(1-pi)": np.clip(1 / (1 - pi), None, 20), "pi/(1-pi)": np.clip(pi / (1 - pi), None, 20)}
    edges = np.quantile(x1, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(edges, x1, side="right") - 1, 0, bins - 1)
    out = {}
    for wn, w in weights.items():
        beta = wfit_linear(x1[o], x2[o], w[o])
        e = beta[0] + beta[1] * x1[m] - x2[m]
        out[("linear", wn)] = (np.sqrt(np.mean(e**2)), e.mean())
        num = np.bincount(b[o], weights=w[o] * x2[o], minlength=bins)
        den = np.bincount(b[o], weights=w[o], minlength=bins)
        fill = np.where(den > 0, num / np.maximum(den, 1e-12), x2[o].mean())
        e = fill[b[m]] - x2[m]
        out[("binned", wn)] = (np.sqrt(np.mean(e**2)), e.mean())
    ess = {k: w[o].sum() ** 2 / (w[o] ** 2).sum() / o.sum() for k, w in weights.items()}
    return out, ess


print("== B. Loss weights that are a function of the value head's own context (x1); x2 60% missing; scored on the gaps", flush=True)
for mech, slope in (("mcar", 0.0), ("mar", 1.5), ("mar", 3.0), ("self", 1.5), ("self", 3.0)):
    runs = [one("mar" if mech == "mcar" else mech, slope, seed=s) for s in range(40)]
    print(f"   mechanism={mech} slope={slope}: ESS share of observed rows: 1/(1-pi) {np.mean([r[1]['1/(1-pi)'] for r in runs]):.2f}, pi/(1-pi) {np.mean([r[1]['pi/(1-pi)'] for r in runs]):.2f}")
    for k in runs[0][0]:
        rm = np.array([r[0][k][0] for r in runs]); bi = np.array([r[0][k][1] for r in runs])
        print(f"      {k[0]:7s} weights {k[1]:10s} RMSE on gaps {rm.mean():.4f} (sd {rm.std():.4f})  signed bias {bi.mean():+.4f}")

print("== C. BCE head's population target at a [MASK] position: pi*q_gap / (pi*q_gap + (1-pi)*q_obs)")
for pi in (0.2, 0.6, 0.8):
    print("   pi=%.1f: " % pi + "; ".join(f"q_gap={a:.2f},q_obs={b:.2f} -> {pi*a/(pi*a+(1-pi)*b):.3f}" for a, b in ((0.45, 0.45), (1.0, 0.45), (0.0, 0.45), (0.2, 0.6))))
