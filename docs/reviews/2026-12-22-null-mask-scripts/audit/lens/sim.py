"""Two simulations for the headroom / evaluation-validity lens. CPU, seconds.

1. Oracle headroom of a self-masking correction under the repo's probit generator
   (datasets/generate_mnar.py: weights Phi(slope*z), exactly round(n*pct) cells per column, no replacement).
   y = sqrt(R2)*f + sqrt(1-R2)*e, f always observed (optimistic for the correction: real covariates are 60% hidden).
   cc     = least squares fitted on the OBSERVED rows (what a masked-reconstruction loss on observed cells targets)
   oracle = least squares fitted on the HIDDEN rows themselves (best linear predictor for the scored M=1 cells)
   Also: the same two predictors scored on OBSERVED cells (the population MIMIC natural scores).
2. What a 1-seed smoke test can detect under docs/exploration/README.md's keep rule
   (median gain >= 1% and no variant more than 3% worse), for assumed per-variant paired-noise SDs.
"""
import numpy as np
from scipy.stats import norm, wilcoxon

rng = np.random.default_rng(0)

def probit_hide(z, pct, slope, rng):
    w = norm.cdf(slope * z)
    hidden = rng.choice(len(z), size=int(round(len(z) * pct)), replace=False, p=w / w.sum())
    m = np.zeros(len(z), bool); m[hidden] = True
    return m

def fit(f, y):
    A = np.column_stack([np.ones_like(f), f]); return np.linalg.lstsq(A, y, rcond=None)[0]

def rmse(c, f, y):
    return float(np.sqrt(np.mean((y - c[0] - c[1] * f) ** 2)))

print("== 1. probit self-masking: oracle headroom on the scored (hidden) cells, n=20000, 20 reps")
print("slope pct  R2   shift(hid-obs,z)  rmse_cc_hid rmse_or_hid gain%   | on OBSERVED cells: rmse_cc rmse_or penalty%")
for slope in (0.5, 2.0):
    for pct in (0.6,):
        for R2 in (0.0, 0.3, 0.6, 0.9):
            rows = []
            for _ in range(20):
                n = 20000
                f = rng.normal(size=n); e = rng.normal(size=n)
                y = np.sqrt(R2) * f + np.sqrt(1 - R2) * e
                z = (y - y.mean()) / y.std()
                m = probit_hide(z, pct, slope, rng)
                cc, orc = fit(f[~m], y[~m]), fit(f[m], y[m])
                rows.append((z[m].mean() - z[~m].mean(), rmse(cc, f[m], y[m]), rmse(orc, f[m], y[m]),
                             rmse(cc, f[~m], y[~m]), rmse(orc, f[~m], y[~m])))
            s, a, b, c, d = np.mean(rows, axis=0)
            print(f"{slope:4.1f} {pct:.1f} {R2:.1f}   {s:+.3f}            {a:.4f}      {b:.4f}     {100*(b/a-1):+.2f}   |"
                  f"                    {c:.4f}  {d:.4f}  {100*(d/c-1):+.2f}")

print()
print("== 2. keep rule on a 1-seed smoke test (median gain >= 1%, no variant > 3% worse); 20000 reps")
print("   noise: per-variant paired relative difference ~ N(effect, sd); 'kc2-like' variants get sd_big")
def power(n_var, n_big, sd, sd_big, effect, reps=20000):
    sds = np.array([sd_big] * n_big + [sd] * (n_var - n_big))
    d = rng.normal(loc=effect, scale=sds, size=(reps, n_var))  # negative = better
    keep = (np.median(d, axis=1) <= -1.0) & (d.max(axis=1) <= 3.0)
    med_only = np.median(d, axis=1) <= -1.0
    return keep.mean(), med_only.mean(), np.std(np.median(d, axis=1))
for n_var, n_big in ((8, 2), (12, 2), (4, 1)):
    for sd, sd_big in ((1.0, 5.0), (2.0, 8.0)):
        for effect in (0.0, -1.0, -2.0, -3.0):
            k, mo, se = power(n_var, n_big, sd, sd_big, effect)
            print(f"variants {n_var:2d} ({n_big} kc2-like) sd {sd:.0f}%/{sd_big:.0f}%  true effect {effect:+.0f}%:"
                  f"  P(keep) {k:.2f}   P(median<=-1%) {mo:.2f}   SE(median) {se:.2f}%")

print()
print("== 3. Wilcoxon signed-rank, two-sided, exact: smallest p and how many wrong signs are tolerated")
from itertools import product
for n in (4, 6, 8, 12):
    ranks = np.arange(1, n + 1)
    # exact null distribution of W+ 
    dist = np.zeros(ranks.sum() + 1)
    for signs in product((0, 1), repeat=n):
        dist[int(np.dot(signs, ranks))] += 1
    dist /= dist.sum()
    cdf = np.cumsum(dist)
    pmin = 2 * cdf[0]
    wcrit = max([w for w in range(len(cdf)) if 2 * cdf[w] < 0.05], default=None)
    print(f"n={n:2d}: min two-sided p = {pmin:.4f}; largest W- with p<0.05: {wcrit}")
