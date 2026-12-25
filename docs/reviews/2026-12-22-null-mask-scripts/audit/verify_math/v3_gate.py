"""Null distribution of the free design's LR gate (threshold 10.83) under MCAR when implemented as specified for B2:
M=0 cells are a 0.5*(1-nu_i) subsample with weights 1/(0.5(1-nu_i)) and are predicted with extra context hidden; M=1 cells with the natural context.
Also power under self-masking and the within-line P-rule (same context law for both classes, no weights). HGB analogue, not B2."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

D, NTR, NVA = 6, 3000, 3000

def draw(rng, n, kind):
    f = rng.standard_normal((n, 1)); z = 0.7 * f + np.sqrt(.51) * rng.standard_normal((n, D))
    if kind == "skew":
        x = np.exp(0.75 * z); x = (x - np.exp(0.75**2 / 2)) / np.sqrt((np.exp(0.75**2) - 1) * np.exp(0.75**2))
        return x
    return z

def wlogit(u, y, w):
    """weighted logistic y ~ 1 + u by Newton; returns slope, weighted LL (sum), null weighted LL, sandwich z of slope."""
    X = np.column_stack([np.ones_like(u), (u - u.mean()) / (u.std() + 1e-12)]); b = np.array([np.log((w * y).sum() / (w * (1 - y)).sum()), 0.0])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b)); g = X.T @ (w * (y - p)); H = (X * (w * p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(H, g); b = b + step
        if np.abs(step).max() < 1e-10: break
    p = np.clip(1 / (1 + np.exp(-X @ b)), 1e-12, 1 - 1e-12); ll = (w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum()
    p0 = (w * y).sum() / w.sum(); ll0 = (w * (y * np.log(p0) + (1 - y) * np.log(1 - p0))).sum()
    H = (X * (w * p * (1 - p))[:, None]).T @ X; S = (X * (w * (y - p))[:, None]); V = np.linalg.inv(H) @ (S.T @ S) @ np.linalg.inv(H)
    return b[1] / (u.std() + 1e-12), ll, ll0, b[1] / np.sqrt(V[1, 1])

def rep(seed, kind, mech):
    rng = np.random.default_rng(seed)
    xtr, xva = draw(rng, NTR, kind), draw(rng, NVA, kind)
    def gaps(x):
        if mech == "mcar":
            return rng.random(x.shape) < 0.6
        b = np.quantile(norm.cdf(0.0 * x), .5)  # self-masking probit slope .5 at 60% (Bernoulli)
        from scipy.optimize import brentq
        a = brentq(lambda a: norm.cdf(0.5 * x + a).mean() - .6, -5, 5)
        return rng.random(x.shape) < norm.cdf(0.5 * x + a)
    mtr, mva = gaps(xtr), gaps(xva)
    out = []
    for j in range(D):
        oth = [k for k in range(D) if k != j]
        rows = np.where(~mtr[:, j])[0]
        Xs, ys = [], []
        for _ in range(2):   # B2-like row rule: extra hiding at U(.15,.75) per row
            c = np.where(mtr[rows][:, oth], np.nan, xtr[rows][:, oth]); p = rng.uniform(.15, .75, size=(len(rows), 1))
            c[rng.random(c.shape) < p] = np.nan; Xs.append(c); ys.append(xtr[rows, j])
        model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=20, random_state=seed).fit(np.vstack(Xs), np.concatenate(ys))
        nat = np.where(mva[:, oth], np.nan, xva[:, oth]); mu_nat = model.predict(nat)
        nu = mva.mean(axis=1); pr = 0.5 * (1 - nu)
        hide = (rng.random(mva.shape) < pr[:, None]) & ~mva            # draw_dynamic_mask (free design's extra pass)
        ext = nat.copy(); ext[hide[:, oth]] = np.nan; mu_ext = model.predict(ext)
        m1 = mva[:, j]; sel0 = hide[:, j]; all0 = ~m1
        # P-rule (within-line): S ~ Bern(.2) over all cells, gaps outside S stay visible as gaps (NaN either way for HGB), both classes share one context law
        S = rng.random(mva.shape) < 0.2; ps = nat.copy(); ps[S[:, oth]] = np.nan; mu_p = model.predict(ps); sj = S[:, j]
        def stat(u, y, w):
            b, ll, ll0, zs = wlogit(u, y.astype(float), w)
            return b, 2 * (ll - ll0), 2 * (ll - ll0) * len(u) / w.sum(), zs
        a = stat(mu_nat, m1, np.ones(NVA))                                                              # matched context, all cells, unweighted
        idx = m1 | sel0; w = np.where(m1, 1.0, 1 / pr)[idx]
        bwm = stat(mu_nat[idx], m1[idx], w)                                                             # weighted, matched context
        bum = stat(np.where(m1, mu_nat, mu_ext)[idx], m1[idx], np.ones(idx.sum()))                      # unweighted, mismatched context
        bwx = stat(np.where(m1, mu_nat, mu_ext)[idx], m1[idx], w)                                       # as specified: weighted + mismatched
        pr_ = stat(mu_p[sj], m1[sj], np.ones(sj.sum()))                                                 # within-line P-rule
        out.append([a[0], a[1], bwm[1], bwm[2], bwm[3], bum[0], bum[1], bwx[0], bwx[1], bwx[2], bwx[3], pr_[0], pr_[1], idx.sum(), sel0.sum()])
    return out

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    for kind in ("gauss", "skew"):
        for mech in ("mcar", "self"):
            R = np.array(Parallel(n_jobs=10)(delayed(rep)(1000 + s, kind, mech) for s in range(reps))).reshape(-1, 15)
            f = lambda c: (R[:, c] > 10.83).mean(); fz = lambda c: (np.abs(R[:, c]) > 3.29).mean()
            print(f"{kind:5s} {mech:4s} ({len(R)} column-tests; M=0 hidden cells/col ~{R[:,14].mean():.0f}, M=1 ~{(R[:,13]-R[:,14]).mean():.0f}):")
            print(f"   matched ctx, all cells, unweighted LR: fire {f(1):.3f}, mean slope {R[:,0].mean():+.3f}")
            print(f"   weights 1/(.5(1-nu)), matched ctx: weighted-sum LR fire {f(2):.3f}; '2n(mean ll diff)' form fire {f(3):.3f}; sandwich |z|>3.29 fire {fz(4):.3f}; mean LR {R[:,2].mean():.2f}")
            print(f"   unweighted, context mismatch (extra hiding at M=0 cells only): fire {f(6):.3f}, mean slope {R[:,5].mean():+.3f}, median LR {np.median(R[:,6]):.2f}")
            print(f"   AS SPECIFIED (weighted + mismatch): weighted-sum LR fire {f(8):.3f}; '2n' form fire {f(9):.3f}; sandwich fire {fz(10):.3f}; mean slope {R[:,7].mean():+.3f}")
            print(f"   within-line P-rule (S~Bern(.2) on all cells, one context law, no weights): fire {f(12):.3f}, mean slope {R[:,11].mean():+.3f}")
