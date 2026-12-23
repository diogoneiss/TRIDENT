"""Leak test by intervention: same rng seed, corrupt what the ruler must not use, compare predictions bit for bit."""
import sys, time
import numpy as np
from common import *
sys.path.insert(0, str(REPO / "docs/reviews/2026-12-22-null-mask-scripts"))
from nsc_odds_analogue import KW, chain  # noqa
from sklearn.ensemble import HistGradientBoostingRegressor

variant, seed, fold = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cf, vf = load(variant)
feats = [c for c in cf.columns if c != "class"]
C = cf[feats].to_numpy(float); G = vf[feats].isna().to_numpy()
tr, va, te = my_folds(vf["class"].to_numpy(), seed)[fold - 1]
train = np.zeros(len(C), bool); train[tr] = True
d = len(feats)

def b0t(Z):
    obs = np.where(G, np.nan, Z); flags = G.astype(float); out = np.zeros_like(Z)
    for j in range(d):
        others = [c for c in range(d) if c != j]
        X = np.hstack([obs[:, others], flags[:, others]])
        fit = np.where(train & ~G[:, j])[0]
        out[G[:, j], j] = HistGradientBoostingRegressor(**KW).fit(X[fit], Z[fit, j]).predict(X[G[:, j]])
    return out

def run(Z):
    one = chain(Z, G, train, np.random.default_rng([seed, fold, 0]))
    return np.column_stack([one[j] for j in range(d)]), b0t(Z)

rng = np.random.default_rng(12345)
t0 = time.time()
base_c, base_b = run(C)
print(f"baseline done {time.time()-t0:.0f}s", flush=True)

# (1) hidden truths: every gap cell of the complete table replaced by NaN (any use would propagate NaN or crash)
Z1 = C.copy(); Z1[G] = np.nan
try:
    c1, b1 = run(Z1)
    print("gaps->NaN in complete table: chain max|diff| on ALL gap cells =", np.nanmax(np.abs(c1 - base_c)[G]), "| any NaN:", bool(np.isnan(c1[G]).any()),
          "| b0t max|diff| =", np.nanmax(np.abs(b1 - base_b)[G]), "| identical arrays:", np.array_equal(c1, base_c), np.array_equal(b1, base_b))
except Exception as e:
    print("gaps->NaN: EXCEPTION", repr(e))
# (1b) gaps replaced by huge garbage
Z1b = C.copy(); Z1b[G] = rng.normal(1e6, 1e6, size=int(G.sum()))
c1b, b1b = run(Z1b)
print("gaps->garbage: identical arrays chain/b0t:", np.array_equal(c1b, base_c), np.array_equal(b1b, base_b))

# (2) validation rows' observed cells + half of the test rows' observed cells scrambled (gap mask untouched)
Z2 = C.copy()
half = te[rng.random(len(te)) < 0.5]
touched = np.concatenate([va, half])
Z2[touched] = rng.normal(0, 1e3, size=(len(touched), d))
c2, b2 = run(Z2)
keep_te = np.setdiff1d(te, half)
print(f"validation rows ({len(va)}) and {len(half)} test rows scrambled everywhere:")
print("   untouched test rows, gap cells: chain identical:", np.array_equal(c2[keep_te][G[keep_te]], base_c[keep_te][G[keep_te]]),
      "| b0t identical:", np.array_equal(b2[keep_te][G[keep_te]], base_b[keep_te][G[keep_te]]))
print("   train rows, gap cells: chain identical:", np.array_equal(c2[tr][G[tr]], base_c[tr][G[tr]]))
print("   scrambled test rows, gap cells: chain identical (expected False, their inputs changed):", np.array_equal(c2[half][G[half]], base_c[half][G[half]]))

# (3) positive control: change ONE training row's observed cells -> predictions must move (the test can detect dependence)
Z3 = C.copy(); Z3[tr[:50]] = Z3[tr[:50]] * 1.5 + 0.1
c3, b3 = run(Z3)
print("positive control (50 train rows altered): chain identical on test gaps:", np.array_equal(c3[te][G[te]], base_c[te][G[te]]),
      "| max|diff|:", float(np.abs(c3 - base_c)[te][G[te]].max()))
# (4) the class label is not an argument of chain() or the b0t block at all (only of the fold splitter).
print(f"total {time.time()-t0:.0f}s")
