import numpy as np
from common import *
for variant, seed in VARIANTS:
    cf, vf = load(variant); feats = [c for c in cf.columns if c != "class"]
    G = vf[feats].isna().to_numpy()
    lo, hi = 10**9, 0
    for tr, va, te in my_folds(vf["class"].to_numpy(), seed):
        n = (~G[tr]).sum(0); lo, hi = min(lo, n.min()), max(hi, n.max())
    print(variant, "training rows with the target column observed, per column and fold: min", lo, "max", hi, "| chain fits on ~80% of them:", round(lo * .8), "-", round(hi * .8))
