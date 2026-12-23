"""Stream 0's LAST sweep alone (keep=1): one model per column, no averaging over sweeps. Same rng seed as stream 0,
so it is the 13th sweep's prediction of the stream whose 10-sweep mean is in streams/*.npz."""
import sys, time
import numpy as np
from common import *
sys.path.insert(0, str(REPO / "docs/reviews/2026-12-22-null-mask-scripts"))
from nsc_odds_analogue import chain  # noqa
(OUT / "last").mkdir(exist_ok=True)
for variant, seed in [v for v in VARIANTS if v[1] == int(sys.argv[1])]:
    cf, vf = load(variant); feats = [c for c in cf.columns if c != "class"]
    C = cf[feats].to_numpy(float); G = vf[feats].isna().to_numpy()
    folds = my_folds(vf["class"].to_numpy(), seed)
    for fold in range(1, 6):
        out = OUT / "last" / f"{variant}_f{fold}.npz"
        if out.exists(): continue
        tr, va, te = folds[fold - 1]
        train = np.zeros(len(C), bool); train[tr] = True
        L = ledger("pilot-b2", variant, seed, fold)
        x = L[(L["population"] == "induced") & (L["kind"] == "numerical")]
        ar = te[x["row"].to_numpy()]; ac = np.array([feats.index(c) for c in x["column"]])
        t0 = time.time()
        one = chain(C, G, train, np.random.default_rng([seed, fold, 0]), sweeps=13, keep=1)
        full = np.column_stack([one[j] for j in range(len(feats))])
        np.savez(out, last=full[ar, ac])
        print(variant, fold, f"{time.time()-t0:.0f}s", flush=True)
