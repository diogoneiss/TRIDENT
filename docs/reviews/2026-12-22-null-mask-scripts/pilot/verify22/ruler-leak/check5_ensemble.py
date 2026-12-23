"""How much of the ruler's margin is the averaging of 5 streams: single streams and partial means, all on the 3,500 rows."""
import itertools
import numpy as np, pandas as pd
from stats import *

FEATS = ["date", "day", "period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
_cache = {}
def z(variant, fold):
    k = (variant, fold)
    if k not in _cache:
        p = OUT / "streams" / f"{variant}_f{fold}.npz"
        _cache[k] = dict(np.load(p)) if p.exists() else None
    return _cache[k]

def from_answer(pick):
    """pick(npz) -> raw-unit answers at the ledger's numerical induced cells."""
    def get(variant, seed, fold):
        d = z(variant, fold)
        if d is None:
            return None
        ans = pick(d); col = d["col"]; imputed = np.empty(len(ans))
        for j in np.unique(col):
            m = col == j
            s, i = np.polyfit(d["truth"][m], d["scaled"][m], 1)
            imputed[m] = s * ans[m] + i
        f = pd.DataFrame({"row": d["row"], "column": np.array(FEATS)[col], "actual": d["scaled"], "imputed": imputed})
        return f[f["column"].isin(MECH)].reset_index(drop=True)
    return get

mean_of = lambda idx: from_answer(lambda d: d["per"][list(idx)].mean(0))
S3 = ("all", "partner_missing", "partner_seen")
have = [(v, f) for v, _ in VARIANTS for f in range(1, 6) if z(v, f) is not None]
print("folds recomputed:", len(have), "of 20")

print("\n### sanity: my mean of 5 vs null(cw) must equal the stored chain5 read")
contrast("my mean5 vs null(cw)", mean_of(range(5)), L("pilot-null"), subsets=S3)
contrast("my mean5 vs stored chain5", mean_of(range(5)), L("pilot-chain5"))
contrast("my b0t vs stored b0t", from_answer(lambda d: d["b0t"]), L("pilot-b0t"))

print("\n### each single stream (what a one-realisation ruler would have read) vs null(cw)")
for s in range(5):
    contrast(f"stream {s} vs null(cw)", mean_of([s]), L("pilot-null"), subsets=("all", "partner_missing"))

print("\n### mean of 5 against a single stream, same fits otherwise (log-ratio averaged over the 5 streams per fold)")
def avg_contrast(name, k, subsets=S3):
    combos = list(itertools.combinations(range(5), k))
    for sub in subsets:
        res = {}
        for label, vs in (("mech", MECHV), ("twin", TWINV)):
            acc = {}
            for c in combos:
                for key, val in fold_logratio(mean_of(range(5)), mean_of(c), vs, sub).items():
                    acc.setdefault(key, []).append(val)
            res[label] = {key: float(np.mean(v)) for key, v in acc.items()}
        keys = sorted(set(res["mech"]) & set(res["twin"]))
        print(f"{name} | {sub} | n={len(res['mech'])} mech {fmt(list(res['mech'].values()))} | twin {fmt(list(res['twin'].values()))} | net {fmt([res['mech'][k_] - res['twin'][k_] for k_ in keys])}")
for k in (1, 2, 3, 4):
    avg_contrast(f"mean5 vs mean of {k}", k, subsets=S3 if k == 1 else ("all",))

print("\n### single stream vs single-pass trees (b0t): chain effect without the 5-stream mean")
for s in range(5):
    contrast(f"stream {s} vs b0t", mean_of([s]), L("pilot-b0t"))
print("\n### spread of the single-stream fold RMSE around the 5-mean")
rows = []
for variant, seed in VARIANTS:
    for fold in range(1, 6):
        if z(variant, fold) is None: continue
        r5 = mean_of(range(5))(variant, seed, fold); e5 = rmse(r5["imputed"] - r5["actual"])
        singles = [rmse((lambda f: f["imputed"] - f["actual"])(mean_of([s])(variant, seed, fold))) for s in range(5)]
        rows.append((variant, fold, e5, min(singles), max(singles), np.mean(singles)))
        print(f"{variant} f{fold}: mean5 {e5:.4f} | singles min {min(singles):.4f} max {max(singles):.4f} mean {np.mean(singles):.4f} | range/mean {(max(singles)-min(singles))/np.mean(singles):.1%} | mean5 vs mean single {e5/np.mean(singles)-1:+.1%}")
