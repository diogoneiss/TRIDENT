"""One model per column (stream 0, 13th sweep only) against the 10-sweep mean of the same stream, the 5-stream mean, b0t and null."""
import numpy as np, pandas as pd
import check5_ensemble as c5
from stats import *
import io, contextlib

def last(variant, seed, fold):
    p = OUT / "last" / f"{variant}_f{fold}.npz"
    d = c5.z(variant, fold)
    if not p.exists() or d is None:
        return None
    ans = np.load(p)["last"]; col = d["col"]; imputed = np.empty(len(ans))
    for j in np.unique(col):
        m = col == j
        s, i = np.polyfit(d["truth"][m], d["scaled"][m], 1)
        imputed[m] = s * ans[m] + i
    f = pd.DataFrame({"row": d["row"], "column": np.array(c5.FEATS)[col], "actual": d["scaled"], "imputed": imputed})
    return f[f["column"].isin(MECH)].reset_index(drop=True)

S3 = ("all", "partner_missing", "partner_seen")
print("### single sweep (1 fit per column) of stream 0")
contrast("last sweep vs null(cw)", last, L("pilot-null"), subsets=S3)
contrast("last sweep vs b0t", last, L("pilot-b0t"))
contrast("stream0 (10 sweeps) vs last sweep", c5.mean_of([0]), last, subsets=S3)
contrast("mean5 (50 fits) vs last sweep (1 fit)", c5.mean_of(range(5)), last, subsets=S3)
