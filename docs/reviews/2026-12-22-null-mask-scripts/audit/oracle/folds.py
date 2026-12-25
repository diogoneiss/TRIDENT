import json, sys, os, numpy as np, pandas as pd
for base in ("spambase", "kc2"):
    df = pd.DataFrame(json.load(open(os.path.join(sys.argv[1], f"real_{base}.json"))))
    for variant, g in df.groupby("variant"):
        out = {}
        for (seed, fold), h in g.groupby(["seed", "fold"]):
            n = h["n"].sum()
            rm = {k: np.sqrt(sum(d[k] for d in h["sse"]) / n) for k in h["sse"].iloc[0]}
            for k in ("sup_m1", "const", "est_pat"):
                out.setdefault(k, []).append(rm[k] / rm["hgb"] - 1)
        print(base, variant, {k: (f"median {np.median(v):+.1%}", [f"{x:+.1%}" for x in v][:5]) for k, v in out.items()})
