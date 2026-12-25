import json, os, sys, numpy as np
from collections import defaultdict
here = sys.argv[1]
for name in ("main", "skew"):
    res = json.load(open(os.path.join(here, f"res_{name}.json")))
    g = defaultdict(list)
    for r in res: g[(r["mech"], r["slope"], r["pct"])].append(r)
    print(name, "| mech slope rate | bayes vs lim_sel | a_pat mean (sd over columns) | hgb/mean")
    for k in sorted(g):
        rs = g[k]
        bl = np.mean([r["rmse"]["bayes"]/r["rmse"]["lim_sel"]-1 for r in rs])
        ap = np.array([c["a_pat"] for r in rs for c in r["cols"]])
        sc = np.mean([r["rmse"]["hgb"]/r["rmse"]["mean"] for r in rs])
        print(k, f"{bl:+.1%}", f"{ap.mean():+.3f} ({ap.std():.3f})", f"{sc:.3f}")
