import json, os, sys, numpy as np
from collections import defaultdict
res = json.load(open(os.path.join(sys.argv[1], "res_main.json")))
g = defaultdict(list)
for r in res: g[(r["mech"], r["pct"])].append(r)
print("bayes vs lim_sel by full-context R2 tier (low<0.4, mid, high>=0.7); const vs hgb by tier")
for k in sorted(g):
    if k[0] != "probit": continue
    out = []
    for t in ("low", "mid", "high"):
        v = np.mean([r["rmse_tier"][f"bayes|{t}"]/r["rmse_tier"][f"lim_sel|{t}"]-1 for r in g[k] if f"bayes|{t}" in r["rmse_tier"]])
        c = np.mean([r["rmse_tier"][f"const|{t}"]/r["rmse_tier"][f"hgb|{t}"]-1 for r in g[k] if f"const|{t}" in r["rmse_tier"]])
        out.append(f"{t}: bayes/lim_sel {v:+.1%}, const/hgb {c:+.1%}")
    print(k, " | ".join(out))
