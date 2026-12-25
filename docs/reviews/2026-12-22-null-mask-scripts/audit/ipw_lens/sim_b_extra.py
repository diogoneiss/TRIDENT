import sys, numpy as np, pandas as pd
src = open(sys.argv[1], encoding="utf-8").read().split("rng = np.random.default_rng(404)")[0]
exec(src)
rng = np.random.default_rng(404)
cg_cat = set(open(sys.argv[4]).read().strip().split(","))
for base, path, cat in (("spambase", sys.argv[2], set()), ("credit-g", sys.argv[3], cg_cat)):
    complete = pd.read_csv(path)
    rows = rng.choice(len(complete), size=int(0.8 * len(complete)), replace=False)
    for pct in (0.2, 0.6):
        mar, control = family(complete, cat, pct)
        describe(f"{base} MCAR control {int(pct*100)}nan", control.iloc[rows], cat, 0.1)
        describe(f"{base} MAR slope 1.5 {int(pct*100)}nan", mar.iloc[rows], cat, 0.1)
