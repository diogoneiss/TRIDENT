import sys, traceback
sys.path.insert(0, sys.argv[1])
import sim
from joblib import Parallel, delayed
def go(mech, pct, slope, seed):
    try:
        sim.run_config(mech, pct, slope, seed, False, True); return ("ok", mech, pct, slope, seed, "")
    except Exception:
        return ("FAIL", mech, pct, slope, seed, traceback.format_exc(limit=-5))
cfg = [(m, p, s, seed) for (m, s) in (("cross", 2.0), ("probit", 0.5)) for p in (0.6, 0.8) for seed in (1,2,3,4,5)]
for r in Parallel(n_jobs=10)(delayed(go)(*c) for c in cfg):
    print(r[:5]); 
    if r[0]=="FAIL": print(r[5])
