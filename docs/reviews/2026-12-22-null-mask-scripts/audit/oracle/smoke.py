import sys, time, json
sys.path.insert(0, sys.argv[1])
import sim
t=time.time()
r = sim.run_config("probit", 0.6, 0.5, 1, False, True)
print(time.time()-t)
print(json.dumps(r["rmse"], indent=0)); print(r["bias"])
for c in r["cols"]: print({k: (round(v,3) if isinstance(v,float) else v) for k,v in c.items()})
