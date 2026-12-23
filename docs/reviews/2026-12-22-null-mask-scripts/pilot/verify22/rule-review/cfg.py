import json, sys, glob, os
root = sys.argv[1]
def load(e, v, s):
    p = glob.glob(f"{root}/{e}/{v}_s{s}/results/{v}/*/hyperparameters.json")
    return json.load(open(p[0], encoding="utf-8")) if p else None
def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict): out |= flat(v, pre + k + ".")
        else: out[pre + k] = v
    return out
ref = flat(load("pilot-b2", "elec5kp_nsc2p0_s21_60nan", 21))
print("n keys", len(ref))
for e in ("pilot-b2", "pilot-null"):
    for sl in ("2p0", "0p0"):
        for s in (21, 22):
            h = load(e, f"elec5kp_nsc{sl}_s{s}_60nan", s)
            if h is None: print(e, sl, s, "NO hyperparameters.json"); continue
            h = flat(h)
            diff = {k: (ref.get(k), h.get(k)) for k in set(ref) | set(h) if ref.get(k) != h.get(k)}
            print(e, sl, s, "diff vs b2 nsc2p0 s21:", diff)
print({k: v for k, v in ref.items() if any(t in k.lower() for t in ("epoch", "seed", "fold", "gap", "mask", "column_wise", "lr", "batch"))})
