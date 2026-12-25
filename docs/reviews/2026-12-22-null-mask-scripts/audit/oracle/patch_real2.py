import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
old = '''    fills["sup_m1"] = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(ctx[mis_tr][:, others], xs[mis_tr, j]).predict(ctx[mis_te][:, others])
'''
new = '''    bags = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    sup = np.zeros(len(mis_te))
    fm = np.arange(len(mis_tr)) % 3
    rng.shuffle(fm)
    for f in range(bags):
        keep = mis_tr[fm != f] if bags > 1 else mis_tr
        sup += HistGradientBoostingRegressor(random_state=seed, **HGB).fit(ctx[keep][:, others], xs[keep, j]).predict(ctx[mis_te][:, others]) / bags
    fills["sup_m1"] = sup
'''
assert old in s; s = s.replace(old, new)
old = '''variants = {
    "marf_60nan": family(complete, set(), 0.6, (1.5,))[0][1.5][features].isna().to_numpy(),
'''
new = '''variants = {
    **({"marf_60nan": family(complete, set(), 0.6, (1.5,))[0][1.5][features].isna().to_numpy()} if base == "kc2" else {}),
'''
assert old in s; s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s); print("patched")
