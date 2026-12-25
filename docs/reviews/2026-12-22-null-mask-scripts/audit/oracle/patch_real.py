import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
old = '''variants = {
    "probit_60nan": tilted(complete, 0.6)[features].isna().to_numpy(),
'''
new = '''from generate_mar_family import family  # noqa: E402  (pure; SEED 4060, slope 1.5 = <base>_marf_60nan)
variants = {
    "marf_60nan": family(complete, set(), 0.6, (1.5,))[0][1.5][features].isna().to_numpy(),
    "probit_60nan": tilted(complete, 0.6)[features].isna().to_numpy(),
'''
assert old in s; s = s.replace(old, new)
old = '''    fills["oracle_ab"] = '''
new = '''    fills["sup_m1"] = HistGradientBoostingRegressor(random_state=seed, **HGB).fit(ctx[mis_tr][:, others], xs[mis_tr, j]).predict(ctx[mis_te][:, others])
    fills["oracle_ab"] = '''
assert old in s; s = s.replace(old, new)
old = '''for k in ("const", "oracle_ab", "est_ab", "est_pat"):'''
new = '''for k in ("const", "sup_m1", "oracle_ab", "est_ab", "est_pat"):'''
assert old in s; s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s); print("patched")
