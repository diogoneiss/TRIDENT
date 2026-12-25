"""Within-line go rule, lenient reading: kc2 >3% counts only if both seeds agree; control clause violated only if delta - 2*se > 1 (se = sd/sqrt(1): paired interval ~ +-2sd/ sqrt(10)*sqrt(10))."""
import numpy as np
rng = np.random.default_rng(7)
R = 400000
kc2 = np.array([0, 3, 5]); ctl = np.array([0, 1, 2]); targ = np.array([3, 4, 5, 6, 9, 10]); notkc2 = np.setdiff1d(np.arange(12), kc2)
def go(eff_t, eff_o, sd, sdk):
    sds = np.full(12, sd); sds[kc2] = sdk
    eff = np.full(12, eff_o); eff[targ] = eff_t; eff[ctl] = 0.0
    d = eff + sds * rng.standard_normal((2, R, 12))
    worse3 = ((d[0][:, notkc2] > 3).any(1), (d[1][:, notkc2] > 3).any(1)); kboth = ((d[0][:, kc2] > 3) & (d[1][:, kc2] > 3)).any(1)
    res = []
    for s in (0, 1):
        x = d[s]
        keep = (np.median(x, 1) <= -1) & ~worse3[s] & ~kboth
        tg = np.median(x[:, targ], 1) <= -2
        c = (x[:, ctl] - 2 * sds[ctl] <= 1).all(1)      # interval must exclude 1 to count as a violation
        res.append((keep, tg, c))
    same = ((d[0][:, targ] < 0) & (d[1][:, targ] < 0)).sum(1) >= 5
    k1, t1, c1 = res[0]; k2, t2, c2 = res[1]
    return k1.mean(), (k1 & t1 & c1).mean(), (k1 & t1 & c1 & k2 & t2 & c2 & same).mean()
for sd, sdk in [(1.0, 5.0), (1.5, 5.0), (2.0, 5.0), (1.0, 1.0)]:
    for lab, et, eo in [("null", 0, 0), ("targeted -2%, rest 0", -2, 0), ("targeted -3%, rest 0", -3, 0), ("targeted -4%, rest 0", -4, 0), ("targeted -4%, MAR/tmatch -1%", -4, -1)]:
        a, b, c = go(et, eo, sd, sdk)
        print(f"sd {sd}% (kc2 {sdk}%) {lab:30s}: keep rule on seed 11 {a:.3f} | seed 11 all clauses {b:.3f} | GO (both seeds) {c:.4f}")
