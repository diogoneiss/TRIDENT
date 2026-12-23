import sys, numpy as np, pandas as pd
from scipy.stats import t as tdist
C = pd.read_pickle(sys.argv[1])
def nbse(d):
    d = np.asarray(d, float); return d.mean(), np.sqrt((1/len(d)+0.25)*d.var(ddof=1))
# mean over columns of |column bias|, averaged over folds, partner-missing cells
for slope in ("2p0", "0p0"):
    for sub, name in ((True, "pm"), (False, "ps")):
        f = C[(C.slope == slope) & (C.pm == sub)]
        out = {}
        for arm in ("b2", "null", "b0t", "chain5"):
            per = f.groupby(["draw", "fold", "column"]).apply(lambda g: abs(float((g[arm]-g["actual"]).mean())), include_groups=False)
            out[arm] = round(float(per.groupby(["draw", "fold"]).mean().mean()), 3)
        print(slope, name, "abs bias (mean over columns, then folds):", out)
def lr(arm, ref, slope, sub=None):
    f = C[C.slope == slope]
    if sub is not None: f = f[f.pm == sub]
    return f.groupby(["draw", "fold"]).apply(lambda g: np.log(np.sqrt(((g[arm]-g["actual"])**2).mean())/np.sqrt(((g[ref]-g["actual"])**2).mean())), include_groups=False)
half = lr("chain5", "null", "2p0").mean()/2
for arm, ref in (("null", "b2"), ("chain5", "null"), ("b0t", "null")):
    m, se = nbse(lr(arm, ref, "2p0"))
    print(f"{arm} vs {ref} mech: NB SE {se:.4f} log units; a candidate with this SE and true effect 0 clears the half-gap point bar ({np.expm1(half):+.2%}) with prob {tdist.cdf(half/se, 9):.3f}; true effect = half gap: 0.50; true = full gap: {tdist.cdf(-half/se, 9):.3f}")
# b0t against the bar: how much of the gap do one-pass trees close?
b = lr("b0t", "null", "2p0"); g = lr("chain5", "null", "2p0")
print("b0t closes", f"{b.mean()/g.mean():.0%}", "of the gap; b0t partner-seen vs null:", f"{np.expm1(lr('b0t','null','2p0',False).mean()):+.1%}")
# heavy-tail: kurtosis of scored truths per column
from scipy.stats import kurtosis
print({c: round(float(kurtosis(C[(C.slope=='2p0')&(C.column==c)]['actual'])),1) for c in C.column.unique()})
# W1 on twin chain5 vs b0t not recomputed
# two-sided 'partner seen unchanged' for the ruler itself and for b0t
for arm in ("chain5", "b0t"):
    d = lr(arm, "null", "2p0", False); m, se = nbse(d); h = tdist.ppf(0.975, 9)*se
    print(arm, "partner seen vs null mech:", f"{np.expm1(m):+.1%} [{np.expm1(m-h):+.1%}, {np.expm1(m+h):+.1%}]")
