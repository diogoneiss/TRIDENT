import numpy as np
from scipy.stats import t
df = 9; q = t.ppf(0.975, df)
BAR = -3.73                      # clause 1: mean log-ratio vs null <= -0.0373
def probs(true_vs_null, se1, twin_true, se2):
    hw1, hw2 = q*se1, q*se2
    p1 = t.cdf((BAR - true_vs_null)/se1, df)                    # clause 1 passes (point estimate)
    p2 = t.cdf((0.995 - twin_true)/se2, df)                     # clause 2: twin point estimate within +1% of B2
    go = p1*p2*0.95                                             # clause 3 treated as an independent 5% false alarm
    nogo1 = 1 - t.cdf((hw1 - true_vs_null)/se1, df)             # interval vs null excludes any gain: est - hw > 0
    nogo2 = 1 - t.cdf((max(0.995, hw2) - twin_true)/se2, df)    # twin > 1% worse and zero excluded
    nogo = 1 - (1-nogo1)*(1-nogo2)
    return p1, p2, go, nogo, max(0.0, 1-go-nogo)
print("single-token candidate (reference arm for the twin and for clause 3 is B2). True effects in log points (~%).")
print("true vs B2 | true vs null | twin true || SE: NB(1.31, 0.83)  P(c1) P(c2) P(Go) P(NoGo) P(inconcl) || SE: sd/sqrt(10) (0.70, 0.45)  P(c1) P(c2) P(Go) P(NoGo) P(inconcl)")
for vsb2, label in ((0.0, "inert"), (-4.1, "= B2+offset"), (-4.92, "= null arm"), (-7.4, "null + 2.5 (report's reachable size)"), (-8.65, "exactly the bar"), (-9.9, "null + 5"), (-12.4, "= ruler")):
    for twin in (0.0, 1.0):
        a = probs(vsb2 + 4.92, 1.31, twin, 0.83); b = probs(vsb2 + 4.92, 0.70, twin, 0.45)
        print(f"{vsb2:+6.2f} {label:38s} | {vsb2+4.92:+5.2f} | twin {twin:+.1f} || " + " ".join(f"{x:5.2f}" for x in a) + " || " + " ".join(f"{x:5.2f}" for x in b))
print("\nMDE at 80%% power for a two-sided 95%% interval, NB SE: clause-1 contrast %.2f pt; twin contrast %.2f pt" % ((q + t.ppf(0.8, df))*1.31, (q + t.ppf(0.8, df))*0.83))
print("bias endpoint (partner-missing abs bias, NN vs NN: null - b2 SE 0.027): MDE80 %.3f on a gap null->ruler of 0.160 and B2->null of 0.182" % ((q + t.ppf(0.8, df))*0.027))
