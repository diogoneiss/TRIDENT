"""Finding 1: two pairs (j,k), (l,m), discretised Gaussian, exact enumeration. Single token: gaps and sampler-hidden
cells look the same. Own code, 17 levels on [-3.6, 3.6]."""
import itertools, sys
import numpy as np
from scipy.stats import norm

def setup(cross, pair=0.6, slope=2.0, rate=0.6, L=17):
    grid = np.linspace(-3.6, 3.6, L)
    S = np.full((4, 4), cross); S[0, 1] = S[1, 0] = S[2, 3] = S[3, 2] = pair; np.fill_diagonal(S, 1.0)
    P = np.linalg.inv(S)
    X = np.stack(np.meshgrid(grid, grid, grid, grid, indexing="ij"))  # j,k,l,m
    g = np.exp(-0.5 * np.einsum("a...,ab,b...->...", X, P, X)); g /= g.sum()
    a = norm.ppf(rate) * np.sqrt(1 + slope**2)
    pi = [norm.cdf(a + slope * X[1]), norm.cdf(a + slope * X[0]), norm.cdf(a + slope * X[3]), norm.cdf(a + slope * X[2])]
    sd = np.sqrt((g * X[0] ** 2).sum())
    return X, g, pi, sd

def run(cross, h, slope=2.0, label=""):
    X, g, pi, sd = setup(cross, slope=slope)
    xj = X[0]; pj, pk, pl, pm = pi
    mean = lambda w: (w * xj).sum() / w.sum()
    # r for each real pattern of (l,m): E[pi_j | x_j, observed of (l,m), pattern] / E[1-pi_j | same]
    def r_of(ml, mm):
        W = (pl if ml else 1 - pl) * (pm if mm else 1 - pm)
        axes = (1,) + ((2,) if ml else ()) + ((3,) if mm else ())
        return (g * pj * W).sum(axes, keepdims=True) / (g * (1 - pj) * W).sum(axes, keepdims=True), W
    unseen_k = pk + h * (1 - pk)
    # ---- pattern at inference: k, l, m all real gaps (nothing visible)
    target = mean(g * pj * pk * pl * pm)
    laws = {"no weight": 0, "D as written": 0, "pair-exact": 0}
    for ml, mm in itertools.product((0, 1), repeat=2):
        r, W = r_of(ml, mm)
        base = g * (1 - pj) * unseen_k * W * h ** ((1 - ml) + (1 - mm))
        laws["no weight"] = laws["no weight"] + base
        laws["D as written"] = laws["D as written"] + base * pk * r
        laws["pair-exact"] = laws["pair-exact"] + base * r * pk / unseen_k
    r11, W11 = r_of(1, 1)
    two = g * (1 - pj) * pk * W11
    share = (g * pj * pk * pl * pm).sum() / (g * pj).sum()
    print(f"{label} cross {cross} h {h} slope {slope}: ALL GAPS (share of j-gaps {share:.3f}; target {target/sd:+.3f} SD) bias: "
          + " | ".join(f"{n} {(mean(w)-target)/sd:+.4f}" for n, w in laws.items())
          + f" | two tokens {(mean(two)-target)/sd:+.4f} | two tokens + A {(mean(two*r11)-target)/sd:+.4f}")
    # F(x_j): target law over pair-exact weighted law
    t = (g * pj * pk * pl * pm).sum((1, 2, 3)); e = laws["pair-exact"].sum((1, 2, 3))
    grid = X[0][:, 0, 0, 0]; i0 = len(grid) // 2
    F = (t / e) / (t[i0] / e[i0])
    Fform = (g * pj * pk * pl * pm).sum((1, 2, 3)) / (g * pj * pk * (pl + h * (1 - pl)) * (pm + h * (1 - pm))).sum((1, 2, 3))
    Fform = Fform / Fform[i0]
    idx = [int(np.argmin(np.abs(grid - v))) for v in (-1.8, -0.9, 0, 0.9, 1.8)]
    print("      F at x_j=-1.8,-0.9,0,0.9,1.8: " + " ".join(f"{F[i]:.3f}" for i in idx) + f" ; max|F - formula| {np.abs(F-Fform)[2:-2].max():.1e}")
    # ---- partner k VISIBLE, l and m both unseen: prediction is a function of x_k, weight 1
    tr = (g * (1 - pj) * (1 - pk) * (pl + h * (1 - pl)) * (pm + h * (1 - pm)))
    pred = (tr * xj).sum((0, 2, 3)) / tr.sum((0, 2, 3))  # function of x_k
    cells = g * pj * (1 - pk) * pl * pm
    bias = ((cells.sum((0, 2, 3)) * pred).sum() - (cells * xj).sum()) / cells.sum()
    tr2 = g * (1 - pj) * (1 - pk) * pl * pm
    pred2 = (tr2 * xj).sum((0, 2, 3)) / tr2.sum((0, 2, 3))
    bias2 = ((cells.sum((0, 2, 3)) * pred2).sum() - (cells * xj).sum()) / cells.sum()
    print(f"      PARTNER VISIBLE, l,m unseen (share of j-gaps {cells.sum()/(g*pj).sum():.3f}): single token {bias/sd:+.4f} | two tokens {bias2/sd:+.4f}")
    # ---- only l unseen (m visible), k a gap: prediction a function of x_m
    out = {}
    for name in ("D as written", "pair-exact"):
        num = den = 0
        for ml in (0, 1):
            r, W = r_of(ml, 0)
            base = g * (1 - pj) * unseen_k * W * h ** (1 - ml) * (1 - h)
            w = pk * r if name == "D as written" else r * pk / unseen_k
            num = num + (base * w * xj).sum((0, 1, 2)); den = den + (base * w).sum((0, 1, 2))
        cells = g * pj * pk * pl * (1 - pm)
        out[name] = ((cells.sum((0, 1, 2)) * (num / den)).sum() - (cells * xj).sum()) / cells.sum() / sd
    print("      ONE OF l,m unseen (l gap, m visible), k gap: " + " | ".join(f"{n} {v:+.4f}" for n, v in out.items()))

run(0.2, 0.45, label="main")
run(0.0, 0.45, label="control")
run(0.2, 1.0, label="h=1")
run(0.5, 0.45, label="cross .5")
run(0.2, 0.45, slope=1.0, label="slope 1")
run(0.2, 0.45, slope=0.0, label="MCAR")
