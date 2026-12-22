"""Exact discrete toy for no-self-censoring pairs. Every variable takes 3 values; the joint of (X, M) is enumerated."""
from __future__ import annotations

import itertools

import numpy as np

np.set_printoptions(precision=4, suppress=True, linewidth=160)
V = 3


def bx(table: np.ndarray, axes: list[int], d: int) -> np.ndarray:
    """Broadcast a table indexed by `axes` (in that order) to the d-dimensional x grid."""
    order = np.argsort(axes)
    t = np.transpose(table, order)
    shape = [1] * d
    for a in sorted(axes):
        shape[a] = V
    return t.reshape(shape)


def joint(px: np.ndarray, pis: list[np.ndarray]) -> np.ndarray:
    """P[x_0..x_{d-1}, m_0..m_{q-1}] with independent indicators given x; pis[i] is P(M_i=1|x) on the x grid."""
    d, q = px.ndim, len(pis)
    out = np.zeros(px.shape + (2,) * q)
    for m in itertools.product((0, 1), repeat=q):
        f = px.copy()
        for i, mi in enumerate(m):
            f = f * (pis[i] if mi else 1 - pis[i])
        out[(Ellipsis,) + m] = f
    return out


def law(slab: np.ndarray, target: int, given: list[int]) -> np.ndarray:
    """Conditional law of x_target given x_given from an (unnormalised) slab over the x grid.
    Result axes: (target, *given)."""
    d = slab.ndim
    drop = tuple(a for a in range(d) if a != target and a not in given)
    s = slab.sum(axis=drop, keepdims=True)
    s = np.transpose(s, [target] + given + list(drop)).reshape((V,) + (V,) * len(given))
    den = s.sum(axis=0, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / den


def dmax(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.nanmax(np.abs(a - b)))


def mean(l: np.ndarray) -> np.ndarray:
    return np.tensordot(np.arange(V), l, axes=(0, 0))


rng = np.random.default_rng(7)

# ---------------------------------------------------------------------------------------------------------
# Base model: X_j (axis 0), X_k (axis 1), X_o (axis 2). M_j ~ pi_j(x_k), M_k ~ pi_k(x_j), M_o ~ pi_o(x_o) (self-censored:
# "another mechanism that does not involve X_j or X_k").
# ---------------------------------------------------------------------------------------------------------
J, K, O = 0, 1, 2
px = rng.dirichlet(np.ones(27) * 0.8).reshape(3, 3, 3)
# make j,k clearly dependent
tilt = np.exp(1.2 * (np.arange(3)[:, None, None] - 1) * (np.arange(3)[None, :, None] - 1))
tilt2 = np.exp(0.7 * (np.arange(3)[:, None, None] - 1) * (np.arange(3)[None, None, :] - 1))
px = px * tilt * tilt2
px /= px.sum()
pi_j = np.array([0.25, 0.55, 0.85])  # as a function of x_k
pi_k = np.array([0.80, 0.50, 0.30])  # as a function of x_j
pi_o = np.array([0.20, 0.40, 0.70])  # as a function of x_o itself


def base(pi_j_=pi_j, pi_k_=pi_k, pi_o_=pi_o, px_=px):
    return joint(px_, [bx(pi_j_, [K], 3) * np.ones((3, 3, 3)), bx(pi_k_, [J], 3) * np.ones((3, 3, 3)),
                       bx(pi_o_, [O], 3) * np.ones((3, 3, 3))])


P = base()
odds_j = bx(pi_j / (1 - pi_j), [K], 3)
odds_k = bx(pi_k / (1 - pi_k), [J], 3)
print("=== BASE MODEL (X_j,X_k,X_o in {0,1,2}; M_j~pi_j(x_k), M_k~pi_k(x_j), M_o~pi_o(x_o)) ===")
print("pi_j(x_k) =", pi_j, " pi_k(x_j) =", pi_k, " pi_o(x_o) =", pi_o)
print("corr(X_j,X_k) =", np.round(np.corrcoef(*[np.repeat(np.arange(3), 1) for _ in range(2)])[0, 1] * 0 +
      (lambda pjk: ((np.outer(np.arange(3), np.arange(3)) * pjk).sum() - (pjk.sum(1) @ np.arange(3)) * (pjk.sum(0) @ np.arange(3)))
       / np.sqrt(((pjk.sum(1) @ np.arange(3) ** 2) - (pjk.sum(1) @ np.arange(3)) ** 2) * ((pjk.sum(0) @ np.arange(3) ** 2) - (pjk.sum(0) @ np.arange(3)) ** 2)))(px.sum(2)), 3))
print("pattern probabilities P(M_j,M_k):", P.sum(axis=(0, 1, 2, 5)).round(4).tolist())

print("\n--- I. Is pi_j(x_k) identified from rows where X_k is observed? ---")
num = P[:, :, :, 1, 0, :].sum(axis=(0, 2, 3))
den = P[:, :, :, :, 0, :].sum(axis=(0, 2, 3, 4))
print("P(M_j=1 | x_k, M_k=0)            =", num / den, "  true pi_j =", pi_j, "  max|diff| = %.2e" % dmax(num / den, pi_j))
num = P[:, :, :, 1, 0, 0].sum(axis=0)
den = P[:, :, :, :, 0, 0].sum(axis=(0, 3))
print("P(M_j=1 | x_k, x_o, M_k=0,M_o=0) max|diff| vs pi_j(x_k) = %.2e" % dmax(num / den, pi_j[:, None] * np.ones((3, 3))))
print("X_j law among X_k-observed rows  =", (P[:, :, :, :, 0, :].sum(axis=(1, 2, 3, 4)) / P[:, :, :, :, 0, :].sum()).round(4),
      " vs all rows =", px.sum(axis=(1, 2)).round(4), " (selection on X_j is real, yet harmless for pi_j)")
q = P[:, :, :, 1, 1, :].sum() / P[:, :, :, :, 1, :].sum()
print("missing-covariate 'propensity' P(M_j=1 | M_k=1) = %.4f = E[pi_j(X_k)|M_k=1]; a scalar, not pi_j(x_k)" % q)

print("\n--- II. Case (a): partner observed ---")
for mo, given, name in [(0, [K, O], "others observed (cond. on x_k, x_o)"), (1, [K], "X_o also a real gap (cond. on x_k only)")]:
    tgt = law(P[:, :, :, 1, 0, mo], J, given)
    trn = law(P[:, :, :, 0, 0, mo], J, given)
    full = law(px, J, given)
    print(f"{name}: max|p(x_j|.,M=(1,0,{mo})) - p(x_j|.,M=(0,0,{mo}))| = {dmax(tgt, trn):.2e};  vs complete-data p(x_j|.) = {dmax(tgt, full):.4f}")
    if mo == 1:
        mask_sur = law(P[:, :, :, 0, 0, 0], J, [K])  # X_o observed but hidden artificially ([MASK] passed off as a gap)
        print(f"    same target vs rows with X_o OBSERVED-but-hidden (M=(0,0,0), x_o marginalised): max diff = {dmax(tgt, mask_sur):.4f}"
              f"  (means given x_k: target {mean(tgt).round(4)}, surrogate {mean(mask_sur).round(4)})")

print("\n--- III. Case (b): partner also a real gap ---")
for mo, given, name in [(0, [O], "others observed (cond. on x_o)"), (1, [], "X_o also a gap (marginal)")]:
    tgt = law(P[:, :, :, 1, 1, mo], J, given)
    n1 = law(P[:, :, :, 0, 1, mo], J, given)  # rows: X_j observed, partner a real gap, unweighted
    n2 = law(P[:, :, :, 0, 0, mo], J, given)  # rows: both observed, partner hidden artificially, unweighted
    e1 = law(P[:, :, :, 0, 0, mo] * odds_j * odds_k, J, given)
    # E2 weight: E[odds_j(X_k) | x_j, given, M=(0,0,mo)], a function of (x_j, given)
    cc = P[:, :, :, 0, 0, mo]
    if mo == 0:
        w2 = (cc * odds_j).sum(axis=1, keepdims=True) / cc.sum(axis=1, keepdims=True)  # (x_j, 1, x_o)
    else:
        w2 = (cc * odds_j).sum(axis=(1, 2), keepdims=True) / cc.sum(axis=(1, 2), keepdims=True)  # (x_j,1,1)
    e2 = law(P[:, :, :, 0, 1, mo] * w2, J, given)
    # Jensen-wrong plug-in: odds_j at E[X_k | x_j, given, cc], linear interpolation of pi_j
    if mo == 0:
        ek = (cc * np.arange(3)[None, :, None]).sum(axis=1, keepdims=True) / cc.sum(axis=1, keepdims=True)
    else:
        ek = (cc * np.arange(3)[None, :, None]).sum(axis=(1, 2), keepdims=True) / cc.sum(axis=(1, 2), keepdims=True)
    pj = np.interp(ek, np.arange(3), pi_j)
    e2j = law(P[:, :, :, 0, 1, mo] * (pj / (1 - pj)), J, given)
    # E3: every row with X_j observed (M_k = 0 or 1), partner never shown; weight pi_k(x_j) * w2
    e3 = law((P[:, :, :, 0, 0, mo] + P[:, :, :, 0, 1, mo]) * bx(pi_k, [J], 3) * w2, J, given)
    print(f"   [{name}] E3 (all rows with X_j observed, weight pi_k(x_j) * E[odds_j(X_k)|x_j,.,cc]): max|law - target| = {dmax(e3, tgt):.2e}")
    print(f"[{name}]")
    if mo == 1:
        for lab, l in [("target p(x_j|M=(1,1,1))", tgt), ("N1 rows (0,1,1) unweighted", n1), ("N2 rows (0,0,1) unweighted", n2),
                       ("E1 rows (0,0,1) x odds_j(x_k)odds_k(x_j)", e1), ("E2 rows (0,1,1) x E[odds_j(X_k)|x_j,cc]", e2),
                       ("E2-Jensen rows (0,1,1) x odds_j(E[X_k|x_j,cc])", e2j)]:
            print(f"   {lab:48s} law = {l.round(4)}  mean = {float(mean(l)):.4f}  max|diff| = {dmax(l, tgt):.2e}")
        print("   E2 weights w(x_j) =", w2.ravel().round(4), "; odds of missing-covariate propensity (constant) = %.4f -> reproduces N1" % (q / (1 - q)))
    else:
        for lab, l in [("N1", n1), ("N2", n2), ("E1", e1), ("E2", e2), ("E2-Jensen", e2j)]:
            print(f"   {lab:10s} max|law - target| over x_o = {dmax(l, tgt):.2e}   conditional means {mean(l).round(4)}   (target {mean(tgt).round(4)})")

print("\n--- III-bis. N1 bias vanishes iff X_j indep X_k given what is visible ---")
pxi = px.sum(axis=1, keepdims=True) * px.sum(axis=0, keepdims=True) / px.sum(axis=(0, 1), keepdims=True)  # X_j indep X_k | X_o
Pi = base(px_=pxi)
print("X_j indep X_k | X_o, conditioning on x_o: max|N1 - target| = %.2e" % dmax(law(Pi[:, :, :, 0, 1, 0], J, [O]), law(Pi[:, :, :, 1, 1, 0], J, [O])))
print("same table, X_o also a gap (not conditioned): max|N1 - target| = %.4f" % dmax(law(Pi[:, :, :, 0, 1, 1], J, []), law(Pi[:, :, :, 1, 1, 1], J, [])))

# ---------------------------------------------------------------------------------------------------------
print("\n=== IV. VIOLATIONS ===")
# V1: self-censoring: M_j depends on x_k AND x_j
pi_j_self = np.clip(pi_j[None, :] + np.array([-0.2, 0.0, 0.12])[:, None], 0.02, 0.98)  # (x_j, x_k)
P1 = joint(px, [bx(pi_j_self, [J, K], 3) * np.ones((3, 3, 3)), bx(pi_k, [J], 3) * np.ones((3, 3, 3)), bx(pi_o, [O], 3) * np.ones((3, 3, 3))])
a_t, a_h = law(P1[:, :, :, 1, 0, 0], J, [K, O]), law(P1[:, :, :, 0, 0, 0], J, [K, O])
print("V1 self-censoring (M_j also on X_j): case (a) max|target - hidden-cell| = %.4f  (means differ by up to %.4f)" % (dmax(a_t, a_h), dmax(mean(a_t), mean(a_h))))

# V2: shared latent row effect U (indep. of X) raising both propensities: M_j, M_k dependent given X.
pu = np.array([0.5, 0.5])
px4 = px[..., None] * pu  # axis 3 = U (values 0,1 only -> pad to 3 with zero mass)
px4 = np.concatenate([px4, np.zeros((3, 3, 3, 1))], axis=3)
shift = np.array([-0.2, 0.2, 0.0])
pj4 = np.clip(pi_j[None, :, None, None] * 0 + pi_j.reshape(1, 3, 1, 1) + shift.reshape(1, 1, 1, 3), 0.02, 0.98) * np.ones((3, 3, 3, 3))
pk4 = np.clip(pi_k.reshape(3, 1, 1, 1) + shift.reshape(1, 1, 1, 3), 0.02, 0.98) * np.ones((3, 3, 3, 3))
po4 = pi_o.reshape(1, 1, 3, 1) * np.ones((3, 3, 3, 3))
P2 = joint(px4, [pj4, pk4, po4]).sum(axis=3)  # marginalise U -> (xj,xk,xo,mj,mk,mo)
marg_pi_j = P2[:, :, :, 1, :, :].sum(axis=(0, 2, 3, 4)) / P2.sum(axis=(0, 2, 3, 4, 5))
ident = P2[:, :, :, 1, 0, :].sum(axis=(0, 2, 3)) / P2[:, :, :, :, 0, :].sum(axis=(0, 2, 3, 4))
print("V2 shared latent row effect: marginal P(M_j=1|x_k) =", marg_pi_j.round(4), " but P(M_j=1|x_k,M_k=0) =", ident.round(4))
a_t, a_h = law(P2[:, :, :, 1, 0, 0], J, [K, O]), law(P2[:, :, :, 0, 0, 0], J, [K, O])
print("   case (a) max|target - hidden-cell| = %.4f" % dmax(a_t, a_h))
oj, ok = bx(ident / (1 - ident), [K], 3), None
ident_k = P2[:, :, :, 0, 1, :].sum(axis=(1, 2, 3)) / P2[:, :, :, 0, :, :].sum(axis=(1, 2, 3, 4))
ok = bx(ident_k / (1 - ident_k), [J], 3)
e1 = law(P2[:, :, :, 0, 0, 0] * oj * ok, J, [O])
print("   case (b) E1 with the 'identified' odds: max|E1 - target| = %.4f ; N1: %.4f" % (
    dmax(e1, law(P2[:, :, :, 1, 1, 0], J, [O])), dmax(law(P2[:, :, :, 0, 1, 0], J, [O]), law(P2[:, :, :, 1, 1, 0], J, [O]))))

# V3: M_j depends on (x_k, M_k) directly (indicators talk to each other, still no self-censoring)
pjm = np.stack([pi_j, np.clip(pi_j + 0.12, 0, 0.97)])  # [m_k, x_k]
P3 = np.zeros((3, 3, 3, 2, 2, 2))
for mj, mk, mo in itertools.product((0, 1), repeat=3):
    fk = pi_k if mk else 1 - pi_k
    fj = pjm[mk] if mj else 1 - pjm[mk]
    fo = pi_o if mo else 1 - pi_o
    P3[:, :, :, mj, mk, mo] = px * fk[:, None, None] * fj[None, :, None] * fo[None, None, :]
a_t, a_h = law(P3[:, :, :, 1, 0, 0], J, [K, O]), law(P3[:, :, :, 0, 0, 0], J, [K, O])
print("V3 M_j depends on (X_k, M_k): case (a) max|target - hidden-cell| = %.2e (still exact);" % dmax(a_t, a_h), end=" ")
ident = P3[:, :, :, 1, 0, :].sum(axis=(0, 2, 3)) / P3[:, :, :, :, 0, :].sum(axis=(0, 2, 3, 4))
ident_k = P3[:, :, :, 0, 1, :].sum(axis=(1, 2, 3)) / P3[:, :, :, 0, :, :].sum(axis=(1, 2, 3, 4))
e1 = law(P3[:, :, :, 0, 0, 0] * bx(ident / (1 - ident), [K], 3) * bx(ident_k / (1 - ident_k), [J], 3), J, [O])
print("case (b) E1 with odds from partner-observed rows: max|E1 - target| = %.4f" % dmax(e1, law(P3[:, :, :, 1, 1, 0], J, [O])))

# ---------------------------------------------------------------------------------------------------------
print("\n=== V. POSITIVITY ===")
for top in (0.85, 0.99, 0.999, 1.0):
    pj = np.array([0.25, 0.55, top])
    Pp = base(pi_j_=pj)
    cc = Pp[:, :, :, 0, 0, 0]
    tgt = law(Pp[:, :, :, 1, 1, 0], J, [])
    n1 = law(Pp[:, :, :, 0, 1, 0], J, [])
    with np.errstate(divide="ignore", invalid="ignore"):
        oj = bx(np.where(pj < 1, pj / np.where(pj < 1, 1 - pj, 1), 0.0), [K], 3)  # weight 0 where no row exists anyway
        w = oj * odds_k
        e1 = law(cc * w, J, [])
        ess = (cc * w).sum() ** 2 / (cc * w * w).sum() / cc.sum()
        w2 = (cc * oj).sum(axis=(1, 2), keepdims=True) / cc.sum(axis=(1, 2), keepdims=True)
        e2 = law(Pp[:, :, :, 0, 1, 0] * w2, J, [])
    unreachable = Pp[:, 2, :, 1, 1, 0].sum() / Pp[:, :, :, 1, 1, 0].sum()
    frac_a = Pp[:, 2, :, 1, 0, 0].sum() / Pp[:, :, :, 1, 0, 0].sum()
    rows_a = Pp[:, 2, :, 0, 0, 0].sum() / Pp[:, :, :, 0, 0, 0].sum()
    print(f"pi_j(x_k=2)={top}: max odds_j={float(oj.max()):9.1f}  population ESS fraction of E1 = {ess:.4f} | "
          f"mean target {float(mean(tgt)):.4f}  N1 {float(mean(n1)):.4f}  E1 {float(mean(e1)):.4f}  E2 {float(mean(e2)):.4f} | "
          f"share of (1,1) gaps with x_k=2: {unreachable:.3f} | case (a): share of gaps at x_k=2 {frac_a:.3f} vs share of training rows there {rows_a:.4f}")

# ---------------------------------------------------------------------------------------------------------
print("\n=== VI. SEVERAL DRIVERS: M_j ~ pi_j(x_k, x_l), M_k ~ pi_k(x_j), M_l ~ pi_l(x_k) ===")
L = 2
px3 = rng.dirichlet(np.ones(27) * 0.8).reshape(3, 3, 3)
px3 = px3 * np.exp(1.0 * (np.arange(3)[:, None, None] - 1) * (np.arange(3)[None, :, None] - 1)) \
    * np.exp(0.8 * (np.arange(3)[:, None, None] - 1) * (np.arange(3)[None, None, :] - 1)) \
    * np.exp(0.5 * (np.arange(3)[None, :, None] - 1) * (np.arange(3)[None, None, :] - 1))
px3 /= px3.sum()
pjkl = np.array([[0.15, 0.30, 0.50], [0.30, 0.50, 0.70], [0.45, 0.70, 0.90]])  # (x_k, x_l)
pkj = np.array([0.75, 0.50, 0.30])  # (x_j)
plk = np.array([0.30, 0.50, 0.75])  # (x_k)
Fj = bx(pjkl, [K, L], 3) * np.ones((3, 3, 3))
Fk = bx(pkj, [J], 3) * np.ones((3, 3, 3))
Fl = bx(plk, [K], 3) * np.ones((3, 3, 3))
Q = joint(px3, [Fj, Fk, Fl])
Oj, Ok, Ol = Fj / (1 - Fj), Fk / (1 - Fk), Fl / (1 - Fl)
worst = 0.0
for m in itertools.product((0, 1), repeat=3):
    w = np.ones((3, 3, 3))
    for mi, o in zip(m, (Oj, Ok, Ol)):
        if mi:
            w = w * o
    a = Q[(Ellipsis,) + m] / Q[(Ellipsis,) + m].sum()
    b = Q[..., 0, 0, 0] * w
    worst = max(worst, dmax(a, b / b.sum()))
print("general identity p(x|M=m) = p(x|M=0) * prod_{i in m} odds_i(x_pa(i)) / const : worst max|diff| over 8 patterns = %.2e" % worst)
ident = Q[:, :, :, 1, 0, 0].sum(axis=0) / Q[:, :, :, :, 0, 0].sum(axis=(0, 3))
print("pi_j(x_k,x_l) from rows with BOTH drivers observed: max|diff| = %.2e" % dmax(ident, pjkl))
qk = Q[:, :, :, 1, 0, 1].sum(axis=(0, 2)) / Q[:, :, :, :, 0, 1].sum(axis=(0, 2, 3))
print("missing-covariate propensity P(M_j=1|x_k, M_k=0, M_l=1) =", qk.round(4), " ; complete-data E[pi_j(x_k,X_l)|x_k] =",
      ((px3.sum(0) * pjkl).sum(1) / px3.sum(axis=(0, 2))).round(4), " (a valid probability; not pi_j(x_k,x_l) =", pjkl.round(2).tolist(), ")")
cc = Q[..., 0, 0, 0]
rows = []
# (1,0,0)
rows.append(("(1,0,0) all drivers observed", law(Q[..., 1, 0, 0], J, [K, L]), law(cc, J, [K, L]), None, None, None))
# (1,1,0): l visible, k a gap
t = law(Q[..., 1, 1, 0], J, [L])
n1 = law(Q[..., 0, 1, 0], J, [L])
e1 = law(cc * Oj * Ok, J, [L])
w2 = (cc * Oj).sum(axis=1, keepdims=True) / cc.sum(axis=1, keepdims=True)
e2 = law(Q[..., 0, 1, 0] * w2, J, [L])
rows.append(("(1,1,0) driver k a gap, l visible", t, n1, e1, e2, None))
# (1,0,1): k visible, l a gap (l's own driver k is visible)
t = law(Q[..., 1, 0, 1], J, [K])
n1 = law(Q[..., 0, 0, 1], J, [K])
e1 = law(cc * Oj * Ol, J, [K])
w2 = (cc * Oj).sum(axis=2, keepdims=True) / cc.sum(axis=2, keepdims=True)
e2 = law(Q[..., 0, 0, 1] * w2, J, [K])
wq = bx(qk / (1 - qk), [K], 3)
eq = law(Q[..., 0, 0, 1] * wq, J, [K])
rows.append(("(1,0,1) driver l a gap, k visible", t, n1, e1, e2, eq))
# (1,1,1): both drivers gaps; l's driver k is itself a gap -> one-level E2 is no longer right
t = law(Q[..., 1, 1, 1], J, [])
n1 = law(Q[..., 0, 1, 1], J, [])
e1 = law(cc * Oj * Ok * Ol, J, [])
w2 = (cc * Oj).sum(axis=(1, 2), keepdims=True) / cc.sum(axis=(1, 2), keepdims=True)
e2 = law(Q[..., 0, 1, 1] * w2, J, [])
w2n = (cc * Oj * Ol).sum(axis=(1, 2), keepdims=True) / (cc * Ol).sum(axis=(1, 2), keepdims=True)
e2n = law(Q[..., 0, 1, 1] * w2n, J, [])
rows.append(("(1,1,1) both drivers gaps", t, n1, e1, e2, e2n))
for name, t, n1, e1, e2, extra in rows:
    s = f"{name:36s} unweighted {dmax(n1, t):.2e}"
    if e1 is not None:
        s += f" | E1 (complete rows x product of odds) {dmax(e1, t):.2e} | E2 (one-level expected odds) {dmax(e2, t):.2e}"
    if extra is not None:
        s += (f" | E2 nested E[odds_j*odds_l|.]/E[odds_l|.] {dmax(extra, t):.2e}" if name.startswith("(1,1,1)")
              else f" | weight = odds of missing-covariate propensity {dmax(extra, t):.2e}")
    print("  max|law - target|: " + s)
print("share of rows complete on j's driver set {k,l}: %.4f ; complete on j,k,l: %.4f" % (Q[..., :, 0, 0].sum(), cc.sum()))
