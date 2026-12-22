"""Simulation check (4M rows) of the no-self-censoring pair weightings.

Weights are computed (1) with the true propensities, (2) with everything fitted from the
incomplete table only: x_j is read only where M_j = 0, x_k only where M_k = 0.
The target is the ground truth of the real double gaps (rows with M_j = M_k = 1).
"""
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, log_ndtr
from scipy.stats import norm

import check_quadrature as q

rng = np.random.default_rng(20261222)
N = 4_000_000
A, B = q.A, q.B


def odds(t):
    return np.exp(log_ndtr(t) - log_ndtr(-t))


def draw(n):
    cov = np.array([[1, q.RHO_JK, q.RHO_JZ], [q.RHO_JK, 1, q.RHO_KZ], [q.RHO_JZ, q.RHO_KZ, 1]])
    x = rng.standard_normal((n, 3)) @ np.linalg.cholesky(cov).T
    xj, xk, z = x[:, 0].copy(), x[:, 1].copy(), x[:, 2].copy()
    mj = rng.random(n) < ndtr(A + B * xk)
    mk = rng.random(n) < ndtr(A + B * xj)
    return xj, xk, z, mj, mk


def wstats(x, w):
    sw = w.sum()
    mean = (w * x).sum() / sw
    ess = sw * sw / (w * w).sum()
    # delta-method standard error of the self-normalised mean
    se = np.sqrt(((w * (x - mean)) ** 2).sum()) / sw
    return mean, ess, se, w.max() / sw


def line(name, x, w):
    mean, ess, se, share = wstats(x, w)
    print(f"  {name:58s} mean={mean:+.5f}  se={se:.5f}  n_rows={len(x):8d}  ESS={ess:12.1f}  ESS/n={ess/len(x):.5f}  max-weight share={share:.4f}")
    return mean


def probit_fit(Xd, m):
    def nll(beta):
        eta = Xd @ beta
        ll = np.where(m, log_ndtr(eta), log_ndtr(-eta))
        lam = np.where(m, np.exp(norm.logpdf(eta) - log_ndtr(eta)), -np.exp(norm.logpdf(eta) - log_ndtr(-eta)))
        return -ll.sum() / len(m), -(Xd * lam[:, None]).sum(0) / len(m)
    res = minimize(nll, np.zeros(Xd.shape[1]), jac=True, method="L-BFGS-B")
    return res.x


def main():
    xj, xk, z, mj, mk = draw(N)
    r00 = ~mj & ~mk; r01 = ~mj & mk; r10 = mj & ~mk; r11 = mj & mk; r0 = ~mj
    print(f"N={N}  P(Mj=1)={mj.mean():.4f} P(Mk=1)={mk.mean():.4f}  P11={r11.mean():.4f} P10={r10.mean():.4f} P01={r01.mean():.4f} P00={r00.mean():.4f}")
    tgt = xj[r11].mean(); tgt_se = xj[r11].std() / np.sqrt(r11.sum())
    print(f"\nTARGET  mean of true X_j in real double gaps (1,1): {tgt:+.5f}  (se {tgt_se:.5f}; quadrature 0.710336)")
    print(f"uncorrected design (i)  mean X_j in rows (0,1):     {xj[r01].mean():+.5f}  (quadrature 0.219697)")
    print(f"uncorrected design (ii) mean X_j in rows (0,0):     {xj[r00].mean():+.5f}  (quadrature -1.03317)")
    print(f"uncorrected pooled      mean X_j in rows Mj=0:      {xj[r0].mean():+.5f}  (quadrature -0.518333)")

    print("\n[1] weights from the TRUE propensities (only values observed in the weighted rows are read)")
    rA = q.r_closed(xj, z)  # function of own value and context only
    oj = odds(A + B * xk)   # read only in rows with M_k = 0
    ok = odds(A + B * xj)   # read only in rows with M_j = 0
    pk = ndtr(A + B * xj)
    line("A  rows (0,1), w = r(xj,z)", xj[r01], rA[r01])
    line("B  rows (0,0), w = odds_j(xk)*odds_k(xj)", xj[r00], oj[r00] * ok[r00])
    line("C  rows (0,0), w = odds_k(xj)*r(xj,z)", xj[r00], ok[r00] * rA[r00])
    line("D  rows Mj=0,  w = pi_k(xj)*r(xj,z)", xj[r0], pk[r0] * rA[r0])
    for cap in (0.999, 0.99):
        wB = oj[r00] * ok[r00]; c = np.quantile(wB, cap)
        line(f"B  truncated at its {cap:.1%} quantile ({c:.3g})", xj[r00], np.minimum(wB, c))

    print("\n  ESS/n of B and A as the table grows (first n rows of the same draw):")
    for n in (62_500, 250_000, 1_000_000, 4_000_000):
        s00 = r00[:n]; s01 = r01[:n]
        mB, eB, _, _ = wstats(xj[:n][s00], (oj * ok)[:n][s00])
        mA, eA, _, _ = wstats(xj[:n][s01], rA[:n][s01])
        t = xj[:n][r11[:n]].mean()
        print(f"    n={n:8d}  target={t:+.4f}  B mean={mB:+.4f} ESS={eB:9.1f} ESS/rows={eB/s00.sum():.5f}   A mean={mA:+.4f} ESS={eA:10.1f} ESS/rows={eA/s01.sum():.5f}")

    print("\n[2] everything FITTED from the incomplete table")
    # pi_j(x_k): probit of M_j on (1, x_k, z) in rows where x_k is observed (M_k = 0)
    s = ~mk
    bj = probit_fit(np.column_stack([np.ones(s.sum()), xk[s], z[s]]), mj[s])
    # pi_k(x_j): probit of M_k on (1, x_j, z) in rows where x_j is observed (M_j = 0)
    s = ~mj
    bk = probit_fit(np.column_stack([np.ones(s.sum()), xj[s], z[s]]), mk[s])
    print(f"  probit M_j ~ 1 + x_k + z on rows M_k=0: {bj}   (truth {A:.4f}, {B}, 0)")
    print(f"  probit M_k ~ 1 + x_j + z on rows M_j=0: {bk}   (truth {A:.4f}, {B}, 0)")
    oj_h = np.zeros(N); ok_h = np.zeros(N); pk_h = np.zeros(N)
    oj_h[~mk] = odds(bj[0] + bj[1] * xk[~mk] + bj[2] * z[~mk])
    ok_h[~mj] = odds(bk[0] + bk[1] * xj[~mj] + bk[2] * z[~mj])
    pk_h[~mj] = ndtr(bk[0] + bk[1] * xj[~mj] + bk[2] * z[~mj])
    line("B^ rows (0,0), fitted odds_j*odds_k", xj[r00], oj_h[r00] * ok_h[r00])

    # r(x_j, z), route 1: Gaussian working model for x_k | x_j, z fitted on rows (0,0) by
    # maximum likelihood under the known selection (1 - pi_j(x_k)); then g in closed form.
    Xd = np.column_stack([np.ones(r00.sum()), xj[r00], z[r00]]); y = xk[r00]; z00 = z[r00]

    def nll(th):
        mu = Xd @ th[:3]; s2 = np.exp(2 * th[3])
        t = (bj[0] + bj[2] * z00 + bj[1] * mu) / np.sqrt(1 + bj[1] ** 2 * s2)
        return -(norm.logpdf(y, mu, np.sqrt(s2)) - log_ndtr(-t)).mean()
    th0 = np.append(np.linalg.lstsq(Xd, y, rcond=None)[0], np.log(y.std()))
    th = minimize(nll, th0, method="L-BFGS-B").x
    print(f"  selection-ML Gaussian fit of x_k | x_j, z on rows (0,0): coef={th[:3]}, s2={np.exp(2*th[3]):.4f}"
          f"   (truth 0, {q.C1:.4f}, {q.MK_Z - q.C1*q.MJ_Z:.4f}, s2={q.S2:.4f}); naive OLS on (0,0) gives {th0[:3]}")
    mu = th[0] + th[1] * xj + th[2] * z
    r_par = np.zeros(N)
    r_par[~mj] = odds((bj[0] + bj[2] * z[~mj] + bj[1] * mu[~mj]) / np.sqrt(1 + bj[1] ** 2 * np.exp(2 * th[3])))
    line("A^ rows (0,1), r from selection-ML working model", xj[r01], r_par[r01])
    line("C^ rows (0,0), fitted odds_k * r (working model)", xj[r00], ok_h[r00] * r_par[r00])
    line("D^ rows Mj=0,  fitted pi_k * r (working model)", xj[r0], pk_h[r0] * r_par[r0])

    # r(x_j, z), route 2: nonparametric nested regression = bin means of fitted odds_j(x_k)
    # over (x_j, z) cells in rows (0,0), looked up for rows (0,1).
    for nb_x, nb_z in ((40, 8),):
        ex = np.quantile(xj[r0], np.linspace(0, 1, nb_x + 1)[1:-1]); ez = np.quantile(z, np.linspace(0, 1, nb_z + 1)[1:-1])
        cell = np.zeros(N, dtype=np.int64)
        cell[r0] = np.searchsorted(ex, xj[r0]) * nb_z + np.searchsorted(ez, z[r0])
        num = np.bincount(cell[r00], weights=oj_h[r00], minlength=nb_x * nb_z)
        cnt = np.bincount(cell[r00], minlength=nb_x * nb_z)
        tab = num / np.maximum(cnt, 1)
        r_np = tab[cell]
        truth = np.bincount(cell[r01], weights=rA[r01], minlength=nb_x * nb_z) / np.maximum(np.bincount(cell[r01], minlength=nb_x * nb_z), 1)
        ok_cells = cnt > 0
        print(f"  binned nested regression ({nb_x}x{nb_z} cells): min (0,0) rows per cell={cnt.min()}, "
              f"median ratio fitted/true r over cells={np.median(tab[ok_cells] / truth[ok_cells]):.3f}, "
              f"5%-95% range of that ratio=({np.quantile(tab[ok_cells] / truth[ok_cells], .05):.3f}, {np.quantile(tab[ok_cells] / truth[ok_cells], .95):.3f})")
        line(f"A~ rows (0,1), r from binned nested regression", xj[r01], r_np[r01])

    print("\n[3] at a fixed context slice |z| < 0.05 (quadrature at z=0: target 0.578963, uncorrected (0,1) 0.212492)")
    sl = np.abs(z) < 0.05
    print(f"  target (1,1): {xj[r11 & sl].mean():+.5f} (n={int((r11 & sl).sum())})   uncorrected (0,1): {xj[r01 & sl].mean():+.5f}")
    line("A  rows (0,1) in slice, true r", xj[r01 & sl], rA[r01 & sl])
    line("D  rows Mj=0 in slice, true pi_k*r", xj[r0 & sl], (pk * rA)[r0 & sl])
    line("A^ rows (0,1) in slice, fitted r (working model)", xj[r01 & sl], r_par[r01 & sl])

    print("\n[4] case (a) in the simulation: x_k observed, slice 0.45 < x_k < 0.55, |z| < 0.25")
    sl = (np.abs(xk - 0.5) < 0.05) & (np.abs(z) < 0.25)
    a_t = xj[r10 & sl]; a_u = xj[r00 & sl]
    print(f"  real gaps (1,0): mean {a_t.mean():+.5f} (se {a_t.std()/np.sqrt(len(a_t)):.5f}, n={len(a_t)})   hidden observed cells (0,0): mean {a_u.mean():+.5f} (se {a_u.std()/np.sqrt(len(a_u)):.5f}, n={len(a_u)})")
    full = xj[sl]
    print(f"  all rows in the slice (full-data conditional): mean {full.mean():+.5f}")


def several_parents():
    """Three columns: M_j depends on (x_k, x_l); M_k on x_j; M_l on x_k. Mild slopes."""
    print("\n[5] several parents: M_j ~ Phi(a + b1 x_k + b2 x_l), M_k ~ Phi(a2 + b x_j), M_l ~ Phi(a2 + b x_k)")
    n = 4_000_000
    cov = np.array([[1, .5, .5], [.5, 1, .4], [.5, .4, 1]])
    x = rng.standard_normal((n, 3)) @ np.linalg.cholesky(cov).T
    xj, xk, xl = x[:, 0], x[:, 1], x[:, 2]
    a, b1, b2, a2, b = 0.0, 0.5, 0.5, -0.3, 0.6
    ej = a + b1 * xk + b2 * xl; ek = a2 + b * xj; el = a2 + b * xk
    mj = rng.random(n) < ndtr(ej); mk = rng.random(n) < ndtr(ek); ml = rng.random(n) < ndtr(el)
    pat = lambda a_, b_, c_: (mj == a_) & (mk == b_) & (ml == c_)
    # pattern (1,0,1): k observed, the parent l of j is a real gap; closure = {j, l} (l's parent k is visible)
    t = xj[pat(1, 0, 1)].mean()
    print(f"  pattern (j,k,l)=(1,0,1): target mean X_j = {t:+.5f}")
    print(f"    uncorrected, rows (0,0,1) with x_j hidden:                      {xj[pat(0, 0, 1)].mean():+.5f}")
    print(f"    uncorrected, rows (0,0,0) with x_j and x_l hidden:              {xj[pat(0, 0, 0)].mean():+.5f}")
    s = pat(0, 0, 0)
    line("rows (0,0,0), w = odds_j(xk,xl)*odds_l(xk)", xj[s], odds(ej[s]) * odds(el[s]))
    # same law conditionally on the visible x_k: compare inside a slice
    sl = np.abs(xk - 0.3) < 0.05
    print(f"    inside 0.25<x_k<0.35: target {xj[pat(1, 0, 1) & sl].mean():+.5f}", end="  ")
    m_, e_, se_, _ = wstats(xj[s & sl], (odds(ej) * odds(el))[s & sl]); print(f"weighted {m_:+.5f} (se {se_:.5f})", end="  ")
    m2, _, se2, _ = wstats(xj[s & sl], odds(ej)[s & sl]); print(f"weight odds_j only (wrong: drops odds_l... constant in slice?) {m2:+.5f}")
    # pattern (1,1,1): closure = {j, k, l}: complete cases, product of the three odds
    t = xj[pat(1, 1, 1)].mean()
    print(f"  pattern (1,1,1): target mean X_j = {t:+.5f};  uncorrected rows (0,1,1): {xj[pat(0, 1, 1)].mean():+.5f}")
    line("rows (0,0,0), w = odds_j*odds_k*odds_l", xj[s], odds(ej[s]) * odds(ek[s]) * odds(el[s]))
    line("rows (0,0,0), w = odds_j*odds_k (leaves l out: wrong)", xj[s], odds(ej[s]) * odds(ek[s]))
    # pattern (1,0,0): all parents of j visible -> no correction
    sl = (np.abs(xk - 0.3) < 0.1) & (np.abs(xl + 0.2) < 0.1)
    print(f"  pattern (1,0,0), all parents visible, slice in (x_k, x_l): real gaps {xj[pat(1, 0, 0) & sl].mean():+.5f} (n={int((pat(1,0,0)&sl).sum())})  hidden observed cells (0,0,0): {xj[pat(0, 0, 0) & sl].mean():+.5f}")


if __name__ == "__main__":
    main()
    several_parents()
    print("\n[6] mechanism variants at a mild slope (b=0.7), population quadrature at z=0")
    q.B = 0.7; q.A = norm.ppf(0.6) * np.sqrt(1 + 0.49)
    q.variants(L=9.0, h=0.015)
