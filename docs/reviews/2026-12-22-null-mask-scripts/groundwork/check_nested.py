"""Why the binned nested regression for r failed: scarce (0,0) rows or infinite variance of odds_j(X_k)?"""
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm
import check_quadrature as q
import check_simulation as s

def run(b, seed=11, n=4_000_000, nbx=40, nbz=8):
    q.B = b; q.A = norm.ppf(0.6) * np.sqrt(1 + b * b); s.A, s.B = q.A, q.B
    s.rng = np.random.default_rng(seed)
    xj, xk, z, mj, mk = s.draw(n)
    r11 = mj & mk; r01 = ~mj & mk; r00 = ~mj & ~mk; r0 = ~mj
    rA = q.r_closed(xj, z)
    oj = s.odds(q.A + q.B * xk)  # TRUE odds, read on (0,0) rows only
    print(f"\n b={b}: b^2*Var(x_k|x_j,z)={b*b*q.S2:.3f}  target {xj[r11].mean():+.5f}  uncorrected (0,1) {xj[r01].mean():+.5f}")
    m, e, se, _ = s.wstats(xj[r01], rA[r01]); print(f"   A with the exact r:                               {m:+.5f}  ESS/rows {e/r01.sum():.3f}")
    ex = np.quantile(xj[r0], np.linspace(0, 1, nbx + 1)[1:-1]); ez = np.quantile(z, np.linspace(0, 1, nbz + 1)[1:-1])
    cell = np.searchsorted(ex, xj) * nbz + np.searchsorted(ez, z)
    K = nbx * nbz
    cnt00 = np.bincount(cell[r00], minlength=K); cnt01 = np.bincount(cell[r01], minlength=K)
    # (1) binned mean of the true odds on (0,0) rows (the nested regression itself)
    tab = np.bincount(cell[r00], weights=oj[r00], minlength=K) / np.maximum(cnt00, 1)
    m, e, se, _ = s.wstats(xj[r01], tab[cell[r01]]); print(f"   A with binned nested regression of TRUE odds_j:   {m:+.5f}  ESS/rows {e/r01.sum():.3f}")
    # (2) binning error alone: bin means of the exact r over the (0,1) rows (no heavy tail, no scarcity)
    tab2 = np.bincount(cell[r01], weights=rA[r01], minlength=K) / np.maximum(cnt01, 1)
    m, e, se, _ = s.wstats(xj[r01], tab2[cell[r01]]); print(f"   A with exact r averaged in the same cells:        {m:+.5f}  (isolates the within-cell resolution error)")
    # (3) bin mean of the exact r over the (0,0) rows of the cell (scarcity/location of (0,0) rows, no heavy tail)
    tab3 = np.bincount(cell[r00], weights=rA[r00], minlength=K) / np.maximum(cnt00, 1)
    m, e, se, _ = s.wstats(xj[r01], tab3[cell[r01]]); print(f"   A with exact r averaged over the cell's (0,0) rows:{m:+.5f}  (isolates where the (0,0) rows sit inside a cell)")
    top = cell >= (nbx - 1) * nbz
    print(f"   cells with no (0,0) row: {(cnt00 == 0).sum()} of {K}; share of (0,1) rows in cells with < 200 (0,0) rows: {cnt01[cnt00 < 200].sum()/cnt01.sum():.3f}; "
          f"share of A's weight mass carried by the top x_j bin: {rA[r01 & top].sum()/rA[r01].sum():.3f} (its (0,0) rows: {cnt00[(nbx-1)*nbz:].sum()}, its (0,1) rows: {cnt01[(nbx-1)*nbz:].sum()})")
    # finer grid in x_j
    for nb in (200, 1000):
        ex2 = np.quantile(xj[r0], np.linspace(0, 1, nb + 1)[1:-1]); c2 = np.searchsorted(ex2, xj) * nbz + np.searchsorted(ez, z)
        c00 = np.bincount(c2[r00], minlength=nb * nbz)
        t = np.bincount(c2[r00], weights=oj[r00], minlength=nb * nbz) / np.maximum(c00, 1)
        m, e, se, _ = s.wstats(xj[r01], t[c2[r01]]); print(f"   same with {nb} x_j bins: {m:+.5f}  (cells with no (0,0) row: {(c00==0).sum()} of {nb*nbz})")

run(2.0); run(0.7)

# mass ratio in the log-linear NSC variant with constant interaction c=1.2 (weights exact there)
L, h = 9.0, 0.015; x = q.grid(L, h); p = q.dens(x, x, 0.0) * h * h
aj = (0.3 + 1.5 * x)[None, :]; ak = (0.3 + 1.5 * x)[:, None]; c = 1.2
Zn = 1 + np.exp(aj) + np.exp(ak) + np.exp(aj + ak + c)
P11 = p * np.exp(aj + ak + c) / Zn; P10 = p * np.exp(aj) / Zn; P01 = p * np.exp(ak) / Zn; P00 = p / Zn
ojf = P10.sum(0) / P00.sum(0); okf = P01.sum(1) / P00.sum(1)
print(f"\nlog-linear NSC, c=1.2: P11 / weighted mass of (0,0) rows = {P11.sum()/(P00*ojf[None,:]*okf[:,None]).sum():.4f}  (exp(1.2) = {np.exp(1.2):.4f})")
