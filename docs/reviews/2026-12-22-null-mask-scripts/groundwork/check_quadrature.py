"""Quadrature check of the no-self-censoring pair formulas (exact, no sampling noise).

(X_j, X_k, Z) trivariate normal, Z always observed.
M_j ~ Bern(Phi(a + b x_k)), M_k ~ Bern(Phi(a + b x_j)), independent given X.
"""
import numpy as np
from scipy.special import ndtr, log_ndtr
from scipy.stats import norm

np.set_printoptions(precision=6, suppress=True)

RHO_JK, RHO_JZ, RHO_KZ = 0.6, 0.5, 0.4
B = 2.0
A = norm.ppf(0.6) * np.sqrt(1 + B * B)  # marginal P(M=1) = 0.6

# conditional law of (x_j, x_k) given z
MJ_Z, MK_Z = RHO_JZ, RHO_KZ
VJ = 1 - RHO_JZ**2
VK = 1 - RHO_KZ**2
CJK = RHO_JK - RHO_JZ * RHO_KZ
# x_k | x_j, z
C1 = CJK / VJ  # coefficient on (x_j - MJ_Z z)
S2 = VK - CJK**2 / VJ  # residual variance of x_k given x_j, z


def odds(t):
    return np.exp(log_ndtr(t) - log_ndtr(-t))


def grid(L, h):
    x = np.arange(-L, L + h / 2, h)
    return x


def dens(xj, xk, z):
    """p(x_j, x_k | z) on the outer grid, shape (len(xj), len(xk))."""
    dj = xj[:, None] - MJ_Z * z
    dk = xk[None, :] - MK_Z * z
    det = VJ * VK - CJK**2
    q = (VK * dj**2 - 2 * CJK * dj * dk + VJ * dk**2) / det
    return np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(det))


def r_closed(xj, z):
    """odds of M_j = 1 given own value and z: g/(1-g), g = E[pi_j(X_k) | x_j, z]."""
    mu = MK_Z * z + C1 * (xj - MJ_Z * z)
    t = (A + B * mu) / np.sqrt(1 + B * B * S2)
    return odds(t)


def nsc_patterns(xj, xk, z, a=A, b=B):
    pj = ndtr(a + b * xk)[None, :] * np.ones((len(xj), 1))
    pk = ndtr(a + b * xj)[:, None] * np.ones((1, len(xk)))
    return pj, pk


def main_case(L, h, nz=60, verbose=True):
    xj = grid(L, h)
    xk = grid(L, h)
    zn, zw = np.polynomial.hermite_e.hermegauss(nz)
    zw = zw / zw.sum()
    oj = odds(A + B * xk)[None, :]  # odds of M_j given partner value (observed in 00 rows)
    ok = odds(A + B * xj)[:, None]  # odds of M_k given own value x_j
    pj = ndtr(A + B * xk)[None, :]
    pk = ndtr(A + B * xj)[:, None]
    XJ = xj[:, None]
    acc = {}

    def add(name, val):
        acc[name] = acc.get(name, 0.0) + val

    zstd_num = 0.0
    for z, w in zip(zn, zw):
        p = dens(xj, xk, z) * h * h * w
        P11 = p * pj * pk
        qj = ndtr(-(A + B * xk))[None, :]; qk = ndtr(-(A + B * xj))[:, None]
        P01 = p * qj * pk
        P00 = p * qj * qk
        P10 = p * pj * qk
        r = r_closed(xj, z)[:, None]
        m11 = P11.sum()
        add("mass11", m11); add("x11", (P11 * XJ).sum())
        add("mass01", P01.sum()); add("x01", (P01 * XJ).sum())
        add("mass00", P00.sum()); add("x00", (P00 * XJ).sum())
        add("mass10", P10.sum())
        P0 = P00 + P01
        add("mass0", P0.sum()); add("x0", (P0 * XJ).sum())
        zstd_num += m11 * (P01 * XJ).sum() / P01.sum()
        # weightings
        for name, base, wgt in (
            ("A: rows(0,1), w=r(xj,z)", P01, r),
            ("B: rows(0,0), w=odds_j(xk)*odds_k(xj)", P00, oj * ok),
            ("C: rows(0,0), w=odds_k(xj)*r(xj,z)", P00, ok * r),
            ("D: rows(Mj=0), w=pi_k(xj)*r(xj,z)", P0, pk * r),
        ):
            add(name + "|w", (base * wgt).sum())
            add(name + "|wx", (base * wgt * XJ).sum())
            add(name + "|w2", (base * wgt * wgt).sum())
            add(name + "|n", base.sum())
    out = {
        "L": L, "h": h,
        "P(Mj=1)": acc["mass11"] + acc["mass10"],
        "P(Mk=1)": acc["mass11"] + acc["mass01"],
        "P11": acc["mass11"], "P10": acc["mass10"], "P01": acc["mass01"], "P00": acc["mass00"],
        "target E[Xj|11]": acc["x11"] / acc["mass11"],
        "uncorr E[Xj|01]": acc["x01"] / acc["mass01"],
        "uncorr E[Xj|01] z-standardised to target": zstd_num / acc["mass11"],
        "uncorr E[Xj|00]": acc["x00"] / acc["mass00"],
        "uncorr E[Xj|Mj=0]": acc["x0"] / acc["mass0"],
    }
    for name in [k[:-2] for k in acc if k.endswith("|w")]:
        out[name + " mean"] = acc[name + "|wx"] / acc[name + "|w"]
        out[name + " mass (should equal P11)"] = acc[name + "|w"]
        out[name + " ESS/n"] = acc[name + "|w"] ** 2 / (acc[name + "|w2"] * acc[name + "|n"])
    if verbose:
        for k, v in out.items():
            print(f"  {k:55s} {v:.6g}")
    return out


def fixed_z(z, L=10.0, h=0.01):
    print(f"\n--- fixed context z = {z} (grid L={L}, h={h}) ---")
    xj = grid(L, h); xk = grid(L, h)
    p = dens(xj, xk, z) * h * h
    pj = ndtr(A + B * xk)[None, :]; pk = ndtr(A + B * xj)[:, None]
    oj = odds(A + B * xk)[None, :]; ok = odds(A + B * xj)[:, None]
    XJ = xj[:, None]
    qj = ndtr(-(A + B * xk))[None, :]; qk = ndtr(-(A + B * xj))[:, None]
    P11 = p * pj * pk; P01 = p * qj * pk; P00 = p * qj * qk; P10 = p * pj * qk
    r = r_closed(xj, z)
    mean = lambda P: (P * XJ).sum() / P.sum()
    print(f"  target  E[Xj | z, (1,1)]                 = {mean(P11):.6f}")
    print(f"  uncorr  E[Xj | z, (0,1)]  design (i)      = {mean(P01):.6f}")
    print(f"  uncorr  E[Xj | z, (0,0)]  design (ii)     = {mean(P00):.6f}")
    print(f"  uncorr  E[Xj | z, Mj=0]   pooled          = {mean(P00 + P01):.6f}")
    print(f"  full-data E[Xj | z]                       = {MJ_Z * z:.6f}")
    print(f"  A  rows(0,1) * r                          = {mean(P01 * r[:, None]):.6f}")
    print(f"  B  rows(0,0) * odds_j*odds_k              = {mean(P00 * oj * ok):.6f}")
    print(f"  C  rows(0,0) * odds_k*r                   = {mean(P00 * ok * r[:, None]):.6f}")
    print(f"  D  rows(Mj=0) * pi_k*r                    = {mean((P00 + P01) * pk * r[:, None]):.6f}")
    # factor check: density of x_j in (1,1) over density in (0,1) equals r / E_01[r]
    t = P11.sum(1) / P11.sum(); u = P01.sum(1) / P01.sum()
    keep = u > 1e-10
    fac = t[keep] / u[keep]
    pred = r[keep] / (u * r).sum()
    print(f"  factor check max|t/u / (r/E_u r) - 1| (u>1e-10) = {np.abs(fac / pred - 1).max():.3e}")
    print(f"  factor r/E_u[r] at xj=-2,-1,0,1,2: ", end="")
    for v in (-2, -1, 0, 1, 2):
        i = np.argmin(np.abs(xj - v)); print(f"{r[i] / (u * r).sum():.4g}", end="  ")
    print()
    # nested-regression identity: r(x_j,z) = E[odds_j(X_k) | x_j, z, (0,0)]
    nested = (P00 * oj).sum(1) / P00.sum(1)
    core = np.abs(xj - MJ_Z * z) < 5
    print(f"  nested-regression identity max rel err (|xj-mean|<5) = {np.abs(nested[core] / r[core] - 1).max():.3e}")
    # design (ii) factor: odds_k(x_j) * r(x_j, z)
    u2 = P00.sum(1) / P00.sum(); keep2 = u2 > 1e-10
    pred2 = (ok[:, 0] * r)[keep2] / (u2 * ok[:, 0] * r).sum()
    print(f"  design (ii) factor check max rel err = {np.abs(t[keep2] / u2[keep2] / pred2 - 1).max():.3e}")
    # case (a): at fixed x_k, law of x_j in (1,0) equals law in (0,0)
    for v in (-1.0, 0.0, 1.5):
        c = np.argmin(np.abs(xk - v))
        d10 = P10[:, c] / P10[:, c].sum(); d00 = P00[:, c] / P00[:, c].sum()
        full = p[:, c] / p[:, c].sum()
        print(f"  case (a) x_k={v:+.1f}: mean(1,0)={np.dot(d10, xj):.6f} mean(0,0)={np.dot(d00, xj):.6f} "
              f"max|dens diff|={np.abs(d10 - d00).max():.2e}; full-data cond. mean={np.dot(full, xj):.6f}")
    # tilted full conditional in (1,1): p(xj | xk, z, 11) = q_a(xj | xk) * odds_k(xj) / norm
    c = np.argmin(np.abs(xk - 0.5))
    qa = P00[:, c] / P00[:, c].sum(); tilt = qa * ok[:, 0]; tilt /= tilt.sum()
    d11 = P11[:, c] / P11[:, c].sum()
    print(f"  tilted-conditional identity at x_k=0.5: max|dens diff| = {np.abs(tilt - d11).max():.2e}")


def variants(L=9.0, h=0.015, z=0.0):
    """MCAR, MAR on Z, self-masking, hidden common cause, NSC with constant interaction. Fixed z."""
    xj = grid(L, h); xk = grid(L, h); XJ = xj[:, None]
    ones = np.ones((len(xj), len(xk)))

    def report(name, P11, P10, P01, P00, p):
        mean = lambda P: (P * XJ).sum() / P.sum()
        # NSC procedure as it would be run on data: conditional odds from the visible regressions
        with np.errstate(divide="ignore", invalid="ignore"):
            oj_fit = np.nan_to_num(P10.sum(0) / P00.sum(0), nan=0.0, posinf=0.0)  # odds P(Mj=1 | x_k, Mk=0)
            ok_fit = np.nan_to_num(P01.sum(1) / P00.sum(1), nan=0.0, posinf=0.0)  # odds P(Mk=1 | x_j, Mj=0)
            wB = oj_fit[None, :] * ok_fit[:, None]
            nested = np.nan_to_num((P00 * oj_fit[None, :]).sum(1) / P00.sum(1), nan=0.0, posinf=0.0)
        c = np.argmin(np.abs(xk - 0.0))
        d10 = P10[:, c] / P10[:, c].sum(); d00 = P00[:, c] / P00[:, c].sum()
        print(f"\n  [{name}] z={z}")
        print(f"    case (a) at x_k=0: target mean(1,0)={np.dot(d10, xj):+.5f}  trained mean(0,0)={np.dot(d00, xj):+.5f}")
        print(f"    case (b): target mean(1,1)={mean(P11):+.5f}  uncorr (0,1)={mean(P01):+.5f}  uncorr (0,0)={mean(P00):+.5f}")
        print(f"    NSC-fitted weighting B on (0,0): {mean(P00 * wB):+.5f}   NSC-fitted weighting A on (0,1): {mean(P01 * nested[:, None]):+.5f}")

    p = dens(xj, xk, z) * h * h
    # MCAR
    report("MCAR pi=0.6", p * .36, p * .24, p * .24, p * .16, p)
    # MAR on Z for M_j; M_k still depends on x_j
    pj = ndtr(A + B * z) * ones; pk = ndtr(A + B * xj)[:, None] * ones
    qj = ndtr(-(A + B * z)) * ones; qk = ndtr(-(A + B * xj))[:, None] * ones
    report("M_j MAR on Z, M_k on x_j", p * pj * pk, p * pj * qk, p * qj * pk, p * qj * qk, p)
    # baseline NSC
    pj = ndtr(A + B * xk)[None, :] * ones; qj = ndtr(-(A + B * xk))[None, :] * ones
    report("NSC baseline", p * pj * pk, p * pj * qk, p * qj * pk, p * qj * qk, p)
    # self-masking of M_j
    pj = ndtr(A + B * xj)[:, None] * ones; qj = ndtr(-(A + B * xj))[:, None] * ones
    report("self-masking M_j on x_j, M_k on x_j", p * pj * pk, p * pj * qk, p * qj * pk, p * qj * qk, p)
    # hidden common cause U ~ N(0,1) inside both probits
    for cU in (1.5,):
        un, uw = np.polynomial.hermite_e.hermegauss(80); uw = uw / uw.sum()
        sc = np.sqrt(1 + cU * cU)  # keep the marginal propensity equal to the baseline
        P11 = np.zeros_like(p); P10 = np.zeros_like(p); P01 = np.zeros_like(p); P00 = np.zeros_like(p)
        for u, w in zip(un, uw):
            pj = ndtr(sc * (A + B * xk) + cU * u)[None, :]
            pk = ndtr(sc * (A + B * xj) + cU * u)[:, None]
            qj = ndtr(-(sc * (A + B * xk) + cU * u))[None, :]
            qk = ndtr(-(sc * (A + B * xj) + cU * u))[:, None]
            P11 += w * pj * pk; P10 += w * pj * qk; P01 += w * qj * pk; P00 += w * qj * qk
        report(f"hidden common cause in both probits, c={cU}", p * P11, p * P10, p * P01, p * P00, p)
    # log-linear NSC with constant interaction: P(m|x) prop. exp(mj*aj(xk) + mk*ak(xj) + c*mj*mk)
    aj = (0.3 + 1.5 * xk)[None, :] * ones; ak = (0.3 + 1.5 * xj)[:, None] * ones; c = 1.2
    Zn = 1 + np.exp(aj) + np.exp(ak) + np.exp(aj + ak + c)
    report("log-linear NSC, constant M_j*M_k interaction c=1.2",
           p * np.exp(aj + ak + c) / Zn, p * np.exp(aj) / Zn, p * np.exp(ak) / Zn, p / Zn, p)


if __name__ == "__main__":
    print(f"setup: rho_jk={RHO_JK} rho_jz={RHO_JZ} rho_kz={RHO_KZ}; probit a={A:.4f} b={B}; "
          f"Var(x_k|x_j,z)={S2:.4f}, b^2*s^2={B*B*S2:.3f}")
    lam_max = np.linalg.eigvalsh(np.array([[1, RHO_JK], [RHO_JK, 1]])).max()
    print(f"weighting B second moment finite iff b^2 < 1/lambda_max(Sigma_jk) = {1/lam_max:.4f}  (b^2 = {B*B})")
    R2 = 1 - S2
    print(f"weighting A second moment finite iff b^2*(2R^2-1) < 1 with R^2={R2:.4f}: lhs = {B*B*(2*R2-1):.4f}")
    rows = []
    for L, h in ((4.0, 0.02), (6.0, 0.02), (8.0, 0.02), (10.0, 0.02), (12.0, 0.02), (10.0, 0.01)):
        print(f"\n=== averaged over context (Gauss-Hermite 60 nodes), x-grid L={L}, h={h} ===")
        rows.append(main_case(L, h, verbose=(L == 10.0 and h == 0.01)))
    print("\n=== grid-truncation sensitivity (ESS/n is the population ratio (E w)^2 / E w^2) ===")
    keys = [k for k in rows[0] if k.endswith("ESS/n") or k.endswith(" mean") or k.startswith("target")]
    for k in keys:
        print(f"  {k}")
        print("      " + "  ".join(f"[L={r['L']:g},h={r['h']:g}] {r[k]:.6g}" for r in rows))
    fixed_z(0.0)
    fixed_z(1.0)
    print("\n=== mechanism variants (population version of the fitted NSC procedure) ===")
    variants()
