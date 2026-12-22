"""Continuous Gaussian toy with the generator's fixed-count draw (weighted sampling without replacement, 60% per column)."""
from __future__ import annotations

import sys
import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm, wasserstein_distance
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

warnings.filterwarnings("ignore")
N, PCT = 50_000, 0.60
COUNT = int(round(N * PCT))
COV = np.array([[1.0, 0.6, 0.5], [0.6, 1.0, 0.3], [0.5, 0.3, 1.0]])  # (j, k, o)
BETA_FULL = np.linalg.solve(COV[1:, 1:], COV[0, 1:])  # complete-data E[X_j | x_k, x_o]


def weights(driver: np.ndarray, slope: float) -> np.ndarray:
    z = (driver - driver.mean()) / driver.std()
    return norm.cdf(slope * z)


def draw(w: np.ndarray, seed: int, position: int) -> np.ndarray:
    """The generator's draw (datasets/mnar_family.py, hide): exactly COUNT cells, choice without replacement."""
    stream = np.random.default_rng(np.random.SeedSequence([seed, position]))
    m = np.zeros(len(w), dtype=bool)
    m[stream.choice(len(w), size=COUNT, replace=False, p=w / w.sum())] = True
    return m


def inclusion(w: np.ndarray) -> tuple[np.ndarray, float]:
    """Large-n inclusion probability of successive sampling: 1 - exp(-c w), c solving the count."""
    c = brentq(lambda c: (1 - np.exp(-c * w)).mean() - PCT, 1e-6, 1e6)
    return 1 - np.exp(-c * w), c


def spline_logit(x: np.ndarray, y: np.ndarray):
    model = make_pipeline(SplineTransformer(n_knots=8, degree=3, extrapolation="linear"), LogisticRegression(C=1e3, max_iter=3000))
    return model.fit(x.reshape(len(x), -1), y)


def hgb(x, y, w=None, loss="squared_error"):
    return HistGradientBoostingRegressor(max_iter=80, learning_rate=0.1, loss=loss, random_state=0).fit(x, y, sample_weight=w)


def wmean(x, w):
    return float(np.sum(x * w) / np.sum(w))


def ess(w):
    return float(np.sum(w) ** 2 / np.sum(w * w))


def part0(slopes):
    print("=== PART 0. What is the propensity under the fixed-count draw? (one fixed X, mask of column j redrawn 300 times) ===")
    rng = np.random.default_rng(123)
    x = rng.multivariate_normal(np.zeros(3), COV, size=N)
    for slope in slopes:
        w = weights(x[:, 1], slope)
        pi, c = inclusion(w)
        freq = np.zeros(N)
        R = 300
        for r in range(R):
            freq += draw(w, 10_000 + r, 0)
        freq /= R
        order = np.argsort(pi)
        bins = np.array_split(order, 20)
        gap = max(abs(freq[b].mean() - pi[b].mean()) for b in bins)
        naive = PCT * w / w.mean()
        print(f"slope {slope}: c={c:6.2f}  max pi={pi.max():.4f}  max odds={pi.max() / (1 - pi.max()):9.1f}  share of rows with pi>0.9: {np.mean(pi > 0.9):.3f}, >0.99: {np.mean(pi > 0.99):.3f}"
              f" | max |MC freq - (1-exp(-c w))| over 20 quantile bins = {gap:.4f}"
              f" | 'pi proportional to w' would give max {naive.max():.3f} and bin error {max(abs(freq[b].mean() - naive[b].mean()) for b in bins):.3f}")


def one(slope: float, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 999]))
    x = rng.multivariate_normal(np.zeros(3), COV, size=N)
    xj, xk, xo = x[:, 0], x[:, 1], x[:, 2]
    wj, wk = weights(xk, slope), weights(xj, slope)
    mj, mk = draw(wj, seed, 0), draw(wk, seed, 1)
    pij, _ = inclusion(wj)
    pik, _ = inclusion(wk)
    oj_true, ok_true = pij / (1 - pij), pik / (1 - pik)
    r: dict[str, float] = {}
    s00, s01, s10, s11 = ~mj & ~mk, ~mj & mk, mj & ~mk, mj & mk
    for name, s in [("n00", s00), ("n01", s01), ("n10", s10), ("n11", s11)]:
        r[name] = float(s.sum())

    # ---- propensities, fitted on rows where the driver is observed ----
    fj = spline_logit(xk[~mk], mj[~mk])
    fk = spline_logit(xj[~mj], mk[~mj])
    pj_hat = np.clip(fj.predict_proba(xk.reshape(-1, 1))[:, 1], 1e-6, 1 - 1e-6)  # evaluated with the true x_k (toy only)
    pk_hat = np.clip(fk.predict_proba(xj.reshape(-1, 1))[:, 1], 1e-6, 1 - 1e-6)
    oj_hat, ok_hat = pj_hat / (1 - pj_hat), pk_hat / (1 - pk_hat)
    r["pi_j rmse on fit rows (M_k=0)"] = float(np.sqrt(np.mean((pj_hat - pij)[~mk] ** 2)))
    r["pi_j rmse on rows M_k=1"] = float(np.sqrt(np.mean((pj_hat - pij)[mk] ** 2)))
    r["pi_j max"] = float(pij.max())
    # naive empirical rate among rows with M_k=0 vs overall
    r["P(Mj=1|Mk=0)"] = float(mj[~mk].mean())
    r["P(Mj=1|Mk=1)"] = float(mj[mk].mean())

    # ---- conditional independence of M_j and M_k given X (fixed count): corr of residuals ----
    r["corr(Mj-pi_j, Mk-pi_k)"] = float(np.corrcoef(mj - pij, mk - pik)[0, 1])

    # ================= CASE (a) =================
    Xa = np.column_stack([xk, xo])
    ma = hgb(Xa[s00], xj[s00])
    pred = ma.predict(Xa[s10])
    truth = xj[s10]
    r["a: mean resid hidden-cell model on (1,0) gaps"] = float(np.mean(pred - truth))
    r["a: rmse hidden-cell model on (1,0) gaps"] = float(np.sqrt(np.mean((pred - truth) ** 2)))
    full = Xa[s10] @ BETA_FULL
    r["a: mean resid complete-data E[Xj|xk,xo] on (1,0) gaps"] = float(np.mean(full - truth))
    r["a: rmse complete-data E[Xj|xk,xo] on (1,0) gaps"] = float(np.sqrt(np.mean((full - truth) ** 2)))
    idx = np.flatnonzero(s10)
    half = np.arange(len(idx)) % 2 == 0
    orc = np.empty(len(idx))
    for h in (True, False):
        orc[half == (not h)] = hgb(Xa[idx[half == h]], xj[idx[half == h]]).predict(Xa[idx[half == (not h)]])
    r["a: rmse cross-fit oracle on (1,0) gaps"] = float(np.sqrt(np.mean((orc - truth) ** 2)))
    top = xk[s10] >= np.quantile(xk[s10], 0.8)
    r["a: mean resid, top 20% of the gaps' x_k"] = float(np.mean((pred - truth)[top]))
    r["a: training rows (0,0) above the gaps' 80th pct of x_k"] = float(np.sum(xk[s00] >= np.quantile(xk[s10], 0.8)))
    r["a: gaps above it"] = float(top.sum())
    maw = hgb(Xa[s00], xj[s00], w=oj_hat[s00])
    predw = maw.predict(Xa[s10])
    r["a: rmse hidden-cell model + input-only odds weight"] = float(np.sqrt(np.mean((predw - truth) ** 2)))
    r["a: mean resid, top 20%, with input-only odds weight"] = float(np.mean((predw - truth)[top]))

    # ================= CASE (b), stage A: the law of X_j among (1,1) gaps =================
    t = xj[s11]
    r["bA: target mean"] = float(t.mean())

    def law_err(tag, vals, w=None):
        w = np.ones(len(vals)) if w is None else w
        r[f"bA mean err: {tag}"] = wmean(vals, w) - float(t.mean())
        r[f"bA W1: {tag}"] = float(wasserstein_distance(vals, t, u_weights=w))
        if tag.startswith("E"):
            r[f"bA ESS: {tag}"] = ess(w)
            r[f"bA max w share: {tag}"] = float(w.max() / w.sum())

    law_err("N1 rows(0,1) unweighted", xj[s01])
    law_err("N2 rows(0,0) unweighted", xj[s00])
    law_err("N3 all rows with X_j observed", xj[~mj])
    law_err("E1 oracle odds", xj[s00], (oj_true * ok_true)[s00])
    w1 = (oj_hat * ok_hat)[s00]
    law_err("E1 estimated odds", xj[s00], w1)
    law_err("E1 estimated odds, clipped p99", xj[s00], np.minimum(w1, np.quantile(w1, 0.99)))
    law_err("E1 estimated odds, clipped p90", xj[s00], np.minimum(w1, np.quantile(w1, 0.90)))
    # E2: weight = E[odds_j(X_k) | x_j, x_o, M=(0,0)], fitted on (0,0) rows, applied to (0,1) rows
    Xb = np.column_stack([xj, xo])
    w2o = np.maximum(hgb(Xb[s00], oj_true[s00], loss="poisson").predict(Xb[s01]), 1e-9)
    w2 = np.maximum(hgb(Xb[s00], oj_hat[s00], loss="poisson").predict(Xb[s01]), 1e-9)
    law_err("E2 oracle odds", xj[s01], w2o)
    law_err("E2 estimated odds", xj[s01], w2)
    # E3: every row with X_j observed, partner hidden whatever its status; weight pi_k(x_j) * E[odds_j(X_k)|x_j,x_o,cc]
    sj = ~mj
    w2_all_o, w2_all = np.empty(N), np.empty(N)
    w2_all_o[s01], w2_all[s01] = w2o, w2
    pois = HistGradientBoostingRegressor(max_iter=80, learning_rate=0.1, loss="poisson", random_state=0)
    w2_all_o[s00] = np.maximum(cross_val_predict(pois, Xb[s00], oj_true[s00], cv=5), 1e-9)
    w2_all[s00] = np.maximum(cross_val_predict(pois, Xb[s00], oj_hat[s00], cv=5), 1e-9)
    w3o, w3 = (pik * w2_all_o)[sj], (pk_hat * w2_all)[sj]
    law_err("E3 oracle", xj[sj], w3o)
    law_err("E3 estimated", xj[sj], w3)
    ek = hgb(Xb[s00], xk[s00]).predict(Xb[s01])
    pj_plug = np.clip(fj.predict_proba(ek.reshape(-1, 1))[:, 1], 1e-6, 1 - 1e-6)
    law_err("E2-Jensen odds_j(E[X_k|.])", xj[s01], pj_plug / (1 - pj_plug))
    q = mj[mk].mean()
    law_err("Ex missing-covariate propensity odds (constant)", xj[s01], np.full(s01.sum(), q / (1 - q)))

    # ================= CASE (b), stage B: predict X_j from x_o for the (1,1) gaps =================
    Xo = xo.reshape(-1, 1)
    idx = np.flatnonzero(s11)
    half = np.arange(len(idx)) % 2 == 0
    orc = np.empty(len(idx))
    for h in (True, False):
        orc[half == (not h)] = hgb(Xo[idx[half == h]], xj[idx[half == h]]).predict(Xo[idx[half == (not h)]])
    r["bB rmse: cross-fit oracle"] = float(np.sqrt(np.mean((orc - t) ** 2)))

    def reg(tag, rows, w=None):
        p = hgb(Xo[rows], xj[rows], w=w).predict(Xo[s11])
        r[f"bB mean resid: {tag}"] = float(np.mean(p - t))
        r[f"bB rmse: {tag}"] = float(np.sqrt(np.mean((p - t) ** 2)))

    reg("N1 rows(0,1) unweighted", s01)
    reg("N2 rows(0,0) unweighted", s00)
    reg("E1 oracle odds", s00, (oj_true * ok_true)[s00])
    reg("E1 estimated odds", s00, w1)
    reg("E1 estimated odds, clipped p99", s00, np.minimum(w1, np.quantile(w1, 0.99)))
    reg("E2 oracle odds", s01, w2o)
    reg("E2 estimated odds", s01, w2)
    reg("E3 oracle", sj, w3o)
    reg("E3 estimated", sj, w3)
    return r


def multi(slope: float, seed: int) -> dict[str, float]:
    """M_j driven by (x_k, x_l); M_k driven by x_j; M_l uniform. Target: mean of X_j among gaps with M=(1,1,0)."""
    cov = np.array([[1.0, 0.6, 0.5], [0.6, 1.0, 0.4], [0.5, 0.4, 1.0]])  # (j, k, l)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 555]))
    x = rng.multivariate_normal(np.zeros(3), cov, size=N)
    xj, xk, xl = x.T
    wj = weights(xk + xl, slope)
    wk = weights(xj, slope)
    mj, mk, ml = draw(wj, seed, 0), draw(wk, seed, 1), draw(np.ones(N), seed, 2)
    pij, _ = inclusion(wj)
    pik, _ = inclusion(wk)
    s000, s110 = ~mj & ~mk & ~ml, mj & mk & ~ml
    t = xj[s110].mean()
    D = np.column_stack([xk, xl])
    r: dict[str, float] = {"n000": float(s000.sum()), "n(drivers complete)": float((~mk & ~ml).sum()), "target mean": float(t)}
    fk = spline_logit(xj[~mj], mk[~mj])
    pk_hat = np.clip(fk.predict_proba(xj.reshape(-1, 1))[:, 1], 1e-6, 1 - 1e-6)
    ok = pk_hat / (1 - pk_hat)
    fits = {}
    # (i) rows complete on the driver set
    cc = ~mk & ~ml
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=8, early_stopping=True, random_state=0)
    p = np.full(N, 0.5)
    p[cc] = cross_val_predict(clf, D[cc], mj[cc], cv=5, method="predict_proba")[:, 1]
    fits["complete-driver rows only (HGB, cross-fitted)"] = p
    fits["complete-driver rows only (HGB, in-sample, 150 trees)"] = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(D[cc], mj[cc]).predict_proba(D)[:, 1]
    sp = make_pipeline(SplineTransformer(n_knots=6, degree=3, extrapolation="linear"), LogisticRegression(C=1e3, max_iter=3000)).fit(D[cc], mj[cc])
    fits["complete-driver rows only (additive spline logit)"] = sp.predict_proba(D)[:, 1]
    # (ii) every row, missing covariates as NaN (tree-native)
    Dn = D.copy()
    Dn[mk, 0] = np.nan
    Dn[ml, 1] = np.nan
    fits["all rows, NaN covariates (HGB native, cross-fitted)"] = cross_val_predict(clf, Dn, mj, cv=5, method="predict_proba")[:, 1]
    # (iii) every row, mean-impute + indicators, additive logistic
    Di = np.column_stack([np.where(mk, xk[~mk].mean(), xk), np.where(ml, xl[~ml].mean(), xl), mk, ml]).astype(float)
    lr = LogisticRegression(C=1e3, max_iter=3000).fit(Di, mj)
    fits["all rows, mean-impute + indicators (logistic)"] = lr.predict_proba(np.column_stack([xk, xl, np.zeros(N), np.zeros(N)]))[:, 1]
    from sklearn.compose import ColumnTransformer
    spi = make_pipeline(ColumnTransformer([("s", SplineTransformer(n_knots=6, degree=3, extrapolation="linear"), [0, 1])], remainder="passthrough"),
                        LogisticRegression(C=1e3, max_iter=5000)).fit(Di, mj)
    fits["all rows, mean-impute + indicators (additive spline logit)"] = spi.predict_proba(np.column_stack([xk, xl, np.zeros(N), np.zeros(N)]))[:, 1]
    lr2 = LogisticRegression(C=1e3, max_iter=3000).fit(D[cc], mj[cc])
    fits["complete-driver rows only (linear logistic)"] = lr2.predict_proba(D)[:, 1]
    # (iv) drop a driver: propensity on x_k only (rows with x_k observed)
    f1 = spline_logit(xk[~mk], mj[~mk])
    fits["one driver only, pi_j(x_k) (spline logit)"] = f1.predict_proba(xk.reshape(-1, 1))[:, 1]
    fits["oracle"] = pij
    r["unweighted rows (0,1,0) mean err"] = float(xj[~mj & mk & ~ml].mean() - t)
    r["unweighted rows (0,0,0) mean err"] = float(xj[s000].mean() - t)
    for tag, p in fits.items():
        p = np.clip(p, 1e-6, 1 - 1e-6)
        r[f"pi rmse at complete rows: {tag}"] = float(np.sqrt(np.mean((p - pij)[s000] ** 2)))
        r[f"logit rmse at complete rows: {tag}"] = float(np.sqrt(np.mean((np.log(p / (1 - p)) - np.log(pij / (1 - pij)))[s000] ** 2)))
        w = (p / (1 - p) * ok)[s000]
        r[f"E1 mean err: {tag}"] = wmean(xj[s000], w) - float(t)
    return r


def summarise(rows: list[dict[str, float]], title: str) -> None:
    print(title)
    keys = list(rows[0])
    for k in keys:
        v = np.array([row[k] for row in rows])
        print(f"   {k:62s} {v.mean():10.4f}  (MC se {v.std(ddof=1) / np.sqrt(len(v)):.4f}; sd {v.std(ddof=1):.4f})")


if __name__ == "__main__":
    import time
    part = sys.argv[1]
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    slopes = [float(v) for v in sys.argv[3:]] or [0.5, 1.0, 2.0, 4.0]
    t0 = time.time()
    if part == "part0":
        part0(slopes)
    elif part == "pair":
        for slope in slopes:
            rows = [one(slope, s) for s in range(seeds)]
            summarise(rows, f"\n=== PAIR, slope {slope}, n={N}, exactly {COUNT} gaps per column, {seeds} seeds ===")
            print(f"   [elapsed {time.time() - t0:.0f}s]")
            sys.stdout.flush()
    elif part == "multi":
        for slope in slopes:
            rows = [multi(slope, s) for s in range(seeds)]
            summarise(rows, f"\n=== TWO DRIVERS, slope {slope}, {seeds} seeds: target mean of X_j among M=(1,1,0) gaps ===")
            print(f"   [elapsed {time.time() - t0:.0f}s]")
