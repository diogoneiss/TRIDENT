"""Dual-view analogue (HGB, not B2): U-view (gaps and hidden cells both NaN, B2's shape), P-view ([NULL] flag for gaps
outside S, S independent of M), one mixed model read in both views, per-column gate on a validation mask, and the
single-index tilt with an over-identification gate. Population/finite-sample check of the design's claims only."""
import sys, time, warnings
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR, HistGradientBoostingClassifier as HGBC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
warnings.filterwarnings("ignore")
D, N, NTE, NVA, REPS = 8, 4000, 1500, 1500, 2

def table(rng, n):
    L = rng.normal(size=(D, 2)) * 0.8
    z = rng.normal(size=(n, 2))
    x = z @ L.T + rng.normal(size=(n, D)) * rng.uniform(0.5, 0.9, size=D)
    return (x - x.mean(0)) / x.std(0)

def calib(score, rate, link=norm.cdf):
    f = lambda c: link(score + c).mean() - rate
    return brentq(f, -30, 30)

def mech(name, x, rng):
    n = len(x); M = np.zeros((n, D), bool)
    if name == "mcar":
        M = rng.random((n, D)) < 0.6
    elif name == "marf":            # 2 drivers never missing, others on a driver index (logit slope 1.5)
        s = x[:, :2] @ rng.normal(size=2); s = (s - s.mean()) / s.std()
        for j in range(2, D):
            sc = 1.5 * s * rng.choice([-1, 1]); c = calib(sc, 0.6, lambda t: 1 / (1 + np.exp(-t)))
            M[:, j] = rng.random(n) < 1 / (1 + np.exp(-(sc + c)))
    elif name.startswith("self"):   # probit self-masking, slope a on the column's own z
        a = float(name[4:])
        for j in range(D):
            c = calib(a * x[:, j], 0.6); M[:, j] = rng.random(n) < norm.cdf(a * x[:, j] + c)
    elif name == "xcol":            # even columns: MCAR 40% (ignorable targets); odd column k: gap driven by x_{k-1}
        for j in range(0, D, 2):
            M[:, j] = rng.random(n) < 0.4
            sc = 2.0 * x[:, j]; c = calib(sc, 0.6); M[:, j + 1] = rng.random(n) < norm.cdf(sc + c)
    return M

def view_rows(x, M, j, rng, view, rate=None, reps=1, hide_obs=True):
    """Features for target j. U: NaN at gaps and at hidden observed cells, flags 0. P: S drawn per cell at the row
    rate ignoring M; in S -> NaN, flag 0; gap outside S -> NaN, flag 1 ([NULL])."""
    out = []
    for _ in range(reps):
        n = len(x); others = [k for k in range(D) if k != j]
        p = rng.uniform(0.15, 0.75, size=(n, 1)) if rate is None else np.full((n, 1), rate)
        S = rng.random((n, D - 1)) < p
        xo, Mo = x[:, others].copy(), M[:, others]
        flag = np.zeros((n, D - 1))
        if view == "U":
            hid = Mo | (S & hide_obs)
        else:
            hid = Mo | (S & hide_obs)
            flag = (Mo & ~S).astype(float)
        xo[hid] = np.nan
        out.append(np.hstack([xo, flag]))
    return np.vstack(out)

def run(name, seed):
    rng = np.random.default_rng(seed)
    x = table(rng, N + NVA + NTE); M = mech(name, x, rng)
    tr, va, te = slice(0, N), slice(N, N + NVA), slice(N + NVA, None)
    res = dict(U=[], mixU=[], mixP=[], mixP4=[], gated=[], fire=[], tilt=[], tiltg=[], biasU=[], biastg=[], overid=[])
    se = {k: 0.0 for k in ("U", "mixU", "mixP", "mixP4", "gated", "tilt", "tiltg")}; cnt = 0; bU = btg = 0.0
    for j in range(D):
        if M[:, j].mean() == 0: continue
        obs = ~M[tr, j]; xt, Mt = x[tr][obs], M[tr][obs]; y = xt[:, j]
        XU = view_rows(xt, Mt, j, rng, "U", reps=REPS); XP = view_rows(xt, Mt, j, rng, "P", reps=REPS)
        yy = np.tile(y, REPS); h = len(XU) // 2
        mU = HGBR(max_iter=80, learning_rate=0.1).fit(XU, yy)
        idx = rng.permutation(len(XU)); a, b = idx[:h], idx[h:]            # rho = 0.5 mixture, same sample count
        mix = HGBR(max_iter=80, learning_rate=0.1).fit(np.vstack([XU[a], XP[b]]), np.concatenate([yy[a], yy[b]]))
        # validation mask (hidden observed cells, rate 0.2 on the rest, gaps in S at the same rate in the P view)
        vo = ~M[va, j]; xv, Mv = x[va][vo], M[va][vo]
        r2 = np.random.default_rng(seed * 100 + j)
        eU = (mix.predict(view_rows(xv, Mv, j, np.random.default_rng(1), "U", rate=0.2)) - xv[:, j]) ** 2
        eP = (mix.predict(view_rows(xv, Mv, j, np.random.default_rng(1), "P", rate=0.2)) - xv[:, j]) ** 2
        dlt = eU - eP; fire = (dlt.mean() > 0.01 * eU.mean()) and (dlt.mean() / (dlt.std() / np.sqrt(len(dlt))) > 2.0)
        # induced test gaps of column j
        ti = M[te, j]; xq, Mq = x[te][ti], M[te][ti]; truth = xq[:, j]
        fU = mU.predict(view_rows(xq, Mq, j, rng, "U", hide_obs=False))
        fmU = mix.predict(view_rows(xq, Mq, j, rng, "U", hide_obs=False))
        fmP = mix.predict(view_rows(xq, Mq, j, rng, "P", rate=1e-9))        # column-wise: every other gap [NULL]
        XP4 = view_rows(xq, Mq, j, rng, "P", rate=0.25); o = [k for k in range(D) if k != j]
        keep = ~Mq[:, o]; XP4[:, :D - 1][keep] = xq[:, o][keep]            # K=4 cover: observed cells never hidden
        fmP4 = mix.predict(XP4)
        fg = fmP4 if fire else fmU
        # tilt dial: slope of logit P(M_j=1) on the U prediction, validation rows; over-id gate vs full context
        Xall = view_rows(x[va], M[va], j, rng, "U", hide_obs=False); mu = mU.predict(Xall); mj = M[va, j].astype(int)
        lr = LogisticRegression(C=1e6).fit(mu[:, None], mj); bhat = lr.coef_[0, 0]
        p1 = cross_val_predict(LogisticRegression(C=1e6), mu[:, None], mj, cv=3, method="predict_proba")[:, 1]
        Xc = np.hstack([Xall, mu[:, None]])
        p2 = cross_val_predict(HGBC(max_iter=40), Xc, mj, cv=3, method="predict_proba")[:, 1]
        ll = lambda p: -np.mean(mj * np.log(np.clip(p, 1e-6, 1)) + (1 - mj) * np.log(np.clip(1 - p, 1e-6, 1)))
        base = ll(np.full(len(mj), mj.mean())); skill1 = base - ll(p1); skill2 = base - ll(p2)
        z = bhat / np.sqrt(np.linalg.inv(np.array([[np.sum(p1*(1-p1)), np.sum(p1*(1-p1)*mu)],[np.sum(p1*(1-p1)*mu), np.sum(p1*(1-p1)*mu*mu)]]))[1,1])
        s2 = np.mean((mU.predict(view_rows(xv, Mv, j, np.random.default_rng(2), "U", rate=0.2)) - xv[:, j]) ** 2)
        ok = (abs(z) > 3) and (skill2 - skill1 < 0.005)                     # self-masking plausible: single index suffices
        ft = fU + bhat * s2; ftg = fU + (bhat * s2 if ok else 0.0)
        for k, f in (("U", fU), ("mixU", fmU), ("mixP", fmP), ("mixP4", fmP4), ("gated", fg), ("tilt", ft), ("tiltg", ftg)):
            se[k] += np.sum((f - truth) ** 2)
        cnt += len(truth); bU += np.sum(fU - truth); btg += np.sum(ftg - truth)
        res["fire"].append(fire); res["overid"].append(ok)
    out = {k: np.sqrt(v / cnt) for k, v in se.items()}
    out.update(fire=np.mean(res["fire"]), tilt_on=np.mean(res["overid"]), biasU=bU / cnt, biastg=btg / cnt)
    return out

if __name__ == "__main__":
    t0 = time.time()
    print("mech      seed  U      mixU%   mixP%   mixP4%  gated%  fire  | tilt%   tiltg%  tilt_on biasU  bias_tg")
    for name in sys.argv[1:]:
        rows = []
        for seed in (1, 2, 3):
            r = run(name, seed); rows.append(r)
            rel = lambda k: 100 * (r[k] / r["U"] - 1)
            print(f"{name:9s} {seed}    {r['U']:.3f} {rel('mixU'):+6.1f} {rel('mixP'):+7.1f} {rel('mixP4'):+7.1f} {rel('gated'):+7.1f}  {r['fire']:.2f}  | {rel('tilt'):+6.1f} {rel('tiltg'):+7.1f}   {r['tilt_on']:.2f}  {r['biasU']:+.3f} {r['biastg']:+.3f}", flush=True)
    print("seconds", round(time.time() - t0))
