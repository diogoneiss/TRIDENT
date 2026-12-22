"""HGB analogue of the no-self-censoring (block-parallel) control. Not B2.

    python xcol.py <path to <base>_00nan.csv> [--pcts 0.2 0.4 0.6] [--slope 2.0] [--fan 1] [--log]

Mask: column j loses round(n*pct) cells, drawn without replacement with weights Phi(slope * s_j),
s_j the standardised value of j's driver(s): its pair partner (fan 1) or the next `fan` columns.
No column drives its own gap; each column has its own stream, so indicators are independent given X.
The MCAR twin uses unit weights at the same counts and streams.

Arms, one HGB per target column, trained on rows where the target is observed:
  A  "single token": inputs NaN at real gaps and at extra hidden cells (row rate U(0.15, 0.75));
     nothing tells the two apart. Read: real gaps as NaN.
  B  "two tokens":   A's inputs plus the real-gap indicator of every other column.
  C  "pattern only": no extra hiding, NaN = real gap (matched density, one column asked at a time).
Scored on the induced gaps of held-out rows, RMSE and MAE in complete-table SD units.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score


def drivers(j: int, d: int, fan: int) -> list[int]:
    if fan == 1:
        k = j + 1 if j % 2 == 0 else j - 1
        return [k] if k < d else []
    return [(j + t) % d for t in range(1, fan + 1)]


def make_mask(Z: np.ndarray, pct: float, slope: float, seed: int, fan: int, mcar: bool) -> np.ndarray:
    n, d = Z.shape
    count = int(round(n * pct))
    M = np.zeros((n, d), bool)
    for j in range(d):
        ds = drivers(j, d, fan)
        if mcar or not ds:
            w = np.ones(n)
        else:
            s = Z[:, ds].sum(1)
            s = (s - s.mean()) / s.std()
            w = norm.cdf(slope * s)
        rng = np.random.default_rng(np.random.SeedSequence([seed, j]))
        M[rng.choice(n, size=count, replace=False, p=w / w.sum()), j] = True
    return M


def run(Z: np.ndarray, M: np.ndarray, split_seed: int, reps: int, cols: list[int]) -> dict[str, np.ndarray]:
    n, d = Z.shape
    rng = np.random.default_rng(split_seed)
    test = np.zeros(n, bool)
    test[rng.choice(n, size=n // 5, replace=False)] = True
    Zgap = np.where(M, np.nan, Z)
    out = {k: {} for k in ("A", "B", "C")}
    for j in cols:
        others = [c for c in range(d) if c != j]
        tr = np.where(~test & ~M[:, j])[0]
        te = np.where(test & M[:, j])[0]
        if len(te) < 5 or len(tr) < 50:
            continue
        blocks_a, blocks_b, ys = [], [], []
        for _ in range(reps):
            p = rng.uniform(0.15, 0.75, size=len(tr))[:, None]
            hid = rng.random((len(tr), d - 1)) < p
            xin = np.where(hid, np.nan, Zgap[np.ix_(tr, others)])
            blocks_a.append(xin)
            blocks_b.append(np.hstack([xin, M[np.ix_(tr, others)].astype(float)]))
            ys.append(Z[tr, j])
        y = np.concatenate(ys)
        xa, xb = np.vstack(blocks_a), np.vstack(blocks_b)
        xc = Zgap[np.ix_(tr, others)]
        ta = Zgap[np.ix_(te, others)]
        tb = np.hstack([ta, M[np.ix_(te, others)].astype(float)])
        truth = Z[te, j]
        kw = dict(max_iter=150, learning_rate=0.1, random_state=0, early_stopping=False)  # the default turns on above 10,000 samples
        pa = HistGradientBoostingRegressor(**kw).fit(xa, y).predict(ta)
        pb = HistGradientBoostingRegressor(**kw).fit(xb, y).predict(tb)
        pc = HistGradientBoostingRegressor(**kw).fit(xc, Z[tr, j]).predict(ta)
        for k, pred in (("A", pa), ("B", pb), ("C", pc)):
            e = pred - truth
            out[k][j] = (np.sqrt(np.mean(e**2)), np.mean(np.abs(e)), np.mean(e))
            out.setdefault("cells", {}).setdefault(j, {})[k] = e
        ds = drivers(j, d, 1)
        out["cells"][j]["partner_missing"] = M[te, ds[0]] if ds else np.zeros(len(te), bool)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--pcts", nargs="+", type=float, default=[0.2, 0.4, 0.6])
    ap.add_argument("--slope", type=float, default=2.0)
    ap.add_argument("--fan", type=int, default=1)
    ap.add_argument("--log", action="store_true", help="work on log1p values (generator and scores)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--splits", type=int, default=2)
    ap.add_argument("--maxcols", type=int, default=0)
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--detail", action="store_true", help="per column, and partner observed vs missing")
    ap.add_argument("--rows", type=int, default=0)
    o = ap.parse_args(argv)
    frame = pd.read_csv(o.path)
    if o.rows and len(frame) > o.rows:
        frame = frame.sample(o.rows, random_state=0)
    X = frame.drop(columns=["class", *o.drop]).to_numpy(float)
    if o.log:
        X = np.log1p(X - X.min(0))
    keep = X.std(0) > 0
    Z = (X[:, keep] - X[:, keep].mean(0)) / X[:, keep].std(0)
    names = [c for c, k in zip(frame.drop(columns=["class", *o.drop]).columns, keep) if k]
    n, d = Z.shape
    cols = list(range(d)) if not o.maxcols else list(range(min(d, o.maxcols)))
    print(f"{o.path}: n={n} d={d} slope={o.slope} fan={o.fan} log={o.log} reps={o.reps} splits={o.splits}")
    for pct in o.pcts:
        res = {}
        for name, mcar in (("xcol", False), ("mcar", True)):
            M = make_mask(Z, pct, o.slope, 4242, o.fan, mcar)
            if not mcar:
                aucs = []
                for j in range(d):
                    ds = drivers(j, d, o.fan)
                    if ds:
                        aucs.append(roc_auc_score(M[:, j], Z[:, ds].sum(1)))
                # pairwise indicator odds ratio within pairs (should sit near 1 given X; marginal shown)
                shift = np.mean([(Z[M[:, j], drivers(j, d, o.fan)[0]].mean() - Z[~M[:, j], drivers(j, d, o.fan)[0]].mean())
                                 for j in range(d) if drivers(j, d, o.fan)])
                seen = []
                for j in range(d):
                    ds = drivers(j, d, o.fan)
                    if ds:
                        s_ = Z[:, ds].sum(1)
                        top = s_ >= np.quantile(s_, 0.9)
                        seen.append((~M[top, j]).mean())
                print(f"  pct {pct}: driver->gap AUC median {np.median(aucs):.3f}; driver shift gap-vs-seen {shift:+.3f} SD; "
                      f"observed share in the driver's top decile: median {np.median(seen):.3f}, min {np.min(seen):.3f}")
            t0 = time.time()
            runs = [run(Z, M, s, o.reps, cols) for s in range(o.splits)]
            common = sorted(set.intersection(*[set(r["A"]) for r in runs]))
            res[name] = {k: np.mean([[r[k][j] for j in common] for r in runs], axis=0) for k in ("A", "B", "C")}
            print(f"    {name}: {time.time() - t0:.0f}s, {len(res[name]['A'])} columns")
            if o.detail:
                for idx, j in enumerate(common):
                    a, b = res[name]["A"][idx], res[name]["B"][idx]
                    parts = []
                    for flag, label in ((False, "partner seen"), (True, "partner missing")):
                        ea = np.concatenate([r["cells"][j]["A"][r["cells"][j]["partner_missing"] == flag] for r in runs])
                        eb = np.concatenate([r["cells"][j]["B"][r["cells"][j]["partner_missing"] == flag] for r in runs])
                        if len(ea) >= 5:
                            parts.append(f"{label} n={len(ea)}: bias A {ea.mean():+.3f} B {eb.mean():+.3f}, "
                                         f"rmse B/A {np.sqrt((eb**2).mean()) / np.sqrt((ea**2).mean()) - 1:+.1%}")
                    print(f"      {names[j]:>12} rmse A {a[0]:.3f} B/A {b[0] / a[0] - 1:+.1%} | " + " | ".join(parts))
        line = {}
        for name in ("xcol", "mcar"):
            a, b, c = (res[name][k] for k in ("A", "B", "C"))
            for arm, v in (("B", b), ("C", c)):
                rel = (v[:, 0] - a[:, 0]) / a[:, 0]
                relmae = (v[:, 1] - a[:, 1]) / a[:, 1]
                line[(name, arm)] = (np.median(rel), np.mean(v[:, 0]) / np.mean(a[:, 0]) - 1, np.median(relmae),
                                     np.mean(rel < 0), rel)
            print(f"    {name}: A rmse mean {a[:, 0].mean():.4f} mae {a[:, 1].mean():.4f} bias {a[:, 2].mean():+.4f} | "
                  f"B bias {b[:, 2].mean():+.4f} | C bias {c[:, 2].mean():+.4f}")
        for arm in ("B", "C"):
            x, m = line[("xcol", arm)], line[("mcar", arm)]
            did = x[4] - m[4] if len(x[4]) == len(m[4]) else np.array([np.nan])
            print(f"    arm {arm} vs A  xcol: median {x[0]:+.2%} (ratio of means {x[1]:+.2%}), MAE median {x[2]:+.2%}, "
                  f"better on {x[3]:.0%} of columns | mcar: median {m[0]:+.2%} (ratio {m[1]:+.2%}), MAE {m[2]:+.2%} | "
                  f"DiD median {np.median(did):+.2%}, mean {np.mean(did):+.2%}")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
