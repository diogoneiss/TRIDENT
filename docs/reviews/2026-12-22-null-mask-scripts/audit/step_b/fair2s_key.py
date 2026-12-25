"""Key arms only, to get a second split / a second table cheaply. Throwaway.

    python fair2s_key.py <csv> <rows> <first split> <n splits> <pair|twin|both> [--drop a b] [--order c d ...]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from fair2s import HGB, mean_of, table, two_stage_multi  # noqa: E402
from nsc_odds_analogue import KW, chain, two_stage  # noqa: E402
from xcol_analogue import drivers, make_mask  # noqa: E402


def run(Z, M, split_seed, reps=2):
    n, d = Z.shape
    rng = np.random.default_rng(split_seed)
    test = np.zeros(n, bool)
    test[rng.choice(n, size=n // 5, replace=False)] = True
    train = ~test
    Zgap = np.where(M, np.nan, Z)
    g = lambda *k: np.random.default_rng([split_seed, *k])  # noqa: E731
    fills = {
        "chain": chain(Z, M, train, g(5)),
        "2S draw": two_stage(Z, M, train, g(9), draw=True),
        "2S mean": two_stage(Z, M, train, g(10), draw=False),
        "2S draw x10": two_stage_multi(Z, M, train, g(23), m=10),
        "2S draw avg5": mean_of([two_stage(Z, M, train, g(24, r), draw=True) for r in range(5)]),
    }
    out = {}
    for j in range(d):
        ks = drivers(j, d, 1)
        if not ks:
            continue
        others = [c for c in range(d) if c != j]
        tr = np.where(train & ~M[:, j])[0]
        te = np.where(test & M[:, j])[0]
        stream = np.random.default_rng([split_seed, j, 4])
        xb = []
        for _ in range(reps):
            p = stream.uniform(0.15, 0.75, size=len(tr))[:, None]
            x = np.where(stream.random((len(tr), d - 1)) < p, np.nan, Zgap[np.ix_(tr, others)])
            xb.append(np.hstack([x, M[np.ix_(tr, others)].astype(float)]))
        tb = np.hstack([Zgap[np.ix_(te, others)], M[np.ix_(te, others)].astype(float)])
        preds = {"B": HGB(**KW).fit(np.vstack(xb), np.tile(Z[tr, j], reps)).predict(tb)}
        for name, f in fills.items():
            preds[name] = f[j][te]
        out[j] = {"pm": M[te, ks[0]], **{a: p - Z[te, j] for a, p in preds.items()}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("rows", type=int)
    ap.add_argument("first", type=int)
    ap.add_argument("splits", type=int)
    ap.add_argument("which", choices=["pair", "twin", "both"])
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--order", nargs="*", default=[])
    o = ap.parse_args()
    frame = pd.read_csv(o.path)
    if o.rows and len(frame) > o.rows:
        frame = frame.sample(o.rows, random_state=0)
    features = frame.drop(columns=["class", *o.drop])
    features = features[[*o.order, *[c for c in features.columns if c not in o.order]]]
    X = features.to_numpy(float)
    Z = (X - X.mean(0)) / X.std(0)
    n, d = Z.shape
    print(f"{o.path}: n={n} d={d} pct=0.6 slope=2.0 splits={list(range(o.first, o.first + o.splits))} mask_seed=4242")
    print("columns: " + " ".join(features.columns))
    for label, mcar in (("pair", False), ("twin", True)):
        if o.which not in (label, "both"):
            continue
        M = make_mask(Z, 0.6, 2.0, 4242, 1, mcar)
        start = time.time()
        runs = [run(Z, M, s) for s in range(o.first, o.first + o.splits)]
        rmse, bias = table(runs, True)
        gain = np.median(rmse["chain"] / rmse["B"] - 1)
        print(f"\n== {label} ({time.time() - start:.0f}s) == partner missing")
        for a in rmse:
            vs_b = np.median(rmse[a] / rmse["B"] - 1)
            print(f"    {a:<14} rmse median {np.median(rmse[a]):.4f} | vs B {vs_b:+.1%} | vs chain {np.median(rmse[a] / rmse['chain'] - 1):+.1%}"
                  f" | share of chain gain {vs_b / gain:+.2f} | |bias| median {np.median(np.abs(bias[a])):.3f} | bias per column "
                  + " ".join(f"{b:+.2f}" for b in bias[a]) + " | vs B per column " + " ".join(f"{v:+.1%}" for v in rmse[a] / rmse["B"] - 1))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
