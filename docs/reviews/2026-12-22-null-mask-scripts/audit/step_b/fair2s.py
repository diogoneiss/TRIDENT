"""Step B check: fill-once variants against the chain, on the synthetic table. Throwaway.

Imports chain / two_stage / KW from the COPY of nsc_odds_analogue.py next to this file (unchanged copy).
Arms B, B0, chain, chain 1, chain 2, chain pt, 2S draw, 2S mean use the original code and the original streams.
New arms:
  2S mean hid    stage-1 fills for target j made WITHOUT j's value and WITHOUT j's flag, for every row (d-1 models per target)
  2S mean hidF   the same, j's value hidden but j's gap flag kept as a stage-1 input
  2S draw hid    as 2S mean hid, with a residual draw
  2S draw x10    stage 1 fitted once; 10 draw-filled tables; stage 2 fitted ONCE on the 10 stacked; read averaged over the 10 fills
  2S draw avg10  mean of 10 independent original two_stage(draw=True) runs (10 stage-2 fits)
  chain 2 avg10  mean of 10 independent original chain(sweeps=2, keep=1) runs
  chain 13 last  original chain, 13 sweeps, keep=1 (many sweeps, no averaging)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from nsc_odds_analogue import KW, chain, two_stage  # noqa: E402
from xcol_analogue import drivers, make_mask  # noqa: E402

HGB = HistGradientBoostingRegressor


def two_stage_checked(Z, M, train, stream, draw):
    """The original two_stage body, verbatim, plus leak assertions. Returns (total, stage-1 gap fills)."""
    n, d = Z.shape
    gapped = np.where(M, np.nan, Z)
    flags = M.astype(float)
    filled = Z.copy()
    for j in range(d):
        others = [c for c in range(d) if c != j]
        x = np.hstack([gapped[:, others], flags[:, others]])
        rows = np.where(train & ~M[:, j])[0]
        assert train[rows].all() and not M[rows, j].any()
        held = stream.random(len(rows)) < 0.2
        model = HGB(**KW).fit(x[rows[~held]], Z[rows[~held], j])
        residual = Z[rows[held], j] - model.predict(x[rows[held]])
        gaps = np.where(M[:, j])[0]
        filled[gaps, j] = model.predict(x[gaps]) + (stream.choice(residual, size=len(gaps)) if draw else 0.0)
    assert not np.any(filled[M] == Z[M]), "a gap cell still holds the truth"
    assert np.array_equal(filled[~M], Z[~M])
    total = {j: np.zeros(n) for j in range(d)}
    for j in range(d):
        others = [c for c in range(d) if c != j]
        x = np.hstack([filled[:, others], flags[:, others]])
        rows = np.where(train & ~M[:, j])[0]
        gaps = np.where(M[:, j])[0]
        total[j][gaps] = HGB(**KW).fit(x[rows], Z[rows, j]).predict(x[gaps])
    return total, filled


def two_stage_hidden(Z, M, train, stream, draw, keep_flag):
    """Fill once, train once, but every fill used for target j was made with j's value hidden, in every row."""
    n, d = Z.shape
    gapped = np.where(M, np.nan, Z)
    flags = M.astype(float)
    total = {j: np.zeros(n) for j in range(d)}
    for j in range(d):
        filled = Z.copy()
        for c in range(d):
            if c == j:
                continue
            vals = [q for q in range(d) if q not in (c, j)]
            flg = [q for q in range(d) if q != c and (keep_flag or q != j)]
            x = np.hstack([gapped[:, vals], flags[:, flg]])
            rows = np.where(train & ~M[:, c])[0]
            held = stream.random(len(rows)) < 0.2
            model = HGB(**KW).fit(x[rows[~held]], Z[rows[~held], c])
            residual = Z[rows[held], c] - model.predict(x[rows[held]])
            gaps = np.where(M[:, c])[0]
            filled[gaps, c] = model.predict(x[gaps]) + (stream.choice(residual, size=len(gaps)) if draw else 0.0)
        others = [c for c in range(d) if c != j]
        assert not np.any(filled[:, others][M[:, others]] == Z[:, others][M[:, others]])
        x = np.hstack([filled[:, others], flags[:, others]])
        rows = np.where(train & ~M[:, j])[0]
        gaps = np.where(M[:, j])[0]
        total[j][gaps] = HGB(**KW).fit(x[rows], Z[rows, j]).predict(x[gaps])
    return total


def two_stage_multi(Z, M, train, stream, m=10):
    """Stage 1 fitted once (target visible, as the original); m draw-filled tables; stage 2 fitted once on the
    stack; the read is the mean of stage 2's predictions over the m filled tables."""
    n, d = Z.shape
    gapped = np.where(M, np.nan, Z)
    flags = M.astype(float)
    tables = [Z.copy() for _ in range(m)]
    for j in range(d):
        others = [c for c in range(d) if c != j]
        x = np.hstack([gapped[:, others], flags[:, others]])
        rows = np.where(train & ~M[:, j])[0]
        held = stream.random(len(rows)) < 0.2
        model = HGB(**KW).fit(x[rows[~held]], Z[rows[~held], j])
        residual = Z[rows[held], j] - model.predict(x[rows[held]])
        gaps = np.where(M[:, j])[0]
        centre = model.predict(x[gaps])
        for t in tables:
            t[gaps, j] = centre + stream.choice(residual, size=len(gaps))
    total = {j: np.zeros(n) for j in range(d)}
    for j in range(d):
        others = [c for c in range(d) if c != j]
        rows = np.where(train & ~M[:, j])[0]
        gaps = np.where(M[:, j])[0]
        xs = np.vstack([np.hstack([t[np.ix_(rows, others)], flags[np.ix_(rows, others)]]) for t in tables])
        model = HGB(**KW).fit(xs, np.tile(Z[rows, j], m))
        for t in tables:
            total[j][gaps] += model.predict(np.hstack([t[np.ix_(gaps, others)], flags[np.ix_(gaps, others)]])) / m
    return total


def mean_of(runs):
    return {j: np.mean([r[j] for r in runs], axis=0) for j in runs[0]}


def run(Z, M, split_seed, reps=2):
    n, d = Z.shape
    rng = np.random.default_rng(split_seed)
    test = np.zeros(n, bool)
    test[rng.choice(n, size=n // 5, replace=False)] = True
    train = ~test
    Zgap = np.where(M, np.nan, Z)

    def inputs(rows, j, hide=None):
        others = [c for c in range(d) if c != j]
        x = Zgap[np.ix_(rows, others)]
        if hide is not None:
            x = np.where(hide, np.nan, x)
        return x, np.hstack([x, M[np.ix_(rows, others)].astype(float)])

    def stacked(rows, j, stream):
        xa, xb = [], []
        for _ in range(reps):
            p = stream.uniform(0.15, 0.75, size=len(rows))[:, None]
            a, b = inputs(rows, j, stream.random((len(rows), d - 1)) < p)
            xa.append(a)
            xb.append(b)
        return np.vstack(xa), np.vstack(xb), np.tile(Z[rows, j], reps)

    g = lambda *k: np.random.default_rng([split_seed, *k])  # noqa: E731
    fills = {
        "chain": chain(Z, M, train, g(5)),
        "chain 1": chain(Z, M, train, g(6), sweeps=1, keep=1),
        "chain 2": chain(Z, M, train, g(7), sweeps=2, keep=1),
        "chain pt": chain(Z, M, train, g(8), sweeps=13, keep=1, draw=False),
        "2S draw": two_stage(Z, M, train, g(9), draw=True),
        "2S mean": two_stage(Z, M, train, g(10), draw=False),
    }
    checked, stage1 = two_stage_checked(Z, M, train, g(10), draw=False)
    assert all(np.array_equal(checked[j], fills["2S mean"][j]) for j in range(d)), "copy differs from the original"
    fills["2S mean hid"] = two_stage_hidden(Z, M, train, g(20), draw=False, keep_flag=False)
    fills["2S mean hidF"] = two_stage_hidden(Z, M, train, g(21), draw=False, keep_flag=True)
    fills["2S draw hid"] = two_stage_hidden(Z, M, train, g(22), draw=True, keep_flag=False)
    fills["2S draw x10"] = two_stage_multi(Z, M, train, g(23), m=10)
    fills["2S draw avg10"] = mean_of([two_stage(Z, M, train, g(24, r), draw=True) for r in range(10)])
    fills["chain 2 avg10"] = mean_of([chain(Z, M, train, g(25, r), sweeps=2, keep=1) for r in range(10)])
    fills["chain 13 last"] = chain(Z, M, train, g(26), sweeps=13, keep=1)

    out = {}
    diag = {}
    for j in range(d):
        ks = drivers(j, d, 1)
        if not ks:
            continue
        k = ks[0]
        tr = np.where(train & ~M[:, j])[0]
        te = np.where(test & M[:, j])[0]
        stream = np.random.default_rng([split_seed, j, 4])
        _, xb, y = stacked(tr, j, stream)
        _, tb = inputs(te, j)
        preds = {"B": HGB(**KW).fit(xb, y).predict(tb), "B0": HGB(**KW).fit(inputs(tr, j)[1], Z[tr, j]).predict(tb)}
        for name, f in fills.items():
            preds[name] = f[j][te]
        truth = Z[te, j]
        out[j] = {"pm": M[te, k], **{a: p - truth for a, p in preds.items()}}
        # How the point fill of the partner relates to the target: training rows of j (j observed, partner a gap)
        # against read rows (both gaps). stage1 is the 2S mean stage-1 table.
        trg = tr[M[tr, k]]
        teg = te[M[te, k]]
        diag[j] = (np.corrcoef(stage1[trg, k], Z[trg, j])[0, 1], np.corrcoef(stage1[teg, k], Z[teg, j])[0, 1],
                   np.corrcoef(Z[trg, k], Z[trg, j])[0, 1], stage1[trg, k].mean(), stage1[teg, k].mean(), Z[teg, k].mean())
    return out, diag


def table(runs, state):
    arms = [a for a in runs[0][next(iter(runs[0]))] if a != "pm"]
    cols = sorted(runs[0])
    rmse = {a: [] for a in arms}
    bias = {a: [] for a in arms}
    for j in cols:
        for a in arms:
            e = np.concatenate([r[j][a][r[j]["pm"] == state] for r in runs])
            rmse[a].append(np.sqrt(np.mean(e**2)))
            bias[a].append(np.mean(e))
    return {a: np.array(v) for a, v in rmse.items()}, {a: np.array(v) for a, v in bias.items()}


def main():
    path, rows, splits = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    frame = pd.read_csv(path)
    if rows and len(frame) > rows:
        frame = frame.sample(rows, random_state=0)
    X = frame.drop(columns=["class"]).to_numpy(float)
    Z = (X - X.mean(0)) / X.std(0)
    n, d = Z.shape
    print(f"{path}: n={n} d={d} pct=0.6 slope=2.0 splits={splits} mask_seed=4242")
    res = {}
    for label, mcar in (("pair", False), ("twin", True)):
        M = make_mask(Z, 0.6, 2.0, 4242, 1, mcar)
        start = time.time()
        both = [run(Z, M, s) for s in range(splits)]
        runs = [b[0] for b in both]
        rmse, bias = table(runs, True)
        res[label] = rmse
        print(f"\n== {label} ({time.time() - start:.0f}s) == partner missing")
        chain_gain = np.median(rmse["chain"] / rmse["B"] - 1)
        for a in rmse:
            vs_b = np.median(rmse[a] / rmse["B"] - 1)
            per_split = []
            for r in runs:
                rm, _ = table([r], True)
                per_split.append(np.median(rm[a] / rm["B"] - 1))
            print(f"    {a:<14} rmse median {np.median(rmse[a]):.4f} | vs B {vs_b:+.1%} | vs chain {np.median(rmse[a] / rmse['chain'] - 1):+.1%}"
                  f" | share of chain gain {vs_b / chain_gain:+.2f} | |bias| median {np.median(np.abs(bias[a])):.3f}"
                  f" | bias per column " + " ".join(f"{b:+.2f}" for b in bias[a]) + " | vs B per split " + " ".join(f"{v:+.1%}" for v in per_split))
        if not mcar:
            dg = np.mean([[b[1][j] for j in sorted(b[1])] for b in both], axis=0)
            print("  2S mean stage-1 point fill of the partner k, rows where k is a gap (mean over splits, per column j):")
            print("    corr(fill_k, x_j) on j's TRAINING rows (fill made with x_j visible): " + " ".join(f"{v:+.2f}" for v in dg[:, 0]))
            print("    corr(fill_k, x_j) on j's READ rows (fill made without x_j):          " + " ".join(f"{v:+.2f}" for v in dg[:, 1]))
            print("    corr(true x_k, x_j) on those training rows:                           " + " ".join(f"{v:+.2f}" for v in dg[:, 2]))
            print("    mean fill_k, training rows: " + " ".join(f"{v:+.2f}" for v in dg[:, 3]) + " | read rows: " + " ".join(f"{v:+.2f}" for v in dg[:, 4])
                  + " | true x_k mean on read rows: " + " ".join(f"{v:+.2f}" for v in dg[:, 5]))
        sys.stdout.flush()
    print("\n== net of the twin, partner-missing cells: median over columns of (arm/B on pair) - (arm/B on twin) ==")
    for a in res["pair"]:
        did = res["pair"][a] / res["pair"]["B"] - res["twin"][a] / res["twin"]["B"]
        print(f"    {a:<14} {np.median(did):+.1%} | on the twin vs B {np.median(res['twin'][a] / res['twin']['B'] - 1):+.1%}")


if __name__ == "__main__":
    main()
