"""HGB analogue of the odds correction for cells whose partner is a gap too. Not B2.

    uv run --python 3.11 python docs/reviews/2026-12-22-null-mask-scripts/nsc_odds_analogue.py \
        datasets/processed_datasets/electricity/electricity_00nan.csv --drop day --rows 15000 --pct 0.6 --slope 2.0

The mask is xcol_analogue.py's pair mechanism (column j's gaps follow its partner's value), its MCAR twin, and with
``--mechanism self`` a self-masking one (each gap follows its own value) to see what the correction does when its
assumption fails. One HGB per target column, trained on rows where the target is observed, scored on the induced
gaps of held-out rows.

Arms:
  A        single token: NaN at real gaps and at extra hidden cells, nothing tells them apart (the B2 analogue).
  B        two tokens: A's inputs plus the real-gap indicator of every other column.
  B+...    B with a weight on the training rows whose partner is a real gap (the others keep weight 1; the weights
           are scaled to mean 1 inside that group, so the group's share of the loss does not move):
    real     the propensity odds at the partner's TRUE value, with the ORACLE propensity (a small boosted classifier
             of the gap on the partner's complete values, every row). Not available in practice: the partner is
             missing in those rows.
    oracle   the mean of the ORACLE odds over draws of the partner, prediction plus a cross-fitted residual.
    est      the same with the propensity ESTIMATED from the incomplete table: the same classifier of the column's
             gap on the partner's value, on training rows where the partner is observed. Uses the pair structure.
    plug     the estimated odds at the partner's predicted value, no draws.
    learn    drivers not given: an HGB classifier of the column's gap on every other column (NaN at gaps, plus
             indicators), fitted on all training rows; odds averaged over the same draws of the partner.
    w2       the weight as a regression instead of draws: the estimated odds at the partner's value, regressed
             (Poisson loss, cross-fitted) on the column's own value and the rest of the row, on rows where both
             are observed.
  A+D      single token, no gap flags, and a weight on every training instance whose partner is not visible
           (a real gap or hidden by the sampler): w2 * q / (q + h (1 - q)), q = P(partner missing | the column's
           own value) and h the rate at which the sampler hid that row. The correction with no second token: for
           one pair such an instance then follows the law of the double gaps (with several pairs a residual stays,
           because the model still cannot tell the other pairs' real gaps from hidden cells). The first version of
           this arm used w2 * q, which is exact only if the partner is hidden in every instance and over-tilts.
  A+head   A, plus a second small HGB on A's cross-fitted residuals that sees only the gap indicators.
  A+head w the same head trained with the ``est`` weights: the whole correction as a head on an unchanged model.
  chain 1, chain 2   the same chain stopped after one or two sweeps (its last prediction).
  chain pt the thirteen sweeps with point fills, no residual draws.
  2S draw, 2S mean   two stages and nothing in between: stage 1 predicts every gap once from the real pattern (NaN
           plus flags) and fills it, with a residual draw or with the prediction itself; stage 2 refits every
           column once on that filled table plus the flags. The candidate "fill, then train" of section 5.8.
  C        single token trained with NO extra hidden cells: NaN is a real gap in training as in the read.
  B0       two tokens trained with no extra hidden cells. C and B0 separate what the chain owes to training at
           the pattern it is read on from what it owes to conditioning on the filled partner.
  chain    the published route (chained equations with the other columns' gap flags as predictors, the FCS-NSC
           idea): every gap is filled by a draw, each column is refitted on the filled table, thirteen sweeps,
           the last ten predictions averaged. No propensity and no weight; several passes.

Stop margin, written before the first run: on electricity at 60%, slope 2.0, ``B+oracle`` must cut the absolute
signed bias of ``B`` in partner-missing cells by half or more on the median column and lower those cells' RMSE by
2% or more net of the twin. If it does not, the correction is dropped.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))

from xcol_analogue import drivers, make_mask  # noqa: E402

# early_stopping off everywhere: the default turns it on above 10,000 samples, which would change arms with table size.
KW = dict(max_iter=150, learning_rate=0.1, random_state=0, early_stopping=False)
ARMS = ("A", "B", "B+real", "B+oracle", "B+est", "B+plug", "B+learn", "B+w2", "A+D", "A+head", "A+head w", "chain", "C", "B0",
        "chain 1", "chain 2", "chain pt", "2S draw", "2S mean")
CLIP = 0.02  # propensities are kept inside [CLIP, 1 - CLIP]; --clip changes it


def propensity(x: np.ndarray, gap: np.ndarray) -> HistGradientBoostingClassifier:
    """P(gap | x) for one covariate: shallow and with large leaves, so the tails are not fitted to a handful of rows."""
    return HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, max_depth=2, min_samples_leaf=100, random_state=0, early_stopping=False).fit(
        x.reshape(-1, 1), gap
    )


def self_mask(Z: np.ndarray, pct: float, slope: float, seed: int) -> np.ndarray:
    n, d = Z.shape
    M = np.zeros((n, d), bool)
    for j in range(d):
        w = norm.cdf(slope * Z[:, j])
        rng = np.random.default_rng(np.random.SeedSequence([seed, j]))
        M[rng.choice(n, size=int(round(n * pct)), replace=False, p=w / w.sum()), j] = True
    return M


def odds_of(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, CLIP, 1 - CLIP)
    return p / (1 - p)


def ess(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (len(w) * (w**2).sum())) if len(w) else float("nan")


def unit_mean(w: np.ndarray) -> np.ndarray:
    return w / w.mean() if len(w) and w.mean() > 0 else w


def chain(
    Z: np.ndarray, M: np.ndarray, train: np.ndarray, stream: np.random.Generator, sweeps: int = 13, keep: int = 10, draw: bool = True
) -> dict[int, np.ndarray]:
    """Chained equations with the other columns' gap flags as predictors: each column's model is fitted on training
    rows where it is observed, on the table as currently filled; every gap (training and held-out rows) is refilled
    with the prediction plus a held-out residual. Returns, per column, the mean prediction of the last sweeps."""
    n, d = Z.shape
    filled = np.where(M, np.nan, Z)
    for j in range(d):
        filled[M[:, j], j] = np.nanmean(filled[train, j])
    flags = M.astype(float)
    total = {j: np.zeros(n) for j in range(d)}
    for sweep in range(sweeps):
        for j in range(d):
            others = [c for c in range(d) if c != j]
            x = np.hstack([filled[:, others], flags[:, others]])
            rows = np.where(train & ~M[:, j])[0]
            held = stream.random(len(rows)) < 0.2
            model = HistGradientBoostingRegressor(**KW).fit(x[rows[~held]], Z[rows[~held], j])
            residual = Z[rows[held], j] - model.predict(x[rows[held]])
            gaps = np.where(M[:, j])[0]
            prediction = model.predict(x[gaps])
            filled[gaps, j] = prediction + (stream.choice(residual, size=len(gaps)) if draw else 0.0)
            if sweep >= sweeps - keep:
                total[j][gaps] += prediction / keep
    return total


def two_stage(Z: np.ndarray, M: np.ndarray, train: np.ndarray, stream: np.random.Generator, draw: bool) -> dict[int, np.ndarray]:
    """Fill once, then train once. Stage 1 predicts each column's gaps from the table as it is (NaN at gaps plus
    the gap flags) and fills them, with a held-out residual when ``draw``. Stage 2 refits each column on the filled
    table plus the flags, on training rows where it is observed, and its predictions are the answer. No fill is
    updated in between, unlike the chain."""
    n, d = Z.shape
    gapped = np.where(M, np.nan, Z)
    flags = M.astype(float)
    filled = Z.copy()
    for j in range(d):
        others = [c for c in range(d) if c != j]
        x = np.hstack([gapped[:, others], flags[:, others]])
        rows = np.where(train & ~M[:, j])[0]
        held = stream.random(len(rows)) < 0.2
        model = HistGradientBoostingRegressor(**KW).fit(x[rows[~held]], Z[rows[~held], j])
        residual = Z[rows[held], j] - model.predict(x[rows[held]])
        gaps = np.where(M[:, j])[0]
        filled[gaps, j] = model.predict(x[gaps]) + (stream.choice(residual, size=len(gaps)) if draw else 0.0)
    total = {j: np.zeros(n) for j in range(d)}
    for j in range(d):
        others = [c for c in range(d) if c != j]
        x = np.hstack([filled[:, others], flags[:, others]])
        rows = np.where(train & ~M[:, j])[0]
        gaps = np.where(M[:, j])[0]
        total[j][gaps] = HistGradientBoostingRegressor(**KW).fit(x[rows], Z[rows, j]).predict(x[gaps])
    return total


def run(Z: np.ndarray, M: np.ndarray, split_seed: int, reps: int, draws: int) -> dict:
    n, d = Z.shape
    rng = np.random.default_rng(split_seed)
    test = np.zeros(n, bool)
    test[rng.choice(n, size=n // 5, replace=False)] = True
    train = ~test
    Zgap = np.where(M, np.nan, Z)
    paired = [j for j in range(d) if drivers(j, d, 1)]
    with_flags = np.hstack([Zgap, M.astype(float)])  # every column's value (NaN at gaps) and gap flag

    def inputs(rows: np.ndarray, j: int, hide: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Arm A's and arm B's inputs for target j on ``rows``; ``hide`` marks extra hidden cells of the others."""
        others = [c for c in range(d) if c != j]
        x = Zgap[np.ix_(rows, others)]
        if hide is not None:
            x = np.where(hide, np.nan, x)
        return x, np.hstack([x, M[np.ix_(rows, others)].astype(float)])

    def stacked(rows: np.ndarray, j: int, stream: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xa, xb = [], []
        for _ in range(reps):
            p = stream.uniform(0.15, 0.75, size=len(rows))[:, None]
            a, b = inputs(rows, j, stream.random((len(rows), d - 1)) < p)
            xa.append(a)
            xb.append(b)
        return np.vstack(xa), np.vstack(xb), np.tile(Z[rows, j], reps)

    # Pass 1: for each paired column k, a two-token model and its cross-fitted residuals on real-pattern inputs.
    # Rows where k is observed and its partner visible follow the law the draws need: p(x_k | x_j, rest, M_j=0).
    models_b: dict[int, HistGradientBoostingRegressor] = {}
    residuals: dict[int, np.ndarray] = {}
    for k in paired:
        rows = np.where(train & ~M[:, k])[0]
        _, xb, y = stacked(rows, k, np.random.default_rng([split_seed, k, 1]))
        models_b[k] = HistGradientBoostingRegressor(**KW).fit(xb, y)
        half = np.random.default_rng([split_seed, k, 2]).random(len(rows)) < 0.5
        pool = []
        for fit_part, held in ((half, ~half), (~half, half)):
            _, xb_fit, y_fit = stacked(rows[fit_part], k, np.random.default_rng([split_seed, k, 3]))
            model = HistGradientBoostingRegressor(**KW).fit(xb_fit, y_fit)
            seen_partner = ~M[rows[held], drivers(k, d, 1)[0]]
            pool.append((Z[rows[held], k] - model.predict(inputs(rows[held], k)[1]))[seen_partner])
        residuals[k] = np.concatenate(pool)

    chained = chain(Z, M, train, np.random.default_rng([split_seed, 5]))
    extra = {
        "chain 1": chain(Z, M, train, np.random.default_rng([split_seed, 6]), sweeps=1, keep=1),
        "chain 2": chain(Z, M, train, np.random.default_rng([split_seed, 7]), sweeps=2, keep=1),
        "chain pt": chain(Z, M, train, np.random.default_rng([split_seed, 8]), sweeps=13, keep=1, draw=False),
        "2S draw": two_stage(Z, M, train, np.random.default_rng([split_seed, 9]), draw=True),
        "2S mean": two_stage(Z, M, train, np.random.default_rng([split_seed, 10]), draw=False),
    }

    out: dict = {arm: {} for arm in ARMS}
    out["cells"], out["ess"] = {}, {}
    for j in paired:
        k = drivers(j, d, 1)[0]
        tr = np.where(train & ~M[:, j])[0]
        te = np.where(test & M[:, j])[0]
        stream = np.random.default_rng([split_seed, j, 4])
        xa, xb, y = stacked(tr, j, stream)
        ta, tb = inputs(te, j)
        gap = M[tr, k]  # training rows whose partner is a real gap

        # The partner's draws on those rows: its own model's prediction with j visible, plus residuals.
        centre = models_b[k].predict(inputs(tr[gap], k)[1])
        drawn = centre[:, None] + stream.choice(residuals[k], size=(int(gap.sum()), draws))

        oracle = propensity(Z[:, k], M[:, j])
        seen = train & ~M[:, k]
        fitted = propensity(Z[seen, k], M[seen, j])

        def p_of(model: HistGradientBoostingClassifier, values: np.ndarray) -> np.ndarray:
            return np.asarray(model.predict_proba(values.reshape(-1, 1))[:, 1])
        # Drivers not given: the gap of j from every other column as the table shows it.
        feats = [c for c in range(2 * d) if c not in (j, d + j)]
        learner = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=0, early_stopping=False).fit(
            with_flags[np.ix_(np.where(train)[0], feats)], M[train, j]
        )
        shown = np.repeat(with_flags[np.ix_(tr[gap], feats)], draws, axis=0)
        shown[:, feats.index(k)] = drawn.ravel()
        shown[:, feats.index(d + k)] = 0.0  # as if the partner had been observed at the drawn value
        learned = odds_of(learner.predict_proba(shown)[:, 1]).reshape(-1, draws).mean(1)

        group = {
            "real": odds_of(p_of(oracle, Z[tr[gap], k])),
            "oracle": odds_of(p_of(oracle, drawn.ravel())).reshape(-1, draws).mean(1),
            "est": odds_of(p_of(fitted, drawn.ravel())).reshape(-1, draws).mean(1),
            "plug": odds_of(p_of(fitted, centre)),
            "learn": learned,
        }
        # The weight as a regression: the estimated odds at the partner's value on rows where both are observed,
        # given the column's own value and what else the row shows. Cross-fitted on those rows.
        others = [c for c in range(d) if c != j]
        at_k = others.index(k)
        shown_rest = np.delete(inputs(tr, j)[1], [at_k, d - 1 + at_k], axis=1)
        design = np.hstack([Z[tr, j][:, None], shown_rest])
        both = np.where(~gap)[0]
        target = odds_of(p_of(fitted, Z[tr[both], k]))
        w2_kw = dict(loss="poisson", max_iter=100, learning_rate=0.1, max_depth=3, min_samples_leaf=50, random_state=0, early_stopping=False)
        r_hat = np.empty(len(tr))
        r_hat[gap] = HistGradientBoostingRegressor(**w2_kw).fit(design[both], target).predict(design[gap])
        fold = stream.random(len(both)) < 0.5
        for fit_part, held in ((fold, ~fold), (~fold, fold)):
            r_hat[both[held]] = HistGradientBoostingRegressor(**w2_kw).fit(design[both[fit_part]], target[fit_part]).predict(design[both[held]])
        group["w2"] = r_hat[gap]
        # P(partner missing | the column's own value), cross-fitted on the rows that will carry it.
        partner_gap = np.empty(len(tr))
        fold = stream.random(len(tr)) < 0.5
        for fit_part, held in ((fold, ~fold), (~fold, fold)):
            partner_gap[held] = np.clip(p_of(propensity(Z[tr[fit_part], j], M[tr[fit_part], k]), Z[tr[held], j]), CLIP, 1 - CLIP)

        weights = {}
        for name, w in group.items():
            full = np.ones(len(tr))
            full[gap] = unit_mean(w)
            weights[name] = full
            out["ess"].setdefault(name, {})[j] = ess(w)

        preds = {
            "A": HistGradientBoostingRegressor(**KW).fit(xa, y).predict(ta),
            "B": HistGradientBoostingRegressor(**KW).fit(xb, y).predict(tb),
        }
        for name in group:
            preds[f"B+{name}"] = HistGradientBoostingRegressor(**KW).fit(xb, y, sample_weight=np.tile(weights[name], reps)).predict(tb)
        # Single token with the weight: an instance whose partner is not visible is tilted to the double-gap law.
        xd, wd, sizes = [], [], []
        for _ in range(reps):
            rate = stream.uniform(0.15, 0.75, size=len(tr))
            hide = stream.random((len(tr), d - 1)) < rate[:, None]
            xd.append(inputs(tr, j, hide)[0])
            unseen = hide[:, at_k] | gap
            # Among such instances the partner is a real gap with probability q / (q + h (1 - q)).
            tilt = (r_hat * partner_gap / (partner_gap + rate * (1 - partner_gap)))[unseen]
            w = np.ones(len(tr))
            w[unseen] = unit_mean(tilt)
            wd.append(w)
            sizes.append(ess(tilt))
        out["ess"].setdefault("A+D", {})[j] = float(np.mean(sizes))
        preds["A+D"] = HistGradientBoostingRegressor(**KW).fit(np.vstack(xd), np.tile(Z[tr, j], reps), sample_weight=np.concatenate(wd)).predict(ta)
        preds["chain"] = chained[j][te]
        for name, fills in extra.items():
            preds[name] = fills[j][te]

        # The head: arm A's cross-fitted residuals on real-pattern inputs, regressed on the gap flags alone.
        half = stream.random(len(tr)) < 0.5
        resid = np.empty(len(tr))
        for fit_part, held in ((half, ~half), (~half, half)):
            xa_fit, _, y_fit = stacked(tr[fit_part], j, stream)
            resid[held] = Z[tr[held], j] - HistGradientBoostingRegressor(**KW).fit(xa_fit, y_fit).predict(inputs(tr[held], j)[0])
        flags_tr, flags_te = inputs(tr, j)[1][:, d - 1:], tb[:, d - 1:]
        head_kw = dict(max_iter=50, learning_rate=0.1, max_depth=3, random_state=0, early_stopping=False)
        preds["A+head"] = preds["A"] + HistGradientBoostingRegressor(**head_kw).fit(flags_tr, resid).predict(flags_te)
        preds["A+head w"] = preds["A"] + HistGradientBoostingRegressor(**head_kw).fit(flags_tr, resid, sample_weight=weights["est"]).predict(flags_te)

        real_a, real_b = inputs(tr, j)
        preds["C"] = HistGradientBoostingRegressor(**KW).fit(real_a, Z[tr, j]).predict(ta)
        preds["B0"] = HistGradientBoostingRegressor(**KW).fit(real_b, Z[tr, j]).predict(tb)

        truth = Z[te, j]
        out["cells"][j] = {"partner_missing": M[te, k], **{arm: preds[arm] - truth for arm in ARMS}}
    return out


def summarise(runs: list[dict], names: list[str]) -> pd.DataFrame:
    """Per arm and partner state: median over columns of RMSE and of |bias|, and mean signed bias."""
    rows = []
    columns = sorted(runs[0]["cells"])
    for state, flag in (("partner missing", True), ("partner seen", False), ("all", None)):
        for arm in ARMS:
            rmse, bias = [], []
            for j in columns:
                e = np.concatenate([r["cells"][j][arm][(r["cells"][j]["partner_missing"] == flag) if flag is not None else slice(None)] for r in runs])
                rmse.append(np.sqrt(np.mean(e**2)))
                bias.append(np.mean(e))
            rows.append({"cells": state, "arm": arm, **{f"rmse {names[j]}": v for j, v in zip(columns, rmse)},
                         "rmse": np.array(rmse), "bias": np.array(bias)})
    return pd.DataFrame(rows)


def main(argv: list[str]) -> int:
    global CLIP
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--pct", type=float, default=0.6)
    ap.add_argument("--slope", type=float, default=2.0)
    ap.add_argument("--mechanism", choices=["pair", "self"], default="pair")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--splits", type=int, default=2)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--clip", type=float, default=0.02, help="propensities are kept inside [clip, 1 - clip]")
    ap.add_argument("--order", nargs="*", default=[], help="column order; pairs are (0, 1), (2, 3), ... of it, the rest follow")
    ap.add_argument("--mask-seed", type=int, default=4242)
    o = ap.parse_args(argv)
    CLIP = o.clip
    frame = pd.read_csv(o.path)
    if o.rows and len(frame) > o.rows:
        frame = frame.sample(o.rows, random_state=0)
    features = frame.drop(columns=["class", *o.drop])
    features = features[[*o.order, *[c for c in features.columns if c not in o.order]]]
    X = features.to_numpy(float)
    Z = (X - X.mean(0)) / X.std(0)
    names = list(features.columns)
    n, d = Z.shape
    print(f"{o.path}: n={n} d={d} mechanism={o.mechanism} pct={o.pct} slope={o.slope} reps={o.reps} splits={o.splits} draws={o.draws} clip={o.clip} mask_seed={o.mask_seed}")
    print("columns: " + " ".join(names))
    tables = {}
    for label, mcar in ((o.mechanism, False), ("twin", True)):
        if mcar:
            M = make_mask(Z, o.pct, o.slope, o.mask_seed, 1, True)
        else:
            M = make_mask(Z, o.pct, o.slope, o.mask_seed, 1, False) if o.mechanism == "pair" else self_mask(Z, o.pct, o.slope, o.mask_seed)
        start = time.time()
        runs = [run(Z, M, s, o.reps, o.draws) for s in range(o.splits)]
        tables[label] = summarise(runs, names)
        print(f"\n== {label} ({time.time() - start:.0f}s) ==")
        print("effective sample size of the weights, as a share of the partner-gap training rows (median over columns): "
              + ", ".join(f"{name} {np.median([np.mean([r['ess'][name][j] for r in runs]) for j in runs[0]['ess'][name]]):.3f}" for name in runs[0]["ess"]))
        for state in ("partner missing", "partner seen", "all"):
            part = tables[label][tables[label]["cells"] == state].set_index("arm")
            base_a, base_b = part.loc["A", "rmse"], part.loc["B", "rmse"]
            print(f"  {state}:")
            for arm in ARMS:
                rmse, bias = part.loc[arm, "rmse"], part.loc[arm, "bias"]
                print(f"    {arm:<9} rmse median {np.median(rmse):.4f} | vs A {np.median(rmse / base_a - 1):+.1%} | vs B {np.median(rmse / base_b - 1):+.1%}"
                      f" | |bias| median {np.median(np.abs(bias)):.3f} | bias per column " + " ".join(f"{b:+.2f}" for b in bias))
        sys.stdout.flush()
    print("\n== net of the twin, partner-missing cells: median over columns of (arm / B on the mechanism) - (arm / B on the twin) ==")
    for arm in ARMS:
        x = tables[o.mechanism][tables[o.mechanism]["cells"] == "partner missing"].set_index("arm")
        m = tables["twin"][tables["twin"]["cells"] == "partner missing"].set_index("arm")
        did = (x.loc[arm, "rmse"] / x.loc["B", "rmse"]) - (m.loc[arm, "rmse"] / m.loc["B", "rmse"])
        tax = np.median(m.loc[arm, "rmse"] / m.loc["B", "rmse"] - 1)
        print(f"    {arm:<9} {np.median(did):+.1%} (per column " + " ".join(f"{v:+.1%}" for v in did) + f") | on the twin vs B {tax:+.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
