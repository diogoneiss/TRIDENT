"""Sim B: spurious spread of fitted propensities under MCAR on the repo's real complete tables.

propensity fit pasted from origin/feat/imputation-task:src/training/mask_propensity.py (not imported),
control / MAR draws pasted from datasets/generate_mar_family.py (seed 4060). Nothing is written.
A random 80% of rows stands in for a training fold (the real fold split is not reproduced).
argv: path to biodeg_00nan.csv, path to kr-vs-kp_00nan.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

MIN_GAPS, MAX_LEVELS, MAX_ITERATIONS = 20, 10, 500
SEED, TARGET, DRIVER_SHARE = 4060, "class", 0.3


def _blocks(frame, categorical):
    blocks = []
    for column in frame.columns:
        values = frame[column]
        missing = values.isna().to_numpy(dtype=float)[:, None]
        if column in categorical:
            levels = values.dropna().astype(str).value_counts().index[:MAX_LEVELS]
            as_text = values.astype(str).to_numpy()
            indicators = np.column_stack([(as_text == level) & (missing[:, 0] == 0) for level in levels]).astype(float) if len(levels) else np.zeros((len(frame), 0))
            blocks.append(np.hstack([indicators, missing]))
        else:
            numbers = values.to_numpy(dtype=float)
            observed = ~np.isnan(numbers)
            spread = numbers[observed].std() if observed.any() else 0.0
            centred = (numbers - numbers[observed].mean()) / spread if spread > 0 else np.zeros_like(numbers)
            blocks.append(np.column_stack([np.where(observed, centred, 0.0), missing[:, 0]]))
    return blocks


def propensities(frame, categorical, C):
    """Per modelled column: (pi-hat on observed cells)."""
    gaps = frame.isna().to_numpy()
    blocks = _blocks(frame, categorical)
    out = {}
    for j in range(frame.shape[1]):
        target = gaps[:, j]
        if target.sum() < MIN_GAPS or (~target).sum() < MIN_GAPS:
            continue
        features = np.hstack([block for k, block in enumerate(blocks) if k != j])
        model = LogisticRegression(C=C, max_iter=MAX_ITERATIONS)
        p = model.fit(features, target.astype(int)).predict_proba(features)[:, 1]
        out[j] = p[~target]
    return out


def _std(v):
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def family(complete, categorical, pct, slope=1.5):
    structure = np.random.default_rng([SEED, 0])
    features = [c for c in complete.columns if c != TARGET]
    n_drivers = max(1, round(DRIVER_SHARE * len(features)))
    drivers = sorted(structure.choice(features, size=n_drivers, replace=False).tolist(), key=features.index)
    z = np.column_stack([
        _std((complete[d].astype(str) == complete[d].astype(str).mode().iloc[0]).to_numpy(dtype=float))
        if d in categorical else _std(complete[d].to_numpy(dtype=float)) for d in drivers])
    n = len(complete)
    count = int(round(n * pct))
    control_stream = np.random.default_rng([SEED, 2, round(pct * 100)])
    mar, control = complete.copy(), complete.copy()
    for index, column in enumerate(features):
        if column in drivers:
            continue
        score = _std(z @ structure.normal(size=len(drivers)))
        uniform = control_stream.choice(n, size=count, replace=False)
        control.loc[control.index[uniform], column] = np.nan
        w = 1.0 / (1.0 + np.exp(-slope * score))
        draw = np.random.default_rng([SEED, 1, round(pct * 100), index])
        hidden = draw.choice(n, size=count, replace=False, p=w / w.sum())
        mar.loc[mar.index[hidden], column] = np.nan
    return mar, control


def ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum() / len(w))


def ncap(w, cap):
    w = w / w.mean()
    for _ in range(20):
        w = np.minimum(w, cap)
        w = w / w.mean()
    return np.minimum(w, cap)


def describe(label, frame, categorical, C):
    props = propensities(frame.drop(columns=[TARGET]), categorical, C)
    sd, iqr, p90, e_e65, e_inv, e_odds, e_inv10, e_odds10, mx_inv, mx_odds = ([] for _ in range(10))
    for p in props.values():
        p = np.clip(p, 1e-6, 1 - 1e-6)
        w = p / p.mean()
        sd.append(w.std()); iqr.append(np.subtract(*np.percentile(w, [75, 25]))); p90.append(np.subtract(*np.percentile(w, [95, 5])))
        inv, odds = 1 / (1 - p), p / (1 - p)
        e_e65.append(ess(w)); e_inv.append(ess(inv)); e_odds.append(ess(odds))
        e_inv10.append(ess(ncap(inv, 10))); e_odds10.append(ess(ncap(odds, 10)))
        mx_inv.append((inv / inv.mean()).max()); mx_odds.append((odds / odds.mean()).max())
    med = lambda v: float(np.median(v))
    print(f"{label:34s} C={C:<4} cols={len(props):2d} | E65 weight pi/mean: SD {med(sd):.2f} IQR {med(iqr):.2f} p95-p5 {med(p90):.2f} | "
          f"ESS/n_obs: E65 {med(e_e65):.2f}  1/(1-pi) {med(e_inv):.2f} (ncap10 {med(e_inv10):.2f})  odds {med(e_odds):.2f} (ncap10 {med(e_odds10):.2f}) | "
          f"max normalised weight: 1/(1-pi) {med(mx_inv):.1f}  odds {med(mx_odds):.1f}")


rng = np.random.default_rng(404)
tables = {"biodeg": (pd.read_csv(sys.argv[1]), set()),
          "kr-vs-kp": (pd.read_csv(sys.argv[2]), None)}
print("Medians over the modelled columns of one 80% row sample. 'spread' in mask_propensity.py's comment is undefined there; SD, IQR and p95-p5 are all shown.")
for base, (complete, categorical) in tables.items():
    if categorical is None:
        categorical = set(c for c in complete.columns if c != TARGET)
    rows = rng.choice(len(complete), size=int(0.8 * len(complete)), replace=False)
    for pct in (0.2, 0.6, 0.8):
        mar, control = family(complete, categorical, pct)
        for C in (0.1, 1.0):
            describe(f"{base} MCAR control {int(pct*100)}nan", control.iloc[rows], categorical, C)
        describe(f"{base} MAR slope 1.5 {int(pct*100)}nan", mar.iloc[rows], categorical, 0.1)

# A pure-synthetic MCAR Bernoulli table to show the n/d dependence (all numerical, independent columns)
print("\nSynthetic MCAR (Bernoulli, every column), independent Gaussian columns, C = 0.1:")
for n, d in ((500, 40), (2000, 40), (20000, 40), (2000, 10)):
    for pct in (0.6, 0.8):
        data = rng.normal(size=(n, d))
        data[rng.random((n, d)) < pct] = np.nan
        frame = pd.DataFrame(data, columns=[f"c{i}" for i in range(d)])
        frame[TARGET] = 0
        describe(f"synthetic n={n} d={d} {int(pct*100)}nan", frame, set(), 0.1)
