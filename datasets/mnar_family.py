"""C15's seedable missingness generators (docs/plans/2026-11-03-c15-mnar-prediction.md, Stage 0).

    uv run --python 3.11 python datasets/mnar_family.py outcome --bases biodeg kc2 spambase --pct 0.6 --odds 3 --seed 2060
    uv run --python 3.11 python datasets/mnar_family.py noise --bases biodeg kc2 spambase --pct 0.6 --odds 3 --seed 2060
    uv run --python 3.11 python datasets/mnar_family.py probit --bases biodeg --pct 0.6 --slope 0.5 --seed 3070
    uv run --python 3.11 python datasets/mnar_family.py nsc --bases electricity --pct 0.6 --slope 2 --seed 11

Every feature column loses exactly ``round(n * pct)`` cells, the MCAR sibling's count, drawn without
replacement with per-cell weights; each column draws from its own stream, ``SeedSequence([seed, j])``
for the column at position ``j``, so adding or dropping a column leaves the others' gaps unchanged.
The seed is in every output name, and a file that exists with other contents is never overwritten.
``generate_mnar.py`` (one stream, seed 1060) is left as it is, so E45's and E46's files still
reproduce.

- ``outcome`` (C15's F3): weights ``odds ** y``, y the label encoded as ``LabelEncoder`` does (classes
  sorted), so class 1 loses cells ``odds`` times as readily. Binary tables only. Writes
  ``<base>_outcome<odds>_s<seed>_<pp>nan``.
- ``noise`` (F5, the positive control): the MCAR file ``<base>_<pp>nan`` plus one N(0, 1) column,
  ``c15_noise``, whose ``round(n * pct)`` gaps follow ``odds ** y``; the other columns are the MCAR
  file's. Writes ``<base>_noise<odds>_s<seed>_<pp>nan``. Its gap is the column's only signal.
- ``sign`` (C15's F4): self-masking with column j's slope ``+0.5 * sign_j`` (``--direction plus``) or
  ``-0.5 * sign_j`` (``minus``), sign_j the sign of j's coefficient in an L2 logistic regression on the
  standardised complete table, so the hidden tail is the one that raises (plus) or lowers (minus) P(y = 1).
  Binary tables only. Writes ``<base>_sign<direction>_s<seed>_<pp>nan``.
- ``mcar`` (fresh MCAR siblings for confirmation): uniform weights, ``<base>_mcar_s<seed>_<pp>nan``.
- ``probit`` (fresh self-masking draws for confirmation): weights Phi(slope * z), z the column
  standardised on the complete table, as ``generate_mnar.py`` but seeded per column. Writes
  ``<base>_probit<slope>_s<seed>_<pp>nan``.
- ``nsc`` (MNAR with no self-censoring, docs/reviews/2026-12-22-auditoria-null-mask-propensao.md, 5.1): the
  numerical columns are paired, and each paired column's gaps follow its partner's value, weights
  Phi(slope * z_partner), never its own; the partner may be hidden too. The streams are independent, so
  the two indicators of a pair are independent given the complete values (no self-censoring, no
  colluder). Columns declared categorical in ``datasets/categorical_columns/<base>.txt`` and an odd
  numerical column left over stay outside the mechanism, with the same count at uniform positions.
  Slope 0 is the MCAR twin, the ``mcar`` family's cells on a numerical table. Pairs go by position among
  the numerical columns, (0, 1), (2, 3), ..., so adding or dropping a numerical column re-pairs the ones
  after it (the streams still stay per column); ``--pairs a:b c:d`` fixes them by hand and leaves every
  other column uniform. Writes ``<base>_nsc<slope>_s<seed>_<pp>nan`` and, beside it,
  ``<name>.nsc.json`` with each paired column's driver, which ``scripts/explore/nsc_read.py`` reads;
  prints the acceptance checks of ``nsc_checks``. As in ``probit``, the count is fixed, so this is not
  an exact probit model of the indicator.

The label is never touched and rows keep their order. The data directory is gitignored; this script
is the record.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pandas.api.types import is_numeric_dtype
from scipy.stats import norm
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent / "processed_datasets"
CATEGORICAL_COLUMNS = Path(__file__).resolve().parent / "categorical_columns"
TARGET = "class"
NOISE = "c15_noise"
Weights = Callable[[str, NDArray[np.float64]], NDArray[np.float64]]


def dial(value: float) -> str:
    """1.5 -> 1p5, 3 -> 3p0: a number spelt into a variant name."""
    text = f"{value:g}".replace(".", "p")
    return text if "p" in text else text + "p0"


def labels(frame: pd.DataFrame) -> NDArray[np.float64]:
    return np.asarray(LabelEncoder().fit_transform(frame[TARGET]), dtype=float)


def hide(
    frame: pd.DataFrame, columns: list[str], pct: float, seed: int, weights: Weights, uniform: Collection[str] = ()
) -> pd.DataFrame:
    """``frame`` with round(n * pct) cells of each of ``columns`` hidden, drawn with ``weights``; a column in
    ``uniform`` is drawn with equal weights and never read as numbers, so it may hold strings."""
    out = frame.copy()
    count = int(round(len(frame) * pct))
    for position, column in enumerate(frame.columns):
        if column not in columns:
            continue
        if column in uniform:
            if frame[column].isna().any():
                raise ValueError(f"column '{column}' already has gaps")
            w = np.ones(len(frame))
        else:
            values = frame[column].to_numpy(dtype=float)
            if np.isnan(values).any():
                raise ValueError(f"column '{column}' already has gaps")
            w = weights(column, values)
        stream = np.random.default_rng(np.random.SeedSequence([seed, position]))
        hidden = stream.choice(len(frame), size=count, replace=False, p=w / w.sum())
        out.loc[out.index[hidden], column] = np.nan
    return out


def outcome(complete: pd.DataFrame, pct: float, odds: float, seed: int) -> pd.DataFrame:
    y = labels(complete)
    if len(np.unique(y)) != 2:
        raise ValueError("the outcome-dependent family needs a binary label")
    features = [c for c in complete.columns if c != TARGET]
    return hide(complete, features, pct, seed, lambda _c, _v: odds ** y)


def noise(mcar: pd.DataFrame, pct: float, odds: float, seed: int) -> pd.DataFrame:
    if NOISE in mcar.columns:
        raise ValueError(f"'{NOISE}' already exists")
    y = labels(mcar)
    if len(np.unique(y)) != 2:
        raise ValueError("the positive control needs a binary label")
    out = mcar.copy()
    out.insert(len(out.columns) - (1 if out.columns[-1] == TARGET else 0), NOISE,
               np.random.default_rng(np.random.SeedSequence([seed, 10**6])).standard_normal(len(out)))
    return hide(out, [NOISE], pct, seed, lambda _c, _v: odds ** y)


def probit(complete: pd.DataFrame, pct: float, slope: float, seed: int) -> pd.DataFrame:
    def weights(_column: str, values: NDArray[np.float64]) -> NDArray[np.float64]:
        spread = values.std()
        z = (values - values.mean()) / spread if spread > 0 else np.zeros_like(values)
        return np.asarray(norm.cdf(slope * z), dtype=float)
    return hide(complete, [c for c in complete.columns if c != TARGET], pct, seed, weights)


def signs(complete: pd.DataFrame) -> dict[str, float]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    y = labels(complete)
    if len(np.unique(y)) != 2:
        raise ValueError("the sign family needs a binary label")
    features = [c for c in complete.columns if c != TARGET]
    coef = LogisticRegression(max_iter=5000).fit(StandardScaler().fit_transform(complete[features]), y).coef_[0]
    return {c: float(np.sign(v)) or 1.0 for c, v in zip(features, coef)}


def sign(complete: pd.DataFrame, pct: float, direction: str, seed: int) -> pd.DataFrame:
    s = signs(complete)
    flip = 1.0 if direction == "plus" else -1.0

    def weights(column: str, values: NDArray[np.float64]) -> NDArray[np.float64]:
        spread = values.std()
        z = (values - values.mean()) / spread if spread > 0 else np.zeros_like(values)
        return np.asarray(norm.cdf(flip * 0.5 * s[column] * z), dtype=float)
    return hide(complete, [c for c in complete.columns if c != TARGET], pct, seed, weights)


def mcar(complete: pd.DataFrame, pct: float, seed: int) -> pd.DataFrame:
    return hide(complete, [c for c in complete.columns if c != TARGET], pct, seed, lambda _c, v: np.ones(len(v)))


def declared_categoricals(base: str) -> list[str]:
    """The columns ``datasets/categorical_columns/<base>.txt`` declares, as the training pipeline reads them
    (src/training/data.py, ``declared_column_types``): dtypes never decide, and no file means none."""
    path = CATEGORICAL_COLUMNS / f"{base}.txt"
    text = path.read_text().strip() if path.exists() else ""
    return text.split(",") if text else []


def partners(
    features: Sequence[str], categorical: Collection[str] = (), pairs: Sequence[tuple[str, str]] | None = None
) -> dict[str, str]:
    """Each paired column's driver, the column whose value its gaps follow. Without ``pairs`` the numerical
    features (those not in ``categorical``) pair by position, (0, 1), (2, 3), ..., an odd one left out; ``pairs``
    names them by hand. A pair is two different numerical features, and a column is in at most one pair."""
    numerical = [column for column in features if column not in categorical]
    if pairs is None:
        pairs = list(zip(numerical[0::2], numerical[1::2]))
    drivers: dict[str, str] = {}
    for a, b in pairs:
        for column in (a, b):
            if column not in numerical:
                raise ValueError(f"'{column}' is not a numerical feature column")
            if column in drivers:
                raise ValueError(f"'{column}' is in more than one pair")
        if a == b:
            raise ValueError(f"'{a}' cannot drive its own gaps")
        drivers[a], drivers[b] = b, a
    return drivers


def nsc(
    complete: pd.DataFrame, pct: float, slope: float, seed: int,
    categorical: Collection[str] = (), pairs: Sequence[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """MNAR with no self-censoring: each paired column's gaps follow its partner's value in ``complete``."""
    features = [c for c in complete.columns if c != TARGET]
    drivers = partners(features, categorical, pairs)

    def weights(column: str, values: NDArray[np.float64]) -> NDArray[np.float64]:
        if slope == 0:  # the MCAR twin: the mcar family's weights exactly, so the same cells
            return np.ones(len(values))
        driver = complete[drivers[column]].to_numpy(dtype=float)
        spread = driver.std()
        z = (driver - driver.mean()) / spread if spread > 0 else np.zeros_like(driver)
        return np.asarray(norm.cdf(slope * z), dtype=float)
    return hide(complete, features, pct, seed, weights, uniform=[c for c in features if c not in drivers])


def _stratified_odds_ratio(a: NDArray[np.bool_], b: NDArray[np.bool_], *strata: NDArray[np.float64]) -> float:
    """Mantel-Haenszel odds ratio of two indicators within the cells of ``strata``'s quantile bins (2 to 10 per
    variable, about 40 rows a cell); NaN when no cell holds both outcomes of both."""
    bins = int(np.clip(round((len(a) / 40) ** (1 / len(strata))), 2, 10))
    cell = np.zeros(len(a), dtype=int)
    for values in strata:
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
        cell = cell * bins + np.searchsorted(edges, values, side="right")
    concordant = discordant = 0.0
    for key in np.unique(cell):
        x, y = a[cell == key], b[cell == key]
        concordant += float((x & y).sum()) * float((~x & ~y).sum()) / len(x)
        discordant += float((x & ~y).sum()) * float((~x & y).sum()) / len(x)
    return concordant / discordant if discordant > 0 else float("nan")


def nsc_checks(frame: pd.DataFrame, complete: pd.DataFrame, drivers: Mapping[str, str], max_rows: int = 20000) -> pd.DataFrame:
    """The acceptance checks of an ``nsc`` table, one row per paired column:

    - ``auc``: how well the driver's value ranks the column's gaps (0.5 for the twin);
    - ``driver_shift`` and ``own_shift``: mean of the driver, and of the column itself, in the rows where the
      column is hidden minus where it is seen, in complete-table SDs. The own shift is not zero when the pair
      is correlated; it is the bias a reader blind to the pattern inherits;
    - ``top_decile_observed``: the share of the column still seen in the driver's top tenth, the positivity the
      identification needs;
    - ``pair_odds_ratio``: the Mantel-Haenszel odds ratio of the pair's two indicators within cells of both
      complete values (quantile bins of each), which no self-censoring and no colluder put near 1. Read it against
      the slope-0 twin's: on a table of a few hundred rows the bins are 4 by 4, one draw scatters by about 0.2 in
      log, and a strongly dependent pair keeps some of its dependence inside a bin (kc2 prints 0.73 to 1.28);
    - ``r2``: cross-validated R2 of the column from every other feature on the complete table (at most
      ``max_rows`` rows), because the room for a gain scales with what the rest of the row leaves unexplained.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.model_selection import KFold, cross_val_predict

    def z(column: str) -> NDArray[np.float64]:
        values = complete[column].to_numpy(dtype=float)
        spread = values.std()
        return (values - values.mean()) / spread if spread > 0 else np.zeros_like(values)

    features = [c for c in complete.columns if c != TARGET]
    sample = complete if len(complete) <= max_rows else complete.sample(max_rows, random_state=0)
    encoded = sample[features].apply(lambda s: s if is_numeric_dtype(s) else pd.Series(pd.factorize(s)[0], index=s.index))
    rows = []
    for column, driver in drivers.items():
        gap = frame[column].isna().to_numpy()
        other = frame[driver].isna().to_numpy()
        own, drive = z(column), z(driver)
        mixed = 0 < gap.sum() < len(gap)
        top = drive >= np.quantile(drive, 0.9)
        odds = _stratified_odds_ratio(gap, other, own, drive)
        predicted = cross_val_predict(
            HistGradientBoostingRegressor(max_iter=100, random_state=0), encoded.drop(columns=column), sample[column],
            cv=KFold(3, shuffle=True, random_state=0),  # shuffled: a file sorted by class or time would understate it
        )
        rows.append({
            "column": column, "driver": driver,
            "auc": float(roc_auc_score(gap, drive)) if mixed else float("nan"),
            "driver_shift": float(drive[gap].mean() - drive[~gap].mean()) if mixed else float("nan"),
            "own_shift": float(own[gap].mean() - own[~gap].mean()) if mixed else float("nan"),
            "top_decile_observed": float(1.0 - gap[top].mean()),
            "pair_odds_ratio": odds,
            "r2": float(r2_score(sample[column], predicted)),
        })
    return pd.DataFrame(rows, columns=["column", "driver", "auc", "driver_shift", "own_shift", "top_decile_observed", "pair_odds_ratio", "r2"])


def write(frame: pd.DataFrame, path: Path) -> None:
    """Write ``frame``; an existing file with the same contents is kept, one with others is refused."""
    write_text(frame.to_csv(index=False, lineterminator="\n"), path)


def write_text(text: str, path: Path) -> None:
    """``write``'s rule for any text. Line ends are LF on every system: the bytes a Linux run always wrote, where
    Windows used to write CR CR LF and then refuse its own file."""
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            print(f"kept {path} (unchanged)")
            return
        sys.exit(f"refusing to overwrite {path}: it exists with other contents")
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {path}")


def report(frame: pd.DataFrame, reference: pd.DataFrame | None, name: str) -> None:
    """The integrity checks: per-column counts, the hidden-minus-observed shift, per-class rates."""
    features = [c for c in frame.columns if c != TARGET]
    gaps = frame[features].isna()
    y = labels(frame)
    rates = {int(k): float(gaps[y == k].to_numpy().mean()) for k in np.unique(y)}
    line = f"{name}: {gaps.to_numpy().mean():.3f} of feature cells missing; by class {rates}"
    if reference is not None:
        shifts = []
        for column in features:
            if column not in reference.columns or not gaps[column].any() or not is_numeric_dtype(reference[column]):
                continue
            truth = reference[column].to_numpy(dtype=float)
            spread = truth.std()
            if spread > 0:
                mask = gaps[column].to_numpy()
                shifts.append((truth[mask].mean() - truth[~mask].mean()) / spread)
        line += f"; hidden − observed shift {np.mean(shifts):+.3f}" if shifts else ""
    print(line)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=["outcome", "noise", "probit", "mcar", "sign", "nsc"])
    parser.add_argument("--direction", choices=["plus", "minus"], default="plus")
    parser.add_argument("--bases", nargs="+", required=True)
    parser.add_argument("--pct", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--odds", type=float, default=3.0)
    parser.add_argument("--slope", type=float, default=0.5)
    parser.add_argument("--pairs", nargs="+", metavar="A:B", help="nsc: the pairs by hand; every other column is uniform")
    parser.add_argument("--no-checks", action="store_true", help="nsc: skip the acceptance checks")
    parser.add_argument("--root", type=Path, default=ROOT, help="the tables' root (default processed_datasets)")
    o = parser.parse_args(argv)
    level = f"{round(o.pct * 100):02d}nan"
    root = o.root
    if o.family == "nsc" and o.pairs and any(pair.count(":") != 1 for pair in o.pairs):
        parser.error("--pairs takes A:B items")
    for base in o.bases:
        # For nsc alone, so the older families' files still reproduce: the default parser can be one ULP off, and a
        # long float (the MIMIC tables hold float32 values) would then be written back spelt otherwise than in the
        # complete table, which the training loader refuses.
        complete = pd.read_csv(root / base / f"{base}_00nan.csv", float_precision="round_trip" if o.family == "nsc" else None)
        if o.family == "outcome":
            frame, name = outcome(complete, o.pct, o.odds, o.seed), f"{base}_outcome{dial(o.odds)}_s{o.seed}_{level}"
        elif o.family == "noise":
            frame = noise(pd.read_csv(root / base / f"{base}_{level}.csv"), o.pct, o.odds, o.seed)
            name = f"{base}_noise{dial(o.odds)}_s{o.seed}_{level}"
        elif o.family == "sign":
            frame, name = sign(complete, o.pct, o.direction, o.seed), f"{base}_sign{o.direction}_s{o.seed}_{level}"
        elif o.family == "mcar":
            frame, name = mcar(complete, o.pct, o.seed), f"{base}_mcar_s{o.seed}_{level}"
        elif o.family == "nsc":
            categorical = declared_categoricals(base)
            pairs = [(a, b) for a, b in (pair.split(":", 1) for pair in o.pairs)] if o.pairs else None
            drivers = partners([c for c in complete.columns if c != TARGET], categorical, pairs)
            frame, name = nsc(complete, o.pct, o.slope, o.seed, categorical, pairs), f"{base}_nsc{dial(o.slope)}_s{o.seed}_{level}"
        else:
            frame, name = probit(complete, o.pct, o.slope, o.seed), f"{base}_probit{dial(o.slope)}_s{o.seed}_{level}"
        record = ""
        if o.family == "nsc":
            # In table order, so the same pairs spelt in another order are the same record; and compared before
            # the table is written, so a table never lands beside a record of other pairs.
            record = json.dumps({"family": "nsc", "base": base, "slope": o.slope, "seed": o.seed, "pct": o.pct,
                                 "drivers": {c: drivers[c] for c in complete.columns if c in drivers},
                                 "uniform": [c for c in complete.columns if c != TARGET and c not in drivers]}, indent=2) + "\n"
            sidecar = root / base / f"{name}.nsc.json"
            if sidecar.exists() and sidecar.read_text(encoding="utf-8") != record:
                sys.exit(f"refusing to overwrite {sidecar}: it exists with other contents")
        write(frame, root / base / f"{name}.csv")
        report(frame, complete, name)
        if o.family == "nsc":
            write_text(record, sidecar)
            if not o.no_checks:
                with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
                    print(nsc_checks(frame, complete, drivers).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
