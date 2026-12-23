"""The ruler for the 10-pair read of step A (audit, section 5.9): chained equations with gap flags, as the mean of
several residual-draw streams, fitted on the rows the real model trains on. Not B2.

    uv run --python 3.11 python docs/reviews/2026-12-22-null-mask-scripts/pilot/ruler_averaged.py \
        results/explore-pilots-2026-12-22 21 elec5kp_nsc2p0_s21_60nan elec5kp_nsc0p0_s21_60nan

Differences from ruler_on_pilot_cells.py, both asked for by its verification:
- the folds and the validation split are the training code's own (src/training/data.py, build_folds: StratifiedKFold
  on the label with the run's seed, then a stratified 12.5% validation split of the rest), so the imputers fit on
  the same 3,500 rows as the real model and never on its validation rows. Nothing is taken on trust: every scored
  truth of the ledger must equal the complete table at the derived row, and the ledger's unit must be the
  standardisation of the variant's observed values on those 3,500 rows;
- the chain's answer is the mean over ``STREAMS`` independent residual-draw streams, because one realisation moved a
  fold's RMSE by up to 5%.

Writes fake experiments ``pilot-chain5`` (the ruler) and ``pilot-b0t`` (one pass, NaN at gaps plus flags) beside the
pilot runs, for scripts/explore/nsc_read.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nsc_odds_analogue import KW, chain  # noqa: E402
from ruler_on_pilot_cells import ledgers, write_run  # noqa: E402

STREAMS = 5


def training_folds(labels: np.ndarray, seed: int, cv_folds: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train rows, test rows) per fold, as build_folds makes them for a table with two populated classes."""
    encoded = LabelEncoder().fit_transform(labels)
    out = []
    for rest, test in StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed).split(np.zeros(len(encoded)), encoded):
        ratio = 0.1 / (1.0 - 1.0 / cv_folds)
        keep, _validation = next(StratifiedShuffleSplit(n_splits=1, test_size=ratio, random_state=seed).split(np.zeros(len(rest)), encoded[rest]))
        out.append((rest[keep], test))
    return out


def main(argv: list[str]) -> int:
    root, seed, variants = Path(argv[0]), int(argv[1]), argv[2:]
    for variant in variants:
        base = variant.split("_", 1)[0]
        complete_frame = pd.read_csv(root / "data" / base / f"{base}_00nan.csv")
        variant_frame = pd.read_csv(root / "data" / base / f"{variant}.csv")
        features = [c for c in complete_frame.columns if c != "class"]
        complete = complete_frame[features].to_numpy(float)
        gaps = variant_frame[features].isna().to_numpy()
        run = next((root / "runs" / "pilot-b2" / f"{variant}_s{seed}" / "results" / variant).iterdir())
        folds = training_folds(complete_frame["class"].to_numpy(), seed)
        fills: dict[str, dict[int, pd.DataFrame]] = {"pilot-chain5": {}, "pilot-b0t": {}}
        for fold, ledger in ledgers(run).items():
            train_rows, test_rows = folds[fold - 1]
            train = np.zeros(len(complete), bool)
            train[train_rows] = True
            induced = ledger[(ledger["population"] == "induced") & (ledger["kind"] == "numerical")].copy()
            at_row = test_rows[induced["row"].to_numpy()]
            at_col = np.array([features.index(c) for c in induced["column"]])
            truth = induced["actual_original_units"].astype(float).to_numpy()
            scaled = induced["actual"].astype(float).to_numpy()
            if not np.allclose(complete[at_row, at_col], truth, rtol=1e-9, atol=1e-12) or not gaps[at_row, at_col].all():
                raise ValueError(f"{variant} fold {fold}: the derived test rows do not hold the ledger's truths")
            # Every gap of a test row is a scored cell, and nothing else is.
            if int(gaps[test_rows][:, [features.index(c) for c in induced["column"].unique()]].sum()) != len(induced):
                raise ValueError(f"{variant} fold {fold}: the ledger's scored cells are not the test rows' gaps")
            observed = np.where(gaps, np.nan, complete)
            unit = {}
            for column in induced["column"].unique():
                j = features.index(column)
                mean, spread = np.nanmean(observed[train_rows, j]), np.nanstd(observed[train_rows, j])
                cells = (induced["column"] == column).to_numpy()
                if not np.allclose((truth[cells] - mean) / spread, scaled[cells], rtol=1e-4, atol=1e-4):
                    raise ValueError(f"{variant} fold {fold} {column}: the ledger's unit is not the 3,500 training rows' scale")
                unit[column] = (mean, spread)

            answers = {"pilot-chain5": {j: np.zeros(len(complete)) for j in range(len(features))}}
            for stream in range(STREAMS):
                one = chain(complete, gaps, train, np.random.default_rng([seed, fold, stream]))
                for j in one:
                    answers["pilot-chain5"][j] += one[j] / STREAMS
            flags = gaps.astype(float)
            single = {}
            for j in range(len(features)):
                others = [c for c in range(len(features)) if c != j]
                x = np.hstack([observed[:, others], flags[:, others]])
                fit = np.where(train & ~gaps[:, j])[0]
                single[j] = np.zeros(len(complete))
                single[j][gaps[:, j]] = HistGradientBoostingRegressor(**KW).fit(x[fit], complete[fit, j]).predict(x[gaps[:, j]])
            answers["pilot-b0t"] = single

            for name, answer in answers.items():
                imputed = np.empty(len(induced))
                for column, (mean, spread) in unit.items():
                    cells = (induced["column"] == column).to_numpy()
                    slope, intercept = np.polyfit(truth[cells], scaled[cells], 1)  # the ledger's own float32 map
                    imputed[cells] = slope * answer[features.index(column)][at_row[cells]] + intercept
                fills[name][fold] = pd.DataFrame({
                    "row": induced["row"].to_numpy(), "column": induced["column"].to_numpy(), "kind": "numerical",
                    "population": "induced", "actual": scaled, "imputed": imputed,
                })
            print(f"{variant} fold {fold}: {int(train.sum())} training rows, {len(test_rows)} test rows, {len(induced)} numerical gaps", flush=True)
        for name, cells in fills.items():
            write_run(root, name, variant, seed, cells)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
