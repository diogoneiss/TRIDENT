"""Step A of the quick check (audit, section 5.9): the published route on the pilots' own cells. Not B2.

    uv run --python 3.11 python docs/reviews/2026-12-22-null-mask-scripts/pilot/ruler_on_pilot_cells.py \
        results/explore-pilots-2026-12-22 elec5kp_nsc2p0_s21_60nan elec5kp_nsc0p0_s21_60nan ...

For each variant and each fold of the pilot's B2 run, HGB imputers are fitted on the rows outside the fold's test
split and asked for the fold's real gaps; their fills are written as cell ledgers of fake experiments beside the
pilot runs, so scripts/explore/nsc_read.py reads them exactly as it reads B2 and the null arm: same cells, same
truths, same fold units, same split by the partner's state.

- ``pilot-chain``: chained equations with the other columns' gap flags as predictors, thirteen sweeps with residual
  draws, the last ten predictions averaged (nsc_odds_analogue.chain). The ruler.
- ``pilot-2s-mean`` and ``pilot-2s-draw``: fill once, then train once (nsc_odds_analogue.two_stage).
- ``pilot-b0``: one pass, NaN at gaps plus the gap flags, no extra hidden cells.

Fold membership is not re-derived: each ledger row is matched to the table row with the same gap pattern and the
same complete values at its scored and hidden cells, test rows keep the table's order, and every scored truth is
asserted equal to the complete table's value. Two rows the ledger cannot tell apart are taken in table order; an
independent check against the seeded splitter found the mapping exact on elec5kp_nsc2p0 and off at one position
of 5,000 on each of the other three tables (same truths, another row's visible cells; under 0.1% of a fold's RMSE).
The fold's scaler is read off the ledger (``actual`` is an affine map of ``actual_original_units``), so the fills
are in the ledger's unit. The imputers never see a held-out truth: targets are observed cells of training rows only.

Two things favour these arms over the real model and are not corrected here: they fit on all 4,000 rows outside
the test split, where the real model trains on 3,500 and validates on 500 (about one point of RMSE); and the chain
is one realisation of its residual draws, whose noise per fold is as large as the margins being read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nsc_odds_analogue import KW, chain, two_stage  # noqa: E402

STAMP = "20261222_230000"


def ledgers(run: Path) -> dict[int, pd.DataFrame]:
    out = {}
    for path in sorted((run / "imputation").glob("imputation_fold_*_cells.csv")):
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        frame["row"] = frame["row"].astype(int)
        out[int(path.name.split("_fold_")[1].split("_")[0])] = frame
    return out


def test_rows(ledger: pd.DataFrame, complete: np.ndarray, gaps: np.ndarray, features: list[str], taken: set[int]) -> np.ndarray:
    """The table row of every position of the fold's test frame; -1 for a position with no scored gap that the
    ledger does not pin down (a row with no gap and no hidden cell: nothing of it is scored)."""
    size = int(ledger["row"].max()) + 1
    known = ledger[ledger["population"].isin(["induced", "masked"]) & ledger["column"].isin(features)]
    by_row = {position: cells for position, cells in known.groupby("row")}
    candidates: dict[int, np.ndarray] = {}
    fitting: dict[int, np.ndarray] = {}
    scored = np.zeros(size, bool)
    for position in range(size):
        cells = by_row.get(position)
        pattern = np.zeros(len(features), bool)
        ok = np.ones(len(complete), bool)
        if cells is not None:
            induced = cells[cells["population"] == "induced"]
            scored[position] = len(induced) > 0
            pattern[[features.index(c) for c in induced["column"]]] = True
            at = [features.index(c) for c in cells["column"]]
            values = cells["actual_original_units"].astype(float).to_numpy()
            ok &= np.isclose(complete[:, at], values, rtol=1e-9, atol=1e-12).all(axis=1)
        ok &= (gaps == pattern).all(axis=1)
        fitting[position] = np.flatnonzero(ok)
        candidates[position] = np.array([i for i in fitting[position] if i not in taken], dtype=int)
    rows = np.full(size, -1)
    used: set[int] = set()
    while True:
        low = np.maximum.accumulate(np.concatenate([[-1], rows[:-1]]))  # the largest row placed before each position
        placed_after = np.where(rows >= 0, rows, len(complete))
        high = np.minimum.accumulate(np.concatenate([placed_after[1:], [len(complete)]])[::-1])[::-1]
        changed = False
        for position in np.flatnonzero(rows < 0):
            options = [int(i) for i in candidates[position] if low[position] < i < high[position] and i not in used]
            if len(options) == 1 or (len(options) > 1 and _interchangeable(options, complete, gaps)):
                rows[position] = options[0]
                used.add(options[0])
                changed = True
                break  # the bounds moved: recompute them
        if not changed:
            # Rows the ledger cannot tell apart (same gaps, same values at every scored or hidden cell) but that
            # differ in a visible cell: take the first, and say so. Their scored truths are the same; the fill is
            # then predicted from the other row's visible cells.
            stuck = [p for p in np.flatnonzero(scored & (rows < 0))
                     if any(low[p] < i < high[p] and i not in used for i in candidates[p])]
            if stuck:
                position = stuck[0]
                choice = next(int(i) for i in candidates[position] if low[position] < i < high[position] and i not in used)
            else:
                # Its row went to another position that it also fits (an earlier fold could not tell them apart
                # either): reuse a fitting row. The scored truths are identical; only unread cells may differ.
                lost = [p for p in np.flatnonzero(scored & (rows < 0)) if any(low[p] < i < high[p] for i in fitting[p])]
                if not lost:
                    break
                position = lost[0]
                choice = next(int(i) for i in fitting[position] if low[position] < i < high[position])
            rows[position] = choice
            used.add(choice)
            print(f"    position {position}: several table rows fit, took row {choice}", flush=True)
    if (scored & (rows < 0)).any():
        raise ValueError(f"{int((scored & (rows < 0)).sum())} test rows with scored gaps could not be placed")
    placed = rows[rows >= 0]
    if not (np.diff(placed) >= 0).all():
        raise ValueError("test rows are not in the table's order")
    return rows


def _interchangeable(options: list[int], complete: np.ndarray, gaps: np.ndarray) -> bool:
    """Rows that are the same row twice: same values everywhere and the same gaps."""
    first = options[0]
    return all(np.array_equal(complete[i], complete[first]) and np.array_equal(gaps[i], gaps[first]) for i in options[1:])


def write_run(root: Path, experiment: str, variant: str, seed: int, cells: dict[int, pd.DataFrame]) -> None:
    run = root / "runs" / experiment / f"{variant}_s{seed}" / "results" / variant / STAMP
    (run / "imputation").mkdir(parents=True, exist_ok=True)
    (run / "metrics").mkdir(exist_ok=True)
    for fold, frame in cells.items():
        frame.to_csv(run / "imputation" / f"imputation_fold_{fold}_cells.csv", index=False)
    (run / "metrics" / "cv_summary.json").write_text("{}", encoding="utf-8")


def main(argv: list[str]) -> int:
    root, variants, seed = Path(argv[0]), argv[1:], 21
    for variant in variants:
        base = variant.split("_", 1)[0]
        complete_frame = pd.read_csv(root / "data" / base / f"{base}_00nan.csv")
        variant_frame = pd.read_csv(root / "data" / base / f"{variant}.csv")
        features = [c for c in complete_frame.columns if c != "class"]
        complete = complete_frame[features].to_numpy(float)
        gaps = variant_frame[features].isna().to_numpy()
        run = next((root / "runs" / "pilot-b2" / f"{variant}_s{seed}" / "results" / variant).iterdir())
        fills: dict[str, dict[int, pd.DataFrame]] = {name: {} for name in ("pilot-chain", "pilot-2s-mean", "pilot-2s-draw", "pilot-b0")}
        taken: set[int] = set()
        for fold, ledger in ledgers(run).items():
            rows = test_rows(ledger, complete, gaps, features, taken)
            taken |= set(rows[rows >= 0].tolist())
            train = np.ones(len(complete), bool)
            train[rows[rows >= 0]] = False
            stream = np.random.default_rng([seed, fold])
            answers = {
                "pilot-chain": chain(complete, gaps, train, stream),
                "pilot-2s-mean": two_stage(complete, gaps, train, stream, draw=False),
                "pilot-2s-draw": two_stage(complete, gaps, train, stream, draw=True),
            }
            flags = gaps.astype(float)
            shown = np.where(gaps, np.nan, complete)
            single = {}
            for j in range(len(features)):
                others = [c for c in range(len(features)) if c != j]
                x = np.hstack([shown[:, others], flags[:, others]])
                fit = np.where(train & ~gaps[:, j])[0]
                single[j] = np.zeros(len(complete))
                single[j][gaps[:, j]] = HistGradientBoostingRegressor(**KW).fit(x[fit], complete[fit, j]).predict(x[gaps[:, j]])
            answers["pilot-b0"] = single

            induced = ledger[(ledger["population"] == "induced") & (ledger["kind"] == "numerical")].copy()
            at_row = rows[induced["row"].to_numpy()]
            at_col = np.array([features.index(c) for c in induced["column"]])
            truth = induced["actual_original_units"].astype(float).to_numpy()
            if not np.allclose(complete[at_row, at_col], truth, rtol=1e-9, atol=1e-12) or not gaps[at_row, at_col].all():
                raise ValueError(f"{variant} fold {fold}: the recovered rows do not hold the ledger's truths")
            scaled = induced["actual"].astype(float).to_numpy()
            for name, answer in answers.items():
                imputed = np.empty(len(induced))
                for column in induced["column"].unique():
                    cells = (induced["column"] == column).to_numpy()
                    slope, intercept = np.polyfit(truth[cells], scaled[cells], 1)
                    # The ledger stores float32: the map holds to about 1e-7 of the value.
                    if (np.abs(slope * truth[cells] + intercept - scaled[cells]) > 1e-6 * np.maximum(1.0, np.abs(scaled[cells]))).any():
                        raise ValueError(f"{variant} fold {fold} {column}: the ledger's unit is not an affine map")
                    imputed[cells] = slope * answer[features.index(column)][at_row[cells]] + intercept
                fills[name][fold] = pd.DataFrame({
                    "row": induced["row"].to_numpy(), "column": induced["column"].to_numpy(), "kind": "numerical",
                    "population": "induced", "actual": scaled, "imputed": imputed,
                })
            print(f"{variant} fold {fold}: {int((rows >= 0).sum())} of {len(rows)} test rows placed, {len(induced)} numerical gaps filled", flush=True)
        if len(taken) < len(complete) - 25:
            raise ValueError(f"{variant}: the five test sets cover only {len(taken)} of {len(complete)} rows")
        print(f"{variant}: test sets cover {len(taken)} of {len(complete)} rows", flush=True)
        for name, cells in fills.items():
            write_run(root, name, variant, seed, cells)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
