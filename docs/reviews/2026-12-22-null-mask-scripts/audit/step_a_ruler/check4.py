"""Parts 3 and 4: fold scaler (which rows it was fitted on), fake ledgers' actual vs pilot-b2, back-mapping of imputed,
and an end-to-end reproduction of one fold of the four fake experiments."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler

REPO = Path("<repo>")
ROOT = REPO / "results" / "explore-pilots-2026-12-22"
sys.path.insert(0, str(REPO / "docs/reviews/2026-12-22-null-mask-scripts/pilot"))
from ruler_on_pilot_cells import KW, chain, ledgers, two_stage  # noqa: E402

HERE = Path(__file__).parent
SEED = 21
FAKES = ("pilot-chain", "pilot-2s-mean", "pilot-2s-draw", "pilot-b0")


def load(variant: str):
    base = variant.split("_", 1)[0]
    complete_frame = pd.read_csv(ROOT / "data" / base / f"{base}_00nan.csv")
    variant_frame = pd.read_csv(ROOT / "data" / base / f"{variant}.csv")
    features = [c for c in complete_frame.columns if c != "class"]
    return complete_frame, variant_frame, features


def ref_folds(variant_frame):
    labels = LabelEncoder().fit_transform(variant_frame["class"])
    out = []
    for trval, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(variant_frame, labels):
        a, b = next(StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED).split(variant_frame.iloc[trval], labels[trval]))
        out.append((trval[a], trval[b], test))
    return out


def run_dir(experiment: str, variant: str) -> Path:
    return next((ROOT / "runs" / experiment / f"{variant}_s{SEED}" / "results" / variant).iterdir())


def units(variant: str, folds: tuple[int, ...], columns: tuple[str, ...]) -> None:
    complete_frame, variant_frame, features = load(variant)
    ref = ref_folds(variant_frame)
    b2 = ledgers(run_dir("pilot-b2", variant))
    print(f"\n===== units: {variant}")
    for fold in folds:
        tr, val, test = ref[fold - 1]
        led = b2[fold]
        ind = led[(led["population"] == "induced") & (led["kind"] == "numerical")]
        for column in columns:
            cells = ind[ind["column"] == column]
            truth = cells["actual_original_units"].astype(float).to_numpy()
            scaled = cells["actual"].astype(float).to_numpy()
            slope, intercept = np.polyfit(truth, scaled, 1)
            s35 = StandardScaler().fit(variant_frame[[column]].iloc[tr])
            s40 = StandardScaler().fit(variant_frame[[column]].iloc[np.concatenate([tr, val])])
            sall = StandardScaler().fit(variant_frame[[column]])
            print(f"fold {fold} {column}: ledger slope {slope:.9g} intercept {intercept:.9g} | "
                  f"3,500 train rows: {1 / s35.scale_[0]:.9g} {-s35.mean_[0] / s35.scale_[0]:.9g} | "
                  f"4,000 train+val rows: {1 / s40.scale_[0]:.9g} {-s40.mean_[0] / s40.scale_[0]:.9g} | "
                  f"whole table: {1 / sall.scale_[0]:.9g} {-sall.mean_[0] / sall.scale_[0]:.9g}")
            # b2: imputed vs imputed_original_units under the same map
            b2_imp = cells["imputed"].astype(float).to_numpy()
            b2_imp_o = cells["imputed_original_units"].astype(float).to_numpy()
            print(f"     b2 imputed: max |slope*orig+intercept - imputed| = {np.abs(slope * b2_imp_o + intercept - b2_imp).max():.3g}")
            lo, hi = complete_frame[column].min(), complete_frame[column].max()
            for fake in FAKES:
                f = ledgers(run_dir(fake, variant))[fold]
                fc = f[f["column"] == column]
                merged = cells[["row", "actual", "actual_original_units"]].merge(fc[["row", "actual", "imputed"]], on="row", suffixes=("_b2", "_fake"), how="outer", indicator=True)
                both = (merged["_merge"] == "both").all()
                same_actual = (merged["actual_b2"].astype(float) == merged["actual_fake"].astype(float)).all()
                back = (merged["imputed"].astype(float).to_numpy() - intercept) / slope
                t = merged["actual_original_units"].astype(float).to_numpy()
                print(f"     {fake}: same cells {both} ({len(fc)} vs {len(cells)}); actual equal to b2's {same_actual}; "
                      f"imputed back in original units: min {back.min():.4g} max {back.max():.4g} mean {back.mean():.4g} "
                      f"(column range [{lo:.4g}, {hi:.4g}], truth mean at these cells {t.mean():.4g}); RMSE orig {np.sqrt(np.mean((back - t) ** 2)):.4g}, "
                      f"truth sd {t.std():.4g}; share outside the column's range {np.mean((back < lo) | (back > hi)):.3f}")
    # whole-ledger equality of actual for every fold, every fake experiment
    for fake in FAKES:
        fl = ledgers(run_dir(fake, variant))
        total, bad, n_extra = 0, 0, 0
        for fold, led in b2.items():
            ind = led[(led["population"] == "induced") & (led["kind"] == "numerical")].reset_index(drop=True)
            f = fl[fold].reset_index(drop=True)
            if len(f) != len(ind):
                n_extra += abs(len(f) - len(ind))
                continue
            total += len(f)
            bad += int(((f["row"] != ind["row"]) | (f["column"] != ind["column"]) | (f["actual"].astype(float) != ind["actual"].astype(float))).sum())
            assert set(f["population"]) == {"induced"} and set(f["kind"]) == {"numerical"}
        print(f"{fake}: {total} cells over 5 folds, {bad} with a different row/column/actual from pilot-b2's numerical induced cells; length mismatch {n_extra}")


def reproduce(variant: str, fold: int) -> None:
    """Re-run main()'s body for one fold with the INDEPENDENTLY derived test rows; compare with the files on disk."""
    complete_frame, variant_frame, features = load(variant)
    complete = complete_frame[features].to_numpy(float)
    gaps = variant_frame[features].isna().to_numpy()
    test = ref_folds(variant_frame)[fold - 1][2]
    train = np.ones(len(complete), bool)
    train[test] = False
    stream = np.random.default_rng([SEED, fold])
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
    led = ledgers(run_dir("pilot-b2", variant))[fold]
    ind = led[(led["population"] == "induced") & (led["kind"] == "numerical")]
    print(f"\n===== reproduction: {variant} fold {fold}")
    for fake, answer in answers.items():
        f = ledgers(run_dir(fake, variant))[fold]
        worst = 0.0
        for column in ind["column"].unique():
            cells = ind[ind["column"] == column]
            truth = cells["actual_original_units"].astype(float).to_numpy()
            scaled = cells["actual"].astype(float).to_numpy()
            slope, intercept = np.polyfit(truth, scaled, 1)
            mine = slope * answer[features.index(column)][test[cells["row"].to_numpy()]] + intercept
            disk = f[f["column"] == column]["imputed"].astype(float).to_numpy()
            worst = max(worst, float(np.abs(mine - disk).max()))
        print(f"{fake}: max |recomputed imputed - imputed on disk| = {worst:.3g}")


if __name__ == "__main__":
    units("elec5kp_nsc2p0_s21_60nan", (1, 4), ("nswprice", "transfer"))
    units("elec5kp_nsc0p0_s21_60nan", (1, 4), ("nswprice", "transfer"))
    reproduce("elec5kp_nsc2p0_s21_60nan", 2)
