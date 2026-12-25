"""Part 3, measured: the ruler refitted on the real model's 3,500 training rows only (validation rows excluded),
written as fake ledgers into a SCRATCH root (never results/), beside copies of the on-disk ledgers.

    python check5.py <variant> b0|chain [...]
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

REPO = Path("<repo>")
ROOT = REPO / "results" / "explore-pilots-2026-12-22"
sys.path.insert(0, str(REPO / "docs/reviews/2026-12-22-null-mask-scripts/pilot"))
from ruler_on_pilot_cells import KW, chain, ledgers  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "scratch_root" / "runs"
SEED = 21
STAMP = "20261222_235959"


def run_dir(experiment: str, variant: str) -> Path:
    return next((ROOT / "runs" / experiment / f"{variant}_s{SEED}" / "results" / variant).iterdir())


def copy_existing(experiment: str, variant: str) -> None:
    src = run_dir(experiment, variant)
    dst = OUT / experiment / f"{variant}_s{SEED}" / "results" / variant / src.name
    if dst.exists():
        return
    (dst / "imputation").mkdir(parents=True)
    (dst / "metrics").mkdir()
    for path in (src / "imputation").glob("imputation_fold_*_cells.csv"):
        shutil.copyfile(path, dst / "imputation" / path.name)
    (dst / "metrics" / "cv_summary.json").write_text("{}", encoding="utf-8")


def main(variant: str, arms: list[str]) -> None:
    base = variant.split("_", 1)[0]
    cf = pd.read_csv(ROOT / "data" / base / f"{base}_00nan.csv")
    vf = pd.read_csv(ROOT / "data" / base / f"{variant}.csv")
    features = [c for c in cf.columns if c != "class"]
    complete = cf[features].to_numpy(float)
    gaps = vf[features].isna().to_numpy()
    for experiment in ("pilot-null", "pilot-b2", "pilot-chain", "pilot-b0"):
        copy_existing(experiment, variant)
    labels = LabelEncoder().fit_transform(vf["class"])
    b2 = ledgers(run_dir("pilot-b2", variant))
    fills: dict[str, dict[int, pd.DataFrame]] = {f"pilot-{arm}-tr3500": {} for arm in arms}
    for k, (trval, test) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(vf, labels)):
        fold = k + 1
        a, _ = next(StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED).split(vf.iloc[trval], labels[trval]))
        train = np.zeros(len(complete), bool)
        train[trval[a]] = True  # the real model's training rows only; validation and test rows are inputs only
        start = time.time()
        answers = {}
        if "chain" in arms:
            answers["pilot-chain-tr3500"] = chain(complete, gaps, train, np.random.default_rng([SEED, fold]))
        if "b0" in arms:
            flags = gaps.astype(float)
            shown = np.where(gaps, np.nan, complete)
            single = {}
            for j in range(len(features)):
                others = [c for c in range(len(features)) if c != j]
                x = np.hstack([shown[:, others], flags[:, others]])
                fit = np.where(train & ~gaps[:, j])[0]
                single[j] = np.zeros(len(complete))
                single[j][gaps[:, j]] = HistGradientBoostingRegressor(**KW).fit(x[fit], complete[fit, j]).predict(x[gaps[:, j]])
            answers["pilot-b0-tr3500"] = single
        led = b2[fold]
        induced = led[(led["population"] == "induced") & (led["kind"] == "numerical")].copy()
        at_row = test[induced["row"].to_numpy()]
        truth = induced["actual_original_units"].astype(float).to_numpy()
        scaled = induced["actual"].astype(float).to_numpy()
        for name, answer in answers.items():
            imputed = np.empty(len(induced))
            for column in induced["column"].unique():
                cells = (induced["column"] == column).to_numpy()
                slope, intercept = np.polyfit(truth[cells], scaled[cells], 1)
                imputed[cells] = slope * answer[features.index(column)][at_row[cells]] + intercept
            fills[name][fold] = pd.DataFrame({"row": induced["row"].to_numpy(), "column": induced["column"].to_numpy(), "kind": "numerical",
                                              "population": "induced", "actual": scaled, "imputed": imputed})
        print(f"{variant} fold {fold}: {time.time() - start:.0f}s", flush=True)
    for name, cells in fills.items():
        run = OUT / name / f"{variant}_s{SEED}" / "results" / variant / STAMP
        (run / "imputation").mkdir(parents=True, exist_ok=True)
        (run / "metrics").mkdir(exist_ok=True)
        for fold, frame in cells.items():
            frame.to_csv(run / "imputation" / f"imputation_fold_{fold}_cells.csv", index=False)
        (run / "metrics" / "cv_summary.json").write_text("{}", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
