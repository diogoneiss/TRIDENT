"""Independent loader: one cell-level frame for the four arms on the four elec5kp variants.
Does not import the repo's reader. Writes cells.parquet-like CSV in the scratch dir.

usage: python -B build_cells.py <repo> <out_dir>
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
root = repo / "results" / "explore-pilots-2026-12-22"
ARMS = {"b2": ("pilot-b2", "induced"), "null": ("pilot-null", "induced_column_wise"),
        "chain5": ("pilot-chain5", "induced"), "b0t": ("pilot-b0t", "induced")}
VARIANTS = [("2p0", 21), ("2p0", 22), ("0p0", 21), ("0p0", 22)]


def newest_run(experiment: str, variant: str, seed: int) -> Path:
    runs = sorted((root / "runs" / experiment / f"{variant}_s{seed}" / "results" / variant).iterdir())
    runs = [r for r in runs if (r / "metrics" / "cv_summary.json").exists()]
    return runs[-1]


def training_folds(labels: np.ndarray, seed: int, cv_folds: int = 5):
    encoded = LabelEncoder().fit_transform(labels)
    res = []
    for rest, test in StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed).split(np.zeros(len(encoded)), encoded):
        ratio = 0.1 / (1.0 - 1.0 / cv_folds)
        keep, _val = next(StratifiedShuffleSplit(n_splits=1, test_size=ratio, random_state=seed).split(np.zeros(len(rest)), encoded[rest]))
        res.append((rest[keep], test))
    return res


complete_frame = pd.read_csv(root / "data" / "elec5kp" / "elec5kp_00nan.csv")
features = [c for c in complete_frame.columns if c != "class"]
complete = complete_frame[features].to_numpy(float)
full_sd = complete.std(axis=0)

frames = []
for slope, draw in VARIANTS:
    variant = f"elec5kp_nsc{slope}_s{draw}_60nan"
    seed = draw
    drivers = json.loads((root / "data" / "elec5kp" / f"{variant}.nsc.json").read_text(encoding="utf-8"))["drivers"]
    mech = list(drivers)
    vframe = pd.read_csv(root / "data" / "elec5kp" / f"{variant}.csv")
    gaps = vframe[features].isna().to_numpy()
    folds = training_folds(complete_frame["class"].to_numpy(), seed)
    per_arm: dict[str, dict[int, pd.DataFrame]] = {}
    for arm, (experiment, population) in ARMS.items():
        run = newest_run(experiment, variant, seed)
        per_arm[arm] = {}
        for ledger in sorted((run / "imputation").glob("imputation_fold_*_cells.csv")):
            fold = int(re.search(r"_fold_(\d+)_cells", ledger.name)[1])
            cells = pd.read_csv(ledger)
            cells = cells[(cells["population"] == population) & (cells["kind"] == "numerical") & cells["column"].isin(mech)]
            keep = ["row", "column", "actual", "imputed"] + (["actual_original_units"] if "actual_original_units" in cells else [])
            per_arm[arm][fold] = cells[keep].reset_index(drop=True)
    for fold in sorted(per_arm["b2"]):
        base = per_arm["b2"][fold].rename(columns={"imputed": "imp_b2"})
        assert not base.duplicated(["row", "column"]).any()
        for arm in ("null", "chain5", "b0t"):
            other = per_arm[arm][fold][["row", "column", "actual", "imputed"]].rename(columns={"imputed": f"imp_{arm}", "actual": f"actual_{arm}"})
            assert not other.duplicated(["row", "column"]).any(), (variant, fold, arm)
            merged = base.merge(other, on=["row", "column"], how="outer", indicator=True)
            assert (merged["_merge"] == "both").all(), (variant, fold, arm, merged["_merge"].value_counts().to_dict())
            assert np.allclose(merged["actual"], merged[f"actual_{arm}"], atol=1e-6), (variant, fold, arm)
            base = merged.drop(columns=["_merge", f"actual_{arm}"])
        scored = set(zip(base["row"], base["column"]))
        base["partner_missing"] = [(r, drivers[c]) in scored for r, c in zip(base["row"], base["column"])]
        # independent check against the variant table: derive test rows from the training splitter
        train_rows, test_rows = folds[fold - 1]
        at_row = test_rows[base["row"].to_numpy()]
        at_col = np.array([features.index(c) for c in base["column"]])
        truth_ok = np.allclose(complete[at_row, at_col], base["actual_original_units"].astype(float), rtol=1e-9, atol=1e-12)
        gap_ok = bool(gaps[at_row, at_col].all())
        partner_col = np.array([features.index(drivers[c]) for c in base["column"]])
        pm_ok = bool((gaps[at_row, partner_col] == base["partner_missing"].to_numpy()).all())
        n_gaps_expected = int(gaps[test_rows][:, [features.index(c) for c in mech]].sum())
        # common-unit scale: map the ledger's standardised unit back to original, then divide by the complete table's SD
        base["scale_to_common"] = np.nan
        for column, part in base.groupby("column"):
            slope_, _ = np.polyfit(part["actual"].astype(float), part["actual_original_units"].astype(float), 1)
            base.loc[part.index, "scale_to_common"] = slope_ / full_sd[features.index(column)]
        base["partner_value_z"] = (complete[at_row, partner_col] - complete[:, :].mean(axis=0)[partner_col]) / full_sd[partner_col]
        base["slope"], base["draw"], base["fold"] = slope, draw, fold
        print(f"{variant} fold {fold}: {len(base)} cells (expected {n_gaps_expected}), truths ok {truth_ok}, all gaps {gap_ok}, "
              f"partner_missing matches table {pm_ok}, share partner missing {base['partner_missing'].mean():.3f}")
        frames.append(base)

cells = pd.concat(frames, ignore_index=True)
cells.to_csv(out / "cells.csv", index=False)
print(len(cells), "cells written")
