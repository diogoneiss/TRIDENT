import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

REPO = Path("<repo>")
ROOT = REPO / "results" / "explore-pilots-2026-12-22"
OUT = Path(__file__).resolve().parent
VARIANTS = [("elec5kp_nsc2p0_s21_60nan", 21), ("elec5kp_nsc2p0_s22_60nan", 22), ("elec5kp_nsc0p0_s21_60nan", 21), ("elec5kp_nsc0p0_s22_60nan", 22)]
MECH = ["date", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
DRIVER = {"date": "transfer", "nswprice": "vicprice", "nswdemand": "vicdemand", "vicprice": "nswprice", "vicdemand": "nswdemand", "transfer": "date"}

def my_folds(labels, seed, k=5):
    """Independent re-statement of build_folds (explore/nsc-mnar): returns (train, validation, test) per fold."""
    enc = LabelEncoder().fit_transform(labels)
    out = []
    for tv, test in StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros((len(enc), 1)), enc):
        ratio = max(0.01, min(0.5, 0.1 / (1.0 - 1.0 / k)))
        tr, va = next(StratifiedShuffleSplit(n_splits=1, test_size=ratio, random_state=seed).split(np.zeros((len(tv), 1)), enc[tv]))
        out.append((tv[tr], tv[va], test))
    return out

def load(variant):
    base = variant.split("_", 1)[0]
    cf = pd.read_csv(ROOT / "data" / base / f"{base}_00nan.csv")
    vf = pd.read_csv(ROOT / "data" / base / f"{variant}.csv")
    return cf, vf

def run_dir(experiment, variant, seed):
    d = ROOT / "runs" / experiment / f"{variant}_s{seed}" / "results" / variant
    subs = sorted(p for p in d.iterdir() if p.is_dir())
    assert len(subs) == 1, (experiment, variant, subs)
    return subs[0]

def ledger(experiment, variant, seed, fold):
    p = run_dir(experiment, variant, seed) / "imputation" / f"imputation_fold_{fold}_cells.csv"
    f = pd.read_csv(p, dtype=str, keep_default_na=False)
    f["row"] = f["row"].astype(int)
    return f
