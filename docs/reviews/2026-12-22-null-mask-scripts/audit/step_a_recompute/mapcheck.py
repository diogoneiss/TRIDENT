import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
REPO = Path(sys.argv[1]); ROOT = REPO / "results" / "explore-pilots-2026-12-22"
sys.path.insert(0, str(REPO / "docs" / "reviews" / "2026-12-22-null-mask-scripts" / "pilot"))
import ruler_on_pilot_cells as R  # noqa
for variant in ("elec5kp_nsc2p0_s21_60nan", "elec5kp_nsc0p0_s21_60nan"):
    base = variant.split("_", 1)[0]
    drv = json.loads((ROOT / "data" / base / f"{variant}.nsc.json").read_text(encoding="utf-8"))["drivers"]
    complete_frame = pd.read_csv(ROOT / "data" / base / f"{base}_00nan.csv"); variant_frame = pd.read_csv(ROOT / "data" / base / f"{variant}.csv")
    features = [c for c in complete_frame.columns if c != "class"]
    complete = complete_frame[features].to_numpy(float); gaps = variant_frame[features].isna().to_numpy()
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=21).split(variant_frame, LabelEncoder().fit_transform(variant_frame["class"])))
    run = next((ROOT / "runs" / "pilot-b2" / f"{variant}_s21" / "results" / variant).iterdir())
    taken = set()
    for fold, ledger in R.ledgers(run).items():
        t0 = time.time()
        test_idx = folds[fold - 1][1]
        rows = R.test_rows(ledger, complete, gaps, features, taken)
        taken |= set(rows[rows >= 0].tolist())
        placed = rows >= 0
        ref = test_idx[: len(rows)]
        mism = np.flatnonzero(placed & (rows != ref))
        scored = set(ledger.loc[(ledger["population"] == "induced") & (ledger["kind"] == "numerical") & ledger["column"].isin(list(drv)), "row"])
        train_script = np.ones(len(complete), bool); train_script[rows[placed]] = False
        train_true = np.ones(len(complete), bool); train_true[test_idx] = False
        print(f"{variant} fold {fold}: test size {len(test_idx)}, ledger positions {len(rows)}, placed {int(placed.sum())}, unplaced {int((~placed).sum()) + len(test_idx) - len(rows)}, mismatched placed positions {len(mism)} (with scored paired cells: {sum(int(p) in scored for p in mism)}), train masks differ at {int((train_script != train_true).sum())} rows ({time.time()-t0:.0f}s)", flush=True)
    print(f"{variant}: covered {len(taken)} of {len(complete)}")
d = np.array([-0.0512, -0.0365, -0.0824, -0.0790, -0.0250]) - np.array([-0.0489, 0.0617, 0.0497, 0.0371, -0.0075])
