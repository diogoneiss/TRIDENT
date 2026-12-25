"""Part 1: fold membership, independent derivation vs the script's recovery. Read-only."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

REPO = Path("<repo>")
ROOT = REPO / "results" / "explore-pilots-2026-12-22"
sys.path.insert(0, str(REPO / "docs/reviews/2026-12-22-null-mask-scripts/pilot"))
from ruler_on_pilot_cells import ledgers, test_rows  # noqa: E402

SEED = 21


def reference_folds(variant_frame: pd.DataFrame):
    labels = LabelEncoder().fit_transform(variant_frame["class"])
    counts = Counter(labels)
    assert min(counts.values()) >= 5 and len(counts) >= 2
    out = []
    for trval, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(variant_frame, labels):
        ratio = max(0.01, min(0.5, 0.1 / (1 - 1 / 5)))
        tr_local, val_local = next(StratifiedShuffleSplit(n_splits=1, test_size=ratio, random_state=SEED).split(variant_frame.iloc[trval], labels[trval]))
        out.append((trval[tr_local], trval[val_local], test))
    return out


def main(variant: str) -> None:
    base = variant.split("_", 1)[0]
    complete_frame = pd.read_csv(ROOT / "data" / base / f"{base}_00nan.csv")
    variant_frame = pd.read_csv(ROOT / "data" / base / f"{variant}.csv")
    assert (complete_frame["class"] == variant_frame["class"]).all()
    features = [c for c in complete_frame.columns if c != "class"]
    complete = complete_frame[features].to_numpy(float)
    gaps = variant_frame[features].isna().to_numpy()
    print(f"\n===== {variant}: n={len(complete)} features={features}")
    print("duplicate complete rows (feature values identical):", int(pd.DataFrame(complete).duplicated(keep=False).sum()))
    ref = reference_folds(variant_frame)
    print("reference sizes train/val/test:", [(len(a), len(b), len(c)) for a, b, c in ref])
    run = next((ROOT / "runs" / "pilot-b2" / f"{variant}_s{SEED}" / "results" / variant).iterdir())
    taken: set[int] = set()
    all_script_rows = []
    for fold, ledger in ledgers(run).items():
        tr, val, test = ref[fold - 1]
        assert (np.diff(test) > 0).all()
        # direct check of the reference: every induced and masked cell's truth equals the complete table at test[row]
        known = ledger[ledger["population"].isin(["induced", "masked"])]
        r = test[known["row"].to_numpy()]
        c = np.array([features.index(x) for x in known["column"]])
        truth = known["actual_original_units"].astype(float).to_numpy()
        ok = np.isclose(complete[r, c], truth, rtol=1e-9, atol=1e-12)
        ind = (known["population"] == "induced").to_numpy()
        gap_ok = gaps[r, c] == ind
        print(f"fold {fold}: ledger max row {ledger['row'].max()} (test size {len(test)}); populations {dict(Counter(ledger['population']))}")
        print(f"   reference split: truths equal on {int(ok.sum())}/{len(ok)} cells; gap state consistent on {int(gap_ok.sum())}/{len(gap_ok)}")
        # is every gap of the reference test rows in the ledger as induced? (cells scored = all real gaps)
        n_gaps_test = int(gaps[test].sum())
        print(f"   gaps in reference test rows: {n_gaps_test}; induced cells in ledger: {int(ind.sum())}")

        rows = test_rows(ledger, complete, gaps, features, taken)
        prev_taken = set(taken)
        taken |= set(rows[rows >= 0].tolist())
        size = len(rows)
        unplaced = int((rows < 0).sum())
        beyond = len(test) - size
        refp = test[:size]
        differ = np.flatnonzero((rows >= 0) & (rows != refp))
        placed = rows[rows >= 0]
        dup_in_fold = len(placed) - len(set(placed.tolist()))
        overlap_prev = len(set(placed.tolist()) & prev_taken)
        script_test = set(placed.tolist())
        true_test = set(test.tolist())
        left_in_train = sorted(true_test - script_test)
        wrongly_removed = sorted(script_test - true_test)
        print(f"   script: size {size}, placed {size - unplaced}, unplaced(-1) {unplaced}, positions beyond ledger max {beyond}")
        print(f"   positions where script row != reference row (placed only): {len(differ)}")
        print(f"   duplicates within fold {dup_in_fold}; overlap with earlier folds {overlap_prev}")
        print(f"   true test rows left in the ruler's training mask: {len(left_in_train)}; rows removed from training though not in test: {len(wrongly_removed)}")
        # characterise left-in-train rows: how many gaps do they have?
        if left_in_train:
            g = gaps[left_in_train].sum(axis=1)
            print(f"      left-in-train rows: gap counts {dict(Counter(g.tolist()))}; observed cells that become training targets: {int((~gaps[left_in_train]).sum())}")
        if wrongly_removed:
            which_fold = [next((k + 1 for k, (_, _, t) in enumerate(ref) if i in set(t.tolist())), None) for i in wrongly_removed]
            print(f"      wrongly removed rows {wrongly_removed} belong to reference test folds {which_fold}")
        for p in differ:
            a, b = int(rows[p]), int(refp[p])
            cells = ledger[(ledger["row"] == p)]
            cols = [features.index(x) for x in cells["column"]]
            truths_same = np.array_equal(complete[a, cols], complete[b, cols])
            gaps_same = np.array_equal(gaps[a], gaps[b])
            row_same = np.array_equal(complete[a], complete[b])
            obs_same = np.array_equal(np.where(gaps[a], np.nan, complete[a]), np.where(gaps[b], np.nan, complete[b]), equal_nan=True)
            print(f"      position {p}: script row {a}, reference row {b}; ledger cells {len(cells)} "
                  f"(induced {int((cells['population'] == 'induced').sum())}); scored/hidden truths same {truths_same}; gap pattern same {gaps_same}; "
                  f"whole complete row same {row_same}; visible (variant) row same {obs_same}")
        all_script_rows.append(rows)
        np.save(Path(__file__).parent / f"rows_{variant}_fold{fold}.npy", rows)
    print(f"covered {len(taken)} of {len(complete)}")


if __name__ == "__main__":
    for v in sys.argv[1:]:
        main(v)
