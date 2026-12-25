"""Independent fold mapping (StratifiedKFold as build_folds does) vs the script's test_rows; reproduce pilot-chain
with its own seed; rerun the chain with other residual-draw streams. Reads only; run with python -B."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

REPO = Path(sys.argv[1]); ROOT = REPO / "results" / "explore-pilots-2026-12-22"
VARIANTS = sys.argv[2].split(","); SEEDS = [int(s) for s in sys.argv[3].split(",")]
sys.path.insert(0, str(REPO / "docs" / "reviews" / "2026-12-22-null-mask-scripts" / "pilot"))
import ruler_on_pilot_cells as R  # noqa
from nsc_odds_analogue import chain  # noqa

def nbfmt(d):
    d = np.asarray(d); m = d.mean(); h = tdist.ppf(0.975, len(d) - 1) * np.sqrt((1 / len(d) + 0.25) * d.var(ddof=1))
    return f"{np.expm1(m):+.1%} [{np.expm1(m-h):+.1%}, {np.expm1(m+h):+.1%}]"

results = {}
for variant in VARIANTS:
    base = variant.split("_", 1)[0]
    drv = json.loads((ROOT / "data" / base / f"{variant}.nsc.json").read_text(encoding="utf-8"))["drivers"]
    complete_frame = pd.read_csv(ROOT / "data" / base / f"{base}_00nan.csv")
    variant_frame = pd.read_csv(ROOT / "data" / base / f"{variant}.csv")
    features = [c for c in complete_frame.columns if c != "class"]
    complete = complete_frame[features].to_numpy(float)
    gaps = variant_frame[features].isna().to_numpy()
    labels = LabelEncoder().fit_transform(variant_frame["class"])
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=21).split(variant_frame, labels))
    def run_of(exp):
        return next((ROOT / "runs" / exp / f"{variant}_s21" / "results" / variant).iterdir())
    b2 = R.ledgers(run_of("pilot-b2")); ch = R.ledgers(run_of("pilot-chain")); nl = R.ledgers(run_of("pilot-null"))
    taken = set()
    for fold in sorted(b2):
        t0 = time.time()
        ledger = b2[fold]
        test_idx = folds[fold - 1][1]
        # independent mapping check on every numerical/categorical cell of the b2 ledger
        cells = ledger[ledger["column"].isin(features)]
        at_row = test_idx[cells["row"].to_numpy()]
        at_col = np.array([features.index(c) for c in cells["column"]])
        truth = cells["actual_original_units"].astype(float).to_numpy()
        ok_truth = np.isclose(complete[at_row, at_col], truth, rtol=1e-6, atol=1e-9)
        ind = (cells["population"] == "induced").to_numpy()
        gap_ok = gaps[at_row[ind], at_col[ind]].all()
        # every gap of the test rows is an induced cell?
        n_gap_test = int(gaps[test_idx].sum()); n_ind = int(ind.sum())
        print(f"{variant} fold {fold}: StratifiedKFold mapping: {int((~ok_truth).sum())} of {len(cells)} ledger truths differ from the complete table; induced cells all gaps: {gap_ok}; gaps in test rows {n_gap_test} vs induced cells {n_ind}; ledger max row {int(ledger['row'].max())} test size {len(test_idx)}")
        rows = R.test_rows(ledger, complete, gaps, features, taken)
        taken |= set(rows[rows >= 0].tolist())
        placed = rows >= 0
        agree = (rows[placed] == test_idx[: len(rows)][placed]).sum()
        print(f"   script test_rows: placed {int(placed.sum())} of {len(rows)}; equal to StratifiedKFold index at {int(agree)} of them; unplaced (left in HGB train) {int(len(test_idx) - placed.sum())}")
        mism = np.flatnonzero(placed & (rows != test_idx[: len(rows)]))
        scored_pos = set(ledger.loc[(ledger["population"] == "induced") & (ledger["kind"] == "numerical"), "row"])
        print(f"   mismatched positions: {len(mism)}; of them with scored numerical gaps: {sum(int(p) in scored_pos for p in mism)}")
        train_script = np.ones(len(complete), bool); train_script[rows[rows >= 0]] = False
        train_true = np.ones(len(complete), bool); train_true[test_idx] = False
        induced = ch[fold]
        induced = induced[induced["column"].isin(list(drv))].copy()
        pos = induced["row"].to_numpy(); col = np.array([features.index(c) for c in induced["column"]])
        b2i = ledger[(ledger["population"] == "induced") & (ledger["kind"] == "numerical") & ledger["column"].isin(list(drv))]
        assert (b2i["row"].to_numpy() == pos).all() and (b2i["column"].to_numpy() == induced["column"].to_numpy()).all()
        truth_o = b2i["actual_original_units"].astype(float).to_numpy()
        scaled = induced["actual"].astype(float).to_numpy(); led_imp = induced["imputed"].astype(float).to_numpy()
        nli = nl[fold]; nli = nli[(nli["population"] == "induced_column_wise") & (nli["kind"] == "numerical") & nli["column"].isin(list(drv))]
        assert (nli["row"].to_numpy() == pos).all() and (nli["column"].to_numpy() == induced["column"].to_numpy()).all()
        null_imp = nli["imputed"].astype(float).to_numpy()
        def to_unit(answer):
            out = np.empty(len(induced))
            for c in induced["column"].unique():
                m = (induced["column"] == c).to_numpy()
                s, i = np.polyfit(truth_o[m], scaled[m], 1)
                out[m] = s * answer[features.index(c)][test_idx[pos[m]]] + i
            return out
        rm = lambda x: float(np.sqrt(np.mean((x - scaled) ** 2)))
        rec = {"null": rm(null_imp), "ledger": rm(led_imp)}
        for label, seed, train in [("repro(script train, seed 21)", 21, train_script)] + [(f"seed {s} true-train", s, train_true) for s in SEEDS]:
            ans = to_unit(chain(complete, gaps, train, np.random.default_rng([seed, fold])))
            rec[label] = rm(ans)
            if label.startswith("repro"):
                print(f"   repro of pilot-chain ledger: max |imputed - ledger| = {np.abs(ans - led_imp).max():.3e}; rmse {rm(ans):.4f} vs ledger {rm(led_imp):.4f}")
        results[(variant, fold)] = rec
        print(f"   {rec}  ({time.time()-t0:.0f}s)", flush=True)

print()
labels_ = [k for k in results[(VARIANTS[0], 1)] if k != "null"]
lrs = {}
for variant in VARIANTS:
    for lab in labels_:
        d = np.array([np.log(results[(variant, f)][lab] / results[(variant, f)]["null"]) for f in range(1, 6)])
        lrs[(variant, lab)] = d
        print(f"{variant} chain[{lab}] vs null: {nbfmt(d)}  " + " ".join(f"{x:+.4f}" for x in d))
if len(VARIANTS) == 2:
    for lab in labels_:
        print(f"NET of twin chain[{lab}] vs null: {nbfmt(lrs[(VARIANTS[0], lab)] - lrs[(VARIANTS[1], lab)])}")
