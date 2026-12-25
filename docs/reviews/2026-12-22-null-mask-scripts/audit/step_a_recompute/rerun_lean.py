"""StratifiedKFold mapping check on all folds of both variants (cheap), then the chain with another residual-draw
stream (seed 22) on folds 2-5 of the mechanism variant; fold 1 was already run (out_rerun.txt). python -B."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
REPO = Path(sys.argv[1]); ROOT = REPO / "results" / "explore-pilots-2026-12-22"
sys.path.insert(0, str(REPO / "docs" / "reviews" / "2026-12-22-null-mask-scripts"))
from nsc_odds_analogue import chain  # noqa
ALT = 22
def nbfmt(d):
    d = np.asarray(d); m = d.mean(); q = tdist.ppf(0.975, len(d) - 1); h = q * np.sqrt((1 / len(d) + 0.25) * d.var(ddof=1)); hp = q * np.sqrt(d.var(ddof=1) / len(d))
    return f"{np.expm1(m):+.1%} [{np.expm1(m-h):+.1%}, {np.expm1(m+h):+.1%}] | plain [{np.expm1(m-hp):+.1%}, {np.expm1(m+hp):+.1%}]"
def read(exp, variant, fold):
    run = next((ROOT / "runs" / exp / f"{variant}_s21" / "results" / variant).iterdir())
    return pd.read_csv(run / "imputation" / f"imputation_fold_{fold}_cells.csv")
rec = {1: {"null": 2.0776127292899034, "ledger": 1.9740020257506974, "alt": 1.9935518808071975}}
for variant in ("elec5kp_nsc2p0_s21_60nan", "elec5kp_nsc0p0_s21_60nan"):
    base = variant.split("_", 1)[0]
    drv = json.loads((ROOT / "data" / base / f"{variant}.nsc.json").read_text(encoding="utf-8"))["drivers"]
    complete_frame = pd.read_csv(ROOT / "data" / base / f"{base}_00nan.csv"); variant_frame = pd.read_csv(ROOT / "data" / base / f"{variant}.csv")
    features = [c for c in complete_frame.columns if c != "class"]
    complete = complete_frame[features].to_numpy(float); gaps = variant_frame[features].isna().to_numpy()
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=21).split(variant_frame, LabelEncoder().fit_transform(variant_frame["class"])))
    for fold in range(1, 6):
        test_idx = folds[fold - 1][1]
        for exp in ("pilot-b2", "pilot-null"):
            led = read(exp, variant, fold); led = led[led["column"].isin(features)]
            r = test_idx[led["row"].to_numpy()]; c = np.array([features.index(x) for x in led["column"]])
            bad = int((~np.isclose(complete[r, c], led["actual_original_units"].astype(float), rtol=1e-6, atol=1e-9)).sum())
            ind = led["population"].isin(["induced", "induced_column_wise"]).to_numpy()
            print(f"{variant} fold {fold} {exp}: {bad} of {len(led)} truths differ under the StratifiedKFold mapping; induced cells that are not gaps: {int((~gaps[r[ind], c[ind]]).sum())}; gaps in test rows {int(gaps[test_idx].sum())}, induced cells {int((led['population']=='induced').sum())}", flush=True)
        if variant.startswith("elec5kp_nsc2p0") and fold > 1:
            t0 = time.time()
            b2 = read("pilot-b2", variant, fold); b2 = b2[(b2["population"] == "induced") & (b2["kind"] == "numerical") & b2["column"].isin(list(drv))]
            ch = read("pilot-chain", variant, fold); ch = ch[ch["column"].isin(list(drv))]
            nl = read("pilot-null", variant, fold); nl = nl[(nl["population"] == "induced_column_wise") & (nl["kind"] == "numerical") & nl["column"].isin(list(drv))]
            for other in (ch, nl):
                assert (other["row"].to_numpy() == b2["row"].to_numpy()).all() and (other["column"].to_numpy() == b2["column"].to_numpy()).all()
            scaled = b2["actual"].to_numpy(float); truth = b2["actual_original_units"].to_numpy(float); pos = b2["row"].to_numpy()
            train = np.ones(len(complete), bool); train[test_idx] = False
            ans = chain(complete, gaps, train, np.random.default_rng([ALT, fold]))
            out = np.empty(len(b2))
            for col in b2["column"].unique():
                m = (b2["column"] == col).to_numpy(); s, i = np.polyfit(truth[m], scaled[m], 1)
                out[m] = s * ans[features.index(col)][test_idx[pos[m]]] + i
            rm = lambda x: float(np.sqrt(np.mean((x - scaled) ** 2)))
            rec[fold] = {"null": rm(nl["imputed"].to_numpy(float)), "ledger": rm(ch["imputed"].to_numpy(float)), "alt": rm(out)}
            print(f"   fold {fold}: {rec[fold]} ({time.time()-t0:.0f}s)", flush=True)
for lab in ("ledger", "alt"):
    d = np.array([np.log(rec[f][lab] / rec[f]["null"]) for f in range(1, 6)])
    print(f"mechanism variant, chain[{lab}] vs null: {nbfmt(d)}   " + " ".join(f"{x:+.4f}" for x in d))
