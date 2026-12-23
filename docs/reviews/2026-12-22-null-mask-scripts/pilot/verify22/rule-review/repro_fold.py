"""Reproduce one fold of the pilot-chain5 ledger from the chain() the ruler script imports, streams 0-4, and
measure how much another set of 5 streams (5-9) moves the fold's deciding ratio. Writes nothing in the repo."""
import glob
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

REPO, ROOT, VARIANT, SEED, FOLD = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, f"{REPO}/docs/reviews/2026-12-22-null-mask-scripts")
from nsc_odds_analogue import chain  # noqa: E402

MECH = ["date", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
complete_frame = pd.read_csv(f"{ROOT}/data/elec5kp/elec5kp_00nan.csv")
variant_frame = pd.read_csv(f"{ROOT}/data/elec5kp/{VARIANT}.csv")
features = [c for c in complete_frame.columns if c != "class"]
complete = complete_frame[features].to_numpy(float)
gaps = variant_frame[features].isna().to_numpy()
enc = LabelEncoder().fit_transform(complete_frame["class"].to_numpy())
rest, test = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(len(enc)), enc))[FOLD - 1]
keep, _ = next(StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED).split(np.zeros(len(rest)), enc[rest]))
train = np.zeros(len(complete), bool)
train[rest[keep]] = True
print("training rows", int(train.sum()), "test rows", len(test), flush=True)


def led(exp, pop):
    p = glob.glob(f"{ROOT}/runs/{exp}/{VARIANT}_s{SEED}/results/{VARIANT}/*/imputation/imputation_fold_{FOLD}_cells.csv")[0]
    f = pd.read_csv(p, dtype=str, keep_default_na=False)
    f = f[(f["population"] == pop) & (f["kind"] == "numerical")]
    return f


b2 = led("pilot-b2", "induced")
c5 = led("pilot-chain5", "induced")
nul = led("pilot-null", "induced_column_wise")
assert (b2["row"].to_numpy() == c5["row"].to_numpy()).all() and (b2["column"].to_numpy() == c5["column"].to_numpy()).all()
nul = nul.set_index(["row", "column"]).loc[list(zip(b2["row"], b2["column"]))]
pos, col = b2["row"].astype(int).to_numpy(), b2["column"].to_numpy()
at_row, at_col = test[pos], np.array([features.index(c) for c in col])
truth = b2["actual_original_units"].astype(float).to_numpy()
scaled = b2["actual"].astype(float).to_numpy()
assert np.allclose(complete[at_row, at_col], truth, rtol=1e-9, atol=1e-12)
ledger_c5 = c5["imputed"].astype(float).to_numpy()
null_fill = nul["imputed"].astype(float).to_numpy()
mech = np.isin(col, MECH)

streams = {}
for s in range(10):
    one = chain(complete, gaps, train, np.random.default_rng([SEED, FOLD, s]))
    streams[s] = np.vstack([one[j] for j in range(len(features))]).T  # rows x features
    print("stream", s, "done", flush=True)


def to_scaled(answer):
    out = np.empty(len(col))
    for c in np.unique(col):
        sel = col == c
        slope, intercept = np.polyfit(truth[sel], scaled[sel], 1)
        out[sel] = slope * answer[at_row[sel], features.index(c)] + intercept
    return out


def rmse(fill):
    return float(np.sqrt(np.mean((fill[mech] - scaled[mech]) ** 2)))


mine = to_scaled(sum(streams[s] for s in range(5)) / 5)
print("max |my streams 0-4 mean - chain5 ledger| over all numerical cells:", float(np.abs(mine - ledger_c5).max()), "| allclose 1e-6:", bool(np.allclose(mine, ledger_c5, atol=1e-6)))
r_null = rmse(null_fill)
print(f"null arm RMSE (mechanism columns) {r_null:.4f}; chain5 ledger {rmse(ledger_c5):.4f} -> {rmse(ledger_c5) / r_null - 1:+.2%}")
print("single streams vs null:", [f"{rmse(to_scaled(streams[s])) / r_null - 1:+.2%}" for s in range(10)])
print(f"streams 0-4 mean: {rmse(mine) / r_null - 1:+.2%} | streams 5-9 mean: {rmse(to_scaled(sum(streams[s] for s in range(5, 10)) / 5)) / r_null - 1:+.2%} | all 10: {rmse(to_scaled(sum(streams.values()) / 10)) / r_null - 1:+.2%}")
