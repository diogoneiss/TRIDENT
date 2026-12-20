<!-- Single read of E238 Front 1, not-MIWAE Block 3 (ticket imputation-protocol/120), run 2026-12-19 13:59 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e238_read.py notmiwae` on the reader as committed in 5ef8ed3 (snapshot at 5ef8ed3); copied verbatim. -->

# E238 · B2 against not-MIWAE, Block 3 (ticket 120; B2 not retrained; a replication on folds already read, not a held-out test)

Gap = (B2 − rival) / rival of paired fold means (negative: B2 ahead); better / none / worse = variants whose Nadeau–Bengio 95% interval (15 fold pairs, test/train 1/4) says better / none / worse for B2.

## 1. Coverage (stage: not-MIWAE Block 3)

- **Block 3:** B2 runs (`e237-b3-b2`) 12 / 12, missing: none. not-MIWAE (mean fill) items 12 / 12, not finished: none.
  - mean/mode check (CSV against the B2 run's own, every mean/mode metric, rel tol 1e-6), protocol flags (`fold_preprocessing_fold` = 1) and a finite not-MIWAE (mean fill) impute_score on every fold: every item not excluded passes.
- Populations read (B2's, the rival on the same cells): induced.
- not-MIWAE (mean fill): fewer than 15 fold pairs on impute_score: none.
- not-MIWAE (mean fill) dist_score (from its fills; B2's from its ledgers): **missing** on no variant; on fewer fold pairs: none.
- not-MIWAE (draws fill): fewer than 15 fold pairs on impute_score: none.
- not-MIWAE (draws fill) dist_score (from its fills; B2's from its ledgers): **missing** on no variant; on fewer fold pairs: none.

## 2. Call (impute_score)

- **B2 against not-MIWAE (mean fill): B2 AHEAD**, better / none / worse 2 / 1 / 1 of 4 paired (4 in the block); probit_60nan: 2 / 1 / 1
- B2 against not-MIWAE (draws fill) (descriptive, no call): better / none / worse 1 / 2 / 1 of 4 paired (4 in the block).
- Rule (E236's tally): B2 ahead if better on at least half the 4 variants and worse on at most one; behind if worse > better; no call otherwise. The draws fill is descriptive.

## 3. Beside, descriptive (no gate): median gap · better / none / worse

| B2 against | measure | variants | all | probit_60nan |
|---|---|---|---|---|
| not-MIWAE (mean fill) | impute_score | 4 | -3.6% · 2 / 1 / 1 | -3.6% · 2 / 1 / 1 |
| not-MIWAE (mean fill) | MAE (z) | 4 | -4.1% · 1 / 2 / 1 | -4.1% · 1 / 2 / 1 |
| not-MIWAE (mean fill) | dist_score | 4 | -13.4% · 3 / 0 / 1 | -13.4% · 3 / 0 / 1 |
| not-MIWAE (draws fill) | impute_score | 4 | -3.0% · 1 / 2 / 1 | -3.0% · 1 / 2 / 1 |
| not-MIWAE (draws fill) | MAE (z) | 4 | -3.4% · 1 / 2 / 1 | -3.4% · 1 / 2 / 1 |
| not-MIWAE (draws fill) | dist_score | 4 | -12.0% · 2 / 1 / 1 | -12.0% · 2 / 1 / 1 |

## 4. Per table: mean relative gap over its variants

not-MIWAE (mean fill):

| table | impute_score | MAE (z) | dist_score |
|---|---|---|---|
| pendigits | +0.5% | +0.5% | -6.6% |
| letter | -7.8% | -8.7% | -20.2% |
| vehicle | +5.4% | +11.3% | +12.3% |
| biodeg | -8.2% | -12.8% | -28.0% |

not-MIWAE (draws fill):

| table | impute_score | MAE (z) | dist_score |
|---|---|---|---|
| pendigits | +1.0% | +1.3% | -5.5% |
| letter | -7.0% | -8.2% | -18.4% |
| vehicle | +4.8% | +10.1% | +14.4% |
| biodeg | -75.1% | -58.1% | -64.7% |

## 5. Per variant: paired means on impute_score, gap (Nadeau–Bengio call)

not-MIWAE (mean fill):

| variant | B2 | not-MIWAE (mean fill) | impute_score | MAE (z) | dist_score |
|---|---|---|---|---|---|
| pendigits_probit_60nan | 0.5228 | 0.5201 | +0.5% (none) | +0.5% (none) | -6.6% (better) |
| letter_probit_60nan | 0.6927 | 0.7514 | -7.8% (better) | -8.7% (better) | -20.2% (better) |
| vehicle_probit_60nan | 0.6364 | 0.6038 | +5.4% (worse) | +11.3% (worse) | +12.3% (worse) |
| biodeg_probit_60nan | 0.9113 | 0.9924 | -8.2% (better) | -12.8% (none) | -28.0% (better) |

not-MIWAE (draws fill):

| variant | B2 | not-MIWAE (draws fill) | impute_score | MAE (z) | dist_score |
|---|---|---|---|---|---|
| pendigits_probit_60nan | 0.5228 | 0.5178 | +1.0% (none) | +1.3% (none) | -5.5% (better) |
| letter_probit_60nan | 0.6927 | 0.7447 | -7.0% (better) | -8.2% (better) | -18.4% (better) |
| vehicle_probit_60nan | 0.6364 | 0.6074 | +4.8% (worse) | +10.1% (worse) | +14.4% (worse) |
| biodeg_probit_60nan | 0.9113 | 3.6652 | -75.1% (none) | -58.1% (none) | -64.7% (none) |
