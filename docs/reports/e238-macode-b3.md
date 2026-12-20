<!-- Single read of E238 Front 1, MaCoDE Block 3 (ticket imputation-protocol/120), run 2026-12-20 01:50 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e238_read.py macode 3` on the reader as committed in 5ef8ed3 (snapshot at 69c435b); copied verbatim. -->

# E238 · B2 against MaCoDE, Block 3 (ticket 120; B2 not retrained; a replication on folds already read, not a held-out test)

Gap = (B2 − rival) / rival of paired fold means (negative: B2 ahead); better / none / worse = variants whose Nadeau–Bengio 95% interval (15 fold pairs, test/train 1/4) says better / none / worse for B2.

## 1. Coverage (stage: MaCoDE Blocks 2 and 3)

- **Block 2:** B2 runs (`e236-b2-b2`) 48 / 48, missing: none. MaCoDE items 48 / 48, not finished: none.
  - mean/mode check (CSV against the B2 run's own, every mean/mode metric, rel tol 1e-6), protocol flags (`fold_preprocessing_fold` = 1) and a finite MaCoDE impute_score on every fold: every item not excluded passes.
- **Block 3:** B2 runs (`e237-b3-b2`) 24 / 24, missing: none. MaCoDE items 24 / 24, not finished: none.
  - mean/mode check (CSV against the B2 run's own, every mean/mode metric, rel tol 1e-6), protocol flags (`fold_preprocessing_fold` = 1) and a finite MaCoDE impute_score on every fold: every item not excluded passes.
- Populations read (B2's, the rival on the same cells): induced.
- MaCoDE: fewer than 15 fold pairs on impute_score: none.
- MaCoDE dist_score (from its fills; B2's from its ledgers): **missing** on no variant; on fewer fold pairs: none.

## 2. Call (impute_score)

- **B2 against MaCoDE: B2 AHEAD**, better / none / worse 8 / 0 / 0 of 8 paired (8 in the block); marf_60nan: 4 / 0 / 0, probit_60nan: 4 / 0 / 0
- Rule (E236's tally): B2 ahead if better on at least half the 8 variants and worse on at most one; behind if worse > better; no call otherwise. Pooled over MAR and MNAR, each family's tally beside.

## 3. Beside, descriptive (no gate): median gap · better / none / worse

| B2 against | measure | variants | all | marf_60nan | probit_60nan |
|---|---|---|---|---|---|
| MaCoDE | impute_score | 8 | -16.5% · 8 / 0 / 0 | -17.1% · 4 / 0 / 0 | -14.0% · 4 / 0 / 0 |
| MaCoDE | MAE (z) | 8 | -14.3% · 7 / 0 / 1 | -14.3% · 3 / 0 / 1 | -16.2% · 4 / 0 / 0 |
| MaCoDE | dist_score | 8 | -9.9% · 5 / 2 / 1 | -3.7% · 1 / 2 / 1 | -19.2% · 4 / 0 / 0 |

## 4. Per table: mean relative gap over its variants

MaCoDE:

| table | impute_score | MAE (z) | dist_score |
|---|---|---|---|
| pendigits | -28.0% | -25.3% | -25.8% |
| letter | -8.4% | -2.1% | +0.7% |
| vehicle | -19.2% | -23.0% | -20.8% |
| biodeg | -10.2% | -8.5% | -4.4% |

## 5. Per variant: paired means on impute_score, gap (Nadeau–Bengio call)

MaCoDE:

| variant | B2 | MaCoDE | impute_score | MAE (z) | dist_score |
|---|---|---|---|---|---|
| pendigits_marf_60nan | 0.3851 | 0.5530 | -30.4% (better) | -26.2% (better) | -23.7% (better) |
| pendigits_probit_60nan | 0.5228 | 0.7035 | -25.7% (better) | -24.3% (better) | -27.8% (better) |
| letter_marf_60nan | 0.5157 | 0.5573 | -7.5% (better) | +1.4% (worse) | +5.5% (worse) |
| letter_probit_60nan | 0.6927 | 0.7645 | -9.4% (better) | -5.7% (better) | -4.0% (better) |
| vehicle_marf_60nan | 0.4966 | 0.6193 | -19.8% (better) | -19.9% (better) | -9.3% (none) |
| vehicle_probit_60nan | 0.6364 | 0.7815 | -18.6% (better) | -26.1% (better) | -32.4% (better) |
| biodeg_marf_60nan | 0.6861 | 0.8015 | -14.4% (better) | -8.8% (better) | +1.9% (none) |
| biodeg_probit_60nan | 0.9113 | 0.9696 | -6.0% (better) | -8.2% (better) | -10.6% (better) |
