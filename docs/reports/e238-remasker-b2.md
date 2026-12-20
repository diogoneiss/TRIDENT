<!-- Single read of E238 Front 1, ReMasker Block 2 (ticket imputation-protocol/120), run 2026-12-20 01:51 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e238_read.py remasker 2` on the reader as committed in 5ef8ed3 (snapshot at 69c435b); copied verbatim. -->

# E238 · B2 against ReMasker, Block 2 (ticket 120; B2 not retrained; a replication on folds already read, not a held-out test)

Gap = (B2 − rival) / rival of paired fold means (negative: B2 ahead); better / none / worse = variants whose Nadeau–Bengio 95% interval (15 fold pairs, test/train 1/4) says better / none / worse for B2.

## 1. Coverage (stage: ReMasker Blocks 2 and 3)

- **Block 2:** B2 runs (`e236-b2-b2`) 48 / 48, missing: none. ReMasker items 48 / 48, not finished: none.
  - mean/mode check (CSV against the B2 run's own, every mean/mode metric, rel tol 1e-6), protocol flags (`fold_preprocessing_fold`, `remask_paper` = 1) and a finite ReMasker impute_score on every fold: every item not excluded passes.
- **Block 3:** B2 runs (`e237-b3-b2`) 24 / 24, missing: none. ReMasker items 24 / 24, not finished: none.
  - mean/mode check (CSV against the B2 run's own, every mean/mode metric, rel tol 1e-6), protocol flags (`fold_preprocessing_fold`, `remask_paper` = 1) and a finite ReMasker impute_score on every fold: every item not excluded passes.
- Populations read (B2's, the rival on the same cells): induced.
- ReMasker: fewer than 15 fold pairs on impute_score: none.
- ReMasker dist_score (from its fills; B2's from its ledgers): **missing** on no variant; on fewer fold pairs: none.

## 2. Call (impute_score)

- **B2 against ReMasker: B2 AHEAD**, better / none / worse 16 / 0 / 0 of 16 paired (16 in the block)
- Rule (E236's tally): B2 ahead if better on at least half the 16 variants and worse on at most one; behind if worse > better; no call otherwise.

## 3. Beside, descriptive (no gate): median gap · better / none / worse

| B2 against | measure | variants | all | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|---|---|---|
| ReMasker | impute_score | 16 | -7.0% · 16 / 0 / 0 | -10.7% · 4 / 0 / 0 | -5.9% · 4 / 0 / 0 | -4.1% · 4 / 0 / 0 | -8.4% · 4 / 0 / 0 |
| ReMasker | MAE (z) | 16 | -7.5% · 15 / 1 / 0 | -13.9% · 4 / 0 / 0 | -10.2% · 4 / 0 / 0 | -6.2% · 3 / 1 / 0 | -8.0% · 4 / 0 / 0 |
| ReMasker | dist_score | 16 | -5.1% · 7 / 7 / 2 | -17.1% · 3 / 1 / 0 | -8.7% · 2 / 2 / 0 | -5.6% · 2 / 2 / 0 | +25.1% · 0 / 2 / 2 |

## 4. Per table: mean relative gap over its variants

ReMasker:

| table | impute_score | MAE (z) | dist_score |
|---|---|---|---|
| pendigits | -5.4% | -4.2% | +13.5% |
| letter | -3.4% | -3.7% | +4.1% |
| vehicle | -9.8% | -14.5% | -7.1% |
| biodeg | -18.7% | -29.9% | -32.8% |

## 5. Per variant: paired means on impute_score, gap (Nadeau–Bengio call)

ReMasker:

| variant | B2 | ReMasker | impute_score | MAE (z) | dist_score |
|---|---|---|---|---|---|
| pendigits_20nan | 0.3207 | 0.3322 | -3.5% (better) | -1.8% (better) | +1.2% (none) |
| pendigits_40nan | 0.4138 | 0.4249 | -2.6% (better) | -2.4% (better) | +1.5% (none) |
| pendigits_60nan | 0.5703 | 0.5995 | -4.9% (better) | -5.0% (better) | -5.5% (better) |
| pendigits_80nan | 0.8164 | 0.9151 | -10.8% (better) | -7.7% (better) | +56.5% (worse) |
| letter_20nan | 0.4495 | 0.4590 | -2.1% (better) | -2.3% (better) | -3.1% (better) |
| letter_40nan | 0.5530 | 0.5698 | -2.9% (better) | -3.5% (better) | -2.2% (none) |
| letter_60nan | 0.7107 | 0.7302 | -2.7% (better) | -3.0% (better) | -4.7% (none) |
| letter_80nan | 0.8849 | 0.9427 | -6.1% (better) | -6.0% (better) | +26.6% (worse) |
| vehicle_20nan | 0.4353 | 0.5307 | -18.0% (better) | -25.5% (better) | -31.1% (better) |
| vehicle_40nan | 0.5473 | 0.6009 | -8.9% (better) | -16.9% (better) | -15.2% (better) |
| vehicle_60nan | 0.6867 | 0.7108 | -3.4% (better) | -7.4% (none) | -5.7% (none) |
| vehicle_80nan | 0.8038 | 0.8824 | -8.9% (better) | -8.3% (better) | +23.6% (none) |
| biodeg_20nan | 0.6019 | 0.8902 | -32.4% (better) | -50.5% (better) | -53.1% (better) |
| biodeg_40nan | 0.6824 | 0.8705 | -21.6% (better) | -35.0% (better) | -39.1% (better) |
| biodeg_60nan | 0.7832 | 0.9008 | -13.1% (better) | -21.7% (better) | -26.0% (better) |
| biodeg_80nan | 0.9454 | 1.0263 | -7.9% (better) | -12.3% (better) | -13.2% (none) |
