<!-- Single read of E238 Front 1, ReMasker Block 3 (ticket imputation-protocol/120), run 2026-12-20 01:52 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e238_read.py remasker 3` on the reader as committed in 5ef8ed3 (snapshot at 69c435b); copied verbatim. -->

# E238 · B2 against ReMasker, Block 3 (ticket 120; B2 not retrained; a replication on folds already read, not a held-out test)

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

- **B2 against ReMasker: B2 AHEAD**, better / none / worse 8 / 0 / 0 of 8 paired (8 in the block); marf_60nan: 4 / 0 / 0, probit_60nan: 4 / 0 / 0
- Rule (E236's tally): B2 ahead if better on at least half the 8 variants and worse on at most one; behind if worse > better; no call otherwise. Pooled over MAR and MNAR, each family's tally beside.

## 3. Beside, descriptive (no gate): median gap · better / none / worse

| B2 against | measure | variants | all | marf_60nan | probit_60nan |
|---|---|---|---|---|---|
| ReMasker | impute_score | 8 | -9.3% · 8 / 0 / 0 | -26.7% · 4 / 0 / 0 | -7.3% · 4 / 0 / 0 |
| ReMasker | MAE (z) | 8 | -15.8% · 8 / 0 / 0 | -24.4% · 4 / 0 / 0 | -10.3% · 4 / 0 / 0 |
| ReMasker | dist_score | 8 | -27.8% · 8 / 0 / 0 | -37.2% · 4 / 0 / 0 | -17.2% · 4 / 0 / 0 |

## 4. Per table: mean relative gap over its variants

ReMasker:

| table | impute_score | MAE (z) | dist_score |
|---|---|---|---|
| pendigits | -12.4% | -11.9% | -20.8% |
| letter | -8.4% | -8.7% | -13.1% |
| vehicle | -21.2% | -22.4% | -32.2% |
| biodeg | -23.5% | -39.1% | -48.2% |

## 5. Per variant: paired means on impute_score, gap (Nadeau–Bengio call)

ReMasker:

| variant | B2 | ReMasker | impute_score | MAE (z) | dist_score |
|---|---|---|---|---|---|
| pendigits_marf_60nan | 0.3851 | 0.4756 | -19.0% (better) | -17.8% (better) | -32.8% (better) |
| pendigits_probit_60nan | 0.5228 | 0.5550 | -5.8% (better) | -5.9% (better) | -8.7% (better) |
| letter_marf_60nan | 0.5157 | 0.5757 | -10.4% (better) | -10.6% (better) | -14.4% (better) |
| letter_probit_60nan | 0.6927 | 0.7403 | -6.4% (better) | -6.9% (better) | -11.7% (better) |
| vehicle_marf_60nan | 0.4966 | 0.7559 | -34.3% (better) | -31.0% (better) | -41.7% (better) |
| vehicle_probit_60nan | 0.6364 | 0.6932 | -8.2% (better) | -13.8% (better) | -22.7% (better) |
| biodeg_marf_60nan | 0.6861 | 1.1195 | -38.7% (better) | -55.6% (better) | -62.5% (better) |
| biodeg_probit_60nan | 0.9113 | 0.9927 | -8.2% (better) | -22.6% (better) | -34.0% (better) |
