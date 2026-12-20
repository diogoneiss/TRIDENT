<!-- Single read of E238 Front 1, MaCoDE Block 2 (ticket imputation-protocol/120), run 2026-12-20 01:50 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e238_read.py macode 2` on the reader as committed in 5ef8ed3 (snapshot at 69c435b); copied verbatim. -->

# E238 · B2 against MaCoDE, Block 2 (ticket 120; B2 not retrained; a replication on folds already read, not a held-out test)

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

- **B2 against MaCoDE: B2 AHEAD**, better / none / worse 15 / 0 / 1 of 16 paired (16 in the block)
- Rule (E236's tally): B2 ahead if better on at least half the 16 variants and worse on at most one; behind if worse > better; no call otherwise.

## 3. Beside, descriptive (no gate): median gap · better / none / worse

| B2 against | measure | variants | all | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|---|---|---|
| MaCoDE | impute_score | 16 | -14.6% · 15 / 0 / 1 | -19.4% · 3 / 0 / 1 | -16.8% · 4 / 0 / 0 | -13.7% · 4 / 0 / 0 | -12.1% · 4 / 0 / 0 |
| MaCoDE | MAE (z) | 16 | -12.0% · 11 / 3 / 2 | -13.4% · 3 / 0 / 1 | -15.4% · 2 / 1 / 1 | -13.2% · 3 / 1 / 0 | -10.2% · 3 / 1 / 0 |
| MaCoDE | dist_score | 16 | -0.8% · 3 / 8 / 5 | -2.3% · 0 / 3 / 1 | -4.3% · 2 / 1 / 1 | -0.6% · 0 / 3 / 1 | +19.5% · 1 / 1 / 2 |

## 4. Per table: mean relative gap over its variants

MaCoDE:

| table | impute_score | MAE (z) | dist_score |
|---|---|---|---|
| pendigits | -22.8% | -18.2% | +7.4% |
| letter | -4.9% | +3.2% | +20.3% |
| vehicle | -18.6% | -20.7% | -14.9% |
| biodeg | -12.3% | -7.5% | +2.3% |

## 5. Per variant: paired means on impute_score, gap (Nadeau–Bengio call)

MaCoDE:

| variant | B2 | MaCoDE | impute_score | MAE (z) | dist_score |
|---|---|---|---|---|---|
| pendigits_20nan | 0.3207 | 0.4233 | -24.3% (better) | -15.7% (better) | -1.9% (none) |
| pendigits_40nan | 0.4138 | 0.5639 | -26.6% (better) | -21.9% (better) | -9.0% (better) |
| pendigits_60nan | 0.5703 | 0.7509 | -24.1% (better) | -22.4% (better) | -2.7% (none) |
| pendigits_80nan | 0.8164 | 0.9733 | -16.1% (better) | -12.9% (better) | +43.2% (worse) |
| letter_20nan | 0.4495 | 0.4363 | +3.0% (worse) | +19.5% (worse) | +26.8% (worse) |
| letter_40nan | 0.5530 | 0.5820 | -5.0% (better) | +5.0% (worse) | +14.6% (worse) |
| letter_60nan | 0.7107 | 0.7782 | -8.7% (better) | -4.2% (better) | +11.2% (worse) |
| letter_80nan | 0.8849 | 0.9721 | -9.0% (better) | -7.6% (better) | +28.8% (worse) |
| vehicle_20nan | 0.4353 | 0.5833 | -25.4% (better) | -22.9% (better) | -13.8% (none) |
| vehicle_40nan | 0.5473 | 0.6762 | -19.1% (better) | -21.9% (better) | -10.5% (better) |
| vehicle_60nan | 0.6867 | 0.8048 | -14.7% (better) | -19.1% (better) | -10.8% (none) |
| vehicle_80nan | 0.8038 | 0.9487 | -15.3% (better) | -18.9% (better) | -24.7% (better) |
| biodeg_20nan | 0.6019 | 0.7035 | -14.4% (better) | -11.1% (better) | -2.7% (none) |
| biodeg_40nan | 0.6824 | 0.7986 | -14.5% (better) | -8.9% (none) | +0.3% (none) |
| biodeg_60nan | 0.7832 | 0.8978 | -12.8% (better) | -7.2% (none) | +1.5% (none) |
| biodeg_80nan | 0.9454 | 1.0216 | -7.5% (better) | -2.6% (none) | +10.2% (none) |
