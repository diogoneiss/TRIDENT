<!-- Single read of E238 Front 1, MaCoDE Block 1 (ticket imputation-protocol/120), run 2026-12-20 01:50 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e238_read.py macode 1` on the reader as committed in 5ef8ed3 (snapshot at 69c435b); copied verbatim. -->

# E238 · B2 against MaCoDE, Block 1 (ticket 120; B2 not retrained; a replication on folds already read, not a held-out test)

Gap = (B2 − rival) / rival of paired fold means (negative: B2 ahead); better / none / worse = variants whose Nadeau–Bengio 95% interval (15 fold pairs, test/train 1/4) says better / none / worse for B2.

## 1. Coverage (stage: MaCoDE Block 1)

- **Block 1:** B2 runs (`e237-b1-b2`) 144 / 144, missing: none. MaCoDE items 144 / 144, not finished: none.
  - mean/mode check (CSV against the B2 run's own, every mean/mode metric, rel tol 1e-6), protocol flags (`fold_preprocessing_fold` = 1) and a finite MaCoDE impute_score on every fold: every item not excluded passes.
- Populations read (B2's, the rival on the same cells): induced.
- MaCoDE: fewer than 15 fold pairs on impute_score: none.
- MaCoDE dist_score (from its fills; B2's from its ledgers): **missing** on no variant; on fewer fold pairs: none.

## 2. Call (impute_score)

- **B2 against MaCoDE: B2 AHEAD OF MACODE**
- impute_score: 12 tables, median of the per-table mean gaps -12.1%, two-sided Wilcoxon p = 0.000977 (a family of one), B2 ahead: True
- variants: better 39 / none 9 / worse 0 of 48 paired (48 in the block)
- Rule: B2 ahead if p < 0.05 with B2 ahead, behind if p < 0.05 the other way, no call otherwise.

## 3. Beside, descriptive (no gate): median gap · better / none / worse

| B2 against | measure | variants | all | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|---|---|---|
| MaCoDE | impute_score | 48 | -12.8% · 39 / 9 / 0 | -13.9% · 10 / 2 / 0 | -12.8% · 9 / 3 / 0 | -12.1% · 10 / 2 / 0 | -10.8% · 10 / 2 / 0 |
| MaCoDE | MAE (z) | 40 | -14.0% · 34 / 3 / 3 | -15.7% · 8 / 1 / 1 | -13.8% · 8 / 1 / 1 | -14.2% · 9 / 0 / 1 | -12.8% · 9 / 1 / 0 |
| MaCoDE | dist_score | 48 | +8.9% · 18 / 9 / 21 | +7.2% · 5 / 4 / 3 | +19.4% · 5 / 1 / 6 | +13.2% · 4 / 2 / 6 | +15.0% · 4 / 2 / 6 |

## 4. Per table: mean relative gap over its variants

MaCoDE:

| table | impute_score | MAE (z) | dist_score |
|---|---|---|---|
| climate-model-simulation-crashes | -12.4% | -9.7% | +68.9% |
| wall-robot-navigation | -7.1% | +12.1% | +31.1% |
| tic-tac-toe | -1.5% | — | +48.3% |
| mfeat-zernike | -39.8% | -42.5% | -44.1% |
| segment | -11.4% | -7.6% | +7.1% |
| cmc | -4.7% | -9.4% | -36.2% |
| steel-plates-fault | -18.6% | -21.8% | -13.2% |
| wdbc | -28.7% | -34.0% | -31.8% |
| texture | -38.7% | -33.9% | -33.2% |
| churn | -14.2% | -14.9% | +85.1% |
| diabetes | -11.9% | -10.6% | +35.4% |
| splice | +0.0% | — | +178.4% |

## 5. Per variant: paired means on impute_score, gap (Nadeau–Bengio call)

MaCoDE:

| variant | B2 | MaCoDE | impute_score | MAE (z) | dist_score |
|---|---|---|---|---|---|
| climate-model-simulation-crashes_20nan | 1.0112 | 1.1721 | -13.7% (better) | -11.3% (better) | +63.3% (worse) |
| climate-model-simulation-crashes_40nan | 1.0160 | 1.1646 | -12.8% (better) | -9.8% (better) | +73.8% (worse) |
| climate-model-simulation-crashes_60nan | 1.0138 | 1.1634 | -12.9% (better) | -9.9% (better) | +78.2% (worse) |
| climate-model-simulation-crashes_80nan | 1.0249 | 1.1424 | -10.3% (better) | -8.0% (better) | +60.3% (worse) |
| wall-robot-navigation_20nan | 0.5763 | 0.6080 | -5.2% (better) | +22.4% (worse) | +36.3% (worse) |
| wall-robot-navigation_40nan | 0.6286 | 0.6600 | -4.8% (better) | +20.7% (worse) | +36.5% (worse) |
| wall-robot-navigation_60nan | 0.7116 | 0.7678 | -7.3% (better) | +10.3% (worse) | +22.5% (worse) |
| wall-robot-navigation_80nan | 0.8820 | 0.9907 | -11.0% (better) | -4.9% (better) | +29.0% (worse) |
| tic-tac-toe_20nan | 0.7062 | 0.7210 | -2.1% (none) | — | +5.5% (none) |
| tic-tac-toe_40nan | 0.8795 | 0.8914 | -1.3% (none) | — | +20.9% (none) |
| tic-tac-toe_60nan | 0.9891 | 0.9923 | -0.3% (none) | — | +72.2% (worse) |
| tic-tac-toe_80nan | 1.0411 | 1.0635 | -2.1% (none) | — | +94.5% (worse) |
| mfeat-zernike_20nan | 0.2988 | 0.5973 | -50.0% (better) | -51.3% (better) | -49.0% (better) |
| mfeat-zernike_40nan | 0.4040 | 0.7349 | -45.0% (better) | -48.5% (better) | -50.5% (better) |
| mfeat-zernike_60nan | 0.5503 | 0.8874 | -38.0% (better) | -42.0% (better) | -44.4% (better) |
| mfeat-zernike_80nan | 0.7948 | 1.0759 | -26.1% (better) | -28.4% (better) | -32.5% (better) |
| segment_20nan | 0.5354 | 0.6151 | -13.0% (better) | -4.7% (none) | +8.9% (none) |
| segment_40nan | 0.5653 | 0.6368 | -11.2% (better) | +1.4% (none) | +29.8% (worse) |
| segment_60nan | 0.6824 | 0.7656 | -10.9% (better) | -11.9% (better) | +4.0% (none) |
| segment_80nan | 0.8303 | 0.9291 | -10.6% (better) | -15.0% (better) | -14.2% (none) |
| cmc_20nan | 0.8950 | 0.9476 | -5.6% (better) | -16.4% (better) | -36.3% (better) |
| cmc_40nan | 0.9280 | 0.9913 | -6.4% (none) | -11.5% (better) | -33.2% (better) |
| cmc_60nan | 0.9708 | 1.0340 | -6.1% (better) | -8.2% (better) | -46.7% (better) |
| cmc_80nan | 1.0321 | 1.0413 | -0.9% (none) | -1.4% (none) | -28.8% (better) |
| steel-plates-fault_20nan | 0.4410 | 0.5589 | -21.1% (better) | -25.2% (better) | -20.2% (better) |
| steel-plates-fault_40nan | 0.5496 | 0.7001 | -21.5% (better) | -27.7% (better) | -22.7% (better) |
| steel-plates-fault_60nan | 0.6648 | 0.8097 | -17.9% (better) | -21.8% (better) | -10.9% (none) |
| steel-plates-fault_80nan | 0.8224 | 0.9539 | -13.8% (better) | -12.7% (better) | +1.0% (none) |
| wdbc_20nan | 0.4923 | 0.7412 | -33.6% (better) | -39.1% (better) | -29.2% (better) |
| wdbc_40nan | 0.5450 | 0.8093 | -32.7% (better) | -38.2% (better) | -29.9% (better) |
| wdbc_60nan | 0.6600 | 0.9157 | -27.9% (better) | -33.0% (better) | -29.6% (better) |
| wdbc_80nan | 0.8386 | 1.0560 | -20.6% (better) | -25.8% (better) | -38.7% (better) |
| texture_20nan | 0.1158 | 0.1810 | -36.0% (better) | -27.3% (better) | -25.0% (better) |
| texture_40nan | 0.1353 | 0.2137 | -36.7% (better) | -30.0% (better) | -30.6% (better) |
| texture_60nan | 0.1742 | 0.2909 | -40.1% (better) | -36.6% (better) | -37.0% (better) |
| texture_80nan | 0.2885 | 0.4976 | -42.0% (better) | -41.5% (better) | -40.2% (better) |
| churn_20nan | 0.7703 | 0.8956 | -14.0% (better) | -15.0% (better) | +77.1% (worse) |
| churn_40nan | 0.8462 | 0.9831 | -13.9% (better) | -15.4% (better) | +78.5% (worse) |
| churn_60nan | 0.9104 | 1.0740 | -15.2% (better) | -16.5% (better) | +87.3% (worse) |
| churn_80nan | 0.9892 | 1.1444 | -13.6% (better) | -12.9% (better) | +97.4% (worse) |
| diabetes_20nan | 0.8925 | 1.0495 | -15.0% (better) | -12.9% (better) | +8.9% (none) |
| diabetes_40nan | 0.9443 | 1.0827 | -12.8% (better) | -12.3% (better) | +17.9% (worse) |
| diabetes_60nan | 0.9940 | 1.1208 | -11.3% (better) | -10.4% (better) | +57.6% (worse) |
| diabetes_80nan | 1.0410 | 1.1362 | -8.4% (better) | -6.7% (better) | +57.0% (worse) |
| splice_20nan | 0.8834 | 0.8781 | +0.6% (none) | — | +12.0% (none) |
| splice_40nan | 0.9280 | 0.9314 | -0.4% (none) | — | +53.2% (worse) |
| splice_60nan | 0.9943 | 0.9812 | +1.3% (none) | — | +266.1% (worse) |
| splice_80nan | 1.0099 | 1.0241 | -1.4% (better) | — | +382.1% (worse) |
