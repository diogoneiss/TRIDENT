<!-- Single read of E236 Block 1 (ticket imputation-protocol/118), run 2026-12-18 07:25 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e236_read.py 1` at commit 139f604; copied verbatim. -->

# E236 block 1: e236-b1-v2, e236-b1-v1

Gap = (A − B) / B of paired fold means (negative is A ahead, but positive for macro-F1); tally = variants whose Nadeau–Bengio 95% interval says better / none / worse for A; "ahead" in a test = the sign of the Wilcoxon signed-rank sum over the per-table mean gaps.

## 1. Coverage

- **v2** (`e236-b1-v2`): 144 / 144 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 28.9 h (indicative, shared cards).
- **v1** (`e236-b1-v1`): 144 / 144 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 14.3 h (indicative, shared cards).
- **TabPFN v2** offline CSVs: 144 / 144. Missing: none.
- **ReMasker** offline CSVs: 96 / 96. Missing: none.
  - every ReMasker CSV records the paper's re-mask rule (or does not say).
- **TabPFN mean/mode check** (CSV against each run's own, every mean/mode metric, rel tol 1e-6): every shared fold matches.
- Read on fewer than 15 fold pairs (v2 against v1, impute_score, NaN folds dropped): none.
- TabPFN's context is capped at 10,000 observed rows per column (`CONTEXT_ROWS`, src/training/tabpfn_baseline.py). A training fold is 4/5 of a table, so the cap can bind only on `letter` (20,000 rows, about 16,000 per fold), and there only at low rates (about 12,800 observed at 20nan, under 10,000 from 40nan on); `pendigits` (10,992 rows, about 8,800 per fold) and every block 1 table stay under it.

## 2. Calls

- **Primary call, v2 against v1: MIXED**
- impute_score: 12 tables, median gap -0.3%, Wilcoxon p = 0.569 (unadjusted), v2 ahead: True
- MAE gate over 10 tables with numerical cells: p = 0.77, v2 ahead: True, passes
- dist_score gate over 12 tables: p = 0.622, v2 ahead: True, passes
- variants: better 9 / none 34 / worse 5 of 48 (supported needs worse ≤ 3, refuted on worse > 12, of 48)
- Rule: supported if p < 0.05 with v2 ahead, MAE and dist_score not significantly worse, worse ≤ 3; refuted if p < 0.05 with v1 ahead or worse > 12; mixed otherwise.

## 3. Opponents (impute_score)

| A | B | tables | variants | median gap | Wilcoxon p | Holm p | call | better / none / worse |
|---|---|---|---|---|---|---|---|---|
| v2 | v1 | 12 | 48 | -0.3% | 0.569 | — | primary, above | 9 / 34 / 5 |
| v2 | bar | 12 | 48 | -5.3% | 0.00244 | 0.0122 | v2 ahead of bar | 30 / 13 / 5 |
| v2 | missForest | 12 | 48 | -6.8% | 0.00928 | 0.0312 | v2 ahead of missForest | 28 / 16 / 4 |
| v2 | strong_live | 12 | 48 | -0.8% | 0.233 | 0.233 | no call | 15 / 22 / 11 |
| v2 | TabPFN v2 | 12 | 48 | +2.1% | 0.0269 | 0.0537 | no call | 3 / 22 / 23 |
| v2 | ReMasker | 8 | 32 | -12.0% | 0.00781 | 0.0312 | v2 ahead of ReMasker | 28 / 3 / 1 |
| v1 | bar | 12 | 48 | -3.7% | 0.00928 | 0.0464 | — | 23 / 19 / 6 |
| v1 | missForest | 12 | 48 | -4.9% | 0.00928 | 0.0464 | — | 28 / 13 / 7 |
| v1 | strong_live | 12 | 48 | -0.8% | 0.47 | 0.47 | — | 17 / 20 / 11 |
| v1 | TabPFN v2 | 12 | 48 | +3.4% | 0.0342 | 0.0684 | — | 3 / 16 / 29 |
| v1 | ReMasker | 8 | 32 | -11.4% | 0.0156 | 0.0469 | — | 25 / 5 / 2 |

Holm runs over the opponents other than v1, per A; v1's rows carry no call.

## 4. Panel, v2 against each

| metric | B | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| RMSE (z) | v1 | 10 | 40 | -0.1% | 0.922 | 8 / 27 / 5 |
| RMSE (z) | bar | 10 | 40 | -5.2% | 0.00391 | 28 / 11 / 1 |
| RMSE (z) | missForest | 10 | 40 | -4.4% | 0.00586 | 23 / 15 / 2 |
| RMSE (z) | strong_live | 10 | 40 | -0.4% | 0.375 | 13 / 19 / 8 |
| RMSE (z) | TabPFN v2 | 10 | 40 | +1.9% | 0.0645 | 3 / 19 / 18 |
| RMSE (z) | ReMasker | 8 | 32 | -11.3% | 0.00781 | 28 / 3 / 1 |
| MAE (z) | v1 | 10 | 40 | -0.1% | 0.77 | 8 / 27 / 5 |
| MAE (z) | bar | 10 | 40 | -8.9% | 0.00391 | 26 / 13 / 1 |
| MAE (z) | missForest | 10 | 40 | -2.8% | 0.432 | 15 / 14 / 11 |
| MAE (z) | strong_live | 10 | 40 | +0.8% | 0.922 | 10 / 17 / 13 |
| MAE (z) | TabPFN v2 | 10 | 40 | +6.7% | 0.00195 | 2 / 10 / 28 |
| MAE (z) | ReMasker | 8 | 32 | -14.1% | 0.00781 | 25 / 5 / 2 |
| dist_score | v1 | 12 | 48 | -1.4% | 0.622 | 3 / 40 / 5 |
| dist_score | bar | — | — | — | — | — |
| dist_score | missForest | — | — | — | — | — |
| dist_score | strong_live | — | — | — | — | — |
| dist_score | TabPFN v2 | — | — | — | — | — |
| dist_score | ReMasker | — | — | — | — | — |
| macro-F1 | v1 | 4 | 16 | -0.1% | — | 0 / 16 / 0 |
| macro-F1 | bar | 4 | 16 | +4.6% | — | 7 / 3 / 6 |
| macro-F1 | missForest | 4 | 16 | -2.9% | — | 1 / 10 / 5 |
| macro-F1 | strong_live | 4 | 16 | +19.5% | — | 9 / 5 / 2 |
| macro-F1 | TabPFN v2 | 4 | 16 | +3.6% | — | 3 / 13 / 0 |
| macro-F1 | ReMasker | — | — | — | — | — |

macro-F1 is higher-is-better and reported by tally only; an em dash means no source logs the metric.

## 5. Per table (descriptive)

Mean over levels of paired means: v2 and v1 on the folds they share, each other source on the folds it shares with v2. `*` = read on fewer levels, or fewer than 15 fold pairs on a level.

impute_score:

| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | ReMasker | v2 vs v1 gap |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 1.0216 | 1.0155 | 1.0000 | 1.1071 | 1.0261 | 1.0047 | 1.1541 | +0.6% |
| wall-robot-navigation | 0.7038 | 0.7452 | 0.7443 | 0.7852 | 0.7660 | 0.6952 | 0.7405 | -5.5% |
| tic-tac-toe | 0.8992 | 0.9062 | 0.9484 | 1.0139 | 0.9189 | 0.8753 | — | -0.9% |
| mfeat-zernike | 0.5065 | 0.5019 | 0.5695 | 0.5152 | 0.5101 | 0.4818 | 0.6034 | +2.2% |
| segment | 0.6512 | 0.6663 | 0.6893 | 0.6619 | 0.6578 | 0.6430 | 0.7240 | -2.0% |
| cmc | 0.9565 | 0.9607 | 0.9905 | 1.0185 | 0.9619 | 0.9284 | — | -0.4% |
| steel-plates-fault | 0.6171 | 0.6363 | 0.6628 | 0.6694 | 0.6592 | 0.5955 | 0.7090 | -2.6% |
| wdbc | 0.6313 | 0.6279 | 0.6898 | 0.6142 | 0.5939 | 0.5757 | 0.7157 | +1.3% |
| texture | 0.1802 | 0.1782 | 0.2612 | 0.2419 | 0.2251 | 0.2017 | 0.1805 | +3.1% |
| churn | 0.8749 | 0.8761 | 0.9177 | 0.9553 | 0.8824 | 0.8609 | — | -0.1% |
| diabetes | 0.9560 | 0.9579 | 0.9813 | 0.9800 | 0.9413 | 0.9295 | 1.1119 | -0.2% |
| splice | 0.9502 | 0.9574 | 0.9347 | 0.9304 | 0.9287 | 0.9393 | — | -0.7% |

RMSE (z):

| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | ReMasker | v2 vs v1 gap |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 1.0189 | 1.0127 | 0.9973 | 1.1043 | 1.0234 | 1.0020 | 1.1510 | +0.6% |
| wall-robot-navigation | 0.7039 | 0.7453 | 0.7445 | 0.7856 | 0.7663 | 0.6953 | 0.7407 | -5.5% |
| tic-tac-toe | — | — | — | — | — | — | — | — |
| mfeat-zernike | 0.5069 | 0.5023 | 0.5701 | 0.5156 | 0.5105 | 0.4823 | 0.6036 | +2.2% |
| segment | 0.6958 | 0.7115 | 0.7349 | 0.7062 | 0.7019 | 0.6890 | 0.7700 | -1.8% |
| cmc | 0.9270 | 0.9304 | 0.9747 | 0.9471 | 0.9190 | 0.9078 | — | -0.4% |
| steel-plates-fault | 0.7678 | 0.7841 | 0.8122 | 0.8193 | 0.8092 | 0.7449 | 0.8606 | -2.0% |
| wdbc | 0.6592 | 0.6557 | 0.7206 | 0.6420 | 0.6201 | 0.6010 | 0.7463 | +1.3% |
| texture | 0.1796 | 0.1775 | 0.2604 | 0.2410 | 0.2243 | 0.2012 | 0.1799 | +3.1% |
| churn | 0.8601 | 0.8610 | 0.8992 | 0.9448 | 0.8635 | 0.8501 | — | -0.1% |
| diabetes | 0.9803 | 0.9824 | 1.0061 | 1.0053 | 0.9655 | 0.9535 | 1.1400 | -0.2% |
| splice | — | — | — | — | — | — | — | — |

MAE (z):

| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | ReMasker | v2 vs v1 gap |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.8738 | 0.8706 | 0.8599 | 0.9297 | 0.8763 | 0.8657 | 0.9615 | +0.4% |
| wall-robot-navigation | 0.4088 | 0.4531 | 0.4662 | 0.4815 | 0.4810 | 0.3922 | 0.4119 | -9.5% |
| tic-tac-toe | — | — | — | — | — | — | — | — |
| mfeat-zernike | 0.3607 | 0.3552 | 0.4046 | 0.3459 | 0.3499 | 0.3123 | 0.4449 | +3.4% |
| segment | 0.2814 | 0.2978 | 0.3205 | 0.2689 | 0.2853 | 0.2222 | 0.3271 | -4.1% |
| cmc | 0.7290 | 0.7311 | 0.7817 | 0.7417 | 0.7246 | 0.7056 | — | -0.3% |
| steel-plates-fault | 0.3259 | 0.3459 | 0.3696 | 0.3382 | 0.3500 | 0.2753 | 0.3948 | -4.3% |
| wdbc | 0.4156 | 0.4172 | 0.4580 | 0.3847 | 0.3724 | 0.3651 | 0.4850 | +1.0% |
| texture | 0.1269 | 0.1237 | 0.1800 | 0.1526 | 0.1510 | 0.1259 | 0.1286 | +4.4% |
| churn | 0.6185 | 0.6194 | 0.6469 | 0.6655 | 0.6159 | 0.5802 | — | +0.0% |
| diabetes | 0.7257 | 0.7296 | 0.7558 | 0.7396 | 0.7167 | 0.6916 | 0.8346 | -0.5% |
| splice | — | — | — | — | — | — | — | — |

macro-F1:

| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | ReMasker | v2 vs v1 gap |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | — | — | — | — | — | — | — | — |
| wall-robot-navigation | — | — | — | — | — | — | — | — |
| tic-tac-toe | 0.3525 | 0.3534 | 0.3368 | 0.3152 | 0.3170 | 0.3366 | — | -0.4% |
| mfeat-zernike | — | — | — | — | — | — | — | — |
| segment | — | — | — | — | — | — | — | — |
| cmc | 0.3762 | 0.3783 | 0.3237 | 0.3921 | 0.3280 | 0.3656 | — | -0.6% |
| steel-plates-fault | — | — | — | — | — | — | — | — |
| wdbc | — | — | — | — | — | — | — | — |
| texture | — | — | — | — | — | — | — | — |
| churn | 0.3926 | 0.3919 | 0.3948 | 0.3986 | 0.3263 | 0.3830 | — | +0.2% |
| diabetes | — | — | — | — | — | — | — | — |
| splice | 0.2522 | 0.2403 | 0.2728 | 0.2912 | 0.2666 | 0.2360 | — | +6.1% |

dist_score:

| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | ReMasker | v2 vs v1 gap |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.9198 | 0.9350 | — | — | — | — | — | -1.6% |
| wall-robot-navigation | 0.2628 | 0.3223 | — | — | — | — | — | -16.2% |
| tic-tac-toe | 0.5102 | 0.4894 | — | — | — | — | — | +4.7% |
| mfeat-zernike | 0.1835 | 0.1726 | — | — | — | — | — | +7.8% |
| segment | 0.2505 | 0.2665 | — | — | — | — | — | -4.5% |
| cmc | 0.6035 | 0.5699 | — | — | — | — | — | +5.6% |
| steel-plates-fault | 0.2189 | 0.2358 | — | — | — | — | — | -5.9% |
| wdbc | 0.2712 | 0.2751 | — | — | — | — | — | +0.3% |
| texture | 0.0497 | 0.0476 | — | — | — | — | — | +5.2% |
| churn | 0.7013 | 0.7106 | — | — | — | — | — | -1.1% |
| diabetes | 0.6561 | 0.6714 | — | — | — | — | — | -2.5% |
| splice | 0.4789 | 0.5275 | — | — | — | — | — | -8.6% |

## 6. Per missingness rate: median gap · better / none / worse (descriptive)

|  | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|
| v2 vs v1 | -0.4% · 1 / 9 / 2 | +0.4% · 1 / 9 / 2 | -0.8% · 1 / 10 / 1 | -1.7% · 6 / 6 / 0 |
| v2 vs bar | -4.3% · 7 / 3 / 2 | -6.6% · 9 / 2 / 1 | -6.7% · 7 / 5 / 0 | -3.9% · 7 / 3 / 2 |
| v2 vs missForest | -3.2% · 6 / 5 / 1 | -6.2% · 8 / 3 / 1 | -5.8% · 8 / 3 / 1 | -4.7% · 6 / 5 / 1 |
| v2 vs strong_live | +0.5% · 2 / 7 / 3 | -3.2% · 7 / 3 / 2 | -1.5% · 4 / 6 / 2 | +0.9% · 2 / 6 / 4 |
| v2 vs TabPFN v2 | +2.3% · 0 / 5 / 7 | +1.7% · 1 / 7 / 4 | +1.5% · 1 / 7 / 4 | +3.0% · 1 / 3 / 8 |
| v2 vs ReMasker | -13.2% · 8 / 0 / 0 | -13.3% · 8 / 0 / 0 | -7.9% · 6 / 2 / 0 | -6.9% · 6 / 1 / 1 |

## 7. By table type: median gap · better / none / worse (descriptive)

|  | numerical only | mixed / categorical |
|---|---|---|
| v2 vs v1 | -0.8% · 8 / 19 / 5 | -0.5% · 1 / 15 / 0 |
| v2 vs bar | -6.5% · 22 / 9 / 1 | -2.1% · 8 / 4 / 4 |
| v2 vs missForest | -4.2% · 19 / 11 / 2 | -5.9% · 9 / 5 / 2 |
| v2 vs strong_live | -1.4% · 12 / 13 / 7 | +0.3% · 3 / 9 / 4 |
| v2 vs TabPFN v2 | +2.6% · 3 / 15 / 14 | +1.4% · 0 / 7 / 9 |
| v2 vs ReMasker | -11.0% · 28 / 3 / 1 | — |
