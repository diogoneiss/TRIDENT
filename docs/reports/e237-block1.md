<!-- Single read of E237 Block 1 (ticket imputation-protocol/119), run 2026-12-19 06:46 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e236_read.py 1 --e237` on the reader as committed in eca4973 (checkout at 77dd5d5); copied verbatim. -->

# E237 block 1 (ticket 119, B2 as A; a replication on tables already read, not a held-out test for B2): e237-b1-b2, e236-b1-v1, e236-b1-v2

Gap = (A − B) / B of paired fold means (negative is A ahead, but positive for macro-F1); tally = variants whose Nadeau–Bengio 95% interval says better / none / worse for A; "ahead" in a test = the sign of the Wilcoxon signed-rank sum over the per-table mean gaps.

## 1. Coverage

- **B2** (`e237-b1-b2`): 144 / 144 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 11.4 h (indicative, shared cards).
- **v1** (`e236-b1-v1`): 144 / 144 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 14.3 h (indicative, shared cards).
- **v2** (`e236-b1-v2`): 144 / 144 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 28.9 h (indicative, shared cards).
- **TabPFN v2** offline CSVs: 144 / 144. Missing: none.
- **ReMasker** offline CSVs: 96 / 96. Missing: none.
  - every ReMasker CSV records the paper's re-mask rule (or does not say).
- **TabPFN mean/mode check** (CSV against each run's own, every mean/mode metric, rel tol 1e-6): every shared fold matches.
- Read on fewer than 15 fold pairs (B2 against v1, impute_score, NaN folds dropped): none.
- TabPFN's context is capped at 10,000 observed rows per column (`CONTEXT_ROWS`, src/training/tabpfn_baseline.py). A training fold is 4/5 of a table, so the cap can bind only on `letter` (20,000 rows, about 16,000 per fold), and there only at low rates (about 12,800 observed at 20nan, under 10,000 from 40nan on); `pendigits` (10,992 rows, about 8,800 per fold) and every block 1 table stay under it.

## 2. Calls

- **Call, B2 against v1: MIXED**
- impute_score: 12 tables, median gap -0.1%, Wilcoxon p = 0.85 (unadjusted), Holm p over the two calls = 0.939, B2 ahead: True
- MAE gate over 10 tables with numerical cells: p = 0.922, B2 ahead: False, passes
- dist_score gate over 12 tables: p = 0.0342, B2 ahead: True, passes
- variants: better 6 / none 37 / worse 5 of 48 (supported needs worse ≤ 3, refuted on worse > 12, of 48)
- **Call, B2 against v2: MIXED**
- impute_score: 12 tables, median gap +0.3%, Wilcoxon p = 0.47 (unadjusted), Holm p over the two calls = 0.939, B2 ahead: False
- MAE gate over 10 tables with numerical cells: p = 0.322, B2 ahead: False, passes
- dist_score gate over 12 tables: p = 0.000488, B2 ahead: True, passes
- variants: better 1 / none 46 / worse 1 of 48 (supported needs worse ≤ 3, refuted on worse > 12, of 48)
- Rule (ticket 119, E236's primary rule per call): supported if the Holm-adjusted p over the two calls is < 0.05 with B2 ahead, MAE and dist_score not significantly worse (their own p), worse ≤ 3; refuted if the adjusted p is < 0.05 with the other arm ahead or worse > 12; mixed otherwise.

## 3. Opponents (impute_score)

| A | B | tables | variants | median gap | Wilcoxon p | Holm p | call | better / none / worse |
|---|---|---|---|---|---|---|---|---|
| B2 | v1 | 12 | 48 | -0.1% | 0.85 | — | primary, above | 6 / 37 / 5 |
| B2 | v2 | 12 | 48 | +0.3% | 0.47 | — | primary, above | 1 / 46 / 1 |
| B2 | bar | 12 | 48 | -5.2% | 0.00488 | 0.0244 | B2 ahead of bar | 29 / 13 / 6 |
| B2 | missForest | 12 | 48 | -7.0% | 0.0161 | 0.0483 | B2 ahead of missForest | 26 / 17 / 5 |
| B2 | strong_live | 12 | 48 | -0.7% | 0.266 | 0.266 | no call | 17 / 18 / 13 |
| B2 | TabPFN v2 | 12 | 48 | +2.5% | 0.0269 | 0.0537 | no call | 3 / 20 / 25 |
| B2 | ReMasker | 8 | 32 | -12.0% | 0.00781 | 0.0312 | B2 ahead of ReMasker | 27 / 4 / 1 |
| v1 | bar | 12 | 48 | -3.7% | 0.00928 | 0.0464 | — | 23 / 19 / 6 |
| v1 | missForest | 12 | 48 | -4.9% | 0.00928 | 0.0464 | — | 28 / 13 / 7 |
| v1 | strong_live | 12 | 48 | -0.8% | 0.47 | 0.47 | — | 17 / 20 / 11 |
| v1 | TabPFN v2 | 12 | 48 | +3.4% | 0.0342 | 0.0684 | — | 3 / 16 / 29 |
| v1 | ReMasker | 8 | 32 | -11.4% | 0.0156 | 0.0469 | — | 25 / 5 / 2 |
| v2 | bar | 12 | 48 | -5.3% | 0.00244 | 0.0122 | — | 30 / 13 / 5 |
| v2 | missForest | 12 | 48 | -6.8% | 0.00928 | 0.0312 | — | 28 / 16 / 4 |
| v2 | strong_live | 12 | 48 | -0.8% | 0.233 | 0.233 | — | 15 / 22 / 11 |
| v2 | TabPFN v2 | 12 | 48 | +2.1% | 0.0269 | 0.0537 | — | 3 / 22 / 23 |
| v2 | ReMasker | 8 | 32 | -12.0% | 0.00781 | 0.0312 | — | 28 / 3 / 1 |

Holm runs over the opponents other than v1 and v2, per A; the v1 and v2 rows (E236's) carry no call.

## 4. Panel, B2 against each

| metric | B | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| RMSE (z) | v1 | 10 | 40 | +0.2% | 0.77 | 6 / 29 / 5 |
| RMSE (z) | v2 | 10 | 40 | +0.2% | 0.695 | 1 / 38 / 1 |
| RMSE (z) | bar | 10 | 40 | -5.0% | 0.00586 | 27 / 12 / 1 |
| RMSE (z) | missForest | 10 | 40 | -4.0% | 0.0195 | 20 / 17 / 3 |
| RMSE (z) | strong_live | 10 | 40 | -0.6% | 0.432 | 14 / 19 / 7 |
| RMSE (z) | TabPFN v2 | 10 | 40 | +1.9% | 0.0645 | 3 / 18 / 19 |
| RMSE (z) | ReMasker | 8 | 32 | -11.4% | 0.00781 | 27 / 4 / 1 |
| MAE (z) | v1 | 10 | 40 | +0.3% | 0.922 | 7 / 27 / 6 |
| MAE (z) | v2 | 10 | 40 | +0.4% | 0.322 | 1 / 38 / 1 |
| MAE (z) | bar | 10 | 40 | -8.1% | 0.00391 | 26 / 13 / 1 |
| MAE (z) | missForest | 10 | 40 | -2.4% | 0.492 | 15 / 15 / 10 |
| MAE (z) | strong_live | 10 | 40 | +1.4% | 0.922 | 11 / 12 / 17 |
| MAE (z) | TabPFN v2 | 10 | 40 | +7.0% | 0.00195 | 2 / 8 / 30 |
| MAE (z) | ReMasker | 8 | 32 | -13.5% | 0.00781 | 25 / 6 / 1 |
| dist_score | v1 | 12 | 48 | -3.8% | 0.0342 | 5 / 41 / 2 |
| dist_score | v2 | 12 | 48 | -2.4% | 0.000488 | 1 / 47 / 0 |
| dist_score | bar | — | — | — | — | — |
| dist_score | missForest | — | — | — | — | — |
| dist_score | strong_live | — | — | — | — | — |
| dist_score | TabPFN v2 | — | — | — | — | — |
| dist_score | ReMasker | — | — | — | — | — |
| macro-F1 | v1 | 4 | 16 | +3.2% | — | 1 / 15 / 0 |
| macro-F1 | v2 | 4 | 16 | +2.8% | — | 1 / 15 / 0 |
| macro-F1 | bar | 4 | 16 | +7.9% | — | 7 / 4 / 5 |
| macro-F1 | missForest | 4 | 16 | -1.2% | — | 2 / 10 / 4 |
| macro-F1 | strong_live | 4 | 16 | +22.2% | — | 9 / 4 / 3 |
| macro-F1 | TabPFN v2 | 4 | 16 | +7.4% | — | 7 / 9 / 0 |
| macro-F1 | ReMasker | — | — | — | — | — |

macro-F1 is higher-is-better and reported by tally only; an em dash means no source logs the metric.

## 5. Per table (descriptive)

Mean over levels of paired means: B2 and v1 on the folds they share, each other source on the folds it shares with B2. `*` = read on fewer levels, or fewer than 15 fold pairs on a level.

impute_score:

| table | B2 | v1 | v2 | bar | missForest | strong_live | TabPFN v2 | ReMasker | B2 vs v1 gap |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 1.0165 | 1.0155 | 1.0216 | 1.0000 | 1.1071 | 1.0261 | 1.0047 | 1.1541 | +0.1% |
| wall-robot-navigation | 0.6996 | 0.7452 | 0.7038 | 0.7443 | 0.7852 | 0.7660 | 0.6952 | 0.7405 | -6.2% |
| tic-tac-toe | 0.9040 | 0.9062 | 0.8992 | 0.9484 | 1.0139 | 0.9189 | 0.8753 | — | -0.4% |
| mfeat-zernike | 0.5120 | 0.5019 | 0.5065 | 0.5695 | 0.5152 | 0.5101 | 0.4818 | 0.6034 | +2.8% |
| segment | 0.6533 | 0.6663 | 0.6512 | 0.6893 | 0.6619 | 0.6578 | 0.6430 | 0.7240 | -1.8% |
| cmc | 0.9565 | 0.9607 | 0.9565 | 0.9905 | 1.0185 | 0.9619 | 0.9284 | — | -0.4% |
| steel-plates-fault | 0.6194 | 0.6363 | 0.6171 | 0.6628 | 0.6694 | 0.6592 | 0.5955 | 0.7090 | -2.4% |
| wdbc | 0.6340 | 0.6279 | 0.6313 | 0.6898 | 0.6142 | 0.5939 | 0.5757 | 0.7157 | +1.6% |
| texture | 0.1785 | 0.1782 | 0.1802 | 0.2612 | 0.2419 | 0.2251 | 0.2017 | 0.1805 | +2.1% |
| churn | 0.8790 | 0.8761 | 0.8749 | 0.9177 | 0.9553 | 0.8824 | 0.8609 | — | +0.3% |
| diabetes | 0.9680 | 0.9579 | 0.9560 | 0.9813 | 0.9800 | 0.9413 | 0.9295 | 1.1119 | +1.0% |
| splice | 0.9539 | 0.9574 | 0.9502 | 0.9347 | 0.9304 | 0.9287 | 0.9393 | — | -0.4% |

RMSE (z):

| table | B2 | v1 | v2 | bar | missForest | strong_live | TabPFN v2 | ReMasker | B2 vs v1 gap |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 1.0138 | 1.0127 | 1.0189 | 0.9973 | 1.1043 | 1.0234 | 1.0020 | 1.1510 | +0.1% |
| wall-robot-navigation | 0.6998 | 0.7453 | 0.7039 | 0.7445 | 0.7856 | 0.7663 | 0.6953 | 0.7407 | -6.2% |
| tic-tac-toe | — | — | — | — | — | — | — | — | — |
| mfeat-zernike | 0.5124 | 0.5023 | 0.5069 | 0.5701 | 0.5156 | 0.5105 | 0.4823 | 0.6036 | +2.8% |
| segment | 0.6976 | 0.7115 | 0.6958 | 0.7349 | 0.7062 | 0.7019 | 0.6890 | 0.7700 | -1.7% |
| cmc | 0.9292 | 0.9304 | 0.9270 | 0.9747 | 0.9471 | 0.9190 | 0.9078 | — | -0.1% |
| steel-plates-fault | 0.7698 | 0.7841 | 0.7678 | 0.8122 | 0.8193 | 0.8092 | 0.7449 | 0.8606 | -1.8% |
| wdbc | 0.6621 | 0.6557 | 0.6592 | 0.7206 | 0.6420 | 0.6201 | 0.6010 | 0.7463 | +1.7% |
| texture | 0.1779 | 0.1775 | 0.1796 | 0.2604 | 0.2410 | 0.2243 | 0.2012 | 0.1799 | +2.1% |
| churn | 0.8628 | 0.8610 | 0.8601 | 0.8992 | 0.9448 | 0.8635 | 0.8501 | — | +0.2% |
| diabetes | 0.9927 | 0.9824 | 0.9803 | 1.0061 | 1.0053 | 0.9655 | 0.9535 | 1.1400 | +1.0% |
| splice | — | — | — | — | — | — | — | — | — |

MAE (z):

| table | B2 | v1 | v2 | bar | missForest | strong_live | TabPFN v2 | ReMasker | B2 vs v1 gap |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.8708 | 0.8706 | 0.8738 | 0.8599 | 0.9297 | 0.8763 | 0.8657 | 0.9615 | +0.0% |
| wall-robot-navigation | 0.4072 | 0.4531 | 0.4088 | 0.4662 | 0.4815 | 0.4810 | 0.3922 | 0.4119 | -10.2% |
| tic-tac-toe | — | — | — | — | — | — | — | — | — |
| mfeat-zernike | 0.3667 | 0.3552 | 0.3607 | 0.4046 | 0.3459 | 0.3499 | 0.3123 | 0.4449 | +4.5% |
| segment | 0.2794 | 0.2978 | 0.2814 | 0.3205 | 0.2689 | 0.2853 | 0.2222 | 0.3271 | -4.9% |
| cmc | 0.7309 | 0.7311 | 0.7290 | 0.7817 | 0.7417 | 0.7246 | 0.7056 | — | +0.0% |
| steel-plates-fault | 0.3285 | 0.3459 | 0.3259 | 0.3696 | 0.3382 | 0.3500 | 0.2753 | 0.3948 | -3.8% |
| wdbc | 0.4196 | 0.4172 | 0.4156 | 0.4580 | 0.3847 | 0.3724 | 0.3651 | 0.4850 | +1.8% |
| texture | 0.1259 | 0.1237 | 0.1269 | 0.1800 | 0.1526 | 0.1510 | 0.1259 | 0.1286 | +3.6% |
| churn | 0.6255 | 0.6194 | 0.6185 | 0.6469 | 0.6655 | 0.6159 | 0.5802 | — | +1.0% |
| diabetes | 0.7338 | 0.7296 | 0.7257 | 0.7558 | 0.7396 | 0.7167 | 0.6916 | 0.8346 | +0.5% |
| splice | — | — | — | — | — | — | — | — | — |

macro-F1:

| table | B2 | v1 | v2 | bar | missForest | strong_live | TabPFN v2 | ReMasker | B2 vs v1 gap |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | — | — | — | — | — | — | — | — | — |
| wall-robot-navigation | — | — | — | — | — | — | — | — | — |
| tic-tac-toe | 0.3686 | 0.3534 | 0.3525 | 0.3368 | 0.3152 | 0.3170 | 0.3366 | — | +4.5% |
| mfeat-zernike | — | — | — | — | — | — | — | — | — |
| segment | — | — | — | — | — | — | — | — | — |
| cmc | 0.3850 | 0.3783 | 0.3762 | 0.3237 | 0.3921 | 0.3280 | 0.3656 | — | +1.9% |
| steel-plates-fault | — | — | — | — | — | — | — | — | — |
| wdbc | — | — | — | — | — | — | — | — | — |
| texture | — | — | — | — | — | — | — | — | — |
| churn | 0.3968 | 0.3919 | 0.3926 | 0.3948 | 0.3986 | 0.3263 | 0.3830 | — | +1.3% |
| diabetes | — | — | — | — | — | — | — | — | — |
| splice | 0.2549 | 0.2403 | 0.2522 | 0.2728 | 0.2912 | 0.2666 | 0.2360 | — | +8.9% |

dist_score:

| table | B2 | v1 | v2 | bar | missForest | strong_live | TabPFN v2 | ReMasker | B2 vs v1 gap |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.9122 | 0.9350 | 0.9198 | — | — | — | — | — | -2.4% |
| wall-robot-navigation | 0.2565 | 0.3223 | 0.2628 | — | — | — | — | — | -18.2% |
| tic-tac-toe | 0.4373 | 0.4894 | 0.5102 | — | — | — | — | — | -10.2% |
| mfeat-zernike | 0.1798 | 0.1726 | 0.1835 | — | — | — | — | — | +5.2% |
| segment | 0.2309 | 0.2665 | 0.2505 | — | — | — | — | — | -11.5% |
| cmc | 0.5626 | 0.5699 | 0.6035 | — | — | — | — | — | -0.6% |
| steel-plates-fault | 0.2132 | 0.2358 | 0.2189 | — | — | — | — | — | -8.1% |
| wdbc | 0.2702 | 0.2751 | 0.2712 | — | — | — | — | — | +0.3% |
| texture | 0.0486 | 0.0476 | 0.0497 | — | — | — | — | — | +3.4% |
| churn | 0.6935 | 0.7106 | 0.7013 | — | — | — | — | — | -2.3% |
| diabetes | 0.6387 | 0.6714 | 0.6561 | — | — | — | — | — | -5.2% |
| splice | 0.4492 | 0.5275 | 0.4789 | — | — | — | — | — | -13.7% |

## 6. Per missingness rate: median gap · better / none / worse (descriptive)

|  | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|
| B2 vs v1 | -0.0% · 1 / 9 / 2 | +0.5% · 1 / 9 / 2 | -0.1% · 1 / 10 / 1 | -0.4% · 3 / 9 / 0 |
| B2 vs v2 | -0.5% · 1 / 11 / 0 | +0.2% · 0 / 12 / 0 | +0.9% · 0 / 12 / 0 | +0.7% · 0 / 11 / 1 |
| B2 vs bar | -5.0% · 6 / 4 / 2 | -6.2% · 9 / 2 / 1 | -6.0% · 7 / 4 / 1 | -3.0% · 7 / 3 / 2 |
| B2 vs missForest | -4.4% · 7 / 4 / 1 | -6.4% · 8 / 3 / 1 | -5.0% · 6 / 5 / 1 | -2.9% · 5 / 5 / 2 |
| B2 vs strong_live | +0.6% · 3 / 5 / 4 | -2.6% · 7 / 4 / 1 | -1.2% · 4 / 6 / 2 | +1.6% · 3 / 3 / 6 |
| B2 vs TabPFN v2 | +1.5% · 0 / 7 / 5 | +1.9% · 1 / 7 / 4 | +2.8% · 1 / 5 / 6 | +4.3% · 1 / 1 / 10 |
| B2 vs ReMasker | -14.6% · 8 / 0 / 0 | -13.2% · 8 / 0 / 0 | -6.9% · 5 / 3 / 0 | -6.1% · 6 / 1 / 1 |

## 7. By table type: median gap · better / none / worse (descriptive)

|  | numerical only | mixed / categorical |
|---|---|---|
| B2 vs v1 | -0.1% · 6 / 21 / 5 | +0.1% · 0 / 16 / 0 |
| B2 vs v2 | +0.2% · 1 / 30 / 1 | +0.2% · 0 / 16 / 0 |
| B2 vs bar | -5.6% · 21 / 10 / 1 | -2.0% · 8 / 3 / 5 |
| B2 vs missForest | -4.1% · 17 / 12 / 3 | -5.9% · 9 / 5 / 2 |
| B2 vs strong_live | -1.1% · 13 / 13 / 6 | +0.6% · 4 / 5 / 7 |
| B2 vs TabPFN v2 | +2.9% · 3 / 15 / 14 | +2.1% · 0 / 5 / 11 |
| B2 vs ReMasker | -10.2% · 27 / 4 / 1 | — |
