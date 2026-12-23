# E243 · B2 against the best strong classic on distribution (X28, ticket 124)

Read 2026-12-23 02:51 GMT-3 from commit `e76d6b8cfb3dd1018976946434063f0deffcc9e1`, command `scripts/explore/e243_read.py read`, 6 processes.

Lower is better on every score. Gap = the mean over the 15 paired folds of (B2 − opponent) / opponent, as E238's panel; negative means B2 ahead. Better / none / worse count variants for B2. NB: Nadeau–Bengio 95% interval at that test/train ratio; NB 1/4 is the registered one, 2/7 and the old t (plain t interval, every seed agreeing) stand beside.

The opponent is picked per run on the test folds' own mean, which favours the opponent. E238 had already read B2 against each of the four classics on both scores, and E236 and E237 Block 2 against `bar` and `strong_live`.

## 1. Coverage and gate

Coverage is E238's panel's; the rivals listed there are not read here.

| block | method | records (items found / expected) | fills (items with 5 folds / expected) |
|---|---|---|---|
| 1 | B2 (`e237-b1-b2`, ledgers) | 144 / 144 | — |
| 1 | mean/mode | 144 / 144 | computed |
| 1 | kNN-5 | 144 / 144 | 144 / 144 |
| 1 | kNN-10 | 144 / 144 | 144 / 144 |
| 1 | HGB | 144 / 144 | 144 / 144 |
| 1 | LightGBM | 144 / 144 | 144 / 144 |
| 1 | missForest | 144 / 144 | 144 / 144 |
| 1 | ICE | 144 / 144 | 144 / 144 |
| 1 | SoftImpute | 144 / 144 | 144 / 144 |
| 1 | condexp | 144 / 144 | 144 / 144 |
| 1 | ReMasker | 96 / 96 | 96 / 96 |
| 1 | MaCoDE | 144 / 144 | 144 / 144 |
| 1 | TabPFN v2 | 144 / 144 | 144 / 144 |
| 2 | B2 (`e236-b2-b2`, ledgers) | 48 / 48 | — |
| 2 | mean/mode | 48 / 48 | computed |
| 2 | kNN-5 | 48 / 48 | 48 / 48 |
| 2 | kNN-10 | 48 / 48 | 48 / 48 |
| 2 | HGB | 48 / 48 | 48 / 48 |
| 2 | LightGBM | 48 / 48 | 48 / 48 |
| 2 | missForest | 48 / 48 | 48 / 48 |
| 2 | ICE | 48 / 48 | 48 / 48 |
| 2 | SoftImpute | 48 / 48 | 48 / 48 |
| 2 | condexp | 48 / 48 | 48 / 48 |
| 2 | ReMasker | 48 / 48 | 48 / 48 |
| 2 | MaCoDE | 48 / 48 | 48 / 48 |
| 2 | TabPFN v2 | 48 / 48 | 48 / 48 |
| 3 | B2 (`e237-b3-b2`, ledgers) | 24 / 24 | — |
| 3 | mean/mode | 24 / 24 | computed |
| 3 | kNN-5 | 24 / 24 | 24 / 24 |
| 3 | kNN-10 | 24 / 24 | 24 / 24 |
| 3 | HGB | 24 / 24 | 24 / 24 |
| 3 | LightGBM | 24 / 24 | 24 / 24 |
| 3 | missForest | 24 / 24 | 24 / 24 |
| 3 | ICE | 24 / 24 | 24 / 24 |
| 3 | SoftImpute | 24 / 24 | 24 / 24 |
| 3 | condexp | 24 / 24 | 24 / 24 |
| 3 | ReMasker | 24 / 24 | 24 / 24 |
| 3 | MaCoDE | 24 / 24 | 24 / 24 |
| 3 | not-MIWAE | 12 / 12 | 12 / 12 |
| 3 | not-MIWAE draws (beside) | 12 / 12 | 12 / 12 |
| 3 | TabPFN v2 | 24 / 24 | 24 / 24 |

| block | classic | ok | flagged (within 0.005) | excluded | max drift |
|---|---|---|---|---|---|
| 1 | condexp | 144 | 0 | 0 | 2.22e-16 |
| 1 | ICE | 144 | 0 | 0 | 2.22e-16 |
| 1 | missForest | 144 | 0 | 0 | 2.22e-16 |
| 1 | SoftImpute | 144 | 0 | 0 | 2.22e-16 |
| 2 | condexp | 48 | 0 | 0 | 1.11e-16 |
| 2 | ICE | 48 | 0 | 0 | 2.22e-16 |
| 2 | missForest | 48 | 0 | 0 | 1.11e-16 |
| 2 | SoftImpute | 48 | 0 | 0 | 2.22e-16 |
| 3 | condexp | 24 | 0 | 0 | 1.11e-16 |
| 3 | ICE | 24 | 0 | 0 | 1.11e-16 |
| 3 | missForest | 24 | 0 | 0 | 1.11e-16 |
| 3 | SoftImpute | 24 | 0 | 0 | 2.22e-16 |

## 2. Block 1: the calls

| score | tables | median table gap | Wilcoxon p | Holm p (2 scores) | call |
|---|---|---|---|---|---|
| dist_score | 12 | +21.7% | 0.0923 | 0.185 | **no call** |
| sw_score | 12 | +10.3% | 0.47 | 0.47 | **no call** |

Rule: called at Holm p < 0.05, the side being the sign of the Wilcoxon rank sum; otherwise no call. One call per score.

Beside, no call, p unadjusted. The four single classics were printed by E238 and must repeat its Block 1 table (`docs/reports/e238-metrics-panel.md`).

| B2 against | dist_score: median table gap, p (n tables) | sw_score: median table gap, p (n tables) |
|---|---|---|
| best strong classic, picked on impute_score | -13.2%, p 0.0161 (n 12) | -15.1%, p 0.0122 (n 12) |
| missForest | -4.4%, p 0.97 (n 12) | -5.6%, p 0.47 (n 12) |
| condexp | -41.5%, p 0.00488 (n 12) | -35.3%, p 0.00342 (n 12) |
| SoftImpute | -28.9%, p 0.204 (n 12) | -25.4%, p 0.0923 (n 12) |
| ICE | -4.0%, p 0.569 (n 12) | -1.0%, p 0.569 (n 12) |
| best strong classic, picked on the score read; gap as a ratio of means | +20.9%, p 0.0923 (n 12) | +10.0%, p 0.519 (n 12) |

## 3. Tallies per block, no call

### Block 1: 48 variants

| score | B2 against | median gap | NB 1/4 | NB 2/7 | old t | 20nan: gap · NB 1/4 | 40nan: gap · NB 1/4 | 60nan: gap · NB 1/4 | 80nan: gap · NB 1/4 |
|---|---|---|---|---|---|---|---|---|---|
| dist_score | best strong classic, picked on the score read | +19.0% | 12 / 13 / 23 | 12 / 14 / 22 | 14 / 5 / 29 | +19.0% · 2 / 3 / 7 | +18.4% · 3 / 3 / 6 | +40.2% · 3 / 3 / 6 | +12.0% · 4 / 4 / 4 |
| dist_score | best strong classic, picked on impute_score | -13.8% | 29 / 16 / 3 | 29 / 16 / 3 | 32 / 8 / 8 | -2.4% · 6 / 4 / 2 | -11.1% · 7 / 5 / 0 | -22.2% · 8 / 3 / 1 | -24.2% · 8 / 4 / 0 |
| sw_score | best strong classic, picked on the score read | +8.3% | 14 / 13 / 21 | 13 / 15 / 20 | 15 / 6 / 27 | +3.9% · 3 / 3 / 6 | +8.8% · 4 / 3 / 5 | +17.1% · 3 / 3 / 6 | +2.4% · 4 / 4 / 4 |
| sw_score | best strong classic, picked on impute_score | -9.7% | 27 / 16 / 5 | 27 / 16 / 5 | 30 / 7 / 11 | -1.5% · 4 / 5 / 3 | -10.4% · 7 / 5 / 0 | -19.1% · 8 / 3 / 1 | -25.7% · 8 / 3 / 1 |

Runs (variant, seed) in which each classic is the opponent, of 144:

|  | missForest | condexp | SoftImpute | ICE |
|---|---|---|---|---|
| picked on dist_score | 52 | 3 | 47 | 42 |
| picked on sw_score | 49 | 1 | 50 | 44 |
| picked on impute_score | 60 | 49 | 2 | 33 |

### Block 2: 16 variants

| score | B2 against | median gap | NB 1/4 | NB 2/7 | old t | 20nan: gap · NB 1/4 | 40nan: gap · NB 1/4 | 60nan: gap · NB 1/4 | 80nan: gap · NB 1/4 |
|---|---|---|---|---|---|---|---|---|---|
| dist_score | best strong classic, picked on the score read | +3.8% | 4 / 9 / 3 | 4 / 9 / 3 | 6 / 3 / 7 | -10.0% · 2 / 2 / 0 | +2.5% · 1 / 2 / 1 | +5.3% · 1 / 2 / 1 | +7.7% · 0 / 3 / 1 |
| dist_score | best strong classic, picked on impute_score | -11.0% | 7 / 9 / 0 | 7 / 9 / 0 | 10 / 5 / 1 | -11.2% · 2 / 2 / 0 | -9.0% · 2 / 2 / 0 | -2.9% · 1 / 3 / 0 | -19.9% · 2 / 2 / 0 |
| sw_score | best strong classic, picked on the score read | -0.3% | 6 / 7 / 3 | 6 / 7 / 3 | 7 / 5 / 4 | -18.0% · 3 / 1 / 0 | -3.8% · 2 / 1 / 1 | +1.8% · 1 / 2 / 1 | +2.2% · 0 / 3 / 1 |
| sw_score | best strong classic, picked on impute_score | -14.3% | 9 / 7 / 0 | 9 / 7 / 0 | 11 / 5 / 0 | -18.0% · 3 / 1 / 0 | -17.9% · 3 / 1 / 0 | -3.0% · 1 / 3 / 0 | -18.9% · 2 / 2 / 0 |

Runs (variant, seed) in which each classic is the opponent, of 48:

|  | missForest | condexp | SoftImpute | ICE |
|---|---|---|---|---|
| picked on dist_score | 26 | 0 | 19 | 3 |
| picked on sw_score | 26 | 0 | 18 | 4 |
| picked on impute_score | 39 | 8 | 0 | 1 |

### Block 3: 8 variants

| score | B2 against | median gap | NB 1/4 | NB 2/7 | old t | marf_60nan: gap · NB 1/4 | probit_60nan: gap · NB 1/4 |
|---|---|---|---|---|---|---|---|
| dist_score | best strong classic, picked on the score read | -16.0% | 4 / 3 / 1 | 4 / 3 / 1 | 5 / 2 / 1 | -20.1% · 2 / 2 / 0 | -11.6% · 2 / 1 / 1 |
| dist_score | best strong classic, picked on impute_score | -16.0% | 4 / 3 / 1 | 4 / 3 / 1 | 5 / 2 / 1 | -21.8% · 2 / 2 / 0 | -11.6% · 2 / 1 / 1 |
| sw_score | best strong classic, picked on the score read | -16.2% | 5 / 2 / 1 | 5 / 2 / 1 | 6 / 1 / 1 | -29.2% · 3 / 1 / 0 | -9.8% · 2 / 1 / 1 |
| sw_score | best strong classic, picked on impute_score | -16.6% | 5 / 3 / 0 | 5 / 3 / 0 | 6 / 2 / 0 | -29.3% · 3 / 1 / 0 | -10.0% · 2 / 2 / 0 |

Runs (variant, seed) in which each classic is the opponent, of 24:

|  | missForest | condexp | SoftImpute | ICE |
|---|---|---|---|---|
| picked on dist_score | 18 | 0 | 3 | 3 |
| picked on sw_score | 16 | 0 | 4 | 4 |
| picked on impute_score | 21 | 0 | 0 | 3 |

## 4. Shuffled-truth control, no call

Each column's truths permuted among its scored cells (E182): every column's distribution is right and every row is wrong, so `dist_score` is 0, except on a fold where mean/mode is itself perfect on every column of a kind. Median over variants of the per-variant mean.

### Block 1

| score | fill | all | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|---|---|
| dist_score | B2 | 0.3284 | 0.2289 | 0.2447 | 0.3727 | 0.5055 |
| dist_score | best strong classic, picked on the score read | 0.2995 | 0.2426 | 0.2451 | 0.3038 | 0.4490 |
| dist_score | best strong classic, picked on impute_score | 0.3658 | 0.2636 | 0.2598 | 0.3930 | 0.6941 |
| dist_score | control: shuffled truth | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| sw_score | B2 | 0.4620 | 0.4113 | 0.3784 | 0.4891 | 0.5473 |
| sw_score | best strong classic, picked on the score read | 0.4352 | 0.4340 | 0.3923 | 0.4184 | 0.5512 |
| sw_score | best strong classic, picked on impute_score | 0.4860 | 0.4340 | 0.4057 | 0.4691 | 0.8128 |
| sw_score | control: shuffled truth | 0.4793 | 0.7561 | 0.5350 | 0.3766 | 0.2685 |

The control's `sw_score` reaches E182's floor of 0.1 on 47 of 48 variants; below it: splice_80nan.

### Block 2

| score | fill | all | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|---|---|
| dist_score | B2 | 0.2629 | 0.1939 | 0.2177 | 0.2785 | 0.4440 |
| dist_score | best strong classic, picked on the score read | 0.2529 | 0.2024 | 0.2016 | 0.2529 | 0.4142 |
| dist_score | best strong classic, picked on impute_score | 0.2775 | 0.2181 | 0.2404 | 0.2870 | 0.5201 |
| dist_score | control: shuffled truth | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| sw_score | B2 | 0.3996 | 0.2795 | 0.3155 | 0.4060 | 0.5557 |
| sw_score | best strong classic, picked on the score read | 0.3834 | 0.3342 | 0.3047 | 0.3690 | 0.5284 |
| sw_score | best strong classic, picked on impute_score | 0.4187 | 0.3419 | 0.3642 | 0.4187 | 0.6714 |
| sw_score | control: shuffled truth | 0.5861 | 0.8415 | 0.6747 | 0.5378 | 0.3975 |

The control's `sw_score` reaches E182's floor of 0.1 on 16 of 16 variants; below it: none.

### Block 3

| score | fill | all | marf_60nan | probit_60nan |
|---|---|---|---|---|
| dist_score | B2 | 0.2407 | 0.2050 | 0.3221 |
| dist_score | best strong classic, picked on the score read | 0.2960 | 0.2495 | 0.3904 |
| dist_score | best strong classic, picked on impute_score | 0.3030 | 0.2565 | 0.3904 |
| dist_score | control: shuffled truth | 0.0000 | 0.0000 | 0.0000 |
| sw_score | B2 | 0.3427 | 0.2362 | 0.4369 |
| sw_score | best strong classic, picked on the score read | 0.3942 | 0.3196 | 0.4713 |
| sw_score | best strong classic, picked on impute_score | 0.3942 | 0.3196 | 0.4947 |
| sw_score | control: shuffled truth | 0.4623 | 0.5622 | 0.3921 |

The control's `sw_score` reaches E182's floor of 0.1 on 8 of 8 variants; below it: none.

## 5. Block 2, impute_score against `bar` and `strong_live`, no call

Both picked per run on `impute_score`, as in E236; here the gap is E236's, a ratio of paired means.

| B2 against | median gap | NB 1/4 | NB 2/7 | old t | 20nan: gap · NB 1/4 | 40nan: gap · NB 1/4 | 60nan: gap · NB 1/4 | 80nan: gap · NB 1/4 |
|---|---|---|---|---|---|---|---|---|
| `bar` | -6.8% | 14 / 2 / 0 | 14 / 2 / 0 | 16 / 0 / 0 | -7.9% · 3 / 1 / 0 | -9.8% · 4 / 0 / 0 | -7.1% · 4 / 0 / 0 | -3.4% · 3 / 1 / 0 |
| `strong_live` | -2.7% | 8 / 7 / 1 | 8 / 7 / 1 | 9 / 3 / 4 | -3.0% · 2 / 2 / 0 | -6.4% · 2 / 2 / 0 | -4.5% · 2 / 2 / 0 | +0.2% · 2 / 1 / 1 |

## 6. Per variant: means, gap, NB 1/4 call, and the opponent on seeds 7001, 7002, 7003

### Block 1

| variant | dist_score: B2 · opponent · gap | sw_score: B2 · opponent · gap | opponent on dist_score | opponent on sw_score |
|---|---|---|---|---|
| churn_20nan | 0.5840 · 0.3787 · +54.3% (worse) | 0.6247 · 0.5676 · +10.1% (worse) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| churn_40nan | 0.6589 · 0.5130 · +28.5% (worse) | 0.6903 · 0.5617 · +22.9% (worse) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| churn_60nan | 0.7325 · 0.5167 · +42.5% (worse) | 0.7645 · 0.6465 · +18.5% (worse) | missForest, missForest, missForest | missForest, missForest, ICE |
| churn_80nan | 0.7986 · 0.5198 · +54.2% (worse) | 0.8647 · 0.6438 · +34.7% (worse) | missForest, missForest, missForest | missForest, missForest, missForest |
| climate-model-simulation-crashes_20nan | 0.9375 · 0.4256 · +121.2% (worse) | 1.0059 · 0.9921 · +1.4% (none) | SoftImpute, SoftImpute, SoftImpute | missForest, missForest, missForest |
| climate-model-simulation-crashes_40nan | 0.9054 · 0.3731 · +143.1% (worse) | 0.9934 · 0.7439 · +33.7% (worse) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| climate-model-simulation-crashes_60nan | 0.9177 · 0.4265 · +116.9% (worse) | 0.9940 · 0.6493 · +53.4% (worse) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| climate-model-simulation-crashes_80nan | 0.8880 · 0.5182 · +72.2% (worse) | 0.9627 · 0.6613 · +45.9% (worse) | SoftImpute, SoftImpute, missForest | SoftImpute, SoftImpute, SoftImpute |
| cmc_20nan | 0.4682 · 0.3365 · +39.8% (worse) | 0.6132 · 0.5247 · +17.2% (worse) | missForest, missForest, missForest | missForest, missForest, missForest |
| cmc_40nan | 0.5066 · 0.2979 · +73.7% (worse) | 0.6097 · 0.4602 · +33.0% (worse) | ICE, ICE, ICE | ICE, ICE, ICE |
| cmc_60nan | 0.5355 · 0.3787 · +43.0% (worse) | 0.6057 · 0.5163 · +17.5% (none) | ICE, ICE, ICE | ICE, ICE, ICE |
| cmc_80nan | 0.7399 · 0.6769 · +10.2% (none) | 0.7277 · 0.7553 · -3.1% (none) | ICE, missForest, missForest | ICE, missForest, missForest |
| diabetes_20nan | 0.5234 · 0.4379 · +20.0% (worse) | 0.7709 · 0.7860 · -1.8% (none) | SoftImpute, SoftImpute, SoftImpute | missForest, SoftImpute, SoftImpute |
| diabetes_40nan | 0.5527 · 0.3928 · +41.3% (worse) | 0.7636 · 0.6377 · +20.0% (worse) | SoftImpute, ICE, ICE | SoftImpute, SoftImpute, SoftImpute |
| diabetes_60nan | 0.6883 · 0.4794 · +44.8% (worse) | 0.8288 · 0.6742 · +23.6% (worse) | missForest, missForest, missForest | missForest, missForest, missForest |
| diabetes_80nan | 0.7903 · 0.5284 · +49.7% (worse) | 0.8642 · 0.7145 · +20.9% (none) | missForest, missForest, missForest | missForest, missForest, missForest |
| mfeat-zernike_20nan | 0.1096 · 0.1160 · -5.3% (none) | 0.2729 · 0.2909 · -6.2% (better) | ICE, ICE, ICE | ICE, ICE, ICE |
| mfeat-zernike_40nan | 0.1267 · 0.1143 · +10.8% (worse) | 0.2434 · 0.2606 · -6.6% (better) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| mfeat-zernike_60nan | 0.1855 · 0.1348 · +37.8% (worse) | 0.2948 · 0.2531 · +16.6% (worse) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| mfeat-zernike_80nan | 0.2974 · 0.2624 · +13.8% (none) | 0.4104 · 0.3457 · +19.2% (worse) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| segment_20nan | 0.1958 · 0.1945 · +0.6% (none) | 0.3091 · 0.3264 · -5.3% (none) | missForest, missForest, missForest | missForest, missForest, missForest |
| segment_40nan | 0.2116 · 0.1984 · +7.2% (none) | 0.3012 · 0.3112 · -3.1% (none) | missForest, missForest, missForest | missForest, missForest, missForest |
| segment_60nan | 0.2208 · 0.2859 · -22.1% (better) | 0.3165 · 0.4067 · -22.2% (better) | missForest, missForest, missForest | missForest, SoftImpute, missForest |
| segment_80nan | 0.2953 · 0.4001 · -26.0% (better) | 0.3719 · 0.5466 · -31.8% (better) | missForest, missForest, missForest | missForest, missForest, missForest |
| splice_20nan | 0.2096 · 0.1214 · +72.7% (worse) | 0.3486 · 0.2975 · +17.2% (worse) | ICE, ICE, ICE | ICE, ICE, ICE |
| splice_40nan | 0.2589 · 0.0935 · +178.7% (worse) | 0.3232 · 0.1904 · +69.8% (worse) | ICE, ICE, ICE | ICE, ICE, ICE |
| splice_60nan | 0.5797 · 0.0914 · +534.7% (worse) | 0.5961 · 0.1514 · +293.8% (worse) | ICE, ICE, ICE | ICE, ICE, ICE |
| splice_80nan | 0.7484 · 0.1268 · +492.1% (worse) | 0.7245 · 0.1553 · +367.0% (worse) | ICE, ICE, ICE | ICE, ICE, ICE |
| steel-plates-fault_20nan | 0.1308 · 0.1734 · -24.4% (better) | 0.2796 · 0.3354 · -16.8% (better) | missForest, missForest, missForest | missForest, missForest, missForest |
| steel-plates-fault_40nan | 0.1615 · 0.2243 · -27.8% (better) | 0.2821 · 0.3831 · -26.9% (better) | missForest, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| steel-plates-fault_60nan | 0.2250 · 0.2516 · -10.4% (none) | 0.3292 · 0.3397 · -3.1% (none) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| steel-plates-fault_80nan | 0.3354 · 0.4095 · -18.3% (better) | 0.4148 · 0.5170 · -19.4% (better) | missForest, missForest, missForest | SoftImpute, SoftImpute, SoftImpute |
| texture_20nan | 0.0426 · 0.0380 · +12.3% (worse) | 0.0764 · 0.0717 · +6.4% (worse) | ICE, ICE, ICE | ICE, ICE, ICE |
| texture_40nan | 0.0384 · 0.0424 · -9.3% (better) | 0.0648 · 0.0717 · -9.5% (better) | missForest, missForest, missForest | missForest, missForest, missForest |
| texture_60nan | 0.0427 · 0.0827 · -48.3% (better) | 0.0702 · 0.1213 · -42.0% (better) | condexp, condexp, condexp | missForest, missForest, missForest |
| texture_80nan | 0.0707 · 0.1044 · -32.3% (better) | 0.1113 · 0.1582 · -29.6% (better) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| tic-tac-toe_20nan | 0.3256 · 0.2788 · +18.0% (none) | 0.4740 · 0.4278 · +11.0% (worse) | ICE, ICE, ICE | ICE, ICE, ICE |
| tic-tac-toe_40nan | 0.3331 · 0.2660 · +26.0% (none) | 0.4351 · 0.3888 · +12.1% (none) | ICE, ICE, ICE | ICE, ICE, ICE |
| tic-tac-toe_60nan | 0.4746 · 0.3216 · +50.9% (none) | 0.5279 · 0.4301 · +23.5% (none) | ICE, ICE, ICE | ICE, ICE, ICE |
| tic-tac-toe_80nan | 0.6156 · 0.5090 · +21.6% (none) | 0.6194 · 0.6122 · +1.5% (none) | ICE, ICE, ICE | ICE, ICE, ICE |
| wall-robot-navigation_20nan | 0.1837 · 0.3011 · -39.0% (better) | 0.2941 · 0.4402 · -33.2% (better) | missForest, missForest, missForest | missForest, missForest, missForest |
| wall-robot-navigation_40nan | 0.2024 · 0.3615 · -44.0% (better) | 0.2758 · 0.3957 · -30.3% (better) | missForest, missForest, missForest | SoftImpute, SoftImpute, SoftImpute |
| wall-robot-navigation_60nan | 0.2446 · 0.4214 · -41.9% (better) | 0.3135 · 0.4805 · -34.7% (better) | missForest, missForest, missForest | missForest, missForest, missForest |
| wall-robot-navigation_80nan | 0.3954 · 0.4886 · -19.0% (better) | 0.4735 · 0.5558 · -14.5% (better) | missForest, missForest, missForest | missForest, missForest, missForest |
| wdbc_20nan | 0.2483 · 0.2064 · +20.4% (worse) | 0.4887 · 0.4435 · +10.3% (worse) | ICE, ICE, ICE | ICE, ICE, ICE |
| wdbc_40nan | 0.2305 · 0.2181 · +6.5% (none) | 0.4335 · 0.4121 · +5.6% (none) | SoftImpute, SoftImpute, SoftImpute | ICE, ICE, ICE |
| wdbc_60nan | 0.2708 · 0.2360 · +15.2% (none) | 0.4504 · 0.3926 · +15.2% (worse) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, condexp |
| wdbc_80nan | 0.3313 · 0.3121 · +6.8% (none) | 0.4751 · 0.4615 · +3.3% (none) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |

### Block 2

| variant | dist_score: B2 · opponent · gap | sw_score: B2 · opponent · gap | opponent on dist_score | opponent on sw_score |
|---|---|---|---|---|
| biodeg_20nan | 0.2780 · 0.2997 · -7.3% (none) | 0.4978 · 0.5417 · -8.2% (better) | missForest, missForest, missForest | missForest, missForest, missForest |
| biodeg_40nan | 0.3055 · 0.3130 · -2.2% (none) | 0.4639 · 0.5147 · -9.8% (better) | missForest, missForest, missForest | missForest, missForest, missForest |
| biodeg_60nan | 0.3624 · 0.3409 · +6.6% (none) | 0.5065 · 0.5078 · -0.2% (none) | missForest, missForest, missForest | missForest, missForest, missForest |
| biodeg_80nan | 0.4859 · 0.4725 · +3.6% (none) | 0.6042 · 0.5936 · +1.7% (none) | missForest, missForest, missForest | SoftImpute, SoftImpute, SoftImpute |
| letter_20nan | 0.1822 · 0.2087 · -12.7% (better) | 0.1910 · 0.2982 · -35.9% (better) | SoftImpute, SoftImpute, SoftImpute | missForest, missForest, missForest |
| letter_40nan | 0.2171 · 0.2027 · +7.1% (worse) | 0.2614 · 0.2461 · +6.2% (worse) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| letter_60nan | 0.3091 · 0.2972 · +4.0% (none) | 0.4117 · 0.3967 · +3.8% (none) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| letter_80nan | 0.5273 · 0.4659 · +13.4% (worse) | 0.6541 · 0.5583 · +17.4% (worse) | missForest, missForest, missForest | missForest, missForest, missForest |
| pendigits_20nan | 0.0843 · 0.1101 · -23.3% (better) | 0.1323 · 0.1832 · -27.8% (better) | missForest, missForest, missForest | missForest, missForest, missForest |
| pendigits_40nan | 0.1080 · 0.1541 · -29.8% (better) | 0.1454 · 0.2395 · -39.2% (better) | missForest, missForest, missForest | missForest, missForest, missForest |
| pendigits_60nan | 0.1685 · 0.2085 · -19.1% (better) | 0.2198 · 0.3187 · -31.0% (better) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| pendigits_80nan | 0.4021 · 0.3626 · +11.8% (none) | 0.5072 · 0.4985 · +2.6% (none) | missForest, missForest, missForest | missForest, missForest, missForest |
| vehicle_20nan | 0.2055 · 0.1961 · +4.9% (none) | 0.3680 · 0.3701 · -0.4% (none) | ICE, ICE, ICE | ICE, ICE, ICE |
| vehicle_40nan | 0.2182 · 0.2005 · +9.1% (none) | 0.3696 · 0.3633 · +2.2% (none) | SoftImpute, SoftImpute, SoftImpute | ICE, SoftImpute, SoftImpute |
| vehicle_60nan | 0.2478 · 0.1871 · +32.4% (worse) | 0.4004 · 0.3412 · +17.3% (worse) | SoftImpute, SoftImpute, SoftImpute | SoftImpute, SoftImpute, SoftImpute |
| vehicle_80nan | 0.2910 · 0.3463 · -15.2% (none) | 0.3989 · 0.4713 · -15.1% (none) | missForest, missForest, SoftImpute | missForest, missForest, SoftImpute |

### Block 3

| variant | dist_score: B2 · opponent · gap | sw_score: B2 · opponent · gap | opponent on dist_score | opponent on sw_score |
|---|---|---|---|---|
| biodeg_marf_60nan | 0.3220 · 0.3620 · -10.8% (none) | 0.4732 · 0.5471 · -13.5% (better) | missForest, missForest, missForest | missForest, missForest, ICE |
| biodeg_probit_60nan | 0.5248 · 0.4793 · +9.5% (worse) | 0.7127 · 0.5343 · +33.7% (worse) | missForest, missForest, missForest | SoftImpute, SoftImpute, SoftImpute |
| letter_marf_60nan | 0.2005 · 0.2847 · -29.4% (better) | 0.1929 · 0.3503 · -44.9% (better) | SoftImpute, SoftImpute, SoftImpute | missForest, missForest, missForest |
| letter_probit_60nan | 0.3732 · 0.4734 · -21.1% (better) | 0.4679 · 0.5771 · -18.9% (better) | missForest, missForest, missForest | missForest, SoftImpute, missForest |
| pendigits_marf_60nan | 0.1049 · 0.1772 · -40.1% (better) | 0.1200 · 0.2278 · -46.9% (better) | missForest, missForest, missForest | missForest, missForest, missForest |
| pendigits_probit_60nan | 0.2105 · 0.3073 · -31.4% (better) | 0.2430 · 0.3799 · -36.0% (better) | missForest, missForest, missForest | missForest, missForest, missForest |
| vehicle_marf_60nan | 0.2095 · 0.2143 · -1.8% (none) | 0.2795 · 0.2888 · -3.0% (none) | ICE, ICE, ICE | ICE, ICE, ICE |
| vehicle_probit_60nan | 0.2709 · 0.2765 · -2.0% (none) | 0.4059 · 0.4084 · -0.7% (none) | missForest, missForest, missForest | missForest, missForest, missForest |
