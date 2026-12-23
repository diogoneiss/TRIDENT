# E253: B2 against GAIN (inductive), Blocks 1–3 (ticket 129)

Read 2026-12-23 03:38 GMT-3 from commit `0f1194003e2f0805c914c8a7342aaa7b43aafddf`, command `scripts/explore/e253_read.py e253 read`, 6 processes.

Induced cells. Gap = (B2 − GAIN (inductive)) / GAIN (inductive) of the paired fold means, negative means B2 lower. Better means lower for impute_score, RMSE, MAE, dist_score and sw_score, higher for macro-F1. NB: Nadeau–Bengio 95% interval at that test/train ratio (1/4 primary, 2/7 the folds' real ratio); old t: plain t interval with every seed agreeing. Only the lines that start "Block n call" are calls.

**GAIN (inductive) is fitted on the fold's training rows only, as B2 is.** `GainImputation` of hyperimpute 0.1.17 with `loss_alpha` 100, which the stock class drops. Test values outside the training range enter unclipped. No table or seed here is fresh for B2.

## Coverage

| block | GAIN (inductive): items ended | folds ok | folds failed | CSVs with their fills | B2 runs with ledgers |
|---|---|---|---|---|---|
| 1 | 144 / 144 | 720 / 720 | 0 | 144 / 144 | 144 / 144 (`e237-b1-b2`) |
| 2 | 48 / 48 | 240 / 240 | 0 | 48 / 48 | 48 / 48 (`e236-b2-b2`) |
| 3 | 24 / 24 | 120 / 120 | 0 | 24 / 24 | 24 / 24 (`e237-b3-b2`) |

For Holm, HyperImpute (transductive) on Block 1 (E242, already read):

| block | HyperImpute (transductive): items ended | folds ok | folds failed | CSVs with their fills | B2 runs with ledgers |
|---|---|---|---|---|---|
| 1 | 144 / 144 | 720 / 720 | 0 | 144 / 144 | 144 / 144 (`e237-b1-b2`) |

# The read

## Block 1: 48 of 48 variants read

**Block 1 call, B2 against GAIN (inductive): B2 AHEAD.** Two-sided Wilcoxon over 12 tables: p 0.000488, Holm's adjusted p 0.000977, median table gap -24.2%. Beside, no call: 5p 0.00244, descriptive; better / none / worse 44 / 4 / 0.

**Block 1 call, B2 against HyperImpute (transductive), final: NO CALL.** Two-sided Wilcoxon over 12 tables: p 0.0522, Holm's adjusted p 0.0522, median table gap -5.7%. Beside, no call: 5p 0.261, descriptive. Computed again from E242's files.

Rule: Holm over this batch's opponents, HyperImpute (transductive) and GAIN (inductive). B2 ahead or behind when the adjusted p < 0.05; no call otherwise.

### 1.1 Interval rules, better / none / worse (NB 1/4 is primary): B2 against GAIN (inductive)

| NB 1/4 | NB 2/7 | old t |
|---|---|---|
| 44 / 4 / 0 | 44 / 4 / 0 | 48 / 0 / 0 |

### 1.2 Median gap · better / none / worse, by level: B2 against GAIN (inductive)

| measure | all | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|---|
| impute_score | -21.8% · 44 / 4 / 0 | -22.4% · 12 / 0 / 0 | -23.0% · 12 / 0 / 0 | -22.5% · 10 / 2 / 0 | -18.3% · 10 / 2 / 0 |
| RMSE (z) | -24.1% · 37 / 3 / 0 | -26.1% · 10 / 0 / 0 | -24.1% · 10 / 0 / 0 | -25.2% · 8 / 2 / 0 | -23.9% · 9 / 1 / 0 |
| MAE (z) | -32.1% · 38 / 2 / 0 | -38.1% · 10 / 0 / 0 | -39.0% · 10 / 0 / 0 | -39.0% · 9 / 1 / 0 | -30.1% · 9 / 1 / 0 |
| macro-F1 | +14.5% · 10 / 5 / 1 | +15.4% · 3 / 1 / 0 | +18.3% · 4 / 0 / 0 | +14.3% · 2 / 2 / 0 | +5.9% · 1 / 2 / 1 |
| dist_score | -42.1% · 34 / 9 / 5 | -34.9% · 9 / 2 / 1 | -45.7% · 10 / 1 / 1 | -41.2% · 8 / 2 / 2 | -45.9% · 7 / 4 / 1 |
| sw_score | -42.9% · 33 / 13 / 2 | -31.2% · 9 / 3 / 0 | -39.1% · 10 / 2 / 0 | -44.9% · 7 / 4 / 1 | -49.9% · 7 / 4 / 1 |

### 1.3 Median gap · better / none / worse, by table: B2 against GAIN (inductive)

| table | impute_score | RMSE (z) | MAE (z) | macro-F1 | dist_score | sw_score |
|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | -9.6% · 4 / 0 / 0 | -9.6% · 4 / 0 / 0 | -7.3% · 4 / 0 / 0 | — | +23.8% · 0 / 1 / 3 | -0.2% · 0 / 4 / 0 |
| wall-robot-navigation | -34.0% · 4 / 0 / 0 | -34.0% · 4 / 0 / 0 | -49.0% · 4 / 0 / 0 | — | -73.4% · 4 / 0 / 0 | -69.6% · 4 / 0 / 0 |
| tic-tac-toe | -12.5% · 3 / 1 / 0 | — | — | +17.5% · 2 / 2 / 0 | -19.4% · 1 / 3 / 0 | -16.0% · 1 / 3 / 0 |
| mfeat-zernike | -43.2% · 4 / 0 / 0 | -43.2% · 4 / 0 / 0 | -45.3% · 4 / 0 / 0 | — | -76.4% · 4 / 0 / 0 | -66.3% · 4 / 0 / 0 |
| segment | -25.7% · 4 / 0 / 0 | -25.0% · 4 / 0 / 0 | -44.4% · 4 / 0 / 0 | — | -63.0% · 4 / 0 / 0 | -59.9% · 4 / 0 / 0 |
| cmc | -18.9% · 4 / 0 / 0 | -17.3% · 4 / 0 / 0 | -16.8% · 4 / 0 / 0 | +16.9% · 3 / 1 / 0 | -28.7% · 3 / 1 / 0 | -26.1% · 3 / 1 / 0 |
| steel-plates-fault | -36.5% · 4 / 0 / 0 | -31.5% · 4 / 0 / 0 | -50.9% · 4 / 0 / 0 | — | -72.0% · 4 / 0 / 0 | -66.5% · 4 / 0 / 0 |
| wdbc | -21.8% · 3 / 1 / 0 | -21.6% · 3 / 1 / 0 | -25.7% · 4 / 0 / 0 | — | -48.8% · 4 / 0 / 0 | -38.9% · 3 / 1 / 0 |
| texture | -51.1% · 4 / 0 / 0 | -51.2% · 4 / 0 / 0 | -51.3% · 4 / 0 / 0 | — | -76.4% · 4 / 0 / 0 | -73.8% · 4 / 0 / 0 |
| churn | -26.3% · 4 / 0 / 0 | -28.2% · 4 / 0 / 0 | -32.5% · 4 / 0 / 0 | +12.7% · 3 / 1 / 0 | -32.2% · 4 / 0 / 0 | -42.9% · 4 / 0 / 0 |
| diabetes | -9.0% · 2 / 2 / 0 | -9.0% · 2 / 2 / 0 | -10.5% · 2 / 2 / 0 | — | -19.3% · 2 / 2 / 0 | -18.7% · 2 / 2 / 0 |
| splice | -5.2% · 4 / 0 / 0 | — | — | -2.9% · 2 / 1 / 1 | +35.4% · 0 / 2 / 2 | +29.2% · 0 / 2 / 2 |

### 1.4 Per variant, impute_score: B2 against GAIN (inductive)

| variant | fold pairs | B2 | GAIN (inductive) | gap | difference, NB 1/4 95% | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes_20nan | 15 | 1.0112 | 1.1397 | -11.3% | -0.1285 [-0.1787, -0.0783] | better | better | better |
| climate-model-simulation-crashes_40nan | 15 | 1.0160 | 1.0964 | -7.3% | -0.0804 [-0.1282, -0.0326] | better | better | better |
| climate-model-simulation-crashes_60nan | 15 | 1.0138 | 1.1012 | -7.9% | -0.0873 [-0.1129, -0.0618] | better | better | better |
| climate-model-simulation-crashes_80nan | 15 | 1.0249 | 1.2133 | -15.5% | -0.1884 [-0.2702, -0.1066] | better | better | better |
| wall-robot-navigation_20nan | 15 | 0.5763 | 1.0081 | -42.8% | -0.4318 [-0.4511, -0.4124] | better | better | better |
| wall-robot-navigation_40nan | 15 | 0.6286 | 1.0142 | -38.0% | -0.3856 [-0.4043, -0.3670] | better | better | better |
| wall-robot-navigation_60nan | 15 | 0.7116 | 1.0172 | -30.0% | -0.3056 [-0.3217, -0.2894] | better | better | better |
| wall-robot-navigation_80nan | 15 | 0.8820 | 1.0874 | -18.9% | -0.2054 [-0.2692, -0.1416] | better | better | better |
| tic-tac-toe_20nan | 15 | 0.7062 | 0.9262 | -23.8% | -0.2200 [-0.2684, -0.1717] | better | better | better |
| tic-tac-toe_40nan | 15 | 0.8795 | 1.0309 | -14.7% | -0.1515 [-0.2078, -0.0951] | better | better | better |
| tic-tac-toe_60nan | 15 | 0.9891 | 1.1029 | -10.3% | -0.1137 [-0.2025, -0.0249] | better | better | better |
| tic-tac-toe_80nan | 15 | 1.0411 | 1.0859 | -4.1% | -0.0448 [-0.0927, +0.0031] | none | none | better |
| mfeat-zernike_20nan | 15 | 0.2988 | 0.6259 | -52.3% | -0.3271 [-0.3477, -0.3065] | better | better | better |
| mfeat-zernike_40nan | 15 | 0.4040 | 0.7325 | -44.8% | -0.3285 [-0.3471, -0.3098] | better | better | better |
| mfeat-zernike_60nan | 15 | 0.5503 | 0.9430 | -41.7% | -0.3928 [-0.4509, -0.3347] | better | better | better |
| mfeat-zernike_80nan | 15 | 0.7948 | 1.1460 | -30.6% | -0.3512 [-0.4451, -0.2573] | better | better | better |
| segment_20nan | 15 | 0.5354 | 0.7823 | -31.6% | -0.2469 [-0.3218, -0.1719] | better | better | better |
| segment_40nan | 15 | 0.5653 | 0.7919 | -28.6% | -0.2266 [-0.3402, -0.1131] | better | better | better |
| segment_60nan | 15 | 0.6824 | 0.8844 | -22.8% | -0.2020 [-0.2995, -0.1045] | better | better | better |
| segment_80nan | 15 | 0.8303 | 1.0077 | -17.6% | -0.1775 [-0.2968, -0.0582] | better | better | better |
| cmc_20nan | 15 | 0.8950 | 1.0848 | -17.5% | -0.1897 [-0.2471, -0.1324] | better | better | better |
| cmc_40nan | 15 | 0.9280 | 1.1641 | -20.3% | -0.2361 [-0.3178, -0.1544] | better | better | better |
| cmc_60nan | 15 | 0.9708 | 1.2178 | -20.3% | -0.2470 [-0.3619, -0.1322] | better | better | better |
| cmc_80nan | 15 | 1.0321 | 1.1691 | -11.7% | -0.1370 [-0.2345, -0.0396] | better | better | better |
| steel-plates-fault_20nan | 15 | 0.4410 | 0.7151 | -38.3% | -0.2741 [-0.4153, -0.1330] | better | better | better |
| steel-plates-fault_40nan | 15 | 0.5496 | 0.7934 | -30.7% | -0.2438 [-0.3898, -0.0978] | better | better | better |
| steel-plates-fault_60nan | 15 | 0.6648 | 1.0238 | -35.1% | -0.3590 [-0.6130, -0.1051] | better | better | better |
| steel-plates-fault_80nan | 15 | 0.8224 | 1.3252 | -37.9% | -0.5028 [-0.7485, -0.2571] | better | better | better |
| wdbc_20nan | 15 | 0.4923 | 0.6229 | -21.0% | -0.1306 [-0.1729, -0.0883] | better | better | better |
| wdbc_40nan | 15 | 0.5450 | 0.6931 | -21.4% | -0.1481 [-0.1757, -0.1205] | better | better | better |
| wdbc_60nan | 15 | 0.6600 | 0.8476 | -22.1% | -0.1876 [-0.4090, +0.0338] | none | none | better |
| wdbc_80nan | 15 | 0.8386 | 1.1797 | -28.9% | -0.3411 [-0.4631, -0.2191] | better | better | better |
| texture_20nan | 15 | 0.1158 | 0.2282 | -49.2% | -0.1124 [-0.1212, -0.1035] | better | better | better |
| texture_40nan | 15 | 0.1353 | 0.2660 | -49.1% | -0.1306 [-0.1468, -0.1145] | better | better | better |
| texture_60nan | 15 | 0.1742 | 0.4826 | -63.9% | -0.3084 [-0.3942, -0.2225] | better | better | better |
| texture_80nan | 15 | 0.2885 | 0.6143 | -53.0% | -0.3258 [-0.4015, -0.2501] | better | better | better |
| churn_20nan | 15 | 0.7703 | 0.9386 | -17.9% | -0.1684 [-0.2491, -0.0877] | better | better | better |
| churn_40nan | 15 | 0.8462 | 1.1221 | -24.6% | -0.2758 [-0.3728, -0.1789] | better | better | better |
| churn_60nan | 15 | 0.9104 | 1.2634 | -27.9% | -0.3531 [-0.4406, -0.2656] | better | better | better |
| churn_80nan | 15 | 0.9892 | 1.4001 | -29.4% | -0.4109 [-0.6292, -0.1927] | better | better | better |
| diabetes_20nan | 15 | 0.8925 | 0.9875 | -9.6% | -0.0950 [-0.1602, -0.0299] | better | better | better |
| diabetes_40nan | 15 | 0.9443 | 1.0315 | -8.5% | -0.0872 [-0.1443, -0.0301] | better | better | better |
| diabetes_60nan | 15 | 0.9940 | 1.0767 | -7.7% | -0.0827 [-0.2007, +0.0352] | none | none | better |
| diabetes_80nan | 15 | 1.0410 | 1.1738 | -11.3% | -0.1328 [-0.2802, +0.0146] | none | none | better |
| splice_20nan | 15 | 0.8834 | 0.9650 | -8.5% | -0.0816 [-0.0998, -0.0634] | better | better | better |
| splice_40nan | 15 | 0.9280 | 0.9999 | -7.2% | -0.0719 [-0.0833, -0.0606] | better | better | better |
| splice_60nan | 15 | 0.9943 | 1.0228 | -2.8% | -0.0285 [-0.0472, -0.0097] | better | better | better |
| splice_80nan | 15 | 1.0099 | 1.0430 | -3.2% | -0.0331 [-0.0416, -0.0246] | better | better | better |

## Block 2: 16 of 16 variants read

**Block 2 call, B2 against GAIN (inductive): SUPPORTED.** Better / none / worse 16 / 0 / 0 of 16.

Rule: supported with better on at least half and worse on at most 1; refuted with worse on more than better; mixed otherwise.

### 2.1 Interval rules, better / none / worse (NB 1/4 is primary): B2 against GAIN (inductive)

| NB 1/4 | NB 2/7 | old t |
|---|---|---|
| 16 / 0 / 0 | 16 / 0 / 0 | 16 / 0 / 0 |

### 2.2 Median gap · better / none / worse, by level: B2 against GAIN (inductive)

| measure | all | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|---|
| impute_score | -30.5% · 16 / 0 / 0 | -42.7% · 4 / 0 / 0 | -34.0% · 4 / 0 / 0 | -30.0% · 4 / 0 / 0 | -26.9% · 4 / 0 / 0 |
| RMSE (z) | -30.3% · 16 / 0 / 0 | -42.8% · 4 / 0 / 0 | -33.8% · 4 / 0 / 0 | -29.9% · 4 / 0 / 0 | -26.8% · 4 / 0 / 0 |
| MAE (z) | -35.5% · 16 / 0 / 0 | -47.3% · 4 / 0 / 0 | -40.8% · 4 / 0 / 0 | -35.1% · 4 / 0 / 0 | -29.8% · 4 / 0 / 0 |
| macro-F1 | — | — | — | — | — |
| dist_score | -61.9% · 16 / 0 / 0 | -67.5% · 4 / 0 / 0 | -65.2% · 4 / 0 / 0 | -63.3% · 4 / 0 / 0 | -54.7% · 4 / 0 / 0 |
| sw_score | -55.0% · 16 / 0 / 0 | -61.2% · 4 / 0 / 0 | -57.9% · 4 / 0 / 0 | -57.3% · 4 / 0 / 0 | -54.8% · 4 / 0 / 0 |

### 2.3 Median gap · better / none / worse, by table: B2 against GAIN (inductive)

| table | impute_score | RMSE (z) | MAE (z) | macro-F1 | dist_score | sw_score |
|---|---|---|---|---|---|---|
| pendigits | -46.7% · 4 / 0 / 0 | -46.7% · 4 / 0 / 0 | -55.6% · 4 / 0 / 0 | — | -81.9% · 4 / 0 / 0 | -79.7% · 4 / 0 / 0 |
| letter | -35.5% · 4 / 0 / 0 | -35.4% · 4 / 0 / 0 | -37.8% · 4 / 0 / 0 | — | -65.5% · 4 / 0 / 0 | -63.8% · 4 / 0 / 0 |
| vehicle | -26.1% · 4 / 0 / 0 | -25.5% · 4 / 0 / 0 | -37.5% · 4 / 0 / 0 | — | -61.9% · 4 / 0 / 0 | -51.4% · 4 / 0 / 0 |
| biodeg | -24.5% · 4 / 0 / 0 | -21.9% · 4 / 0 / 0 | -32.7% · 4 / 0 / 0 | — | -45.9% · 4 / 0 / 0 | -46.5% · 4 / 0 / 0 |

### 2.4 Per variant, impute_score: B2 against GAIN (inductive)

| variant | fold pairs | B2 | GAIN (inductive) | gap | difference, NB 1/4 95% | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| pendigits_20nan | 15 | 0.3207 | 0.7928 | -59.6% | -0.4722 [-0.5144, -0.4300] | better | better | better |
| pendigits_40nan | 15 | 0.4138 | 0.8737 | -52.6% | -0.4599 [-0.4939, -0.4259] | better | better | better |
| pendigits_60nan | 15 | 0.5703 | 0.9635 | -40.8% | -0.3933 [-0.4199, -0.3666] | better | better | better |
| pendigits_80nan | 15 | 0.8164 | 1.1458 | -28.8% | -0.3295 [-0.4743, -0.1846] | better | better | better |
| letter_20nan | 15 | 0.4495 | 0.8664 | -48.1% | -0.4169 [-0.4457, -0.3881] | better | better | better |
| letter_40nan | 15 | 0.5530 | 0.9031 | -38.8% | -0.3501 [-0.3844, -0.3157] | better | better | better |
| letter_60nan | 15 | 0.7107 | 1.0421 | -31.8% | -0.3313 [-0.4717, -0.1909] | better | better | better |
| letter_80nan | 15 | 0.8849 | 1.3041 | -32.1% | -0.4191 [-0.6463, -0.1919] | better | better | better |
| vehicle_20nan | 15 | 0.4353 | 0.6949 | -37.4% | -0.2596 [-0.3032, -0.2161] | better | better | better |
| vehicle_40nan | 15 | 0.5473 | 0.7727 | -29.2% | -0.2254 [-0.2977, -0.1531] | better | better | better |
| vehicle_60nan | 15 | 0.6867 | 0.8926 | -23.1% | -0.2060 [-0.2898, -0.1221] | better | better | better |
| vehicle_80nan | 15 | 0.8038 | 0.9636 | -16.6% | -0.1598 [-0.2483, -0.0714] | better | better | better |
| biodeg_20nan | 15 | 0.6019 | 0.7915 | -24.0% | -0.1896 [-0.3014, -0.0778] | better | better | better |
| biodeg_40nan | 15 | 0.6824 | 0.8562 | -20.3% | -0.1738 [-0.2600, -0.0876] | better | better | better |
| biodeg_60nan | 15 | 0.7832 | 1.0900 | -28.2% | -0.3068 [-0.4520, -0.1617] | better | better | better |
| biodeg_80nan | 15 | 0.9454 | 1.2598 | -25.0% | -0.3145 [-0.5055, -0.1234] | better | better | better |

## Block 3: 8 of 8 variants read

**Block 3 call, B2 against GAIN (inductive): SUPPORTED.** Better / none / worse 8 / 0 / 0 of 8.

Rule: supported with better on at least half and worse on at most 1; refuted with worse on more than better; mixed otherwise.

Beside, no call, better / none / worse against GAIN (inductive): MAR (`marf_60nan`) 4 / 0 / 0, MNAR (`probit_60nan`) 4 / 0 / 0.

### 3.1 Interval rules, better / none / worse (NB 1/4 is primary): B2 against GAIN (inductive)

| NB 1/4 | NB 2/7 | old t |
|---|---|---|
| 8 / 0 / 0 | 8 / 0 / 0 | 8 / 0 / 0 |

### 3.2 Median gap · better / none / worse, by level: B2 against GAIN (inductive)

| measure | all | marf_60nan | probit_60nan |
|---|---|---|---|
| impute_score | -34.3% · 8 / 0 / 0 | -35.3% · 4 / 0 / 0 | -34.3% · 4 / 0 / 0 |
| RMSE (z) | -34.0% · 8 / 0 / 0 | -35.2% · 4 / 0 / 0 | -34.0% · 4 / 0 / 0 |
| MAE (z) | -40.3% · 8 / 0 / 0 | -39.3% · 4 / 0 / 0 | -43.3% · 4 / 0 / 0 |
| macro-F1 | — | — | — |
| dist_score | -64.0% · 8 / 0 / 0 | -63.4% · 4 / 0 / 0 | -64.0% · 4 / 0 / 0 |
| sw_score | -56.1% · 8 / 0 / 0 | -63.0% · 4 / 0 / 0 | -56.1% · 4 / 0 / 0 |

### 3.3 Median gap · better / none / worse, by table: B2 against GAIN (inductive)

| table | impute_score | RMSE (z) | MAE (z) | macro-F1 | dist_score | sw_score |
|---|---|---|---|---|---|---|
| pendigits | -48.5% · 2 / 0 / 0 | -48.5% · 2 / 0 / 0 | -56.7% · 2 / 0 / 0 | — | -79.5% · 2 / 0 / 0 | -78.7% · 2 / 0 / 0 |
| letter | -37.2% · 2 / 0 / 0 | -37.2% · 2 / 0 / 0 | -40.3% · 2 / 0 / 0 | — | -64.2% · 2 / 0 / 0 | -64.4% · 2 / 0 / 0 |
| vehicle | -31.5% · 2 / 0 / 0 | -31.1% · 2 / 0 / 0 | -41.1% · 2 / 0 / 0 | — | -63.2% · 2 / 0 / 0 | -54.7% · 2 / 0 / 0 |
| biodeg | -23.4% · 2 / 0 / 0 | -23.0% · 2 / 0 / 0 | -35.3% · 2 / 0 / 0 | — | -44.7% · 2 / 0 / 0 | -38.6% · 2 / 0 / 0 |

### 3.4 Per variant, impute_score: B2 against GAIN (inductive)

| variant | fold pairs | B2 | GAIN (inductive) | gap | difference, NB 1/4 95% | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| pendigits_marf_60nan | 15 | 0.3851 | 0.7946 | -51.5% | -0.4095 [-0.4579, -0.3610] | better | better | better |
| pendigits_probit_60nan | 15 | 0.5228 | 0.9592 | -45.5% | -0.4364 [-0.5031, -0.3698] | better | better | better |
| letter_marf_60nan | 15 | 0.5157 | 0.8545 | -39.6% | -0.3388 [-0.3592, -0.3184] | better | better | better |
| letter_probit_60nan | 15 | 0.6927 | 1.0632 | -34.8% | -0.3704 [-0.4668, -0.2741] | better | better | better |
| vehicle_marf_60nan | 15 | 0.4966 | 0.7012 | -29.2% | -0.2046 [-0.2736, -0.1356] | better | better | better |
| vehicle_probit_60nan | 15 | 0.6364 | 0.9605 | -33.7% | -0.3241 [-0.4116, -0.2366] | better | better | better |
| biodeg_marf_60nan | 15 | 0.6861 | 0.9928 | -30.9% | -0.3067 [-0.4176, -0.1959] | better | better | better |
| biodeg_probit_60nan | 15 | 0.9113 | 1.0836 | -15.9% | -0.1723 [-0.2947, -0.0498] | better | better | better |

## Beside, no call: how GAIN (inductive) ran (ok folds)

`loss_alpha` was 100 on every ok fold. Held values: test values of a numerical column constant in training, shown to the network as that constant. Out of range: the largest absolute test input after min–max scaling, where training spans 0 to 1; a value below the training minimum by less than one range is not seen by it.

| block | table | folds | median seconds | most seconds | most peak MB | held values | folds with one | folds with an input over 1 | folds with an input over 3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | climate-model-simulation-crashes | 60 | 14.2 | 16.4 | 450 | 0 | 0 | 60 | 0 |
| 1 | wall-robot-navigation | 60 | 15.4 | 19.1 | 455 | 0 | 0 | 36 | 0 |
| 1 | tic-tac-toe | 60 | 22.1 | 27.3 | 450 | 0 | 0 | 0 | 0 |
| 1 | mfeat-zernike | 60 | 21.7 | 36.1 | 454 | 0 | 0 | 60 | 0 |
| 1 | segment | 60 | 20.0 | 26.5 | 451 | 0 | 0 | 59 | 1 |
| 1 | cmc | 60 | 14.8 | 18.2 | 450 | 0 | 0 | 10 | 0 |
| 1 | steel-plates-fault | 60 | 16.6 | 23.9 | 451 | 0 | 0 | 58 | 12 |
| 1 | wdbc | 60 | 19.6 | 21.4 | 450 | 0 | 0 | 60 | 4 |
| 1 | texture | 60 | 18.2 | 24.9 | 458 | 0 | 0 | 59 | 0 |
| 1 | churn | 60 | 21.2 | 28.4 | 454 | 0 | 0 | 58 | 0 |
| 1 | diabetes | 60 | 15.9 | 20.9 | 449 | 0 | 0 | 54 | 0 |
| 1 | splice | 60 | 160.2 | 189.3 | 481 | 0 | 0 | 0 | 0 |
| 2 | pendigits | 60 | 18.3 | 22.0 | 456 | 0 | 0 | 0 | 0 |
| 2 | letter | 60 | 18.9 | 29.6 | 463 | 0 | 0 | 28 | 0 |
| 2 | vehicle | 60 | 16.9 | 18.7 | 450 | 0 | 0 | 56 | 2 |
| 2 | biodeg | 60 | 21.5 | 35.0 | 451 | 4 | 2 | 60 | 7 |
| 3 | pendigits | 30 | 17.5 | 19.6 | 456 | 0 | 0 | 0 | 0 |
| 3 | letter | 30 | 18.9 | 25.8 | 461 | 0 | 0 | 17 | 0 |
| 3 | vehicle | 30 | 15.9 | 17.8 | 450 | 0 | 0 | 30 | 4 |
| 3 | biodeg | 30 | 21.5 | 31.0 | 451 | 7 | 6 | 30 | 5 |
