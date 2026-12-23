# E242: B2 against HyperImpute (transductive), Blocks 1–3 (ticket 123)

Read 2026-12-23 02:52 GMT-3 from commit `e76d6b8cfb3dd1018976946434063f0deffcc9e1`, command `scripts/explore/e242_read.py read`, 10 processes.

Induced cells. Gap = (B2 − HyperImpute (transductive)) / HyperImpute (transductive) of the paired fold means, negative means B2 lower. Better means lower for impute_score, RMSE, MAE, dist_score and sw_score, higher for macro-F1. NB: Nadeau–Bengio 95% interval at that test/train ratio (1/4 primary, 2/7 the folds' real ratio); old t: plain t interval with every seed agreeing. Only the lines that start "Block n call" are calls.

**HyperImpute (transductive) is fitted on the training rows stacked on the test rows, without the label, so it sees the test rows' observed cells; B2 is inductive.** Package defaults of 0.1.17 with two departures: column types from TRIDENT's lists, and the xgboost objective reset counted below. `xgboost-cpu` 3.2.0 stands for `xgboost`. No table or seed here is fresh for B2.

## Coverage

| block | HyperImpute (transductive): items ended | folds ok | folds failed | CSVs with their fills | B2 runs with ledgers |
|---|---|---|---|---|---|
| 1 | 144 / 144 | 720 / 720 | 0 | 144 / 144 | 144 / 144 (`e237-b1-b2`) |
| 2 | 48 / 48 | 240 / 240 | 0 | 48 / 48 | 48 / 48 (`e236-b2-b2`) |
| 3 | 24 / 24 | 120 / 120 | 0 | 24 / 24 | 24 / 24 (`e237-b3-b2`) |

# The read

## Block 1: 48 of 48 variants read

**Block 1 call, B2 against HyperImpute (transductive): NO CALL.** Two-sided Wilcoxon over 12 tables: p 0.0522, 2p 0.104, median table gap -5.7%. Beside, no call: better / none / worse 21 / 20 / 7; 5p 0.261, descriptive.

Rule (amended before the read): Holm over this batch's opponents, HyperImpute (transductive) and GAIN. B2 ahead or behind when 2p < 0.05, whatever GAIN gives; no call when p ≥ 0.05; in between it waits for GAIN.

### 1.1 Interval rules, better / none / worse (NB 1/4 is primary): B2 against HyperImpute (transductive)

| NB 1/4 | NB 2/7 | old t |
|---|---|---|
| 21 / 20 / 7 | 21 / 20 / 7 | 31 / 9 / 8 |

### 1.2 Median gap · better / none / worse, by level: B2 against HyperImpute (transductive)

| measure | all | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|---|
| impute_score | -3.1% · 21 / 20 / 7 | -2.0% · 3 / 6 / 3 | -2.4% · 4 / 6 / 2 | -4.7% · 6 / 5 / 1 | -4.7% · 8 / 3 / 1 |
| RMSE (z) | -4.2% · 19 / 16 / 5 | -1.5% · 2 / 6 / 2 | -2.7% · 3 / 6 / 1 | -6.4% · 6 / 3 / 1 | -6.7% · 8 / 1 / 1 |
| MAE (z) | -2.0% · 13 / 17 / 10 | +0.2% · 2 / 4 / 4 | -1.8% · 1 / 5 / 4 | -4.3% · 4 / 5 / 1 | -8.7% · 6 / 3 / 1 |
| macro-F1 | -3.6% · 0 / 13 / 3 | +2.2% · 0 / 3 / 1 | -1.4% · 0 / 3 / 1 | -3.8% · 0 / 4 / 0 | -7.3% · 0 / 3 / 1 |
| dist_score | +16.0% · 10 / 16 / 22 | +6.2% · 3 / 4 / 5 | +13.7% · 2 / 3 / 7 | +20.4% · 2 / 5 / 5 | +23.7% · 3 / 4 / 5 |
| sw_score | +5.1% · 11 / 17 / 20 | +1.3% · 3 / 4 / 5 | +5.1% · 3 / 4 / 5 | +15.6% · 2 / 4 / 6 | +8.1% · 3 / 5 / 4 |

### 1.3 Median gap · better / none / worse, by table: B2 against HyperImpute (transductive)

| table | impute_score | RMSE (z) | MAE (z) | macro-F1 | dist_score | sw_score |
|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | -5.3% · 2 / 2 / 0 | -5.3% · 2 / 2 / 0 | -4.1% · 2 / 2 / 0 | — | +35.3% · 0 / 1 / 3 | +11.7% · 0 / 1 / 3 |
| wall-robot-navigation | -13.8% · 4 / 0 / 0 | -13.8% · 4 / 0 / 0 | -18.1% · 4 / 0 / 0 | — | -17.5% · 2 / 2 / 0 | -3.7% · 2 / 1 / 1 |
| tic-tac-toe | -7.7% · 2 / 2 / 0 | — | — | +4.3% · 0 / 4 / 0 | +43.2% · 0 / 2 / 2 | +9.8% · 0 / 3 / 1 |
| mfeat-zernike | -0.5% · 0 / 4 / 0 | -0.5% · 0 / 4 / 0 | +12.9% · 0 / 2 / 2 | — | -4.9% · 1 / 2 / 1 | -1.7% · 1 / 2 / 1 |
| segment | -9.2% · 2 / 2 / 0 | -8.9% · 2 / 2 / 0 | -12.9% · 3 / 1 / 0 | — | -20.6% · 3 / 1 / 0 | -21.2% · 4 / 0 / 0 |
| cmc | -8.4% · 2 / 2 / 0 | -10.5% · 3 / 1 / 0 | -8.5% · 2 / 2 / 0 | -5.2% · 0 / 4 / 0 | +51.9% · 0 / 1 / 3 | +23.6% · 0 / 2 / 2 |
| steel-plates-fault | -6.2% · 3 / 1 / 0 | -5.0% · 2 / 2 / 0 | -7.8% · 0 / 3 / 1 | — | -18.1% · 1 / 3 / 0 | -15.6% · 1 / 3 / 0 |
| wdbc | +12.8% · 0 / 0 / 4 | +12.8% · 0 / 0 / 4 | +18.2% · 0 / 0 / 4 | — | +22.9% · 0 / 1 / 3 | +17.3% · 0 / 1 / 3 |
| texture | -4.2% · 2 / 1 / 1 | -4.2% · 2 / 1 / 1 | +7.1% · 1 / 1 / 2 | — | +2.3% · 2 / 0 / 2 | +1.1% · 2 / 0 / 2 |
| churn | -2.9% · 2 / 2 / 0 | -3.3% · 3 / 1 / 0 | +1.3% · 0 / 3 / 1 | +0.2% · 0 / 4 / 0 | +21.4% · 0 / 1 / 3 | +13.7% · 0 / 2 / 2 |
| diabetes | -2.5% · 1 / 3 / 0 | -2.5% · 1 / 3 / 0 | -2.0% · 1 / 3 / 0 | — | +27.3% · 1 / 1 / 2 | +13.5% · 1 / 1 / 2 |
| splice | +2.6% · 1 / 1 / 2 | — | — | -15.6% · 0 / 1 / 3 | +109.3% · 0 / 1 / 3 | +67.2% · 0 / 1 / 3 |

### 1.4 Per variant, impute_score: B2 against HyperImpute (transductive)

| variant | fold pairs | B2 | HyperImpute (transductive) | gap | difference, NB 1/4 95% | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes_20nan | 15 | 1.0112 | 1.0187 | -0.7% | -0.0075 [-0.0182, +0.0032] | none | none | better |
| climate-model-simulation-crashes_40nan | 15 | 1.0160 | 1.0420 | -2.5% | -0.0260 [-0.0592, +0.0072] | none | none | better |
| climate-model-simulation-crashes_60nan | 15 | 1.0138 | 1.1025 | -8.0% | -0.0887 [-0.1095, -0.0679] | better | better | better |
| climate-model-simulation-crashes_80nan | 15 | 1.0249 | 1.2405 | -17.4% | -0.2156 [-0.2781, -0.1531] | better | better | better |
| wall-robot-navigation_20nan | 15 | 0.5763 | 0.6161 | -6.5% | -0.0398 [-0.0551, -0.0245] | better | better | better |
| wall-robot-navigation_40nan | 15 | 0.6286 | 0.7031 | -10.6% | -0.0745 [-0.0882, -0.0608] | better | better | better |
| wall-robot-navigation_60nan | 15 | 0.7116 | 0.8820 | -19.3% | -0.1704 [-0.1877, -0.1532] | better | better | better |
| wall-robot-navigation_80nan | 15 | 0.8820 | 1.0619 | -16.9% | -0.1799 [-0.2421, -0.1177] | better | better | better |
| tic-tac-toe_20nan | 15 | 0.7062 | 0.8664 | -18.5% | -0.1602 [-0.2454, -0.0750] | better | better | better |
| tic-tac-toe_40nan | 15 | 0.8795 | 1.0009 | -12.1% | -0.1214 [-0.1762, -0.0666] | better | better | better |
| tic-tac-toe_60nan | 15 | 0.9891 | 0.9993 | -1.0% | -0.0102 [-0.0657, +0.0454] | none | none | none |
| tic-tac-toe_80nan | 15 | 1.0411 | 1.0756 | -3.2% | -0.0345 [-0.0764, +0.0074] | none | none | better |
| mfeat-zernike_20nan | 15 | 0.2988 | 0.3026 | -1.2% | -0.0038 [-0.0165, +0.0090] | none | none | none |
| mfeat-zernike_40nan | 15 | 0.4040 | 0.3995 | +1.1% | +0.0046 [-0.0078, +0.0170] | none | none | none |
| mfeat-zernike_60nan | 15 | 0.5503 | 0.5580 | -1.4% | -0.0077 [-0.0361, +0.0207] | none | none | none |
| mfeat-zernike_80nan | 15 | 0.7948 | 0.7926 | +0.3% | +0.0022 [-0.0109, +0.0153] | none | none | none |
| segment_20nan | 15 | 0.5354 | 0.6000 | -10.8% | -0.0646 [-0.1118, -0.0174] | better | better | better |
| segment_40nan | 15 | 0.5653 | 0.6358 | -11.1% | -0.0705 [-0.1700, +0.0290] | none | none | better |
| segment_60nan | 15 | 0.6824 | 0.6907 | -1.2% | -0.0083 [-0.0783, +0.0617] | none | none | none |
| segment_80nan | 15 | 0.8303 | 0.8994 | -7.7% | -0.0692 [-0.1152, -0.0231] | better | better | better |
| cmc_20nan | 15 | 0.8950 | 0.9843 | -9.1% | -0.0892 [-0.2136, +0.0352] | none | none | better |
| cmc_40nan | 15 | 0.9280 | 1.0061 | -7.8% | -0.0781 [-0.1380, -0.0183] | better | better | better |
| cmc_60nan | 15 | 0.9708 | 1.1385 | -14.7% | -0.1677 [-0.2250, -0.1103] | better | better | better |
| cmc_80nan | 15 | 1.0321 | 1.0854 | -4.9% | -0.0533 [-0.1276, +0.0209] | none | none | better |
| steel-plates-fault_20nan | 15 | 0.4410 | 0.4689 | -5.9% | -0.0279 [-0.0753, +0.0195] | none | none | better |
| steel-plates-fault_40nan | 15 | 0.5496 | 0.6149 | -10.6% | -0.0654 [-0.1192, -0.0115] | better | better | better |
| steel-plates-fault_60nan | 15 | 0.6648 | 0.7113 | -6.5% | -0.0466 [-0.0855, -0.0076] | better | better | better |
| steel-plates-fault_80nan | 15 | 0.8224 | 0.8616 | -4.6% | -0.0393 [-0.0620, -0.0166] | better | better | better |
| wdbc_20nan | 15 | 0.4923 | 0.4261 | +15.6% | +0.0663 [+0.0266, +0.1059] | worse | worse | worse |
| wdbc_40nan | 15 | 0.5450 | 0.4767 | +14.3% | +0.0683 [+0.0375, +0.0991] | worse | worse | worse |
| wdbc_60nan | 15 | 0.6600 | 0.5927 | +11.3% | +0.0673 [+0.0253, +0.1092] | worse | worse | worse |
| wdbc_80nan | 15 | 0.8386 | 0.7735 | +8.4% | +0.0651 [+0.0223, +0.1079] | worse | worse | worse |
| texture_20nan | 15 | 0.1158 | 0.0944 | +22.7% | +0.0214 [+0.0177, +0.0252] | worse | worse | worse |
| texture_40nan | 15 | 0.1353 | 0.1332 | +1.6% | +0.0022 [-0.0041, +0.0084] | none | none | none |
| texture_60nan | 15 | 0.1742 | 0.1936 | -10.0% | -0.0194 [-0.0277, -0.0112] | better | better | better |
| texture_80nan | 15 | 0.2885 | 0.3497 | -17.5% | -0.0612 [-0.0719, -0.0505] | better | better | better |
| churn_20nan | 15 | 0.7703 | 0.7923 | -2.8% | -0.0221 [-0.0557, +0.0116] | none | none | better |
| churn_40nan | 15 | 0.8462 | 0.8657 | -2.2% | -0.0194 [-0.0392, +0.0004] | none | none | better |
| churn_60nan | 15 | 0.9104 | 1.0107 | -9.9% | -0.1004 [-0.1393, -0.0615] | better | better | better |
| churn_80nan | 15 | 0.9892 | 1.0201 | -3.0% | -0.0309 [-0.0426, -0.0192] | better | better | better |
| diabetes_20nan | 15 | 0.8925 | 0.8861 | +0.7% | +0.0063 [-0.0190, +0.0317] | none | none | none |
| diabetes_40nan | 15 | 0.9443 | 0.9647 | -2.1% | -0.0203 [-0.0996, +0.0590] | none | none | none |
| diabetes_60nan | 15 | 0.9940 | 1.0240 | -2.9% | -0.0301 [-0.0657, +0.0055] | none | none | better |
| diabetes_80nan | 15 | 1.0410 | 1.1076 | -6.0% | -0.0665 [-0.1130, -0.0201] | better | better | better |
| splice_20nan | 15 | 0.8834 | 0.8335 | +6.0% | +0.0499 [+0.0376, +0.0623] | worse | worse | worse |
| splice_40nan | 15 | 0.9280 | 0.8941 | +3.8% | +0.0339 [+0.0239, +0.0440] | worse | worse | worse |
| splice_60nan | 15 | 0.9943 | 0.9800 | +1.5% | +0.0143 [-0.0101, +0.0387] | none | none | worse |
| splice_80nan | 15 | 1.0099 | 1.0202 | -1.0% | -0.0103 [-0.0177, -0.0029] | better | better | better |

## Block 2: 16 of 16 variants read

**Block 2 call, B2 against HyperImpute (transductive): SUPPORTED.** Better / none / worse 8 / 8 / 0 of 16.

Rule: supported with better on at least half and worse on at most 1; refuted with worse on more than better; mixed otherwise.

### 2.1 Interval rules, better / none / worse (NB 1/4 is primary): B2 against HyperImpute (transductive)

| NB 1/4 | NB 2/7 | old t |
|---|---|---|
| 8 / 8 / 0 | 8 / 8 / 0 | 8 / 7 / 1 |

### 2.2 Median gap · better / none / worse, by level: B2 against HyperImpute (transductive)

| measure | all | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|---|
| impute_score | -6.1% · 8 / 8 / 0 | -4.1% · 2 / 2 / 0 | -8.5% · 2 / 2 / 0 | -8.9% · 2 / 2 / 0 | -9.3% · 2 / 2 / 0 |
| RMSE (z) | -6.2% · 8 / 8 / 0 | -3.9% · 2 / 2 / 0 | -8.3% · 2 / 2 / 0 | -8.9% · 2 / 2 / 0 | -9.4% · 2 / 2 / 0 |
| MAE (z) | -6.4% · 7 / 9 / 0 | -0.5% · 1 / 3 / 0 | -8.4% · 2 / 2 / 0 | -8.2% · 2 / 2 / 0 | -4.8% · 2 / 2 / 0 |
| macro-F1 | — | — | — | — | — |
| dist_score | +10.7% · 2 / 6 / 8 | +2.2% · 1 / 2 / 1 | +18.4% · 0 / 1 / 3 | +37.0% · 0 / 2 / 2 | +61.5% · 1 / 1 / 2 |
| sw_score | +4.3% · 3 / 6 / 7 | -4.1% · 2 / 2 / 0 | +7.0% · 0 / 1 / 3 | +23.7% · 0 / 2 / 2 | +51.0% · 1 / 1 / 2 |

### 2.3 Median gap · better / none / worse, by table: B2 against HyperImpute (transductive)

| table | impute_score | RMSE (z) | MAE (z) | macro-F1 | dist_score | sw_score |
|---|---|---|---|---|---|---|
| pendigits | -15.3% · 4 / 0 / 0 | -15.3% · 4 / 0 / 0 | -6.4% · 3 / 1 / 0 | — | +50.6% · 0 / 0 / 4 | +25.2% · 1 / 0 / 3 |
| letter | -19.4% · 4 / 0 / 0 | -19.4% · 4 / 0 / 0 | -17.2% · 4 / 0 / 0 | — | +49.9% · 1 / 0 / 3 | +126.5% · 1 / 0 / 3 |
| vehicle | +2.6% · 0 / 4 / 0 | +2.8% · 0 / 4 / 0 | -2.3% · 0 / 4 / 0 | — | +2.7% · 1 / 2 / 1 | +1.8% · 1 / 2 / 1 |
| biodeg | -1.2% · 0 / 4 / 0 | -1.0% · 0 / 4 / 0 | -5.4% · 0 / 4 / 0 | — | -4.7% · 0 / 4 / 0 | -0.1% · 0 / 4 / 0 |

### 2.4 Per variant, impute_score: B2 against HyperImpute (transductive)

| variant | fold pairs | B2 | HyperImpute (transductive) | gap | difference, NB 1/4 95% | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| pendigits_20nan | 15 | 0.3207 | 0.3504 | -8.5% | -0.0297 [-0.0387, -0.0208] | better | better | better |
| pendigits_40nan | 15 | 0.4138 | 0.4909 | -15.7% | -0.0771 [-0.0910, -0.0632] | better | better | better |
| pendigits_60nan | 15 | 0.5703 | 0.6840 | -16.6% | -0.1137 [-0.1258, -0.1017] | better | better | better |
| pendigits_80nan | 15 | 0.8164 | 0.9590 | -14.9% | -0.1426 [-0.1646, -0.1207] | better | better | better |
| letter_20nan | 15 | 0.4495 | 0.5093 | -11.7% | -0.0598 [-0.0671, -0.0525] | better | better | better |
| letter_40nan | 15 | 0.5530 | 0.6658 | -16.9% | -0.1128 [-0.1225, -0.1030] | better | better | better |
| letter_60nan | 15 | 0.7107 | 0.9105 | -21.9% | -0.1997 [-0.2174, -0.1820] | better | better | better |
| letter_80nan | 15 | 0.8849 | 1.1707 | -24.4% | -0.2858 [-0.3009, -0.2707] | better | better | better |
| vehicle_20nan | 15 | 0.4353 | 0.4193 | +3.8% | +0.0159 [-0.0136, +0.0455] | none | none | worse |
| vehicle_40nan | 15 | 0.5473 | 0.5292 | +3.4% | +0.0181 [-0.0397, +0.0759] | none | none | none |
| vehicle_60nan | 15 | 0.6867 | 0.6927 | -0.9% | -0.0060 [-0.0406, +0.0286] | none | none | none |
| vehicle_80nan | 15 | 0.8038 | 0.7892 | +1.8% | +0.0145 [-0.0209, +0.0500] | none | none | none |
| biodeg_20nan | 15 | 0.6019 | 0.6005 | +0.2% | +0.0014 [-0.0712, +0.0739] | none | none | none |
| biodeg_40nan | 15 | 0.6824 | 0.6911 | -1.3% | -0.0087 [-0.0670, +0.0495] | none | none | none |
| biodeg_60nan | 15 | 0.7832 | 0.7922 | -1.1% | -0.0090 [-0.0799, +0.0619] | none | none | none |
| biodeg_80nan | 15 | 0.9454 | 0.9813 | -3.7% | -0.0360 [-0.1881, +0.1162] | none | none | none |

## Block 3: 8 of 8 variants read

**Block 3 call, B2 against HyperImpute (transductive): SUPPORTED.** Better / none / worse 5 / 2 / 1 of 8.

Rule: supported with better on at least half and worse on at most 1; refuted with worse on more than better; mixed otherwise.

Beside, no call, better / none / worse against HyperImpute (transductive): MAR (`marf_60nan`) 3 / 1 / 0, MNAR (`probit_60nan`) 2 / 1 / 1.

### 3.1 Interval rules, better / none / worse (NB 1/4 is primary): B2 against HyperImpute (transductive)

| NB 1/4 | NB 2/7 | old t |
|---|---|---|
| 5 / 2 / 1 | 5 / 3 / 0 | 6 / 0 / 2 |

### 3.2 Median gap · better / none / worse, by level: B2 against HyperImpute (transductive)

| measure | all | marf_60nan | probit_60nan |
|---|---|---|---|
| impute_score | -9.5% · 5 / 2 / 1 | -9.5% · 3 / 1 / 0 | -9.8% · 2 / 1 / 1 |
| RMSE (z) | -9.5% · 5 / 2 / 1 | -9.5% · 3 / 1 / 0 | -9.7% · 2 / 1 / 1 |
| MAE (z) | -7.9% · 6 / 1 / 1 | -10.8% · 3 / 0 / 1 | -7.9% · 3 / 1 / 0 |
| macro-F1 | — | — | — |
| dist_score | +16.1% · 1 / 1 / 6 | +16.1% · 1 / 0 / 3 | +22.4% · 0 / 1 / 3 |
| sw_score | +19.0% · 1 / 1 / 6 | +19.0% · 1 / 0 / 3 | +21.2% · 0 / 1 / 3 |

### 3.3 Median gap · better / none / worse, by table: B2 against HyperImpute (transductive)

| table | impute_score | RMSE (z) | MAE (z) | macro-F1 | dist_score | sw_score |
|---|---|---|---|---|---|---|
| pendigits | -13.5% · 2 / 0 / 0 | -13.5% · 2 / 0 / 0 | -4.9% · 2 / 0 / 0 | — | +42.5% · 0 / 0 / 2 | +25.6% · 0 / 0 / 2 |
| letter | -18.6% · 2 / 0 / 0 | -18.6% · 2 / 0 / 0 | -18.0% · 2 / 0 / 0 | — | +47.8% · 0 / 0 / 2 | +89.4% · 0 / 0 / 2 |
| vehicle | +2.9% · 0 / 2 / 0 | +3.2% · 0 / 2 / 0 | -0.9% · 1 / 0 / 1 | — | +4.6% · 0 / 1 / 1 | +4.3% · 0 / 1 / 1 |
| biodeg | -1.1% · 1 / 0 / 1 | -1.2% · 1 / 0 / 1 | -10.5% · 1 / 1 / 0 | — | -2.9% · 1 / 0 / 1 | +2.0% · 1 / 0 / 1 |

### 3.4 Per variant, impute_score: B2 against HyperImpute (transductive)

| variant | fold pairs | B2 | HyperImpute (transductive) | gap | difference, NB 1/4 95% | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| pendigits_marf_60nan | 15 | 0.3851 | 0.4388 | -12.3% | -0.0538 [-0.0641, -0.0434] | better | better | better |
| pendigits_probit_60nan | 15 | 0.5228 | 0.6136 | -14.8% | -0.0908 [-0.1022, -0.0794] | better | better | better |
| letter_marf_60nan | 15 | 0.5157 | 0.6543 | -21.2% | -0.1386 [-0.1496, -0.1275] | better | better | better |
| letter_probit_60nan | 15 | 0.6927 | 0.8256 | -16.1% | -0.1329 [-0.1494, -0.1164] | better | better | better |
| vehicle_marf_60nan | 15 | 0.4966 | 0.4493 | +10.5% | +0.0473 [-0.0148, +0.1095] | none | none | worse |
| vehicle_probit_60nan | 15 | 0.6364 | 0.6686 | -4.8% | -0.0322 [-0.0706, +0.0062] | none | none | better |
| biodeg_marf_60nan | 15 | 0.6861 | 0.7358 | -6.8% | -0.0497 [-0.0852, -0.0142] | better | better | better |
| biodeg_probit_60nan | 15 | 0.9113 | 0.8711 | +4.6% | +0.0402 [+0.0013, +0.0790] | worse | none | worse |

## Beside, no call: how HyperImpute (transductive) ran (ok folds)

### Seconds a fold and xgboost objective resets, HyperImpute (transductive)

| block | table | folds | median seconds | most seconds | most peak MB | resets | folds with a reset |
|---|---|---|---|---|---|---|---|
| 1 | climate-model-simulation-crashes | 60 | 14.4 | 27.4 | 399 | 0 | 0 |
| 1 | wall-robot-navigation | 60 | 31.1 | 52.6 | 501 | 0 | 0 |
| 1 | tic-tac-toe | 60 | 8.6 | 30.2 | 425 | 0 | 0 |
| 1 | mfeat-zernike | 60 | 13.2 | 25.3 | 511 | 0 | 0 |
| 1 | segment | 60 | 8.6 | 18.4 | 489 | 0 | 0 |
| 1 | cmc | 60 | 18.3 | 44.8 | 449 | 475 | 29 |
| 1 | steel-plates-fault | 60 | 17.6 | 32.2 | 521 | 0 | 0 |
| 1 | wdbc | 60 | 4.4 | 9.9 | 400 | 0 | 0 |
| 1 | texture | 60 | 21.1 | 34.0 | 506 | 0 | 0 |
| 1 | churn | 60 | 35.5 | 105.9 | 560 | 154 | 19 |
| 1 | diabetes | 60 | 7.3 | 18.3 | 426 | 0 | 0 |
| 1 | splice | 60 | 55.5 | 195.5 | 496 | 0 | 0 |
| 2 | pendigits | 60 | 20.4 | 23.8 | 469 | 0 | 0 |
| 2 | letter | 60 | 25.0 | 39.4 | 479 | 0 | 0 |
| 2 | vehicle | 60 | 4.4 | 12.1 | 443 | 0 | 0 |
| 2 | biodeg | 60 | 13.2 | 58.3 | 520 | 0 | 0 |
| 3 | pendigits | 30 | 18.8 | 22.6 | 462 | 0 | 0 |
| 3 | letter | 30 | 25.7 | 39.4 | 484 | 0 | 0 |
| 3 | vehicle | 30 | 3.7 | 7.7 | 398 | 0 | 0 |
| 3 | biodeg | 30 | 7.0 | 20.6 | 407 | 0 | 0 |

### Learners, HyperImpute (transductive)

Chosen: times a column's search ended on the learner. Final: columns whose last fill came from it, those reusing another column's choice included.

| block | learner | evaluations | failed evaluations | chosen | final |
|---|---|---|---|---|---|
| 1 | catboost | 7485 | 0 | 579 | 97 |
| 1 | catboost_regressor | 12147 | 0 | 5 | 0 |
| 1 | linear_regression | 20370 | 0 | 12358 | 10629 |
| 1 | logistic_regression | 9375 | 0 | 1111 | 98 |
| 1 | random_forest | 9375 | 0 | 3709 | 992 |
| 1 | random_forest_regressor | 20370 | 0 | 3461 | 1393 |
| 1 | xgboost | 7485 | 0 | 3976 | 3613 |
| 1 | xgboost_regressor | 12147 | 0 | 4546 | 1958 |
| 2 | catboost_regressor | 5441 | 0 | 7 | 0 |
| 2 | linear_regression | 8047 | 0 | 3303 | 3370 |
| 2 | random_forest_regressor | 8047 | 0 | 349 | 0 |
| 2 | xgboost_regressor | 5441 | 0 | 4388 | 2090 |
| 3 | catboost_regressor | 1946 | 0 | 0 | 0 |
| 3 | linear_regression | 4005 | 0 | 1893 | 1515 |
| 3 | random_forest_regressor | 4005 | 0 | 166 | 0 |
| 3 | xgboost_regressor | 1946 | 0 | 1946 | 810 |

### Variants by how many columns had under 500 observed rows (the pool is then the forest and the linear model): B2 against HyperImpute (transductive)

| block | under 500 observed | variants | impute_score: median gap · better / none / worse | which |
|---|---|---|---|---|
| 1 | every column | 17 | -2.5% · 5 / 8 / 4 | climate-model-simulation-crashes_20nan, climate-model-simulation-crashes_40nan, climate-model-simulation-crashes_60nan, climate-model-simulation-crashes_80nan, tic-tac-toe_60nan, tic-tac-toe_80nan, mfeat-zernike_80nan, segment_80nan, cmc_80nan, steel-plates-fault_80nan, wdbc_20nan, wdbc_40nan, wdbc_60nan, wdbc_80nan, diabetes_40nan, diabetes_60nan, diabetes_80nan |
| 1 | no column | 31 | -6.5% · 16 / 12 / 3 | wall-robot-navigation_20nan, wall-robot-navigation_40nan, wall-robot-navigation_60nan, wall-robot-navigation_80nan, tic-tac-toe_20nan, tic-tac-toe_40nan, mfeat-zernike_20nan, mfeat-zernike_40nan, mfeat-zernike_60nan, segment_20nan, segment_40nan, segment_60nan, cmc_20nan, cmc_40nan, cmc_60nan, steel-plates-fault_20nan, steel-plates-fault_40nan, steel-plates-fault_60nan, texture_20nan, texture_40nan, texture_60nan, texture_80nan, churn_20nan, churn_40nan, churn_60nan, churn_80nan, diabetes_20nan, splice_20nan, splice_40nan, splice_60nan, splice_80nan |
| 2 | every column | 5 | -0.9% · 0 / 5 / 0 | vehicle_40nan, vehicle_60nan, vehicle_80nan, biodeg_60nan, biodeg_80nan |
| 2 | no column | 11 | -14.9% · 8 / 3 / 0 | pendigits_20nan, pendigits_40nan, pendigits_60nan, pendigits_80nan, letter_20nan, letter_40nan, letter_60nan, letter_80nan, vehicle_20nan, biodeg_20nan, biodeg_40nan |
| 3 | every column | 2 | -0.1% · 0 / 1 / 1 | vehicle_probit_60nan, biodeg_probit_60nan |
| 3 | some columns | 2 | +1.9% · 1 / 1 / 0 | vehicle_marf_60nan, biodeg_marf_60nan |
| 3 | no column | 4 | -15.4% · 4 / 0 / 0 | pendigits_marf_60nan, pendigits_probit_60nan, letter_marf_60nan, letter_probit_60nan |
