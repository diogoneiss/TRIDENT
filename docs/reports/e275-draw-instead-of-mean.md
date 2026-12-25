# E275: a draw instead of the mean as TabPFN v3.5's fill (ticket 141)

Reader at `39bff37`, seeds 7001–7003.

Gap = (A − B) / B in paired fold means, negative is A ahead (macro-F1: positive); downstream, the difference A − B, positive is A ahead. Better / none / worse is for A, per variant, by the Nadeau–Bengio 95% interval at 1/4. Wilcoxon over tables, two-sided, each the mean gap of its variants. The three draws' scores are averaged, never their fills.

## 1. Coverage

- Variants read: 132 of 132, 396 items. FAILED: none.
- Left out: none.

## 2. Calls, MCAR

Block 1:

- **P1, the draw against the mean (ours), `sw_score`: the draw ahead of the mean (ours)** (Holm p over 3 = 0.00928, median gap -37.9%, 12 tables, 36 / 4 / 8 of 48)
- **P2, B2 against the draw, `sw_score`: B2 behind the draw** (Holm p over 3 = 0.00146, median gap +72.5%, 12 tables, 0 / 5 / 43 of 48)
- **P3, the draw against the mean (ours), downstream PR-AUC: the draw behind the mean (ours)** (Holm p over 3 = 0.00146, median difference -0.0247, 12 tables, 0 / 9 / 15 of 24)

X37's tables:

- **P1, the draw against the mean (ours), `sw_score`: the draw ahead of the mean (ours)** (Holm p over 2 = 0.0156, median gap -49.6%, 8 tables, 25 / 4 / 3 of 32)
- **P2, B2 against the draw, `sw_score`: B2 behind the draw** (Holm p over 2 = 0.0156, median gap +130.6%, 8 tables, 1 / 4 / 27 of 32)

General only when both sets call it the same way:

- P1: **general, the draw ahead of the mean (ours)** (Block 1: the draw ahead of the mean (ours); X37: the draw ahead of the mean (ours))
- P2: **general, B2 behind the draw** (Block 1: B2 behind the draw; X37: B2 behind the draw)
- P3 has no second set.

## 3. MAR, self-masking and censoring (E236's tally rule, no general claim)

| variants | A against B | score | tally | better / none / worse |
|---|---|---|---|---|
| Block 1, MAR 20nan | the draw against the mean (ours) | `sw_score` | MIXED | 4 / 5 / 3 of 12 |
| Block 1, MAR 20nan | B2 against the draw | `sw_score` | REFUTED | 0 / 5 / 7 of 12 |
| Block 1, MAR 60nan | the draw against the mean (ours) | `sw_score` | MIXED | 7 / 2 / 3 of 12 |
| Block 1, MAR 60nan | B2 against the draw | `sw_score` | REFUTED | 0 / 2 / 10 of 12 |
| Block 1, self-masking 60nan | the draw against the mean (ours) | `sw_score` | SUPPORTED | 6 / 1 / 1 of 8 |
| Block 1, self-masking 60nan | B2 against the draw | `sw_score` | REFUTED | 0 / 0 / 8 of 8 |
| Block 1, censoring 60nan | the draw against the mean (ours) | `sw_score` | SUPPORTED | 8 / 0 / 0 of 8 |
| Block 1, censoring 60nan | B2 against the draw | `sw_score` | REFUTED | 0 / 0 / 8 of 8 |
| X37, MAR 60nan | the draw against the mean (ours) | `sw_score` | MIXED | 5 / 1 / 2 of 8 |
| X37, MAR 60nan | B2 against the draw | `sw_score` | REFUTED | 0 / 1 / 7 of 8 |
| X37, self-masking 60nan | the draw against the mean (ours) | `sw_score` | SUPPORTED | 3 / 1 / 0 of 4 |
| X37, self-masking 60nan | B2 against the draw | `sw_score` | REFUTED | 0 / 1 / 3 of 4 |
| all of them | the draw against the mean (ours) | `sw_score` | MIXED | 33 / 10 / 9 of 52 |
| all of them | B2 against the draw | `sw_score` | REFUTED | 0 / 9 / 43 of 52 |

## 4. Every score, no call (p uncorrected)

| variants | A against B | score | tables | median gap | p | better / none / worse |
|---|---|---|---|---|---|---|
| Block 1, MCAR | the draw against the mean (ours) | `impute_score` | 12 | +45.1% | 0.000488 | 0 / 1 / 47 |
| Block 1, MCAR | the draw against the mean (ours) | `mae_num_z` | 10 | +38.1% | 0.00195 | 0 / 0 / 40 |
| Block 1, MCAR | the draw against the mean (ours) | `macro_f1_cat` | 4 | +6.5% | 0.125 | 8 / 5 / 3 |
| Block 1, MCAR | the draw against the mean (ours) | `dist_score` | 12 | -61.7% | 0.00244 | 40 / 2 / 6 |
| Block 1, MCAR | the draw against the mean (ours) | `sw_score` | 12 | -37.9% | 0.00928 | 36 / 4 / 8 |
| Block 1, MCAR | B2 against the draw | `impute_score` | 12 | -18.8% | 0.000488 | 37 / 9 / 2 |
| Block 1, MCAR | B2 against the draw | `mae_num_z` | 10 | +2.0% | 0.846 | 23 / 4 / 13 |
| Block 1, MCAR | B2 against the draw | `macro_f1_cat` | 4 | -4.9% | 0.125 | 2 / 6 / 8 |
| Block 1, MCAR | B2 against the draw | `dist_score` | 12 | +166.3% | 0.000488 | 0 / 0 / 48 |
| Block 1, MCAR | B2 against the draw | `sw_score` | 12 | +72.5% | 0.000488 | 0 / 5 / 43 |
| Block 1, MCAR | B2 against the mean (ours) | `impute_score` | 12 | +8.4% | 0.000488 | 0 / 4 / 44 |
| Block 1, MCAR | B2 against the mean (ours) | `mae_num_z` | 10 | +36.6% | 0.00195 | 0 / 6 / 34 |
| Block 1, MCAR | B2 against the mean (ours) | `macro_f1_cat` | 4 | +3.1% | 0.875 | 4 / 8 / 4 |
| Block 1, MCAR | B2 against the mean (ours) | `dist_score` | 12 | +1.5% | 0.266 | 9 / 24 / 15 |
| Block 1, MCAR | B2 against the mean (ours) | `sw_score` | 12 | +1.5% | 0.38 | 9 / 24 / 15 |
| X37, MCAR | the draw against the mean (ours) | `impute_score` | 8 | +39.9% | 0.00781 | 0 / 4 / 28 |
| X37, MCAR | the draw against the mean (ours) | `mae_num_z` | 8 | +36.0% | 0.00781 | 0 / 0 / 32 |
| X37, MCAR | the draw against the mean (ours) | `macro_f1_cat` | 4 | +12.9% | 0.25 | 10 / 4 / 2 |
| X37, MCAR | the draw against the mean (ours) | `dist_score` | 8 | -67.0% | 0.00781 | 28 / 3 / 1 |
| X37, MCAR | the draw against the mean (ours) | `sw_score` | 8 | -49.6% | 0.00781 | 25 / 4 / 3 |
| X37, MCAR | B2 against the draw | `impute_score` | 8 | -23.9% | 0.00781 | 26 / 6 / 0 |
| X37, MCAR | B2 against the draw | `mae_num_z` | 8 | -17.6% | 0.0156 | 26 / 2 / 4 |
| X37, MCAR | B2 against the draw | `macro_f1_cat` | 4 | -7.2% | 0.25 | 2 / 4 / 10 |
| X37, MCAR | B2 against the draw | `dist_score` | 8 | +253.1% | 0.00781 | 0 / 4 / 28 |
| X37, MCAR | B2 against the draw | `sw_score` | 8 | +130.6% | 0.00781 | 1 / 4 / 27 |
| X37, MCAR | B2 against the mean (ours) | `impute_score` | 8 | +4.6% | 0.00781 | 0 / 8 / 24 |
| X37, MCAR | B2 against the mean (ours) | `mae_num_z` | 8 | +6.8% | 0.00781 | 0 / 5 / 27 |
| X37, MCAR | B2 against the mean (ours) | `macro_f1_cat` | 4 | +4.4% | 0.25 | 2 / 14 / 0 |
| X37, MCAR | B2 against the mean (ours) | `dist_score` | 8 | +4.9% | 0.461 | 5 / 18 / 9 |
| X37, MCAR | B2 against the mean (ours) | `sw_score` | 8 | +2.8% | 0.383 | 9 / 14 / 9 |
| the 52 under a mechanism | the draw against the mean (ours) | `impute_score` | 20 | +36.8% | 1.91e-06 | 0 / 7 / 45 |
| the 52 under a mechanism | the draw against the mean (ours) | `mae_num_z` | 18 | +34.0% | 7.63e-06 | 0 / 7 / 41 |
| the 52 under a mechanism | the draw against the mean (ours) | `macro_f1_cat` | 8 | +5.6% | 0.312 | 5 / 4 / 3 |
| the 52 under a mechanism | the draw against the mean (ours) | `dist_score` | 20 | -35.6% | 6.29e-05 | 34 / 15 / 3 |
| the 52 under a mechanism | the draw against the mean (ours) | `sw_score` | 20 | -18.8% | 0.00143 | 33 / 10 / 9 |
| the 52 under a mechanism | B2 against the draw | `impute_score` | 20 | -21.1% | 3.81e-06 | 35 / 15 / 2 |
| the 52 under a mechanism | B2 against the draw | `mae_num_z` | 18 | -10.4% | 0.142 | 26 / 5 / 17 |
| the 52 under a mechanism | B2 against the draw | `macro_f1_cat` | 8 | -1.6% | 0.312 | 0 / 8 / 4 |
| the 52 under a mechanism | B2 against the draw | `dist_score` | 20 | +96.1% | 1.91e-06 | 2 / 6 / 44 |
| the 52 under a mechanism | B2 against the draw | `sw_score` | 20 | +26.9% | 1.91e-06 | 0 / 9 / 43 |
| the 52 under a mechanism | B2 against the mean (ours) | `impute_score` | 20 | +8.3% | 3.81e-06 | 3 / 15 / 34 |
| the 52 under a mechanism | B2 against the mean (ours) | `mae_num_z` | 18 | +13.6% | 5.34e-05 | 3 / 4 / 41 |
| the 52 under a mechanism | B2 against the mean (ours) | `macro_f1_cat` | 8 | -0.7% | 1 | 3 / 6 / 3 |
| the 52 under a mechanism | B2 against the mean (ours) | `dist_score` | 20 | +0.7% | 0.231 | 7 / 19 / 26 |
| the 52 under a mechanism | B2 against the mean (ours) | `sw_score` | 20 | +1.3% | 0.231 | 8 / 22 / 22 |

## 5. Beside the shuffled truth, `sw_score`, no call

The control has the right distributions and the wrong rows (E269): where an arm does not lead it, `sw_score` says nothing of the arm's rows.

| variants | B2 against the control | the mean (ours) against the control | the draw against the control |
|---|---|---|---|
| Block 1, MCAR | +47.4% (20 / 3 / 25) | +60.2% (19 / 1 / 28) | -33.3% (30 / 5 / 13) |
| X37, MCAR | +140.3% (11 / 4 / 17) | +162.9% (12 / 3 / 17) | -22.8% (17 / 12 / 3) |
| the 52 under a mechanism | +66.9% (20 / 3 / 29) | +88.0% (23 / 4 / 25) | +4.2% (27 / 8 / 17) |

| variant | control | B2 | the mean (ours) | the draw |
|---|---|---|---|---|
| `climate-model-simulation-crashes_20nan` | 0.806 | 1.006 (+24.8%, worse) | 0.998 (+23.8%, worse) | 0.930 (+15.4%, worse) |
| `wall-robot-navigation_20nan` | 0.599 | 0.294 (-50.9%, better) | 0.312 (-48.0%, better) | 0.266 (-55.6%, better) |
| `tic-tac-toe_20nan` | 0.394 | 0.474 (+20.2%, worse) | 0.469 (+18.9%, worse) | 0.399 (+1.2%, none) |
| `mfeat-zernike_20nan` | 0.837 | 0.273 (-67.4%, better) | 0.170 (-79.8%, better) | 0.220 (-73.8%, better) |
| `segment_20nan` | 0.956 | 0.309 (-67.7%, better) | 0.278 (-70.9%, better) | 0.265 (-72.3%, better) |
| `cmc_20nan` | 0.491 | 0.613 (+25.0%, worse) | 0.614 (+25.1%, worse) | 0.453 (-7.6%, none) |
| `steel-plates-fault_20nan` | 0.884 | 0.280 (-68.4%, better) | 0.180 (-79.6%, better) | 0.214 (-75.8%, better) |
| `wdbc_20nan` | 1.020 | 0.489 (-52.1%, better) | 0.346 (-66.1%, better) | 0.435 (-57.4%, better) |
| `texture_20nan` | 1.142 | 0.076 (-93.3%, better) | 0.050 (-95.6%, better) | 0.065 (-94.3%, better) |
| `churn_20nan` | 0.468 | 0.625 (+33.4%, worse) | 0.630 (+34.6%, worse) | 0.329 (-29.7%, better) |
| `diabetes_20nan` | 0.706 | 0.771 (+9.2%, worse) | 0.780 (+10.5%, worse) | 0.696 (-1.5%, none) |
| `splice_20nan` | 0.273 | 0.349 (+27.5%, worse) | 0.341 (+24.6%, worse) | 0.287 (+4.9%, worse) |
| `climate-model-simulation-crashes_40nan` | 0.548 | 0.993 (+81.3%, worse) | 0.991 (+80.9%, worse) | 0.679 (+23.8%, worse) |
| `wall-robot-navigation_40nan` | 0.441 | 0.276 (-37.5%, better) | 0.301 (-31.8%, better) | 0.171 (-61.2%, better) |
| `tic-tac-toe_40nan` | 0.260 | 0.435 (+67.2%, worse) | 0.524 (+101.5%, worse) | 0.302 (+16.1%, worse) |
| `mfeat-zernike_40nan` | 0.655 | 0.243 (-62.8%, better) | 0.171 (-73.8%, better) | 0.197 (-70.0%, better) |
| `segment_40nan` | 0.857 | 0.301 (-64.9%, better) | 0.254 (-70.4%, better) | 0.215 (-75.0%, better) |
| `cmc_40nan` | 0.353 | 0.610 (+72.8%, worse) | 0.594 (+68.3%, worse) | 0.310 (-12.1%, better) |
| `steel-plates-fault_40nan` | 0.699 | 0.282 (-59.6%, better) | 0.216 (-69.0%, better) | 0.239 (-65.8%, better) |
| `wdbc_40nan` | 0.885 | 0.433 (-51.0%, better) | 0.339 (-61.7%, better) | 0.408 (-53.9%, better) |
| `texture_40nan` | 1.054 | 0.065 (-93.8%, better) | 0.046 (-95.6%, better) | 0.056 (-94.7%, better) |
| `churn_40nan` | 0.319 | 0.690 (+116.6%, worse) | 0.696 (+118.4%, worse) | 0.227 (-28.9%, better) |
| `diabetes_40nan` | 0.522 | 0.764 (+46.2%, worse) | 0.797 (+52.6%, worse) | 0.534 (+2.3%, none) |
| `splice_40nan` | 0.159 | 0.323 (+103.2%, worse) | 0.327 (+105.6%, worse) | 0.183 (+15.0%, worse) |
| `climate-model-simulation-crashes_60nan` | 0.373 | 0.994 (+166.3%, worse) | 0.989 (+164.9%, worse) | 0.509 (+36.3%, worse) |
| `wall-robot-navigation_60nan` | 0.334 | 0.314 (-6.0%, none) | 0.353 (+5.8%, worse) | 0.150 (-55.1%, better) |
| `tic-tac-toe_60nan` | 0.190 | 0.528 (+177.2%, worse) | 0.603 (+216.8%, worse) | 0.243 (+27.5%, worse) |
| `mfeat-zernike_60nan` | 0.506 | 0.295 (-41.8%, better) | 0.235 (-53.6%, better) | 0.189 (-62.7%, better) |
| `segment_60nan` | 0.663 | 0.316 (-52.2%, better) | 0.314 (-52.6%, better) | 0.223 (-66.3%, better) |
| `cmc_60nan` | 0.275 | 0.606 (+120.3%, worse) | 0.678 (+146.5%, worse) | 0.253 (-8.1%, better) |
| `steel-plates-fault_60nan` | 0.559 | 0.329 (-41.1%, better) | 0.284 (-49.3%, better) | 0.235 (-58.0%, better) |
| `wdbc_60nan` | 0.764 | 0.450 (-41.1%, better) | 0.354 (-53.6%, better) | 0.396 (-48.1%, better) |
| `texture_60nan` | 0.938 | 0.070 (-92.5%, better) | 0.051 (-94.6%, better) | 0.058 (-93.8%, better) |
| `churn_60nan` | 0.239 | 0.765 (+219.9%, worse) | 0.778 (+225.5%, worse) | 0.188 (-21.3%, better) |
| `diabetes_60nan` | 0.380 | 0.829 (+118.1%, worse) | 0.866 (+127.8%, worse) | 0.412 (+8.3%, none) |
| `splice_60nan` | 0.110 | 0.596 (+442.4%, worse) | 0.469 (+326.7%, worse) | 0.136 (+23.6%, worse) |
| `climate-model-simulation-crashes_80nan` | 0.255 | 0.963 (+277.6%, worse) | 0.985 (+286.5%, worse) | 0.375 (+47.2%, worse) |
| `wall-robot-navigation_80nan` | 0.245 | 0.474 (+93.6%, worse) | 0.560 (+128.9%, worse) | 0.166 (-32.3%, better) |
| `tic-tac-toe_80nan` | 0.137 | 0.619 (+352.2%, worse) | 0.763 (+456.7%, worse) | 0.190 (+38.6%, worse) |
| `mfeat-zernike_80nan` | 0.378 | 0.410 (+8.6%, none) | 0.451 (+19.3%, worse) | 0.239 (-36.8%, better) |
| `segment_80nan` | 0.506 | 0.372 (-26.4%, better) | 0.454 (-10.3%, better) | 0.252 (-50.1%, better) |
| `cmc_80nan` | 0.198 | 0.728 (+266.7%, worse) | 0.890 (+348.6%, worse) | 0.226 (+14.1%, worse) |
| `steel-plates-fault_80nan` | 0.414 | 0.415 (+0.2%, none) | 0.484 (+16.9%, worse) | 0.292 (-29.4%, better) |
| `wdbc_80nan` | 0.591 | 0.475 (-19.7%, better) | 0.526 (-11.0%, none) | 0.474 (-19.8%, better) |
| `texture_80nan` | 0.762 | 0.111 (-85.4%, better) | 0.098 (-87.2%, better) | 0.087 (-88.5%, better) |
| `churn_80nan` | 0.176 | 0.865 (+390.8%, worse) | 0.870 (+393.6%, worse) | 0.164 (-6.9%, better) |
| `diabetes_80nan` | 0.282 | 0.864 (+206.4%, worse) | 0.948 (+236.0%, worse) | 0.395 (+40.2%, worse) |
| `splice_80nan` | 0.079 | 0.724 (+812.1%, worse) | 0.703 (+784.7%, worse) | 0.108 (+36.3%, worse) |
| `satimage_20nan` | 1.133 | 0.095 (-91.6%, better) | 0.089 (-92.2%, better) | 0.100 (-91.2%, better) |
| `hazelnut_20nan` | 1.025 | 0.245 (-76.0%, better) | 0.194 (-81.1%, better) | 0.234 (-77.2%, better) |
| `gesture-phase_20nan` | 1.341 | 0.370 (-72.4%, better) | 0.251 (-81.3%, better) | 0.232 (-82.7%, better) |
| `taiwan-bankruptcy_20nan` | 0.610 | 0.648 (+6.2%, none) | 0.528 (-13.5%, none) | 0.523 (-14.3%, none) |
| `ecommerce-shipping_20nan` | 0.325 | 0.730 (+124.5%, worse) | 0.802 (+146.7%, worse) | 0.230 (-29.4%, better) |
| `bank-churn_20nan` | 0.245 | 0.840 (+243.3%, worse) | 0.859 (+250.9%, worse) | 0.245 (+0.1%, none) |
| `good-customer_20nan` | 0.466 | 0.697 (+49.5%, worse) | 0.748 (+60.4%, worse) | 0.500 (+7.3%, none) |
| `online-shoppers_20nan` | 0.449 | 0.499 (+11.0%, worse) | 0.526 (+17.1%, worse) | 0.250 (-44.4%, better) |
| `satimage_40nan` | 1.018 | 0.080 (-92.1%, better) | 0.075 (-92.6%, better) | 0.075 (-92.7%, better) |
| `hazelnut_40nan` | 0.861 | 0.206 (-76.0%, better) | 0.159 (-81.5%, better) | 0.173 (-79.8%, better) |
| `gesture-phase_40nan` | 1.105 | 0.437 (-60.5%, better) | 0.341 (-69.1%, better) | 0.188 (-83.0%, better) |
| `taiwan-bankruptcy_40nan` | 0.480 | 0.668 (+39.2%, none) | 0.546 (+13.8%, none) | 0.510 (+6.2%, none) |
| `ecommerce-shipping_40nan` | 0.242 | 0.737 (+205.0%, worse) | 0.809 (+234.9%, worse) | 0.167 (-30.9%, better) |
| `bank-churn_40nan` | 0.159 | 0.859 (+441.0%, worse) | 0.885 (+457.2%, worse) | 0.154 (-3.1%, none) |
| `good-customer_40nan` | 0.312 | 0.660 (+111.7%, worse) | 0.736 (+136.1%, worse) | 0.359 (+15.1%, none) |
| `online-shoppers_40nan` | 0.364 | 0.531 (+45.7%, worse) | 0.550 (+50.8%, worse) | 0.192 (-47.3%, better) |
| `satimage_60nan` | 0.877 | 0.086 (-90.2%, better) | 0.080 (-90.9%, better) | 0.067 (-92.4%, better) |
| `hazelnut_60nan` | 0.705 | 0.221 (-68.6%, better) | 0.195 (-72.4%, better) | 0.163 (-76.9%, better) |
| `gesture-phase_60nan` | 0.888 | 0.538 (-39.4%, better) | 0.480 (-46.0%, better) | 0.181 (-79.6%, better) |
| `taiwan-bankruptcy_60nan` | 0.329 | 0.930 (+183.0%, none) | 0.918 (+179.4%, none) | 0.901 (+174.0%, none) |
| `ecommerce-shipping_60nan` | 0.185 | 0.806 (+336.5%, worse) | 0.849 (+360.2%, worse) | 0.163 (-11.6%, none) |
| `bank-churn_60nan` | 0.119 | 0.873 (+634.5%, worse) | 0.898 (+655.5%, worse) | 0.117 (-1.4%, none) |
| `good-customer_60nan` | 0.225 | 0.726 (+222.4%, worse) | 0.809 (+259.3%, worse) | 0.278 (+23.2%, none) |
| `online-shoppers_60nan` | 0.289 | 0.568 (+96.5%, worse) | 0.610 (+111.0%, worse) | 0.184 (-36.2%, better) |
| `satimage_80nan` | 0.696 | 0.139 (-80.1%, better) | 0.122 (-82.4%, better) | 0.083 (-88.1%, better) |
| `hazelnut_80nan` | 0.544 | 0.335 (-38.5%, better) | 0.386 (-29.1%, better) | 0.221 (-59.5%, better) |
| `gesture-phase_80nan` | 0.690 | 0.648 (-6.1%, none) | 0.610 (-11.6%, better) | 0.224 (-67.5%, better) |
| `taiwan-bankruptcy_80nan` | 0.102 | 0.914 (+797.8%, worse) | 0.908 (+791.4%, worse) | 0.852 (+737.2%, worse) |
| `ecommerce-shipping_80nan` | 0.135 | 0.821 (+509.6%, worse) | 0.917 (+581.4%, worse) | 0.149 (+10.4%, none) |
| `bank-churn_80nan` | 0.083 | 0.888 (+970.6%, worse) | 0.936 (+1028.5%, worse) | 0.095 (+15.0%, worse) |
| `good-customer_80nan` | 0.163 | 0.754 (+362.3%, worse) | 0.865 (+430.7%, worse) | 0.268 (+64.2%, worse) |
| `online-shoppers_80nan` | 0.218 | 0.705 (+223.7%, worse) | 0.736 (+238.0%, worse) | 0.234 (+7.3%, none) |
| `climate-model-simulation-crashes_marf_20nan` | 0.882 | 1.012 (+14.7%, worse) | 0.992 (+12.6%, worse) | 1.021 (+15.8%, worse) |
| `wall-robot-navigation_marf_20nan` | 0.692 | 0.291 (-58.0%, better) | 0.290 (-58.1%, better) | 0.269 (-61.1%, better) |
| `tic-tac-toe_marf_20nan` | 0.410 | 0.448 (+9.2%, none) | 0.402 (-2.1%, none) | 0.366 (-10.9%, better) |
| `mfeat-zernike_marf_20nan` | 0.838 | 0.295 (-64.8%, better) | 0.173 (-79.4%, better) | 0.228 (-72.8%, better) |
| `segment_marf_20nan` | 0.780 | 0.281 (-63.9%, better) | 0.232 (-70.2%, better) | 0.243 (-68.9%, better) |
| `cmc_marf_20nan` | 0.601 | 0.702 (+16.7%, worse) | 0.675 (+12.2%, none) | 0.558 (-7.1%, none) |
| `steel-plates-fault_marf_20nan` | 0.886 | 0.286 (-67.7%, better) | 0.163 (-81.6%, better) | 0.201 (-77.3%, better) |
| `wdbc_marf_20nan` | 0.950 | 0.474 (-50.1%, better) | 0.346 (-63.6%, better) | 0.511 (-46.3%, better) |
| `texture_marf_20nan` | 0.851 | 0.071 (-91.7%, better) | 0.043 (-94.9%, better) | 0.057 (-93.3%, better) |
| `churn_marf_20nan` | 0.551 | 0.596 (+8.0%, worse) | 0.615 (+11.6%, worse) | 0.354 (-35.8%, better) |
| `diabetes_marf_20nan` | 0.763 | 0.824 (+7.9%, worse) | 0.807 (+5.7%, none) | 0.779 (+2.1%, none) |
| `splice_marf_20nan` | 0.300 | 0.352 (+17.2%, worse) | 0.348 (+15.7%, worse) | 0.306 (+2.0%, worse) |
| `climate-model-simulation-crashes_marf_60nan` | 0.501 | 0.979 (+95.5%, worse) | 0.981 (+95.9%, worse) | 0.624 (+24.6%, worse) |
| `wall-robot-navigation_marf_60nan` | 0.425 | 0.261 (-38.5%, better) | 0.286 (-32.7%, better) | 0.170 (-59.9%, better) |
| `tic-tac-toe_marf_60nan` | 0.206 | 0.428 (+107.5%, worse) | 0.512 (+148.4%, worse) | 0.257 (+24.7%, worse) |
| `mfeat-zernike_marf_60nan` | 0.516 | 0.232 (-55.1%, better) | 0.170 (-67.1%, better) | 0.181 (-65.0%, better) |
| `segment_marf_60nan` | 0.550 | 0.246 (-55.3%, better) | 0.230 (-58.1%, better) | 0.215 (-60.8%, better) |
| `cmc_marf_60nan` | 0.335 | 0.558 (+66.6%, worse) | 0.562 (+67.8%, worse) | 0.293 (-12.6%, none) |
| `steel-plates-fault_marf_60nan` | 0.610 | 0.271 (-55.6%, better) | 0.239 (-60.7%, better) | 0.234 (-61.6%, better) |
| `wdbc_marf_60nan` | 0.650 | 0.399 (-38.6%, better) | 0.332 (-49.0%, better) | 0.412 (-36.6%, better) |
| `texture_marf_60nan` | 0.582 | 0.045 (-92.3%, better) | 0.030 (-94.9%, better) | 0.036 (-93.7%, better) |
| `churn_marf_60nan` | 0.339 | 0.642 (+89.6%, worse) | 0.685 (+102.0%, worse) | 0.225 (-33.7%, better) |
| `diabetes_marf_60nan` | 0.472 | 0.826 (+75.2%, worse) | 0.876 (+85.8%, worse) | 0.558 (+18.4%, none) |
| `splice_marf_60nan` | 0.127 | 0.297 (+133.6%, worse) | 0.369 (+190.1%, worse) | 0.149 (+17.2%, worse) |
| `climate-model-simulation-crashes_probit_60nan` | 0.266 | 0.980 (+268.0%, worse) | 0.956 (+259.1%, worse) | 0.706 (+165.1%, worse) |
| `wall-robot-navigation_probit_60nan` | 0.225 | 0.454 (+102.1%, worse) | 0.487 (+116.8%, worse) | 0.345 (+53.6%, worse) |
| `mfeat-zernike_probit_60nan` | 0.376 | 0.436 (+15.9%, worse) | 0.351 (-6.8%, better) | 0.287 (-23.7%, better) |
| `segment_probit_60nan` | 0.484 | 0.398 (-17.8%, better) | 0.376 (-22.3%, better) | 0.338 (-30.3%, better) |
| `steel-plates-fault_probit_60nan` | 0.403 | 0.411 (+1.9%, none) | 0.359 (-11.0%, better) | 0.309 (-23.4%, better) |
| `wdbc_probit_60nan` | 0.639 | 0.576 (-9.9%, none) | 0.448 (-29.9%, better) | 0.455 (-28.8%, better) |
| `texture_probit_60nan` | 0.714 | 0.088 (-87.6%, better) | 0.065 (-90.8%, better) | 0.076 (-89.3%, better) |
| `diabetes_probit_60nan` | 0.311 | 0.886 (+185.1%, worse) | 0.888 (+185.9%, worse) | 0.655 (+110.8%, worse) |
| `climate-model-simulation-crashes_censor_60nan` | 0.098 | 0.999 (+914.6%, worse) | 1.000 (+916.0%, worse) | 0.942 (+856.9%, worse) |
| `wall-robot-navigation_censor_60nan` | 0.111 | 0.956 (+765.2%, worse) | 0.967 (+774.7%, worse) | 0.939 (+750.1%, worse) |
| `mfeat-zernike_censor_60nan` | 0.129 | 0.888 (+585.6%, worse) | 0.885 (+584.0%, worse) | 0.848 (+555.3%, worse) |
| `segment_censor_60nan` | 0.136 | 0.970 (+613.5%, worse) | 0.962 (+607.7%, worse) | 0.945 (+595.6%, worse) |
| `steel-plates-fault_censor_60nan` | 0.424 | 0.982 (+131.5%, worse) | 0.981 (+131.4%, worse) | 0.971 (+129.1%, worse) |
| `wdbc_censor_60nan` | 0.256 | 0.869 (+240.0%, worse) | 0.897 (+250.8%, worse) | 0.861 (+237.0%, worse) |
| `texture_censor_60nan` | 0.188 | 0.782 (+315.5%, worse) | 0.730 (+288.1%, worse) | 0.713 (+278.8%, worse) |
| `diabetes_censor_60nan` | 0.128 | 0.984 (+670.0%, worse) | 0.984 (+670.0%, worse) | 0.938 (+634.1%, worse) |
| `satimage_marf_60nan` | 0.691 | 0.060 (-91.3%, better) | 0.054 (-92.2%, better) | 0.055 (-92.0%, better) |
| `hazelnut_marf_60nan` | 0.674 | 0.167 (-75.2%, better) | 0.139 (-79.4%, better) | 0.148 (-78.0%, better) |
| `gesture-phase_marf_60nan` | 0.921 | 0.427 (-53.6%, better) | 0.349 (-62.0%, better) | 0.181 (-80.3%, better) |
| `taiwan-bankruptcy_marf_60nan` | 0.184 | 0.834 (+353.5%, worse) | 0.789 (+329.2%, none) | 0.764 (+315.5%, none) |
| `ecommerce-shipping_marf_60nan` | 0.234 | 0.781 (+234.0%, worse) | 0.831 (+255.4%, worse) | 0.216 (-7.7%, none) |
| `bank-churn_marf_60nan` | 0.144 | 0.900 (+524.1%, worse) | 0.920 (+537.7%, worse) | 0.146 (+1.5%, none) |
| `good-customer_marf_60nan` | 0.267 | 0.625 (+134.0%, worse) | 0.772 (+189.0%, worse) | 0.318 (+18.9%, none) |
| `online-shoppers_marf_60nan` | 0.352 | 0.472 (+34.2%, worse) | 0.531 (+51.0%, worse) | 0.248 (-29.4%, better) |
| `satimage_probit_60nan` | 0.661 | 0.094 (-85.8%, better) | 0.076 (-88.5%, better) | 0.067 (-89.8%, better) |
| `hazelnut_probit_60nan` | 0.470 | 0.221 (-53.0%, better) | 0.191 (-59.4%, better) | 0.176 (-62.6%, better) |
| `gesture-phase_probit_60nan` | 0.771 | 0.541 (-29.9%, better) | 0.448 (-41.9%, better) | 0.371 (-51.9%, better) |
| `taiwan-bankruptcy_probit_60nan` | 0.081 | 1.000 (+1133.1%, worse) | 1.000 (+1133.1%, worse) | 1.000 (+1133.1%, worse) |

## 6. Beside P2: B2 with its epoch kept by `sw_score` (E248), no call

| variants | A against B | score | tables | median gap | p | better / none / worse |
|---|---|---|---|---|---|---|
| Block 1, MCAR 60 and 80nan | B2, epoch by `sw_score`, against the draw | `impute_score` | 12 | -22.8% | 0.000488 | 22 / 2 / 0 |
| Block 1, MCAR 60 and 80nan | B2, epoch by `sw_score`, against the draw | `mae_num_z` | 10 | -12.7% | 0.00195 | 16 / 1 / 3 |
| Block 1, MCAR 60 and 80nan | B2, epoch by `sw_score`, against the draw | `macro_f1_cat` | 4 | +2.8% | 0.25 | 3 / 5 / 0 |
| Block 1, MCAR 60 and 80nan | B2, epoch by `sw_score`, against the draw | `dist_score` | 12 | +130.8% | 0.000488 | 0 / 0 / 24 |
| Block 1, MCAR 60 and 80nan | B2, epoch by `sw_score`, against the draw | `sw_score` | 12 | +62.4% | 0.000488 | 0 / 2 / 22 |
| Block 1, MCAR 60 and 80nan | B2, epoch by `sw_score`, against the mean (ours) | `impute_score` | 12 | +11.7% | 0.000488 | 0 / 0 / 24 |
| Block 1, MCAR 60 and 80nan | B2, epoch by `sw_score`, against the mean (ours) | `mae_num_z` | 10 | +21.8% | 0.00195 | 0 / 1 / 19 |
| Block 1, MCAR 60 and 80nan | B2, epoch by `sw_score`, against the mean (ours) | `macro_f1_cat` | 4 | +18.3% | 0.125 | 8 / 0 / 0 |
| Block 1, MCAR 60 and 80nan | B2, epoch by `sw_score`, against the mean (ours) | `dist_score` | 12 | -26.8% | 0.021 | 18 / 1 / 5 |
| Block 1, MCAR 60 and 80nan | B2, epoch by `sw_score`, against the mean (ours) | `sw_score` | 12 | -25.5% | 0.0161 | 18 / 1 / 5 |

## 7. Downstream, against the mean's fills, no call (p uncorrected)

Training and test rows filled, mean of the four classifiers unless one is named. Probabilities averaged over the draws are multiple imputation.

| variants | A | measure | tables | median difference | p | better / none / worse |
|---|---|---|---|---|---|---|
| MCAR 20nan | the draw | PR-AUC | 12 | -0.0058 | 0.000488 | 0 / 7 / 5 |
| MCAR 20nan | the draw | macro-F1 | 12 | -0.0093 | 0.000488 | 0 / 9 / 3 |
| MCAR 60nan | the draw | PR-AUC | 12 | -0.0451 | 0.000488 | 0 / 2 / 10 |
| MCAR 60nan | the draw | macro-F1 | 12 | -0.0427 | 0.000488 | 0 / 3 / 9 |
| MAR 20nan | the draw | PR-AUC | 12 | -0.0040 | 0.00244 | 0 / 9 / 3 |
| MAR 20nan | the draw | macro-F1 | 12 | -0.0047 | 0.000977 | 0 / 9 / 3 |
| MAR 60nan | the draw | PR-AUC | 12 | -0.0179 | 0.000488 | 0 / 3 / 9 |
| MAR 60nan | the draw | macro-F1 | 12 | -0.0175 | 0.00244 | 0 / 5 / 7 |
| self-masking 60nan | the draw | PR-AUC | 8 | -0.0442 | 0.00781 | 0 / 0 / 8 |
| self-masking 60nan | the draw | macro-F1 | 8 | -0.0425 | 0.00781 | 0 / 1 / 7 |
| censoring 60nan | the draw | PR-AUC | 8 | -0.0734 | 0.00781 | 0 / 0 / 8 |
| censoring 60nan | the draw | macro-F1 | 8 | -0.0698 | 0.00781 | 0 / 1 / 7 |
| MCAR 20 and 60nan, forest | the draw | PR-AUC | 12 | -0.0132 | 0.00146 | 0 / 11 / 13 |
| MCAR 20 and 60nan, forest | the draw | macro-F1 | 12 | -0.0126 | 0.000488 | 0 / 13 / 11 |
| MCAR 20 and 60nan, hgbc | the draw | PR-AUC | 12 | -0.0184 | 0.000488 | 0 / 12 / 12 |
| MCAR 20 and 60nan, hgbc | the draw | macro-F1 | 12 | -0.0196 | 0.000488 | 0 / 13 / 11 |
| MCAR 20 and 60nan, logistic | the draw | PR-AUC | 12 | -0.0311 | 0.000977 | 1 / 5 / 18 |
| MCAR 20 and 60nan, logistic | the draw | macro-F1 | 12 | -0.0314 | 0.000977 | 0 / 13 / 11 |
| MCAR 20 and 60nan, mlp | the draw | PR-AUC | 12 | -0.0304 | 0.000488 | 0 / 14 / 10 |
| MCAR 20 and 60nan, mlp | the draw | macro-F1 | 12 | -0.0240 | 0.00244 | 0 / 16 / 8 |
| MCAR 20 and 60nan | probabilities averaged over the draws | PR-AUC | 12 | -0.0057 | 0.204 | 2 / 15 / 7 |
| MCAR 20 and 60nan | probabilities averaged over the draws | macro-F1 | 12 | -0.0103 | 0.000977 | 0 / 15 / 9 |
| MCAR 20 and 60nan, forest | probabilities averaged over the draws | PR-AUC | 12 | -0.0017 | 0.339 | 2 / 20 / 2 |
| MCAR 20 and 60nan, forest | probabilities averaged over the draws | macro-F1 | 12 | -0.0105 | 0.00928 | 0 / 19 / 5 |
| MCAR 20 and 60nan, hgbc | probabilities averaged over the draws | PR-AUC | 12 | -0.0002 | 1 | 1 / 21 / 2 |
| MCAR 20 and 60nan, hgbc | probabilities averaged over the draws | macro-F1 | 12 | -0.0043 | 0.0342 | 0 / 21 / 3 |
| MCAR 20 and 60nan, logistic | probabilities averaged over the draws | PR-AUC | 12 | -0.0105 | 0.129 | 3 / 13 / 8 |
| MCAR 20 and 60nan, logistic | probabilities averaged over the draws | macro-F1 | 12 | -0.0172 | 0.00342 | 1 / 12 / 11 |
| MCAR 20 and 60nan, mlp | probabilities averaged over the draws | PR-AUC | 12 | -0.0081 | 0.129 | 1 / 20 / 3 |
| MCAR 20 and 60nan, mlp | probabilities averaged over the draws | macro-F1 | 12 | -0.0109 | 0.0122 | 0 / 21 / 3 |
