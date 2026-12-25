# E270, stage 1: TabPFN v3.5 against v2, and B2 against v3.5 (ticket 136)

Reader at `9bf4cdd`, 144 items, seeds 7001–7003.

Gap = (A − B) / B in paired fold means, negative is A ahead (macro-F1: positive). Better / none / worse is for A, per variant, by the Nadeau–Bengio 95% interval at 1/4. Wilcoxon over tables, each the mean gap of its variants.

## 1. Coverage

- Variants read: 48 of 48. FAILED items: none.
- Left out: none.

## 2. Calls, MCAR, `impute_score`

- **P1, TabPFN v3.5 against TabPFN v2: TabPFN v3.5 ahead of TabPFN v2** (Holm p over two = 0.000977, median gap -6.6%, 12 tables, 35 / 13 / 0 of 48)
- **P2, B2 against TabPFN v3.5: B2 behind TabPFN v3.5** (Holm p over two = 0.000977, median gap +8.4%, 12 tables, 0 / 4 / 44 of 48)

## 4. Every score, no call (p uncorrected)

| variants | A against B | score | tables | median gap | p | better / none / worse |
|---|---|---|---|---|---|---|
| MCAR, every rate | TabPFN v3.5 against TabPFN v2 | `impute_score` | 12 | -6.6% | 0.000488 | 35 / 13 / 0 |
| MCAR, every rate | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 10 | -13.8% | 0.0273 | 26 / 8 / 6 |
| MCAR, every rate | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +4.5% | 0.25 | 6 / 10 / 0 |
| MCAR, every rate | TabPFN v3.5 against TabPFN v2 | `dist_score` | 12 | -16.2% | 0.00684 | 34 / 6 / 8 |
| MCAR, every rate | TabPFN v3.5 against TabPFN v2 | `sw_score` | 12 | -14.8% | 0.000488 | 38 / 10 / 0 |
| MCAR, every rate | B2 against TabPFN v3.5 | `impute_score` | 12 | +8.4% | 0.000488 | 0 / 4 / 44 |
| MCAR, every rate | B2 against TabPFN v3.5 | `mae_num_z` | 10 | +36.6% | 0.00195 | 0 / 6 / 34 |
| MCAR, every rate | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | +3.1% | 0.875 | 4 / 8 / 4 |
| MCAR, every rate | B2 against TabPFN v3.5 | `dist_score` | 12 | +1.5% | 0.266 | 9 / 24 / 15 |
| MCAR, every rate | B2 against TabPFN v3.5 | `sw_score` | 12 | +1.5% | 0.38 | 9 / 24 / 15 |
| MCAR, every rate | B2 against TabPFN v2 | `impute_score` | 12 | +2.5% | 0.0269 | 3 / 20 / 25 |
| MCAR, every rate | B2 against TabPFN v2 | `mae_num_z` | 10 | +7.0% | 0.00195 | 2 / 8 / 30 |
| MCAR, every rate | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +7.4% | 0.125 | 7 / 9 / 0 |
| MCAR, every rate | B2 against TabPFN v2 | `dist_score` | 12 | -5.2% | 0.11 | 20 / 19 / 9 |
| MCAR, every rate | B2 against TabPFN v2 | `sw_score` | 12 | -6.2% | 0.00684 | 18 / 23 / 7 |
| MCAR 20nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 12 | -10.2% | 0.000488 | 9 / 3 / 0 |
| MCAR 20nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 10 | -12.5% | 0.0273 | 6 / 3 / 1 |
| MCAR 20nan | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +13.0% | 0.25 | 2 / 2 / 0 |
| MCAR 20nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 12 | -18.1% | 0.00146 | 9 / 2 / 1 |
| MCAR 20nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 12 | -14.9% | 0.000488 | 9 / 3 / 0 |
| MCAR 20nan | B2 against TabPFN v3.5 | `impute_score` | 12 | +10.4% | 0.000488 | 0 / 1 / 11 |
| MCAR 20nan | B2 against TabPFN v3.5 | `mae_num_z` | 10 | +43.5% | 0.00195 | 0 / 1 / 9 |
| MCAR 20nan | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | -3.6% | 0.625 | 0 / 2 / 2 |
| MCAR 20nan | B2 against TabPFN v3.5 | `dist_score` | 12 | -0.4% | 0.38 | 1 / 6 / 5 |
| MCAR 20nan | B2 against TabPFN v3.5 | `sw_score` | 12 | +1.7% | 0.0771 | 1 / 6 / 5 |
| MCAR 20nan | B2 against TabPFN v2 | `impute_score` | 12 | +1.5% | 0.0342 | 0 / 7 / 5 |
| MCAR 20nan | B2 against TabPFN v2 | `mae_num_z` | 10 | +20.1% | 0.00195 | 0 / 2 / 8 |
| MCAR 20nan | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +5.8% | 0.125 | 1 / 3 / 0 |
| MCAR 20nan | B2 against TabPFN v2 | `dist_score` | 12 | -3.7% | 0.677 | 5 / 2 / 5 |
| MCAR 20nan | B2 against TabPFN v2 | `sw_score` | 12 | -1.8% | 0.97 | 4 / 4 / 4 |
| MCAR 40nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 12 | -7.7% | 0.000488 | 7 / 5 / 0 |
| MCAR 40nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 10 | -16.4% | 0.00977 | 6 / 3 / 1 |
| MCAR 40nan | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +3.6% | 0.25 | 2 / 2 / 0 |
| MCAR 40nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 12 | -17.3% | 0.00244 | 9 / 2 / 1 |
| MCAR 40nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 12 | -12.9% | 0.000488 | 10 / 2 / 0 |
| MCAR 40nan | B2 against TabPFN v3.5 | `impute_score` | 12 | +9.1% | 0.000488 | 0 / 2 / 10 |
| MCAR 40nan | B2 against TabPFN v3.5 | `mae_num_z` | 10 | +40.5% | 0.00195 | 0 / 1 / 9 |
| MCAR 40nan | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | +0.8% | 1 | 2 / 1 / 1 |
| MCAR 40nan | B2 against TabPFN v3.5 | `dist_score` | 12 | +2.8% | 0.266 | 2 / 5 / 5 |
| MCAR 40nan | B2 against TabPFN v3.5 | `sw_score` | 12 | +1.5% | 0.233 | 1 / 6 / 5 |
| MCAR 40nan | B2 against TabPFN v2 | `impute_score` | 12 | +1.9% | 0.0269 | 1 / 7 / 4 |
| MCAR 40nan | B2 against TabPFN v2 | `mae_num_z` | 10 | +8.2% | 0.00195 | 0 / 2 / 8 |
| MCAR 40nan | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +6.7% | 0.125 | 3 / 1 / 0 |
| MCAR 40nan | B2 against TabPFN v2 | `dist_score` | 12 | -5.8% | 0.519 | 5 / 3 / 4 |
| MCAR 40nan | B2 against TabPFN v2 | `sw_score` | 12 | -3.4% | 0.176 | 3 / 7 / 2 |
| MCAR 60nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 12 | -6.7% | 0.000488 | 10 / 2 / 0 |
| MCAR 60nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 10 | -15.7% | 0.0195 | 7 / 2 / 1 |
| MCAR 60nan | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +1.4% | 0.25 | 1 / 3 / 0 |
| MCAR 60nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 12 | -18.0% | 0.00684 | 9 / 0 / 3 |
| MCAR 60nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 12 | -15.0% | 0.00244 | 10 / 2 / 0 |
| MCAR 60nan | B2 against TabPFN v3.5 | `impute_score` | 12 | +9.3% | 0.000488 | 0 / 0 / 12 |
| MCAR 60nan | B2 against TabPFN v3.5 | `mae_num_z` | 10 | +33.2% | 0.00195 | 0 / 2 / 8 |
| MCAR 60nan | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | +2.9% | 0.875 | 1 / 2 / 1 |
| MCAR 60nan | B2 against TabPFN v3.5 | `dist_score` | 12 | +6.3% | 0.176 | 1 / 7 / 4 |
| MCAR 60nan | B2 against TabPFN v3.5 | `sw_score` | 12 | +0.7% | 0.301 | 1 / 7 / 4 |
| MCAR 60nan | B2 against TabPFN v2 | `impute_score` | 12 | +2.8% | 0.0342 | 1 / 5 / 6 |
| MCAR 60nan | B2 against TabPFN v2 | `mae_num_z` | 10 | +6.7% | 0.0137 | 1 / 2 / 7 |
| MCAR 60nan | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +4.3% | 0.125 | 1 / 3 / 0 |
| MCAR 60nan | B2 against TabPFN v2 | `dist_score` | 12 | -7.1% | 0.00488 | 3 / 9 / 0 |
| MCAR 60nan | B2 against TabPFN v2 | `sw_score` | 12 | -10.3% | 0.00928 | 4 / 7 / 1 |
| MCAR 80nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 12 | -3.4% | 0.00342 | 9 / 3 / 0 |
| MCAR 80nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 10 | -7.3% | 0.0645 | 7 / 0 / 3 |
| MCAR 80nan | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +1.0% | 0.75 | 1 / 3 / 0 |
| MCAR 80nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 12 | -10.7% | 0.0269 | 7 / 2 / 3 |
| MCAR 80nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 12 | -11.8% | 0.021 | 9 / 3 / 0 |
| MCAR 80nan | B2 against TabPFN v3.5 | `impute_score` | 12 | +6.9% | 0.000488 | 0 / 1 / 11 |
| MCAR 80nan | B2 against TabPFN v3.5 | `mae_num_z` | 10 | +15.3% | 0.00195 | 0 / 2 / 8 |
| MCAR 80nan | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | +7.4% | 0.375 | 1 / 3 / 0 |
| MCAR 80nan | B2 against TabPFN v3.5 | `dist_score` | 12 | -12.0% | 0.0425 | 5 / 6 / 1 |
| MCAR 80nan | B2 against TabPFN v3.5 | `sw_score` | 12 | -9.4% | 0.021 | 6 / 5 / 1 |
| MCAR 80nan | B2 against TabPFN v2 | `impute_score` | 12 | +4.3% | 0.0342 | 1 / 1 / 10 |
| MCAR 80nan | B2 against TabPFN v2 | `mae_num_z` | 10 | +6.8% | 0.0488 | 1 / 2 / 7 |
| MCAR 80nan | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +10.5% | 0.125 | 2 / 2 / 0 |
| MCAR 80nan | B2 against TabPFN v2 | `dist_score` | 12 | -19.0% | 0.000488 | 7 / 5 / 0 |
| MCAR 80nan | B2 against TabPFN v2 | `sw_score` | 12 | -21.0% | 0.000488 | 7 / 5 / 0 |

## 5. The distribution scores beside the shuffled control (E269)

Median over variants. The control has the right distributions and the wrong rows; its `dist_score` is 0 (E269).

| variants | B2, `dist_score` | TabPFN v2, `dist_score` | TabPFN v3.5, `dist_score` | B2, `sw_score` | TabPFN v2, `sw_score` | TabPFN v3.5, `sw_score` | shuffled truth, `sw_score` |
|---|---|---|---|---|---|---|---|
| MCAR, every rate | 0.328 | 0.443 | 0.363 | 0.462 | 0.550 | 0.469 | 0.479 |
| MCAR 20nan | 0.229 | 0.260 | 0.199 | 0.411 | 0.419 | 0.343 | 0.756 |
| MCAR 40nan | 0.245 | 0.327 | 0.234 | 0.378 | 0.414 | 0.333 | 0.535 |
| MCAR 60nan | 0.373 | 0.465 | 0.352 | 0.489 | 0.534 | 0.412 | 0.377 |
| MCAR 80nan | 0.506 | 0.672 | 0.585 | 0.547 | 0.721 | 0.631 | 0.269 |

## 6. Per variant, `impute_score`

| variant | B2 | TabPFN v2 | TabPFN v3.5 | v3.5 against v2 | B2 against v3.5 |
|---|---|---|---|---|---|
| `climate-model-simulation-crashes_20nan` | 1.011 | 1.004 | 1.001 | -0.3%, none | +1.0%, worse |
| `wall-robot-navigation_20nan` | 0.576 | 0.574 | 0.531 | -7.5%, better | +8.6%, worse |
| `tic-tac-toe_20nan` | 0.706 | 0.712 | 0.633 | -11.2%, better | +11.6%, worse |
| `mfeat-zernike_20nan` | 0.299 | 0.255 | 0.156 | -38.6%, better | +91.3%, worse |
| `segment_20nan` | 0.535 | 0.570 | 0.490 | -14.0%, better | +9.3%, worse |
| `cmc_20nan` | 0.895 | 0.885 | 0.866 | -2.2%, none | +3.4%, none |
| `steel-plates-fault_20nan` | 0.441 | 0.415 | 0.328 | -20.9%, better | +34.3%, worse |
| `wdbc_20nan` | 0.492 | 0.433 | 0.329 | -24.1%, better | +49.9%, worse |
| `texture_20nan` | 0.116 | 0.113 | 0.061 | -45.7%, better | +88.4%, worse |
| `churn_20nan` | 0.770 | 0.763 | 0.762 | -0.2%, better | +1.1%, worse |
| `diabetes_20nan` | 0.892 | 0.863 | 0.856 | -0.8%, none | +4.2%, worse |
| `splice_20nan` | 0.883 | 0.867 | 0.786 | -9.3%, better | +12.4%, worse |
| `climate-model-simulation-crashes_40nan` | 1.016 | 1.002 | 0.999 | -0.3%, none | +1.7%, none |
| `wall-robot-navigation_40nan` | 0.629 | 0.624 | 0.561 | -10.0%, better | +12.0%, worse |
| `tic-tac-toe_40nan` | 0.879 | 0.860 | 0.852 | -0.9%, none | +3.2%, none |
| `mfeat-zernike_40nan` | 0.404 | 0.381 | 0.272 | -28.7%, better | +48.8%, worse |
| `segment_40nan` | 0.565 | 0.532 | 0.475 | -10.7%, better | +18.9%, worse |
| `cmc_40nan` | 0.928 | 0.902 | 0.894 | -0.8%, none | +3.8%, worse |
| `steel-plates-fault_40nan` | 0.550 | 0.543 | 0.432 | -20.5%, better | +27.2%, worse |
| `wdbc_40nan` | 0.545 | 0.482 | 0.429 | -10.8%, none | +26.9%, worse |
| `texture_40nan` | 0.135 | 0.149 | 0.089 | -40.5%, better | +52.7%, worse |
| `churn_40nan` | 0.846 | 0.834 | 0.832 | -0.2%, better | +1.8%, worse |
| `diabetes_40nan` | 0.944 | 0.912 | 0.901 | -1.1%, none | +4.8%, worse |
| `splice_40nan` | 0.928 | 0.922 | 0.874 | -5.3%, better | +6.2%, worse |
| `climate-model-simulation-crashes_60nan` | 1.014 | 1.007 | 0.999 | -0.7%, better | +1.4%, worse |
| `wall-robot-navigation_60nan` | 0.712 | 0.711 | 0.631 | -11.2%, better | +12.7%, worse |
| `tic-tac-toe_60nan` | 0.989 | 0.937 | 0.934 | -0.2%, none | +5.9%, worse |
| `mfeat-zernike_60nan` | 0.550 | 0.544 | 0.431 | -20.6%, better | +27.6%, worse |
| `segment_60nan` | 0.682 | 0.662 | 0.588 | -11.1%, better | +16.0%, worse |
| `cmc_60nan` | 0.971 | 0.938 | 0.933 | -0.6%, none | +4.1%, worse |
| `steel-plates-fault_60nan` | 0.665 | 0.641 | 0.556 | -13.3%, better | +19.6%, worse |
| `wdbc_60nan` | 0.660 | 0.592 | 0.522 | -11.9%, better | +26.4%, worse |
| `texture_60nan` | 0.174 | 0.202 | 0.133 | -34.0%, better | +30.6%, worse |
| `churn_60nan` | 0.910 | 0.897 | 0.893 | -0.5%, better | +2.0%, worse |
| `diabetes_60nan` | 0.994 | 0.952 | 0.943 | -1.0%, better | +5.5%, worse |
| `splice_60nan` | 0.994 | 0.971 | 0.949 | -2.3%, better | +4.8%, worse |
| `climate-model-simulation-crashes_80nan` | 1.025 | 1.006 | 0.998 | -0.9%, better | +2.7%, none |
| `wall-robot-navigation_80nan` | 0.882 | 0.872 | 0.813 | -6.7%, better | +8.5%, worse |
| `tic-tac-toe_80nan` | 1.041 | 0.992 | 0.999 | +0.6%, none | +4.2%, worse |
| `mfeat-zernike_80nan` | 0.795 | 0.748 | 0.696 | -6.9%, better | +14.1%, worse |
| `segment_80nan` | 0.830 | 0.808 | 0.760 | -5.9%, better | +9.2%, worse |
| `cmc_80nan` | 1.032 | 0.989 | 0.981 | -0.8%, none | +5.2%, worse |
| `steel-plates-fault_80nan` | 0.822 | 0.782 | 0.720 | -7.9%, better | +14.2%, worse |
| `wdbc_80nan` | 0.839 | 0.796 | 0.731 | -8.1%, better | +14.7%, worse |
| `texture_80nan` | 0.288 | 0.343 | 0.266 | -22.3%, better | +8.4%, worse |
| `churn_80nan` | 0.989 | 0.950 | 0.948 | -0.2%, better | +4.4%, worse |
| `diabetes_80nan` | 1.041 | 0.992 | 0.987 | -0.5%, none | +5.5%, worse |
| `splice_80nan` | 1.010 | 0.998 | 0.991 | -0.6%, better | +1.9%, worse |
