# E270, stage 3: TabPFN v3.5 against v2, and B2 against v3.5 (ticket 136)

Reader at `ac0b74e`, 120 items, seeds 7001–7003.

Gap = (A − B) / B in paired fold means, negative is A ahead (macro-F1: positive). Better / none / worse is for A, per variant, by the Nadeau–Bengio 95% interval at 1/4. Wilcoxon over tables, each the mean gap of its variants.

## 1. Coverage

- Variants read: 40 of 40. FAILED items: none.
- Left out: none.

## 3. Tallies by mechanism (E236's rule, no general claim)

- MAR 20nan, TabPFN v3.5 against TabPFN v2: **SUPPORTED** (8 / 4 / 0 of 12)
- MAR 20nan, B2 against TabPFN v3.5: **REFUTED** (0 / 3 / 9 of 12)
- MAR 60nan, TabPFN v3.5 against TabPFN v2: **SUPPORTED** (9 / 3 / 0 of 12)
- MAR 60nan, B2 against TabPFN v3.5: **REFUTED** (0 / 3 / 9 of 12)
- self-masking 60nan, TabPFN v3.5 against TabPFN v2: **SUPPORTED** (7 / 0 / 1 of 8)
- self-masking 60nan, B2 against TabPFN v3.5: **REFUTED** (0 / 1 / 7 of 8)
- censoring 60nan, TabPFN v3.5 against TabPFN v2: **REFUTED** (0 / 6 / 2 of 8)
- censoring 60nan, B2 against TabPFN v3.5: **MIXED** (2 / 5 / 1 of 8)

## 4. Every score, no call (p uncorrected)

| variants | A against B | score | tables | median gap | p | better / none / worse |
|---|---|---|---|---|---|---|
| MAR 20nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 12 | -7.8% | 0.000977 | 8 / 4 / 0 |
| MAR 20nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 10 | -4.9% | 0.0137 | 5 / 4 / 1 |
| MAR 20nan | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +9.7% | 0.25 | 2 / 2 / 0 |
| MAR 20nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 12 | -12.7% | 0.00342 | 7 / 4 / 1 |
| MAR 20nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 12 | -13.1% | 0.000977 | 8 / 4 / 0 |
| MAR 20nan | B2 against TabPFN v3.5 | `impute_score` | 12 | +16.2% | 0.000488 | 0 / 3 / 9 |
| MAR 20nan | B2 against TabPFN v3.5 | `mae_num_z` | 10 | +52.0% | 0.00195 | 0 / 2 / 8 |
| MAR 20nan | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | -8.5% | 0.25 | 1 / 1 / 2 |
| MAR 20nan | B2 against TabPFN v3.5 | `dist_score` | 12 | +6.7% | 0.0269 | 1 / 5 / 6 |
| MAR 20nan | B2 against TabPFN v3.5 | `sw_score` | 12 | +7.7% | 0.00488 | 0 / 6 / 6 |
| MAR 20nan | B2 against TabPFN v2 | `impute_score` | 12 | +3.3% | 0.00488 | 0 / 5 / 7 |
| MAR 20nan | B2 against TabPFN v2 | `mae_num_z` | 10 | +31.1% | 0.00195 | 0 / 2 / 8 |
| MAR 20nan | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +1.2% | 0.625 | 1 / 3 / 0 |
| MAR 20nan | B2 against TabPFN v2 | `dist_score` | 12 | -1.6% | 0.47 | 4 / 3 / 5 |
| MAR 20nan | B2 against TabPFN v2 | `sw_score` | 12 | +1.7% | 0.47 | 3 / 5 / 4 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 12 | -5.0% | 0.00244 | 9 / 3 / 0 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 10 | -3.7% | 0.0137 | 5 / 4 / 1 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +5.6% | 0.25 | 3 / 1 / 0 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 12 | -9.4% | 0.00244 | 9 / 1 / 2 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 12 | -10.0% | 0.000977 | 8 / 4 / 0 |
| MAR 60nan | B2 against TabPFN v3.5 | `impute_score` | 12 | +9.7% | 0.000488 | 0 / 3 / 9 |
| MAR 60nan | B2 against TabPFN v3.5 | `mae_num_z` | 10 | +36.8% | 0.00195 | 0 / 0 / 10 |
| MAR 60nan | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | +1.5% | 1 | 1 / 2 / 1 |
| MAR 60nan | B2 against TabPFN v3.5 | `dist_score` | 12 | -2.3% | 0.38 | 2 / 5 / 5 |
| MAR 60nan | B2 against TabPFN v3.5 | `sw_score` | 12 | -0.5% | 0.677 | 2 / 6 / 4 |
| MAR 60nan | B2 against TabPFN v2 | `impute_score` | 12 | +3.3% | 0.0425 | 0 / 6 / 6 |
| MAR 60nan | B2 against TabPFN v2 | `mae_num_z` | 10 | +25.3% | 0.00195 | 0 / 0 / 10 |
| MAR 60nan | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +8.0% | 0.125 | 2 / 2 / 0 |
| MAR 60nan | B2 against TabPFN v2 | `dist_score` | 12 | -8.6% | 0.519 | 5 / 3 / 4 |
| MAR 60nan | B2 against TabPFN v2 | `sw_score` | 12 | -8.7% | 0.11 | 4 / 6 / 2 |
| self-masking 60nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 8 | -10.4% | 0.0156 | 7 / 0 / 1 |
| self-masking 60nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 8 | -17.5% | 0.0156 | 7 / 0 / 1 |
| self-masking 60nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 8 | -20.8% | 0.0156 | 7 / 0 / 1 |
| self-masking 60nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 8 | -18.9% | 0.0156 | 7 / 0 / 1 |
| self-masking 60nan | B2 against TabPFN v3.5 | `impute_score` | 8 | +8.1% | 0.00781 | 0 / 1 / 7 |
| self-masking 60nan | B2 against TabPFN v3.5 | `mae_num_z` | 8 | +27.7% | 0.00781 | 0 / 0 / 8 |
| self-masking 60nan | B2 against TabPFN v3.5 | `dist_score` | 8 | +21.2% | 0.0547 | 0 / 3 / 5 |
| self-masking 60nan | B2 against TabPFN v3.5 | `sw_score` | 8 | +10.1% | 0.0781 | 1 / 3 / 4 |
| self-masking 60nan | B2 against TabPFN v2 | `impute_score` | 8 | -0.2% | 0.742 | 2 / 4 / 2 |
| self-masking 60nan | B2 against TabPFN v2 | `mae_num_z` | 8 | +4.6% | 0.148 | 1 / 2 / 5 |
| self-masking 60nan | B2 against TabPFN v2 | `dist_score` | 8 | -5.1% | 0.0156 | 3 / 5 / 0 |
| self-masking 60nan | B2 against TabPFN v2 | `sw_score` | 8 | -8.6% | 0.0547 | 6 / 1 / 1 |
| censoring 60nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 8 | +0.1% | 0.148 | 0 / 6 / 2 |
| censoring 60nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 8 | +0.2% | 0.641 | 3 / 1 / 4 |
| censoring 60nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 8 | +0.2% | 0.641 | 3 / 1 / 4 |
| censoring 60nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 8 | +0.1% | 0.383 | 2 / 4 / 2 |
| censoring 60nan | B2 against TabPFN v3.5 | `impute_score` | 8 | +0.1% | 0.461 | 2 / 5 / 1 |
| censoring 60nan | B2 against TabPFN v3.5 | `mae_num_z` | 8 | +0.3% | 0.461 | 2 / 2 / 4 |
| censoring 60nan | B2 against TabPFN v3.5 | `dist_score` | 8 | +0.3% | 0.547 | 2 / 2 / 4 |
| censoring 60nan | B2 against TabPFN v3.5 | `sw_score` | 8 | +0.0% | 0.945 | 2 / 4 / 2 |
| censoring 60nan | B2 against TabPFN v2 | `impute_score` | 8 | +0.2% | 0.195 | 1 / 4 / 3 |
| censoring 60nan | B2 against TabPFN v2 | `mae_num_z` | 8 | +0.7% | 0.547 | 2 / 3 / 3 |
| censoring 60nan | B2 against TabPFN v2 | `dist_score` | 8 | +0.7% | 0.547 | 2 / 3 / 3 |
| censoring 60nan | B2 against TabPFN v2 | `sw_score` | 8 | +0.1% | 0.641 | 2 / 4 / 2 |

## 5. The distribution scores beside the shuffled control (E269)

Median over variants. The control has the right distributions and the wrong rows; its `dist_score` is 0 (E269).

| variants | B2, `dist_score` | TabPFN v2, `dist_score` | TabPFN v3.5, `dist_score` | B2, `sw_score` | TabPFN v2, `sw_score` | TabPFN v3.5, `sw_score` | shuffled truth, `sw_score` |
|---|---|---|---|---|---|---|---|
| MAR 20nan | 0.226 | 0.236 | 0.180 | 0.400 | 0.400 | 0.347 | 0.772 |
| MAR 60nan | 0.248 | 0.350 | 0.267 | 0.348 | 0.427 | 0.351 | 0.486 |
| self-masking 60nan | 0.334 | 0.364 | 0.268 | 0.445 | 0.507 | 0.412 | 0.390 |
| censoring 60nan | 0.938 | 0.924 | 0.926 | 0.963 | 0.960 | 0.964 | 0.133 |

## 6. Per variant, `impute_score`

| variant | B2 | TabPFN v2 | TabPFN v3.5 | v3.5 against v2 | B2 against v3.5 |
|---|---|---|---|---|---|
| `climate-model-simulation-crashes_marf_20nan` | 1.009 | 0.995 | 0.997 | +0.3%, none | +1.1%, none |
| `wall-robot-navigation_marf_20nan` | 0.528 | 0.510 | 0.482 | -5.5%, better | +9.5%, worse |
| `tic-tac-toe_marf_20nan` | 0.621 | 0.641 | 0.509 | -20.5%, better | +22.1%, worse |
| `mfeat-zernike_marf_20nan` | 0.304 | 0.216 | 0.147 | -32.0%, better | +107.0%, worse |
| `segment_marf_20nan` | 0.541 | 0.507 | 0.447 | -11.7%, better | +20.8%, none |
| `cmc_marf_20nan` | 0.871 | 0.856 | 0.836 | -2.3%, none | +4.2%, none |
| `steel-plates-fault_marf_20nan` | 0.361 | 0.289 | 0.229 | -21.0%, better | +57.9%, worse |
| `wdbc_marf_20nan` | 0.474 | 0.384 | 0.350 | -8.8%, none | +35.2%, worse |
| `texture_marf_20nan` | 0.108 | 0.107 | 0.054 | -50.0%, better | +100.9%, worse |
| `churn_marf_20nan` | 0.718 | 0.708 | 0.702 | -0.9%, better | +2.3%, worse |
| `diabetes_marf_20nan` | 0.926 | 0.899 | 0.891 | -0.9%, none | +4.0%, worse |
| `splice_marf_20nan` | 0.870 | 0.836 | 0.780 | -6.7%, better | +11.6%, worse |
| `climate-model-simulation-crashes_marf_60nan` | 1.018 | 0.998 | 0.998 | -0.0%, none | +2.1%, worse |
| `wall-robot-navigation_marf_60nan` | 0.624 | 0.586 | 0.554 | -5.3%, better | +12.5%, worse |
| `tic-tac-toe_marf_60nan` | 0.861 | 0.867 | 0.827 | -4.6%, better | +4.1%, none |
| `mfeat-zernike_marf_60nan` | 0.449 | 0.383 | 0.325 | -15.3%, better | +38.4%, worse |
| `segment_marf_60nan` | 0.615 | 0.611 | 0.548 | -10.3%, better | +12.2%, worse |
| `cmc_marf_60nan` | 0.855 | 0.830 | 0.817 | -1.6%, none | +4.7%, none |
| `steel-plates-fault_marf_60nan` | 0.548 | 0.522 | 0.470 | -10.0%, better | +16.7%, worse |
| `wdbc_marf_60nan` | 0.618 | 0.520 | 0.527 | +1.5%, none | +17.1%, none |
| `texture_marf_60nan` | 0.130 | 0.146 | 0.089 | -38.9%, better | +44.8%, worse |
| `churn_marf_60nan` | 0.847 | 0.818 | 0.814 | -0.4%, better | +4.0%, worse |
| `diabetes_marf_60nan` | 1.007 | 0.971 | 0.956 | -1.5%, better | +5.3%, worse |
| `splice_marf_60nan` | 0.932 | 0.928 | 0.869 | -6.4%, better | +7.2%, worse |
| `climate-model-simulation-crashes_probit_60nan` | 1.015 | 0.969 | 0.977 | +0.8%, worse | +3.9%, worse |
| `wall-robot-navigation_probit_60nan` | 0.731 | 0.757 | 0.682 | -9.9%, better | +7.2%, worse |
| `mfeat-zernike_probit_60nan` | 0.609 | 0.612 | 0.517 | -15.5%, better | +17.8%, worse |
| `segment_probit_60nan` | 0.739 | 0.727 | 0.678 | -6.7%, better | +8.9%, worse |
| `steel-plates-fault_probit_60nan` | 0.695 | 0.694 | 0.618 | -10.8%, better | +12.3%, worse |
| `wdbc_probit_60nan` | 0.709 | 0.707 | 0.594 | -15.9%, better | +19.2%, worse |
| `texture_probit_60nan` | 0.222 | 0.306 | 0.215 | -29.8%, better | +3.4%, none |
| `diabetes_probit_60nan` | 0.986 | 0.993 | 0.943 | -5.1%, better | +4.6%, worse |
| `climate-model-simulation-crashes_censor_60nan` | 1.000 | 1.000 | 1.000 | -0.0%, none | +0.0%, none |
| `wall-robot-navigation_censor_60nan` | 0.996 | 0.993 | 0.998 | +0.5%, worse | -0.3%, better |
| `mfeat-zernike_censor_60nan` | 0.902 | 0.897 | 0.898 | +0.1%, none | +0.4%, none |
| `segment_censor_60nan` | 0.998 | 0.996 | 0.996 | +0.0%, none | +0.1%, none |
| `steel-plates-fault_censor_60nan` | 0.996 | 0.995 | 0.995 | +0.0%, none | +0.1%, none |
| `wdbc_censor_60nan` | 0.903 | 0.924 | 0.924 | -0.0%, none | -2.2%, better |
| `texture_censor_60nan` | 0.837 | 0.711 | 0.741 | +4.2%, worse | +13.0%, worse |
| `diabetes_censor_60nan` | 0.993 | 0.985 | 0.991 | +0.6%, none | +0.2%, none |
