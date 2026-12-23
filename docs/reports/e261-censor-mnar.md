# E261: Censor-MNAR on five large tables (ticket 130)

Read 2026-12-23 19:19 GMT-3 from commit `22eb7b8764e12de39c63eb5ee92670aef9f92b33`, command `scripts/explore/e261_read.py read`, 16 processes.

Seeds and tables were read before (E236, E237, E240, E247), a declared deviation from ADR 0026; the gaps are new.

## Coverage and gates

| source | directory | items with five folds (found / expected) |
|---|---|---|
| B2, its ledgers and nine live baselines | `e236-b2-b2` | 12 / 12 |
| B2, its ledgers and nine live baselines | `e237-b1-b2` | 12 / 12 |
| B2, its ledgers and nine live baselines | `e237-b3-b2` | 6 / 6 |
| B2, its ledgers and nine live baselines | `e247-b2` | 3 / 3 |
| B2, its ledgers and nine live baselines | `e261-b2` | 53 / 53 |
| B2, its ledgers and nine live baselines | `e261-b2-medusa1` | 4 / 4 |
| classics fills | `e238-panel/classics/fills` | 30 / 30 |
| classics fills | `e261-classics/fills` | 60 / 60 |
| classics records | `e238-panel/classics` | 30 / 30 |
| classics records | `e261-classics` | 60 / 60 |
| tabpfn fills | `e238-offline/tabpfn/fills` | 18 / 18 |
| tabpfn fills | `e238-panel/tabpfn/fills` | 12 / 12 |
| tabpfn fills | `e247-tabpfn/tabpfn/fills` | 3 / 3 |
| tabpfn fills | `e261-tabpfn/tabpfn/fills` | 57 / 57 |
| tabpfn records | `e236-offline/tabpfn` | 30 / 30 |
| tabpfn records | `e247-tabpfn/tabpfn` | 3 / 3 |
| tabpfn records | `e261-tabpfn/tabpfn` | 57 / 57 |
| vae fills | `e261-vae/fills` | 84 / 84 |
| vae records | `e261-vae` | 84 / 84 |

Every gate passed: finite folds; mean/mode of every offline file equal to the B2 run's; the same rows and divisor on both sides of each pair; every fill rescoring to its record within 0.005. Beyond rel 1e-6, so read but listed:

| method | item | largest fold drift of `impute_score` |
|---|---|---|
| kNN-5 | pendigits_censor_40nan_s7003 | 1.99e-06 |
| kNN-10 | pendigits_censor_40nan_s7003 | 2.47e-06 |
| kNN-5 | texture_censor_40nan_s7003 | 5.31e-06 |
| kNN-5 | texture_censor_60nan_s7002 | 1.24e-06 |
| kNN-5 | wall-robot-navigation_censor_60nan_s7003 | 2.39e-05 |
| kNN-10 | wall-robot-navigation_censor_60nan_s7003 | 1.96e-05 |
| TabPFN v2 | pendigits_40nan_s7002 | 7.24e-07 |

## 1. Calls

- **P1, sign (low severity): SUPPORTED.** B2's mean aligned bias is above 0 on 14 of 14 Censor variants, and its interval at 1 − 0.05/14 lies below 0 on 0. Supported if above 0 in all; refuted if any interval lies below 0; mixed otherwise. Without the columns of tie share over 0.5, no call: supported.
- **P2, B2 against `bar` on `impute_score`: REFUTED, variants better / none / worse 0 / 2 / 6 of 8.**
- **P2, B2 against TabPFN v2 on `impute_score`: REFUTED, variants better / none / worse 0 / 1 / 7 of 8.**
- P2's rule: supported if better on at least 4 and worse on at most 1; refuted if worse on more than it is better; mixed otherwise. Better or worse is a p under 0.05, two-sided from the Nadeau–Bengio statistic at 1/4 (14 degrees of freedom), Holm-adjusted over the two opponents within the variant.
- **P3, does modelling the mechanism shrink the bias it adds: SUPPORTED, variants better / none / worse 6 / 0 / 0 of the 6 primary variants that pass the filter.** No call if fewer than 4 pass; supported if better on at least half of them and worse on at most 1; refuted if worse on more than better; mixed otherwise. With a fixed 4 in place of half: supported.

Every interval is Nadeau–Bengio's over the 15 (seed, fold) pairs, 95% at 1/4 unless said otherwise. NB 2/7 and the old t (plain interval, every seed agreeing) stand beside and carry no call. The LOD reference fills each gap with the column's most extreme observed value of the training fold on the censored side; it is told the side, so it is no opponent.

## 2. The variants

Rows without any observed feature are scored like every other row. Tied: the columns where over half of the hidden cells equal the most extreme observed value, so that a draw and not the mechanism chose them.

| Censor variant | partner | censored left / right | tied | left complete | rows without an observed feature | same, partner |
|---|---|---|---|---|---|---|
| letter_censor_40nan | letter_40nan | 8 / 8 | — | — | 0 | 0 |
| letter_censor_60nan | letter_60nan | 8 / 8 | xegvy, yegvx | — | 3 | 11 |
| pendigits_censor_40nan | pendigits_40nan | 8 / 8 | — | — | 0 | 0 |
| pendigits_censor_60nan | pendigits_60nan | 8 / 8 | — | — | 0 | 1 |
| texture_censor_40nan | texture_40nan | 20 / 20 | — | — | 0 | 0 |
| texture_censor_60nan | texture_60nan | 20 / 20 | — | — | 0 | 0 |
| wall-robot-navigation_censor_40nan | wall-robot-navigation_40nan | 12 / 12 | — | — | 0 | 0 |
| wall-robot-navigation_censor_60nan | wall-robot-navigation_60nan | 12 / 12 | — | — | 0 | 0 |
| mimic-wide-donor_censor_20nan | mimic-wide-donor_mcar_20nan | 11 / 12 | spo2 | — | 0 | 0 |
| letter_censorq25_25nan | letter_censorq25ctl_25nan | 8 / 8 | — | — | 0 | 0 |
| pendigits_censorq25_25nan | pendigits_censorq25ctl_25nan | 6 / 8 | — | input15, input16 | 0 | 0 |
| texture_censorq25_25nan | texture_censorq25ctl_25nan | 20 / 20 | — | — | 0 | 0 |
| wall-robot-navigation_censorq25_25nan | wall-robot-navigation_censorq25ctl_25nan | 12 / 11 | — | V9 | 0 | 0 |
| mimic-wide-donor_censorq25_25nan | mimic-wide-donor_censorq25ctl_25nan | 11 / 12 | — | — | 0 | 0 |

## 3. P1: B2's aligned bias

Above 0: the fills were pulled toward the observed side. Below 0: they overshoot the hidden values. Unit: the complete table's training-row standard deviations, beside it the variant's own fold-scaler units. The readings are the 95% ones.

| variant | mean [1 − 0.05/14] | 95%, NB 1/4 | 95%, NB 2/7 | 95%, old t | own scaler [95%] | without tied columns [1 − 0.05/14] | same, own scaler [95%] |
|---|---|---|---|---|---|---|---|
| letter_censor_40nan | +1.0548 [+1.0389, +1.0708] | above 0 | above 0 | above 0 | +1.5603 [+1.5472, +1.5733] | +1.0548 [+1.0389, +1.0708] | +1.5603 [+1.5472, +1.5733] |
| letter_censor_60nan | +1.1319 [+1.1170, +1.1468] | above 0 | above 0 | above 0 | +1.8516 [+1.8359, +1.8674] | +1.1361 [+1.1199, +1.1523] | +1.8889 [+1.8712, +1.9066] |
| pendigits_censor_40nan | +1.0853 [+1.0721, +1.0986] | above 0 | above 0 | above 0 | +2.2669 [+2.2482, +2.2856] | +1.0853 [+1.0721, +1.0986] | +2.2669 [+2.2482, +2.2856] |
| pendigits_censor_60nan | +1.3249 [+1.3111, +1.3388] | above 0 | above 0 | above 0 | +39.9512 [+34.5491, +45.3532] | +1.3249 [+1.3111, +1.3388] | +39.9512 [+34.5491, +45.3532] |
| texture_censor_40nan | +0.7254 [+0.6798, +0.7709] | above 0 | above 0 | above 0 | +1.1052 [+1.0635, +1.1469] | +0.7254 [+0.6798, +0.7709] | +1.1052 [+1.0635, +1.1469] |
| texture_censor_60nan | +1.1121 [+1.0547, +1.1696] | above 0 | above 0 | above 0 | +2.0115 [+1.9472, +2.0758] | +1.1121 [+1.0547, +1.1696] | +2.0115 [+1.9472, +2.0758] |
| wall-robot-navigation_censor_40nan | +1.4236 [+1.3941, +1.4531] | above 0 | above 0 | above 0 | +4.0786 [+4.0246, +4.1326] | +1.4236 [+1.3941, +1.4531] | +4.0786 [+4.0246, +4.1326] |
| wall-robot-navigation_censor_60nan | +1.4402 [+1.4169, +1.4635] | above 0 | above 0 | above 0 | +5.6811 [+5.6156, +5.7466] | +1.4402 [+1.4169, +1.4635] | +5.6811 [+5.6156, +5.7466] |
| mimic-wide-donor_censor_20nan | +1.1986 [+1.1739, +1.2232] | above 0 | above 0 | above 0 | +2.0961 [+2.0722, +2.1199] | +1.1842 [+1.1598, +1.2086] | +2.1221 [+2.0980, +2.1462] |
| letter_censorq25_25nan | +1.1496 [+1.1306, +1.1686] | above 0 | above 0 | above 0 | +1.5147 [+1.4995, +1.5299] | +1.1496 [+1.1306, +1.1686] | +1.5147 [+1.4995, +1.5299] |
| pendigits_censorq25_25nan | +0.9955 [+0.9679, +1.0230] | above 0 | above 0 | above 0 | +1.6474 [+1.6204, +1.6744] | +0.9955 [+0.9679, +1.0230] | +1.6474 [+1.6204, +1.6744] |
| texture_censorq25_25nan | +0.5297 [+0.4977, +0.5618] | above 0 | above 0 | above 0 | +0.7145 [+0.6888, +0.7403] | +0.5297 [+0.4977, +0.5618] | +0.7145 [+0.6888, +0.7403] |
| wall-robot-navigation_censorq25_25nan | +1.4746 [+1.4467, +1.5026] | above 0 | above 0 | above 0 | +3.7481 [+3.6962, +3.8000] | +1.4746 [+1.4467, +1.5026] | +3.7481 [+3.6962, +3.8000] |
| mimic-wide-donor_censorq25_25nan | +1.1879 [+1.1732, +1.2026] | above 0 | above 0 | above 0 | +2.2325 [+2.2164, +2.2485] | +1.1879 [+1.1732, +1.2026] | +2.2325 [+2.2164, +2.2485] |

### Every method, no call, in the complete table's training-row standard deviations

Mean ± half of the 95% interval; above 0, pulled toward the observed side.

| method | letter_censor_40nan | letter_censor_60nan | pendigits_censor_40nan | pendigits_censor_60nan | texture_censor_40nan | texture_censor_60nan | wall-robot-navigation_censor_40nan | wall-robot-navigation_censor_60nan | mimic-wide-donor_censor_20nan | letter_censorq25_25nan | pendigits_censorq25_25nan | texture_censorq25_25nan | wall-robot-navigation_censorq25_25nan | mimic-wide-donor_censorq25_25nan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B2 | +1.055 ± 0.010 | +1.132 ± 0.009 | +1.085 ± 0.008 | +1.325 ± 0.009 | +0.725 ± 0.028 | +1.112 ± 0.035 | +1.424 ± 0.018 | +1.440 ± 0.014 | +1.199 ± 0.015 | +1.150 ± 0.012 | +0.995 ± 0.017 | +0.530 ± 0.020 | +1.475 ± 0.017 | +1.188 ± 0.009 |
| mean/mode | +1.517 ± 0.004 | +1.541 ± 0.004 | +1.657 ± 0.006 | +1.654 ± 0.007 | +1.549 ± 0.020 | +1.607 ± 0.018 | +1.380 ± 0.006 | +1.368 ± 0.005 | +1.901 ± 0.009 | +1.735 ± 0.005 | +1.781 ± 0.008 | +1.584 ± 0.020 | +1.503 ± 0.008 | +1.623 ± 0.006 |
| kNN-5 | +1.573 ± 0.006 | +1.538 ± 0.004 | +1.573 ± 0.009 | +1.581 ± 0.007 | +1.200 ± 0.026 | +1.237 ± 0.020 | +1.466 ± 0.010 | +1.343 ± 0.010 | +1.716 ± 0.013 | +1.563 ± 0.007 | +1.233 ± 0.009 | +0.706 ± 0.025 | +1.477 ± 0.012 | +1.636 ± 0.007 |
| kNN-10 | +1.569 ± 0.005 | +1.538 ± 0.005 | +1.567 ± 0.008 | +1.583 ± 0.007 | +1.195 ± 0.025 | +1.240 ± 0.020 | +1.461 ± 0.009 | +1.346 ± 0.010 | +1.718 ± 0.012 | +1.580 ± 0.006 | +1.251 ± 0.009 | +0.721 ± 0.026 | +1.471 ± 0.010 | +1.629 ± 0.007 |
| HGB | +1.047 ± 0.005 | +1.124 ± 0.005 | +1.072 ± 0.010 | +1.313 ± 0.011 | +0.694 ± 0.019 | +0.953 ± 0.018 | +1.455 ± 0.020 | +1.462 ± 0.013 | +1.236 ± 0.013 | +1.154 ± 0.007 | +0.973 ± 0.010 | +0.602 ± 0.019 | +1.499 ± 0.017 | +1.189 ± 0.007 |
| LightGBM | +1.048 ± 0.007 | +1.125 ± 0.006 | +1.076 ± 0.011 | +1.314 ± 0.011 | +0.704 ± 0.020 | +0.958 ± 0.019 | +1.455 ± 0.019 | +1.463 ± 0.018 | +1.234 ± 0.012 | +1.154 ± 0.007 | +0.974 ± 0.013 | +0.602 ± 0.018 | +1.500 ± 0.013 | +1.188 ± 0.007 |
| missForest | +1.270 ± 0.012 | +1.279 ± 0.018 | +1.242 ± 0.008 | +1.496 ± 0.016 | +0.846 ± 0.048 | +1.219 ± 0.065 | +1.575 ± 0.023 | +1.545 ± 0.030 | +1.413 ± 0.012 | +1.324 ± 0.012 | +1.140 ± 0.011 | +0.694 ± 0.021 | +1.545 ± 0.025 | +1.352 ± 0.007 |
| ICE | +1.384 ± 0.025 | +1.486 ± 0.013 | +1.431 ± 0.020 | +1.612 ± 0.012 | +1.185 ± 0.032 | +1.575 ± 0.029 | +1.441 ± 0.016 | +1.414 ± 0.024 | +1.255 ± 0.012 | +1.350 ± 0.008 | +1.011 ± 0.009 | +0.686 ± 0.018 | +1.484 ± 0.024 | +1.234 ± 0.008 |
| SoftImpute | +1.454 ± 0.012 | +1.521 ± 0.008 | +1.521 ± 0.017 | +1.622 ± 0.008 | +1.223 ± 0.028 | +1.446 ± 0.026 | +1.444 ± 0.014 | +1.410 ± 0.013 | +1.239 ± 0.017 | +1.433 ± 0.010 | +1.244 ± 0.012 | +0.856 ± 0.038 | +1.509 ± 0.015 | +1.311 ± 0.014 |
| condexp | +1.455 ± 0.005 | +1.507 ± 0.005 | +1.614 ± 0.006 | +1.638 ± 0.008 | +1.616 ± 0.027 | +1.502 ± 0.029 | +1.416 ± 0.010 | +1.392 ± 0.008 | +1.538 ± 0.010 | +1.544 ± 0.006 | +1.584 ± 0.009 | +1.230 ± 0.017 | +1.476 ± 0.011 | +1.497 ± 0.007 |
| TabPFN v2 | +0.991 ± 0.010 | +1.072 ± 0.010 | +1.064 ± 0.011 | +1.314 ± 0.007 | +0.697 ± 0.018 | +0.996 ± 0.019 | +1.512 ± 0.019 | +1.484 ± 0.014 | +1.208 ± 0.013 | +1.081 ± 0.009 | +0.969 ± 0.010 | +0.618 ± 0.020 | +1.575 ± 0.024 | +1.170 ± 0.014 |
| MIWAE | +1.398 ± 0.023 | +1.464 ± 0.015 | +1.296 ± 0.027 | +1.603 ± 0.017 | +0.945 ± 0.060 | +1.444 ± 0.030 | +1.389 ± 0.023 | +1.409 ± 0.028 | +1.379 ± 0.011 | +1.434 ± 0.022 | +1.063 ± 0.033 | +0.393 ± 0.015 | +1.288 ± 0.026 | +1.340 ± 0.009 |
| not-MIWAE | +0.965 ± 0.074 | +0.802 ± 0.062 | +0.805 ± 0.104 | +1.172 ± 0.236 | -0.059 ± 0.030 | -0.118 ± 0.320 | +0.863 ± 0.136 | +0.678 ± 0.123 | +1.159 ± 0.060 | +1.094 ± 0.164 | +0.399 ± 0.083 | -0.024 ± 0.033 | +1.219 ± 0.184 | +1.115 ± 0.185 |
| LOD (told the side) | +0.702 ± 0.004 | +0.748 ± 0.004 | +0.700 ± 0.006 | +0.991 ± 0.006 | +0.613 ± 0.017 | +0.829 ± 0.018 | +0.678 ± 0.007 | +0.732 ± 0.005 | +0.527 ± 0.008 | +0.809 ± 0.004 | +0.644 ± 0.007 | +0.504 ± 0.016 | +0.620 ± 0.008 | +0.668 ± 0.005 |

Without the tied columns, on the variants that have one:

| method | letter_censor_60nan | mimic-wide-donor_censor_20nan |
|---|---|---|
| B2 | +1.136 ± 0.010 | +1.184 ± 0.015 |
| mean/mode | +1.544 ± 0.005 | +1.907 ± 0.010 |
| kNN-5 | +1.544 ± 0.005 | +1.721 ± 0.013 |
| kNN-10 | +1.544 ± 0.005 | +1.723 ± 0.012 |
| HGB | +1.123 ± 0.006 | +1.224 ± 0.012 |
| LightGBM | +1.125 ± 0.006 | +1.222 ± 0.012 |
| missForest | +1.280 ± 0.014 | +1.406 ± 0.013 |
| ICE | +1.493 ± 0.012 | +1.243 ± 0.013 |
| SoftImpute | +1.520 ± 0.007 | +1.223 ± 0.017 |
| condexp | +1.506 ± 0.007 | +1.537 ± 0.011 |
| TabPFN v2 | +1.067 ± 0.010 | +1.194 ± 0.013 |
| MIWAE | +1.470 ± 0.015 | +1.368 ± 0.013 |
| not-MIWAE | +0.773 ± 0.064 | +1.139 ± 0.062 |
| LOD (told the side) | +0.793 ± 0.005 | +0.551 ± 0.008 |

### Every method, no call, in the variant's own fold-scaler units

Mean ± half of the 95% interval; above 0, pulled toward the observed side.

| method | letter_censor_40nan | letter_censor_60nan | pendigits_censor_40nan | pendigits_censor_60nan | texture_censor_40nan | texture_censor_60nan | wall-robot-navigation_censor_40nan | wall-robot-navigation_censor_60nan | mimic-wide-donor_censor_20nan | letter_censorq25_25nan | pendigits_censorq25_25nan | texture_censorq25_25nan | wall-robot-navigation_censorq25_25nan | mimic-wide-donor_censorq25_25nan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B2 | +1.560 ± 0.013 | +1.852 ± 0.016 | +2.267 ± 0.019 | +39.951 ± 5.402 | +1.105 ± 0.042 | +2.011 ± 0.064 | +4.079 ± 0.054 | +5.681 ± 0.066 | +2.096 ± 0.024 | +1.515 ± 0.015 | +1.647 ± 0.027 | +0.715 ± 0.026 | +3.748 ± 0.052 | +2.232 ± 0.016 |
| mean/mode | +2.227 ± 0.006 | +2.495 ± 0.008 | +3.278 ± 0.014 | +40.843 ± 5.394 | +2.295 ± 0.032 | +2.841 ± 0.043 | +4.196 ± 0.047 | +5.763 ± 0.064 | +2.956 ± 0.017 | +2.279 ± 0.007 | +2.827 ± 0.011 | +2.092 ± 0.027 | +3.895 ± 0.056 | +2.852 ± 0.014 |
| kNN-5 | +2.308 ± 0.009 | +2.487 ± 0.007 | +3.153 ± 0.020 | +40.673 ± 5.396 | +1.824 ± 0.039 | +2.224 ± 0.043 | +4.222 ± 0.044 | +5.751 ± 0.065 | +2.728 ± 0.020 | +2.062 ± 0.008 | +2.000 ± 0.015 | +0.959 ± 0.032 | +3.814 ± 0.050 | +2.856 ± 0.015 |
| kNN-10 | +2.301 ± 0.008 | +2.487 ± 0.008 | +3.141 ± 0.018 | +40.680 ± 5.396 | +1.816 ± 0.037 | +2.232 ± 0.043 | +4.215 ± 0.045 | +5.755 ± 0.065 | +2.731 ± 0.020 | +2.085 ± 0.008 | +2.029 ± 0.015 | +0.975 ± 0.034 | +3.810 ± 0.050 | +2.848 ± 0.014 |
| HGB | +1.550 ± 0.007 | +1.836 ± 0.010 | +2.220 ± 0.021 | +39.853 ± 5.417 | +1.048 ± 0.029 | +1.726 ± 0.039 | +4.094 ± 0.055 | +5.695 ± 0.066 | +2.137 ± 0.020 | +1.521 ± 0.009 | +1.601 ± 0.018 | +0.802 ± 0.025 | +3.732 ± 0.055 | +2.230 ± 0.014 |
| LightGBM | +1.551 ± 0.010 | +1.837 ± 0.011 | +2.231 ± 0.022 | +39.858 ± 5.416 | +1.064 ± 0.031 | +1.737 ± 0.041 | +4.090 ± 0.055 | +5.697 ± 0.070 | +2.135 ± 0.020 | +1.520 ± 0.009 | +1.602 ± 0.021 | +0.802 ± 0.024 | +3.733 ± 0.054 | +2.229 ± 0.014 |
| missForest | +1.877 ± 0.017 | +2.077 ± 0.021 | +2.525 ± 0.017 | +40.337 ± 5.405 | +1.249 ± 0.075 | +2.162 ± 0.121 | +4.238 ± 0.053 | +5.810 ± 0.062 | +2.347 ± 0.021 | +1.745 ± 0.017 | +1.860 ± 0.017 | +0.914 ± 0.027 | +3.821 ± 0.066 | +2.456 ± 0.014 |
| ICE | +2.040 ± 0.035 | +2.407 ± 0.022 | +2.865 ± 0.037 | +40.719 ± 5.398 | +1.767 ± 0.052 | +2.788 ± 0.060 | +4.168 ± 0.054 | +5.772 ± 0.074 | +2.168 ± 0.021 | +1.782 ± 0.010 | +1.671 ± 0.013 | +0.900 ± 0.024 | +3.784 ± 0.062 | +2.298 ± 0.015 |
| SoftImpute | +2.136 ± 0.017 | +2.453 ± 0.013 | +3.061 ± 0.030 | +40.721 ± 5.396 | +1.847 ± 0.045 | +2.580 ± 0.049 | +4.171 ± 0.051 | +5.715 ± 0.069 | +2.144 ± 0.023 | +1.884 ± 0.012 | +2.015 ± 0.018 | +1.156 ± 0.051 | +3.820 ± 0.056 | +2.404 ± 0.023 |
| condexp | +2.137 ± 0.007 | +2.436 ± 0.010 | +3.209 ± 0.016 | +40.801 ± 5.394 | +2.399 ± 0.042 | +2.666 ± 0.060 | +4.199 ± 0.051 | +5.763 ± 0.061 | +2.520 ± 0.019 | +2.033 ± 0.008 | +2.551 ± 0.013 | +1.645 ± 0.023 | +3.819 ± 0.060 | +2.673 ± 0.015 |
| TabPFN v2 | +1.470 ± 0.014 | +1.750 ± 0.017 | +2.218 ± 0.021 | +39.964 ± 5.392 | +1.054 ± 0.028 | +1.790 ± 0.040 | +4.125 ± 0.051 | +5.701 ± 0.064 | +2.099 ± 0.023 | +1.424 ± 0.012 | +1.597 ± 0.016 | +0.815 ± 0.026 | +3.822 ± 0.048 | +2.207 ± 0.024 |
| MIWAE | +2.058 ± 0.034 | +2.371 ± 0.026 | +2.644 ± 0.050 | +40.737 ± 5.393 | +1.435 ± 0.090 | +2.556 ± 0.061 | +4.022 ± 0.059 | +5.705 ± 0.068 | +2.323 ± 0.023 | +1.894 ± 0.029 | +1.738 ± 0.053 | +0.522 ± 0.018 | +3.551 ± 0.055 | +2.455 ± 0.019 |
| not-MIWAE | +1.442 ± 0.127 | +1.290 ± 0.098 | +1.932 ± 0.232 | +39.634 ± 5.317 | -0.047 ± 0.042 | -0.019 ± 0.595 | +2.971 ± 0.172 | +4.289 ± 0.300 | +2.020 ± 0.068 | +1.470 ± 0.231 | +0.696 ± 0.131 | -0.000 ± 0.035 | +3.516 ± 0.355 | +2.145 ± 0.277 |
| LOD (told the side) | +1.039 ± 0.005 | +1.248 ± 0.007 | +1.524 ± 0.013 | +37.686 ± 5.195 | +0.945 ± 0.027 | +1.532 ± 0.038 | +2.788 ± 0.048 | +4.220 ± 0.063 | +1.192 ± 0.016 | +1.071 ± 0.006 | +1.084 ± 0.011 | +0.689 ± 0.021 | +2.262 ± 0.055 | +1.371 ± 0.013 |

Without the tied columns, on the variants that have one:

| method | letter_censor_60nan | mimic-wide-donor_censor_20nan |
|---|---|---|
| B2 | +1.889 ± 0.018 | +2.122 ± 0.024 |
| mean/mode | +2.539 ± 0.009 | +3.009 ± 0.018 |
| kNN-5 | +2.535 ± 0.008 | +2.778 ± 0.021 |
| kNN-10 | +2.535 ± 0.009 | +2.781 ± 0.021 |
| HGB | +1.866 ± 0.011 | +2.166 ± 0.020 |
| LightGBM | +1.868 ± 0.012 | +2.163 ± 0.021 |
| missForest | +2.109 ± 0.026 | +2.382 ± 0.021 |
| ICE | +2.453 ± 0.022 | +2.197 ± 0.022 |
| SoftImpute | +2.489 ± 0.012 | +2.169 ± 0.024 |
| condexp | +2.472 ± 0.012 | +2.564 ± 0.020 |
| TabPFN v2 | +1.773 ± 0.019 | +2.125 ± 0.023 |
| MIWAE | +2.417 ± 0.027 | +2.355 ± 0.026 |
| not-MIWAE | +1.268 ± 0.101 | +2.039 ± 0.070 |
| LOD (told the side) | +1.337 ± 0.008 | +1.246 ± 0.017 |

### Fills beyond the cut

Share of all fills past the column's most extreme observed value in the whole variant, on the cut side, where almost every hidden value lies (a tied one lies on it). Mean over the folds; 0% for a method that never leaves the observed range.

| method | letter_censor_40nan | letter_censor_60nan | pendigits_censor_40nan | pendigits_censor_60nan | texture_censor_40nan | texture_censor_60nan | wall-robot-navigation_censor_40nan | wall-robot-navigation_censor_60nan | mimic-wide-donor_censor_20nan | letter_censorq25_25nan | pendigits_censorq25_25nan | texture_censorq25_25nan | wall-robot-navigation_censorq25_25nan | mimic-wide-donor_censorq25_25nan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B2 | 9.0% | 7.5% | 4.5% | 2.3% | 21.5% | 5.3% | 2.8% | 2.1% | 6.4% | 17.7% | 5.9% | 41.6% | 2.5% | 8.1% |
| mean/mode | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| kNN-5 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| kNN-10 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| HGB | 8.4% | 8.8% | 2.6% | 2.0% | 14.7% | 9.0% | 1.9% | 1.7% | 0.9% | 13.3% | 3.2% | 13.3% | 1.8% | 1.5% |
| LightGBM | 8.3% | 8.7% | 2.2% | 1.9% | 11.2% | 7.5% | 1.9% | 1.6% | 1.2% | 13.3% | 3.1% | 13.2% | 1.9% | 1.6% |
| missForest | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| ICE | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| SoftImpute | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| condexp | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| TabPFN v2 | 0.9% | 0.4% | 0.0% | 0.0% | 1.6% | 0.0% | 0.0% | 0.0% | 3.4% | 0.9% | 0.2% | 11.8% | 0.6% | 1.3% |
| MIWAE | 0.2% | 0.2% | 0.1% | 0.0% | 9.0% | 0.1% | 3.6% | 0.6% | 5.8% | 3.1% | 6.6% | 60.9% | 7.9% | 4.5% |
| not-MIWAE | 28.5% | 38.4% | 57.6% | 44.1% | 95.2% | 94.5% | 59.6% | 63.4% | 14.7% | 33.7% | 71.8% | 93.8% | 34.4% | 29.1% |
| LOD (told the side) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## 4. P2: B2 against `bar` and TabPFN v2

Lower is better on the three scores; gap = (B2 − opponent) / opponent of the means, and B2 − opponent, below 0 with B2 ahead. `bar` is the best of mean/mode, kNN-5, kNN-10, HGB and LightGBM per run, on the five-fold mean of the score shown.

### `impute_score`, the 8 primary variants: the registered call (section 1)

| variant | opponent (`bar`'s member on seeds 7001, 7002, 7003) | B2 | opponent | gap | B2 − opponent [NB 1/4] | p | Holm p | **on Holm p** | unadjusted NB 1/4 | unadjusted NB 2/7 | unadjusted old t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| letter_censor_40nan | `bar` (hgb, hgb, hgb) | 0.7953 | 0.7845 | +1.4% | +0.0108 [+0.0054, +0.0162] | 0.000775 | 0.000775 | worse | worse | worse | worse |
| letter_censor_40nan | TabPFN v2 | 0.7953 | 0.7419 | +7.2% | +0.0533 [+0.0466, +0.0600] | 8.75e-11 | 1.75e-10 | worse | worse | worse | worse |
| letter_censor_60nan | `bar` (hgb, hgb, hgb) | 0.8209 | 0.8103 | +1.3% | +0.0106 [+0.0058, +0.0154] | 0.000301 | 0.000301 | worse | worse | worse | worse |
| letter_censor_60nan | TabPFN v2 | 0.8209 | 0.7773 | +5.6% | +0.0435 [+0.0368, +0.0503] | 1.52e-09 | 3.04e-09 | worse | worse | worse | worse |
| pendigits_censor_40nan | `bar` (hgb, hgb, hgb) | 0.8123 | 0.7848 | +3.5% | +0.0275 [+0.0215, +0.0335] | 1.13e-07 | 2.27e-07 | worse | worse | worse | worse |
| pendigits_censor_40nan | TabPFN v2 | 0.8123 | 0.7934 | +2.4% | +0.0189 [+0.0136, +0.0241] | 1.97e-06 | 1.97e-06 | worse | worse | worse | worse |
| pendigits_censor_60nan | `bar` (hgb, lgbm, hgb) | 0.9994 | 0.9988 | +0.1% | +0.0006 [-0.0000, +0.0013] | 0.0588 | 0.115 | none | none | none | worse |
| pendigits_censor_60nan | TabPFN v2 | 0.9994 | 0.9999 | -0.1% | -0.0006 [-0.0011, +0.0000] | 0.0575 | 0.115 | none | none | none | better |
| texture_censor_40nan | `bar` (hgb, hgb, hgb) | 0.6155 | 0.5540 | +11.1% | +0.0615 [+0.0388, +0.0842] | 4.57e-05 | 9.15e-05 | worse | worse | worse | worse |
| texture_censor_40nan | TabPFN v2 | 0.6155 | 0.5623 | +9.5% | +0.0532 [+0.0303, +0.0761] | 0.0002 | 0.0002 | worse | worse | worse | worse |
| texture_censor_60nan | `bar` (hgb, hgb, hgb) | 0.8374 | 0.6877 | +21.8% | +0.1497 [+0.1231, +0.1763] | 8.66e-09 | 1.73e-08 | worse | worse | worse | worse |
| texture_censor_60nan | TabPFN v2 | 0.8374 | 0.7112 | +17.8% | +0.1263 [+0.1012, +0.1513] | 3.5e-08 | 3.5e-08 | worse | worse | worse | worse |
| wall-robot-navigation_censor_40nan | `bar` (lgbm, lgbm, lgbm) | 0.9965 | 0.9915 | +0.5% | +0.0050 [+0.0034, +0.0067] | 1.17e-05 | 1.17e-05 | worse | worse | worse | worse |
| wall-robot-navigation_censor_40nan | TabPFN v2 | 0.9965 | 0.9904 | +0.6% | +0.0061 [+0.0047, +0.0076] | 2.73e-07 | 5.45e-07 | worse | worse | worse | worse |
| wall-robot-navigation_censor_60nan | `bar` (hgb, hgb, lgbm) | 0.9956 | 0.9942 | +0.1% | +0.0014 [-0.0000, +0.0027] | 0.0519 | 0.0519 | none | none | none | worse |
| wall-robot-navigation_censor_60nan | TabPFN v2 | 0.9956 | 0.9931 | +0.3% | +0.0025 [+0.0014, +0.0036] | 0.000234 | 0.000468 | worse | worse | worse | worse |

- Against `bar`: better / none / worse 0 / 2 / 6; the rule reads refuted.
- Against TabPFN v2: better / none / worse 0 / 1 / 7; the rule reads refuted.

### `sw_score`, the 8 primary variants: co-primary, beside the call

| variant | opponent (`bar`'s member on seeds 7001, 7002, 7003) | B2 | opponent | gap | B2 − opponent [NB 1/4] | p | Holm p | **on Holm p** | unadjusted NB 1/4 | unadjusted NB 2/7 | unadjusted old t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| letter_censor_40nan | `bar` (lgbm, hgb, hgb) | 0.7525 | 0.7512 | +0.2% | +0.0013 [-0.0031, +0.0057] | 0.54 | 0.54 | none | none | none | none |
| letter_censor_40nan | TabPFN v2 | 0.7525 | 0.7280 | +3.4% | +0.0245 [+0.0189, +0.0301] | 2.07e-07 | 4.14e-07 | worse | worse | worse | worse |
| letter_censor_60nan | `bar` (hgb, lgbm, lgbm) | 0.7778 | 0.7725 | +0.7% | +0.0053 [+0.0022, +0.0084] | 0.00249 | 0.00249 | worse | worse | worse | worse |
| letter_censor_60nan | TabPFN v2 | 0.7778 | 0.7481 | +4.0% | +0.0297 [+0.0225, +0.0368] | 3.97e-07 | 7.94e-07 | worse | worse | worse | worse |
| pendigits_censor_40nan | `bar` (hgb, hgb, hgb) | 0.7679 | 0.7566 | +1.5% | +0.0113 [+0.0069, +0.0158] | 8.51e-05 | 0.00017 | worse | worse | worse | worse |
| pendigits_censor_40nan | TabPFN v2 | 0.7679 | 0.7590 | +1.2% | +0.0090 [+0.0050, +0.0129] | 0.000258 | 0.000258 | worse | worse | worse | worse |
| pendigits_censor_60nan | `bar` (hgb, lgbm, hgb) | 0.9958 | 0.9946 | +0.1% | +0.0012 [+0.0003, +0.0021] | 0.0166 | 0.0166 | worse | worse | worse | worse |
| pendigits_censor_60nan | TabPFN v2 | 0.9958 | 0.9967 | -0.1% | -0.0010 [-0.0016, -0.0003] | 0.00747 | 0.0149 | better | better | better | better |
| texture_censor_40nan | `bar` (hgb, hgb, hgb) | 0.5568 | 0.5264 | +5.8% | +0.0304 [+0.0164, +0.0444] | 0.000365 | 0.000729 | worse | worse | worse | worse |
| texture_censor_40nan | TabPFN v2 | 0.5568 | 0.5303 | +5.0% | +0.0265 [+0.0121, +0.0409] | 0.00148 | 0.00148 | worse | worse | worse | worse |
| texture_censor_60nan | `bar` (hgb, hgb, hgb) | 0.7816 | 0.6850 | +14.1% | +0.0966 [+0.0815, +0.1118] | 1.73e-09 | 3.47e-09 | worse | worse | worse | worse |
| texture_censor_60nan | TabPFN v2 | 0.7816 | 0.7076 | +10.5% | +0.0740 [+0.0603, +0.0877] | 1.43e-08 | 1.43e-08 | worse | worse | worse | worse |
| wall-robot-navigation_censor_40nan | `bar` (lgbm, lgbm, lgbm) | 0.9392 | 0.9410 | -0.2% | -0.0018 [-0.0040, +0.0003] | 0.0888 | 0.178 | none | none | none | better |
| wall-robot-navigation_censor_40nan | TabPFN v2 | 0.9392 | 0.9389 | +0.0% | +0.0003 [-0.0017, +0.0023] | 0.754 | 0.754 | none | none | none | none |
| wall-robot-navigation_censor_60nan | `bar` (hgb, hgb, lgbm) | 0.9561 | 0.9566 | -0.1% | -0.0005 [-0.0019, +0.0009] | 0.446 | 0.446 | none | none | none | none |
| wall-robot-navigation_censor_60nan | TabPFN v2 | 0.9561 | 0.9606 | -0.5% | -0.0045 [-0.0062, -0.0028] | 4.98e-05 | 9.96e-05 | better | better | better | better |

- Against `bar`: better / none / worse 0 / 3 / 5; the rule reads refuted.
- Against TabPFN v2: better / none / worse 2 / 1 / 5; the rule reads refuted.

### `dist_score`, the 8 primary variants: co-primary, beside the call

| variant | opponent (`bar`'s member on seeds 7001, 7002, 7003) | B2 | opponent | gap | B2 − opponent [NB 1/4] | p | Holm p | **on Holm p** | unadjusted NB 1/4 | unadjusted NB 2/7 | unadjusted old t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| letter_censor_40nan | `bar` (hgb, hgb, hgb) | 0.7007 | 0.6959 | +0.7% | +0.0048 [+0.0003, +0.0094] | 0.0391 | 0.0391 | worse | worse | worse | worse |
| letter_censor_40nan | TabPFN v2 | 0.7007 | 0.6602 | +6.1% | +0.0405 [+0.0350, +0.0460] | 2.55e-10 | 5.11e-10 | worse | worse | worse | worse |
| letter_censor_60nan | `bar` (hgb, lgbm, hgb) | 0.7420 | 0.7356 | +0.9% | +0.0064 [+0.0021, +0.0107] | 0.00661 | 0.00661 | worse | worse | worse | worse |
| letter_censor_60nan | TabPFN v2 | 0.7420 | 0.7012 | +5.8% | +0.0408 [+0.0335, +0.0482] | 1.01e-08 | 2.02e-08 | worse | worse | worse | worse |
| pendigits_censor_40nan | `bar` (hgb, hgb, hgb) | 0.6916 | 0.6772 | +2.1% | +0.0143 [+0.0096, +0.0190] | 1.28e-05 | 1.65e-05 | worse | worse | worse | worse |
| pendigits_censor_40nan | TabPFN v2 | 0.6916 | 0.6766 | +2.2% | +0.0150 [+0.0103, +0.0197] | 8.23e-06 | 1.65e-05 | worse | worse | worse | worse |
| pendigits_censor_60nan | `bar` (hgb, hgb, hgb) | 0.9779 | 0.9755 | +0.3% | +0.0025 [+0.0009, +0.0040] | 0.00377 | 0.00753 | worse | worse | worse | worse |
| pendigits_censor_60nan | TabPFN v2 | 0.9779 | 0.9782 | -0.0% | -0.0003 [-0.0012, +0.0006] | 0.452 | 0.452 | none | none | none | none |
| texture_censor_40nan | `bar` (hgb, hgb, hgb) | 0.4815 | 0.4565 | +5.5% | +0.0250 [+0.0112, +0.0388] | 0.00166 | 0.00332 | worse | worse | worse | worse |
| texture_censor_40nan | TabPFN v2 | 0.4815 | 0.4591 | +4.9% | +0.0223 [+0.0082, +0.0364] | 0.00438 | 0.00438 | worse | worse | worse | worse |
| texture_censor_60nan | `bar` (hgb, hgb, hgb) | 0.7081 | 0.6077 | +16.5% | +0.1004 [+0.0809, +0.1199] | 2.76e-08 | 5.53e-08 | worse | worse | worse | worse |
| texture_censor_60nan | TabPFN v2 | 0.7081 | 0.6303 | +12.4% | +0.0778 [+0.0607, +0.0950] | 1.31e-07 | 1.31e-07 | worse | worse | worse | worse |
| wall-robot-navigation_censor_40nan | `bar` (hgb, lgbm, lgbm) | 0.9721 | 0.9746 | -0.3% | -0.0024 [-0.0066, +0.0017] | 0.225 | 0.225 | none | none | none | better |
| wall-robot-navigation_censor_40nan | TabPFN v2 | 0.9721 | 0.9833 | -1.1% | -0.0111 [-0.0147, -0.0076] | 1e-05 | 2.01e-05 | better | better | better | better |
| wall-robot-navigation_censor_60nan | `bar` (hgb, lgbm, lgbm) | 0.9857 | 0.9881 | -0.2% | -0.0023 [-0.0061, +0.0015] | 0.21 | 0.21 | none | none | none | better |
| wall-robot-navigation_censor_60nan | TabPFN v2 | 0.9857 | 0.9892 | -0.3% | -0.0034 [-0.0064, -0.0004] | 0.0274 | 0.0549 | none | better | better | better |

- Against `bar`: better / none / worse 0 / 2 / 6; the rule reads refuted.
- Against TabPFN v2: better / none / worse 1 / 2 / 5; the rule reads refuted.

### `impute_score`, apart and outside the call: MIMIC at its partner's counts, and the paper's rule at q = 0.25

| variant | opponent (`bar`'s member on seeds 7001, 7002, 7003) | B2 | opponent | gap | B2 − opponent [NB 1/4] | p | Holm p | **on Holm p** | unadjusted NB 1/4 | unadjusted NB 2/7 | unadjusted old t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mimic-wide-donor_censor_20nan | `bar` (lgbm, lgbm, lgbm) | 0.9777 | 0.9752 | +0.3% | +0.0025 [+0.0009, +0.0040] | 0.0045 | 0.00899 | worse | worse | worse | worse |
| mimic-wide-donor_censor_20nan | TabPFN v2 | 0.9777 | 0.9743 | +0.3% | +0.0033 [+0.0007, +0.0060] | 0.0166 | 0.0166 | worse | worse | worse | worse |
| letter_censorq25_25nan | `bar` (lgbm, hgb, hgb) | 0.7472 | 0.7367 | +1.4% | +0.0105 [+0.0045, +0.0166] | 0.00224 | 0.00224 | worse | worse | worse | worse |
| letter_censorq25_25nan | TabPFN v2 | 0.7472 | 0.6939 | +7.7% | +0.0533 [+0.0452, +0.0615] | 1.2e-09 | 2.4e-09 | worse | worse | worse | worse |
| pendigits_censorq25_25nan | `bar` (hgb, lgbm, hgb) | 0.6977 | 0.6655 | +4.8% | +0.0322 [+0.0231, +0.0414] | 2.64e-06 | 5.28e-06 | worse | worse | worse | worse |
| pendigits_censorq25_25nan | TabPFN v2 | 0.6977 | 0.6719 | +3.8% | +0.0258 [+0.0163, +0.0352] | 4.24e-05 | 4.24e-05 | worse | worse | worse | worse |
| texture_censorq25_25nan | `bar` (hgb, lgbm, lgbm) | 0.4455 | 0.4716 | -5.5% | -0.0261 [-0.0397, -0.0125] | 0.00103 | 0.00103 | better | better | better | better |
| texture_censorq25_25nan | TabPFN v2 | 0.4455 | 0.4922 | -9.5% | -0.0468 [-0.0617, -0.0318] | 9.84e-06 | 1.97e-05 | better | better | better | better |
| wall-robot-navigation_censorq25_25nan | `bar` (lgbm, lgbm, hgb) | 0.9958 | 0.9824 | +1.4% | +0.0134 [+0.0105, +0.0163] | 8.82e-08 | 1.76e-07 | worse | worse | worse | worse |
| wall-robot-navigation_censorq25_25nan | TabPFN v2 | 0.9958 | 0.9910 | +0.5% | +0.0048 [+0.0023, +0.0072] | 0.000975 | 0.000975 | worse | worse | worse | worse |
| mimic-wide-donor_censorq25_25nan | `bar` (lgbm, lgbm, lgbm) | 0.9228 | 0.9178 | +0.5% | +0.0050 [+0.0029, +0.0071] | 0.000154 | 0.000308 | worse | worse | worse | worse |
| mimic-wide-donor_censorq25_25nan | TabPFN v2 | 0.9228 | 0.9211 | +0.2% | +0.0017 [-0.0016, +0.0050] | 0.282 | 0.282 | none | none | none | worse |

Better / none / worse: 1 / 0 / 5 against `bar`, 1 / 1 / 4 against TabPFN v2.

### `sw_score`, apart and outside the call: MIMIC at its partner's counts, and the paper's rule at q = 0.25

| variant | opponent (`bar`'s member on seeds 7001, 7002, 7003) | B2 | opponent | gap | B2 − opponent [NB 1/4] | p | Holm p | **on Holm p** | unadjusted NB 1/4 | unadjusted NB 2/7 | unadjusted old t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mimic-wide-donor_censor_20nan | `bar` (hgb, lgbm, lgbm) | 0.9586 | 0.9567 | +0.2% | +0.0018 [-0.0009, +0.0046] | 0.172 | 0.172 | none | none | none | worse |
| mimic-wide-donor_censor_20nan | TabPFN v2 | 0.9586 | 0.9518 | +0.7% | +0.0068 [+0.0016, +0.0120] | 0.0144 | 0.0289 | worse | worse | worse | worse |
| letter_censorq25_25nan | `bar` (lgbm, hgb, lgbm) | 0.7227 | 0.7319 | -1.3% | -0.0092 [-0.0125, -0.0058] | 3.86e-05 | 3.86e-05 | better | better | better | better |
| letter_censorq25_25nan | TabPFN v2 | 0.7227 | 0.6966 | +3.7% | +0.0261 [+0.0210, +0.0313] | 3.22e-08 | 6.43e-08 | worse | worse | worse | worse |
| pendigits_censorq25_25nan | `bar` (hgb, lgbm, hgb) | 0.6705 | 0.6559 | +2.2% | +0.0146 [+0.0083, +0.0210] | 0.000215 | 0.000215 | worse | worse | worse | worse |
| pendigits_censorq25_25nan | TabPFN v2 | 0.6705 | 0.6518 | +2.9% | +0.0188 [+0.0124, +0.0251] | 1.91e-05 | 3.81e-05 | worse | worse | worse | worse |
| texture_censorq25_25nan | `bar` (hgb, lgbm, lgbm) | 0.4076 | 0.4448 | -8.4% | -0.0372 [-0.0470, -0.0274] | 1.15e-06 | 1.15e-06 | better | better | better | better |
| texture_censorq25_25nan | TabPFN v2 | 0.4076 | 0.4503 | -9.5% | -0.0427 [-0.0531, -0.0322] | 4.84e-07 | 9.68e-07 | better | better | better | better |
| wall-robot-navigation_censorq25_25nan | `bar` (lgbm, lgbm, hgb) | 0.9372 | 0.9371 | +0.0% | +0.0002 [-0.0021, +0.0025] | 0.884 | 1 | none | none | none | none |
| wall-robot-navigation_censorq25_25nan | TabPFN v2 | 0.9372 | 0.9376 | -0.0% | -0.0004 [-0.0019, +0.0011] | 0.576 | 1 | none | none | none | none |
| mimic-wide-donor_censorq25_25nan | `bar` (lgbm, lgbm, lgbm) | 0.8813 | 0.8817 | -0.1% | -0.0004 [-0.0028, +0.0019] | 0.684 | 0.684 | none | none | none | none |
| mimic-wide-donor_censorq25_25nan | TabPFN v2 | 0.8813 | 0.8755 | +0.7% | +0.0058 [+0.0025, +0.0092] | 0.00215 | 0.00429 | worse | worse | worse | worse |

Better / none / worse: 2 / 3 / 1 against `bar`, 1 / 1 / 4 against TabPFN v2.

### `dist_score`, apart and outside the call: MIMIC at its partner's counts, and the paper's rule at q = 0.25

| variant | opponent (`bar`'s member on seeds 7001, 7002, 7003) | B2 | opponent | gap | B2 − opponent [NB 1/4] | p | Holm p | **on Holm p** | unadjusted NB 1/4 | unadjusted NB 2/7 | unadjusted old t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mimic-wide-donor_censor_20nan | `bar` (lgbm, lgbm, lgbm) | 0.7091 | 0.7223 | -1.8% | -0.0132 [-0.0178, -0.0086] | 2.61e-05 | 5.22e-05 | better | better | better | better |
| mimic-wide-donor_censor_20nan | TabPFN v2 | 0.7091 | 0.7100 | -0.1% | -0.0009 [-0.0064, +0.0047] | 0.749 | 0.749 | none | none | none | none |
| letter_censorq25_25nan | `bar` (lgbm, lgbm, hgb) | 0.6648 | 0.6672 | -0.4% | -0.0024 [-0.0066, +0.0018] | 0.238 | 0.238 | none | none | none | none |
| letter_censorq25_25nan | TabPFN v2 | 0.6648 | 0.6248 | +6.4% | +0.0400 [+0.0328, +0.0471] | 9.11e-09 | 1.82e-08 | worse | worse | worse | worse |
| pendigits_censorq25_25nan | `bar` (hgb, lgbm, hgb) | 0.5828 | 0.5662 | +2.9% | +0.0166 [+0.0096, +0.0237] | 0.000172 | 0.000239 | worse | worse | worse | worse |
| pendigits_censorq25_25nan | TabPFN v2 | 0.5828 | 0.5647 | +3.2% | +0.0181 [+0.0107, +0.0254] | 0.00012 | 0.000239 | worse | worse | worse | worse |
| texture_censorq25_25nan | `bar` (hgb, lgbm, hgb) | 0.3415 | 0.3832 | -10.9% | -0.0417 [-0.0506, -0.0328] | 8.54e-08 | 8.54e-08 | better | better | better | better |
| texture_censorq25_25nan | TabPFN v2 | 0.3415 | 0.3897 | -12.4% | -0.0482 [-0.0565, -0.0400] | 5.21e-09 | 1.04e-08 | better | better | better | better |
| wall-robot-navigation_censorq25_25nan | `bar` (lgbm, lgbm, hgb) | 0.9624 | 0.9574 | +0.5% | +0.0050 [-0.0008, +0.0108] | 0.0865 | 0.0865 | none | none | none | worse |
| wall-robot-navigation_censorq25_25nan | TabPFN v2 | 0.9624 | 0.9813 | -1.9% | -0.0189 [-0.0249, -0.0129] | 9.39e-06 | 1.88e-05 | better | better | better | better |
| mimic-wide-donor_censorq25_25nan | `bar` (lgbm, lgbm, lgbm) | 0.7828 | 0.7816 | +0.2% | +0.0012 [-0.0026, +0.0050] | 0.504 | 0.504 | none | none | none | none |
| mimic-wide-donor_censorq25_25nan | TabPFN v2 | 0.7828 | 0.7737 | +1.2% | +0.0091 [+0.0026, +0.0156] | 0.00912 | 0.0182 | worse | worse | worse | worse |

Better / none / worse: 2 / 3 / 1 against `bar`, 2 / 1 / 3 against TabPFN v2.

### The mechanism's effect

(B2 − opponent) on the Censor variant minus the same on its MCAR partner, paired by fold, no call. Below 0 (better): B2 stands better against the opponent under Censor than under MCAR. Above 0 (worse): it loses ground. `bar` is chosen in each variant apart.

`impute_score`

| variant | `bar` | TabPFN v2 |
|---|---|---|
| letter_censor_40nan | +0.0732 [+0.0681, +0.0783] worse / worse / worse | +0.0947 [+0.0877, +0.1017] worse / worse / worse |
| letter_censor_60nan | +0.0507 [+0.0451, +0.0564] worse / worse / worse | +0.0803 [+0.0727, +0.0880] worse / worse / worse |
| pendigits_censor_40nan | +0.1047 [+0.0953, +0.1142] worse / worse / worse | +0.0415 [+0.0345, +0.0485] worse / worse / worse |
| pendigits_censor_60nan | +0.0723 [+0.0643, +0.0803] worse / worse / worse | +0.0333 [+0.0242, +0.0424] worse / worse / worse |
| texture_censor_40nan | +0.1074 [+0.0858, +0.1291] worse / worse / worse | +0.0669 [+0.0414, +0.0925] worse / worse / worse |
| texture_censor_60nan | +0.2451 [+0.2203, +0.2699] worse / worse / worse | +0.1540 [+0.1298, +0.1783] worse / worse / worse |
| wall-robot-navigation_censor_40nan | +0.0402 [+0.0277, +0.0527] worse / worse / worse | +0.0016 [-0.0071, +0.0103] none / none / none |
| wall-robot-navigation_censor_60nan | +0.0696 [+0.0603, +0.0789] worse / worse / worse | +0.0019 [-0.0079, +0.0118] none / none / none |
| mimic-wide-donor_censor_20nan | +0.0111 [+0.0081, +0.0142] worse / worse / worse | +0.0046 [+0.0022, +0.0071] worse / worse / worse |
| letter_censorq25_25nan | +0.0296 [+0.0225, +0.0367] worse / worse / worse | +0.0591 [+0.0484, +0.0699] worse / worse / worse |
| pendigits_censorq25_25nan | +0.0633 [+0.0541, +0.0724] worse / worse / worse | +0.0011 [-0.0106, +0.0127] none / none / none |
| texture_censorq25_25nan | +0.0002 [-0.0153, +0.0156] none / none / none | -0.0436 [-0.0627, -0.0244] better / better / better |
| wall-robot-navigation_censorq25_25nan | +0.0419 [+0.0285, +0.0554] worse / worse / worse | -0.0055 [-0.0166, +0.0056] none / none / better |
| mimic-wide-donor_censorq25_25nan | +0.0180 [+0.0135, +0.0226] worse / worse / worse | +0.0068 [+0.0020, +0.0117] worse / worse / worse |

`sw_score`

| variant | `bar` | TabPFN v2 |
|---|---|---|
| letter_censor_40nan | +0.1560 [+0.1485, +0.1634] worse / worse / worse | +0.1610 [+0.1526, +0.1694] worse / worse / worse |
| letter_censor_60nan | +0.1316 [+0.1113, +0.1519] worse / worse / worse | +0.2074 [+0.1868, +0.2280] worse / worse / worse |
| pendigits_censor_40nan | +0.1215 [+0.1155, +0.1274] worse / worse / worse | +0.0598 [+0.0545, +0.0651] worse / worse / worse |
| pendigits_censor_60nan | +0.1464 [+0.1372, +0.1557] worse / worse / worse | +0.0973 [+0.0895, +0.1051] worse / worse / worse |
| texture_censor_40nan | +0.0430 [+0.0289, +0.0571] worse / worse / worse | +0.0278 [+0.0129, +0.0427] worse / worse / worse |
| texture_censor_60nan | +0.1271 [+0.1130, +0.1411] worse / worse / worse | +0.0813 [+0.0669, +0.0957] worse / worse / worse |
| wall-robot-navigation_censor_40nan | +0.1036 [+0.0780, +0.1292] worse / worse / worse | +0.0858 [+0.0637, +0.1080] worse / worse / worse |
| wall-robot-navigation_censor_60nan | +0.1535 [+0.1254, +0.1815] worse / worse / worse | +0.1256 [+0.0947, +0.1565] worse / worse / worse |
| mimic-wide-donor_censor_20nan | +0.0135 [-0.0071, +0.0341] none / none / worse | +0.0193 [+0.0003, +0.0383] worse / none / worse |
| letter_censorq25_25nan | +0.0922 [+0.0828, +0.1016] worse / worse / worse | +0.0823 [+0.0748, +0.0899] worse / worse / worse |
| pendigits_censorq25_25nan | +0.0565 [+0.0490, +0.0639] worse / worse / worse | +0.0159 [+0.0086, +0.0233] worse / worse / worse |
| texture_censorq25_25nan | -0.0308 [-0.0405, -0.0212] better / better / better | -0.0457 [-0.0555, -0.0359] better / better / better |
| wall-robot-navigation_censorq25_25nan | +0.0813 [+0.0683, +0.0943] worse / worse / worse | +0.0549 [+0.0459, +0.0638] worse / worse / worse |
| mimic-wide-donor_censorq25_25nan | +0.0452 [+0.0271, +0.0633] worse / worse / worse | +0.0321 [+0.0146, +0.0495] worse / worse / worse |

`dist_score`

| variant | `bar` | TabPFN v2 |
|---|---|---|
| letter_censor_40nan | +0.0865 [+0.0817, +0.0913] worse / worse / worse | +0.1167 [+0.1105, +0.1229] worse / worse / worse |
| letter_censor_60nan | +0.0886 [+0.0738, +0.1033] worse / worse / worse | +0.1721 [+0.1563, +0.1878] worse / worse / worse |
| pendigits_censor_40nan | +0.0825 [+0.0756, +0.0895] worse / worse / worse | +0.0306 [+0.0244, +0.0369] worse / worse / worse |
| pendigits_censor_60nan | +0.0939 [+0.0862, +0.1016] worse / worse / worse | +0.0525 [+0.0467, +0.0584] worse / worse / worse |
| texture_censor_40nan | +0.0300 [+0.0162, +0.0437] worse / worse / worse | +0.0199 [+0.0055, +0.0342] worse / worse / worse |
| texture_censor_60nan | +0.1111 [+0.0919, +0.1302] worse / worse / worse | +0.0782 [+0.0609, +0.0955] worse / worse / worse |
| wall-robot-navigation_censor_40nan | +0.0581 [+0.0400, +0.0761] worse / worse / worse | +0.0373 [+0.0215, +0.0530] worse / worse / worse |
| wall-robot-navigation_censor_60nan | +0.1370 [+0.1136, +0.1604] worse / worse / worse | +0.0924 [+0.0663, +0.1185] worse / worse / worse |
| mimic-wide-donor_censor_20nan | -0.0017 [-0.0112, +0.0077] none / none / none | +0.0015 [-0.0093, +0.0124] none / none / none |
| letter_censorq25_25nan | +0.0266 [+0.0212, +0.0320] worse / worse / worse | +0.0558 [+0.0487, +0.0630] worse / worse / worse |
| pendigits_censorq25_25nan | +0.0368 [+0.0283, +0.0454] worse / worse / worse | +0.0010 [-0.0071, +0.0091] none / none / none |
| texture_censorq25_25nan | -0.0397 [-0.0485, -0.0309] better / better / better | -0.0527 [-0.0607, -0.0447] better / better / better |
| wall-robot-navigation_censorq25_25nan | +0.0506 [+0.0370, +0.0643] worse / worse / worse | +0.0064 [-0.0062, +0.0190] none / none / worse |
| mimic-wide-donor_censorq25_25nan | +0.0290 [+0.0133, +0.0447] worse / worse / worse | +0.0208 [+0.0051, +0.0364] worse / worse / worse |

Readings in the order NB 1/4, NB 2/7, old t.

## 5. P3: does modelling the mechanism shrink the bias it adds?

(not-MIWAE − MIWAE) on the mean over the censored columns of |bias|, on Censor minus on MCAR. Below 0 (better): the mechanism adds less bias to not-MIWAE than to MIWAE. The filter wants the mean `impute_score` of both under 1.0 on both sides. w sign: the share of censored columns whose learnt w has the right sign (negative on the left, positive on the right), mean over the folds; 50% is chance.

| variant | in the call | `impute_score` on Censor: MIWAE, not-MIWAE | on MCAR: MIWAE, not-MIWAE | difference of differences [NB 1/4] | NB 1/4 | NB 2/7 | old t | own scaler | w sign |
|---|---|---|---|---|---|---|---|---|---|
| letter_censor_40nan | yes | 0.9703, 0.8331 | 0.6723, 0.6710 | -0.4301 [-0.4987, -0.3615] | better | better | better | -0.6118 [-0.7327, -0.4909] | 83% |
| letter_censor_60nan | yes | 0.9828, 0.6594 | 0.8131, 0.8206 | -0.6491 [-0.7137, -0.5846] | better | better | better | -1.0601 [-1.1595, -0.9606] | 92% |
| pendigits_censor_40nan | yes | 0.8860, 0.9739 | 0.4605, 0.4640 | -0.3892 [-0.4968, -0.2817] | better | better | better | -0.6065 [-0.8298, -0.3833] | 76% |
| pendigits_censor_60nan | filtered out | 1.0001, 1.0000 | 0.6026, 0.6043 | -0.4197 [-0.6494, -0.1900] | better | better | better | -1.0828 [-1.5563, -0.6094] | 64% |
| texture_censor_40nan | yes | 0.7679, 0.2122 | 0.1679, 0.1675 | -0.7781 [-0.8422, -0.7139] | better | better | better | -1.2009 [-1.2959, -1.1058] | 100% |
| texture_censor_60nan | filtered out | 1.0202, 0.5710 | 0.1963, 0.1978 | -1.0068 [-1.2809, -0.7327] | better | better | better | -1.8698 [-2.3960, -1.3436] | 98% |
| wall-robot-navigation_censor_40nan | yes | 0.9958, 0.8921 | 0.7565, 0.7700 | -0.2001 [-0.3128, -0.0873] | better | better | better | -0.7566 [-0.8955, -0.6177] | 84% |
| wall-robot-navigation_censor_60nan | yes | 0.9976, 0.9378 | 0.7969, 0.8145 | -0.2327 [-0.3284, -0.1370] | better | better | better | -1.0200 [-1.2935, -0.7464] | 76% |
| mimic-wide-donor_censor_20nan | apart | 0.9866, 0.9644 | 0.7727, 0.7788 | -0.2334 [-0.2964, -0.1705] | better | better | better | -0.3169 [-0.3893, -0.2444] | 58% |
| letter_censorq25_25nan | apart | 0.8916, 0.8579 | 0.4977, 0.5002 | -0.2966 [-0.4591, -0.1340] | better | better | better | -0.3765 [-0.6094, -0.1437] | 71% |
| pendigits_censorq25_25nan | apart | 0.6989, 0.4462 | 0.3654, 0.3718 | -0.6216 [-0.7036, -0.5396] | better | better | better | -0.9876 [-1.1209, -0.8542] | 86% |
| texture_censorq25_25nan | apart | 0.3258, 0.1846 | 0.1556, 0.1556 | -0.2400 [-0.2727, -0.2073] | better | better | better | -0.3335 [-0.3680, -0.2991] | 100% |
| wall-robot-navigation_censorq25_25nan | apart, would be filtered out | 0.9864, 1.0088 | 0.7477, 0.7582 | +0.1165 [-0.0577, +0.2906] | none | none | worse | +0.1548 [-0.1768, +0.4863] | 55% |
| mimic-wide-donor_censorq25_25nan | apart | 0.9524, 0.9542 | 0.7261, 0.7301 | -0.2431 [-0.4296, -0.0566] | better | better | better | -0.3293 [-0.6080, -0.0505] | 64% |

## 6. P4, descriptive: who moves least

Aligned bias on Censor minus on its MCAR partner, the partner read on the same columns and sides; above 0, the mechanism pulls the fills toward the observed side. In brackets the rank by the size of the mean shift, 1 moves least; methods ordered by their mean rank over the 8 primary pairs.

In the complete table's training-row standard deviations:

| method | letter_censor_40nan | letter_censor_60nan | pendigits_censor_40nan | pendigits_censor_60nan | texture_censor_40nan | texture_censor_60nan | wall-robot-navigation_censor_40nan | wall-robot-navigation_censor_60nan | mimic-wide-donor_censor_20nan | letter_censorq25_25nan | pendigits_censorq25_25nan | texture_censorq25_25nan | wall-robot-navigation_censorq25_25nan | mimic-wide-donor_censorq25_25nan | mean rank, 8 primary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| not-MIWAE | +0.954 (1) | +0.800 (1) | +0.800 (1) | +1.169 (1) | -0.060 (1) | -0.117 (1) | +0.882 (1) | +0.692 (1) | +1.145 (1) | +1.088 (2) | +0.396 (1) | -0.024 (1) | +1.237 (1) | +1.107 (1) | 1.0 |
| HGB | +1.048 (3) | +1.123 (3) | +1.073 (3) | +1.316 (3) | +0.694 (2) | +0.950 (2) | +1.455 (9) | +1.458 (10) | +1.230 (5) | +1.154 (5) | +0.978 (3) | +0.601 (4) | +1.499 (10) | +1.188 (5) | 4.4 |
| TabPFN v2 | +0.991 (2) | +1.069 (2) | +1.063 (2) | +1.315 (2) | +0.700 (3) | +0.996 (4) | +1.523 (12) | +1.492 (12) | +1.197 (3) | +1.073 (1) | +0.972 (2) | +0.619 (6) | +1.581 (13) | +1.163 (2) | 4.9 |
| LightGBM | +1.049 (4) | +1.123 (4) | +1.077 (4) | +1.317 (4) | +0.703 (4) | +0.955 (3) | +1.455 (8) | +1.459 (11) | +1.229 (4) | +1.153 (4) | +0.978 (4) | +0.601 (5) | +1.499 (11) | +1.188 (4) | 5.2 |
| B2 | +1.057 (5) | +1.131 (5) | +1.083 (5) | +1.321 (5) | +0.726 (5) | +1.112 (5) | +1.425 (6) | +1.441 (9) | +1.191 (2) | +1.148 (3) | +0.996 (5) | +0.529 (3) | +1.481 (7) | +1.185 (3) | 5.6 |
| MIWAE | +1.390 (8) | +1.462 (7) | +1.293 (7) | +1.604 (9) | +0.945 (7) | +1.444 (10) | +1.407 (3) | +1.413 (8) | +1.366 (8) | +1.427 (8) | +1.064 (7) | +0.394 (2) | +1.305 (2) | +1.335 (8) | 7.4 |
| missForest | +1.272 (6) | +1.280 (6) | +1.251 (6) | +1.498 (6) | +0.846 (6) | +1.213 (6) | +1.589 (13) | +1.553 (13) | +1.428 (9) | +1.323 (6) | +1.142 (8) | +0.694 (8) | +1.549 (12) | +1.360 (9) | 7.8 |
| ICE | +1.387 (7) | +1.486 (8) | +1.436 (8) | +1.616 (10) | +1.187 (8) | +1.574 (12) | +1.434 (7) | +1.409 (7) | +1.251 (7) | +1.351 (7) | +1.023 (6) | +0.687 (7) | +1.480 (6) | +1.234 (6) | 8.4 |
| SoftImpute | +1.456 (9) | +1.520 (10) | +1.538 (9) | +1.635 (11) | +1.224 (11) | +1.443 (9) | +1.419 (5) | +1.406 (6) | +1.244 (6) | +1.434 (9) | +1.256 (11) | +0.856 (11) | +1.489 (8) | +1.325 (7) | 8.8 |
| kNN-10 | +1.562 (12) | +1.533 (12) | +1.575 (10) | +1.590 (7) | +1.200 (9) | +1.250 (8) | +1.457 (10) | +1.343 (3) | +1.691 (12) | +1.571 (12) | +1.245 (10) | +0.724 (10) | +1.464 (3) | +1.602 (11) | 8.9 |
| kNN-5 | +1.564 (13) | +1.533 (11) | +1.587 (11) | +1.590 (8) | +1.205 (10) | +1.247 (7) | +1.464 (11) | +1.342 (2) | +1.690 (11) | +1.554 (11) | +1.229 (9) | +0.709 (9) | +1.472 (5) | +1.610 (12) | 9.1 |
| condexp | +1.457 (10) | +1.506 (9) | +1.616 (12) | +1.638 (12) | +1.617 (13) | +1.499 (11) | +1.417 (4) | +1.392 (5) | +1.533 (10) | +1.543 (10) | +1.588 (12) | +1.230 (12) | +1.471 (4) | +1.496 (10) | 9.5 |
| mean/mode | +1.520 (11) | +1.541 (13) | +1.660 (13) | +1.653 (13) | +1.555 (12) | +1.601 (13) | +1.380 (2) | +1.370 (4) | +1.897 (13) | +1.734 (13) | +1.782 (13) | +1.584 (13) | +1.498 (9) | +1.625 (13) | 10.1 |

In the variant's own fold-scaler units:

| method | letter_censor_40nan | letter_censor_60nan | pendigits_censor_40nan | pendigits_censor_60nan | texture_censor_40nan | texture_censor_60nan | wall-robot-navigation_censor_40nan | wall-robot-navigation_censor_60nan | mimic-wide-donor_censor_20nan | letter_censorq25_25nan | pendigits_censorq25_25nan | texture_censorq25_25nan | wall-robot-navigation_censorq25_25nan | mimic-wide-donor_censorq25_25nan | mean rank, 8 primary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| not-MIWAE | +1.430 (1) | +1.288 (1) | +1.927 (1) | +39.630 (1) | -0.048 (1) | -0.018 (1) | +2.990 (1) | +4.303 (1) | +2.006 (1) | +1.464 (2) | +0.693 (1) | -0.000 (1) | +3.535 (1) | +2.136 (1) | 1.0 |
| HGB | +1.550 (3) | +1.835 (3) | +2.221 (3) | +39.857 (2) | +1.047 (2) | +1.723 (2) | +4.093 (5) | +5.692 (3) | +2.132 (5) | +1.520 (5) | +1.605 (3) | +0.801 (4) | +3.731 (3) | +2.229 (4) | 2.9 |
| LightGBM | +1.552 (4) | +1.836 (4) | +2.232 (4) | +39.861 (3) | +1.064 (4) | +1.733 (3) | +4.089 (4) | +5.693 (4) | +2.130 (4) | +1.519 (4) | +1.607 (4) | +0.801 (5) | +3.733 (4) | +2.228 (3) | 3.8 |
| TabPFN v2 | +1.470 (2) | +1.747 (2) | +2.217 (2) | +39.965 (5) | +1.056 (3) | +1.790 (4) | +4.136 (6) | +5.710 (6) | +2.087 (2) | +1.415 (1) | +1.599 (2) | +0.817 (6) | +3.828 (12) | +2.200 (2) | 3.8 |
| B2 | +1.563 (5) | +1.850 (5) | +2.264 (5) | +39.947 (4) | +1.106 (5) | +2.012 (5) | +4.080 (3) | +5.683 (2) | +2.089 (3) | +1.513 (3) | +1.648 (5) | +0.714 (3) | +3.754 (5) | +2.230 (5) | 4.2 |
| MIWAE | +2.050 (8) | +2.370 (7) | +2.642 (7) | +40.737 (11) | +1.436 (7) | +2.555 (9) | +4.041 (2) | +5.710 (5) | +2.310 (8) | +1.887 (9) | +1.738 (7) | +0.522 (2) | +3.568 (2) | +2.451 (8) | 7.0 |
| missForest | +1.880 (6) | +2.077 (6) | +2.534 (6) | +40.338 (6) | +1.249 (6) | +2.157 (6) | +4.252 (13) | +5.819 (13) | +2.362 (9) | +1.744 (6) | +1.862 (8) | +0.913 (8) | +3.825 (11) | +2.465 (9) | 7.8 |
| ICE | +2.043 (7) | +2.407 (8) | +2.869 (8) | +40.723 (9) | +1.768 (8) | +2.787 (12) | +4.161 (8) | +5.768 (12) | +2.163 (7) | +1.783 (7) | +1.683 (6) | +0.900 (7) | +3.780 (6) | +2.297 (6) | 9.0 |
| SoftImpute | +2.138 (9) | +2.452 (10) | +3.078 (9) | +40.735 (10) | +1.848 (11) | +2.578 (10) | +4.145 (7) | +5.711 (7) | +2.148 (6) | +1.885 (8) | +2.026 (11) | +1.157 (11) | +3.800 (7) | +2.418 (7) | 9.1 |
| kNN-5 | +2.299 (13) | +2.481 (11) | +3.167 (11) | +40.682 (7) | +1.829 (10) | +2.235 (7) | +4.219 (12) | +5.750 (8) | +2.702 (11) | +2.053 (11) | +1.996 (9) | +0.961 (9) | +3.809 (9) | +2.830 (12) | 9.9 |
| kNN-10 | +2.294 (12) | +2.481 (12) | +3.149 (10) | +40.687 (8) | +1.821 (9) | +2.242 (8) | +4.211 (11) | +5.753 (9) | +2.703 (12) | +2.076 (12) | +2.023 (10) | +0.978 (10) | +3.803 (8) | +2.821 (11) | 9.9 |
| condexp | +2.139 (10) | +2.436 (9) | +3.211 (12) | +40.801 (12) | +2.400 (13) | +2.663 (11) | +4.200 (10) | +5.763 (10) | +2.514 (10) | +2.033 (10) | +2.555 (12) | +1.646 (12) | +3.815 (10) | +2.672 (10) | 10.9 |
| mean/mode | +2.229 (11) | +2.495 (13) | +3.281 (13) | +40.842 (13) | +2.301 (12) | +2.835 (13) | +4.196 (9) | +5.765 (11) | +2.952 (13) | +2.277 (13) | +2.828 (13) | +2.092 (13) | +3.890 (13) | +2.854 (13) | 11.9 |

## 7. P5, descriptive: Censor against `probit_60nan` on the right-censored columns

The aligned bias's shift from the MCAR partner over the right-censored columns only; `probit` also hides mostly high values. Above 0: pulled below the truth, toward the observed side. Censor − probit above 0: the deterministic cut adds more bias than `probit` does. MIWAE and not-MIWAE were not run as a pair on `probit_60nan`.

In the complete table's training-row standard deviations:

| method | letter: Censor | letter: probit | letter: Censor − probit | pendigits: Censor | pendigits: probit | pendigits: Censor − probit |
|---|---|---|---|---|---|---|
| B2 | +1.153 ± 0.012 | +0.267 ± 0.010 | +0.886 ± 0.013 | +1.310 ± 0.014 | +0.160 ± 0.015 | +1.150 ± 0.016 |
| mean/mode | +1.530 ± 0.012 | +0.557 ± 0.005 | +0.973 ± 0.013 | +1.685 ± 0.012 | +0.582 ± 0.010 | +1.102 ± 0.006 |
| kNN-5 | +1.501 ± 0.012 | +0.446 ± 0.009 | +1.055 ± 0.014 | +1.639 ± 0.010 | +0.430 ± 0.010 | +1.209 ± 0.009 |
| kNN-10 | +1.500 ± 0.012 | +0.445 ± 0.010 | +1.055 ± 0.014 | +1.639 ± 0.010 | +0.435 ± 0.009 | +1.205 ± 0.007 |
| HGB | +1.144 ± 0.010 | +0.297 ± 0.007 | +0.848 ± 0.010 | +1.290 ± 0.015 | +0.231 ± 0.011 | +1.058 ± 0.017 |
| LightGBM | +1.145 ± 0.011 | +0.296 ± 0.006 | +0.848 ± 0.010 | +1.290 ± 0.016 | +0.231 ± 0.010 | +1.059 ± 0.016 |
| missForest | +1.271 ± 0.039 | +0.355 ± 0.029 | +0.916 ± 0.036 | +1.504 ± 0.032 | +0.269 ± 0.031 | +1.235 ± 0.033 |
| ICE | +1.464 ± 0.028 | +0.414 ± 0.011 | +1.050 ± 0.025 | +1.644 ± 0.018 | +0.378 ± 0.020 | +1.266 ± 0.022 |
| SoftImpute | +1.506 ± 0.014 | +0.415 ± 0.019 | +1.092 ± 0.020 | +1.662 ± 0.013 | +0.397 ± 0.051 | +1.265 ± 0.053 |
| condexp | +1.492 ± 0.011 | +0.450 ± 0.008 | +1.042 ± 0.011 | +1.672 ± 0.011 | +0.493 ± 0.009 | +1.179 ± 0.007 |
| TabPFN v2 | +1.048 ± 0.018 | +0.306 ± 0.009 | +0.742 ± 0.016 | +1.309 ± 0.012 | +0.217 ± 0.008 | +1.092 ± 0.011 |

In the variant's own fold-scaler units:

| method | letter: Censor | letter: probit | letter: Censor − probit | pendigits: Censor | pendigits: probit | pendigits: Censor − probit |
|---|---|---|---|---|---|---|
| B2 | +2.150 ± 0.023 | +0.273 ± 0.011 | +1.877 ± 0.023 | +3.947 ± 0.034 | +0.170 ± 0.015 | +3.777 ± 0.037 |
| mean/mode | +2.833 ± 0.018 | +0.570 ± 0.006 | +2.263 ± 0.020 | +4.953 ± 0.028 | +0.620 ± 0.009 | +4.333 ± 0.023 |
| kNN-5 | +2.787 ± 0.017 | +0.454 ± 0.010 | +2.333 ± 0.021 | +4.841 ± 0.027 | +0.459 ± 0.010 | +4.382 ± 0.025 |
| kNN-10 | +2.786 ± 0.017 | +0.453 ± 0.011 | +2.333 ± 0.022 | +4.846 ± 0.026 | +0.464 ± 0.008 | +4.381 ± 0.025 |
| HGB | +2.130 ± 0.020 | +0.303 ± 0.006 | +1.827 ± 0.020 | +3.867 ± 0.037 | +0.245 ± 0.011 | +3.621 ± 0.040 |
| LightGBM | +2.130 ± 0.022 | +0.302 ± 0.006 | +1.828 ± 0.021 | +3.868 ± 0.039 | +0.245 ± 0.010 | +3.623 ± 0.039 |
| missForest | +2.363 ± 0.061 | +0.367 ± 0.029 | +1.996 ± 0.055 | +4.450 ± 0.064 | +0.286 ± 0.032 | +4.164 ± 0.072 |
| ICE | +2.711 ± 0.050 | +0.423 ± 0.011 | +2.289 ± 0.047 | +4.840 ± 0.035 | +0.401 ± 0.020 | +4.438 ± 0.035 |
| SoftImpute | +2.770 ± 0.020 | +0.422 ± 0.019 | +2.348 ± 0.024 | +4.867 ± 0.024 | +0.422 ± 0.056 | +4.446 ± 0.066 |
| condexp | +2.757 ± 0.020 | +0.459 ± 0.008 | +2.297 ± 0.020 | +4.917 ± 0.026 | +0.527 ± 0.009 | +4.390 ± 0.022 |
| TabPFN v2 | +1.967 ± 0.032 | +0.316 ± 0.009 | +1.651 ± 0.030 | +3.922 ± 0.029 | +0.230 ± 0.007 | +3.692 ± 0.030 |

## 8. P6, descriptive: B2 against the LOD reference

B2 − LOD, below 0 with B2 ahead; lower is better on the three scores.

`impute_score`

| variant | B2 | LOD | B2 − LOD [NB 1/4] | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|
| letter_censor_40nan | 0.7953 | 0.5768 | +0.2184 [+0.2140, +0.2229] | worse | worse | worse |
| letter_censor_60nan | 0.8209 | 0.6325 | +0.1883 [+0.1846, +0.1920] | worse | worse | worse |
| pendigits_censor_40nan | 0.8123 | 0.6067 | +0.2056 [+0.2006, +0.2106] | worse | worse | worse |
| pendigits_censor_60nan | 0.9994 | 0.9742 | +0.0252 [+0.0244, +0.0260] | worse | worse | worse |
| texture_censor_40nan | 0.6155 | 0.5295 | +0.0860 [+0.0625, +0.1094] | worse | worse | worse |
| texture_censor_60nan | 0.8374 | 0.6458 | +0.1917 [+0.1660, +0.2174] | worse | worse | worse |
| wall-robot-navigation_censor_40nan | 0.9965 | 0.8762 | +0.1203 [+0.1148, +0.1258] | worse | worse | worse |
| wall-robot-navigation_censor_60nan | 0.9956 | 0.9053 | +0.0903 [+0.0856, +0.0950] | worse | worse | worse |
| mimic-wide-donor_censor_20nan | 0.9777 | 0.9085 | +0.0692 [+0.0670, +0.0713] | worse | worse | worse |
| letter_censorq25_25nan | 0.7472 | 0.5333 | +0.2139 [+0.2072, +0.2207] | worse | worse | worse |
| pendigits_censorq25_25nan | 0.6977 | 0.4938 | +0.2039 [+0.1954, +0.2124] | worse | worse | worse |
| texture_censorq25_25nan | 0.4455 | 0.4426 | +0.0029 [-0.0097, +0.0155] | none | none | none |
| wall-robot-navigation_censorq25_25nan | 0.9958 | 0.8283 | +0.1675 [+0.1586, +0.1764] | worse | worse | worse |
| mimic-wide-donor_censorq25_25nan | 0.9228 | 0.7559 | +0.1669 [+0.1624, +0.1715] | worse | worse | worse |

`sw_score`

| variant | B2 | LOD | B2 − LOD [NB 1/4] | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|
| letter_censor_40nan | 0.7525 | 0.5587 | +0.1938 [+0.1881, +0.1995] | worse | worse | worse |
| letter_censor_60nan | 0.7778 | 0.5997 | +0.1781 [+0.1743, +0.1819] | worse | worse | worse |
| pendigits_censor_40nan | 0.7679 | 0.5757 | +0.1923 [+0.1883, +0.1962] | worse | worse | worse |
| pendigits_censor_60nan | 0.9958 | 0.9596 | +0.0361 [+0.0352, +0.0370] | worse | worse | worse |
| texture_censor_40nan | 0.5568 | 0.4904 | +0.0664 [+0.0514, +0.0814] | worse | worse | worse |
| texture_censor_60nan | 0.7816 | 0.6343 | +0.1473 [+0.1332, +0.1615] | worse | worse | worse |
| wall-robot-navigation_censor_40nan | 0.9392 | 0.8355 | +0.1037 [+0.1007, +0.1067] | worse | worse | worse |
| wall-robot-navigation_censor_60nan | 0.9561 | 0.8577 | +0.0984 [+0.0944, +0.1024] | worse | worse | worse |
| mimic-wide-donor_censor_20nan | 0.9586 | 0.8124 | +0.1462 [+0.1425, +0.1498] | worse | worse | worse |
| letter_censorq25_25nan | 0.7227 | 0.5691 | +0.1536 [+0.1488, +0.1584] | worse | worse | worse |
| pendigits_censorq25_25nan | 0.6705 | 0.4830 | +0.1876 [+0.1811, +0.1940] | worse | worse | worse |
| texture_censorq25_25nan | 0.4076 | 0.4014 | +0.0062 [-0.0022, +0.0146] | none | none | worse |
| wall-robot-navigation_censorq25_25nan | 0.9372 | 0.7682 | +0.1690 [+0.1616, +0.1764] | worse | worse | worse |
| mimic-wide-donor_censorq25_25nan | 0.8813 | 0.6590 | +0.2223 [+0.2186, +0.2260] | worse | worse | worse |

`dist_score`

| variant | B2 | LOD | B2 − LOD [NB 1/4] | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|
| letter_censor_40nan | 0.7007 | 0.4666 | +0.2341 [+0.2294, +0.2388] | worse | worse | worse |
| letter_censor_60nan | 0.7420 | 0.5002 | +0.2418 [+0.2381, +0.2456] | worse | worse | worse |
| pendigits_censor_40nan | 0.6916 | 0.4649 | +0.2266 [+0.2221, +0.2312] | worse | worse | worse |
| pendigits_censor_60nan | 0.9779 | 0.9222 | +0.0557 [+0.0531, +0.0583] | worse | worse | worse |
| texture_censor_40nan | 0.4815 | 0.4115 | +0.0700 [+0.0553, +0.0847] | worse | worse | worse |
| texture_censor_60nan | 0.7081 | 0.5394 | +0.1687 [+0.1506, +0.1868] | worse | worse | worse |
| wall-robot-navigation_censor_40nan | 0.9721 | 0.6644 | +0.3077 [+0.3026, +0.3129] | worse | worse | worse |
| wall-robot-navigation_censor_60nan | 0.9857 | 0.7323 | +0.2535 [+0.2489, +0.2580] | worse | worse | worse |
| mimic-wide-donor_censor_20nan | 0.7091 | 0.4032 | +0.3059 [+0.3029, +0.3090] | worse | worse | worse |
| letter_censorq25_25nan | 0.6648 | 0.4700 | +0.1947 [+0.1899, +0.1996] | worse | worse | worse |
| pendigits_censorq25_25nan | 0.5828 | 0.3833 | +0.1995 [+0.1926, +0.2064] | worse | worse | worse |
| texture_censorq25_25nan | 0.3415 | 0.3295 | +0.0120 [+0.0045, +0.0194] | worse | worse | worse |
| wall-robot-navigation_censorq25_25nan | 0.9624 | 0.5808 | +0.3816 [+0.3732, +0.3900] | worse | worse | worse |
| mimic-wide-donor_censorq25_25nan | 0.7828 | 0.4808 | +0.3020 [+0.2980, +0.3060] | worse | worse | worse |
