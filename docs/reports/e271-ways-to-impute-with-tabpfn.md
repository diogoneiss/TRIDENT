18 variants: credit-g_20nan, credit-g_60nan, credit-g_80nan, electricity_20nan, electricity_60nan, electricity_80nan, kc2_20nan, kc2_60nan, kc2_80nan, kc2_probit_60nan, kr-vs-kp_20nan, kr-vs-kp_60nan, kr-vs-kp_80nan, mimic-sofa_natural, spambase_20nan, spambase_60nan, spambase_80nan, spambase_probit_60nan.

## This repository's way against OTBench's

|  | impute_score | MAE | macro-F1 | dist_score | sw_score |
|---|---|---|---|---|---|
| `e1_fed_near` against `e8_alone_mean` | +40.3% (0 / 5 / 13) | +14.0% (2 / 6 / 7) | -4.2% (1 / 4 / 5) | -6.5% (9 / 2 / 7) | +8.1% (6 / 7 / 5) |

## Where the gap comes from, one step at a time

|  | impute_score | MAE | macro-F1 | dist_score | sw_score |
|---|---|---|---|---|---|
| `e1_alone_mean` against `e8_alone_mean` | -0.3% (3 / 14 / 1) | +1.2% (0 / 10 / 5) | +0.0% (0 / 9 / 1) | -0.7% (4 / 13 / 1) | -1.3% (7 / 11 / 0) |
| `e1_fed_mean` against `e1_alone_mean` | +3.2% (0 / 9 / 9) | +6.1% (0 / 7 / 8) | -0.5% (0 / 9 / 1) | +0.7% (3 / 9 / 6) | +0.9% (3 / 10 / 5) |
| `e1_alone_near` against `e1_alone_mean` | +35.4% (0 / 5 / 13) | +5.4% (4 / 9 / 2) | -4.4% (1 / 4 / 5) | -1.4% (8 / 5 / 5) | +2.1% (5 / 7 / 6) |
| `e1_fed_near` against `e1_alone_near` | +0.8% (2 / 12 / 4) | +5.0% (1 / 9 / 5) | -0.3% (1 / 8 / 1) | +5.0% (4 / 9 / 5) | -0.3% (4 / 11 / 3) |

## Other ways with 8 estimators

|  | impute_score | MAE | macro-F1 | dist_score | sw_score |
|---|---|---|---|---|---|
| `e8_fed_mean` against `e8_alone_mean` | +4.3% (0 / 9 / 9) | +6.1% (0 / 7 / 8) | -0.9% (0 / 8 / 2) | +2.6% (1 / 10 / 7) | +1.2% (2 / 12 / 4) |
| `e8_alone_median` against `e8_alone_mean` | +3.3% (0 / 6 / 12) | -8.6% (11 / 4 / 0) | +0.0% (0 / 10 / 0) | -5.7% (10 / 7 / 1) | +1.2% (3 / 9 / 6) |
| `e8_alone_near` against `e8_alone_mean` | +38.9% (0 / 6 / 12) | +8.4% (2 / 10 / 3) | -4.4% (2 / 3 / 5) | +4.8% (7 / 5 / 6) | +14.0% (4 / 9 / 5) |
| `e8_alone_draw` against `e8_alone_mean` | +36.9% (0 / 4 / 14) | +25.9% (0 / 2 / 13) | -4.4% (2 / 3 / 5) | -59.7% (14 / 4 / 0) | -53.9% (14 / 3 / 1) |
| `e8_fed_near` against `e8_alone_mean` | +48.4% (0 / 5 / 13) | +17.3% (1 / 8 / 6) | -4.6% (2 / 3 / 5) | -4.5% (8 / 6 / 4) | +17.1% (6 / 9 / 3) |

## `impute_score` by variant

|  | `e8_alone_mean` | `e1_alone_mean` | `e1_fed_mean` | `e1_alone_near` | `e1_fed_near` |
|---|---|---|---|---|---|
| credit-g_20nan | 0.862 | 0.857 | 0.857 | 1.088 | 1.088 |
| credit-g_60nan | 0.935 | 0.932 | 0.951 | 1.333 | 1.300 |
| credit-g_80nan | 0.990 | 0.993 | 0.997 | 1.238 | 1.251 |
| electricity_20nan | 0.412 | 0.464 | 0.497 | 0.820 | 0.823 |
| electricity_60nan | 0.776 | 0.777 | 0.827 | 1.071 | 1.087 |
| electricity_80nan | 0.884 | 0.881 | 0.933 | 1.063 | 1.045 |
| kc2_20nan | 0.333 | 0.335 | 0.340 | 0.555 | 0.556 |
| kc2_60nan | 0.463 | 0.426 | 0.432 | 1.189 | 1.605 |
| kc2_80nan | 0.631 | 0.620 | 0.601 | 1.344 | 1.198 |
| kc2_probit_60nan | 0.678 | 0.648 | 0.625 | 1.204 | 1.302 |
| kr-vs-kp_20nan | 0.532 | 0.535 | 0.548 | 0.692 | 0.684 |
| kr-vs-kp_60nan | 0.814 | 0.816 | 0.848 | 1.100 | 1.107 |
| kr-vs-kp_80nan | 0.934 | 0.937 | 1.018 | 1.293 | 1.314 |
| mimic-sofa_natural | 0.870 | 0.869 | 0.912 | 1.010 | 1.054 |
| spambase_20nan | 0.791 | 0.748 | 0.807 | 1.018 | 2.156 |
| spambase_60nan | 0.912 | 0.899 | 0.957 | 1.115 | 2.260 |
| spambase_80nan | 0.964 | 0.960 | 1.043 | 1.241 | 1.153 |
| spambase_probit_60nan | 0.964 | 0.945 | 0.955 | 1.099 | 1.439 |
