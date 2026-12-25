# E266: B2 against four learned imputers on X37's eight tables

Gap = (B2 − rival) / rival in paired fold means: in the error scores negative is B2 ahead, in macro-F1 positive is. Tallies are better / none / worse for B2 by the Nadeau–Bengio 95% interval at 1/4. A table's variants are averaged before the Wilcoxon test. B2's runs are E262's, read before these methods ran.

## 1. Coverage

- MaCoDE: 132 / 132 items whole.
- ReMasker: 72 / 72 items whole.
- HyperImpute (transductive): 132 / 132 items whole.
- GAIN: 132 / 132 items whole.
- FAILED: none.
- Every CSV's mean/mode matches the B2 run's (1e-6), and every row says the registered settings.

## 2. Calls

- **MCAR, MaCoDE: B2 ahead of MaCoDE** (Holm p over three = 0.0234, median gap -10.9%, 28 / 4 / 0 of 32)
- **MCAR, HyperImpute (transductive): B2 ahead of HyperImpute (transductive)** (Holm p over three = 0.0234, median gap -10.5%, 24 / 8 / 0 of 32)
- **MCAR, GAIN: B2 ahead of GAIN** (Holm p over three = 0.0234, median gap -31.9%, 26 / 6 / 0 of 32)
- **MCAR, ReMasker: MIXED** (9 / 5 / 2 of 16, tally rule)
- **MAR, MaCoDE: SUPPORTED** (7 / 1 / 0 of 8, tally rule)
- **MAR, ReMasker: SUPPORTED** (3 / 1 / 0 of 4, tally rule)
- **MAR, HyperImpute (transductive): SUPPORTED** (5 / 3 / 0 of 8, tally rule)
- **MAR, GAIN: SUPPORTED** (7 / 1 / 0 of 8, tally rule)
- **MNAR (probit), MaCoDE: SUPPORTED** (3 / 1 / 0 of 4, tally rule)
- **MNAR (probit), ReMasker: SUPPORTED** (3 / 1 / 0 of 4, tally rule)
- **MNAR (probit), HyperImpute (transductive): SUPPORTED** (2 / 2 / 0 of 4, tally rule)
- **MNAR (probit), GAIN: SUPPORTED** (3 / 1 / 0 of 4, tally rule)

## 3. Every score (descriptive beyond section 2; p uncorrected)

### MCAR

| score | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | MaCoDE | 8 | 32 | -10.9% | 0.00781 | 28 / 4 / 0 |
| impute_score | ReMasker | 4 | 16 | -9.0% | 0.125 | 9 / 5 / 2 |
| impute_score | HyperImpute (transductive) | 8 | 32 | -10.5% | 0.00781 | 24 / 8 / 0 |
| impute_score | GAIN | 8 | 32 | -31.9% | 0.00781 | 26 / 6 / 0 |
| RMSE (z) | MaCoDE | 8 | 32 | -10.7% | 0.00781 | 28 / 4 / 0 |
| RMSE (z) | ReMasker | 4 | 16 | -3.1% | 0.125 | 10 / 4 / 2 |
| RMSE (z) | HyperImpute (transductive) | 8 | 32 | -10.3% | 0.00781 | 24 / 8 / 0 |
| RMSE (z) | GAIN | 8 | 32 | -40.6% | 0.00781 | 25 / 7 / 0 |
| MAE (z) | MaCoDE | 8 | 32 | -8.4% | 0.0156 | 27 / 5 / 0 |
| MAE (z) | ReMasker | 4 | 16 | -4.3% | 0.375 | 14 / 0 / 2 |
| MAE (z) | HyperImpute (transductive) | 8 | 32 | -12.4% | 0.00781 | 24 / 8 / 0 |
| MAE (z) | GAIN | 8 | 32 | -35.9% | 0.00781 | 28 / 4 / 0 |
| macro-F1 | MaCoDE | 4 | 16 | -8.1% | 0.125 | 0 / 6 / 10 |
| macro-F1 | HyperImpute (transductive) | 4 | 16 | -6.6% | 0.25 | 1 / 7 / 8 |
| macro-F1 | GAIN | 4 | 16 | +12.8% | 0.125 | 10 / 6 / 0 |
| dist_score | MaCoDE | 8 | 32 | +62.7% | 0.0781 | 8 / 4 / 20 |
| dist_score | ReMasker | 4 | 16 | -15.7% | 0.375 | 8 / 4 / 4 |
| dist_score | HyperImpute (transductive) | 8 | 32 | +16.6% | 0.25 | 5 / 11 / 16 |
| dist_score | GAIN | 8 | 32 | -42.6% | 0.00781 | 26 / 6 / 0 |
| sw_score | MaCoDE | 8 | 32 | +42.1% | 0.0781 | 8 / 5 / 19 |
| sw_score | ReMasker | 4 | 16 | -13.9% | 0.25 | 8 / 5 / 3 |
| sw_score | HyperImpute (transductive) | 8 | 32 | +8.4% | 0.641 | 6 / 10 / 16 |
| sw_score | GAIN | 8 | 32 | -48.5% | 0.00781 | 24 / 8 / 0 |

### MAR

| score | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | MaCoDE | 8 | 8 | -11.4% | 0.00781 | 7 / 1 / 0 |
| impute_score | ReMasker | 4 | 4 | -19.9% | 0.125 | 3 / 1 / 0 |
| impute_score | HyperImpute (transductive) | 8 | 8 | -12.1% | 0.0156 | 5 / 3 / 0 |
| impute_score | GAIN | 8 | 8 | -31.8% | 0.00781 | 7 / 1 / 0 |
| RMSE (z) | MaCoDE | 8 | 8 | -11.5% | 0.00781 | 7 / 1 / 0 |
| RMSE (z) | ReMasker | 4 | 4 | -12.6% | 0.125 | 3 / 1 / 0 |
| RMSE (z) | HyperImpute (transductive) | 8 | 8 | -8.8% | 0.0156 | 5 / 3 / 0 |
| RMSE (z) | GAIN | 8 | 8 | -38.0% | 0.00781 | 6 / 2 / 0 |
| MAE (z) | MaCoDE | 8 | 8 | -8.4% | 0.0156 | 6 / 2 / 0 |
| MAE (z) | ReMasker | 4 | 4 | -14.1% | 0.125 | 4 / 0 / 0 |
| MAE (z) | HyperImpute (transductive) | 8 | 8 | -11.4% | 0.00781 | 7 / 1 / 0 |
| MAE (z) | GAIN | 8 | 8 | -44.9% | 0.00781 | 8 / 0 / 0 |
| macro-F1 | MaCoDE | 4 | 4 | -8.5% | 0.125 | 0 / 2 / 2 |
| macro-F1 | HyperImpute (transductive) | 4 | 4 | -7.7% | 0.125 | 0 / 2 / 2 |
| macro-F1 | GAIN | 4 | 4 | +12.7% | 0.125 | 2 / 2 / 0 |
| dist_score | MaCoDE | 8 | 8 | +46.4% | 0.0781 | 2 / 1 / 5 |
| dist_score | ReMasker | 4 | 4 | -34.3% | 0.125 | 2 / 2 / 0 |
| dist_score | HyperImpute (transductive) | 8 | 8 | +24.6% | 0.195 | 0 / 5 / 3 |
| dist_score | GAIN | 8 | 8 | -52.1% | 0.00781 | 6 / 2 / 0 |
| sw_score | MaCoDE | 8 | 8 | +17.9% | 0.25 | 2 / 1 / 5 |
| sw_score | ReMasker | 4 | 4 | -40.1% | 0.125 | 2 / 2 / 0 |
| sw_score | HyperImpute (transductive) | 8 | 8 | +10.7% | 0.148 | 0 / 5 / 3 |
| sw_score | GAIN | 8 | 8 | -64.0% | 0.00781 | 5 / 3 / 0 |

### MNAR (probit)

| score | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | MaCoDE | 4 | 4 | -23.4% | 0.125 | 3 / 1 / 0 |
| impute_score | ReMasker | 4 | 4 | -6.4% | 0.25 | 3 / 1 / 0 |
| impute_score | HyperImpute (transductive) | 4 | 4 | -7.0% | 0.125 | 2 / 2 / 0 |
| impute_score | GAIN | 4 | 4 | -64.2% | 0.25 | 3 / 1 / 0 |
| RMSE (z) | MaCoDE | 4 | 4 | -23.4% | 0.125 | 3 / 1 / 0 |
| RMSE (z) | ReMasker | 4 | 4 | -6.4% | 0.25 | 3 / 1 / 0 |
| RMSE (z) | HyperImpute (transductive) | 4 | 4 | -7.6% | 0.125 | 2 / 2 / 0 |
| RMSE (z) | GAIN | 4 | 4 | -64.1% | 0.25 | 3 / 1 / 0 |
| MAE (z) | MaCoDE | 4 | 4 | -23.0% | 0.125 | 3 / 1 / 0 |
| MAE (z) | ReMasker | 4 | 4 | -7.2% | 0.125 | 4 / 0 / 0 |
| MAE (z) | HyperImpute (transductive) | 4 | 4 | -13.6% | 0.125 | 2 / 2 / 0 |
| MAE (z) | GAIN | 4 | 4 | -68.4% | 0.125 | 4 / 0 / 0 |
| dist_score | MaCoDE | 4 | 4 | -24.9% | 0.25 | 3 / 1 / 0 |
| dist_score | ReMasker | 4 | 4 | -19.3% | 0.125 | 3 / 1 / 0 |
| dist_score | HyperImpute (transductive) | 4 | 4 | -18.6% | 0.25 | 2 / 2 / 0 |
| dist_score | GAIN | 4 | 4 | -84.5% | 0.125 | 3 / 1 / 0 |
| sw_score | MaCoDE | 4 | 4 | -20.5% | 0.625 | 2 / 2 / 0 |
| sw_score | ReMasker | 4 | 4 | -16.5% | 0.25 | 3 / 1 / 0 |
| sw_score | HyperImpute (transductive) | 4 | 4 | -15.8% | 0.25 | 2 / 2 / 0 |
| sw_score | GAIN | 4 | 4 | -84.1% | 0.125 | 3 / 1 / 0 |

### MCAR, numerical tables

| score | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | MaCoDE | 4 | 16 | -21.7% | 0.125 | 12 / 4 / 0 |
| impute_score | ReMasker | 4 | 16 | -9.0% | 0.125 | 9 / 5 / 2 |
| impute_score | HyperImpute (transductive) | 4 | 16 | -9.0% | 0.125 | 9 / 7 / 0 |
| impute_score | GAIN | 4 | 16 | -50.0% | 0.125 | 12 / 4 / 0 |

### MCAR, mixed tables

| score | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | MaCoDE | 4 | 16 | -10.0% | 0.125 | 16 / 0 / 0 |
| impute_score | HyperImpute (transductive) | 4 | 16 | -11.3% | 0.125 | 15 / 1 / 0 |
| impute_score | GAIN | 4 | 16 | -22.4% | 0.125 | 14 / 2 / 0 |

### MCAR, 20nan

| score | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | MaCoDE | 8 | 8 | -11.9% | 0.0156 | 7 / 1 / 0 |
| impute_score | ReMasker | 4 | 4 | -15.0% | 0.125 | 3 / 1 / 0 |
| impute_score | HyperImpute (transductive) | 8 | 8 | -5.1% | 0.00781 | 5 / 3 / 0 |
| impute_score | GAIN | 8 | 8 | -28.6% | 0.00781 | 6 / 2 / 0 |

### MCAR, 40nan

| score | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | MaCoDE | 8 | 8 | -11.9% | 0.0156 | 7 / 1 / 0 |
| impute_score | ReMasker | 4 | 4 | -12.5% | 0.125 | 2 / 2 / 0 |
| impute_score | HyperImpute (transductive) | 8 | 8 | -10.0% | 0.00781 | 6 / 2 / 0 |
| impute_score | GAIN | 8 | 8 | -29.8% | 0.00781 | 6 / 2 / 0 |

### MCAR, 60nan

| score | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | MaCoDE | 8 | 8 | -11.2% | 0.00781 | 7 / 1 / 0 |
| impute_score | ReMasker | 4 | 4 | -2.9% | 0.375 | 2 / 1 / 1 |
| impute_score | HyperImpute (transductive) | 8 | 8 | -11.6% | 0.00781 | 6 / 2 / 0 |
| impute_score | GAIN | 8 | 8 | -38.7% | 0.00781 | 7 / 1 / 0 |

### MCAR, 80nan

| score | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | MaCoDE | 8 | 8 | -9.1% | 0.00781 | 7 / 1 / 0 |
| impute_score | ReMasker | 4 | 4 | -3.8% | 0.375 | 2 / 1 / 1 |
| impute_score | HyperImpute (transductive) | 8 | 8 | -13.5% | 0.00781 | 7 / 1 / 0 |
| impute_score | GAIN | 8 | 8 | -31.6% | 0.00781 | 7 / 1 / 0 |

## 4. Every variant (`impute_score`, fold means)

| variant | B2 | MaCoDE (gap, call) | ReMasker (gap, call) | HyperImpute (transductive) (gap, call) | GAIN (gap, call) |
|---|---|---|---|---|---|
| satimage_20nan | 0.179 | 0.230 (-22.0%, better) | 0.188 (-4.7%, better) | 0.197 (-9.1%, better) | 0.345 (-48.1%, better) |
| satimage_40nan | 0.202 | 0.281 (-28.0%, better) | 0.205 (-1.4%, none) | 0.232 (-12.8%, better) | 0.370 (-45.3%, better) |
| satimage_60nan | 0.247 | 0.364 (-32.3%, better) | 0.242 (+2.1%, worse) | 0.277 (-10.8%, better) | 0.590 (-58.2%, better) |
| satimage_80nan | 0.379 | 0.532 (-28.7%, better) | 0.365 (+3.9%, worse) | 0.430 (-11.8%, better) | 0.738 (-48.6%, better) |
| hazelnut_20nan | 0.325 | 0.474 (-31.4%, better) | 0.457 (-28.8%, better) | 0.336 (-3.1%, none) | 0.670 (-51.5%, better) |
| hazelnut_40nan | 0.387 | 0.562 (-31.1%, better) | 0.469 (-17.4%, better) | 0.409 (-5.5%, none) | 0.729 (-46.9%, better) |
| hazelnut_60nan | 0.491 | 0.704 (-30.3%, better) | 0.543 (-9.6%, better) | 0.510 (-3.8%, none) | 0.978 (-49.8%, better) |
| hazelnut_80nan | 0.689 | 0.899 (-23.4%, better) | 0.755 (-8.9%, better) | 0.810 (-15.0%, better) | 1.491 (-53.8%, better) |
| gesture-phase_20nan | 0.596 | 0.724 (-17.7%, better) | 0.640 (-6.9%, better) | 0.652 (-8.6%, better) | 0.796 (-25.1%, better) |
| gesture-phase_40nan | 0.705 | 0.846 (-16.7%, better) | 0.763 (-7.5%, better) | 0.761 (-7.3%, better) | 0.886 (-20.4%, better) |
| gesture-phase_60nan | 0.824 | 0.963 (-14.5%, better) | 0.864 (-4.6%, better) | 0.866 (-4.9%, better) | 3.544 (-76.8%, better) |
| gesture-phase_80nan | 0.932 | 1.078 (-13.5%, better) | 0.990 (-5.8%, better) | 0.964 (-3.3%, better) | 4.090 (-77.2%, better) |
| taiwan-bankruptcy_20nan | 0.916 | 0.905 (+1.3%, none) | 1.191 (-23.1%, none) | 34138827.045 (-100.0%, none) | 0.985 (-7.0%, none) |
| taiwan-bankruptcy_40nan | 0.906 | 0.901 (+0.5%, none) | 1.154 (-21.5%, none) | 72425016.598 (-100.0%, none) | 1.307 (-30.7%, none) |
| taiwan-bankruptcy_60nan | 0.982 | 0.988 (-0.6%, none) | 0.994 (-1.2%, none) | 1.005 (-2.3%, none) | 1.674 (-41.4%, none) |
| taiwan-bankruptcy_80nan | 0.982 | 0.998 (-1.6%, none) | 0.999 (-1.7%, none) | 2959891.288 (-100.0%, none) | 1.440 (-31.8%, none) |
| ecommerce-shipping_20nan | 0.910 | 1.032 (-11.8%, better) | — | 0.956 (-4.9%, better) | 1.094 (-16.8%, better) |
| ecommerce-shipping_40nan | 0.941 | 1.057 (-11.0%, better) | — | 1.073 (-12.3%, better) | 1.100 (-14.4%, better) |
| ecommerce-shipping_60nan | 0.969 | 1.074 (-9.8%, better) | — | 1.199 (-19.2%, better) | 1.139 (-14.9%, better) |
| ecommerce-shipping_80nan | 0.997 | 1.076 (-7.3%, better) | — | 1.271 (-21.6%, better) | 1.136 (-12.2%, better) |
| bank-churn_20nan | 0.978 | 1.105 (-11.5%, better) | — | 1.012 (-3.4%, better) | 1.063 (-8.1%, better) |
| bank-churn_40nan | 0.992 | 1.106 (-10.3%, better) | — | 1.109 (-10.6%, better) | 1.147 (-13.5%, none) |
| bank-churn_60nan | 1.000 | 1.117 (-10.5%, better) | — | 1.230 (-18.7%, better) | 1.192 (-16.1%, better) |
| bank-churn_80nan | 1.009 | 1.096 (-7.9%, better) | — | 1.231 (-18.1%, better) | 1.128 (-10.6%, better) |
| good-customer_20nan | 0.930 | 1.030 (-9.7%, better) | — | 0.936 (-0.7%, none) | 1.370 (-32.1%, none) |
| good-customer_40nan | 0.942 | 1.049 (-10.2%, better) | — | 0.995 (-5.3%, better) | 1.324 (-28.9%, better) |
| good-customer_60nan | 0.974 | 1.088 (-10.5%, better) | — | 1.123 (-13.3%, better) | 1.363 (-28.6%, better) |
| good-customer_80nan | 1.020 | 1.105 (-7.7%, better) | — | 1.102 (-7.4%, better) | 1.487 (-31.4%, better) |
| online-shoppers_20nan | 0.753 | 0.856 (-12.0%, better) | — | 0.797 (-5.4%, better) | 1.254 (-39.9%, better) |
| online-shoppers_40nan | 0.792 | 0.910 (-12.9%, better) | — | 0.875 (-9.5%, better) | 1.239 (-36.1%, better) |
| online-shoppers_60nan | 0.859 | 0.974 (-11.8%, better) | — | 0.981 (-12.4%, better) | 1.344 (-36.1%, better) |
| online-shoppers_80nan | 0.937 | 1.044 (-10.2%, better) | — | 1.066 (-12.1%, better) | 1.201 (-22.0%, better) |
| satimage_marf_60nan | 0.189 | 0.274 (-31.1%, better) | 0.205 (-7.9%, better) | 0.202 (-6.7%, better) | 0.394 (-52.0%, better) |
| hazelnut_marf_60nan | 0.392 | 0.572 (-31.5%, better) | 0.510 (-23.2%, better) | 0.426 (-8.0%, better) | 0.776 (-49.5%, better) |
| gesture-phase_marf_60nan | 0.729 | 0.890 (-18.1%, better) | 0.883 (-17.4%, better) | 0.727 (+0.2%, none) | 1.118 (-34.8%, better) |
| taiwan-bankruptcy_marf_60nan | 0.953 | 0.966 (-1.3%, none) | 1.229 (-22.4%, none) | 47826012.716 (-100.0%, none) | 1.200 (-20.5%, none) |
| ecommerce-shipping_marf_60nan | 0.950 | 1.076 (-11.7%, better) | — | 1.211 (-21.6%, better) | 1.115 (-14.8%, better) |
| bank-churn_marf_60nan | 0.993 | 1.118 (-11.2%, better) | — | 1.238 (-19.8%, better) | 1.081 (-8.2%, better) |
| good-customer_marf_60nan | 0.980 | 1.042 (-6.0%, better) | — | 1.019 (-3.9%, none) | 1.377 (-28.9%, better) |
| online-shoppers_marf_60nan | 0.797 | 0.891 (-10.5%, better) | — | 0.951 (-16.2%, better) | 4.075 (-80.4%, better) |
| satimage_probit_60nan | 0.240 | 0.361 (-33.5%, better) | 0.252 (-4.6%, better) | 0.272 (-11.6%, better) | 0.907 (-73.5%, better) |
| hazelnut_probit_60nan | 0.450 | 0.676 (-33.4%, better) | 0.501 (-10.1%, better) | 0.461 (-2.4%, none) | 1.018 (-55.8%, better) |
| gesture-phase_probit_60nan | 0.807 | 0.932 (-13.4%, better) | 0.880 (-8.3%, better) | 0.871 (-7.4%, better) | 2.938 (-72.5%, better) |
| taiwan-bankruptcy_probit_60nan | 1.000 | 1.000 (-0.0%, none) | 1.000 (+0.0%, none) | 1.070 (-6.5%, none) | 1.000 (+0.0%, none) |
