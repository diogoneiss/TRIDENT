# E262 (X37): B2 on eight tables no run had read

Gap = (B2 − rival) / rival in paired fold means, negative is B2 ahead; tallies are better / none / worse for B2 by the Nadeau–Bengio 95% interval at 1/4. The numbers of a table are averaged over its variants before the Wilcoxon test.

## 1. Coverage

- B2 132 / 132 runs, FAILED: none. TabPFN v2 132 / 132 CSVs, FAILED: none.
- TabPFN's mean/mode against the run's own (1e-6): every shared fold matches.
- Read on fewer than 15 fold pairs: none.

## 2. Calls

- **P1, B2 against `bar`, MCAR: SUPPORTED** (p = 0.0234, 8 tables, 19 / 12 / 1 of 32; supported needs p < 0.05 with B2 ahead and worse ≤ 4, refuted is p < 0.05 with `bar` ahead or worse > better)
- **P2, missForest: no call** (Holm p over three = 0.0703)
- **P2, strong_live: no call** (Holm p over three = 0.109)
- **P2, TabPFN v2: no call** (Holm p over three = 0.461)
- **P3, MAR, B2 against bar: MIXED** (3 / 5 / 0 of 8, tally rule)
- **P3, MAR, B2 against TabPFN v2: REFUTED** (1 / 4 / 3 of 8, tally rule)
- **P3, MNAR (probit), B2 against bar: SUPPORTED** (2 / 1 / 1 of 4, tally rule)
- **P3, MNAR (probit), B2 against TabPFN v2: MIXED** (1 / 2 / 1 of 4, tally rule)

## 3. MCAR panel (no call beyond section 2)

| metric | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | bar | 8 | 32 | -2.7% | 0.0234 | 19 / 12 / 1 |
| impute_score | missForest | 8 | 32 | -8.9% | 0.0234 | 24 / 8 / 0 |
| impute_score | strong_live | 8 | 32 | -1.8% | 0.0547 | 18 / 13 / 1 |
| impute_score | TabPFN v2 | 8 | 32 | +0.5% | 0.461 | 6 / 22 / 4 |
| RMSE (z) | bar | 8 | 32 | -3.0% | 0.0156 | 22 / 10 / 0 |
| RMSE (z) | missForest | 8 | 32 | -10.2% | 0.0156 | 23 / 9 / 0 |
| RMSE (z) | strong_live | 8 | 32 | -3.0% | 0.0156 | 18 / 14 / 0 |
| RMSE (z) | TabPFN v2 | 8 | 32 | -0.2% | 0.742 | 11 / 16 / 5 |
| MAE (z) | bar | 8 | 32 | -3.7% | 0.0156 | 22 / 8 / 2 |
| MAE (z) | missForest | 8 | 32 | -5.5% | 0.0781 | 19 / 9 / 4 |
| MAE (z) | strong_live | 8 | 32 | -2.6% | 0.109 | 17 / 12 / 3 |
| MAE (z) | TabPFN v2 | 8 | 32 | +1.6% | 0.109 | 3 / 12 / 17 |
| macro-F1 | bar | 4 | 16 | +15.3% | 0.125 | 12 / 2 / 2 |
| macro-F1 | missForest | 4 | 16 | -6.3% | 0.875 | 3 / 5 / 8 |
| macro-F1 | strong_live | 4 | 16 | +25.0% | 0.125 | 14 / 2 / 0 |
| macro-F1 | TabPFN v2 | 4 | 16 | +8.0% | 0.125 | 13 / 3 / 0 |

## 4. Subsets of the MCAR variants (`impute_score`, descriptive)

### without `good-customer` and `online-shoppers` (TabPFN v2 capped at ten categories)

| metric | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | bar | 6 | 24 | -2.5% | 0.0938 | 13 / 11 / 0 |
| impute_score | missForest | 6 | 24 | -9.4% | 0.0938 | 17 / 7 / 0 |
| impute_score | strong_live | 6 | 24 | -1.8% | 0.156 | 12 / 12 / 0 |
| impute_score | TabPFN v2 | 6 | 24 | +0.5% | 0.438 | 4 / 17 / 3 |

### numerical tables

| metric | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | bar | 4 | 16 | -5.4% | 0.25 | 9 / 7 / 0 |
| impute_score | missForest | 4 | 16 | -5.9% | 0.375 | 9 / 7 / 0 |
| impute_score | strong_live | 4 | 16 | -5.1% | 0.375 | 9 / 7 / 0 |
| impute_score | TabPFN v2 | 4 | 16 | +1.5% | 0.875 | 4 / 9 / 3 |

### mixed tables

| metric | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | bar | 4 | 16 | -2.1% | 0.125 | 10 / 5 / 1 |
| impute_score | missForest | 4 | 16 | -8.9% | 0.125 | 15 / 1 / 0 |
| impute_score | strong_live | 4 | 16 | -1.8% | 0.125 | 9 / 6 / 1 |
| impute_score | TabPFN v2 | 4 | 16 | +0.1% | 0.625 | 2 / 13 / 1 |

### 20nan

| metric | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | bar | 8 | 8 | -2.2% | 0.109 | 4 / 4 / 0 |
| impute_score | missForest | 8 | 8 | -4.5% | 0.0547 | 5 / 3 / 0 |
| impute_score | strong_live | 8 | 8 | -3.4% | 0.0781 | 4 / 4 / 0 |
| impute_score | TabPFN v2 | 8 | 8 | -0.2% | 0.844 | 2 / 5 / 1 |

### 40nan

| metric | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | bar | 8 | 8 | -3.7% | 0.0234 | 5 / 3 / 0 |
| impute_score | missForest | 8 | 8 | -6.0% | 0.0234 | 6 / 2 / 0 |
| impute_score | strong_live | 8 | 8 | -3.6% | 0.0547 | 5 / 3 / 0 |
| impute_score | TabPFN v2 | 8 | 8 | +0.6% | 0.742 | 2 / 6 / 0 |

### 60nan

| metric | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | bar | 8 | 8 | -3.6% | 0.0156 | 6 / 2 / 0 |
| impute_score | missForest | 8 | 8 | -9.8% | 0.0156 | 6 / 2 / 0 |
| impute_score | strong_live | 8 | 8 | -1.9% | 0.0391 | 5 / 3 / 0 |
| impute_score | TabPFN v2 | 8 | 8 | +0.2% | 0.945 | 1 / 6 / 1 |

### 80nan

| metric | against | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| impute_score | bar | 8 | 8 | -2.4% | 0.148 | 4 / 3 / 1 |
| impute_score | missForest | 8 | 8 | -10.6% | 0.00781 | 7 / 1 / 0 |
| impute_score | strong_live | 8 | 8 | -1.1% | 0.312 | 4 / 3 / 1 |
| impute_score | TabPFN v2 | 8 | 8 | +0.1% | 0.547 | 1 / 5 / 2 |

## 5. Every variant (`impute_score`, fold means)

| variant | B2 | bar (gap, call) | missForest (gap, call) | strong_live (gap, call) | TabPFN v2 (gap, call) |
|---|---|---|---|---|---|
| satimage_20nan | 0.179 | 0.204 (-12.2%, better) | 0.190 (-5.4%, better) | 0.190 (-5.4%, better) | 0.185 (-3.1%, better) |
| satimage_40nan | 0.202 | 0.251 (-19.4%, better) | 0.213 (-5.2%, better) | 0.213 (-5.2%, better) | 0.217 (-7.0%, better) |
| satimage_60nan | 0.247 | 0.326 (-24.3%, better) | 0.271 (-8.8%, better) | 0.271 (-8.8%, better) | 0.266 (-7.2%, better) |
| satimage_80nan | 0.379 | 0.491 (-22.7%, better) | 0.497 (-23.7%, better) | 0.456 (-16.8%, better) | 0.391 (-2.9%, better) |
| hazelnut_20nan | 0.325 | 0.321 (+1.3%, none) | 0.349 (-6.7%, better) | 0.349 (-6.7%, better) | 0.313 (+4.1%, worse) |
| hazelnut_40nan | 0.387 | 0.400 (-3.3%, none) | 0.415 (-6.8%, better) | 0.415 (-6.8%, better) | 0.384 (+0.7%, none) |
| hazelnut_60nan | 0.491 | 0.579 (-15.3%, better) | 0.566 (-13.3%, better) | 0.566 (-13.3%, better) | 0.497 (-1.4%, none) |
| hazelnut_80nan | 0.689 | 0.795 (-13.4%, better) | 0.810 (-15.0%, better) | 0.752 (-8.5%, better) | 0.691 (-0.4%, none) |
| gesture-phase_20nan | 0.596 | 0.594 (+0.3%, none) | 0.592 (+0.6%, none) | 0.592 (+0.6%, none) | 0.595 (+0.1%, none) |
| gesture-phase_40nan | 0.705 | 0.736 (-4.2%, better) | 0.720 (-2.0%, none) | 0.720 (-2.0%, none) | 0.701 (+0.6%, none) |
| gesture-phase_60nan | 0.824 | 0.859 (-4.1%, better) | 0.842 (-2.2%, none) | 0.842 (-2.2%, none) | 0.801 (+2.8%, worse) |
| gesture-phase_80nan | 0.932 | 0.973 (-4.2%, better) | 0.950 (-1.9%, better) | 0.949 (-1.7%, better) | 0.883 (+5.6%, worse) |
| taiwan-bankruptcy_20nan | 0.916 | 0.898 (+2.0%, none) | 0.886 (+3.4%, none) | 0.886 (+3.4%, none) | 0.879 (+4.3%, none) |
| taiwan-bankruptcy_40nan | 0.906 | 0.888 (+2.0%, none) | 0.872 (+3.8%, none) | 0.872 (+3.8%, none) | 0.868 (+4.3%, none) |
| taiwan-bankruptcy_60nan | 0.982 | 0.985 (-0.3%, none) | 0.982 (+0.0%, none) | 0.982 (+0.0%, none) | 0.980 (+0.2%, none) |
| taiwan-bankruptcy_80nan | 0.982 | 0.988 (-0.6%, none) | 0.986 (-0.4%, none) | 0.986 (-0.4%, none) | 0.981 (+0.2%, none) |
| ecommerce-shipping_20nan | 0.910 | 0.930 (-2.2%, better) | 0.978 (-7.0%, better) | 0.964 (-5.6%, better) | 0.914 (-0.4%, none) |
| ecommerce-shipping_40nan | 0.941 | 0.964 (-2.3%, better) | 1.060 (-11.2%, better) | 0.972 (-3.2%, better) | 0.941 (-0.0%, none) |
| ecommerce-shipping_60nan | 0.969 | 1.000 (-3.1%, better) | 1.110 (-12.7%, better) | 0.982 (-1.3%, better) | 0.966 (+0.3%, none) |
| ecommerce-shipping_80nan | 0.997 | 1.000 (-0.3%, none) | 1.133 (-12.0%, better) | 0.991 (+0.6%, none) | 0.992 (+0.6%, none) |
| bank-churn_20nan | 0.978 | 1.000 (-2.2%, better) | 1.014 (-3.6%, better) | 0.988 (-1.1%, none) | 0.983 (-0.6%, none) |
| bank-churn_40nan | 0.992 | 1.000 (-0.8%, none) | 1.071 (-7.4%, better) | 0.995 (-0.3%, none) | 0.983 (+0.9%, none) |
| bank-churn_60nan | 1.000 | 1.000 (+0.0%, none) | 1.122 (-10.9%, better) | 0.997 (+0.3%, none) | 0.998 (+0.2%, none) |
| bank-churn_80nan | 1.009 | 1.000 (+0.9%, none) | 1.139 (-11.4%, better) | 0.999 (+0.9%, none) | 1.008 (+0.0%, none) |
| good-customer_20nan | 0.930 | 0.958 (-2.9%, none) | 0.949 (-2.0%, none) | 0.943 (-1.4%, none) | 0.910 (+2.2%, none) |
| good-customer_40nan | 0.942 | 0.999 (-5.8%, better) | 0.986 (-4.5%, better) | 0.981 (-4.0%, better) | 0.926 (+1.7%, none) |
| good-customer_60nan | 0.974 | 1.000 (-2.6%, better) | 1.046 (-6.9%, better) | 0.990 (-1.7%, better) | 0.959 (+1.5%, none) |
| good-customer_80nan | 1.020 | 1.000 (+2.0%, worse) | 1.077 (-5.2%, better) | 1.003 (+1.8%, worse) | 0.987 (+3.4%, worse) |
| online-shoppers_20nan | 0.753 | 0.778 (-3.1%, better) | 0.803 (-6.2%, better) | 0.798 (-5.6%, better) | 0.775 (-2.7%, better) |
| online-shoppers_40nan | 0.792 | 0.827 (-4.2%, better) | 0.881 (-10.1%, better) | 0.881 (-10.1%, better) | 0.807 (-1.8%, better) |
| online-shoppers_60nan | 0.859 | 0.924 (-7.1%, better) | 0.975 (-12.0%, better) | 0.920 (-6.7%, better) | 0.864 (-0.7%, none) |
| online-shoppers_80nan | 0.937 | 1.000 (-6.3%, better) | 1.039 (-9.8%, better) | 0.958 (-2.2%, better) | 0.940 (-0.3%, none) |
| satimage_marf_60nan | 0.189 | 0.214 (-11.8%, better) | 0.212 (-11.0%, better) | 0.209 (-9.8%, better) | 0.181 (+4.5%, worse) |
| hazelnut_marf_60nan | 0.392 | 0.396 (-1.0%, none) | 0.438 (-10.7%, better) | 0.438 (-10.7%, better) | 0.361 (+8.6%, worse) |
| gesture-phase_marf_60nan | 0.729 | 0.730 (-0.1%, none) | 0.747 (-2.5%, none) | 0.740 (-1.6%, none) | 0.708 (+2.9%, none) |
| taiwan-bankruptcy_marf_60nan | 0.953 | 0.954 (-0.1%, none) | 0.954 (-0.1%, none) | 0.954 (-0.1%, none) | 0.938 (+1.7%, none) |
| ecommerce-shipping_marf_60nan | 0.950 | 0.988 (-3.8%, better) | 1.080 (-12.1%, better) | 0.972 (-2.3%, better) | 0.948 (+0.2%, none) |
| bank-churn_marf_60nan | 0.993 | 1.000 (-0.7%, none) | 1.112 (-10.7%, better) | 0.996 (-0.2%, none) | 0.997 (-0.4%, none) |
| good-customer_marf_60nan | 0.980 | 1.000 (-2.0%, none) | 1.000 (-2.1%, none) | 0.983 (-0.3%, none) | 0.942 (+4.0%, worse) |
| online-shoppers_marf_60nan | 0.797 | 0.854 (-6.6%, better) | 0.889 (-10.3%, better) | 0.863 (-7.6%, better) | 0.816 (-2.3%, better) |
| satimage_probit_60nan | 0.240 | 0.304 (-20.8%, better) | 0.361 (-33.4%, better) | 0.344 (-30.2%, better) | 0.262 (-8.2%, better) |
| hazelnut_probit_60nan | 0.450 | 0.518 (-13.1%, better) | 0.503 (-10.4%, better) | 0.503 (-10.4%, better) | 0.447 (+0.7%, none) |
| gesture-phase_probit_60nan | 0.807 | 0.799 (+1.0%, none) | 0.862 (-6.3%, better) | 0.862 (-6.3%, better) | 0.738 (+9.4%, worse) |
| taiwan-bankruptcy_probit_60nan | 1.000 | 1.000 (+0.0%, worse) | 1.000 (-0.0%, none) | 1.000 (+0.0%, none) | 1.000 (-0.0%, none) |
