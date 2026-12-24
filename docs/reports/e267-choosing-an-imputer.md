# E267: choosing an imputer by hiding observed cells

Descriptive (ticket 134): the scores on the cells the variant hides had been read before, those on the masked cells had not. Regret: how far a policy's `impute_score` on the cells the variant hides is above the best candidate's of the same fold, in hindsight, median over variants. Tallies are the pick's, better / none / worse by the Nadeau–Bengio 95% interval at 1/4; p is an uncorrected Wilcoxon test over tables. Candidates: B2, TabPFN v2, MaCoDE and nine classics; on X37's tables, without MaCoDE.

## 1. The choice

| level | variants | the choice | regret of the pick | regret, one pick a seed | always B2 | always TabPFN v2 | pick is the best | rank agreement (ρ) | pick against always B2 (gap, tally, p) | against always TabPFN v2 |
|---|---|---|---|---|---|---|---|---|---|---|
| MCAR 20nan | 12 | does not hold | 3.2% | 2.4% | 3.3% | 0.7% | 47% | 0.90 | -0.6%, 2 / 10 / 0, p 0.123 | +1.4%, 1 / 10 / 1, p 0.24 |
| MCAR 40nan | 12 | holds | 1.3% | 0.4% | 2.9% | 0.2% | 60% | 0.89 | -1.2%, 3 / 9 / 0, p 0.00293 | +1.0%, 2 / 10 / 0, p 0.151 |
| MCAR 60nan | 12 | holds | 1.1% | 0.6% | 3.2% | 0.2% | 53% | 0.92 | -1.1%, 3 / 9 / 0, p 0.00195 | +0.7%, 1 / 11 / 0, p 0.0342 |
| MCAR 80nan | 12 | holds | 0.7% | 0.3% | 4.5% | 0.2% | 58% | 0.86 | -2.8%, 3 / 9 / 0, p 0.000977 | +0.7%, 1 / 11 / 0, p 0.102 |
| MAR 20nan | 12 | does not hold | 3.9% | 3.9% | 4.7% | 0.9% | 19% | 0.81 | -0.5%, 1 / 11 / 0, p 0.16 | +1.7%, 0 / 9 / 3, p 0.00684 |
| MAR 60nan | 12 | does not hold | 3.7% | 2.7% | 4.1% | 0.4% | 31% | 0.78 | -0.5%, 2 / 10 / 0, p 0.232 | +1.8%, 1 / 8 / 3, p 0.0425 |
| self-masking 60nan | 8 | holds | 1.0% | 1.0% | 1.0% | 1.4% | 49% | 0.93 | -0.0%, 0 / 8 / 0, p 0.812 | -0.2%, 1 / 6 / 1, p 0.547 |
| censoring 60nan | 8 | holds | 0.4% | 0.4% | 0.3% | 0.2% | 28% | 0.68 | -0.1%, 0 / 8 / 0, p 0.148 | +0.3%, 0 / 7 / 1, p 0.0781 |
| X37 MCAR | 32 | holds | 0.3% | 0.2% | 0.5% | 0.5% | 58% | 0.94 | -0.1%, 1 / 31 / 0, p 0.0781 | -0.1%, 6 / 26 / 0, p 1 |
| X37 MAR | 8 | holds | 1.7% | 1.2% | 2.5% | 0.1% | 38% | 0.77 | -0.2%, 0 / 8 / 0, p 0.312 | +1.7%, 1 / 5 / 2, p 0.0781 |
| X37 self-masking | 4 | holds | 0.2% | 0.0% | 0.6% | 0.2% | 60% | 0.95 | -0.4%, 0 / 4 / 0, p 0.5 | -0.0%, 1 / 3 / 0, p 0.875 |

## 2. Does the mechanism break it? (the same 8 numerical tables, 60nan)

| mechanism | regret of the pick, median | minus MCAR's, median | tables above MCAR's | p |
|---|---|---|---|---|
| MCAR | 1.0% | +0.0% | 0 of 8 | nan |
| MAR | 5.6% | +4.3% | 8 of 8 | 0.00781 |
| self-masking | 1.0% | -0.1% | 3 of 8 | 0.812 |
| censoring | 0.4% | -0.5% | 1 of 8 | 0.195 |

## 3. Regret of always using one method, median

| level | B2 | TabPFN v2 | MaCoDE | mean/mode | kNN-5 | kNN-10 | HGB | LightGBM | missForest | ICE | SoftImpute | condexp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MCAR 20nan | 3.3% | 0.7% | 17.3% | 60.3% | 24.5% | 21.6% | 10.7% | 10.7% | 8.3% | 8.9% | 49.3% | 21.5% |
| MCAR 40nan | 2.9% | 0.2% | 18.4% | 40.2% | 26.3% | 19.6% | 11.9% | 11.1% | 9.9% | 14.5% | 29.5% | 19.0% |
| MCAR 60nan | 3.2% | 0.2% | 17.3% | 26.4% | 23.4% | 16.4% | 10.4% | 10.4% | 10.1% | 10.1% | 24.5% | 8.5% |
| MCAR 80nan | 4.5% | 0.2% | 15.0% | 10.0% | 14.3% | 9.3% | 10.3% | 10.4% | 7.6% | 10.9% | 12.2% | 2.9% |
| MAR 20nan | 4.7% | 0.9% | 17.8% | 80.8% | 25.4% | 24.2% | 14.7% | 16.1% | 9.1% | 8.2% | 58.7% | 27.2% |
| MAR 60nan | 4.1% | 0.4% | 17.7% | 46.2% | 18.8% | 15.0% | 11.4% | 11.3% | 14.6% | 11.3% | 33.2% | 33.3% |
| self-masking 60nan | 1.0% | 1.4% | 16.5% | 41.5% | 31.0% | 26.0% | 9.7% | 9.7% | 7.6% | 16.2% | 21.8% | 17.8% |
| censoring 60nan | 0.3% | 0.2% | 1.4% | 1.3% | 1.7% | 1.5% | 0.3% | 0.6% | 1.1% | 1.4% | 1.8% | 1.4% |
| X37 MCAR | 0.5% | 0.5% | — | 14.0% | 16.4% | 11.6% | 6.0% | 7.5% | 9.0% | 10.8% | 15.7% | 7.5% |
| X37 MAR | 2.5% | 0.1% | — | 16.0% | 13.4% | 10.1% | 6.4% | 5.9% | 11.9% | 9.3% | 16.2% | 11.9% |
| X37 self-masking | 0.6% | 0.2% | — | 80.2% | 51.2% | 43.6% | 12.5% | 12.5% | 14.9% | 35.8% | 52.5% | 47.8% |

## 4. What was picked, share of folds

| level | B2 | TabPFN v2 | MaCoDE | mean/mode | kNN-5 | kNN-10 | HGB | LightGBM | missForest | ICE | SoftImpute | condexp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MCAR 20nan | 37% | 34% | 3% | 3% | 0% | 1% | 0% | 1% | 9% | 11% | 1% | 1% |
| MCAR 40nan | 29% | 47% | 2% | 2% | 0% | 1% | 1% | 1% | 9% | 7% | 0% | 2% |
| MCAR 60nan | 28% | 39% | 3% | 4% | 1% | 1% | 2% | 2% | 11% | 5% | 0% | 4% |
| MCAR 80nan | 17% | 48% | 2% | 8% | 1% | 1% | 1% | 2% | 8% | 0% | 2% | 10% |
| MAR 20nan | 48% | 18% | 5% | 4% | 1% | 0% | 2% | 4% | 7% | 7% | 0% | 4% |
| MAR 60nan | 52% | 24% | 3% | 0% | 1% | 0% | 7% | 6% | 3% | 5% | 0% | 0% |
| self-masking 60nan | 35% | 40% | 0% | 5% | 0% | 2% | 0% | 1% | 8% | 2% | 1% | 6% |
| censoring 60nan | 22% | 25% | 0% | 9% | 0% | 0% | 21% | 18% | 0% | 2% | 1% | 2% |
| X37 MCAR | 49% | 36% | — | 1% | 1% | 0% | 1% | 1% | 3% | 1% | 1% | 5% |
| X37 MAR | 57% | 28% | — | 2% | 3% | 0% | 6% | 2% | 1% | 2% | 0% | 0% |
| X37 self-masking | 42% | 53% | — | 0% | 0% | 0% | 2% | 0% | 2% | 0% | 0% | 2% |

## 5. Every variant

| variant | regret of the pick | always B2 | always TabPFN v2 |
|---|---|---|---|
| churn_20nan | 0.0% | 0.9% | 0.0% |
| climate-model-simulation-crashes_20nan | 0.3% | 1.2% | 0.5% |
| cmc_20nan | 4.1% | 3.0% | 1.8% |
| diabetes_20nan | 3.4% | 3.6% | 0.2% |
| mfeat-zernike_20nan | 10.9% | 17.4% | 0.0% |
| segment_20nan | 3.0% | 2.1% | 8.6% |
| splice_20nan | 0.0% | 5.2% | 3.2% |
| steel-plates-fault_20nan | 2.9% | 6.9% | 0.6% |
| texture_20nan | 9.2% | 9.2% | 6.6% |
| tic-tac-toe_20nan | 3.8% | 2.9% | 3.9% |
| wall-robot-navigation_20nan | 0.9% | 0.7% | 0.3% |
| wdbc_20nan | 7.2% | 14.6% | 0.8% |
| churn_40nan | 0.1% | 1.5% | 0.0% |
| climate-model-simulation-crashes_40nan | 0.4% | 1.8% | 0.4% |
| cmc_40nan | 2.1% | 3.0% | 0.1% |
| diabetes_40nan | 2.8% | 3.7% | 0.1% |
| mfeat-zernike_40nan | 3.7% | 6.0% | 0.0% |
| segment_40nan | 6.5% | 8.7% | 2.4% |
| splice_40nan | 0.2% | 3.5% | 2.8% |
| steel-plates-fault_40nan | 0.8% | 1.6% | 0.4% |
| texture_40nan | 0.0% | 0.0% | 10.1% |
| tic-tac-toe_40nan | 3.3% | 2.7% | 0.4% |
| wall-robot-navigation_40nan | 0.4% | 0.9% | 0.1% |
| wdbc_40nan | 1.7% | 13.3% | 0.1% |
| churn_60nan | 0.2% | 1.5% | 0.0% |
| climate-model-simulation-crashes_60nan | 0.9% | 1.4% | 0.7% |
| cmc_60nan | 2.5% | 3.5% | 0.0% |
| diabetes_60nan | 1.1% | 4.8% | 0.3% |
| mfeat-zernike_60nan | 0.7% | 1.4% | 0.2% |
| segment_60nan | 1.5% | 3.6% | 0.5% |
| splice_60nan | 1.0% | 2.9% | 0.5% |
| steel-plates-fault_60nan | 1.7% | 3.7% | 0.0% |
| texture_60nan | 0.0% | 0.0% | 15.9% |
| tic-tac-toe_60nan | 4.6% | 5.6% | 0.0% |
| wall-robot-navigation_60nan | 0.9% | 0.5% | 0.4% |
| wdbc_60nan | 3.2% | 11.5% | 0.1% |
| churn_80nan | 0.0% | 4.2% | 0.0% |
| climate-model-simulation-crashes_80nan | 0.2% | 2.5% | 0.7% |
| cmc_80nan | 2.5% | 4.9% | 0.5% |
| diabetes_80nan | 1.3% | 5.2% | 0.2% |
| mfeat-zernike_80nan | 1.3% | 6.3% | 0.0% |
| segment_80nan | 0.6% | 2.9% | 0.2% |
| splice_80nan | 0.6% | 1.2% | 0.0% |
| steel-plates-fault_80nan | 0.8% | 5.2% | 0.0% |
| texture_80nan | 0.0% | 0.0% | 18.8% |
| tic-tac-toe_80nan | 1.9% | 5.4% | 0.5% |
| wall-robot-navigation_80nan | 0.3% | 1.2% | 0.0% |
| wdbc_80nan | 4.8% | 9.3% | 3.7% |
| churn_marf_20nan | 0.4% | 1.5% | 0.1% |
| climate-model-simulation-crashes_marf_20nan | 0.5% | 1.4% | 0.0% |
| cmc_marf_20nan | 3.5% | 4.3% | 2.4% |
| diabetes_marf_20nan | 3.1% | 3.9% | 0.8% |
| mfeat-zernike_marf_20nan | 40.7% | 40.7% | 0.0% |
| segment_marf_20nan | 12.3% | 12.5% | 5.5% |
| splice_marf_20nan | 1.4% | 5.2% | 1.1% |
| steel-plates-fault_marf_20nan | 25.8% | 24.9% | 0.1% |
| texture_marf_20nan | 15.2% | 15.2% | 14.6% |
| tic-tac-toe_marf_20nan | 3.7% | 2.7% | 5.9% |
| wall-robot-navigation_marf_20nan | 4.1% | 3.5% | 0.1% |
| wdbc_marf_20nan | 21.6% | 24.8% | 1.2% |
| churn_marf_60nan | 0.3% | 3.6% | 0.0% |
| climate-model-simulation-crashes_marf_60nan | 1.5% | 2.1% | 0.1% |
| cmc_marf_60nan | 2.6% | 3.6% | 0.6% |
| diabetes_marf_60nan | 2.6% | 4.8% | 1.0% |
| mfeat-zernike_marf_60nan | 17.3% | 17.3% | 0.0% |
| segment_marf_60nan | 6.8% | 4.7% | 4.0% |
| splice_marf_60nan | 0.2% | 1.8% | 1.5% |
| steel-plates-fault_marf_60nan | 5.2% | 5.2% | 0.2% |
| texture_marf_60nan | 0.9% | 0.9% | 14.0% |
| tic-tac-toe_marf_60nan | 4.8% | 2.6% | 3.3% |
| wall-robot-navigation_marf_60nan | 5.9% | 6.5% | 0.0% |
| wdbc_marf_60nan | 11.0% | 18.9% | 0.0% |
| climate-model-simulation-crashes_probit_60nan | 3.6% | 4.7% | 0.0% |
| diabetes_probit_60nan | 1.8% | 1.2% | 1.9% |
| mfeat-zernike_probit_60nan | 0.6% | 0.3% | 0.8% |
| segment_probit_60nan | 0.7% | 1.8% | 0.1% |
| steel-plates-fault_probit_60nan | 0.8% | 0.8% | 0.7% |
| texture_probit_60nan | 0.0% | 0.0% | 37.8% |
| wall-robot-navigation_probit_60nan | 1.3% | 0.0% | 3.6% |
| wdbc_probit_60nan | 1.8% | 2.9% | 2.7% |
| climate-model-simulation-crashes_censor_60nan | 0.3% | 0.4% | 0.4% |
| diabetes_censor_60nan | 1.1% | 1.2% | 0.4% |
| mfeat-zernike_censor_60nan | 0.4% | 0.6% | 0.0% |
| segment_censor_60nan | 0.0% | 0.2% | 0.0% |
| steel-plates-fault_censor_60nan | 0.0% | 0.2% | 0.1% |
| texture_censor_60nan | 10.5% | 21.8% | 3.4% |
| wall-robot-navigation_censor_60nan | 0.2% | 0.3% | 0.0% |
| wdbc_censor_60nan | 3.1% | 0.1% | 2.4% |
| bank-churn_20nan | 0.5% | 0.3% | 0.9% |
| bank-churn_40nan | 0.5% | 0.9% | 0.0% |
| bank-churn_60nan | 0.3% | 0.7% | 0.4% |
| bank-churn_80nan | 0.2% | 1.0% | 1.0% |
| ecommerce-shipping_20nan | 0.3% | 0.1% | 0.6% |
| ecommerce-shipping_40nan | 0.1% | 0.2% | 0.2% |
| ecommerce-shipping_60nan | 0.2% | 0.4% | 0.1% |
| ecommerce-shipping_80nan | 0.2% | 0.8% | 0.2% |
| gesture-phase_20nan | 1.3% | 2.8% | 2.6% |
| gesture-phase_40nan | 1.0% | 1.2% | 0.6% |
| gesture-phase_60nan | 1.1% | 2.8% | 0.0% |
| gesture-phase_80nan | 0.4% | 5.6% | 0.0% |
| good-customer_20nan | 1.5% | 2.3% | 0.2% |
| good-customer_40nan | 1.1% | 1.9% | 0.2% |
| good-customer_60nan | 0.7% | 1.6% | 0.0% |
| good-customer_80nan | 3.0% | 3.4% | 0.0% |
| hazelnut_20nan | 3.5% | 4.3% | 0.3% |
| hazelnut_40nan | 1.8% | 1.7% | 1.0% |
| hazelnut_60nan | 1.0% | 0.2% | 1.6% |
| hazelnut_80nan | 0.3% | 0.4% | 0.7% |
| online-shoppers_20nan | 0.0% | 0.0% | 2.8% |
| online-shoppers_40nan | 0.3% | 0.0% | 1.9% |
| online-shoppers_60nan | 0.2% | 0.2% | 0.9% |
| online-shoppers_80nan | 0.2% | 0.1% | 0.4% |
| satimage_20nan | 0.0% | 0.0% | 3.2% |
| satimage_40nan | 0.0% | 0.0% | 7.5% |
| satimage_60nan | 0.0% | 0.0% | 7.8% |
| satimage_80nan | 0.0% | 0.0% | 3.0% |
| taiwan-bankruptcy_20nan | 2.5% | 5.2% | 0.8% |
| taiwan-bankruptcy_40nan | 0.6% | 4.5% | 0.2% |
| taiwan-bankruptcy_60nan | 0.1% | 0.2% | 0.1% |
| taiwan-bankruptcy_80nan | 0.4% | 0.2% | 0.0% |
| bank-churn_marf_60nan | 0.7% | 0.2% | 0.6% |
| ecommerce-shipping_marf_60nan | 0.3% | 0.5% | 0.3% |
| gesture-phase_marf_60nan | 3.0% | 3.2% | 0.3% |
| good-customer_marf_60nan | 2.0% | 4.0% | 0.0% |
| hazelnut_marf_60nan | 8.2% | 8.6% | 0.0% |
| online-shoppers_marf_60nan | 0.0% | 0.0% | 2.4% |
| satimage_marf_60nan | 4.5% | 4.5% | 0.0% |
| taiwan-bankruptcy_marf_60nan | 1.4% | 1.7% | 0.0% |
| gesture-phase_probit_60nan | 2.7% | 9.4% | 0.0% |
| hazelnut_probit_60nan | 0.5% | 1.2% | 0.5% |
| satimage_probit_60nan | 0.0% | 0.0% | 8.9% |
| taiwan-bankruptcy_probit_60nan | 0.0% | 0.0% | 0.0% |
