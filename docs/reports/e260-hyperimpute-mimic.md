# E260: B2 against HyperImpute (transductive) on the MIMIC transplants, descriptive, no call (ticket 128)

Read 2026-12-23 03:38 GMT-3 from commit `0f1194003e2f0805c914c8a7342aaa7b43aafddf`, command `scripts/explore/e253_read.py e260 read`, 4 processes.

Induced cells. Gap = (B2 − HyperImpute (transductive)) / HyperImpute (transductive) of the paired fold means, negative means B2 lower. Better means lower for impute_score, RMSE, MAE, dist_score and sw_score, higher for macro-F1. NB: Nadeau–Bengio 95% interval at that test/train ratio (1/4 primary, 2/7 the folds' real ratio); old t: plain t interval with every seed agreeing. Descriptive, no call.

**HyperImpute (transductive) is fitted on the training rows stacked on the test rows, without the label, so it sees the test rows' observed cells; B2 is inductive.** E242's worker unchanged: package defaults of 0.1.17, column types from TRIDENT's lists, xgboost objective resets counted below.

## Coverage

| block | HyperImpute (transductive): items ended | folds ok | folds failed | CSVs with their fills | B2 runs with ledgers |
|---|---|---|---|---|---|
| 4 | 9 / 9 | 45 / 45 | 0 | 9 / 9 | 9 / 9 (`e236-b4-b2`) |

# The read

## Per variant and measure: B2 against HyperImpute (transductive)

| variant | measure | fold pairs | B2 | HyperImpute (transductive) | gap | difference, NB 1/4 95% | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|---|
| mimic-sofa-donor_tmatch_20nan | impute_score | 15 | 0.9236 | 1.2126 | -23.8% | -0.2889 [-0.4876, -0.0902] | better | better | better |
| mimic-sofa-donor_tmatch_20nan | RMSE (z) | 15 | 0.8250 | 1.1279 | -26.9% | -0.3029 [-0.5342, -0.0716] | better | better | better |
| mimic-sofa-donor_tmatch_20nan | MAE (z) | 15 | 0.5519 | 0.7915 | -30.3% | -0.2396 [-0.4382, -0.0410] | better | better | better |
| mimic-sofa-donor_tmatch_20nan | macro-F1 | 15 | 0.5452 | 0.5248 | +3.9% | +0.0203 [-0.0709, +0.1116] | none | none | none |
| mimic-sofa-donor_tmatch_20nan | dist_score | 15 | 0.6413 | 0.6445 | -0.5% | -0.0033 [-0.1516, +0.1451] | none | none | none |
| mimic-sofa-donor_tmatch_20nan | sw_score | 15 | 0.7669 | 1.3344 | -42.5% | -0.5675 [-1.3086, +0.1735] | none | none | better |
| mimic-cardio-donor_tmatch_20nan | impute_score | 15 | 0.8736 | 1.0648 | -18.0% | -0.1911 [-0.2725, -0.1098] | better | better | better |
| mimic-cardio-donor_tmatch_20nan | RMSE (z) | 15 | 0.8977 | 1.0925 | -17.8% | -0.1948 [-0.2721, -0.1175] | better | better | better |
| mimic-cardio-donor_tmatch_20nan | MAE (z) | 15 | 0.5649 | 0.7534 | -25.0% | -0.1886 [-0.2490, -0.1281] | better | better | better |
| mimic-cardio-donor_tmatch_20nan | dist_score | 15 | 0.5635 | 0.8523 | -33.9% | -0.2888 [-0.5874, +0.0098] | none | none | better |
| mimic-cardio-donor_tmatch_20nan | sw_score | 15 | 0.7267 | 1.3022 | -44.2% | -0.5755 [-0.8337, -0.3173] | better | better | better |
| mimic-wide-donor_tmatch_20nan | impute_score | 15 | 0.9112 | 1.0735 | -15.1% | -0.1623 [-0.1706, -0.1540] | better | better | better |
| mimic-wide-donor_tmatch_20nan | RMSE (z) | 15 | 0.9297 | 1.0953 | -15.1% | -0.1656 [-0.1740, -0.1572] | better | better | better |
| mimic-wide-donor_tmatch_20nan | MAE (z) | 15 | 0.6386 | 0.7714 | -17.2% | -0.1328 [-0.1401, -0.1255] | better | better | better |
| mimic-wide-donor_tmatch_20nan | dist_score | 15 | 0.6414 | 0.7730 | -17.0% | -0.1315 [-0.1440, -0.1190] | better | better | better |
| mimic-wide-donor_tmatch_20nan | sw_score | 15 | 0.8108 | 0.7245 | +11.9% | +0.0863 [+0.0685, +0.1041] | worse | worse | worse |

- mimic-cardio-donor_tmatch_20nan: macro-F1 absent, no fold pair has it
- mimic-wide-donor_tmatch_20nan: macro-F1 absent, no fold pair has it

## Beside, no call: how HyperImpute (transductive) ran (ok folds)

### Seconds a fold and xgboost objective resets, HyperImpute (transductive)

| block | table | folds | median seconds | most seconds | most peak MB | resets | folds with a reset |
|---|---|---|---|---|---|---|---|
| 4 | mimic-sofa-donor | 15 | 21.1 | 52.6 | 446 | 0 | 0 |
| 4 | mimic-cardio-donor | 15 | 11.3 | 19.0 | 461 | 0 | 0 |
| 4 | mimic-wide-donor | 15 | 25.3 | 31.7 | 617 | 0 | 0 |

### Learners, HyperImpute (transductive)

Chosen: times a column's search ended on the learner. Final: columns whose last fill came from it, those reusing another column's choice included.

| block | learner | evaluations | failed evaluations | chosen | final |
|---|---|---|---|---|---|
| 4 | catboost | 264 | 0 | 0 | 0 |
| 4 | catboost_regressor | 1814 | 0 | 15 | 1 |
| 4 | linear_regression | 1958 | 0 | 1285 | 580 |
| 4 | logistic_regression | 264 | 0 | 3 | 0 |
| 4 | random_forest | 264 | 0 | 0 | 0 |
| 4 | random_forest_regressor | 1958 | 0 | 241 | 17 |
| 4 | xgboost | 264 | 0 | 261 | 15 |
| 4 | xgboost_regressor | 1814 | 0 | 417 | 75 |

### Variants by how many columns had under 500 observed rows (the pool is then the forest and the linear model): B2 against HyperImpute (transductive)

| block | under 500 observed | variants | impute_score: median gap · better / none / worse | which |
|---|---|---|---|---|
| 4 | some columns | 1 | -18.0% · 1 / 0 / 0 | mimic-cardio-donor_tmatch_20nan |
| 4 | no column | 2 | -19.5% · 2 / 0 / 0 | mimic-sofa-donor_tmatch_20nan, mimic-wide-donor_tmatch_20nan |
