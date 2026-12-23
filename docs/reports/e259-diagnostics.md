# E259 · Three diagnostics of B2 on Block 1 (S32, S34, B-17; ticket 128)

Read 2026-12-23 03:03 GMT-3 from commit `e5a5112d10a8e968aa6a3c4f9a3cb58e7f9093db`, command `scripts/explore/e259_read.py read`.

**Descriptive, no call.** The scores behind all three were read in E236–E238; they explain, they do not confirm. B2 is `e237-b1-b2`; induced cells, lower is better, means over 15 folds (3 seeds × 5).

## Coverage

| source | items found / expected | missing |
|---|---|---|
| B2 (`e237-b1-b2`, metrics and ledgers) | 144 / 144 | none |
| TabPFN v2 (CSV) | 144 / 144 | none |

## S32: where B2 is better than TabPFN v2 in `impute_score`

Better / none / worse for B2 (Nadeau–Bengio 1/4): 3 / 20 / 25 of 48 variants; median gap +2.4%. Gap = (B2 − TabPFN v2) / TabPFN v2 of paired means, negative means B2 ahead.

The 3 variants where B2 is better:

| variant | B2 | TabPFN v2 | gap |
|---|---|---|---|
| texture_40nan | 0.1353 | 0.1491 | -9.2% |
| texture_60nan | 0.1742 | 0.2020 | -13.7% |
| texture_80nan | 0.2885 | 0.3426 | -15.8% |

Rows and columns split at the median over the tables; the ticket fixes no cut, and with this few tables the factors overlap.

| factor | group | tables | variants | median gap · better / none / worse |
|---|---|---|---|---|
| rate | 20nan | 12 | 12 | +1.5% · 0 / 7 / 5 |
| rate | 40nan | 12 | 12 | +1.9% · 1 / 7 / 4 |
| rate | 60nan | 12 | 12 | +2.8% · 1 / 5 / 6 |
| rate | 80nan | 12 | 12 | +4.3% · 1 / 1 / 10 |
| type | mixed and categorical | 4 | 16 | +2.1% · 0 / 5 / 11 |
| type | numerical | 8 | 32 | +2.9% · 3 / 15 / 14 |
| rows | above 1970.5 | 6 | 24 | +1.4% · 3 / 9 / 12 |
| rows | at most 1970.5 | 6 | 24 | +3.6% · 0 / 11 / 13 |
| columns | above 22 | 6 | 24 | +2.2% · 3 / 9 / 12 |
| columns | at most 22 | 6 | 24 | +2.8% · 0 / 11 / 13 |

| table | rows | columns | type | median gap · better / none / worse |
|---|---|---|---|---|
| churn | 5000 | 20 | mixed and categorical | +1.5% · 0 / 0 / 4 |
| climate-model-simulation-crashes | 540 | 20 | numerical | +1.1% · 0 / 4 / 0 |
| cmc | 1473 | 9 | mixed and categorical | +3.2% · 0 / 2 / 2 |
| diabetes | 768 | 8 | numerical | +4.0% · 0 / 0 / 4 |
| mfeat-zernike | 2000 | 47 | numerical | +6.1% · 0 / 1 / 3 |
| segment | 2310 | 19 | numerical | +2.9% · 0 / 3 / 1 |
| splice | 3190 | 60 | mixed and categorical | +1.6% · 0 / 1 / 3 |
| steel-plates-fault | 1941 | 27 | numerical | +4.4% · 0 / 3 / 1 |
| texture | 5500 | 40 | numerical | -11.5% · 3 / 1 / 0 |
| tic-tac-toe | 958 | 9 | mixed and categorical | +3.6% · 0 / 2 / 2 |
| wall-robot-navigation | 5456 | 24 | numerical | +0.6% · 0 / 3 / 1 |
| wdbc | 569 | 30 | numerical | +12.3% · 0 / 0 / 4 |

## S34: does the validation mask tell the variants with a test `impute_score` above 1.0?

Not recorded: none of the 144 `raw_fold_metrics.csv` has a loss or a score on the validation mask. In its place (the ticket's amendment), `impute/masked/impute_score`: observed cells of the test rows, hidden on purpose, whose truth a user would hold.

| field | runs with it |
|---|---|
| `impute/masked/impute_score` | 144 / 144 |

AUC over 48 variants, 8 of them above 1.0; 1: every one of those has a higher value than the rest; 0.5: no information. A field some run lacks is not read, and the AUC is undefined (—) without variants on both sides.

| field | AUC |
|---|---|
| `impute/masked/impute_score` | 1.0000 |

The variants above 1.0:

| variant | test `impute_score` | `impute/masked/impute_score` |
|---|---|---|
| climate-model-simulation-crashes_20nan | 1.0112 | 1.0094 |
| climate-model-simulation-crashes_40nan | 1.0160 | 1.0138 |
| climate-model-simulation-crashes_60nan | 1.0138 | 1.0153 |
| climate-model-simulation-crashes_80nan | 1.0249 | 1.0215 |
| tic-tac-toe_80nan | 1.0411 | 1.0914 |
| cmc_80nan | 1.0321 | 1.0581 |
| diabetes_80nan | 1.0410 | 1.0577 |
| splice_80nan | 1.0099 | 1.0131 |

## B-17: `impute_score_classcond` of B2 on the tables with categorical columns

B2's own errors over those of the mean/mode of the row's class (training rows only): that fill scores 1, below 1 B2 is better than it. The fill reads the class, which B2 does not see: a stricter bar, not a deployable imputer.

Better / none / worse than the fill (Nadeau–Bengio 1/4 against 1): 9 / 4 / 3 of 16 variants.

| variant | `impute_score` | `impute_score_classcond` | 95% interval | against the fill |
|---|---|---|---|---|
| tic-tac-toe_20nan | 0.7062 | 0.7208 | [0.6565, 0.7850] | better |
| tic-tac-toe_40nan | 0.8795 | 0.9199 | [0.8761, 0.9638] | better |
| tic-tac-toe_60nan | 0.9891 | 1.0397 | [0.9763, 1.1031] | none |
| tic-tac-toe_80nan | 1.0411 | 1.0738 | [1.0346, 1.1131] | worse |
| cmc_20nan | 0.8950 | 0.9137 | [0.8759, 0.9515] | better |
| cmc_40nan | 0.9280 | 0.9368 | [0.9011, 0.9726] | better |
| cmc_60nan | 0.9708 | 0.9755 | [0.9443, 1.0067] | none |
| cmc_80nan | 1.0321 | 1.0443 | [1.0099, 1.0786] | worse |
| churn_20nan | 0.7703 | 0.7730 | [0.7652, 0.7807] | better |
| churn_40nan | 0.8462 | 0.8488 | [0.8417, 0.8558] | better |
| churn_60nan | 0.9104 | 0.9122 | [0.9048, 0.9196] | better |
| churn_80nan | 0.9892 | 0.9914 | [0.9808, 1.0019] | none |
| splice_20nan | 0.8834 | 0.8907 | [0.8726, 0.9088] | better |
| splice_40nan | 0.9280 | 0.9375 | [0.9304, 0.9447] | better |
| splice_60nan | 0.9943 | 1.0046 | [0.9862, 1.0231] | none |
| splice_80nan | 1.0099 | 1.0162 | [1.0087, 1.0238] | worse |
