# E269: the shuffled-truth control under MAR and MNAR (X42, ticket 135)

Read 2026-12-24 20:07 GMT-3 from commit `3628fcb832bb512fda0a0c3fd4f851b5b75e1e40`, command `e269_read.py read`, 24 processes.

Descriptive, no call. The control permutes each column's truths among its scored cells: right distributions, wrong rows. Lower is better on every score; mean/mode is 1.

## 1. What each score says of the control

Median over the level's variants of the per-variant mean. *Sees the rows*: variants where the control's `sw_score` reaches E182's floor of 0.1. *Moved*: scored cells whose value the permutation changed.

| level | variants | moved | `dist_score` | `impute_score` | `sw_score` | sees the rows |
|---|---|---|---|---|---|---|
| MAR 20nan | 12 | 0.898 | 0.000 | 1.362 | 0.772 | 12 / 12 |
| MAR 60nan | 12 | 0.917 | 0.000 | 1.333 | 0.486 | 12 / 12 |
| MCAR matched to MAR, 20nan | 12 | 0.904 | 0.000 | 1.403 | 0.833 | 12 / 12 |
| MCAR matched to MAR, 60nan | 12 | 0.917 | 0.000 | 1.396 | 0.492 | 12 / 12 |
| self-masking 60nan | 8 | 0.960 | 0.000 | 1.278 | 0.390 | 8 / 8 |
| censoring 60nan | 8 | 0.974 | 0.000 | 0.773 | 0.133 | 7 / 8 |
| MCAR 60nan, the MNAR tables | 8 | 0.971 | 0.000 | 1.411 | 0.533 | 8 / 8 |

Below the floor: `climate-model-simulation-crashes_censor_60nan`.

## 2. The imputers against the control, `sw_score`

Median `sw_score`, then the gap to the control (negative, the imputer is closer to the true rows) and better / none / worse per variant, Nadeau–Bengio at 1/4. Variants below the floor are counted too; there the comparison says nothing on rows.

| level | control | B2 | B2 against the control | TabPFN v2 | TabPFN v2 against the control | missForest | missForest against the control |
|---|---|---|---|---|---|---|---|
| MAR 20nan | 0.772 | 0.400 | -21% (6/1/5) | 0.400 | -24% (6/0/6) | 0.436 | -22% (6/1/5) |
| MAR 60nan | 0.486 | 0.348 | +14% (6/0/6) | 0.427 | +31% (6/0/6) | 0.454 | +29% (5/0/7) |
| MCAR matched to MAR, 20nan | 0.833 | 0.407 | -24% (6/2/4) | 0.422 | -23% (6/1/5) | 0.466 | -18% (6/3/3) |
| MCAR matched to MAR, 60nan | 0.492 | 0.389 | +13% (6/0/6) | 0.471 | +28% (6/0/6) | 0.469 | +29% (5/0/7) |
| self-masking 60nan | 0.390 | 0.445 | +9% (2/2/4) | 0.507 | +16% (2/1/5) | 0.552 | +30% (2/1/5) |
| censoring 60nan | 0.133 | 0.963 | +600% (0/0/8) | 0.960 | +595% (0/0/8) | 0.969 | +620% (0/0/8) |
| MCAR 60nan, the MNAR tables | 0.533 | 0.323 | -41% (5/1/2) | 0.393 | -37% (5/0/3) | 0.441 | -24% (5/0/3) |

## 3. The mechanism's effect on the control

The control's `sw_score` on the mechanism against MCAR on the same tables: relative gap, median over tables, two-sided Wilcoxon, uncorrected.

| mechanism | against | tables | median gap | tables lower | p |
|---|---|---|---|---|---|
| MAR 20nan | MCAR matched to MAR, 20nan | 12 | -5% | 9 / 12 | 0.0425 |
| MAR 60nan | MCAR matched to MAR, 60nan | 12 | -7% | 12 / 12 | 0.000488 |
| self-masking 60nan | MCAR 60nan, the MNAR tables | 8 | -26% | 8 / 8 | 0.00781 |
| censoring 60nan | MCAR 60nan, the MNAR tables | 8 | -70% | 8 / 8 | 0.00781 |

## 4. Per variant, `sw_score` and the folds behind it

| variant | control | B2 | TabPFN v2 | missForest | control, `impute_score` | B2, `impute_score` | TabPFN v2, `impute_score` | missForest, `impute_score` | folds |
|---|---|---|---|---|---|---|---|---|---|
| `texture_marf_20nan` | 0.851 | 0.071 | 0.061 | 0.071 | 1.281 | 0.108 | 0.107 | 0.115 | 15 |
| `splice_marf_20nan` | 0.300 | 0.352 | 0.406 | 0.381 | 1.045 | 0.870 | 0.836 | 0.838 | 15 |
| `wall-robot-navigation_marf_20nan` | 0.692 | 0.291 | 0.313 | 0.398 | 1.405 | 0.528 | 0.510 | 0.539 | 15 |
| `churn_marf_20nan` | 0.551 | 0.596 | 0.622 | 0.588 | 1.368 | 0.718 | 0.708 | 0.746 | 15 |
| `mfeat-zernike_marf_20nan` | 0.838 | 0.295 | 0.223 | 0.324 | 1.378 | 0.304 | 0.216 | 0.321 | 15 |
| `steel-plates-fault_marf_20nan` | 0.886 | 0.286 | 0.209 | 0.338 | 1.393 | 0.361 | 0.289 | 0.425 | 15 |
| `segment_marf_20nan` | 0.780 | 0.281 | 0.271 | 0.281 | 1.356 | 0.541 | 0.507 | 0.505 | 15 |
| `wdbc_marf_20nan` | 0.950 | 0.474 | 0.393 | 0.496 | 1.339 | 0.474 | 0.384 | 0.496 | 15 |
| `climate-model-simulation-crashes_marf_20nan` | 0.882 | 1.012 | 0.986 | 1.002 | 1.349 | 1.009 | 0.995 | 1.028 | 15 |
| `cmc_marf_20nan` | 0.601 | 0.702 | 0.709 | 0.596 | 1.446 | 0.871 | 0.856 | 0.941 | 15 |
| `tic-tac-toe_marf_20nan` | 0.410 | 0.448 | 0.539 | 0.474 | 1.042 | 0.621 | 0.641 | 0.997 | 15 |
| `diabetes_marf_20nan` | 0.763 | 0.824 | 0.817 | 0.828 | 1.375 | 0.926 | 0.899 | 0.906 | 15 |
| `texture_marf_60nan` | 0.582 | 0.045 | 0.046 | 0.076 | 1.160 | 0.130 | 0.146 | 0.193 | 15 |
| `splice_marf_60nan` | 0.127 | 0.297 | 0.506 | 0.388 | 1.049 | 0.932 | 0.928 | 0.950 | 15 |
| `wall-robot-navigation_marf_60nan` | 0.425 | 0.261 | 0.314 | 0.485 | 1.403 | 0.624 | 0.586 | 0.717 | 15 |
| `churn_marf_60nan` | 0.339 | 0.642 | 0.696 | 0.659 | 1.378 | 0.847 | 0.818 | 0.929 | 15 |
| `mfeat-zernike_marf_60nan` | 0.516 | 0.232 | 0.201 | 0.293 | 1.344 | 0.449 | 0.383 | 0.474 | 15 |
| `steel-plates-fault_marf_60nan` | 0.610 | 0.271 | 0.290 | 0.422 | 1.373 | 0.548 | 0.522 | 0.608 | 15 |
| `segment_marf_60nan` | 0.550 | 0.246 | 0.280 | 0.285 | 1.322 | 0.615 | 0.611 | 0.642 | 15 |
| `wdbc_marf_60nan` | 0.650 | 0.399 | 0.349 | 0.435 | 1.320 | 0.618 | 0.520 | 0.620 | 15 |
| `climate-model-simulation-crashes_marf_60nan` | 0.501 | 0.979 | 0.976 | 0.912 | 1.392 | 1.018 | 0.998 | 1.064 | 15 |
| `cmc_marf_60nan` | 0.335 | 0.558 | 0.631 | 0.481 | 1.280 | 0.855 | 0.830 | 0.945 | 15 |
| `diabetes_marf_60nan` | 0.472 | 0.826 | 0.914 | 0.767 | 1.397 | 1.007 | 0.971 | 1.031 | 15 |
| `tic-tac-toe_marf_60nan` | 0.206 | 0.428 | 0.545 | 0.474 | 1.045 | 0.861 | 0.867 | 0.963 | 15 |
| `texture_marfctl_20nan` | 1.154 | 0.082 | 0.068 | 0.082 | 1.412 | 0.108 | 0.097 | 0.113 | 15 |
| `splice_marfctl_20nan` | 0.304 | 0.354 | 0.416 | 0.379 | 1.053 | 0.864 | 0.842 | 0.833 | 15 |
| `wall-robot-navigation_marfctl_20nan` | 0.690 | 0.306 | 0.326 | 0.421 | 1.414 | 0.547 | 0.534 | 0.556 | 15 |
| `churn_marfctl_20nan` | 0.548 | 0.602 | 0.616 | 0.575 | 1.372 | 0.710 | 0.704 | 0.745 | 15 |
| `mfeat-zernike_marfctl_20nan` | 0.901 | 0.312 | 0.240 | 0.341 | 1.407 | 0.305 | 0.226 | 0.321 | 15 |
| `steel-plates-fault_marfctl_20nan` | 0.969 | 0.302 | 0.246 | 0.346 | 1.416 | 0.433 | 0.400 | 0.470 | 15 |
| `segment_marfctl_20nan` | 0.944 | 0.364 | 0.399 | 0.368 | 1.414 | 0.609 | 0.667 | 0.592 | 15 |
| `wdbc_marfctl_20nan` | 1.038 | 0.507 | 0.427 | 0.540 | 1.399 | 0.505 | 0.438 | 0.536 | 15 |
| `climate-model-simulation-crashes_marfctl_20nan` | 0.884 | 1.011 | 0.990 | 1.001 | 1.358 | 1.013 | 0.997 | 1.040 | 15 |
| `cmc_marfctl_20nan` | 0.558 | 0.670 | 0.665 | 0.578 | 1.369 | 0.887 | 0.863 | 0.979 | 15 |
| `tic-tac-toe_marfctl_20nan` | 0.441 | 0.451 | 0.533 | 0.511 | 1.141 | 0.657 | 0.667 | 1.033 | 15 |
| `diabetes_marfctl_20nan` | 0.782 | 0.844 | 0.834 | 0.825 | 1.408 | 0.919 | 0.896 | 0.903 | 15 |
| `texture_marfctl_60nan` | 1.024 | 0.064 | 0.055 | 0.091 | 1.413 | 0.139 | 0.127 | 0.190 | 15 |
| `splice_marfctl_60nan` | 0.128 | 0.367 | 0.541 | 0.388 | 1.056 | 0.946 | 0.935 | 0.950 | 15 |
| `wall-robot-navigation_marfctl_60nan` | 0.436 | 0.261 | 0.305 | 0.482 | 1.412 | 0.628 | 0.591 | 0.716 | 15 |
| `churn_marfctl_60nan` | 0.339 | 0.655 | 0.714 | 0.645 | 1.379 | 0.845 | 0.825 | 0.912 | 15 |
| `mfeat-zernike_marfctl_60nan` | 0.630 | 0.281 | 0.242 | 0.342 | 1.413 | 0.464 | 0.396 | 0.476 | 15 |
| `steel-plates-fault_marfctl_60nan` | 0.725 | 0.289 | 0.290 | 0.457 | 1.414 | 0.539 | 0.500 | 0.598 | 15 |
| `segment_marfctl_60nan` | 0.799 | 0.317 | 0.329 | 0.373 | 1.414 | 0.655 | 0.655 | 0.671 | 15 |
| `wdbc_marfctl_60nan` | 0.823 | 0.475 | 0.401 | 0.496 | 1.396 | 0.642 | 0.542 | 0.635 | 15 |
| `climate-model-simulation-crashes_marfctl_60nan` | 0.506 | 1.010 | 0.981 | 0.914 | 1.379 | 1.011 | 1.002 | 1.078 | 15 |
| `cmc_marfctl_60nan` | 0.368 | 0.612 | 0.686 | 0.542 | 1.384 | 0.922 | 0.896 | 0.994 | 15 |
| `diabetes_marfctl_60nan` | 0.478 | 0.900 | 0.916 | 0.741 | 1.397 | 0.974 | 0.956 | 0.998 | 15 |
| `tic-tac-toe_marfctl_60nan` | 0.219 | 0.411 | 0.592 | 0.441 | 1.096 | 0.902 | 0.872 | 1.005 | 15 |
| `texture_probit_60nan` | 0.714 | 0.088 | 0.135 | 0.261 | 1.229 | 0.222 | 0.306 | 0.435 | 15 |
| `wall-robot-navigation_probit_60nan` | 0.225 | 0.454 | 0.596 | 0.568 | 1.310 | 0.731 | 0.757 | 0.795 | 15 |
| `mfeat-zernike_probit_60nan` | 0.376 | 0.436 | 0.457 | 0.536 | 1.263 | 0.609 | 0.612 | 0.677 | 15 |
| `steel-plates-fault_probit_60nan` | 0.403 | 0.411 | 0.447 | 0.473 | 1.295 | 0.695 | 0.694 | 0.726 | 15 |
| `segment_probit_60nan` | 0.484 | 0.398 | 0.441 | 0.504 | 1.329 | 0.739 | 0.727 | 0.766 | 15 |
| `wdbc_probit_60nan` | 0.639 | 0.576 | 0.557 | 0.569 | 1.294 | 0.709 | 0.707 | 0.692 | 15 |
| `climate-model-simulation-crashes_probit_60nan` | 0.266 | 0.980 | 0.935 | 0.898 | 1.191 | 1.015 | 0.969 | 1.095 | 15 |
| `diabetes_probit_60nan` | 0.311 | 0.886 | 0.975 | 0.887 | 1.253 | 0.986 | 0.993 | 1.037 | 15 |
| `texture_censor_60nan` | 0.188 | 0.782 | 0.708 | 0.812 | 0.530 | 0.837 | 0.711 | 0.812 | 15 |
| `wall-robot-navigation_censor_60nan` | 0.111 | 0.956 | 0.961 | 0.967 | 0.998 | 0.996 | 0.993 | 0.998 | 15 |
| `mfeat-zernike_censor_60nan` | 0.129 | 0.888 | 0.885 | 0.931 | 0.679 | 0.902 | 0.897 | 0.957 | 15 |
| `steel-plates-fault_censor_60nan` | 0.424 | 0.982 | 0.983 | 0.988 | 1.216 | 0.996 | 0.995 | 1.000 | 15 |
| `segment_censor_60nan` | 0.136 | 0.970 | 0.960 | 0.980 | 1.357 | 0.998 | 0.996 | 0.998 | 15 |
| `wdbc_censor_60nan` | 0.256 | 0.869 | 0.905 | 0.942 | 0.840 | 0.903 | 0.924 | 0.970 | 15 |
| `climate-model-simulation-crashes_censor_60nan` | 0.098 | 0.999 | 1.000 | 0.980 | 0.461 | 1.000 | 1.000 | 1.005 | 15 |
| `diabetes_censor_60nan` | 0.128 | 0.984 | 0.977 | 0.971 | 0.706 | 0.993 | 0.985 | 0.994 | 15 |
| `texture_60nan` | 0.938 | 0.070 | 0.078 | 0.121 | 1.415 | 0.174 | 0.202 | 0.234 | 15 |
| `wall-robot-navigation_60nan` | 0.334 | 0.314 | 0.444 | 0.481 | 1.412 | 0.712 | 0.711 | 0.844 | 15 |
| `mfeat-zernike_60nan` | 0.506 | 0.295 | 0.301 | 0.351 | 1.408 | 0.550 | 0.544 | 0.555 | 15 |
| `steel-plates-fault_60nan` | 0.559 | 0.329 | 0.371 | 0.458 | 1.410 | 0.665 | 0.641 | 0.703 | 15 |
| `segment_60nan` | 0.663 | 0.316 | 0.378 | 0.407 | 1.415 | 0.682 | 0.662 | 0.694 | 15 |
| `wdbc_60nan` | 0.764 | 0.450 | 0.408 | 0.424 | 1.405 | 0.660 | 0.592 | 0.617 | 15 |
| `climate-model-simulation-crashes_60nan` | 0.373 | 0.994 | 0.992 | 0.773 | 1.392 | 1.014 | 1.007 | 1.130 | 15 |
| `diabetes_60nan` | 0.380 | 0.829 | 0.853 | 0.674 | 1.414 | 0.994 | 0.952 | 1.025 | 15 |

## 5. Coverage of the runs read (E263's and E264's)

| source: items present / expected | marf_20nan | marfctl_20nan | marf_60nan | marfctl_60nan |
|---|---|---|---|---|
| B2, its ledgers and nine live baselines | 36 / 36 | 36 / 36 | 36 / 36 | 36 / 36 |
| classics | 36 / 36 | 36 / 36 | 36 / 36 | 36 / 36 |
| tabpfn | 36 / 36 | 36 / 36 | 36 / 36 | 36 / 36 |
| macode | 36 / 36 | - | 36 / 36 | - |
| remasker | 24 / 24 | - | 24 / 24 | - |
| hyperimpute | 36 / 36 | - | 36 / 36 | - |
| gain | 36 / 36 | - | 36 / 36 | - |

| source: items present / expected | probit_60nan | censor_60nan | 60nan (MCAR) |
|---|---|---|---|
| B2, its ledgers and nine live baselines | 24 / 24 | 24 / 24 | 24 / 24 |
| classics | 24 / 24 | 24 / 24 | - |
| tabpfn | 24 / 24 | 24 / 24 | 24 / 24 |
| macode | 24 / 24 | 24 / 24 | - |
| remasker | 24 / 24 | - | - |
| hyperimpute | 24 / 24 | 24 / 24 | - |
| gain | 24 / 24 | 24 / 24 | - |
| notmiwae | 24 / 24 | 24 / 24 | - |
