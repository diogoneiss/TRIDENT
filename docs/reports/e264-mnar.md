# E264: B2 under MNAR on Block 1's 8 numerical tables (ticket 132)

Read 2026-12-24 13:29 GMT-3 from commit `c929d993b9c97ff8fd366549fb6b9dcd936360df`, command `scripts/explore/e263_read.py read e264`, 8 processes.

These tables and seeds were read under MCAR (E236 to E242, E253) and B2 was chosen knowing part of that; the gaps are new.

## Coverage and checks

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

Every check passed: mean/mode of every offline CSV equal to the B2 run's (rel 1e-6); every ledger the gaps of its rebuilt fold, with the complete table's values; every fills file on the ledger's cells; every fill, the refitted classics' against the B2 run's record, rescoring within 0.005. Of the MCAR runs of section 6 only the variant, seed, mean/mode and finiteness. Beyond rel 1e-6, so read but listed:

| method | item | largest fold drift of `impute_score` |
|---|---|---|
| kNN-5 | texture_censor_60nan_s7002 | 1.24e-06 |
| kNN-10 | wall-robot-navigation_censor_60nan_s7003 | 1.96e-05 |
| kNN-5 | wall-robot-navigation_censor_60nan_s7003 | 2.39e-05 |
| kNN-10 | steel-plates-fault_probit_60nan_s7003 | 4.19e-06 |
| kNN-5 | steel-plates-fault_probit_60nan_s7003 | 1.65e-05 |
| kNN-10 | segment_probit_60nan_s7003 | 5.63e-06 |
| kNN-5 | segment_probit_60nan_s7003 | 9.83e-05 |

Fewer than 15 fold pairs:

none.

Lower is better on every score. Gap = (B2 − opponent) / opponent of the paired fold means; negative, B2 is ahead. NB: Nadeau–Bengio's 95% interval over the (seed, fold) pairs at that test/train ratio, better / none / worse for B2; 1/4 is the registered one and 2/7 the folds' real ratio. `bar` is the best of mean/mode, kNN-5, kNN-10, HGB and LightGBM, `strong_live` the best of missForest, condexp, SoftImpute and ICE, `strong` those four and TabPFN v2; each is chosen per run on the five-fold mean of the score being read. HyperImpute (transductive) sees the test rows' observed cells; every other method is fitted on the training rows only.

## 1. `impute_score`, each mechanism apart

Two-sided Wilcoxon over the tables' gaps. **Primary:** `bar` and TabPFN v2, Holm over the two; B2 ahead or behind at Holm p < 0.05, no call otherwise. **Secondary, descriptive:** the others, Holm over them printed. With 8 tables the smallest p is 0.0078: over the seven of `probit_60nan` Holm starts at 0.0547, so none can pass 0.05, while over the six of `censor_60nan` it starts at 0.0469 and one can. `texture` and `wall-robot-navigation` under `censor_60nan` were read in E261, where B2 fell behind both primary opponents on `texture` and behind TabPFN v2 on `wall-robot-navigation`.

### `probit_60nan`, primary

| B2 against | tables | median gap | Wilcoxon p | Holm p | call | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|---|---|
| `bar` | 8 | -5.9% | 0.0234 | 0.0469 | **B2 ahead of `bar`** | 6 / 2 / 0 | 6 / 2 / 0 |
| TabPFN v2 | 8 | -0.2% | 0.742 | 0.742 | **no call** | 2 / 4 / 2 | 2 / 4 / 2 |

### `probit_60nan`, secondary

| B2 against | tables | median gap | Wilcoxon p | Holm p | descriptive reading | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|---|---|
| missForest | 8 | -6.1% | 0.0156 | 0.0625 | no call | 6 / 2 / 0 | 6 / 2 / 0 |
| `strong_live` | 8 | -3.9% | 0.0547 | 0.109 | no call | 4 / 4 / 0 | 4 / 4 / 0 |
| MaCoDE | 8 | -12.6% | 0.00781 | 0.0547 | no call | 8 / 0 / 0 | 8 / 0 / 0 |
| ReMasker | 8 | -8.5% | 0.00781 | 0.0547 | no call | 5 / 3 / 0 | 5 / 3 / 0 |
| HyperImpute (transductive) | 8 | -3.6% | 0.25 | 0.25 | no call | 4 / 3 / 1 | 4 / 3 / 1 |
| GAIN (inductive) | 8 | -29.0% | 0.00781 | 0.0547 | no call | 8 / 0 / 0 | 8 / 0 / 0 |
| not-MIWAE | 8 | -7.3% | 0.0156 | 0.0625 | no call | 7 / 1 / 0 | 7 / 1 / 0 |

### `censor_60nan`, primary

| B2 against | tables | median gap | Wilcoxon p | Holm p | call | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|---|---|
| `bar` | 8 | +0.2% | 0.109 | 0.219 | **no call** | 0 / 6 / 2 | 0 / 6 / 2 |
| TabPFN v2 | 8 | +0.2% | 0.195 | 0.219 | **no call** | 1 / 4 / 3 | 1 / 5 / 2 |

### `censor_60nan`, secondary

| B2 against | tables | median gap | Wilcoxon p | Holm p | descriptive reading | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|---|---|
| missForest | 8 | -0.3% | 0.109 | 0.438 | no call | 4 / 4 / 0 | 3 / 5 / 0 |
| `strong_live` | 8 | -0.1% | 0.109 | 0.438 | no call | 4 / 4 / 0 | 3 / 5 / 0 |
| MaCoDE | 8 | -0.3% | 0.109 | 0.438 | no call | 3 / 4 / 1 | 3 / 4 / 1 |
| HyperImpute (transductive) | 8 | -0.3% | 0.547 | 0.547 | no call | 1 / 6 / 1 | 1 / 6 / 1 |
| GAIN (inductive) | 8 | -1.7% | 0.0391 | 0.234 | no call | 4 / 3 / 1 | 4 / 3 / 1 |
| not-MIWAE | 8 | +4.7% | 0.0391 | 0.234 | no call | 1 / 3 / 4 | 1 / 3 / 4 |

## 2. Signed bias, no call

Fill − truth on the hidden cells, averaged within a column, over the column's standard deviation in the complete table's training rows (E244's unit), signed so that positive is a pull toward the observed side, averaged over the columns the mechanism touches. Mean ± half of the NB 95% interval at 1/4 (at 2/7).

### `probit_60nan`

| method | climate-model-simulation-crashes | wall-robot-navigation | mfeat-zernike | segment | steel-plates-fault | wdbc | texture | diabetes | mean of the tables |
|---|---|---|---|---|---|---|---|---|---|
| B2 | +0.572 ± 0.035 (0.036) | +0.229 ± 0.012 (0.013) | +0.239 ± 0.015 (0.015) | +0.128 ± 0.029 (0.031) | +0.183 ± 0.028 (0.029) | +0.265 ± 0.052 (0.055) | +0.033 ± 0.008 (0.008) | +0.499 ± 0.058 (0.061) | +0.269 |
| mean/mode | +0.575 ± 0.019 (0.021) | +0.450 ± 0.011 (0.012) | +0.514 ± 0.015 (0.016) | +0.405 ± 0.023 (0.024) | +0.482 ± 0.032 (0.034) | +0.464 ± 0.072 (0.076) | +0.562 ± 0.024 (0.025) | +0.519 ± 0.058 (0.062) | +0.496 |
| kNN-5 | +0.581 ± 0.022 (0.024) | +0.367 ± 0.012 (0.013) | +0.398 ± 0.018 (0.019) | +0.358 ± 0.028 (0.029) | +0.382 ± 0.028 (0.029) | +0.348 ± 0.061 (0.065) | +0.081 ± 0.018 (0.019) | +0.524 ± 0.058 (0.061) | +0.380 |
| kNN-10 | +0.578 ± 0.023 (0.024) | +0.370 ± 0.012 (0.013) | +0.409 ± 0.015 (0.016) | +0.366 ± 0.025 (0.027) | +0.371 ± 0.030 (0.031) | +0.371 ± 0.062 (0.065) | +0.099 ± 0.017 (0.018) | +0.525 ± 0.058 (0.061) | +0.386 |
| HGB | +0.561 ± 0.025 (0.026) | +0.271 ± 0.010 (0.010) | +0.245 ± 0.016 (0.017) | +0.139 ± 0.023 (0.024) | +0.188 ± 0.028 (0.029) | +0.250 ± 0.058 (0.061) | +0.059 ± 0.011 (0.012) | +0.471 ± 0.049 (0.052) | +0.273 |
| LightGBM | +0.562 ± 0.027 (0.029) | +0.270 ± 0.010 (0.011) | +0.246 ± 0.015 (0.016) | +0.138 ± 0.023 (0.024) | +0.188 ± 0.028 (0.030) | +0.251 ± 0.058 (0.061) | +0.064 ± 0.011 (0.011) | +0.472 ± 0.045 (0.048) | +0.274 |
| missForest | +0.572 ± 0.041 (0.043) | +0.244 ± 0.016 (0.017) | +0.309 ± 0.017 (0.018) | +0.172 ± 0.018 (0.019) | +0.182 ± 0.033 (0.035) | +0.248 ± 0.042 (0.044) | +0.165 ± 0.011 (0.012) | +0.553 ± 0.084 (0.088) | +0.305 |
| ICE | +0.575 ± 0.019 (0.020) | +0.355 ± 0.012 (0.013) | +0.310 ± 0.016 (0.017) | +0.222 ± 0.030 (0.032) | +0.293 ± 0.033 (0.035) | +0.299 ± 0.051 (0.054) | +0.125 ± 0.014 (0.015) | +0.461 ± 0.049 (0.052) | +0.330 |
| SoftImpute | +0.558 ± 0.029 (0.031) | +0.399 ± 0.014 (0.014) | +0.234 ± 0.017 (0.018) | +0.283 ± 0.023 (0.024) | +0.267 ± 0.037 (0.039) | +0.200 ± 0.042 (0.045) | +0.041 ± 0.008 (0.009) | +0.490 ± 0.060 (0.063) | +0.309 |
| condexp | +0.575 ± 0.021 (0.022) | +0.416 ± 0.011 (0.012) | +0.328 ± 0.011 (0.012) | +0.356 ± 0.022 (0.023) | +0.391 ± 0.034 (0.036) | +0.236 ± 0.036 (0.038) | +0.085 ± 0.008 (0.008) | +0.501 ± 0.049 (0.052) | +0.361 |
| TabPFN v2 | +0.491 ± 0.023 (0.025) | +0.244 ± 0.012 (0.013) | +0.216 ± 0.013 (0.014) | +0.151 ± 0.022 (0.024) | +0.191 ± 0.028 (0.030) | +0.226 ± 0.046 (0.049) | +0.056 ± 0.009 (0.009) | +0.544 ± 0.046 (0.049) | +0.265 |
| MaCoDE | +0.574 ± 0.039 (0.041) | +0.189 ± 0.006 (0.006) | +0.405 ± 0.026 (0.028) | +0.182 ± 0.021 (0.023) | +0.262 ± 0.035 (0.037) | +0.428 ± 0.080 (0.085) | +0.076 ± 0.015 (0.016) | +0.601 ± 0.056 (0.059) | +0.340 |
| ReMasker | +0.721 ± 0.096 (0.102) | +0.210 ± 0.013 (0.014) | +0.345 ± 0.035 (0.037) | +0.125 ± 0.033 (0.035) | +0.260 ± 0.038 (0.040) | +0.444 ± 0.069 (0.072) | +0.063 ± 0.013 (0.014) | +0.528 ± 0.088 (0.093) | +0.337 |
| HyperImpute (transductive) | +0.566 ± 0.019 (0.020) | +0.167 ± 0.009 (0.009) | +0.192 ± 0.034 (0.036) | +0.125 ± 0.018 (0.019) | +0.187 ± 0.047 (0.050) | +0.200 ± 0.045 (0.048) | +0.052 ± 0.008 (0.008) | +0.475 ± 0.043 (0.045) | +0.246 |
| GAIN (inductive) | +0.647 ± 0.075 (0.080) | +0.480 ± 0.036 (0.038) | +0.587 ± 0.091 (0.096) | +0.320 ± 0.124 (0.130) | +0.408 ± 0.155 (0.163) | +0.575 ± 0.098 (0.103) | +0.571 ± 0.125 (0.132) | +0.561 ± 0.068 (0.071) | +0.519 |
| not-MIWAE | +0.697 ± 0.060 (0.063) | +0.372 ± 0.021 (0.022) | +0.143 ± 0.017 (0.018) | +0.154 ± 0.022 (0.023) | +0.233 ± 0.037 (0.039) | +0.192 ± 0.062 (0.065) | +0.024 ± 0.008 (0.008) | +0.459 ± 0.063 (0.066) | +0.284 |

- segment_probit_60nan: region.pixel.count constant in the training rows, left out

### `censor_60nan`

| method | climate-model-simulation-crashes | wall-robot-navigation | mfeat-zernike | segment | steel-plates-fault | wdbc | texture | diabetes | mean of the tables |
|---|---|---|---|---|---|---|---|---|---|
| B2 | +1.731 ± 0.028 (0.030) | +1.440 ± 0.014 (0.015) | +1.244 ± 0.022 (0.023) | +1.021 ± 0.028 (0.030) | +1.125 ± 0.062 (0.065) | +1.072 ± 0.056 (0.059) | +1.112 ± 0.035 (0.037) | +1.458 ± 0.064 (0.068) | +1.275 |
| mean/mode | +1.732 ± 0.021 (0.022) | +1.368 ± 0.005 (0.005) | +1.586 ± 0.015 (0.015) | +1.296 ± 0.019 (0.020) | +1.379 ± 0.059 (0.062) | +1.459 ± 0.047 (0.049) | +1.607 ± 0.018 (0.019) | +1.504 ± 0.038 (0.040) | +1.491 |
| kNN-5 | +1.732 ± 0.022 (0.023) | +1.343 ± 0.010 (0.011) | +1.529 ± 0.016 (0.017) | +1.239 ± 0.028 (0.029) | +1.230 ± 0.057 (0.060) | +1.397 ± 0.048 (0.051) | +1.237 ± 0.020 (0.021) | +1.518 ± 0.046 (0.049) | +1.403 |
| kNN-10 | +1.733 ± 0.021 (0.022) | +1.346 ± 0.010 (0.010) | +1.534 ± 0.017 (0.018) | +1.236 ± 0.024 (0.025) | +1.235 ± 0.055 (0.058) | +1.402 ± 0.048 (0.050) | +1.240 ± 0.020 (0.021) | +1.505 ± 0.040 (0.042) | +1.404 |
| HGB | +1.736 ± 0.024 (0.025) | +1.462 ± 0.013 (0.014) | +1.242 ± 0.014 (0.015) | +0.926 ± 0.030 (0.032) | +1.132 ± 0.056 (0.059) | +1.086 ± 0.055 (0.058) | +0.953 ± 0.018 (0.019) | +1.429 ± 0.045 (0.048) | +1.246 |
| LightGBM | +1.737 ± 0.024 (0.025) | +1.463 ± 0.018 (0.019) | +1.243 ± 0.015 (0.016) | +0.932 ± 0.032 (0.034) | +1.133 ± 0.053 (0.056) | +1.086 ± 0.054 (0.057) | +0.958 ± 0.019 (0.020) | +1.428 ± 0.041 (0.043) | +1.248 |
| missForest | +1.729 ± 0.024 (0.025) | +1.545 ± 0.030 (0.031) | +1.415 ± 0.024 (0.025) | +1.190 ± 0.074 (0.079) | +1.274 ± 0.048 (0.050) | +1.359 ± 0.096 (0.101) | +1.219 ± 0.065 (0.069) | +1.448 ± 0.053 (0.056) | +1.397 |
| ICE | +1.732 ± 0.021 (0.022) | +1.414 ± 0.024 (0.025) | +1.525 ± 0.018 (0.019) | +1.274 ± 0.033 (0.035) | +1.281 ± 0.072 (0.076) | +1.424 ± 0.049 (0.052) | +1.575 ± 0.029 (0.031) | +1.501 ± 0.039 (0.041) | +1.466 |
| SoftImpute | +1.730 ± 0.022 (0.023) | +1.410 ± 0.013 (0.014) | +1.498 ± 0.024 (0.025) | +1.291 ± 0.031 (0.032) | +1.311 ± 0.064 (0.068) | +1.418 ± 0.052 (0.055) | +1.446 ± 0.026 (0.028) | +1.500 ± 0.049 (0.052) | +1.450 |
| condexp | +1.732 ± 0.021 (0.022) | +1.392 ± 0.008 (0.009) | +1.513 ± 0.018 (0.019) | +1.276 ± 0.025 (0.026) | +1.330 ± 0.059 (0.062) | +1.374 ± 0.053 (0.056) | +1.502 ± 0.029 (0.031) | +1.498 ± 0.043 (0.045) | +1.452 |
| TabPFN v2 | +1.733 ± 0.026 (0.027) | +1.484 ± 0.014 (0.015) | +1.207 ± 0.015 (0.015) | +0.876 ± 0.024 (0.025) | +1.152 ± 0.055 (0.058) | +1.159 ± 0.050 (0.053) | +0.996 ± 0.019 (0.020) | +1.426 ± 0.037 (0.039) | +1.254 |
| MaCoDE | +1.735 ± 0.022 (0.023) | +1.490 ± 0.013 (0.014) | +1.465 ± 0.017 (0.018) | +1.132 ± 0.033 (0.035) | +1.227 ± 0.057 (0.060) | +1.366 ± 0.055 (0.058) | +1.103 ± 0.023 (0.024) | +1.443 ± 0.041 (0.043) | +1.370 |
| HyperImpute (transductive) | +1.734 ± 0.022 (0.023) | +1.506 ± 0.019 (0.020) | +1.184 ± 0.023 (0.024) | +1.113 ± 0.121 (0.128) | +1.214 ± 0.059 (0.063) | +1.427 ± 0.060 (0.064) | +1.075 ± 0.027 (0.028) | +1.510 ± 0.064 (0.068) | +1.346 |
| GAIN (inductive) | +1.730 ± 0.037 (0.039) | +1.359 ± 0.061 (0.064) | +1.928 ± 0.075 (0.079) | +1.325 ± 0.140 (0.148) | +1.947 ± 0.424 (0.447) | +1.817 ± 0.229 (0.241) | +1.715 ± 0.302 (0.319) | +1.502 ± 0.061 (0.064) | +1.665 |
| not-MIWAE | +1.762 ± 0.030 (0.031) | +0.678 ± 0.123 (0.130) | +0.498 ± 0.058 (0.061) | +0.236 ± 0.080 (0.084) | +0.686 ± 0.096 (0.102) | +0.276 ± 0.074 (0.078) | -0.118 ± 0.320 (0.338) | +1.236 ± 0.066 (0.070) | +0.657 |
| LOD (told the side) | +1.029 ± 0.021 (0.022) | +0.732 ± 0.005 (0.006) | +0.901 ± 0.014 (0.015) | +0.685 ± 0.019 (0.021) | +0.781 ± 0.054 (0.057) | +0.803 ± 0.045 (0.047) | +0.829 ± 0.018 (0.019) | +0.854 ± 0.036 (0.038) | +0.827 |

- segment_censor_60nan: region.pixel.count, short.line.density.5, short.line.density.2 left complete by the cut, left out
- steel-plates-fault_censor_60nan: V12, V13, V20, V21 left complete by the cut, left out

## 3. Per table, `impute_score`

### `probit_60nan`

| table | opponent (a tier's member per seed) | fold pairs | B2 | opponent | gap | B2 − opponent | NB 1/4, 95% | NB 2/7, 95% |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | `bar` (mean_mode, mean_mode, mean_mode) | 15 | 1.0151 | 1.0000 | +1.5% | +0.0151 | [-0.0224, +0.0526] none | [-0.0245, +0.0547] none |
| climate-model-simulation-crashes | TabPFN v2 | 15 | 1.0151 | 0.9693 | +4.7% | +0.0458 | [+0.0078, +0.0839] worse | [+0.0057, +0.0860] worse |
| climate-model-simulation-crashes | missForest | 15 | 1.0151 | 1.0951 | -7.3% | -0.0799 | [-0.1176, -0.0423] better | [-0.1196, -0.0403] better |
| climate-model-simulation-crashes | `strong_live` (ice, ice, condexp) | 15 | 1.0151 | 1.0327 | -1.7% | -0.0176 | [-0.0755, +0.0404] none | [-0.0787, +0.0436] none |
| climate-model-simulation-crashes | MaCoDE | 15 | 1.0151 | 1.1180 | -9.2% | -0.1029 | [-0.1424, -0.0634] better | [-0.1445, -0.0612] better |
| climate-model-simulation-crashes | ReMasker | 15 | 1.0151 | 1.1370 | -10.7% | -0.1219 | [-0.1739, -0.0699] better | [-0.1768, -0.0671] better |
| climate-model-simulation-crashes | HyperImpute (transductive) | 15 | 1.0151 | 1.0637 | -4.6% | -0.0486 | [-0.0857, -0.0115] better | [-0.0878, -0.0095] better |
| climate-model-simulation-crashes | GAIN (inductive) | 15 | 1.0151 | 1.1017 | -7.9% | -0.0865 | [-0.1454, -0.0277] better | [-0.1487, -0.0244] better |
| climate-model-simulation-crashes | not-MIWAE | 15 | 1.0151 | 1.1676 | -13.1% | -0.1525 | [-0.2049, -0.1001] better | [-0.2078, -0.0972] better |
| wall-robot-navigation | `bar` (lgbm, lgbm, lgbm) | 15 | 0.7307 | 0.7941 | -8.0% | -0.0635 | [-0.0738, -0.0532] better | [-0.0743, -0.0526] better |
| wall-robot-navigation | TabPFN v2 | 15 | 0.7307 | 0.7566 | -3.4% | -0.0259 | [-0.0376, -0.0143] better | [-0.0382, -0.0137] better |
| wall-robot-navigation | missForest | 15 | 0.7307 | 0.7948 | -8.1% | -0.0641 | [-0.0820, -0.0462] better | [-0.0829, -0.0452] better |
| wall-robot-navigation | `strong_live` (missforest, missforest, missforest) | 15 | 0.7307 | 0.7948 | -8.1% | -0.0641 | [-0.0820, -0.0462] better | [-0.0829, -0.0452] better |
| wall-robot-navigation | MaCoDE | 15 | 0.7307 | 0.7473 | -2.2% | -0.0166 | [-0.0308, -0.0025] better | [-0.0316, -0.0017] better |
| wall-robot-navigation | ReMasker | 15 | 0.7307 | 0.7345 | -0.5% | -0.0038 | [-0.0161, +0.0084] none | [-0.0168, +0.0091] none |
| wall-robot-navigation | HyperImpute (transductive) | 15 | 0.7307 | 0.7896 | -7.5% | -0.0589 | [-0.0742, -0.0437] better | [-0.0750, -0.0428] better |
| wall-robot-navigation | GAIN (inductive) | 15 | 0.7307 | 1.0075 | -27.5% | -0.2769 | [-0.2937, -0.2600] better | [-0.2947, -0.2591] better |
| wall-robot-navigation | not-MIWAE | 15 | 0.7307 | 0.8833 | -17.3% | -0.1526 | [-0.1681, -0.1371] better | [-0.1689, -0.1363] better |
| mfeat-zernike | `bar` (lgbm, hgb, lgbm) | 15 | 0.6093 | 0.6710 | -9.2% | -0.0617 | [-0.0735, -0.0500] better | [-0.0741, -0.0494] better |
| mfeat-zernike | TabPFN v2 | 15 | 0.6093 | 0.6123 | -0.5% | -0.0030 | [-0.0136, +0.0075] none | [-0.0142, +0.0081] none |
| mfeat-zernike | missForest | 15 | 0.6093 | 0.6775 | -10.1% | -0.0682 | [-0.0793, -0.0571] better | [-0.0799, -0.0565] better |
| mfeat-zernike | `strong_live` (missforest, missforest, missforest) | 15 | 0.6093 | 0.6775 | -10.1% | -0.0682 | [-0.0793, -0.0571] better | [-0.0799, -0.0565] better |
| mfeat-zernike | MaCoDE | 15 | 0.6093 | 0.9164 | -33.5% | -0.3072 | [-0.3221, -0.2922] better | [-0.3229, -0.2914] better |
| mfeat-zernike | ReMasker | 15 | 0.6093 | 0.6926 | -12.0% | -0.0833 | [-0.1008, -0.0659] better | [-0.1017, -0.0649] better |
| mfeat-zernike | HyperImpute (transductive) | 15 | 0.6093 | 0.5954 | +2.3% | +0.0139 | [-0.0169, +0.0448] none | [-0.0186, +0.0465] none |
| mfeat-zernike | GAIN (inductive) | 15 | 0.6093 | 1.0600 | -42.5% | -0.4507 | [-0.4959, -0.4055] better | [-0.4984, -0.4031] better |
| mfeat-zernike | not-MIWAE | 15 | 0.6093 | 0.6279 | -3.0% | -0.0187 | [-0.0344, -0.0030] better | [-0.0353, -0.0021] better |
| segment | `bar` (hgb, hgb, lgbm) | 15 | 0.7390 | 0.7602 | -2.8% | -0.0212 | [-0.0366, -0.0059] better | [-0.0374, -0.0050] better |
| segment | TabPFN v2 | 15 | 0.7390 | 0.7269 | +1.7% | +0.0121 | [+0.0009, +0.0233] worse | [+0.0003, +0.0239] worse |
| segment | missForest | 15 | 0.7390 | 0.7656 | -3.5% | -0.0266 | [-0.0577, +0.0044] none | [-0.0594, +0.0061] none |
| segment | `strong_live` (missforest, missforest, missforest) | 15 | 0.7390 | 0.7656 | -3.5% | -0.0266 | [-0.0577, +0.0044] none | [-0.0594, +0.0061] none |
| segment | MaCoDE | 15 | 0.7390 | 0.7920 | -6.7% | -0.0530 | [-0.0764, -0.0296] better | [-0.0776, -0.0283] better |
| segment | ReMasker | 15 | 0.7390 | 0.7466 | -1.0% | -0.0076 | [-0.0225, +0.0073] none | [-0.0233, +0.0082] none |
| segment | HyperImpute (transductive) | 15 | 0.7390 | 0.7430 | -0.5% | -0.0040 | [-0.0526, +0.0445] none | [-0.0553, +0.0472] none |
| segment | GAIN (inductive) | 15 | 0.7390 | 0.9695 | -23.8% | -0.2305 | [-0.2967, -0.1643] better | [-0.3004, -0.1606] better |
| segment | not-MIWAE | 15 | 0.7390 | 0.7656 | -3.5% | -0.0266 | [-0.0361, -0.0171] better | [-0.0366, -0.0166] better |
| steel-plates-fault | `bar` (lgbm, hgb, lgbm) | 15 | 0.6946 | 0.7241 | -4.1% | -0.0294 | [-0.0492, -0.0097] better | [-0.0503, -0.0086] better |
| steel-plates-fault | TabPFN v2 | 15 | 0.6946 | 0.6935 | +0.2% | +0.0011 | [-0.0139, +0.0161] none | [-0.0148, +0.0169] none |
| steel-plates-fault | missForest | 15 | 0.6946 | 0.7262 | -4.3% | -0.0316 | [-0.0577, -0.0054] better | [-0.0592, -0.0040] better |
| steel-plates-fault | `strong_live` (missforest, missforest, missforest) | 15 | 0.6946 | 0.7262 | -4.3% | -0.0316 | [-0.0577, -0.0054] better | [-0.0592, -0.0040] better |
| steel-plates-fault | MaCoDE | 15 | 0.6946 | 0.8102 | -14.3% | -0.1156 | [-0.1711, -0.0601] better | [-0.1741, -0.0571] better |
| steel-plates-fault | ReMasker | 15 | 0.6946 | 0.7652 | -9.2% | -0.0705 | [-0.1073, -0.0338] better | [-0.1093, -0.0318] better |
| steel-plates-fault | HyperImpute (transductive) | 15 | 0.6946 | 0.7377 | -5.8% | -0.0431 | [-0.0924, +0.0062] none | [-0.0951, +0.0089] none |
| steel-plates-fault | GAIN (inductive) | 15 | 0.6946 | 0.9986 | -30.4% | -0.3040 | [-0.4802, -0.1278] better | [-0.4899, -0.1181] better |
| steel-plates-fault | not-MIWAE | 15 | 0.6946 | 0.7756 | -10.4% | -0.0809 | [-0.1223, -0.0395] better | [-0.1246, -0.0373] better |
| wdbc | `bar` (lgbm, hgb, hgb) | 15 | 0.7088 | 0.7680 | -7.7% | -0.0593 | [-0.0801, -0.0385] better | [-0.0812, -0.0373] better |
| wdbc | TabPFN v2 | 15 | 0.7088 | 0.7072 | +0.2% | +0.0016 | [-0.0185, +0.0216] none | [-0.0196, +0.0227] none |
| wdbc | missForest | 15 | 0.7088 | 0.6920 | +2.4% | +0.0168 | [-0.0059, +0.0394] none | [-0.0071, +0.0407] none |
| wdbc | `strong_live` (missforest, missforest, missforest) | 15 | 0.7088 | 0.6920 | +2.4% | +0.0168 | [-0.0059, +0.0394] none | [-0.0071, +0.0407] none |
| wdbc | MaCoDE | 15 | 0.7088 | 0.9463 | -25.1% | -0.2375 | [-0.2606, -0.2145] better | [-0.2618, -0.2132] better |
| wdbc | ReMasker | 15 | 0.7088 | 0.8251 | -14.1% | -0.1164 | [-0.1632, -0.0695] better | [-0.1658, -0.0669] better |
| wdbc | HyperImpute (transductive) | 15 | 0.7088 | 0.6362 | +11.4% | +0.0726 | [+0.0370, +0.1081] worse | [+0.0351, +0.1101] worse |
| wdbc | GAIN (inductive) | 15 | 0.7088 | 1.0222 | -30.7% | -0.3134 | [-0.3536, -0.2732] better | [-0.3558, -0.2710] better |
| wdbc | not-MIWAE | 15 | 0.7088 | 0.7395 | -4.2% | -0.0307 | [-0.0518, -0.0097] better | [-0.0529, -0.0086] better |
| texture | `bar` (lgbm, lgbm, lgbm) | 15 | 0.2222 | 0.3758 | -40.9% | -0.1536 | [-0.1763, -0.1309] better | [-0.1776, -0.1296] better |
| texture | TabPFN v2 | 15 | 0.2222 | 0.3062 | -27.5% | -0.0841 | [-0.1064, -0.0617] better | [-0.1077, -0.0605] better |
| texture | missForest | 15 | 0.2222 | 0.4345 | -48.9% | -0.2124 | [-0.2310, -0.1937] better | [-0.2320, -0.1927] better |
| texture | `strong_live` (softimpute, softimpute, softimpute) | 15 | 0.2222 | 0.3210 | -30.8% | -0.0989 | [-0.1097, -0.0881] better | [-0.1103, -0.0875] better |
| texture | MaCoDE | 15 | 0.2222 | 0.3608 | -38.4% | -0.1387 | [-0.1527, -0.1246] better | [-0.1534, -0.1239] better |
| texture | ReMasker | 15 | 0.2222 | 0.2227 | -0.2% | -0.0005 | [-0.0085, +0.0074] none | [-0.0089, +0.0078] none |
| texture | HyperImpute (transductive) | 15 | 0.2222 | 0.3049 | -27.1% | -0.0828 | [-0.1004, -0.0652] better | [-0.1013, -0.0642] better |
| texture | GAIN (inductive) | 15 | 0.2222 | 0.8927 | -75.1% | -0.6705 | [-0.7690, -0.5721] better | [-0.7744, -0.5667] better |
| texture | not-MIWAE | 15 | 0.2222 | 0.2599 | -14.5% | -0.0377 | [-0.0589, -0.0166] better | [-0.0601, -0.0154] better |
| diabetes | `bar` (mean_mode, mean_mode, mean_mode) | 15 | 0.9857 | 1.0000 | -1.4% | -0.0143 | [-0.0435, +0.0150] none | [-0.0451, +0.0166] none |
| diabetes | TabPFN v2 | 15 | 0.9857 | 0.9932 | -0.8% | -0.0075 | [-0.0309, +0.0160] none | [-0.0322, +0.0173] none |
| diabetes | missForest | 15 | 0.9857 | 1.0370 | -4.9% | -0.0512 | [-0.0896, -0.0128] better | [-0.0917, -0.0107] better |
| diabetes | `strong_live` (condexp, condexp, condexp) | 15 | 0.9857 | 0.9770 | +0.9% | +0.0087 | [-0.0136, +0.0311] none | [-0.0148, +0.0323] none |
| diabetes | MaCoDE | 15 | 0.9857 | 1.1067 | -10.9% | -0.1210 | [-0.1602, -0.0817] better | [-0.1623, -0.0796] better |
| diabetes | ReMasker | 15 | 0.9857 | 1.0689 | -7.8% | -0.0831 | [-0.1206, -0.0456] better | [-0.1227, -0.0436] better |
| diabetes | HyperImpute (transductive) | 15 | 0.9857 | 1.0121 | -2.6% | -0.0264 | [-0.0481, -0.0047] better | [-0.0493, -0.0035] better |
| diabetes | GAIN (inductive) | 15 | 0.9857 | 1.0250 | -3.8% | -0.0393 | [-0.0732, -0.0054] better | [-0.0750, -0.0035] better |
| diabetes | not-MIWAE | 15 | 0.9857 | 0.9705 | +1.6% | +0.0152 | [-0.0118, +0.0422] none | [-0.0132, +0.0437] none |

### `censor_60nan`

| table | opponent (a tier's member per seed) | fold pairs | B2 | opponent | gap | B2 − opponent | NB 1/4, 95% | NB 2/7, 95% |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | `bar` (mean_mode, mean_mode, mean_mode) | 15 | 1.0001 | 1.0000 | +0.0% | +0.0001 | [-0.0070, +0.0073] none | [-0.0074, +0.0077] none |
| climate-model-simulation-crashes | TabPFN v2 | 15 | 1.0001 | 1.0005 | -0.0% | -0.0003 | [-0.0094, +0.0088] none | [-0.0099, +0.0093] none |
| climate-model-simulation-crashes | missForest | 15 | 1.0001 | 1.0052 | -0.5% | -0.0051 | [-0.0127, +0.0026] none | [-0.0132, +0.0030] none |
| climate-model-simulation-crashes | `strong_live` (ice, ice, ice) | 15 | 1.0001 | 1.0009 | -0.1% | -0.0007 | [-0.0079, +0.0065] none | [-0.0083, +0.0069] none |
| climate-model-simulation-crashes | MaCoDE | 15 | 1.0001 | 1.0086 | -0.8% | -0.0084 | [-0.0193, +0.0025] none | [-0.0199, +0.0031] none |
| climate-model-simulation-crashes | HyperImpute (transductive) | 15 | 1.0001 | 1.0061 | -0.6% | -0.0060 | [-0.0140, +0.0020] none | [-0.0144, +0.0024] none |
| climate-model-simulation-crashes | GAIN (inductive) | 15 | 1.0001 | 1.0028 | -0.3% | -0.0027 | [-0.0224, +0.0170] none | [-0.0234, +0.0181] none |
| climate-model-simulation-crashes | not-MIWAE | 15 | 1.0001 | 1.0208 | -2.0% | -0.0207 | [-0.0385, -0.0028] better | [-0.0395, -0.0018] better |
| wall-robot-navigation | `bar` (hgb, hgb, lgbm) | 15 | 0.9956 | 0.9942 | +0.1% | +0.0014 | [-0.0000, +0.0027] none | [-0.0001, +0.0028] none |
| wall-robot-navigation | TabPFN v2 | 15 | 0.9956 | 0.9931 | +0.3% | +0.0025 | [+0.0014, +0.0036] worse | [+0.0013, +0.0037] worse |
| wall-robot-navigation | missForest | 15 | 0.9956 | 0.9979 | -0.2% | -0.0023 | [-0.0044, -0.0001] better | [-0.0046, +0.0000] none |
| wall-robot-navigation | `strong_live` (missforest, softimpute, missforest) | 15 | 0.9956 | 0.9975 | -0.2% | -0.0019 | [-0.0037, -0.0001] better | [-0.0038, +0.0000] none |
| wall-robot-navigation | MaCoDE | 15 | 0.9956 | 0.9975 | -0.2% | -0.0019 | [-0.0039, +0.0000] none | [-0.0040, +0.0002] none |
| wall-robot-navigation | HyperImpute (transductive) | 15 | 0.9956 | 0.9952 | +0.0% | +0.0004 | [-0.0017, +0.0025] none | [-0.0018, +0.0026] none |
| wall-robot-navigation | GAIN (inductive) | 15 | 0.9956 | 0.9902 | +0.6% | +0.0055 | [+0.0012, +0.0097] worse | [+0.0010, +0.0099] worse |
| wall-robot-navigation | not-MIWAE | 15 | 0.9956 | 0.9378 | +6.2% | +0.0578 | [+0.0217, +0.0939] worse | [+0.0198, +0.0959] worse |
| mfeat-zernike | `bar` (hgb, hgb, hgb) | 15 | 0.9022 | 0.9009 | +0.1% | +0.0013 | [-0.0052, +0.0077] none | [-0.0055, +0.0080] none |
| mfeat-zernike | TabPFN v2 | 15 | 0.9022 | 0.8971 | +0.6% | +0.0051 | [+0.0002, +0.0100] worse | [-0.0001, +0.0103] none |
| mfeat-zernike | missForest | 15 | 0.9022 | 0.9567 | -5.7% | -0.0545 | [-0.0615, -0.0476] better | [-0.0618, -0.0473] better |
| mfeat-zernike | `strong_live` (missforest, missforest, missforest) | 15 | 0.9022 | 0.9567 | -5.7% | -0.0545 | [-0.0615, -0.0476] better | [-0.0618, -0.0473] better |
| mfeat-zernike | MaCoDE | 15 | 0.9022 | 0.9685 | -6.9% | -0.0664 | [-0.0742, -0.0585] better | [-0.0747, -0.0581] better |
| mfeat-zernike | HyperImpute (transductive) | 15 | 0.9022 | 0.9119 | -1.1% | -0.0097 | [-0.0272, +0.0077] none | [-0.0281, +0.0087] none |
| mfeat-zernike | GAIN (inductive) | 15 | 0.9022 | 1.1735 | -23.1% | -0.2714 | [-0.2902, -0.2526] better | [-0.2912, -0.2515] better |
| mfeat-zernike | not-MIWAE | 15 | 0.9022 | 0.6595 | +36.8% | +0.2427 | [+0.1592, +0.3261] worse | [+0.1547, +0.3307] worse |
| segment | `bar` (lgbm, hgb, hgb) | 15 | 0.9976 | 0.9959 | +0.2% | +0.0016 | [-0.0032, +0.0065] none | [-0.0035, +0.0068] none |
| segment | TabPFN v2 | 15 | 0.9976 | 0.9960 | +0.2% | +0.0015 | [-0.0027, +0.0057] none | [-0.0029, +0.0060] none |
| segment | missForest | 15 | 0.9976 | 0.9981 | -0.1% | -0.0005 | [-0.0015, +0.0005] none | [-0.0016, +0.0005] none |
| segment | `strong_live` (missforest, missforest, missforest) | 15 | 0.9976 | 0.9981 | -0.1% | -0.0005 | [-0.0015, +0.0005] none | [-0.0016, +0.0005] none |
| segment | MaCoDE | 15 | 0.9976 | 0.9982 | -0.1% | -0.0007 | [-0.0022, +0.0009] none | [-0.0023, +0.0010] none |
| segment | HyperImpute (transductive) | 15 | 0.9976 | 0.9967 | +0.1% | +0.0009 | [-0.0015, +0.0033] none | [-0.0017, +0.0035] none |
| segment | GAIN (inductive) | 15 | 0.9976 | 1.0020 | -0.4% | -0.0045 | [-0.0153, +0.0064] none | [-0.0159, +0.0070] none |
| segment | not-MIWAE | 15 | 0.9976 | 0.9887 | +0.9% | +0.0089 | [-0.0129, +0.0307] none | [-0.0141, +0.0319] none |
| steel-plates-fault | `bar` (hgb, hgb, lgbm) | 15 | 0.9958 | 0.9940 | +0.2% | +0.0017 | [+0.0004, +0.0031] worse | [+0.0003, +0.0032] worse |
| steel-plates-fault | TabPFN v2 | 15 | 0.9958 | 0.9948 | +0.1% | +0.0010 | [-0.0001, +0.0022] none | [-0.0002, +0.0023] none |
| steel-plates-fault | missForest | 15 | 0.9958 | 0.9997 | -0.4% | -0.0040 | [-0.0067, -0.0012] better | [-0.0068, -0.0011] better |
| steel-plates-fault | `strong_live` (missforest, missforest, missforest) | 15 | 0.9958 | 0.9997 | -0.4% | -0.0040 | [-0.0067, -0.0012] better | [-0.0068, -0.0011] better |
| steel-plates-fault | MaCoDE | 15 | 0.9958 | 0.9976 | -0.2% | -0.0018 | [-0.0032, -0.0005] better | [-0.0033, -0.0004] better |
| steel-plates-fault | HyperImpute (transductive) | 15 | 0.9958 | 0.9949 | +0.1% | +0.0008 | [-0.0015, +0.0032] none | [-0.0016, +0.0033] none |
| steel-plates-fault | GAIN (inductive) | 15 | 0.9958 | 1.0080 | -1.2% | -0.0122 | [-0.0193, -0.0052] better | [-0.0197, -0.0048] better |
| steel-plates-fault | not-MIWAE | 15 | 0.9958 | 0.9777 | +1.8% | +0.0180 | [+0.0092, +0.0269] worse | [+0.0087, +0.0274] worse |
| wdbc | `bar` (hgb, hgb, lgbm) | 15 | 0.9035 | 0.9071 | -0.4% | -0.0036 | [-0.0115, +0.0043] none | [-0.0120, +0.0047] none |
| wdbc | TabPFN v2 | 15 | 0.9035 | 0.9242 | -2.2% | -0.0207 | [-0.0280, -0.0135] better | [-0.0283, -0.0131] better |
| wdbc | missForest | 15 | 0.9035 | 0.9701 | -6.9% | -0.0667 | [-0.0898, -0.0435] better | [-0.0911, -0.0423] better |
| wdbc | `strong_live` (missforest, missforest, missforest) | 15 | 0.9035 | 0.9701 | -6.9% | -0.0667 | [-0.0898, -0.0435] better | [-0.0911, -0.0423] better |
| wdbc | MaCoDE | 15 | 0.9035 | 0.9888 | -8.6% | -0.0853 | [-0.1016, -0.0690] better | [-0.1025, -0.0681] better |
| wdbc | HyperImpute (transductive) | 15 | 0.9035 | 1.0198 | -11.4% | -0.1164 | [-0.1316, -0.1011] better | [-0.1325, -0.1003] better |
| wdbc | GAIN (inductive) | 15 | 0.9035 | 1.1328 | -20.2% | -0.2293 | [-0.2859, -0.1728] better | [-0.2890, -0.1697] better |
| wdbc | not-MIWAE | 15 | 0.9035 | 0.8370 | +7.9% | +0.0664 | [-0.0677, +0.2006] none | [-0.0751, +0.2080] none |
| texture | `bar` (hgb, hgb, hgb) | 15 | 0.8374 | 0.6877 | +21.8% | +0.1497 | [+0.1231, +0.1763] worse | [+0.1216, +0.1778] worse |
| texture | TabPFN v2 | 15 | 0.8374 | 0.7112 | +17.8% | +0.1263 | [+0.1012, +0.1513] worse | [+0.0999, +0.1527] worse |
| texture | missForest | 15 | 0.8374 | 0.8123 | +3.1% | +0.0251 | [-0.0235, +0.0737] none | [-0.0262, +0.0763] none |
| texture | `strong_live` (missforest, missforest, missforest) | 15 | 0.8374 | 0.8123 | +3.1% | +0.0251 | [-0.0235, +0.0737] none | [-0.0262, +0.0763] none |
| texture | MaCoDE | 15 | 0.8374 | 0.7877 | +6.3% | +0.0498 | [+0.0242, +0.0753] worse | [+0.0228, +0.0767] worse |
| texture | HyperImpute (transductive) | 15 | 0.8374 | 0.7784 | +7.6% | +0.0590 | [+0.0320, +0.0861] worse | [+0.0305, +0.0876] worse |
| texture | GAIN (inductive) | 15 | 0.8374 | 1.2956 | -35.4% | -0.4581 | [-0.6649, -0.2513] better | [-0.6762, -0.2400] better |
| texture | not-MIWAE | 15 | 0.8374 | 0.5710 | +46.7% | +0.2664 | [-0.2052, +0.7381] none | [-0.2310, +0.7639] none |
| diabetes | `bar` (lgbm, hgb, hgb) | 15 | 0.9931 | 0.9868 | +0.6% | +0.0063 | [-0.0044, +0.0169] none | [-0.0050, +0.0175] none |
| diabetes | TabPFN v2 | 15 | 0.9931 | 0.9852 | +0.8% | +0.0079 | [-0.0059, +0.0216] none | [-0.0066, +0.0224] none |
| diabetes | missForest | 15 | 0.9931 | 0.9939 | -0.1% | -0.0009 | [-0.0174, +0.0157] none | [-0.0183, +0.0166] none |
| diabetes | `strong_live` (missforest, missforest, missforest) | 15 | 0.9931 | 0.9939 | -0.1% | -0.0009 | [-0.0174, +0.0157] none | [-0.0183, +0.0166] none |
| diabetes | MaCoDE | 15 | 0.9931 | 0.9968 | -0.4% | -0.0037 | [-0.0171, +0.0097] none | [-0.0179, +0.0104] none |
| diabetes | HyperImpute (transductive) | 15 | 0.9931 | 1.0067 | -1.3% | -0.0136 | [-0.0282, +0.0010] none | [-0.0290, +0.0018] none |
| diabetes | GAIN (inductive) | 15 | 0.9931 | 1.0149 | -2.2% | -0.0219 | [-0.0454, +0.0017] none | [-0.0467, +0.0030] none |
| diabetes | not-MIWAE | 15 | 0.9931 | 0.9628 | +3.1% | +0.0303 | [+0.0085, +0.0521] worse | [+0.0073, +0.0533] worse |

## 4. Beside, no call: `dist_score`, `sw_score` and MAE on the exported fills

Raw Wilcoxon p, no Holm. MAE is in the fold's scaled units and is absent on a table without numerical columns.

### `dist_score`, probit_60nan

| B2 against | tables | median gap | Wilcoxon p | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|
| `bar` | 8 | -7.4% | 0.547 | 4 / 2 / 2 | 4 / 2 / 2 |
| TabPFN v2 | 8 | -5.1% | 0.0156 | 3 / 5 / 0 | 3 / 5 / 0 |
| missForest | 8 | -13.9% | 0.312 | 5 / 2 / 1 | 5 / 2 / 1 |
| `strong_live` | 8 | +0.1% | 0.945 | 4 / 0 / 4 | 4 / 0 / 4 |
| MaCoDE | 8 | -14.2% | 0.312 | 5 / 1 / 2 | 5 / 1 / 2 |
| ReMasker | 8 | -12.6% | 0.25 | 4 / 3 / 1 | 4 / 4 / 0 |
| HyperImpute (transductive) | 8 | +14.4% | 0.383 | 1 / 3 / 4 | 1 / 3 / 4 |
| GAIN (inductive) | 8 | -61.4% | 0.0156 | 6 / 2 / 0 | 6 / 2 / 0 |
| not-MIWAE | 8 | -3.4% | 0.461 | 4 / 2 / 2 | 4 / 2 / 2 |

Means; after each opponent, B2's verdict at 1/4 / at 2/7.

| table | B2 | `bar` | TabPFN v2 | missForest | `strong_live` | MaCoDE | ReMasker | HyperImpute (transductive) | GAIN (inductive) | not-MIWAE |
|---|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.9075 | 0.6729 worse / worse | 0.9228 none / none | 0.7140 worse / worse | 0.6333 worse / worse | 0.6846 worse / worse | 0.8770 none / none | 0.7471 worse / worse | 0.8870 none / none | 0.8206 none / none |
| wall-robot-navigation | 0.3541 | 0.4495 better / better | 0.4318 better / better | 0.4084 better / better | 0.4084 better / better | 0.2807 worse / worse | 0.3290 worse / none | 0.2693 worse / worse | 0.9084 better / better | 0.5336 better / better |
| mfeat-zernike | 0.3135 | 0.3504 better / better | 0.3314 better / better | 0.4112 better / better | 0.2763 worse / worse | 0.5234 better / better | 0.4344 better / better | 0.2788 none / none | 0.9711 better / better | 0.2615 worse / worse |
| segment | 0.2936 | 0.3156 none / none | 0.2915 none / none | 0.3658 better / better | 0.3658 better / better | 0.3227 better / better | 0.3008 none / none | 0.3078 none / none | 0.7701 better / better | 0.3328 better / better |
| steel-plates-fault | 0.2947 | 0.3183 better / better | 0.3095 none / none | 0.3449 better / better | 0.3449 better / better | 0.3656 better / better | 0.3818 better / better | 0.3395 none / none | 0.8420 better / better | 0.3967 better / better |
| wdbc | 0.3890 | 0.4201 none / none | 0.3959 none / none | 0.3742 none / none | 0.3209 worse / worse | 0.6002 better / better | 0.5765 better / better | 0.3145 worse / worse | 0.8429 better / better | 0.3459 worse / worse |
| texture | 0.0593 | 0.0871 better / better | 0.0800 better / better | 0.2025 better / better | 0.0869 better / better | 0.1057 better / better | 0.0798 better / better | 0.0799 better / better | 0.7983 better / better | 0.0744 better / better |
| diabetes | 0.7612 | 0.6347 worse / worse | 0.8439 none / none | 0.7176 none / none | 0.6665 worse / worse | 0.7364 none / none | 0.6703 none / none | 0.6537 worse / worse | 0.8392 none / none | 0.7251 none / none |

### `dist_score`, censor_60nan

| B2 against | tables | median gap | Wilcoxon p | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|
| `bar` | 8 | +0.2% | 0.25 | 0 / 6 / 2 | 0 / 6 / 2 |
| TabPFN v2 | 8 | +0.7% | 0.547 | 2 / 3 / 3 | 2 / 3 / 3 |
| missForest | 8 | -3.1% | 0.0391 | 6 / 2 / 0 | 6 / 2 / 0 |
| `strong_live` | 8 | -3.1% | 0.0547 | 6 / 2 / 0 | 6 / 2 / 0 |
| MaCoDE | 8 | -2.1% | 0.0781 | 5 / 3 / 0 | 5 / 3 / 0 |
| HyperImpute (transductive) | 8 | -0.2% | 0.945 | 2 / 4 / 2 | 2 / 4 / 2 |
| GAIN (inductive) | 8 | -10.5% | 0.0391 | 5 / 3 / 0 | 5 / 3 / 0 |
| not-MIWAE | 8 | +21.2% | 0.0156 | 0 / 1 / 7 | 0 / 1 / 7 |

Means; after each opponent, B2's verdict at 1/4 / at 2/7.

| table | B2 | `bar` | TabPFN v2 | missForest | `strong_live` | MaCoDE | HyperImpute (transductive) | GAIN (inductive) | not-MIWAE |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.9994 | 0.9996 none / none | 1.0003 none / none | 0.9983 none / none | 0.9981 none / none | 1.0012 none / none | 1.0013 none / none | 0.9983 none / none | 1.0165 none / none |
| wall-robot-navigation | 0.9857 | 0.9881 none / none | 0.9892 better / better | 1.0082 better / better | 0.9917 better / better | 1.0024 better / better | 0.9912 better / better | 0.9792 none / none | 0.8213 worse / worse |
| mfeat-zernike | 0.8315 | 0.8290 none / none | 0.8159 worse / worse | 0.9157 better / better | 0.9157 better / better | 0.9404 better / better | 0.8086 worse / worse | 1.1879 better / better | 0.4269 worse / worse |
| segment | 0.9251 | 0.8991 worse / worse | 0.8947 worse / worse | 0.9584 better / better | 0.9584 better / better | 0.9512 better / better | 0.9162 none / none | 1.0261 better / better | 0.7557 worse / worse |
| steel-plates-fault | 0.9511 | 0.9503 none / none | 0.9542 none / none | 0.9775 better / better | 0.9770 better / better | 0.9756 better / better | 0.9529 none / none | 1.0696 better / better | 0.8855 worse / worse |
| wdbc | 0.8095 | 0.8136 none / none | 0.8502 better / better | 0.9410 better / better | 0.9410 better / better | 0.9621 better / better | 0.9766 better / better | 1.1604 better / better | 0.5585 worse / worse |
| texture | 0.7081 | 0.6077 worse / worse | 0.6303 worse / worse | 0.7610 better / better | 0.7610 better / better | 0.7048 none / none | 0.6749 worse / worse | 1.1139 better / better | 0.2826 worse / worse |
| diabetes | 0.9797 | 0.9622 none / none | 0.9647 none / none | 0.9737 none / none | 0.9737 none / none | 0.9764 none / none | 0.9962 none / none | 1.0101 none / none | 0.8953 worse / worse |

### `sw_score`, probit_60nan

| B2 against | tables | median gap | Wilcoxon p | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|
| `bar` | 8 | -5.2% | 0.383 | 4 / 2 / 2 | 4 / 2 / 2 |
| TabPFN v2 | 8 | -8.6% | 0.0547 | 6 / 1 / 1 | 6 / 1 / 1 |
| missForest | 8 | -15.9% | 0.0781 | 5 / 2 / 1 | 5 / 2 / 1 |
| `strong_live` | 8 | -3.1% | 0.742 | 4 / 0 / 4 | 4 / 1 / 3 |
| MaCoDE | 8 | -18.3% | 0.148 | 5 / 1 / 2 | 5 / 1 / 2 |
| ReMasker | 8 | -12.9% | 0.0781 | 4 / 4 / 0 | 4 / 4 / 0 |
| HyperImpute (transductive) | 8 | +6.3% | 0.844 | 1 / 3 / 4 | 1 / 4 / 3 |
| GAIN (inductive) | 8 | -54.8% | 0.00781 | 7 / 1 / 0 | 7 / 1 / 0 |
| not-MIWAE | 8 | -14.1% | 0.148 | 4 / 2 / 2 | 4 / 2 / 2 |

Means; after each opponent, B2's verdict at 1/4 / at 2/7.

| table | B2 | `bar` | TabPFN v2 | missForest | `strong_live` | MaCoDE | ReMasker | HyperImpute (transductive) | GAIN (inductive) | not-MIWAE |
|---|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.9797 | 0.8534 worse / worse | 0.9354 worse / worse | 0.8976 worse / worse | 0.8239 worse / worse | 0.8484 worse / worse | 1.0482 none / none | 0.9218 worse / worse | 1.0451 none / none | 1.0272 none / none |
| wall-robot-navigation | 0.4542 | 0.6150 better / better | 0.5958 better / better | 0.5684 better / better | 0.5684 better / better | 0.3957 worse / worse | 0.4373 none / none | 0.3895 worse / worse | 0.9997 better / better | 0.7522 better / better |
| mfeat-zernike | 0.4361 | 0.5027 better / better | 0.4573 better / better | 0.5363 better / better | 0.3767 worse / worse | 0.6866 better / better | 0.5719 better / better | 0.3917 worse / none | 1.0904 better / better | 0.3785 worse / worse |
| segment | 0.3979 | 0.4179 none / none | 0.4410 better / better | 0.5042 better / better | 0.5042 better / better | 0.4704 better / better | 0.4196 none / none | 0.4364 none / none | 0.8841 better / better | 0.5204 better / better |
| steel-plates-fault | 0.4107 | 0.4355 better / better | 0.4469 better / better | 0.4733 better / better | 0.4733 better / better | 0.5210 better / better | 0.5082 better / better | 0.4648 none / none | 0.9946 better / better | 0.6192 better / better |
| wdbc | 0.5758 | 0.5968 none / none | 0.5573 none / none | 0.5686 none / none | 0.4560 worse / worse | 0.7914 better / better | 0.7914 better / better | 0.4847 worse / worse | 1.0188 better / better | 0.5144 worse / worse |
| texture | 0.0883 | 0.1515 better / better | 0.1349 better / better | 0.2609 better / better | 0.1354 better / better | 0.1569 better / better | 0.1170 better / better | 0.1266 better / better | 0.9372 better / better | 0.1194 better / better |
| diabetes | 0.8859 | 0.7681 worse / worse | 0.9749 better / better | 0.8871 none / none | 0.8273 worse / none | 0.8613 none / none | 0.7947 none / none | 0.8337 none / none | 0.9786 better / better | 0.8943 none / none |

### `sw_score`, censor_60nan

| B2 against | tables | median gap | Wilcoxon p | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|
| `bar` | 8 | +0.7% | 0.109 | 0 / 4 / 4 | 0 / 4 / 4 |
| TabPFN v2 | 8 | +0.1% | 0.641 | 2 / 4 / 2 | 2 / 4 / 2 |
| missForest | 8 | -1.1% | 0.25 | 5 / 2 / 1 | 5 / 2 / 1 |
| `strong_live` | 8 | -0.7% | 0.312 | 3 / 4 / 1 | 3 / 4 / 1 |
| MaCoDE | 8 | -0.6% | 0.742 | 5 / 1 / 2 | 5 / 1 / 2 |
| HyperImpute (transductive) | 8 | +1.1% | 0.195 | 1 / 1 / 6 | 1 / 1 / 6 |
| GAIN (inductive) | 8 | -2.9% | 0.0156 | 6 / 2 / 0 | 6 / 2 / 0 |
| not-MIWAE | 8 | +12.8% | 0.00781 | 0 / 2 / 6 | 0 / 2 / 6 |

Means; after each opponent, B2's verdict at 1/4 / at 2/7.

| table | B2 | `bar` | TabPFN v2 | missForest | `strong_live` | MaCoDE | HyperImpute (transductive) | GAIN (inductive) | not-MIWAE |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.9987 | 0.9816 worse / worse | 0.9999 none / none | 0.9800 worse / worse | 0.9677 worse / worse | 0.9784 worse / worse | 0.9870 worse / worse | 0.9899 none / none | 0.9924 none / none |
| wall-robot-navigation | 0.9561 | 0.9566 none / none | 0.9606 better / better | 0.9674 better / better | 0.9596 none / none | 0.9617 better / better | 0.9512 worse / worse | 0.9772 better / better | 0.8350 worse / worse |
| mfeat-zernike | 0.8875 | 0.8867 none / none | 0.8848 none / none | 0.9313 better / better | 0.9138 better / better | 0.9431 better / better | 0.8665 worse / worse | 1.0714 better / better | 0.5381 worse / worse |
| segment | 0.9695 | 0.9576 worse / worse | 0.9602 worse / worse | 0.9797 better / better | 0.9797 better / better | 0.9754 better / better | 0.9552 worse / worse | 1.0053 better / better | 0.8731 worse / worse |
| steel-plates-fault | 0.9816 | 0.9814 none / none | 0.9829 none / none | 0.9875 better / better | 0.9843 none / none | 0.9902 better / better | 0.9753 worse / worse | 0.9995 better / better | 0.9456 worse / worse |
| wdbc | 0.8690 | 0.8733 none / none | 0.9052 better / better | 0.9419 better / better | 0.9290 better / better | 0.9597 better / better | 0.9559 better / better | 1.0524 better / better | 0.6599 worse / worse |
| texture | 0.7816 | 0.6850 worse / worse | 0.7076 worse / worse | 0.8120 none / none | 0.8120 none / none | 0.7728 none / none | 0.7448 worse / worse | 1.1135 better / better | 0.4155 none / none |
| diabetes | 0.9840 | 0.9567 worse / worse | 0.9772 none / none | 0.9706 none / none | 0.9706 none / none | 0.9640 worse / worse | 0.9749 none / none | 1.0024 none / none | 0.9393 worse / worse |

### `mae_num_z`, probit_60nan

| B2 against | tables | median gap | Wilcoxon p | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|
| `bar` | 8 | -11.5% | 0.0156 | 6 / 2 / 0 | 6 / 2 / 0 |
| TabPFN v2 | 8 | +4.6% | 0.148 | 1 / 2 / 5 | 1 / 2 / 5 |
| missForest | 8 | -5.3% | 0.0781 | 5 / 2 / 1 | 5 / 2 / 1 |
| `strong_live` | 8 | -3.6% | 0.109 | 4 / 3 / 1 | 4 / 3 / 1 |
| MaCoDE | 8 | -17.4% | 0.0234 | 7 / 0 / 1 | 7 / 0 / 1 |
| ReMasker | 8 | -8.5% | 0.0156 | 6 / 2 / 0 | 6 / 2 / 0 |
| HyperImpute (transductive) | 8 | -6.4% | 0.547 | 3 / 3 / 2 | 3 / 3 / 2 |
| GAIN (inductive) | 8 | -44.1% | 0.00781 | 7 / 1 / 0 | 7 / 1 / 0 |
| not-MIWAE | 8 | -7.9% | 0.0547 | 6 / 0 / 2 | 6 / 0 / 2 |

Means; after each opponent, B2's verdict at 1/4 / at 2/7.

| table | B2 | `bar` | TabPFN v2 | missForest | `strong_live` | MaCoDE | ReMasker | HyperImpute (transductive) | GAIN (inductive) | not-MIWAE |
|---|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.9869 | 0.9774 none / none | 0.9491 worse / worse | 1.0486 better / better | 1.0033 none / none | 1.0660 better / better | 1.0948 better / better | 1.0245 better / better | 1.0601 better / better | 1.1174 better / better |
| wall-robot-navigation | 0.6016 | 0.7238 better / better | 0.6056 none / none | 0.6542 better / better | 0.6542 better / better | 0.5481 worse / worse | 0.5864 none / none | 0.6703 better / better | 1.0143 better / better | 0.6918 better / better |
| mfeat-zernike | 0.5441 | 0.6071 better / better | 0.5085 worse / worse | 0.5647 better / better | 0.5647 better / better | 0.8882 better / better | 0.6451 better / better | 0.4936 worse / worse | 1.0362 better / better | 0.5755 better / better |
| segment | 0.3870 | 0.4606 better / better | 0.3300 worse / worse | 0.4239 better / better | 0.4239 better / better | 0.4461 better / better | 0.3995 none / none | 0.4297 none / none | 0.7458 better / better | 0.3618 worse / worse |
| steel-plates-fault | 0.4536 | 0.5121 better / better | 0.4075 worse / worse | 0.4699 none / none | 0.4699 none / none | 0.5779 better / better | 0.5378 better / better | 0.4995 none / none | 0.8906 better / better | 0.4974 better / better |
| wdbc | 0.6223 | 0.7043 better / better | 0.5918 worse / worse | 0.5828 worse / worse | 0.5828 worse / worse | 0.9246 better / better | 0.7724 better / better | 0.5315 worse / worse | 1.0059 better / better | 0.6758 better / better |
| texture | 0.1598 | 0.2422 better / better | 0.1798 better / better | 0.2541 better / better | 0.2329 better / better | 0.2462 better / better | 0.1660 better / better | 0.1794 better / better | 0.7911 better / better | 0.1735 better / better |
| diabetes | 0.8941 | 0.9203 none / none | 0.8840 none / none | 0.9376 none / none | 0.8834 none / none | 1.0013 better / better | 0.9622 better / better | 0.9107 none / none | 0.9314 none / none | 0.8568 worse / worse |

### `mae_num_z`, censor_60nan

| B2 against | tables | median gap | Wilcoxon p | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|
| `bar` | 8 | +0.2% | 0.25 | 0 / 6 / 2 | 0 / 6 / 2 |
| TabPFN v2 | 8 | +0.7% | 0.547 | 2 / 3 / 3 | 2 / 3 / 3 |
| missForest | 8 | -3.0% | 0.0391 | 6 / 2 / 0 | 6 / 2 / 0 |
| `strong_live` | 8 | -3.0% | 0.0547 | 6 / 2 / 0 | 6 / 2 / 0 |
| MaCoDE | 8 | -2.1% | 0.0781 | 5 / 3 / 0 | 5 / 3 / 0 |
| HyperImpute (transductive) | 8 | -0.2% | 0.945 | 2 / 4 / 2 | 2 / 4 / 2 |
| GAIN (inductive) | 8 | -10.2% | 0.0391 | 5 / 3 / 0 | 5 / 3 / 0 |
| not-MIWAE | 8 | +18.0% | 0.0156 | 0 / 1 / 7 | 0 / 1 / 7 |

Means; after each opponent, B2's verdict at 1/4 / at 2/7.

| table | B2 | `bar` | TabPFN v2 | missForest | `strong_live` | MaCoDE | HyperImpute (transductive) | GAIN (inductive) | not-MIWAE |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 4.3020 | 4.3022 none / none | 4.3055 none / none | 4.2963 none / none | 4.2955 none / none | 4.3095 none / none | 4.3096 none / none | 4.2966 none / none | 4.3734 none / none |
| wall-robot-navigation | 5.6825 | 5.6959 none / none | 5.7011 better / better | 5.8107 better / better | 5.7158 better / better | 5.7774 better / better | 5.7128 better / better | 5.6432 none / none | 4.8501 worse / worse |
| mfeat-zernike | 3.1104 | 3.1008 none / none | 3.0519 worse / worse | 3.4250 better / better | 3.4250 better / better | 3.5173 better / better | 3.0251 worse / worse | 4.4429 better / better | 1.8115 worse / worse |
| segment | 7.6594 | 7.4571 worse / worse | 7.4200 worse / worse | 7.9285 better / better | 7.9285 better / better | 7.8654 better / better | 7.5965 none / none | 8.4542 better / better | 6.4440 worse / worse |
| steel-plates-fault | 12.1120 | 12.1010 none / none | 12.1492 none / none | 12.4438 better / better | 12.4365 better / better | 12.4211 better / better | 12.1327 none / none | 13.6105 better / better | 11.3264 worse / worse |
| wdbc | 2.9838 | 2.9990 none / none | 3.1329 better / better | 3.4680 better / better | 3.4680 better / better | 3.5448 better / better | 3.5992 better / better | 4.2706 better / better | 2.2674 worse / worse |
| texture | 2.0115 | 1.7262 worse / worse | 1.7903 worse / worse | 2.1621 better / better | 2.1621 better / better | 2.0020 none / none | 1.9170 worse / worse | 3.1656 better / better | 1.0317 worse / worse |
| diabetes | 3.6457 | 3.5816 none / none | 3.5894 none / none | 3.6231 none / none | 3.6231 none / none | 3.6329 none / none | 3.7065 none / none | 3.7601 none / none | 3.3326 worse / worse |

## 5. Descriptive, no call: B2 against LOD on `censor_60nan`

LOD fills each gap with the column's lowest (left cut) or highest (right cut) observed value of the training fold. It is told the side of the cut, so it is in no tier, no Holm family and no call; its signed bias is in section 2. B2 − LOD below 0: B2 is ahead.

### `impute_score`, B2 against LOD

| table | opponent (a tier's member per seed) | fold pairs | B2 | opponent | gap | B2 − opponent | NB 1/4, 95% | NB 2/7, 95% |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | LOD (told the side) | 15 | 1.0001 | 0.6529 | +53.2% | +0.3472 | [+0.3400, +0.3545] worse | [+0.3396, +0.3549] worse |
| wall-robot-navigation | LOD (told the side) | 15 | 0.9956 | 0.9053 | +10.0% | +0.0903 | [+0.0856, +0.0950] worse | [+0.0854, +0.0953] worse |
| mfeat-zernike | LOD (told the side) | 15 | 0.9022 | 0.7508 | +20.2% | +0.1513 | [+0.1462, +0.1565] worse | [+0.1459, +0.1568] worse |
| segment | LOD (told the side) | 15 | 0.9976 | 0.9927 | +0.5% | +0.0048 | [-0.0070, +0.0167] none | [-0.0076, +0.0173] none |
| steel-plates-fault | LOD (told the side) | 15 | 0.9958 | 0.9903 | +0.6% | +0.0055 | [+0.0027, +0.0082] worse | [+0.0026, +0.0084] worse |
| wdbc | LOD (told the side) | 15 | 0.9035 | 0.8269 | +9.3% | +0.0766 | [+0.0649, +0.0883] worse | [+0.0643, +0.0889] worse |
| texture | LOD (told the side) | 15 | 0.8374 | 0.6458 | +29.7% | +0.1917 | [+0.1660, +0.2174] worse | [+0.1645, +0.2188] worse |
| diabetes | LOD (told the side) | 15 | 0.9931 | 0.8135 | +22.1% | +0.1795 | [+0.1715, +0.1876] worse | [+0.1710, +0.1881] worse |

Tables better / none / worse for B2: 0 / 1 / 7 at NB 1/4, 0 / 1 / 7 at NB 2/7.

### `dist_score`, B2 against LOD

| table | opponent (a tier's member per seed) | fold pairs | B2 | opponent | gap | B2 − opponent | NB 1/4, 95% | NB 2/7, 95% |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | LOD (told the side) | 15 | 0.9994 | 0.5953 | +67.9% | +0.4041 | [+0.3966, +0.4117] worse | [+0.3961, +0.4121] worse |
| wall-robot-navigation | LOD (told the side) | 15 | 0.9857 | 0.7323 | +34.6% | +0.2535 | [+0.2489, +0.2580] worse | [+0.2487, +0.2582] worse |
| mfeat-zernike | LOD (told the side) | 15 | 0.8315 | 0.6165 | +34.9% | +0.2150 | [+0.2077, +0.2222] worse | [+0.2073, +0.2226] worse |
| segment | LOD (told the side) | 15 | 0.9251 | 0.8217 | +12.6% | +0.1034 | [+0.0737, +0.1330] worse | [+0.0721, +0.1346] worse |
| steel-plates-fault | LOD (told the side) | 15 | 0.9511 | 0.8802 | +8.0% | +0.0708 | [+0.0641, +0.0776] worse | [+0.0637, +0.0780] worse |
| wdbc | LOD (told the side) | 15 | 0.8095 | 0.6490 | +24.7% | +0.1605 | [+0.1494, +0.1716] worse | [+0.1488, +0.1722] worse |
| texture | LOD (told the side) | 15 | 0.7081 | 0.5394 | +31.3% | +0.1687 | [+0.1506, +0.1868] worse | [+0.1496, +0.1878] worse |
| diabetes | LOD (told the side) | 15 | 0.9797 | 0.6673 | +46.8% | +0.3125 | [+0.2935, +0.3314] worse | [+0.2925, +0.3324] worse |

Tables better / none / worse for B2: 0 / 0 / 8 at NB 1/4, 0 / 0 / 8 at NB 2/7.

### `sw_score`, B2 against LOD

| table | opponent (a tier's member per seed) | fold pairs | B2 | opponent | gap | B2 − opponent | NB 1/4, 95% | NB 2/7, 95% |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | LOD (told the side) | 15 | 0.9987 | 0.6578 | +51.8% | +0.3408 | [+0.3349, +0.3468] worse | [+0.3346, +0.3471] worse |
| wall-robot-navigation | LOD (told the side) | 15 | 0.9561 | 0.8577 | +11.5% | +0.0984 | [+0.0944, +0.1024] worse | [+0.0941, +0.1026] worse |
| mfeat-zernike | LOD (told the side) | 15 | 0.8875 | 0.7237 | +22.6% | +0.1639 | [+0.1561, +0.1716] worse | [+0.1556, +0.1721] worse |
| segment | LOD (told the side) | 15 | 0.9695 | 0.9251 | +4.8% | +0.0444 | [+0.0219, +0.0669] worse | [+0.0207, +0.0681] worse |
| steel-plates-fault | LOD (told the side) | 15 | 0.9816 | 0.9549 | +2.8% | +0.0268 | [+0.0229, +0.0306] worse | [+0.0227, +0.0308] worse |
| wdbc | LOD (told the side) | 15 | 0.8690 | 0.7561 | +14.9% | +0.1130 | [+0.1012, +0.1247] worse | [+0.1006, +0.1253] worse |
| texture | LOD (told the side) | 15 | 0.7816 | 0.6343 | +23.2% | +0.1473 | [+0.1332, +0.1615] worse | [+0.1324, +0.1623] worse |
| diabetes | LOD (told the side) | 15 | 0.9840 | 0.7619 | +29.2% | +0.2221 | [+0.2076, +0.2367] worse | [+0.2068, +0.2375] worse |

Tables better / none / worse for B2: 0 / 0 / 8 at NB 1/4, 0 / 0 / 8 at NB 2/7.

### `mae_num_z`, B2 against LOD

| table | opponent (a tier's member per seed) | fold pairs | B2 | opponent | gap | B2 − opponent | NB 1/4, 95% | NB 2/7, 95% |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | LOD (told the side) | 15 | 4.3020 | 2.5624 | +67.9% | +1.7396 | [+1.7063, +1.7729] worse | [+1.7044, +1.7748] worse |
| wall-robot-navigation | LOD (told the side) | 15 | 5.6825 | 4.2208 | +34.6% | +1.4618 | [+1.4423, +1.4812] worse | [+1.4412, +1.4823] worse |
| mfeat-zernike | LOD (told the side) | 15 | 3.1104 | 2.3061 | +34.9% | +0.8043 | [+0.7761, +0.8325] worse | [+0.7745, +0.8341] worse |
| segment | LOD (told the side) | 15 | 7.6594 | 6.8441 | +11.9% | +0.8154 | [+0.7754, +0.8554] worse | [+0.7732, +0.8576] worse |
| steel-plates-fault | LOD (told the side) | 15 | 12.1120 | 11.2139 | +8.0% | +0.8981 | [+0.8532, +0.9430] worse | [+0.8507, +0.9454] worse |
| wdbc | LOD (told the side) | 15 | 2.9838 | 2.3925 | +24.7% | +0.5913 | [+0.5525, +0.6301] worse | [+0.5504, +0.6322] worse |
| texture | LOD (told the side) | 15 | 2.0115 | 1.5323 | +31.3% | +0.4792 | [+0.4282, +0.5302] worse | [+0.4254, +0.5330] worse |
| diabetes | LOD (told the side) | 15 | 3.6457 | 2.4836 | +46.8% | +1.1621 | [+1.0994, +1.2248] worse | [+1.0960, +1.2283] worse |

Tables better / none / worse for B2: 0 / 0 / 8 at NB 1/4, 0 / 0 / 8 at NB 2/7.

## 6. Descriptive, no call: cost against MCAR, `impute_score`

Per table, (B2 − rival) on the mechanism's variant minus the same on the table's `60nan` (MCAR), paired by seed and fold, in the score's points; above 0 (worse), the mechanism costs B2 ground. `bar` is chosen in each variant apart. The MCAR side is the recorded scores of `e237-b1-b2` and of E236's TabPFN v2; its fills are not rescored here.

Limits: the MCAR side was read in E236 and E237, and `texture` and `wall-robot-navigation` under censoring, LOD included, in E261. `impute_score` divides by the mean/mode fill's error, which the mechanism moves too, so only the gap to a rival is compared between mechanisms, never a level, and censoring hides 0.51 of the cells of `segment` and `steel-plates-fault`, some of whose columns it leaves complete, against 0.60 under MCAR.

| rival | mechanism | tables above 0 | B2 gains / none / loses, NB 1/4 | B2 gains / none / loses, NB 2/7 |
|---|---|---|---|---|
| `bar` | `probit_60nan` | 6 of 8 | 1 / 6 / 1 | 1 / 6 / 1 |
| `bar` | `censor_60nan` | 7 of 8 | 0 / 2 / 6 | 0 / 2 / 6 |
| TabPFN v2 | `probit_60nan` | 1 of 8 | 4 / 4 / 0 | 4 / 4 / 0 |
| TabPFN v2 | `censor_60nan` | 2 of 8 | 2 / 5 / 1 | 2 / 5 / 1 |

### Per table, against MCAR

| rival | mechanism | table | fold pairs | B2 − rival, mechanism | same, MCAR | contrast | NB 1/4, 95% | NB 2/7, 95% |
|---|---|---|---|---|---|---|---|---|
| `bar` | `probit_60nan` | climate-model-simulation-crashes | 15 | +0.0151 | +0.0138 | +0.0013 | [-0.0398, +0.0423] none | [-0.0420, +0.0446] none |
| `bar` | `probit_60nan` | wall-robot-navigation | 15 | -0.0635 | -0.0682 | +0.0048 | [-0.0068, +0.0163] none | [-0.0075, +0.0170] none |
| `bar` | `probit_60nan` | mfeat-zernike | 15 | -0.0617 | -0.0763 | +0.0146 | [+0.0024, +0.0267] worse | [+0.0018, +0.0274] worse |
| `bar` | `probit_60nan` | segment | 15 | -0.0212 | -0.0418 | +0.0205 | [-0.0069, +0.0480] none | [-0.0084, +0.0495] none |
| `bar` | `probit_60nan` | steel-plates-fault | 15 | -0.0294 | -0.0442 | +0.0148 | [-0.0079, +0.0375] none | [-0.0091, +0.0387] none |
| `bar` | `probit_60nan` | wdbc | 15 | -0.0593 | -0.0783 | +0.0191 | [-0.0108, +0.0489] none | [-0.0124, +0.0506] none |
| `bar` | `probit_60nan` | texture | 15 | -0.1536 | -0.0954 | -0.0582 | [-0.0766, -0.0398] better | [-0.0776, -0.0388] better |
| `bar` | `probit_60nan` | diabetes | 15 | -0.0143 | -0.0042 | -0.0100 | [-0.0519, +0.0319] none | [-0.0542, +0.0342] none |
| `bar` | `censor_60nan` | climate-model-simulation-crashes | 15 | +0.0001 | +0.0138 | -0.0137 | [-0.0283, +0.0009] none | [-0.0291, +0.0017] none |
| `bar` | `censor_60nan` | wall-robot-navigation | 15 | +0.0014 | -0.0682 | +0.0696 | [+0.0603, +0.0789] worse | [+0.0598, +0.0794] worse |
| `bar` | `censor_60nan` | mfeat-zernike | 15 | +0.0013 | -0.0763 | +0.0776 | [+0.0622, +0.0929] worse | [+0.0613, +0.0938] worse |
| `bar` | `censor_60nan` | segment | 15 | +0.0016 | -0.0418 | +0.0434 | [+0.0095, +0.0773] worse | [+0.0077, +0.0792] worse |
| `bar` | `censor_60nan` | steel-plates-fault | 15 | +0.0017 | -0.0442 | +0.0460 | [+0.0101, +0.0819] worse | [+0.0081, +0.0838] worse |
| `bar` | `censor_60nan` | wdbc | 15 | -0.0036 | -0.0783 | +0.0747 | [+0.0419, +0.1075] worse | [+0.0401, +0.1093] worse |
| `bar` | `censor_60nan` | texture | 15 | +0.1497 | -0.0954 | +0.2451 | [+0.2203, +0.2699] worse | [+0.2189, +0.2713] worse |
| `bar` | `censor_60nan` | diabetes | 15 | +0.0063 | -0.0042 | +0.0105 | [-0.0185, +0.0395] none | [-0.0201, +0.0411] none |
| TabPFN v2 | `probit_60nan` | climate-model-simulation-crashes | 15 | +0.0458 | +0.0071 | +0.0388 | [-0.0034, +0.0810] none | [-0.0058, +0.0833] none |
| TabPFN v2 | `probit_60nan` | wall-robot-navigation | 15 | -0.0259 | +0.0006 | -0.0265 | [-0.0400, -0.0130] better | [-0.0408, -0.0123] better |
| TabPFN v2 | `probit_60nan` | mfeat-zernike | 15 | -0.0030 | +0.0068 | -0.0098 | [-0.0214, +0.0019] none | [-0.0221, +0.0025] none |
| TabPFN v2 | `probit_60nan` | segment | 15 | +0.0121 | +0.0203 | -0.0082 | [-0.0413, +0.0248] none | [-0.0431, +0.0267] none |
| TabPFN v2 | `probit_60nan` | steel-plates-fault | 15 | +0.0011 | +0.0233 | -0.0222 | [-0.0456, +0.0011] none | [-0.0468, +0.0024] none |
| TabPFN v2 | `probit_60nan` | wdbc | 15 | +0.0016 | +0.0677 | -0.0661 | [-0.0896, -0.0426] better | [-0.0909, -0.0413] better |
| TabPFN v2 | `probit_60nan` | texture | 15 | -0.0841 | -0.0278 | -0.0563 | [-0.0732, -0.0393] better | [-0.0742, -0.0384] better |
| TabPFN v2 | `probit_60nan` | diabetes | 15 | -0.0075 | +0.0423 | -0.0498 | [-0.0891, -0.0105] better | [-0.0912, -0.0084] better |
| TabPFN v2 | `censor_60nan` | climate-model-simulation-crashes | 15 | -0.0003 | +0.0071 | -0.0074 | [-0.0224, +0.0076] none | [-0.0232, +0.0084] none |
| TabPFN v2 | `censor_60nan` | wall-robot-navigation | 15 | +0.0025 | +0.0006 | +0.0019 | [-0.0079, +0.0118] none | [-0.0084, +0.0123] none |
| TabPFN v2 | `censor_60nan` | mfeat-zernike | 15 | +0.0051 | +0.0068 | -0.0017 | [-0.0144, +0.0110] none | [-0.0151, +0.0117] none |
| TabPFN v2 | `censor_60nan` | segment | 15 | +0.0015 | +0.0203 | -0.0188 | [-0.0534, +0.0158] none | [-0.0553, +0.0177] none |
| TabPFN v2 | `censor_60nan` | steel-plates-fault | 15 | +0.0010 | +0.0233 | -0.0223 | [-0.0470, +0.0024] none | [-0.0483, +0.0038] none |
| TabPFN v2 | `censor_60nan` | wdbc | 15 | -0.0207 | +0.0677 | -0.0884 | [-0.1212, -0.0556] better | [-0.1230, -0.0538] better |
| TabPFN v2 | `censor_60nan` | texture | 15 | +0.1263 | -0.0278 | +0.1540 | [+0.1298, +0.1783] worse | [+0.1284, +0.1797] worse |
| TabPFN v2 | `censor_60nan` | diabetes | 15 | +0.0079 | +0.0423 | -0.0345 | [-0.0664, -0.0025] better | [-0.0682, -0.0007] better |
