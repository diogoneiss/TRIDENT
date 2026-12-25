# E272, E261 with TabPFN v3.5 in v2's place (ticket 138)

Reader at `4c91cac`, seeds 7001 to 7003.

Each study's own measure, comparison and rule. Both versions are read on the same variants; v3.5 has no cap on rows or classes, so a difference mixes the model and the caps where v2's 10,000 rows bind (`letter`, `gas-drift`, `mimic-wide`). A robustness check of the study's conclusion, not new evidence for it.

- v3.5 items: 90 of 90 whole. FAILED: none.
- Left out of both versions: none.

## Stands or changes

**STANDS**: 4 of 4 lines keep their call (or their Nadeau-Bengio 1/4 word, where the study makes no call). Lines TabPFN does not enter are not listed, except E261's P1 and P3, which cannot move.

| study | line | TabPFN v2 | TabPFN v3.5 | result |
|---|---|---|---|---|
| E261 | P1, sign (low severity) | SUPPORTED | SUPPORTED | stands |
| E261 | P2, B2 against `bar` on `impute_score` | REFUTED; variants better / none / worse 0 / 2 / 6 of 8 | REFUTED; variants better / none / worse 0 / 2 / 6 of 8 | stands |
| E261 | P2, B2 against TabPFN on `impute_score` | REFUTED; variants better / none / worse 0 / 1 / 7 of 8 | REFUTED; variants better / none / worse 1 / 3 / 4 of 8 | stands |
| E261 | P3, does modelling the mechanism shrink the bias it adds | SUPPORTED; variants better / none / worse 6 / 0 / 0 of the 6 primary variants that pass the filter | SUPPORTED; variants better / none / worse 6 / 0 / 0 of the 6 primary variants that pass the filter | stands |

## E261, censoring: v3.5's tables, by the study's own reader (v2's: `docs/reports/e261-censor-mnar.md`)

### 4. P2: B2 against `bar` and TabPFN v3.5

Lower is better on the three scores; gap = (B2 − opponent) / opponent of the means, and B2 − opponent, below 0 with B2 ahead. `bar` is the best of mean/mode, kNN-5, kNN-10, HGB and LightGBM per run, on the five-fold mean of the score shown.

#### `impute_score`, the 8 primary variants: the registered call (section 1)

| variant | opponent (`bar`'s member on seeds 7001, 7002, 7003) | B2 | opponent | gap | B2 − opponent [NB 1/4] | p | Holm p | **on Holm p** | unadjusted NB 1/4 | unadjusted NB 2/7 | unadjusted old t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| letter_censor_40nan | `bar` (hgb, hgb, hgb) | 0.7953 | 0.7845 | +1.4% | +0.0108 [+0.0054, +0.0162] | 0.000775 | 0.000775 | worse | worse | worse | worse |
| letter_censor_40nan | TabPFN v3.5 | 0.7953 | 0.7449 | +6.8% | +0.0504 [+0.0460, +0.0548] | 6.51e-13 | 1.3e-12 | worse | worse | worse | worse |
| letter_censor_60nan | `bar` (hgb, hgb, hgb) | 0.8209 | 0.8103 | +1.3% | +0.0106 [+0.0058, +0.0154] | 0.000301 | 0.000301 | worse | worse | worse | worse |
| letter_censor_60nan | TabPFN v3.5 | 0.8209 | 0.7915 | +3.7% | +0.0294 [+0.0248, +0.0339] | 1.42e-09 | 2.84e-09 | worse | worse | worse | worse |
| pendigits_censor_40nan | `bar` (hgb, hgb, hgb) | 0.8123 | 0.7848 | +3.5% | +0.0275 [+0.0215, +0.0335] | 1.13e-07 | 2.12e-07 | worse | worse | worse | worse |
| pendigits_censor_40nan | TabPFN v3.5 | 0.8123 | 0.7920 | +2.6% | +0.0203 [+0.0159, +0.0247] | 1.06e-07 | 2.12e-07 | worse | worse | worse | worse |
| pendigits_censor_60nan | `bar` (hgb, lgbm, hgb) | 0.9994 | 0.9988 | +0.1% | +0.0006 [-0.0000, +0.0013] | 0.0588 | 0.118 | none | none | none | worse |
| pendigits_censor_60nan | TabPFN v3.5 | 0.9994 | 0.9996 | -0.0% | -0.0002 [-0.0007, +0.0002] | 0.316 | 0.316 | none | none | none | better |
| texture_censor_40nan | `bar` (hgb, hgb, hgb) | 0.6155 | 0.5540 | +11.1% | +0.0615 [+0.0388, +0.0842] | 4.57e-05 | 9.15e-05 | worse | worse | worse | worse |
| texture_censor_40nan | TabPFN v3.5 | 0.6155 | 0.5979 | +2.9% | +0.0176 [-0.0045, +0.0397] | 0.11 | 0.11 | none | none | none | worse |
| texture_censor_60nan | `bar` (hgb, hgb, hgb) | 0.8374 | 0.6877 | +21.8% | +0.1497 [+0.1231, +0.1763] | 8.66e-09 | 1.73e-08 | worse | worse | worse | worse |
| texture_censor_60nan | TabPFN v3.5 | 0.8374 | 0.7413 | +13.0% | +0.0962 [+0.0692, +0.1231] | 2.27e-06 | 2.27e-06 | worse | worse | worse | worse |
| wall-robot-navigation_censor_40nan | `bar` (lgbm, lgbm, lgbm) | 0.9965 | 0.9915 | +0.5% | +0.0050 [+0.0034, +0.0067] | 1.17e-05 | 2.34e-05 | worse | worse | worse | worse |
| wall-robot-navigation_censor_40nan | TabPFN v3.5 | 0.9965 | 0.9949 | +0.2% | +0.0017 [-0.0002, +0.0035] | 0.0799 | 0.0799 | none | none | none | worse |
| wall-robot-navigation_censor_60nan | `bar` (hgb, hgb, lgbm) | 0.9956 | 0.9942 | +0.1% | +0.0014 [-0.0000, +0.0027] | 0.0519 | 0.0519 | none | none | none | worse |
| wall-robot-navigation_censor_60nan | TabPFN v3.5 | 0.9956 | 0.9984 | -0.3% | -0.0028 [-0.0040, -0.0016] | 0.00021 | 0.000421 | better | better | better | better |

- Against `bar`: better / none / worse 0 / 2 / 6; the rule reads refuted.
- Against TabPFN v3.5: better / none / worse 1 / 3 / 4; the rule reads refuted.

#### `sw_score`, the 8 primary variants: co-primary, beside the call

| variant | opponent (`bar`'s member on seeds 7001, 7002, 7003) | B2 | opponent | gap | B2 − opponent [NB 1/4] | p | Holm p | **on Holm p** | unadjusted NB 1/4 | unadjusted NB 2/7 | unadjusted old t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| letter_censor_40nan | `bar` (lgbm, hgb, hgb) | 0.7525 | 0.7512 | +0.2% | +0.0013 [-0.0031, +0.0057] | 0.54 | 0.54 | none | none | none | none |
| letter_censor_40nan | TabPFN v3.5 | 0.7525 | 0.7045 | +6.8% | +0.0480 [+0.0446, +0.0514] | 3.73e-14 | 7.46e-14 | worse | worse | worse | worse |
| letter_censor_60nan | `bar` (hgb, lgbm, lgbm) | 0.7778 | 0.7725 | +0.7% | +0.0053 [+0.0022, +0.0084] | 0.00249 | 0.00249 | worse | worse | worse | worse |
| letter_censor_60nan | TabPFN v3.5 | 0.7778 | 0.7501 | +3.7% | +0.0277 [+0.0238, +0.0316] | 3.69e-10 | 7.37e-10 | worse | worse | worse | worse |
| pendigits_censor_40nan | `bar` (hgb, hgb, hgb) | 0.7679 | 0.7566 | +1.5% | +0.0113 [+0.0069, +0.0158] | 8.51e-05 | 8.51e-05 | worse | worse | worse | worse |
| pendigits_censor_40nan | TabPFN v3.5 | 0.7679 | 0.7531 | +2.0% | +0.0149 [+0.0118, +0.0180] | 5.61e-08 | 1.12e-07 | worse | worse | worse | worse |
| pendigits_censor_60nan | `bar` (hgb, lgbm, hgb) | 0.9958 | 0.9946 | +0.1% | +0.0012 [+0.0003, +0.0021] | 0.0166 | 0.0331 | worse | worse | worse | worse |
| pendigits_censor_60nan | TabPFN v3.5 | 0.9958 | 0.9964 | -0.1% | -0.0006 [-0.0012, -0.0001] | 0.033 | 0.0331 | better | better | better | better |
| texture_censor_40nan | `bar` (hgb, hgb, hgb) | 0.5568 | 0.5264 | +5.8% | +0.0304 [+0.0164, +0.0444] | 0.000365 | 0.000729 | worse | worse | worse | worse |
| texture_censor_40nan | TabPFN v3.5 | 0.5568 | 0.5544 | +0.4% | +0.0024 [-0.0116, +0.0164] | 0.723 | 0.723 | none | none | none | none |
| texture_censor_60nan | `bar` (hgb, hgb, hgb) | 0.7816 | 0.6850 | +14.1% | +0.0966 [+0.0815, +0.1118] | 1.73e-09 | 3.47e-09 | worse | worse | worse | worse |
| texture_censor_60nan | TabPFN v3.5 | 0.7816 | 0.7301 | +7.1% | +0.0516 [+0.0372, +0.0660] | 2.21e-06 | 2.21e-06 | worse | worse | worse | worse |
| wall-robot-navigation_censor_40nan | `bar` (lgbm, lgbm, lgbm) | 0.9392 | 0.9410 | -0.2% | -0.0018 [-0.0040, +0.0003] | 0.0888 | 0.106 | none | none | none | better |
| wall-robot-navigation_censor_40nan | TabPFN v3.5 | 0.9392 | 0.9410 | -0.2% | -0.0018 [-0.0036, +0.0000] | 0.053 | 0.106 | none | none | none | better |
| wall-robot-navigation_censor_60nan | `bar` (hgb, hgb, lgbm) | 0.9561 | 0.9566 | -0.1% | -0.0005 [-0.0019, +0.0009] | 0.446 | 0.446 | none | none | none | none |
| wall-robot-navigation_censor_60nan | TabPFN v3.5 | 0.9561 | 0.9665 | -1.1% | -0.0105 [-0.0119, -0.0090] | 3.08e-10 | 6.15e-10 | better | better | better | better |

- Against `bar`: better / none / worse 0 / 3 / 5; the rule reads refuted.
- Against TabPFN v3.5: better / none / worse 2 / 2 / 4; the rule reads refuted.

#### `dist_score`, the 8 primary variants: co-primary, beside the call

| variant | opponent (`bar`'s member on seeds 7001, 7002, 7003) | B2 | opponent | gap | B2 − opponent [NB 1/4] | p | Holm p | **on Holm p** | unadjusted NB 1/4 | unadjusted NB 2/7 | unadjusted old t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| letter_censor_40nan | `bar` (hgb, hgb, hgb) | 0.7007 | 0.6959 | +0.7% | +0.0048 [+0.0003, +0.0094] | 0.0391 | 0.0391 | worse | worse | worse | worse |
| letter_censor_40nan | TabPFN v3.5 | 0.7007 | 0.6394 | +9.6% | +0.0613 [+0.0567, +0.0659] | 7.32e-14 | 1.46e-13 | worse | worse | worse | worse |
| letter_censor_60nan | `bar` (hgb, lgbm, hgb) | 0.7420 | 0.7356 | +0.9% | +0.0064 [+0.0021, +0.0107] | 0.00661 | 0.00661 | worse | worse | worse | worse |
| letter_censor_60nan | TabPFN v3.5 | 0.7420 | 0.7003 | +6.0% | +0.0417 [+0.0373, +0.0462] | 9.26e-12 | 1.85e-11 | worse | worse | worse | worse |
| pendigits_censor_40nan | `bar` (hgb, hgb, hgb) | 0.6916 | 0.6772 | +2.1% | +0.0143 [+0.0096, +0.0190] | 1.28e-05 | 1.28e-05 | worse | worse | worse | worse |
| pendigits_censor_40nan | TabPFN v3.5 | 0.6916 | 0.6661 | +3.8% | +0.0255 [+0.0216, +0.0293] | 1.21e-09 | 2.43e-09 | worse | worse | worse | worse |
| pendigits_censor_60nan | `bar` (hgb, hgb, hgb) | 0.9779 | 0.9755 | +0.3% | +0.0025 [+0.0009, +0.0040] | 0.00377 | 0.00753 | worse | worse | worse | worse |
| pendigits_censor_60nan | TabPFN v3.5 | 0.9779 | 0.9775 | +0.0% | +0.0004 [-0.0004, +0.0012] | 0.318 | 0.318 | none | none | none | worse |
| texture_censor_40nan | `bar` (hgb, hgb, hgb) | 0.4815 | 0.4565 | +5.5% | +0.0250 [+0.0112, +0.0388] | 0.00166 | 0.00332 | worse | worse | worse | worse |
| texture_censor_40nan | TabPFN v3.5 | 0.4815 | 0.4793 | +0.4% | +0.0021 [-0.0118, +0.0160] | 0.748 | 0.748 | none | none | none | none |
| texture_censor_60nan | `bar` (hgb, hgb, hgb) | 0.7081 | 0.6077 | +16.5% | +0.1004 [+0.0809, +0.1199] | 2.76e-08 | 5.53e-08 | worse | worse | worse | worse |
| texture_censor_60nan | TabPFN v3.5 | 0.7081 | 0.6444 | +9.9% | +0.0637 [+0.0448, +0.0827] | 4.45e-06 | 4.45e-06 | worse | worse | worse | worse |
| wall-robot-navigation_censor_40nan | `bar` (hgb, lgbm, lgbm) | 0.9721 | 0.9746 | -0.3% | -0.0024 [-0.0066, +0.0017] | 0.225 | 0.316 | none | none | none | better |
| wall-robot-navigation_censor_40nan | TabPFN v3.5 | 0.9721 | 0.9750 | -0.3% | -0.0029 [-0.0071, +0.0013] | 0.158 | 0.316 | none | none | none | better |
| wall-robot-navigation_censor_60nan | `bar` (hgb, lgbm, lgbm) | 0.9857 | 0.9881 | -0.2% | -0.0023 [-0.0061, +0.0015] | 0.21 | 0.21 | none | none | none | better |
| wall-robot-navigation_censor_60nan | TabPFN v3.5 | 0.9857 | 0.9944 | -0.9% | -0.0087 [-0.0112, -0.0061] | 3.33e-06 | 6.66e-06 | better | better | better | better |

- Against `bar`: better / none / worse 0 / 2 / 6; the rule reads refuted.
- Against TabPFN v3.5: better / none / worse 1 / 3 / 4; the rule reads refuted.

#### `impute_score`, apart and outside the call: MIMIC at its partner's counts, and the paper's rule at q = 0.25

| variant | opponent (`bar`'s member on seeds 7001, 7002, 7003) | B2 | opponent | gap | B2 − opponent [NB 1/4] | p | Holm p | **on Holm p** | unadjusted NB 1/4 | unadjusted NB 2/7 | unadjusted old t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mimic-wide-donor_censor_20nan | `bar` (lgbm, lgbm, lgbm) | 0.9777 | 0.9752 | +0.3% | +0.0025 [+0.0009, +0.0040] | 0.0045 | 0.0045 | worse | worse | worse | worse |
| mimic-wide-donor_censor_20nan | TabPFN v3.5 | 0.9777 | 0.9720 | +0.6% | +0.0056 [+0.0039, +0.0074] | 7.77e-06 | 1.55e-05 | worse | worse | worse | worse |
| letter_censorq25_25nan | `bar` (lgbm, hgb, hgb) | 0.7472 | 0.7367 | +1.4% | +0.0105 [+0.0045, +0.0166] | 0.00224 | 0.00224 | worse | worse | worse | worse |
| letter_censorq25_25nan | TabPFN v3.5 | 0.7472 | 0.6847 | +9.1% | +0.0625 [+0.0565, +0.0685] | 2.37e-12 | 4.74e-12 | worse | worse | worse | worse |
| pendigits_censorq25_25nan | `bar` (hgb, lgbm, hgb) | 0.6977 | 0.6655 | +4.8% | +0.0322 [+0.0231, +0.0414] | 2.64e-06 | 2.64e-06 | worse | worse | worse | worse |
| pendigits_censorq25_25nan | TabPFN v3.5 | 0.6977 | 0.6442 | +8.3% | +0.0535 [+0.0461, +0.0610] | 3.8e-10 | 7.59e-10 | worse | worse | worse | worse |
| texture_censorq25_25nan | `bar` (hgb, lgbm, lgbm) | 0.4455 | 0.4716 | -5.5% | -0.0261 [-0.0397, -0.0125] | 0.00103 | 0.00205 | better | better | better | better |
| texture_censorq25_25nan | TabPFN v3.5 | 0.4455 | 0.4197 | +6.1% | +0.0258 [+0.0099, +0.0416] | 0.00368 | 0.00368 | worse | worse | worse | worse |
| wall-robot-navigation_censorq25_25nan | `bar` (lgbm, lgbm, hgb) | 0.9958 | 0.9824 | +1.4% | +0.0134 [+0.0105, +0.0163] | 8.82e-08 | 1.76e-07 | worse | worse | worse | worse |
| wall-robot-navigation_censorq25_25nan | TabPFN v3.5 | 0.9958 | 0.9918 | +0.4% | +0.0040 [+0.0019, +0.0060] | 0.000911 | 0.000911 | worse | worse | worse | worse |
| mimic-wide-donor_censorq25_25nan | `bar` (lgbm, lgbm, lgbm) | 0.9228 | 0.9178 | +0.5% | +0.0050 [+0.0029, +0.0071] | 0.000154 | 0.000154 | worse | worse | worse | worse |
| mimic-wide-donor_censorq25_25nan | TabPFN v3.5 | 0.9228 | 0.9083 | +1.6% | +0.0146 [+0.0107, +0.0184] | 1.07e-06 | 2.13e-06 | worse | worse | worse | worse |

Better / none / worse: 1 / 0 / 5 against `bar`, 0 / 0 / 6 against TabPFN v3.5.

#### `sw_score`, apart and outside the call: MIMIC at its partner's counts, and the paper's rule at q = 0.25

| variant | opponent (`bar`'s member on seeds 7001, 7002, 7003) | B2 | opponent | gap | B2 − opponent [NB 1/4] | p | Holm p | **on Holm p** | unadjusted NB 1/4 | unadjusted NB 2/7 | unadjusted old t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mimic-wide-donor_censor_20nan | `bar` (hgb, lgbm, lgbm) | 0.9586 | 0.9567 | +0.2% | +0.0018 [-0.0009, +0.0046] | 0.172 | 0.172 | none | none | none | worse |
| mimic-wide-donor_censor_20nan | TabPFN v3.5 | 0.9586 | 0.9479 | +1.1% | +0.0107 [+0.0075, +0.0139] | 4.84e-06 | 9.67e-06 | worse | worse | worse | worse |
| letter_censorq25_25nan | `bar` (lgbm, hgb, lgbm) | 0.7227 | 0.7319 | -1.3% | -0.0092 [-0.0125, -0.0058] | 3.86e-05 | 3.86e-05 | better | better | better | better |
| letter_censorq25_25nan | TabPFN v3.5 | 0.7227 | 0.6771 | +6.7% | +0.0457 [+0.0417, +0.0496] | 5.35e-13 | 1.07e-12 | worse | worse | worse | worse |
| pendigits_censorq25_25nan | `bar` (hgb, lgbm, hgb) | 0.6705 | 0.6559 | +2.2% | +0.0146 [+0.0083, +0.0210] | 0.000215 | 0.000215 | worse | worse | worse | worse |
| pendigits_censorq25_25nan | TabPFN v3.5 | 0.6705 | 0.6199 | +8.2% | +0.0506 [+0.0446, +0.0566] | 4.51e-11 | 9.02e-11 | worse | worse | worse | worse |
| texture_censorq25_25nan | `bar` (hgb, lgbm, lgbm) | 0.4076 | 0.4448 | -8.4% | -0.0372 [-0.0470, -0.0274] | 1.15e-06 | 2.3e-06 | better | better | better | better |
| texture_censorq25_25nan | TabPFN v3.5 | 0.4076 | 0.3903 | +4.4% | +0.0174 [+0.0064, +0.0283] | 0.00421 | 0.00421 | worse | worse | worse | worse |
| wall-robot-navigation_censorq25_25nan | `bar` (lgbm, lgbm, hgb) | 0.9372 | 0.9371 | +0.0% | +0.0002 [-0.0021, +0.0025] | 0.884 | 0.884 | none | none | none | none |
| wall-robot-navigation_censorq25_25nan | TabPFN v3.5 | 0.9372 | 0.9336 | +0.4% | +0.0036 [+0.0022, +0.0050] | 6.01e-05 | 0.00012 | worse | worse | worse | worse |
| mimic-wide-donor_censorq25_25nan | `bar` (lgbm, lgbm, lgbm) | 0.8813 | 0.8817 | -0.1% | -0.0004 [-0.0028, +0.0019] | 0.684 | 0.684 | none | none | none | none |
| mimic-wide-donor_censorq25_25nan | TabPFN v3.5 | 0.8813 | 0.8596 | +2.5% | +0.0217 [+0.0174, +0.0259] | 3.03e-08 | 6.05e-08 | worse | worse | worse | worse |

Better / none / worse: 2 / 3 / 1 against `bar`, 0 / 0 / 6 against TabPFN v3.5.

#### `dist_score`, apart and outside the call: MIMIC at its partner's counts, and the paper's rule at q = 0.25

| variant | opponent (`bar`'s member on seeds 7001, 7002, 7003) | B2 | opponent | gap | B2 − opponent [NB 1/4] | p | Holm p | **on Holm p** | unadjusted NB 1/4 | unadjusted NB 2/7 | unadjusted old t |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mimic-wide-donor_censor_20nan | `bar` (lgbm, lgbm, lgbm) | 0.7091 | 0.7223 | -1.8% | -0.0132 [-0.0178, -0.0086] | 2.61e-05 | 2.61e-05 | better | better | better | better |
| mimic-wide-donor_censor_20nan | TabPFN v3.5 | 0.7091 | 0.6690 | +6.0% | +0.0401 [+0.0359, +0.0444] | 8.18e-12 | 1.64e-11 | worse | worse | worse | worse |
| letter_censorq25_25nan | `bar` (lgbm, lgbm, hgb) | 0.6648 | 0.6672 | -0.4% | -0.0024 [-0.0066, +0.0018] | 0.238 | 0.238 | none | none | none | none |
| letter_censorq25_25nan | TabPFN v3.5 | 0.6648 | 0.5993 | +10.9% | +0.0655 [+0.0612, +0.0698] | 1.43e-14 | 2.85e-14 | worse | worse | worse | worse |
| pendigits_censorq25_25nan | `bar` (hgb, lgbm, hgb) | 0.5828 | 0.5662 | +2.9% | +0.0166 [+0.0096, +0.0237] | 0.000172 | 0.000172 | worse | worse | worse | worse |
| pendigits_censorq25_25nan | TabPFN v3.5 | 0.5828 | 0.5250 | +11.0% | +0.0578 [+0.0509, +0.0647] | 4.69e-11 | 9.38e-11 | worse | worse | worse | worse |
| texture_censorq25_25nan | `bar` (hgb, lgbm, hgb) | 0.3415 | 0.3832 | -10.9% | -0.0417 [-0.0506, -0.0328] | 8.54e-08 | 1.71e-07 | better | better | better | better |
| texture_censorq25_25nan | TabPFN v3.5 | 0.3415 | 0.3333 | +2.5% | +0.0082 [-0.0001, +0.0165] | 0.0531 | 0.0531 | none | none | none | worse |
| wall-robot-navigation_censorq25_25nan | `bar` (lgbm, lgbm, hgb) | 0.9624 | 0.9574 | +0.5% | +0.0050 [-0.0008, +0.0108] | 0.0865 | 0.173 | none | none | none | worse |
| wall-robot-navigation_censorq25_25nan | TabPFN v3.5 | 0.9624 | 0.9647 | -0.2% | -0.0023 [-0.0083, +0.0037] | 0.421 | 0.421 | none | none | none | none |
| mimic-wide-donor_censorq25_25nan | `bar` (lgbm, lgbm, lgbm) | 0.7828 | 0.7816 | +0.2% | +0.0012 [-0.0026, +0.0050] | 0.504 | 0.504 | none | none | none | none |
| mimic-wide-donor_censorq25_25nan | TabPFN v3.5 | 0.7828 | 0.7448 | +5.1% | +0.0380 [+0.0301, +0.0460] | 6.72e-08 | 1.34e-07 | worse | worse | worse | worse |

Better / none / worse: 2 / 3 / 1 against `bar`, 0 / 2 / 4 against TabPFN v3.5.

#### The mechanism's effect

(B2 − opponent) on the Censor variant minus the same on its MCAR partner, paired by fold, no call. Below 0 (better): B2 stands better against the opponent under Censor than under MCAR. Above 0 (worse): it loses ground. `bar` is chosen in each variant apart.

`impute_score`

| variant | `bar` | TabPFN v3.5 |
|---|---|---|
| letter_censor_40nan | +0.0732 [+0.0681, +0.0783] worse / worse / worse | -0.0515 [-0.0567, -0.0462] better / better / better |
| letter_censor_60nan | +0.0507 [+0.0451, +0.0564] worse / worse / worse | -0.0264 [-0.0315, -0.0214] better / better / better |
| pendigits_censor_40nan | +0.1047 [+0.0953, +0.1142] worse / worse / worse | -0.0785 [-0.0846, -0.0723] better / better / better |
| pendigits_censor_60nan | +0.0723 [+0.0643, +0.0803] worse / worse / worse | -0.0730 [-0.0794, -0.0666] better / better / better |
| texture_censor_40nan | +0.1074 [+0.0858, +0.1291] worse / worse / worse | -0.0291 [-0.0510, -0.0073] better / better / better |
| texture_censor_60nan | +0.2451 [+0.2203, +0.2699] worse / worse / worse | +0.0553 [+0.0290, +0.0817] worse / worse / worse |
| wall-robot-navigation_censor_40nan | +0.0402 [+0.0277, +0.0527] worse / worse / worse | -0.0655 [-0.0746, -0.0564] better / better / better |
| wall-robot-navigation_censor_60nan | +0.0696 [+0.0603, +0.0789] worse / worse / worse | -0.0830 [-0.0933, -0.0728] better / better / better |
| mimic-wide-donor_censor_20nan | +0.0111 [+0.0081, +0.0142] worse / worse / worse | -0.0209 [-0.0232, -0.0186] better / better / better |
| letter_censorq25_25nan | +0.0296 [+0.0225, +0.0367] worse / worse / worse | -0.0784 [-0.0882, -0.0686] better / better / better |
| pendigits_censorq25_25nan | +0.0633 [+0.0541, +0.0724] worse / worse / worse | -0.0530 [-0.0648, -0.0412] better / better / better |
| texture_censorq25_25nan | +0.0002 [-0.0153, +0.0156] none / none / none | -0.0264 [-0.0422, -0.0105] better / better / better |
| wall-robot-navigation_censorq25_25nan | +0.0419 [+0.0285, +0.0554] worse / worse / worse | -0.0525 [-0.0615, -0.0434] better / better / better |
| mimic-wide-donor_censorq25_25nan | +0.0180 [+0.0135, +0.0226] worse / worse / worse | -0.0160 [-0.0217, -0.0103] better / better / better |

`sw_score`

| variant | `bar` | TabPFN v3.5 |
|---|---|---|
| letter_censor_40nan | +0.1560 [+0.1485, +0.1634] worse / worse / worse | +0.0114 [+0.0044, +0.0185] worse / worse / worse |
| letter_censor_60nan | +0.1316 [+0.1113, +0.1519] worse / worse / worse | +0.0435 [+0.0237, +0.0633] worse / worse / worse |
| pendigits_censor_40nan | +0.1215 [+0.1155, +0.1274] worse / worse / worse | -0.0154 [-0.0214, -0.0094] better / better / better |
| pendigits_censor_60nan | +0.1464 [+0.1372, +0.1557] worse / worse / worse | +0.0179 [+0.0101, +0.0258] worse / worse / worse |
| texture_censor_40nan | +0.0430 [+0.0289, +0.0571] worse / worse / worse | -0.0166 [-0.0305, -0.0027] better / better / better |
| texture_censor_60nan | +0.1271 [+0.1130, +0.1411] worse / worse / worse | +0.0319 [+0.0171, +0.0468] worse / worse / worse |
| wall-robot-navigation_censor_40nan | +0.1036 [+0.0780, +0.1292] worse / worse / worse | +0.0234 [-0.0017, +0.0484] none / none / worse |
| wall-robot-navigation_censor_60nan | +0.1535 [+0.1254, +0.1815] worse / worse / worse | +0.0291 [-0.0008, +0.0589] none / none / worse |
| mimic-wide-donor_censor_20nan | +0.0135 [-0.0071, +0.0341] none / none / worse | -0.0086 [-0.0273, +0.0100] none / none / better |
| letter_censorq25_25nan | +0.0922 [+0.0828, +0.1016] worse / worse / worse | -0.0126 [-0.0219, -0.0033] better / better / better |
| pendigits_censorq25_25nan | +0.0565 [+0.0490, +0.0639] worse / worse / worse | +0.0098 [+0.0014, +0.0182] worse / worse / worse |
| texture_censorq25_25nan | -0.0308 [-0.0405, -0.0212] better / better / better | -0.0055 [-0.0167, +0.0057] none / none / better |
| wall-robot-navigation_censorq25_25nan | +0.0813 [+0.0683, +0.0943] worse / worse / worse | +0.0148 [+0.0066, +0.0230] worse / worse / worse |
| mimic-wide-donor_censorq25_25nan | +0.0452 [+0.0271, +0.0633] worse / worse / worse | +0.0012 [-0.0167, +0.0191] none / none / none |

`dist_score`

| variant | `bar` | TabPFN v3.5 |
|---|---|---|
| letter_censor_40nan | +0.0865 [+0.0817, +0.0913] worse / worse / worse | +0.0247 [+0.0196, +0.0298] worse / worse / worse |
| letter_censor_60nan | +0.0886 [+0.0738, +0.1033] worse / worse / worse | +0.0479 [+0.0340, +0.0618] worse / worse / worse |
| pendigits_censor_40nan | +0.0825 [+0.0756, +0.0895] worse / worse / worse | -0.0133 [-0.0195, -0.0071] better / better / better |
| pendigits_censor_60nan | +0.0939 [+0.0862, +0.1016] worse / worse / worse | -0.0056 [-0.0112, +0.0001] none / none / better |
| texture_censor_40nan | +0.0300 [+0.0162, +0.0437] worse / worse / worse | -0.0118 [-0.0258, +0.0021] none / none / better |
| texture_censor_60nan | +0.1111 [+0.0919, +0.1302] worse / worse / worse | +0.0495 [+0.0304, +0.0687] worse / worse / worse |
| wall-robot-navigation_censor_40nan | +0.0581 [+0.0400, +0.0761] worse / worse / worse | -0.0040 [-0.0230, +0.0150] none / none / none |
| wall-robot-navigation_censor_60nan | +0.1370 [+0.1136, +0.1604] worse / worse / worse | +0.0038 [-0.0214, +0.0290] none / none / none |
| mimic-wide-donor_censor_20nan | -0.0017 [-0.0112, +0.0077] none / none / none | +0.0116 [+0.0001, +0.0231] worse / none / worse |
| letter_censorq25_25nan | +0.0266 [+0.0212, +0.0320] worse / worse / worse | +0.0130 [+0.0084, +0.0176] worse / worse / worse |
| pendigits_censorq25_25nan | +0.0368 [+0.0283, +0.0454] worse / worse / worse | +0.0165 [+0.0087, +0.0242] worse / worse / worse |
| texture_censorq25_25nan | -0.0397 [-0.0485, -0.0309] better / better / better | -0.0074 [-0.0157, +0.0009] none / none / better |
| wall-robot-navigation_censorq25_25nan | +0.0506 [+0.0370, +0.0643] worse / worse / worse | -0.0096 [-0.0205, +0.0012] none / none / better |
| mimic-wide-donor_censorq25_25nan | +0.0290 [+0.0133, +0.0447] worse / worse / worse | +0.0221 [+0.0055, +0.0387] worse / worse / worse |

Readings in the order NB 1/4, NB 2/7, old t.

### 6. P4, descriptive: who moves least

Aligned bias on Censor minus on its MCAR partner, the partner read on the same columns and sides; above 0, the mechanism pulls the fills toward the observed side. In brackets the rank by the size of the mean shift, 1 moves least; methods ordered by their mean rank over the 8 primary pairs.

In the complete table's training-row standard deviations:

| method | letter_censor_40nan | letter_censor_60nan | pendigits_censor_40nan | pendigits_censor_60nan | texture_censor_40nan | texture_censor_60nan | wall-robot-navigation_censor_40nan | wall-robot-navigation_censor_60nan | mimic-wide-donor_censor_20nan | letter_censorq25_25nan | pendigits_censorq25_25nan | texture_censorq25_25nan | wall-robot-navigation_censorq25_25nan | mimic-wide-donor_censorq25_25nan | mean rank, 8 primary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| not-MIWAE | +0.954 (1) | +0.800 (1) | +0.800 (1) | +1.169 (1) | -0.060 (1) | -0.117 (1) | +0.882 (1) | +0.692 (1) | +1.145 (2) | +1.088 (2) | +0.396 (1) | -0.024 (1) | +1.237 (1) | +1.107 (1) | 1.0 |
| TabPFN v3.5 | +0.961 (2) | +1.062 (2) | +1.042 (2) | +1.305 (2) | +0.724 (4) | +1.008 (4) | +1.452 (8) | +1.449 (10) | +1.102 (1) | +1.031 (1) | +0.895 (2) | +0.523 (3) | +1.515 (12) | +1.116 (2) | 4.2 |
| HGB | +1.048 (3) | +1.123 (3) | +1.073 (3) | +1.316 (3) | +0.694 (2) | +0.950 (2) | +1.455 (10) | +1.458 (11) | +1.230 (5) | +1.154 (5) | +0.978 (3) | +0.601 (5) | +1.499 (10) | +1.188 (5) | 4.6 |
| LightGBM | +1.049 (4) | +1.123 (4) | +1.077 (4) | +1.317 (4) | +0.703 (3) | +0.955 (3) | +1.455 (9) | +1.459 (12) | +1.229 (4) | +1.153 (4) | +0.978 (4) | +0.601 (6) | +1.499 (11) | +1.188 (4) | 5.4 |
| B2 | +1.057 (5) | +1.131 (5) | +1.083 (5) | +1.321 (5) | +0.726 (5) | +1.112 (5) | +1.425 (6) | +1.441 (9) | +1.191 (3) | +1.148 (3) | +0.996 (5) | +0.529 (4) | +1.481 (7) | +1.185 (3) | 5.6 |
| MIWAE | +1.390 (8) | +1.462 (7) | +1.293 (7) | +1.604 (9) | +0.945 (7) | +1.444 (10) | +1.407 (3) | +1.413 (8) | +1.366 (8) | +1.427 (8) | +1.064 (7) | +0.394 (2) | +1.305 (2) | +1.335 (8) | 7.4 |
| missForest | +1.272 (6) | +1.280 (6) | +1.251 (6) | +1.498 (6) | +0.846 (6) | +1.213 (6) | +1.589 (13) | +1.553 (13) | +1.428 (9) | +1.323 (6) | +1.142 (8) | +0.694 (8) | +1.549 (13) | +1.360 (9) | 7.8 |
| ICE | +1.387 (7) | +1.486 (8) | +1.436 (8) | +1.616 (10) | +1.187 (8) | +1.574 (12) | +1.434 (7) | +1.409 (7) | +1.251 (7) | +1.351 (7) | +1.023 (6) | +0.687 (7) | +1.480 (6) | +1.234 (6) | 8.4 |
| SoftImpute | +1.456 (9) | +1.520 (10) | +1.538 (9) | +1.635 (11) | +1.224 (11) | +1.443 (9) | +1.419 (5) | +1.406 (6) | +1.244 (6) | +1.434 (9) | +1.256 (11) | +0.856 (11) | +1.489 (8) | +1.325 (7) | 8.8 |
| kNN-10 | +1.562 (12) | +1.533 (12) | +1.575 (10) | +1.590 (7) | +1.200 (9) | +1.250 (8) | +1.457 (11) | +1.343 (3) | +1.691 (12) | +1.571 (12) | +1.245 (10) | +0.724 (10) | +1.464 (3) | +1.602 (11) | 9.0 |
| kNN-5 | +1.564 (13) | +1.533 (11) | +1.587 (11) | +1.590 (8) | +1.205 (10) | +1.247 (7) | +1.464 (12) | +1.342 (2) | +1.690 (11) | +1.554 (11) | +1.229 (9) | +0.709 (9) | +1.472 (5) | +1.610 (12) | 9.2 |
| condexp | +1.457 (10) | +1.506 (9) | +1.616 (12) | +1.638 (12) | +1.617 (13) | +1.499 (11) | +1.417 (4) | +1.392 (5) | +1.533 (10) | +1.543 (10) | +1.588 (12) | +1.230 (12) | +1.471 (4) | +1.496 (10) | 9.5 |
| mean/mode | +1.520 (11) | +1.541 (13) | +1.660 (13) | +1.653 (13) | +1.555 (12) | +1.601 (13) | +1.380 (2) | +1.370 (4) | +1.897 (13) | +1.734 (13) | +1.782 (13) | +1.584 (13) | +1.498 (9) | +1.625 (13) | 10.1 |

In the variant's own fold-scaler units:

| method | letter_censor_40nan | letter_censor_60nan | pendigits_censor_40nan | pendigits_censor_60nan | texture_censor_40nan | texture_censor_60nan | wall-robot-navigation_censor_40nan | wall-robot-navigation_censor_60nan | mimic-wide-donor_censor_20nan | letter_censorq25_25nan | pendigits_censorq25_25nan | texture_censorq25_25nan | wall-robot-navigation_censorq25_25nan | mimic-wide-donor_censorq25_25nan | mean rank, 8 primary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| not-MIWAE | +1.430 (2) | +1.288 (1) | +1.927 (1) | +39.630 (1) | -0.048 (1) | -0.018 (1) | +2.990 (1) | +4.303 (1) | +2.006 (2) | +1.464 (2) | +0.693 (1) | -0.000 (1) | +3.535 (1) | +2.136 (2) | 1.1 |
| HGB | +1.550 (3) | +1.835 (3) | +2.221 (3) | +39.857 (2) | +1.047 (2) | +1.723 (2) | +4.093 (6) | +5.692 (3) | +2.132 (5) | +1.520 (5) | +1.605 (3) | +0.801 (5) | +3.731 (3) | +2.229 (4) | 3.0 |
| LightGBM | +1.552 (4) | +1.836 (4) | +2.232 (4) | +39.861 (3) | +1.064 (3) | +1.733 (3) | +4.089 (4) | +5.693 (4) | +2.130 (4) | +1.519 (4) | +1.607 (4) | +0.801 (6) | +3.733 (4) | +2.228 (3) | 3.6 |
| TabPFN v3.5 | +1.423 (1) | +1.744 (2) | +2.186 (2) | +39.936 (4) | +1.100 (4) | +1.830 (4) | +4.091 (5) | +5.730 (7) | +1.974 (1) | +1.362 (1) | +1.487 (2) | +0.697 (3) | +3.758 (6) | +2.126 (1) | 3.6 |
| B2 | +1.563 (5) | +1.850 (5) | +2.264 (5) | +39.947 (5) | +1.106 (5) | +2.012 (5) | +4.080 (3) | +5.683 (2) | +2.089 (3) | +1.513 (3) | +1.648 (5) | +0.714 (4) | +3.754 (5) | +2.230 (5) | 4.4 |
| MIWAE | +2.050 (8) | +2.370 (7) | +2.642 (7) | +40.737 (11) | +1.436 (7) | +2.555 (9) | +4.041 (2) | +5.710 (5) | +2.310 (8) | +1.887 (9) | +1.738 (7) | +0.522 (2) | +3.568 (2) | +2.451 (8) | 7.0 |
| missForest | +1.880 (6) | +2.077 (6) | +2.534 (6) | +40.338 (6) | +1.249 (6) | +2.157 (6) | +4.252 (13) | +5.819 (13) | +2.362 (9) | +1.744 (6) | +1.862 (8) | +0.913 (8) | +3.825 (12) | +2.465 (9) | 7.8 |
| ICE | +2.043 (7) | +2.407 (8) | +2.869 (8) | +40.723 (9) | +1.768 (8) | +2.787 (12) | +4.161 (8) | +5.768 (12) | +2.163 (7) | +1.783 (7) | +1.683 (6) | +0.900 (7) | +3.780 (7) | +2.297 (6) | 9.0 |
| SoftImpute | +2.138 (9) | +2.452 (10) | +3.078 (9) | +40.735 (10) | +1.848 (11) | +2.578 (10) | +4.145 (7) | +5.711 (6) | +2.148 (6) | +1.885 (8) | +2.026 (11) | +1.157 (11) | +3.800 (8) | +2.418 (7) | 9.0 |
| kNN-5 | +2.299 (13) | +2.481 (11) | +3.167 (11) | +40.682 (7) | +1.829 (10) | +2.235 (7) | +4.219 (12) | +5.750 (8) | +2.702 (11) | +2.053 (11) | +1.996 (9) | +0.961 (9) | +3.809 (10) | +2.830 (12) | 9.9 |
| kNN-10 | +2.294 (12) | +2.481 (12) | +3.149 (10) | +40.687 (8) | +1.821 (9) | +2.242 (8) | +4.211 (11) | +5.753 (9) | +2.703 (12) | +2.076 (12) | +2.023 (10) | +0.978 (10) | +3.803 (9) | +2.821 (11) | 9.9 |
| condexp | +2.139 (10) | +2.436 (9) | +3.211 (12) | +40.801 (12) | +2.400 (13) | +2.663 (11) | +4.200 (10) | +5.763 (10) | +2.514 (10) | +2.033 (10) | +2.555 (12) | +1.646 (12) | +3.815 (11) | +2.672 (10) | 10.9 |
| mean/mode | +2.229 (11) | +2.495 (13) | +3.281 (13) | +40.842 (13) | +2.301 (12) | +2.835 (13) | +4.196 (9) | +5.765 (11) | +2.952 (13) | +2.277 (13) | +2.828 (13) | +2.092 (13) | +3.890 (13) | +2.854 (13) | 11.9 |

### 7. P5, descriptive: Censor against `probit_60nan` on the right-censored columns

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
| TabPFN v3.5 | +1.072 ± 0.011 | +0.235 ± 0.006 | +0.836 ± 0.012 | +1.296 ± 0.014 | +0.161 ± 0.007 | +1.135 ± 0.013 |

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
| TabPFN v3.5 | +2.014 ± 0.020 | +0.240 ± 0.006 | +1.774 ± 0.022 | +3.912 ± 0.035 | +0.171 ± 0.007 | +3.741 ± 0.034 |
