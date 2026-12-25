# E272, E251 with TabPFN v3.5 in v2's place (ticket 138)

Reader at `4c91cac`, seeds 7001 to 7003.

Each study's own measure, comparison and rule. Both versions are read on the same variants; v3.5 has no cap on rows or classes, so a difference mixes the model and the caps where v2's 10,000 rows bind (`letter`, `gas-drift`, `mimic-wide`). A robustness check of the study's conclusion, not new evidence for it.

- v3.5 items: 27 of 27 whole. FAILED: none.
- Left out of both versions: none.

## Stands or changes

**CHANGES**: 1 of 8 lines keep their call (or their Nadeau-Bengio 1/4 word, where the study makes no call). Lines TabPFN does not enter are not listed, except E261's P1 and P3, which cannot move.

| study | line | TabPFN v2 | TabPFN v3.5 | result |
|---|---|---|---|---|
| E251 | biodeg_probit_20nan − biodeg_20nan, B2's rank by abs. shift, with TabPFN | 2, neither; B2 0.0563, TabPFN 0.0746 (rank 3) | 3, neither; B2 0.0563, TabPFN 0.0388 (rank 1) | **changes** |
| E251 | vehicle_probit_20nan − vehicle_20nan, B2's rank by abs. shift, with TabPFN | 1, neither; B2 0.0553, TabPFN 0.0677 (rank 5) | 2, neither; B2 0.0553, TabPFN 0.0444 (rank 1) | **changes** |
| E251 | biodeg_probit0p25_60nan − biodeg_60nan, B2's rank by abs. shift, with TabPFN | 3, neither; B2 0.1322, TabPFN 0.1230 (rank 1) (not in the published ranking) | 3, neither; B2 0.1322, TabPFN 0.1030 (rank 1) | stands |
| E251 | biodeg_probit_60nan − biodeg_60nan, B2's rank by abs. shift, with TabPFN | 2, neither; B2 0.2068, TabPFN 0.2053 (rank 1) (not in the published ranking) | 2, behind; B2 0.2068, TabPFN 0.1613 (rank 1) | **changes** |
| E251 | biodeg_probit1p0_60nan − biodeg_60nan, B2's rank by abs. shift, with TabPFN | 2, neither; B2 0.3257, TabPFN 0.3127 (rank 1) (not in the published ranking) | 2, behind; B2 0.3257, TabPFN 0.2886 (rank 1) | **changes** |
| E251 | biodeg_probit2p0_60nan − biodeg_60nan, B2's rank by abs. shift, with TabPFN | 2, neither; B2 0.5177, TabPFN 0.4929 (rank 1) (not in the published ranking) | 2, behind; B2 0.5177, TabPFN 0.4805 (rank 1) | **changes** |
| E251 | biodeg_probit_20nan, B2 against TabPFN | none; -9.4% | worse; +17.7% | **changes** |
| E251 | vehicle_probit_20nan, B2 against TabPFN | none; +0.6% | worse; +44.0% | **changes** |

## E251, the signed bias under self-masking (without `kc2` and `spambase`, not run with v3.5; the slope's pairs beside the others): v3.5's tables, by the study's own reader (v2's: `docs/reports/e251-mnar-bias-more-pairs.md`)

#### 1.2 Beside, no call: the ranking with TabPFN v3.5 added

| MNAR − MCAR | best of all | B2's rank | B2 abs. mean shift | best's | B2 − best, sign-oriented folds [NB 1/4] | NB 1/4 | NB 2/7 | old t | behind which (NB 1/4) |
|---|---|---|---|---|---|---|---|---|---|
| biodeg_probit_20nan − biodeg_20nan | TabPFN v3.5 | 3 | 0.0563 | 0.0388 | +0.0175 [-0.0100, +0.0449] | neither | neither | behind | - |
| vehicle_probit_20nan − vehicle_20nan | TabPFN v3.5 | 2 | 0.0553 | 0.0444 | +0.0109 [-0.0152, +0.0370] | neither | neither | neither | - |
| biodeg_probit0p25_60nan − biodeg_60nan | TabPFN v3.5 | 3 | 0.1322 | 0.1030 | +0.0292 [-0.0050, +0.0634] | neither | neither | behind | - |
| biodeg_probit_60nan − biodeg_60nan | TabPFN v3.5 | 2 | 0.2068 | 0.1613 | +0.0455 [+0.0117, +0.0792] | behind | behind | behind | TabPFN v3.5 |
| biodeg_probit1p0_60nan − biodeg_60nan | TabPFN v3.5 | 2 | 0.3257 | 0.2886 | +0.0371 [+0.0023, +0.0719] | behind | behind | behind | TabPFN v3.5 |
| biodeg_probit2p0_60nan − biodeg_60nan | TabPFN v3.5 | 2 | 0.5177 | 0.4805 | +0.0371 [+0.0079, +0.0663] | behind | behind | behind | TabPFN v3.5 |

### 2. Every method, per pair

Bias = fill − truth, negative below the truth. Columns below the truth: the share of columns whose fills average below it, mean over folds.

#### biodeg_probit_20nan − biodeg_20nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TabPFN v3.5 | 15 | -0.0388 | 0.0388 | -0.0285 | -0.0673 | +0.0175 [-0.0100, +0.0449] | -0.0428 (1) | 59% | 70% |
| 2 | ICE | 15 | -0.0545 | 0.0545 | +0.0355 | -0.0190 | +0.0018 [-0.0372, +0.0408] | -0.0527 (2) | 36% | 55% |
| 3 | B2 | 15 | -0.0563 | 0.0563 | -0.0371 | -0.0934 | - | -0.0607 (3) | 60% | 77% |
| 4 | HGB | 15 | -0.0788 | 0.0788 | -0.0077 | -0.0865 | -0.0225 [-0.0539, +0.0089] | -0.0821 (4) | 45% | 75% |
| 5 | LightGBM | 15 | -0.0804 | 0.0804 | -0.0078 | -0.0883 | -0.0241 [-0.0555, +0.0072] | -0.0839 (5) | 47% | 75% |
| 6 | SoftImpute | 15 | -0.0892 | 0.0892 | +0.0608 | -0.0284 | -0.0329 [-0.0726, +0.0067] | -0.0850 (6) | 33% | 59% |
| 7 | missForest | 15 | -0.0952 | 0.0952 | -0.0082 | -0.1034 | -0.0389 [-0.0704, -0.0074] | -0.0991 (7) | 47% | 80% |
| 8 | kNN-5 | 15 | -0.1343 | 0.1343 | -0.0683 | -0.2026 | -0.0780 [-0.1043, -0.0518] | -0.1450 (9) | 68% | 91% |
| 9 | condexp | 15 | -0.1365 | 0.1365 | +0.0360 | -0.1004 | -0.0802 [-0.1090, -0.0513] | -0.1401 (8) | 35% | 74% |
| 10 | kNN-10 | 15 | -0.1560 | 0.1560 | -0.0788 | -0.2347 | -0.0997 [-0.1282, -0.0711] | -0.1684 (10) | 71% | 94% |
| 11 | mean/mode | 15 | -0.2809 | 0.2809 | -0.0168 | -0.2977 | -0.2246 [-0.2653, -0.1840] | -0.2955 (11) | 47% | 91% |

#### vehicle_probit_20nan − vehicle_20nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TabPFN v3.5 | 15 | -0.0444 | 0.0444 | -0.0124 | -0.0568 | +0.0109 [-0.0152, +0.0370] | -0.0461 (1) | 60% | 74% |
| 2 | B2 | 15 | -0.0553 | 0.0553 | -0.0269 | -0.0822 | - | -0.0583 (2) | 61% | 69% |
| 3 | LightGBM | 15 | -0.0656 | 0.0656 | -0.0175 | -0.0832 | -0.0103 [-0.0471, +0.0264] | -0.0682 (3) | 55% | 72% |
| 4 | ICE | 15 | -0.0664 | 0.0664 | -0.0127 | -0.0791 | -0.0110 [-0.0517, +0.0297] | -0.0693 (5) | 54% | 83% |
| 5 | HGB | 15 | -0.0664 | 0.0664 | -0.0164 | -0.0828 | -0.0111 [-0.0443, +0.0222] | -0.0690 (4) | 55% | 76% |
| 6 | missForest | 15 | -0.0756 | 0.0756 | -0.0174 | -0.0930 | -0.0203 [-0.0518, +0.0113] | -0.0788 (6) | 51% | 77% |
| 7 | kNN-5 | 15 | -0.0843 | 0.0843 | -0.0289 | -0.1132 | -0.0290 [-0.0615, +0.0036] | -0.0882 (7) | 56% | 85% |
| 8 | kNN-10 | 15 | -0.0932 | 0.0932 | -0.0282 | -0.1214 | -0.0379 [-0.0719, -0.0038] | -0.0975 (9) | 57% | 88% |
| 9 | SoftImpute | 15 | -0.0936 | 0.0936 | +0.0047 | -0.0889 | -0.0383 [-0.0873, +0.0108] | -0.0968 (8) | 51% | 86% |
| 10 | condexp | 15 | -0.1144 | 0.1144 | -0.0127 | -0.1271 | -0.0590 [-0.0946, -0.0235] | -0.1185 (10) | 53% | 91% |
| 11 | mean/mode | 15 | -0.3524 | 0.3524 | -0.0337 | -0.3861 | -0.2971 [-0.3444, -0.2498] | -0.3624 (11) | 54% | 99% |

#### biodeg_probit0p25_60nan − biodeg_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TabPFN v3.5 | 15 | -0.1030 | 0.1030 | -0.0274 | -0.1304 | +0.0292 [-0.0050, +0.0634] | -0.1469 (1) | 62% | 94% |
| 2 | kNN-5 | 15 | -0.1280 | 0.1280 | -0.0507 | -0.1787 | +0.0042 [-0.0319, +0.0404] | -0.1772 (2) | 67% | 92% |
| 3 | B2 | 15 | -0.1322 | 0.1322 | -0.0471 | -0.1793 | - | -0.1842 (3) | 68% | 94% |
| 4 | kNN-10 | 15 | -0.1342 | 0.1342 | -0.0577 | -0.1919 | -0.0020 [-0.0349, +0.0309] | -0.1857 (4) | 70% | 95% |
| 5 | HGB | 15 | -0.1539 | 0.1539 | +0.0246 | -0.1294 | -0.0217 [-0.0577, +0.0143] | -0.1920 (5) | 41% | 89% |
| 6 | LightGBM | 15 | -0.1544 | 0.1544 | +0.0255 | -0.1289 | -0.0222 [-0.0573, +0.0129] | -0.1923 (6) | 39% | 89% |
| 7 | missForest | 15 | -0.1629 | 0.1629 | +0.0068 | -0.1561 | -0.0307 [-0.0722, +0.0108] | -0.2058 (9) | 47% | 95% |
| 8 | ICE | 15 | -0.1655 | 0.1655 | +0.0324 | -0.1331 | -0.0333 [-0.0747, +0.0081] | -0.1945 (7) | 38% | 87% |
| 9 | condexp | 15 | -0.1769 | 0.1769 | +0.0611 | -0.1158 | -0.0447 [-0.0787, -0.0107] | -0.2029 (8) | 33% | 84% |
| 10 | mean/mode | 15 | -0.2166 | 0.2166 | -0.0102 | -0.2268 | -0.0843 [-0.1185, -0.0502] | -0.2655 (11) | 50% | 98% |
| 11 | SoftImpute | 15 | -0.2199 | 0.2199 | +0.1888 | -0.0312 | -0.0877 [-0.1313, -0.0442] | -0.2161 (10) | 16% | 58% |

#### biodeg_probit_60nan − biodeg_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TabPFN v3.5 | 15 | -0.1613 | 0.1613 | -0.0274 | -0.1887 | +0.0455 [+0.0117, +0.0792] | -0.2437 (1) | 62% | 96% |
| 2 | B2 | 15 | -0.2068 | 0.2068 | -0.0471 | -0.2539 | - | -0.2984 (2) | 68% | 98% |
| 3 | missForest | 15 | -0.2299 | 0.2299 | +0.0068 | -0.2231 | -0.0231 [-0.0589, +0.0126] | -0.3097 (3) | 47% | 97% |
| 4 | HGB | 15 | -0.2362 | 0.2362 | +0.0246 | -0.2116 | -0.0294 [-0.0641, +0.0053] | -0.3104 (4) | 41% | 96% |
| 5 | LightGBM | 15 | -0.2365 | 0.2365 | +0.0255 | -0.2110 | -0.0297 [-0.0662, +0.0067] | -0.3105 (5) | 39% | 96% |
| 6 | kNN-5 | 15 | -0.2372 | 0.2372 | -0.0507 | -0.2879 | -0.0304 [-0.0747, +0.0139] | -0.3280 (6) | 67% | 96% |
| 7 | kNN-10 | 15 | -0.2388 | 0.2388 | -0.0577 | -0.2965 | -0.0320 [-0.0717, +0.0077] | -0.3322 (8) | 70% | 97% |
| 8 | ICE | 15 | -0.2624 | 0.2624 | +0.0324 | -0.2300 | -0.0557 [-0.1045, -0.0068] | -0.3308 (7) | 38% | 93% |
| 9 | condexp | 15 | -0.2861 | 0.2861 | +0.0611 | -0.2250 | -0.0793 [-0.1086, -0.0500] | -0.3522 (10) | 33% | 92% |
| 10 | SoftImpute | 15 | -0.3166 | 0.3166 | +0.1888 | -0.1278 | -0.1098 [-0.1500, -0.0696] | -0.3392 (9) | 16% | 76% |
| 11 | mean/mode | 15 | -0.3540 | 0.3540 | -0.0102 | -0.3643 | -0.1473 [-0.1835, -0.1110] | -0.4518 (11) | 50% | 98% |

#### biodeg_probit1p0_60nan − biodeg_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TabPFN v3.5 | 15 | -0.2886 | 0.2886 | -0.0274 | -0.3160 | +0.0371 [+0.0023, +0.0719] | -0.4991 (1) | 62% | 100% |
| 2 | B2 | 15 | -0.3257 | 0.3257 | -0.0471 | -0.3728 | - | -0.5569 (2) | 68% | 100% |
| 3 | LightGBM | 15 | -0.3682 | 0.3682 | +0.0255 | -0.3427 | -0.0424 [-0.0783, -0.0066] | -0.5704 (3) | 39% | 99% |
| 4 | HGB | 15 | -0.3682 | 0.3682 | +0.0246 | -0.3437 | -0.0425 [-0.0776, -0.0074] | -0.5709 (4) | 41% | 99% |
| 5 | missForest | 15 | -0.3884 | 0.3884 | +0.0068 | -0.3816 | -0.0627 [-0.0977, -0.0277] | -0.6154 (5) | 47% | 99% |
| 6 | kNN-5 | 15 | -0.4002 | 0.4002 | -0.0507 | -0.4509 | -0.0744 [-0.1203, -0.0286] | -0.6319 (6) | 67% | 99% |
| 7 | kNN-10 | 15 | -0.4033 | 0.4033 | -0.0577 | -0.4610 | -0.0775 [-0.1176, -0.0375] | -0.6414 (7) | 70% | 99% |
| 8 | ICE | 15 | -0.4445 | 0.4445 | +0.0324 | -0.4121 | -0.1188 [-0.1661, -0.0714] | -0.6573 (8) | 38% | 98% |
| 9 | condexp | 15 | -0.4855 | 0.4855 | +0.0611 | -0.4245 | -0.1598 [-0.1957, -0.1239] | -0.7041 (9) | 33% | 98% |
| 10 | SoftImpute | 15 | -0.5592 | 0.5592 | +0.1888 | -0.3704 | -0.2334 [-0.2808, -0.1861] | -0.7315 (10) | 16% | 95% |
| 11 | mean/mode | 15 | -0.5649 | 0.5649 | -0.0102 | -0.5752 | -0.2392 [-0.2790, -0.1994] | -0.8337 (11) | 50% | 99% |

#### biodeg_probit2p0_60nan − biodeg_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TabPFN v3.5 | 15 | -0.4805 | 0.4805 | -0.0274 | -0.5079 | +0.0371 [+0.0079, +0.0663] | -1.4234 (1) | 62% | 100% |
| 2 | B2 | 15 | -0.5177 | 0.5177 | -0.0471 | -0.5648 | - | -1.4942 (4) | 68% | 99% |
| 3 | LightGBM | 15 | -0.5433 | 0.5433 | +0.0255 | -0.5178 | -0.0257 [-0.0580, +0.0067] | -1.4583 (2) | 39% | 99% |
| 4 | HGB | 15 | -0.5437 | 0.5437 | +0.0246 | -0.5192 | -0.0261 [-0.0587, +0.0066] | -1.4605 (3) | 41% | 99% |
| 5 | missForest | 15 | -0.6138 | 0.6138 | +0.0068 | -0.6070 | -0.0961 [-0.1329, -0.0593] | -1.6149 (5) | 47% | 100% |
| 6 | kNN-5 | 15 | -0.6442 | 0.6442 | -0.0507 | -0.6949 | -0.1266 [-0.1657, -0.0874] | -1.6744 (7) | 67% | 98% |
| 7 | kNN-10 | 15 | -0.6471 | 0.6471 | -0.0577 | -0.7049 | -0.1295 [-0.1649, -0.0941] | -1.6896 (8) | 70% | 99% |
| 8 | ICE | 15 | -0.6663 | 0.6663 | +0.0324 | -0.6339 | -0.1487 [-0.1883, -0.1091] | -1.6440 (6) | 38% | 97% |
| 9 | condexp | 15 | -0.7449 | 0.7449 | +0.0611 | -0.6838 | -0.2272 [-0.2604, -0.1940] | -1.7759 (9) | 33% | 98% |
| 10 | mean/mode | 15 | -0.7873 | 0.7873 | -0.0102 | -0.7975 | -0.2696 [-0.3049, -0.2342] | -1.8913 (11) | 50% | 100% |
| 11 | SoftImpute | 15 | -0.8313 | 0.8313 | +0.1888 | -0.6425 | -0.3136 [-0.3444, -0.2829] | -1.8117 (10) | 16% | 95% |

#### B2 against TabPFN v3.5

| variant | folds | B2 | TabPFN v3.5 | gap | B2 − opponent [NB 1/4] | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| biodeg_probit_20nan | 15 | 0.6231 | 0.5295 | +17.7% | +0.0935 [+0.0315, +0.1556] | worse | worse | worse |
| vehicle_probit_20nan | 15 | 0.4801 | 0.3334 | +44.0% | +0.1467 [+0.0631, +0.2302] | worse | worse | worse |

Descriptive, no call: better / none / worse 0 / 0 / 2.
