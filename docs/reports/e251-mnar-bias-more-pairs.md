# E251 · X31 (S4): the MNAR bias on five more pairs, and the slope (ticket 125)

Read 2026-12-23 11:38 GMT-3 from commit `d6d50f4f9dd4689bff426c8e7267c24c0f9f1e08`, command `scripts/explore/e244_read.py s4 read`, 12 processes.

`kc2` and `spambase` are exploration tables (B2's parts were chosen on them): three of the five pairs are not held out. ReMasker and MaCoDE were not run on the new variants, so the second ranking adds TabPFN v2 only. The slope's 0.5 point is E244's `biodeg` pair.

## Coverage

| method | records (items found / expected) | fills (items with 5 folds / expected) |
|---|---|---|
| B2 (`e236-b2-b2`, `e237-b3-b2`, `e251-b2`) | 45 / 45 | ledgers |
| mean/mode | 45 / 45 | computed |
| kNN-5 | 45 / 45 | 45 / 45 |
| kNN-10 | 45 / 45 | 45 / 45 |
| HGB | 45 / 45 | 45 / 45 |
| LightGBM | 45 / 45 | 45 / 45 |
| missForest | 45 / 45 | 45 / 45 |
| ICE | 45 / 45 | 45 / 45 |
| SoftImpute | 45 / 45 | 45 / 45 |
| condexp | 45 / 45 | 45 / 45 |
| TabPFN v2 | 45 / 45 | 45 / 45 |

## Gate: fills against B2's ledger and the frozen records

Items: (method, variant, seed). Excluded items leave that method's shifts, which then rest on fewer fold pairs.

| method | ok | flagged | excluded |
|---|---|---|---|
| B2 | 45 | 0 | 0 |
| mean/mode | 45 | 0 | 0 |
| kNN-5 | 26 | 19 | 0 |
| kNN-10 | 27 | 18 | 0 |
| HGB | 45 | 0 | 0 |
| LightGBM | 45 | 0 | 0 |
| missForest | 45 | 0 | 0 |
| ICE | 45 | 0 | 0 |
| SoftImpute | 45 | 0 | 0 |
| condexp | 45 | 0 | 0 |
| TabPFN v2 | 45 | 0 | 0 |

| method | item | verdict | max drift | reason |
|---|---|---|---|---|
| kNN-5 | kc2_probit_60nan_s7001 | flagged | 1.55e-04 | — |
| kNN-10 | kc2_probit_60nan_s7001 | flagged | 5.63e-06 | — |
| kNN-5 | kc2_probit_60nan_s7002 | flagged | 3.46e-04 | — |
| kNN-5 | kc2_probit_60nan_s7003 | flagged | 1.30e-04 | — |
| kNN-10 | kc2_probit_60nan_s7003 | flagged | 1.15e-06 | — |
| kNN-5 | kc2_60nan_s7001 | flagged | 6.02e-04 | — |
| kNN-10 | kc2_60nan_s7001 | flagged | 2.13e-04 | — |
| kNN-5 | kc2_60nan_s7002 | flagged | 5.12e-04 | — |
| kNN-10 | kc2_60nan_s7002 | flagged | 8.61e-04 | — |
| kNN-5 | spambase_probit_60nan_s7001 | flagged | 1.34e-05 | — |
| kNN-10 | spambase_probit_60nan_s7001 | flagged | 5.88e-05 | — |
| kNN-5 | spambase_probit_60nan_s7002 | flagged | 7.41e-06 | — |
| kNN-10 | spambase_probit_60nan_s7002 | flagged | 8.81e-06 | — |
| kNN-5 | spambase_probit_60nan_s7003 | flagged | 9.75e-05 | — |
| kNN-10 | spambase_probit_60nan_s7003 | flagged | 3.76e-05 | — |
| kNN-5 | spambase_60nan_s7001 | flagged | 7.87e-05 | — |
| kNN-10 | spambase_60nan_s7001 | flagged | 9.28e-06 | — |
| kNN-5 | spambase_60nan_s7002 | flagged | 6.04e-05 | — |
| kNN-10 | spambase_60nan_s7002 | flagged | 2.37e-05 | — |
| kNN-5 | spambase_60nan_s7003 | flagged | 5.71e-05 | — |
| kNN-10 | spambase_60nan_s7003 | flagged | 2.79e-05 | — |
| kNN-5 | biodeg_probit0p25_60nan_s7002 | flagged | 1.16e-04 | — |
| kNN-10 | biodeg_probit0p25_60nan_s7002 | flagged | 9.41e-05 | — |
| kNN-5 | biodeg_probit0p25_60nan_s7003 | flagged | 5.90e-05 | — |
| kNN-10 | biodeg_probit0p25_60nan_s7003 | flagged | 3.10e-05 | — |
| kNN-5 | biodeg_probit1p0_60nan_s7001 | flagged | 2.25e-05 | — |
| kNN-10 | biodeg_probit1p0_60nan_s7001 | flagged | 1.72e-06 | — |
| kNN-5 | biodeg_probit1p0_60nan_s7002 | flagged | 5.20e-05 | — |
| kNN-10 | biodeg_probit1p0_60nan_s7002 | flagged | 2.64e-05 | — |
| kNN-5 | biodeg_probit1p0_60nan_s7003 | flagged | 8.97e-05 | — |
| kNN-10 | biodeg_probit1p0_60nan_s7003 | flagged | 2.81e-05 | — |
| kNN-5 | biodeg_probit2p0_60nan_s7001 | flagged | 1.42e-04 | — |
| kNN-10 | biodeg_probit2p0_60nan_s7001 | flagged | 5.97e-05 | — |
| kNN-5 | biodeg_probit2p0_60nan_s7002 | flagged | 6.47e-04 | — |
| kNN-10 | biodeg_probit2p0_60nan_s7002 | flagged | 2.99e-04 | — |
| kNN-5 | biodeg_probit2p0_60nan_s7003 | flagged | 2.03e-04 | — |
| kNN-10 | biodeg_probit2p0_60nan_s7003 | flagged | 1.32e-04 | — |

Folds: each MNAR variant and its MCAR partner have the same training and test rows and the same divisor on every seed and fold.

## 1. Primary: B2 and the nine classics, 5 pairs

Shift in the complete table's training-row standard deviations; rank 1 moves least. Each method's fold shifts are multiplied by the sign of its own mean. Separated: B2 is first and its interval against the second-ranked method lies below 0. Behind: some opponent ranked ahead of B2 has an interval above 0. The calls use NB 1/4; NB 2/7 and the older t rule carry none.

| MNAR − MCAR | best of classics | B2's rank | B2 abs. mean shift | best's | B2 − best, sign-oriented folds [NB 1/4] | NB 1/4 | NB 2/7 | old t | behind which (NB 1/4) |
|---|---|---|---|---|---|---|---|---|---|
| biodeg_probit_20nan − biodeg_20nan | ICE | 2 | 0.0563 | 0.0545 | +0.0018 [-0.0372, +0.0408] | neither | neither | neither | — |
| vehicle_probit_20nan − vehicle_20nan | LightGBM | 1 | 0.0553 | 0.0656 | -0.0103 [-0.0471, +0.0264] | neither | neither | neither | — |
| kc2_probit_20nan − kc2_20nan | missForest | 1 | 0.0409 | 0.0668 | -0.0260 [-0.1113, +0.0593] | neither | neither | neither | — |
| kc2_probit_60nan − kc2_60nan | kNN-5 | 1 | 0.0997 | 0.1026 | -0.0029 [-0.0645, +0.0587] | neither | neither | neither | — |
| spambase_probit_60nan − spambase_60nan | HGB | 1 | 0.1642 | 0.1806 | -0.0164 [-0.0328, +0.0000] | neither | neither | separated | — |

- **Call (NB 1/4): MIXED, first on 4, separated on 0, behind on 0 of 5**
- Rule: supported if first on at least 4 and separated on at least 2; refuted if behind on at least 2; mixed otherwise.

### 1.1 Beside, no call: the older unit (each variant's own fold scaler; E45, E46)

| MNAR − MCAR | best of classics | B2's rank | B2 abs. mean shift | best's | B2 − best, sign-oriented folds [NB 1/4] | NB 1/4 | NB 2/7 | old t | behind which (NB 1/4) |
|---|---|---|---|---|---|---|---|---|---|
| biodeg_probit_20nan − biodeg_20nan | ICE | 2 | 0.0607 | 0.0527 | +0.0080 [-0.0331, +0.0490] | neither | neither | neither | — |
| vehicle_probit_20nan − vehicle_20nan | LightGBM | 1 | 0.0583 | 0.0682 | -0.0099 [-0.0477, +0.0278] | neither | neither | neither | — |
| kc2_probit_20nan − kc2_20nan | missForest | 1 | 0.0459 | 0.0726 | -0.0266 [-0.1171, +0.0639] | neither | neither | neither | — |
| kc2_probit_60nan − kc2_60nan | SoftImpute | 1 | 0.2262 | 0.2657 | -0.0395 [-0.1204, +0.0414] | neither | neither | separated | — |
| spambase_probit_60nan − spambase_60nan | ICE | 4 | 0.2842 | 0.2812 | +0.0029 [-0.0204, +0.0262] | neither | neither | neither | — |

No call: first on 3, separated on 0, behind on 0 of 5.

### 1.2 Beside, no call: the ranking with TabPFN v2 added

| MNAR − MCAR | best of all | B2's rank | B2 abs. mean shift | best's | B2 − best, sign-oriented folds [NB 1/4] | NB 1/4 | NB 2/7 | old t | behind which (NB 1/4) |
|---|---|---|---|---|---|---|---|---|---|
| biodeg_probit_20nan − biodeg_20nan | ICE | 2 | 0.0563 | 0.0545 | +0.0018 [-0.0372, +0.0408] | neither | neither | neither | — |
| vehicle_probit_20nan − vehicle_20nan | LightGBM | 1 | 0.0553 | 0.0656 | -0.0103 [-0.0471, +0.0264] | neither | neither | neither | — |
| kc2_probit_20nan − kc2_20nan | TabPFN v2 | 1 | 0.0409 | 0.0561 | -0.0153 [-0.0820, +0.0514] | neither | neither | neither | — |
| kc2_probit_60nan − kc2_60nan | kNN-5 | 1 | 0.0997 | 0.1026 | -0.0029 [-0.0645, +0.0587] | neither | neither | neither | — |
| spambase_probit_60nan − spambase_60nan | TabPFN v2 | 2 | 0.1642 | 0.1219 | +0.0423 [+0.0250, +0.0595] | behind | behind | behind | TabPFN v2 |

No call: first on 3, separated on 0, behind on 1 of 5.

## 2. Every method, per pair

Bias = fill − truth, negative below the truth. Columns below the truth: the share of columns whose fills average below it, mean over folds.

### biodeg_probit_20nan − biodeg_20nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ICE | 15 | -0.0545 | 0.0545 | +0.0355 | -0.0190 | +0.0018 [-0.0372, +0.0408] | -0.0527 (1) | 36% | 55% |
| 2 | B2 | 15 | -0.0563 | 0.0563 | -0.0371 | -0.0934 | — | -0.0607 (2) | 60% | 77% |
| 3 | TabPFN v2 | 15 | -0.0746 | 0.0746 | -0.0538 | -0.1284 | -0.0183 [-0.0491, +0.0126] | -0.0823 (4) | 64% | 87% |
| 4 | HGB | 15 | -0.0788 | 0.0788 | -0.0077 | -0.0865 | -0.0225 [-0.0539, +0.0089] | -0.0821 (3) | 45% | 75% |
| 5 | LightGBM | 15 | -0.0804 | 0.0804 | -0.0078 | -0.0883 | -0.0241 [-0.0555, +0.0072] | -0.0839 (5) | 47% | 75% |
| 6 | SoftImpute | 15 | -0.0892 | 0.0892 | +0.0608 | -0.0284 | -0.0329 [-0.0726, +0.0067] | -0.0850 (6) | 33% | 59% |
| 7 | missForest | 15 | -0.0952 | 0.0952 | -0.0082 | -0.1034 | -0.0389 [-0.0704, -0.0074] | -0.0991 (7) | 47% | 80% |
| 8 | kNN-5 | 15 | -0.1343 | 0.1343 | -0.0683 | -0.2026 | -0.0780 [-0.1043, -0.0518] | -0.1450 (9) | 68% | 91% |
| 9 | condexp | 15 | -0.1365 | 0.1365 | +0.0360 | -0.1004 | -0.0802 [-0.1090, -0.0513] | -0.1401 (8) | 35% | 74% |
| 10 | kNN-10 | 15 | -0.1560 | 0.1560 | -0.0788 | -0.2347 | -0.0997 [-0.1282, -0.0711] | -0.1684 (10) | 71% | 94% |
| 11 | mean/mode | 15 | -0.2809 | 0.2809 | -0.0168 | -0.2977 | -0.2246 [-0.2653, -0.1840] | -0.2955 (11) | 47% | 91% |

### vehicle_probit_20nan − vehicle_20nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B2 | 15 | -0.0553 | 0.0553 | -0.0269 | -0.0822 | — | -0.0583 (1) | 61% | 69% |
| 2 | LightGBM | 15 | -0.0656 | 0.0656 | -0.0175 | -0.0832 | -0.0103 [-0.0471, +0.0264] | -0.0682 (2) | 55% | 72% |
| 3 | ICE | 15 | -0.0664 | 0.0664 | -0.0127 | -0.0791 | -0.0110 [-0.0517, +0.0297] | -0.0693 (4) | 54% | 83% |
| 4 | HGB | 15 | -0.0664 | 0.0664 | -0.0164 | -0.0828 | -0.0111 [-0.0443, +0.0222] | -0.0690 (3) | 55% | 76% |
| 5 | TabPFN v2 | 15 | -0.0677 | 0.0677 | -0.0266 | -0.0943 | -0.0124 [-0.0500, +0.0252] | -0.0710 (5) | 65% | 80% |
| 6 | missForest | 15 | -0.0756 | 0.0756 | -0.0174 | -0.0930 | -0.0203 [-0.0518, +0.0113] | -0.0788 (6) | 51% | 77% |
| 7 | kNN-5 | 15 | -0.0843 | 0.0843 | -0.0289 | -0.1132 | -0.0290 [-0.0615, +0.0036] | -0.0882 (7) | 56% | 85% |
| 8 | kNN-10 | 15 | -0.0932 | 0.0932 | -0.0282 | -0.1214 | -0.0379 [-0.0719, -0.0038] | -0.0975 (9) | 57% | 88% |
| 9 | SoftImpute | 15 | -0.0936 | 0.0936 | +0.0047 | -0.0889 | -0.0383 [-0.0873, +0.0108] | -0.0968 (8) | 51% | 86% |
| 10 | condexp | 15 | -0.1144 | 0.1144 | -0.0127 | -0.1271 | -0.0590 [-0.0946, -0.0235] | -0.1185 (10) | 53% | 91% |
| 11 | mean/mode | 15 | -0.3524 | 0.3524 | -0.0337 | -0.3861 | -0.2971 [-0.3444, -0.2498] | -0.3624 (11) | 54% | 99% |

### kc2_probit_20nan − kc2_20nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B2 | 15 | -0.0409 | 0.0409 | -0.0315 | -0.0724 | — | -0.0459 (1) | 57% | 60% |
| 2 | TabPFN v2 | 15 | -0.0561 | 0.0561 | -0.0382 | -0.0943 | -0.0153 [-0.0820, +0.0514] | -0.0598 (2) | 47% | 62% |
| 3 | missForest | 15 | -0.0668 | 0.0668 | -0.0113 | -0.0781 | -0.0260 [-0.1113, +0.0593] | -0.0726 (3) | 27% | 43% |
| 4 | ICE | 15 | -0.0699 | 0.0699 | -0.0255 | -0.0954 | -0.0290 [-0.1073, +0.0493] | -0.0765 (4) | 38% | 59% |
| 5 | LightGBM | 15 | -0.0749 | 0.0749 | +0.0108 | -0.0641 | -0.0340 [-0.1127, +0.0447] | -0.0797 (5) | 31% | 45% |
| 6 | condexp | 15 | -0.0787 | 0.0787 | +0.0274 | -0.0513 | -0.0378 [-0.1372, +0.0615] | -0.0817 (6) | 33% | 48% |
| 7 | HGB | 15 | -0.0795 | 0.0795 | +0.0126 | -0.0669 | -0.0386 [-0.1171, +0.0399] | -0.0840 (7) | 32% | 48% |
| 8 | SoftImpute | 15 | -0.0807 | 0.0807 | +0.0088 | -0.0719 | -0.0398 [-0.1094, +0.0298] | -0.0887 (8) | 32% | 53% |
| 9 | kNN-5 | 15 | -0.0828 | 0.0828 | -0.0801 | -0.1629 | -0.0420 [-0.1257, +0.0417] | -0.0913 (9) | 75% | 89% |
| 10 | kNN-10 | 15 | -0.0871 | 0.0871 | -0.0937 | -0.1808 | -0.0462 [-0.1319, +0.0394] | -0.0972 (10) | 79% | 91% |
| 11 | mean/mode | 15 | -0.1826 | 0.1826 | -0.0190 | -0.2016 | -0.1418 [-0.2653, -0.0182] | -0.1997 (11) | 37% | 62% |

### kc2_probit_60nan − kc2_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B2 | 15 | -0.0997 | 0.0997 | -0.0702 | -0.1699 | — | -0.2262 (1) | 69% | 81% |
| 2 | kNN-5 | 15 | -0.1026 | 0.1026 | -0.1628 | -0.2654 | -0.0029 [-0.0645, +0.0587] | -0.2976 (5) | 93% | 92% |
| 3 | kNN-10 | 15 | -0.1154 | 0.1154 | -0.1734 | -0.2888 | -0.0157 [-0.0719, +0.0405] | -0.3301 (8) | 95% | 95% |
| 4 | TabPFN v2 | 15 | -0.1318 | 0.1318 | -0.0718 | -0.2035 | -0.0321 [-0.0800, +0.0158] | -0.2797 (4) | 66% | 87% |
| 5 | missForest | 15 | -0.1367 | 0.1367 | -0.0356 | -0.1723 | -0.0370 [-0.0917, +0.0176] | -0.2780 (3) | 38% | 81% |
| 6 | SoftImpute | 15 | -0.1434 | 0.1434 | -0.0164 | -0.1598 | -0.0438 [-0.1020, +0.0144] | -0.2657 (2) | 39% | 74% |
| 7 | LightGBM | 15 | -0.1620 | 0.1620 | -0.0397 | -0.2017 | -0.0624 [-0.1376, +0.0129] | -0.3211 (6) | 44% | 82% |
| 8 | HGB | 15 | -0.1679 | 0.1679 | -0.0424 | -0.2103 | -0.0682 [-0.1463, +0.0099] | -0.3253 (7) | 46% | 83% |
| 9 | ICE | 15 | -0.1697 | 0.1697 | -0.0503 | -0.2200 | -0.0700 [-0.1292, -0.0108] | -0.3341 (9) | 46% | 90% |
| 10 | condexp | 15 | -0.1965 | 0.1965 | +0.0019 | -0.1946 | -0.0968 [-0.1546, -0.0390] | -0.3410 (10) | 34% | 83% |
| 11 | mean/mode | 15 | -0.2911 | 0.2911 | -0.0287 | -0.3198 | -0.1914 [-0.2428, -0.1401] | -0.5230 (11) | 36% | 94% |

### spambase_probit_60nan − spambase_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TabPFN v2 | 15 | -0.1219 | 0.1219 | -0.1445 | -0.2664 | +0.0423 [+0.0250, +0.0595] | -0.2805 (1) | 99% | 100% |
| 2 | B2 | 15 | -0.1642 | 0.1642 | -0.0300 | -0.1942 | — | -0.2842 (5) | 71% | 100% |
| 3 | HGB | 15 | -0.1806 | 0.1806 | +0.0305 | -0.1501 | -0.0164 [-0.0328, +0.0000] | -0.2814 (3) | 29% | 95% |
| 4 | LightGBM | 15 | -0.1813 | 0.1813 | +0.0317 | -0.1496 | -0.0171 [-0.0338, -0.0004] | -0.2818 (4) | 28% | 95% |
| 5 | kNN-10 | 15 | -0.1841 | 0.1841 | -0.0121 | -0.1961 | -0.0199 [-0.0430, +0.0033] | -0.3083 (8) | 56% | 97% |
| 6 | kNN-5 | 15 | -0.1875 | 0.1875 | -0.0049 | -0.1924 | -0.0233 [-0.0484, +0.0019] | -0.3097 (9) | 55% | 96% |
| 7 | ICE | 15 | -0.1878 | 0.1878 | +0.0496 | -0.1382 | -0.0236 [-0.0401, -0.0070] | -0.2812 (2) | 22% | 91% |
| 8 | condexp | 15 | -0.1910 | 0.1910 | +0.0179 | -0.1731 | -0.0268 [-0.0464, -0.0073] | -0.3037 (6) | 34% | 95% |
| 9 | mean/mode | 15 | -0.1915 | 0.1915 | -0.0058 | -0.1973 | -0.0273 [-0.0449, -0.0097] | -0.3152 (10) | 49% | 98% |
| 10 | missForest | 15 | -0.2000 | 0.2000 | +0.0434 | -0.1566 | -0.0358 [-0.0635, -0.0081] | -0.3041 (7) | 32% | 96% |
| 11 | SoftImpute | 15 | -0.2310 | 0.2310 | +0.1097 | -0.1212 | -0.0668 [-0.0943, -0.0392] | -0.3199 (11) | 5% | 86% |

## 3. Beside, no call: the shift along the slope on `biodeg_60nan`

| mean shift | slope 0.25 | slope 0.5 | slope 1 | slope 2 |
|---|---|---|---|---|
| B2 | -0.1322 | -0.2068 | -0.3257 | -0.5177 |
| mean/mode | -0.2166 | -0.3540 | -0.5649 | -0.7873 |
| kNN-5 | -0.1280 | -0.2372 | -0.4002 | -0.6442 |
| kNN-10 | -0.1342 | -0.2388 | -0.4033 | -0.6471 |
| HGB | -0.1539 | -0.2362 | -0.3682 | -0.5437 |
| LightGBM | -0.1544 | -0.2365 | -0.3682 | -0.5433 |
| missForest | -0.1629 | -0.2299 | -0.3884 | -0.6138 |
| ICE | -0.1655 | -0.2624 | -0.4445 | -0.6663 |
| SoftImpute | -0.2199 | -0.3166 | -0.5592 | -0.8313 |
| condexp | -0.1769 | -0.2861 | -0.4855 | -0.7449 |
| TabPFN v2 | -0.1230 | -0.2053 | -0.3127 | -0.4929 |
| B2's rank with the nine classics | 2 | 1 | 1 | 1 |
| B2 against the best classic | kNN-5, neither | missForest, neither | LightGBM, separated | LightGBM, neither |

### Slope 0.25: biodeg_probit0p25_60nan − biodeg_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TabPFN v2 | 15 | -0.1230 | 0.1230 | -0.0596 | -0.1826 | +0.0093 [-0.0291, +0.0476] | -0.1788 (2) | 68% | 97% |
| 2 | kNN-5 | 15 | -0.1280 | 0.1280 | -0.0507 | -0.1787 | +0.0042 [-0.0319, +0.0404] | -0.1772 (1) | 67% | 92% |
| 3 | B2 | 15 | -0.1322 | 0.1322 | -0.0471 | -0.1793 | — | -0.1842 (3) | 68% | 94% |
| 4 | kNN-10 | 15 | -0.1342 | 0.1342 | -0.0577 | -0.1919 | -0.0020 [-0.0349, +0.0309] | -0.1857 (4) | 70% | 95% |
| 5 | HGB | 15 | -0.1539 | 0.1539 | +0.0246 | -0.1294 | -0.0217 [-0.0577, +0.0143] | -0.1920 (5) | 41% | 89% |
| 6 | LightGBM | 15 | -0.1544 | 0.1544 | +0.0255 | -0.1289 | -0.0222 [-0.0573, +0.0129] | -0.1923 (6) | 39% | 89% |
| 7 | missForest | 15 | -0.1629 | 0.1629 | +0.0068 | -0.1561 | -0.0307 [-0.0722, +0.0108] | -0.2058 (9) | 47% | 95% |
| 8 | ICE | 15 | -0.1655 | 0.1655 | +0.0324 | -0.1331 | -0.0333 [-0.0747, +0.0081] | -0.1945 (7) | 38% | 87% |
| 9 | condexp | 15 | -0.1769 | 0.1769 | +0.0611 | -0.1158 | -0.0447 [-0.0787, -0.0107] | -0.2029 (8) | 33% | 84% |
| 10 | mean/mode | 15 | -0.2166 | 0.2166 | -0.0102 | -0.2268 | -0.0843 [-0.1185, -0.0502] | -0.2655 (11) | 50% | 98% |
| 11 | SoftImpute | 15 | -0.2199 | 0.2199 | +0.1888 | -0.0312 | -0.0877 [-0.1313, -0.0442] | -0.2161 (10) | 16% | 58% |

### Slope 0.5: biodeg_probit_60nan − biodeg_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TabPFN v2 | 15 | -0.2053 | 0.2053 | -0.0596 | -0.2649 | +0.0015 [-0.0389, +0.0419] | -0.3070 (2) | 68% | 99% |
| 2 | B2 | 15 | -0.2068 | 0.2068 | -0.0471 | -0.2539 | — | -0.2984 (1) | 68% | 98% |
| 3 | missForest | 15 | -0.2299 | 0.2299 | +0.0068 | -0.2231 | -0.0231 [-0.0589, +0.0126] | -0.3097 (3) | 47% | 97% |
| 4 | HGB | 15 | -0.2362 | 0.2362 | +0.0246 | -0.2116 | -0.0294 [-0.0641, +0.0053] | -0.3104 (4) | 41% | 96% |
| 5 | LightGBM | 15 | -0.2365 | 0.2365 | +0.0255 | -0.2110 | -0.0297 [-0.0662, +0.0067] | -0.3105 (5) | 39% | 96% |
| 6 | kNN-5 | 15 | -0.2372 | 0.2372 | -0.0507 | -0.2879 | -0.0304 [-0.0747, +0.0139] | -0.3280 (6) | 67% | 96% |
| 7 | kNN-10 | 15 | -0.2388 | 0.2388 | -0.0577 | -0.2965 | -0.0320 [-0.0717, +0.0077] | -0.3322 (8) | 70% | 97% |
| 8 | ICE | 15 | -0.2624 | 0.2624 | +0.0324 | -0.2300 | -0.0557 [-0.1045, -0.0068] | -0.3308 (7) | 38% | 93% |
| 9 | condexp | 15 | -0.2861 | 0.2861 | +0.0611 | -0.2250 | -0.0793 [-0.1086, -0.0500] | -0.3522 (10) | 33% | 92% |
| 10 | SoftImpute | 15 | -0.3166 | 0.3166 | +0.1888 | -0.1278 | -0.1098 [-0.1500, -0.0696] | -0.3392 (9) | 16% | 76% |
| 11 | mean/mode | 15 | -0.3540 | 0.3540 | -0.0102 | -0.3643 | -0.1473 [-0.1835, -0.1110] | -0.4518 (11) | 50% | 98% |

### Slope 1: biodeg_probit1p0_60nan − biodeg_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TabPFN v2 | 15 | -0.3127 | 0.3127 | -0.0596 | -0.3723 | +0.0131 [-0.0265, +0.0526] | -0.5507 (1) | 68% | 100% |
| 2 | B2 | 15 | -0.3257 | 0.3257 | -0.0471 | -0.3728 | — | -0.5569 (2) | 68% | 100% |
| 3 | LightGBM | 15 | -0.3682 | 0.3682 | +0.0255 | -0.3427 | -0.0424 [-0.0783, -0.0066] | -0.5704 (3) | 39% | 99% |
| 4 | HGB | 15 | -0.3682 | 0.3682 | +0.0246 | -0.3437 | -0.0425 [-0.0776, -0.0074] | -0.5709 (4) | 41% | 99% |
| 5 | missForest | 15 | -0.3884 | 0.3884 | +0.0068 | -0.3816 | -0.0627 [-0.0977, -0.0277] | -0.6154 (5) | 47% | 99% |
| 6 | kNN-5 | 15 | -0.4002 | 0.4002 | -0.0507 | -0.4509 | -0.0744 [-0.1203, -0.0286] | -0.6319 (6) | 67% | 99% |
| 7 | kNN-10 | 15 | -0.4033 | 0.4033 | -0.0577 | -0.4610 | -0.0775 [-0.1176, -0.0375] | -0.6414 (7) | 70% | 99% |
| 8 | ICE | 15 | -0.4445 | 0.4445 | +0.0324 | -0.4121 | -0.1188 [-0.1661, -0.0714] | -0.6573 (8) | 38% | 98% |
| 9 | condexp | 15 | -0.4855 | 0.4855 | +0.0611 | -0.4245 | -0.1598 [-0.1957, -0.1239] | -0.7041 (9) | 33% | 98% |
| 10 | SoftImpute | 15 | -0.5592 | 0.5592 | +0.1888 | -0.3704 | -0.2334 [-0.2808, -0.1861] | -0.7315 (10) | 16% | 95% |
| 11 | mean/mode | 15 | -0.5649 | 0.5649 | -0.0102 | -0.5752 | -0.2392 [-0.2790, -0.1994] | -0.8337 (11) | 50% | 99% |

### Slope 2: biodeg_probit2p0_60nan − biodeg_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TabPFN v2 | 15 | -0.4929 | 0.4929 | -0.0596 | -0.5526 | +0.0247 [-0.0063, +0.0558] | -1.4993 (4) | 68% | 100% |
| 2 | B2 | 15 | -0.5177 | 0.5177 | -0.0471 | -0.5648 | — | -1.4942 (3) | 68% | 99% |
| 3 | LightGBM | 15 | -0.5433 | 0.5433 | +0.0255 | -0.5178 | -0.0257 [-0.0580, +0.0067] | -1.4583 (1) | 39% | 99% |
| 4 | HGB | 15 | -0.5437 | 0.5437 | +0.0246 | -0.5192 | -0.0261 [-0.0587, +0.0066] | -1.4605 (2) | 41% | 99% |
| 5 | missForest | 15 | -0.6138 | 0.6138 | +0.0068 | -0.6070 | -0.0961 [-0.1329, -0.0593] | -1.6149 (5) | 47% | 100% |
| 6 | kNN-5 | 15 | -0.6442 | 0.6442 | -0.0507 | -0.6949 | -0.1266 [-0.1657, -0.0874] | -1.6744 (7) | 67% | 98% |
| 7 | kNN-10 | 15 | -0.6471 | 0.6471 | -0.0577 | -0.7049 | -0.1295 [-0.1649, -0.0941] | -1.6896 (8) | 70% | 99% |
| 8 | ICE | 15 | -0.6663 | 0.6663 | +0.0324 | -0.6339 | -0.1487 [-0.1883, -0.1091] | -1.6440 (6) | 38% | 97% |
| 9 | condexp | 15 | -0.7449 | 0.7449 | +0.0611 | -0.6838 | -0.2272 [-0.2604, -0.1940] | -1.7759 (9) | 33% | 98% |
| 10 | mean/mode | 15 | -0.7873 | 0.7873 | -0.0102 | -0.7975 | -0.2696 [-0.3049, -0.2342] | -1.8913 (11) | 50% | 100% |
| 11 | SoftImpute | 15 | -0.8313 | 0.8313 | +0.1888 | -0.6425 | -0.3136 [-0.3444, -0.2829] | -1.8117 (10) | 16% | 95% |

## 4. Secondary: B2 on `impute_score`, the 5 `probit` variants

Lower is better; gap = (B2 − opponent) / opponent of the means, negative means B2 ahead. `bar`: the best of mean/mode, kNN-5, kNN-10, HGB and LightGBM per run on its five-fold mean.

### B2 against bar

| variant | folds | B2 | bar | gap | B2 − opponent [NB 1/4] | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| biodeg_probit_20nan | 15 | 0.6231 | 0.6610 | -5.7% | -0.0379 [-0.0877, +0.0119] | none | none | better |
| vehicle_probit_20nan | 15 | 0.4801 | 0.5122 | -6.3% | -0.0321 [-0.1057, +0.0415] | none | none | none |
| kc2_probit_20nan | 15 | 0.4851 | 0.5888 | -17.6% | -0.1036 [-0.2694, +0.0622] | none | none | better |
| kc2_probit_60nan | 15 | 0.6724 | 0.8043 | -16.4% | -0.1318 [-0.1998, -0.0639] | better | better | better |
| spambase_probit_60nan | 15 | 0.9606 | 0.9788 | -1.9% | -0.0182 [-0.0329, -0.0036] | better | better | better |

- **Call, B2 against bar (NB 1/4): MIXED, better / none / worse 2 / 3 / 0**
- Rule: supported with better on at least half the variants and worse on at most 1; refuted with more worse than better; mixed otherwise.

### B2 against TabPFN v2

| variant | folds | B2 | TabPFN v2 | gap | B2 − opponent [NB 1/4] | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| biodeg_probit_20nan | 15 | 0.6231 | 0.6879 | -9.4% | -0.0649 [-0.1354, +0.0057] | none | none | better |
| vehicle_probit_20nan | 15 | 0.4801 | 0.4775 | +0.6% | +0.0026 [-0.0652, +0.0705] | none | none | none |
| kc2_probit_20nan | 15 | 0.4851 | 0.4844 | +0.2% | +0.0008 [-0.1007, +0.1023] | none | none | none |
| kc2_probit_60nan | 15 | 0.6724 | 0.7359 | -8.6% | -0.0635 [-0.1173, -0.0098] | better | better | better |
| spambase_probit_60nan | 15 | 0.9606 | 0.9964 | -3.6% | -0.0359 [-0.0594, -0.0124] | better | better | better |

Descriptive, no call: better / none / worse 2 / 3 / 0.
