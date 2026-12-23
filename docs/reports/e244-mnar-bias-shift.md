# E244 · X26 (S1): signed bias shift under MNAR (ticket 124)

Read 2026-12-23 02:51 GMT-3 from commit `e76d6b8cfb3dd1018976946434063f0deffcc9e1`, command `scripts/explore/e244_read.py s1 read`, 6 processes.

No table or seed is fresh: every score behind these fills was read in E236–E238; the shift was not computed for B2.

## Coverage

| method | records (items found / expected) | fills (items with 5 folds / expected) |
|---|---|---|
| B2 (`e236-b2-b2`, `e237-b3-b2`) | 24 / 24 | ledgers |
| mean/mode | 24 / 24 | computed |
| kNN-5 | 24 / 24 | 24 / 24 |
| kNN-10 | 24 / 24 | 24 / 24 |
| HGB | 24 / 24 | 24 / 24 |
| LightGBM | 24 / 24 | 24 / 24 |
| missForest | 24 / 24 | 24 / 24 |
| ICE | 24 / 24 | 24 / 24 |
| SoftImpute | 24 / 24 | 24 / 24 |
| condexp | 24 / 24 | 24 / 24 |
| TabPFN v2 | 24 / 24 | 24 / 24 |
| ReMasker | 24 / 24 | 24 / 24 |
| MaCoDE | 24 / 24 | 24 / 24 |

## Gate: fills against B2's ledger and the frozen records

Items: (method, variant, seed). Excluded items leave that method's shifts, which then rest on fewer fold pairs.

| method | ok | flagged | excluded |
|---|---|---|---|
| B2 | 24 | 0 | 0 |
| mean/mode | 24 | 0 | 0 |
| kNN-5 | 24 | 0 | 0 |
| kNN-10 | 24 | 0 | 0 |
| HGB | 24 | 0 | 0 |
| LightGBM | 24 | 0 | 0 |
| missForest | 24 | 0 | 0 |
| ICE | 24 | 0 | 0 |
| SoftImpute | 24 | 0 | 0 |
| condexp | 24 | 0 | 0 |
| TabPFN v2 | 24 | 0 | 0 |
| ReMasker | 24 | 0 | 0 |
| MaCoDE | 24 | 0 | 0 |

None flagged or excluded.

Folds: each MNAR variant and its MCAR partner have the same training and test rows and the same divisor on every seed and fold.

## 1. Primary: B2 and the nine classics, 4 pairs

Shift in the complete table's training-row standard deviations; rank 1 moves least. Each method's fold shifts are multiplied by the sign of its own mean. Separated: B2 is first and its interval against the second-ranked method lies below 0. Behind: some opponent ranked ahead of B2 has an interval above 0. The calls use NB 1/4; NB 2/7 and the older t rule carry none.

| MNAR − MCAR | best of classics | B2's rank | B2 abs. mean shift | best's | B2 − best, sign-oriented folds [NB 1/4] | NB 1/4 | NB 2/7 | old t | behind which (NB 1/4) |
|---|---|---|---|---|---|---|---|---|---|
| biodeg_probit_60nan − biodeg_60nan | missForest | 1 | 0.2068 | 0.2299 | -0.0231 [-0.0589, +0.0126] | neither | neither | separated | — |
| vehicle_probit_60nan − vehicle_60nan | missForest | 1 | 0.1394 | 0.1526 | -0.0132 [-0.0406, +0.0142] | neither | neither | separated | — |
| pendigits_probit_60nan − pendigits_60nan | HGB | 1 | 0.1579 | 0.2241 | -0.0662 [-0.0767, -0.0557] | separated | separated | separated | — |
| letter_probit_60nan − letter_60nan | LightGBM | 1 | 0.2667 | 0.2986 | -0.0319 [-0.0406, -0.0232] | separated | separated | separated | — |

- **Call (NB 1/4): SUPPORTED, first on 4, separated on 2, behind on 0 of 4**
- Rule: supported if first on at least 3 and separated on at least 2; refuted if behind on at least 2; mixed otherwise.

### 1.1 Beside, no call: the older unit (each variant's own fold scaler; E45, E46)

| MNAR − MCAR | best of classics | B2's rank | B2 abs. mean shift | best's | B2 − best, sign-oriented folds [NB 1/4] | NB 1/4 | NB 2/7 | old t | behind which (NB 1/4) |
|---|---|---|---|---|---|---|---|---|---|
| biodeg_probit_60nan − biodeg_60nan | missForest | 1 | 0.2984 | 0.3097 | -0.0113 [-0.0463, +0.0236] | neither | neither | neither | — |
| vehicle_probit_60nan − vehicle_60nan | missForest | 1 | 0.1626 | 0.1743 | -0.0117 [-0.0406, +0.0173] | neither | neither | neither | — |
| pendigits_probit_60nan − pendigits_60nan | LightGBM | 1 | 0.1621 | 0.2308 | -0.0687 [-0.0791, -0.0582] | separated | separated | separated | — |
| letter_probit_60nan − letter_60nan | LightGBM | 1 | 0.2799 | 0.3126 | -0.0327 [-0.0414, -0.0241] | separated | separated | separated | — |

No call: first on 4, separated on 2, behind on 0 of 4.

### 1.2 Beside, no call: the ranking with TabPFN v2, ReMasker and MaCoDE added

| MNAR − MCAR | best of all | B2's rank | B2 abs. mean shift | best's | B2 − best, sign-oriented folds [NB 1/4] | NB 1/4 | NB 2/7 | old t | behind which (NB 1/4) |
|---|---|---|---|---|---|---|---|---|---|
| biodeg_probit_60nan − biodeg_60nan | TabPFN v2 | 2 | 0.2068 | 0.2053 | +0.0015 [-0.0389, +0.0419] | neither | neither | neither | — |
| vehicle_probit_60nan − vehicle_60nan | TabPFN v2 | 1 | 0.1394 | 0.1411 | -0.0017 [-0.0241, +0.0207] | neither | neither | neither | — |
| pendigits_probit_60nan − pendigits_60nan | ReMasker | 1 | 0.1579 | 0.1950 | -0.0371 [-0.0491, -0.0251] | separated | separated | separated | — |
| letter_probit_60nan − letter_60nan | MaCoDE | 1 | 0.2667 | 0.2964 | -0.0297 [-0.0441, -0.0154] | separated | separated | separated | — |

No call: first on 3, separated on 2, behind on 0 of 4.

## 2. Every method, per pair

Bias = fill − truth, negative below the truth. Columns below the truth: the share of columns whose fills average below it, mean over folds.

### biodeg_probit_60nan − biodeg_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TabPFN v2 | 15 | -0.2053 | 0.2053 | -0.0596 | -0.2649 | +0.0015 [-0.0389, +0.0419] | -0.3070 (2) | 68% | 99% |
| 2 | B2 | 15 | -0.2068 | 0.2068 | -0.0471 | -0.2539 | — | -0.2984 (1) | 68% | 98% |
| 3 | missForest | 15 | -0.2299 | 0.2299 | +0.0068 | -0.2231 | -0.0231 [-0.0589, +0.0126] | -0.3097 (3) | 47% | 97% |
| 4 | HGB | 15 | -0.2362 | 0.2362 | +0.0246 | -0.2116 | -0.0294 [-0.0641, +0.0053] | -0.3104 (4) | 41% | 96% |
| 5 | LightGBM | 15 | -0.2365 | 0.2365 | +0.0255 | -0.2110 | -0.0297 [-0.0662, +0.0067] | -0.3105 (5) | 39% | 96% |
| 6 | kNN-5 | 15 | -0.2372 | 0.2372 | -0.0507 | -0.2879 | -0.0304 [-0.0747, +0.0139] | -0.3280 (6) | 67% | 96% |
| 7 | kNN-10 | 15 | -0.2388 | 0.2388 | -0.0577 | -0.2965 | -0.0320 [-0.0717, +0.0077] | -0.3322 (8) | 70% | 97% |
| 8 | MaCoDE | 15 | -0.2400 | 0.2400 | -0.0940 | -0.3340 | -0.0332 [-0.0683, +0.0019] | -0.3537 (11) | 76% | 99% |
| 9 | ICE | 15 | -0.2624 | 0.2624 | +0.0324 | -0.2300 | -0.0557 [-0.1045, -0.0068] | -0.3308 (7) | 38% | 93% |
| 10 | condexp | 15 | -0.2861 | 0.2861 | +0.0611 | -0.2250 | -0.0793 [-0.1086, -0.0500] | -0.3522 (10) | 33% | 92% |
| 11 | SoftImpute | 15 | -0.3166 | 0.3166 | +0.1888 | -0.1278 | -0.1098 [-0.1500, -0.0696] | -0.3392 (9) | 16% | 76% |
| 12 | mean/mode | 15 | -0.3540 | 0.3540 | -0.0102 | -0.3643 | -0.1473 [-0.1835, -0.1110] | -0.4518 (12) | 50% | 98% |
| 13 | ReMasker | 15 | -0.4624 | 0.4624 | +0.0415 | -0.4209 | -0.2556 [-0.3304, -0.1808] | -0.5671 (13) | 46% | 96% |

### vehicle_probit_60nan − vehicle_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B2 | 15 | -0.1394 | 0.1394 | -0.0371 | -0.1765 | — | -0.1626 (1) | 61% | 93% |
| 2 | TabPFN v2 | 15 | -0.1411 | 0.1411 | -0.0260 | -0.1671 | -0.0017 [-0.0241, +0.0207] | -0.1648 (2) | 57% | 95% |
| 3 | missForest | 15 | -0.1526 | 0.1526 | -0.0103 | -0.1629 | -0.0132 [-0.0406, +0.0142] | -0.1743 (3) | 50% | 94% |
| 4 | LightGBM | 15 | -0.1683 | 0.1683 | -0.0141 | -0.1824 | -0.0289 [-0.0589, +0.0011] | -0.1929 (4) | 50% | 97% |
| 5 | HGB | 15 | -0.1684 | 0.1684 | -0.0147 | -0.1831 | -0.0290 [-0.0557, -0.0024] | -0.1932 (5) | 53% | 96% |
| 6 | ICE | 15 | -0.2414 | 0.2414 | -0.0168 | -0.2582 | -0.1020 [-0.1362, -0.0678] | -0.2731 (6) | 55% | 100% |
| 7 | SoftImpute | 15 | -0.2559 | 0.2559 | -0.0085 | -0.2644 | -0.1165 [-0.1530, -0.0800] | -0.2855 (7) | 50% | 98% |
| 8 | ReMasker | 15 | -0.2648 | 0.2648 | +0.0022 | -0.2626 | -0.1254 [-0.1758, -0.0750] | -0.3071 (8) | 48% | 99% |
| 9 | MaCoDE | 15 | -0.2748 | 0.2748 | -0.0387 | -0.3135 | -0.1354 [-0.1770, -0.0939] | -0.3144 (9) | 62% | 100% |
| 10 | kNN-5 | 15 | -0.2938 | 0.2938 | -0.0195 | -0.3133 | -0.1544 [-0.1961, -0.1127] | -0.3297 (10) | 58% | 100% |
| 11 | kNN-10 | 15 | -0.2971 | 0.2971 | -0.0232 | -0.3203 | -0.1578 [-0.1934, -0.1221] | -0.3342 (11) | 59% | 100% |
| 12 | condexp | 15 | -0.3331 | 0.3331 | -0.0154 | -0.3486 | -0.1938 [-0.2267, -0.1608] | -0.3689 (12) | 53% | 98% |
| 13 | mean/mode | 15 | -0.5268 | 0.5268 | -0.0016 | -0.5284 | -0.3874 [-0.4348, -0.3399] | -0.5873 (13) | 50% | 100% |

### pendigits_probit_60nan − pendigits_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B2 | 15 | -0.1579 | 0.1579 | +0.0034 | -0.1545 | — | -0.1621 (1) | 46% | 100% |
| 2 | ReMasker | 15 | -0.1950 | 0.1950 | +0.0131 | -0.1819 | -0.0371 [-0.0491, -0.0251] | -0.1974 (2) | 32% | 100% |
| 3 | TabPFN v2 | 15 | -0.2148 | 0.2148 | +0.0124 | -0.2024 | -0.0569 [-0.0684, -0.0454] | -0.2230 (3) | 33% | 100% |
| 4 | HGB | 15 | -0.2241 | 0.2241 | +0.0078 | -0.2163 | -0.0662 [-0.0767, -0.0557] | -0.2308 (5) | 35% | 100% |
| 5 | LightGBM | 15 | -0.2242 | 0.2242 | +0.0079 | -0.2163 | -0.0662 [-0.0765, -0.0560] | -0.2308 (4) | 38% | 100% |
| 6 | missForest | 15 | -0.2366 | 0.2366 | -0.0008 | -0.2374 | -0.0787 [-0.0955, -0.0619] | -0.2494 (6) | 48% | 100% |
| 7 | MaCoDE | 15 | -0.2719 | 0.2719 | +0.0142 | -0.2577 | -0.1140 [-0.1268, -0.1012] | -0.2836 (7) | 40% | 100% |
| 8 | ICE | 15 | -0.3800 | 0.3800 | +0.0092 | -0.3708 | -0.2221 [-0.2389, -0.2053] | -0.3924 (8) | 37% | 100% |
| 9 | SoftImpute | 15 | -0.4145 | 0.4145 | +0.0064 | -0.4081 | -0.2566 [-0.3159, -0.1973] | -0.4256 (9) | 38% | 100% |
| 10 | kNN-5 | 15 | -0.4504 | 0.4504 | +0.0110 | -0.4394 | -0.2924 [-0.3063, -0.2785] | -0.4670 (10) | 35% | 100% |
| 11 | kNN-10 | 15 | -0.4554 | 0.4554 | +0.0109 | -0.4445 | -0.2975 [-0.3102, -0.2848] | -0.4728 (11) | 39% | 100% |
| 12 | condexp | 15 | -0.4983 | 0.4983 | +0.0100 | -0.4883 | -0.3404 [-0.3492, -0.3316] | -0.5191 (12) | 35% | 100% |
| 13 | mean/mode | 15 | -0.5939 | 0.5939 | +0.0097 | -0.5842 | -0.4360 [-0.4473, -0.4247] | -0.6143 (13) | 38% | 100% |

### letter_probit_60nan − letter_60nan

| rank | method | fold pairs | mean shift | abs. | bias, MCAR | bias, MNAR | B2 − method, sign-oriented folds [NB 1/4] | older unit: shift (rank) | columns below the truth, MCAR | same, MNAR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | B2 | 15 | -0.2667 | 0.2667 | -0.0042 | -0.2709 | — | -0.2799 (1) | 58% | 100% |
| 2 | MaCoDE | 15 | -0.2964 | 0.2964 | -0.0104 | -0.3067 | -0.0297 [-0.0441, -0.0154] | -0.3118 (2) | 66% | 100% |
| 3 | LightGBM | 15 | -0.2986 | 0.2986 | +0.0002 | -0.2984 | -0.0319 [-0.0406, -0.0232] | -0.3126 (3) | 49% | 100% |
| 4 | HGB | 15 | -0.2989 | 0.2989 | +0.0004 | -0.2985 | -0.0323 [-0.0409, -0.0236] | -0.3130 (4) | 50% | 100% |
| 5 | TabPFN v2 | 15 | -0.3006 | 0.3006 | -0.0127 | -0.3134 | -0.0340 [-0.0438, -0.0242] | -0.3184 (5) | 60% | 100% |
| 6 | ReMasker | 15 | -0.3198 | 0.3198 | +0.0019 | -0.3180 | -0.0532 [-0.0657, -0.0406] | -0.3349 (6) | 45% | 100% |
| 7 | missForest | 15 | -0.3519 | 0.3519 | -0.0080 | -0.3600 | -0.0853 [-0.1050, -0.0656] | -0.3693 (7) | 56% | 100% |
| 8 | ICE | 15 | -0.4073 | 0.4073 | -0.0001 | -0.4074 | -0.1406 [-0.1520, -0.1293] | -0.4260 (8) | 49% | 100% |
| 9 | SoftImpute | 15 | -0.4129 | 0.4129 | +0.0039 | -0.4090 | -0.1463 [-0.1623, -0.1303] | -0.4304 (9) | 41% | 100% |
| 10 | condexp | 15 | -0.4464 | 0.4464 | -0.0023 | -0.4488 | -0.1798 [-0.1870, -0.1726] | -0.4662 (10) | 57% | 100% |
| 11 | kNN-5 | 15 | -0.4489 | 0.4489 | -0.0017 | -0.4506 | -0.1823 [-0.1921, -0.1724] | -0.4680 (11) | 53% | 100% |
| 12 | kNN-10 | 15 | -0.4491 | 0.4491 | -0.0021 | -0.4512 | -0.1825 [-0.1913, -0.1736] | -0.4683 (12) | 54% | 100% |
| 13 | mean/mode | 15 | -0.5470 | 0.5470 | -0.0027 | -0.5497 | -0.2803 [-0.2878, -0.2728] | -0.5723 (13) | 56% | 100% |
