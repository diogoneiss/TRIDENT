# E248: B2's epoch kept by sw_score on masked observed cells (ticket 125, X35)

Read 2026-12-23 06:41 GMT-3 from commit `7a13aa4455312fe272d5f505928d8e40e78c6769`, command `scripts/explore/e247_read.py e248 read`, 8 processes.

Induced cells of the test folds; gap = (`e248-sw` − `e237-b1-b2`) / `e237-b1-b2` of the paired means, negative when the epoch kept by `sw_score` on masked observed cells is better. NB: Nadeau–Bengio 95% interval over the 15 (seed, fold) pairs at that test/train ratio; old t: the plain t interval with every seed agreeing. Lower is better for every score here.

## Coverage

| source | found / expected | missing |
|---|---|---|
| B2, epoch by sw_score (`e248-sw`) | 72 / 72 | none |
| B2, epoch of the lowest loss (`e237-b1-b2`) | 72 / 72 | none |

Folds whose ledger gives the run's `impute_score` only beyond rel 1e-6 (at most 0.005 off): none.

## 1. The call

- **`sw_score`, NB 1/4: SUPPORTED**, better / none / worse 12 / 12 / 0 of 24.
- Rule: supported with at least 12 better and at most 2 worse; refuted with at most 4 better; mixed otherwise (counts out of 24). Nothing else on this page carries a call, and no default changes from it.

## 2. The three measures: better / none / worse for the epoch kept by `sw_score`

| measure | median gap | NB 1/4 | NB 2/7 | old t | 60nan (NB 1/4) | 80nan (NB 1/4) | Wilcoxon over tables: median table gap, two-sided p |
|---|---|---|---|---|---|---|---|
| sw_score | -15.1% | 12 / 12 / 0 | 10 / 14 / 0 | 19 / 5 / 0 | 4 / 8 / 0 | 8 / 4 / 0 | -15.0%, p 0.000977 (n 12), sw_score's epoch lower |
| impute_score | +0.3% | 1 / 20 / 3 | 1 / 20 / 3 | 2 / 12 / 10 | 1 / 10 / 1 | 0 / 10 / 2 | +0.1%, p 0.233 (n 12), sw_score's epoch higher |
| dist_score | -19.3% | 12 / 12 / 0 | 11 / 13 / 0 | 21 / 3 / 0 | 4 / 8 / 0 | 8 / 4 / 0 | -18.0%, p 0.000977 (n 12), sw_score's epoch lower |

## 3. Per variant: `e248-sw` / `e237-b1-b2` means

| variant | sw_score | sw_score difference [NB 1/4] · NB 1/4 / NB 2/7 / old t | impute_score (NB 1/4) | dist_score (NB 1/4) |
|---|---|---|---|---|
| climate-model-simulation-crashes_60nan | 0.8341 / 0.9940 (-16.1%, none) | -0.1599 [-0.3500, +0.0302] · no difference / no difference / lower | 1.1022 / 1.0138 (+8.7%, none) | 0.6763 / 0.9177 (-26.3%, none) |
| climate-model-simulation-crashes_80nan | 0.6307 / 0.9627 (-34.5%, better) | -0.3320 [-0.4679, -0.1960] · lower / lower / lower | 1.1830 / 1.0249 (+15.4%, worse) | 0.4914 / 0.8880 (-44.7%, better) |
| wall-robot-navigation_60nan | 0.2831 / 0.3135 (-9.7%, better) | -0.0305 [-0.0524, -0.0085] · lower / lower / lower | 0.7043 / 0.7116 (-1.0%, none) | 0.2240 / 0.2446 (-8.4%, better) |
| wall-robot-navigation_80nan | 0.3897 / 0.4735 (-17.7%, better) | -0.0839 [-0.1498, -0.0180] · lower / lower / lower | 0.8846 / 0.8820 (+0.3%, none) | 0.3214 / 0.3954 (-18.7%, better) |
| tic-tac-toe_60nan | 0.3710 / 0.5279 (-29.7%, none) | -0.1569 [-0.3223, +0.0086] · no difference / no difference / lower | 0.9860 / 0.9891 (-0.3%, none) | 0.2918 / 0.4746 (-38.5%, none) |
| tic-tac-toe_80nan | 0.3364 / 0.6194 (-45.7%, better) | -0.2830 [-0.4537, -0.1124] · lower / lower / lower | 1.0592 / 1.0411 (+1.7%, none) | 0.2722 / 0.6156 (-55.8%, better) |
| mfeat-zernike_60nan | 0.2909 / 0.2948 (-1.3%, none) | -0.0039 [-0.0151, +0.0072] · no difference / no difference / no difference | 0.5495 / 0.5503 (-0.1%, none) | 0.1834 / 0.1855 (-1.1%, none) |
| mfeat-zernike_80nan | 0.3964 / 0.4104 (-3.4%, none) | -0.0140 [-0.0432, +0.0153] · no difference / no difference / lower | 0.7965 / 0.7948 (+0.2%, none) | 0.2855 / 0.2974 (-4.0%, none) |
| segment_60nan | 0.2911 / 0.3165 (-8.0%, none) | -0.0254 [-0.0561, +0.0053] · no difference / no difference / lower | 0.6723 / 0.6824 (-1.5%, none) | 0.1940 / 0.2208 (-12.1%, none) |
| segment_80nan | 0.3197 / 0.3719 (-14.0%, better) | -0.0522 [-0.1037, -0.0006] · lower / no difference / lower | 0.8361 / 0.8303 (+0.7%, none) | 0.2390 / 0.2953 (-19.1%, better) |
| cmc_60nan | 0.5201 / 0.6057 (-14.1%, none) | -0.0855 [-0.2043, +0.0332] · no difference / no difference / lower | 0.9983 / 0.9708 (+2.8%, none) | 0.4306 / 0.5355 (-19.6%, none) |
| cmc_80nan | 0.5929 / 0.7277 (-18.5%, better) | -0.1349 [-0.2404, -0.0294] · lower / lower / lower | 1.0463 / 1.0321 (+1.4%, none) | 0.5837 / 0.7399 (-21.1%, better) |
| steel-plates-fault_60nan | 0.3118 / 0.3292 (-5.3%, none) | -0.0174 [-0.0564, +0.0217] · no difference / no difference / no difference | 0.6590 / 0.6648 (-0.9%, none) | 0.2078 / 0.2250 (-7.6%, none) |
| steel-plates-fault_80nan | 0.3642 / 0.4148 (-12.2%, none) | -0.0506 [-0.1277, +0.0264] · no difference / no difference / lower | 0.8322 / 0.8224 (+1.2%, none) | 0.2873 / 0.3354 (-14.4%, none) |
| wdbc_60nan | 0.4490 / 0.4504 (-0.3%, none) | -0.0013 [-0.0367, +0.0341] · no difference / no difference / no difference | 0.6547 / 0.6600 (-0.8%, none) | 0.2705 / 0.2708 (-0.1%, none) |
| wdbc_80nan | 0.4787 / 0.4751 (+0.7%, none) | +0.0035 [-0.0241, +0.0312] · no difference / no difference / no difference | 0.8410 / 0.8386 (+0.3%, none) | 0.3362 / 0.3313 (+1.5%, none) |
| texture_60nan | 0.0699 / 0.0702 (-0.5%, none) | -0.0003 [-0.0013, +0.0007] · no difference / no difference / no difference | 0.1743 / 0.1742 (+0.0%, none) | 0.0424 / 0.0427 (-0.8%, none) |
| texture_80nan | 0.1068 / 0.1113 (-4.0%, none) | -0.0045 [-0.0108, +0.0019] · no difference / no difference / lower | 0.2889 / 0.2885 (+0.1%, none) | 0.0677 / 0.0707 (-4.2%, none) |
| churn_60nan | 0.5964 / 0.7645 (-22.0%, better) | -0.1682 [-0.1877, -0.1487] · lower / lower / lower | 0.9713 / 0.9104 (+6.7%, worse) | 0.4625 / 0.7325 (-36.9%, better) |
| churn_80nan | 0.5472 / 0.8647 (-36.7%, better) | -0.3175 [-0.3878, -0.2471] · lower / lower / lower | 1.0773 / 0.9892 (+8.9%, worse) | 0.4258 / 0.7986 (-46.7%, better) |
| diabetes_60nan | 0.6437 / 0.8288 (-22.3%, better) | -0.1850 [-0.3260, -0.0441] · lower / lower / lower | 1.0239 / 0.9940 (+3.0%, none) | 0.4971 / 0.6883 (-27.8%, better) |
| diabetes_80nan | 0.6341 / 0.8642 (-26.6%, better) | -0.2301 [-0.4485, -0.0116] · lower / no difference / lower | 1.0902 / 1.0410 (+4.7%, none) | 0.5188 / 0.7903 (-34.3%, better) |
| splice_60nan | 0.2244 / 0.5961 (-62.4%, better) | -0.3717 [-0.5439, -0.1995] · lower / lower / lower | 0.9634 / 0.9943 (-3.1%, better) | 0.1821 / 0.5797 (-68.6%, better) |
| splice_80nan | 0.2165 / 0.7245 (-70.1%, better) | -0.5079 [-0.5995, -0.4164] · lower / lower / lower | 1.0129 / 1.0099 (+0.3%, none) | 0.2041 / 0.7484 (-72.7%, better) |

## 4. The epochs, both from `e248-sw`'s own runs

| folds of | kept by sw_score, median | lowest validation loss, median | median difference | folds earlier / same / later |
|---|---|---|---|---|
| all | 361 | 134 | +122 | 62 / 20 / 278 |
| 60nan | 390 | 182 | +96 | 35 / 14 / 131 |
| 80nan | 316 | 96 | +142 | 27 / 6 / 147 |
| climate-model-simulation-crashes_60nan | 130 | 10 | +126 | 2 / 1 / 12 |
| climate-model-simulation-crashes_80nan | 164 | 14 | +151 | 0 / 0 / 15 |
| wall-robot-navigation_60nan | 526 | 354 | +175 | 4 / 0 / 11 |
| wall-robot-navigation_80nan | 550 | 236 | +341 | 0 / 0 / 15 |
| tic-tac-toe_60nan | 128 | 17 | +95 | 0 / 0 / 15 |
| tic-tac-toe_80nan | 198 | 11 | +193 | 0 / 0 / 15 |
| mfeat-zernike_60nan | 366 | 386 | +0 | 7 / 1 / 7 |
| mfeat-zernike_80nan | 187 | 143 | +32 | 3 / 2 / 10 |
| segment_60nan | 497 | 320 | +145 | 2 / 0 / 13 |
| segment_80nan | 440 | 166 | +272 | 2 / 0 / 13 |
| cmc_60nan | 305 | 186 | +73 | 7 / 0 / 8 |
| cmc_80nan | 270 | 170 | +97 | 4 / 0 / 11 |
| steel-plates-fault_60nan | 450 | 347 | +37 | 2 / 4 / 9 |
| steel-plates-fault_80nan | 400 | 165 | +182 | 1 / 1 / 13 |
| wdbc_60nan | 201 | 214 | +0 | 5 / 4 / 6 |
| wdbc_80nan | 177 | 174 | +0 | 6 / 3 / 6 |
| texture_60nan | 658 | 664 | +0 | 6 / 4 / 5 |
| texture_80nan | 576 | 589 | -9 | 9 / 0 / 6 |
| churn_60nan | 575 | 31 | +544 | 0 / 0 / 15 |
| churn_80nan | 643 | 31 | +615 | 0 / 0 / 15 |
| diabetes_60nan | 391 | 79 | +236 | 0 / 0 / 15 |
| diabetes_80nan | 260 | 37 | +188 | 2 / 0 / 13 |
| splice_60nan | 245 | 23 | +227 | 0 / 0 / 15 |
| splice_80nan | 114 | 16 | +94 | 0 / 0 / 15 |

