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

## E248, addendum: B2's epoch by sw_score against the rivals (ticket 125)

Read 2026-12-23 08:33 GMT-3 from commit `43f8fbbc8dd0490bc6b2861c0a9d30994cc803a7`, command `scripts/explore/e248_addendum.py`, 20 processes.

Descriptive, **no call**: asked for after E242, E243 and E248 had been read. 24 variants, Block 1 at 60 and 80nan, seeds 7001–7003 by 5 folds, induced cells. E243 and E242 cover 20 and 40nan too, so their numbers are not repeated: both of B2's arms are scored here against the same fills on the same cells.

Gap = (B2 − opponent) / opponent of the paired means (E242's and E248's; E243 averages the folds' ratios), median over variants; lower is better, negative means B2 ahead. Better / none / worse count variants for B2 by the Nadeau–Bengio 95% interval at that test/train ratio; old t beside. Wilcoxon: two-sided over the 12 tables, each the mean of its two rates, p not adjusted.

The best strong classic is picked per run on the test folds' own mean of that score, which favours it; the epoch by `sw_score` is picked on masked observed cells and is deployable. HyperImpute (transductive) sees the test rows' observed cells.

### sw_score

| B2 against | B2's epoch by | median gap | NB 1/4 | NB 2/7 | old t | 60nan (NB 1/4) | 80nan (NB 1/4) | 12 tables: median gap, Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| best strong classic, picked on the score read | lowest loss (H) | +15.6% | 7 / 7 / 10 | 6 / 9 / 9 | 7 / 4 / 13 | +16.9% · 3 / 3 / 6 | +2.1% · 4 / 4 / 4 | +10.4%, p 0.47, B2 higher |
| best strong classic, picked on the score read | `sw_score` (E248) | -9.7% | 11 / 7 / 6 | 11 / 8 / 5 | 14 / 4 / 6 | -6.1% · 4 / 4 / 4 | -18.3% · 7 / 3 / 2 | -10.9%, p 0.301, B2 lower |
| HyperImpute (transductive) | lowest loss (H) | +10.4% | 5 / 9 / 10 | 5 / 10 / 9 | 8 / 4 / 12 | +15.6% · 2 / 4 / 6 | +8.1% · 3 / 5 / 4 | +11.4%, p 0.301, B2 higher |
| HyperImpute (transductive) | `sw_score` (E248) | -8.4% | 9 / 14 / 1 | 9 / 14 / 1 | 14 / 8 / 2 | -5.7% · 3 / 8 / 1 | -17.1% · 6 / 6 / 0 | -14.9%, p 0.0342, B2 lower |
| TabPFN v2 | lowest loss (H) | -13.9% | 11 / 12 / 1 | 11 / 12 / 1 | 18 / 5 / 1 | -10.3% · 4 / 7 / 1 | -21.0% · 7 / 5 / 0 | -15.1%, p 0.000488, B2 lower |
| TabPFN v2 | `sw_score` (E248) | -28.0% | 21 / 2 / 1 | 21 / 2 / 1 | 23 / 0 / 1 | -23.4% · 9 / 2 / 1 | -35.0% · 12 / 0 / 0 | -28.2%, p 0.000488, B2 lower |
| MaCoDE | lowest loss (H) | +7.7% | 10 / 2 / 12 | 10 / 2 / 12 | 11 / 1 / 12 | +7.7% · 5 / 1 / 6 | +16.6% · 5 / 1 / 6 | +9.0%, p 0.266, B2 higher |
| MaCoDE | `sw_score` (E248) | -11.7% | 12 / 8 / 4 | 12 / 8 / 4 | 13 / 3 / 8 | -4.2% · 6 / 4 / 2 | -13.7% · 6 / 4 / 2 | -11.6%, p 0.151, B2 lower |

Variants whose reading changes from H to the epoch by `sw_score` (NB 1/4):

- best strong classic, picked on the score read: none → better 2, worse → better 2, worse → none 2.
- HyperImpute (transductive): none → better 3, worse → better 1, worse → none 8.
- TabPFN v2: none → better 10.
- MaCoDE: none → better 2, worse → none 8.

### dist_score

| B2 against | B2's epoch by | median gap | NB 1/4 | NB 2/7 | old t | 60nan (NB 1/4) | 80nan (NB 1/4) | 12 tables: median gap, Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| best strong classic, picked on the score read | lowest loss (H) | +17.8% | 7 / 7 / 10 | 7 / 8 / 9 | 8 / 2 / 14 | +39.5% · 3 / 3 / 6 | +11.3% · 4 / 4 / 4 | +25.4%, p 0.129, B2 higher |
| best strong classic, picked on the score read | `sw_score` (E248) | -9.9% | 11 / 8 / 5 | 11 / 8 / 5 | 12 / 5 / 7 | -2.8% · 5 / 4 / 3 | -15.9% · 6 / 4 / 2 | -7.2%, p 0.47, B2 lower |
| HyperImpute (transductive) | lowest loss (H) | +22.1% | 5 / 9 / 10 | 5 / 10 / 9 | 9 / 3 / 12 | +20.4% · 2 / 5 / 5 | +23.7% · 3 / 4 / 5 | +16.9%, p 0.129, B2 higher |
| HyperImpute (transductive) | `sw_score` (E248) | -12.6% | 10 / 12 / 2 | 10 / 12 / 2 | 15 / 5 / 4 | -12.6% · 4 / 6 / 2 | -20.8% · 6 / 6 / 0 | -21.2%, p 0.0771, B2 lower |
| TabPFN v2 | lowest loss (H) | -13.4% | 10 / 14 / 0 | 10 / 14 / 0 | 17 / 7 / 0 | -7.1% · 3 / 9 / 0 | -19.0% · 7 / 5 / 0 | -15.4%, p 0.000488, B2 lower |
| TabPFN v2 | `sw_score` (E248) | -34.6% | 22 / 2 / 0 | 22 / 2 / 0 | 22 / 2 / 0 | -28.8% · 10 / 2 / 0 | -37.7% · 12 / 0 / 0 | -33.6%, p 0.000488, B2 lower |
| MaCoDE | lowest loss (H) | +13.2% | 8 / 4 / 12 | 8 / 4 / 12 | 10 / 2 / 12 | +13.2% · 4 / 2 / 6 | +15.0% · 4 / 2 / 6 | +10.4%, p 0.301, B2 higher |
| MaCoDE | `sw_score` (E248) | -12.4% | 12 / 8 / 4 | 12 / 8 / 4 | 14 / 2 / 8 | -1.4% · 6 / 3 / 3 | -13.8% · 6 / 5 / 1 | -9.8%, p 0.204, B2 lower |

Variants whose reading changes from H to the epoch by `sw_score` (NB 1/4):

- best strong classic, picked on the score read: none → better 2, none → worse 2, worse → better 2, worse → none 5.
- HyperImpute (transductive): none → better 4, worse → better 1, worse → none 7.
- TabPFN v2: none → better 12.
- MaCoDE: none → better 4, worse → none 8.

### impute_score

| B2 against | B2's epoch by | median gap | NB 1/4 | NB 2/7 | old t | 60nan (NB 1/4) | 80nan (NB 1/4) | 12 tables: median gap, Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| best strong classic, picked on the score read | lowest loss (H) | -0.9% | 7 / 9 / 8 | 6 / 11 / 7 | 8 / 6 / 10 | -1.2% · 4 / 6 / 2 | +1.6% · 3 / 3 / 6 | +0.8%, p 0.85, B2 lower |
| best strong classic, picked on the score read | `sw_score` (E248) | +1.2% | 6 / 7 / 11 | 6 / 7 / 11 | 8 / 4 / 12 | -1.2% · 4 / 5 / 3 | +5.3% · 2 / 2 / 8 | +2.1%, p 0.569, B2 higher |
| HyperImpute (transductive) | lowest loss (H) | -4.7% | 14 / 8 / 2 | 14 / 8 / 2 | 17 / 4 / 3 | -4.7% · 6 / 5 / 1 | -4.7% · 8 / 3 / 1 | -5.0%, p 0.021, B2 lower |
| HyperImpute (transductive) | `sw_score` (E248) | -2.2% | 9 / 12 / 3 | 9 / 12 / 3 | 13 / 8 / 3 | -2.2% · 5 / 6 / 1 | -2.5% · 4 / 6 / 2 | -1.9%, p 0.0425, B2 lower |
| TabPFN v2 | lowest loss (H) | +3.3% | 2 / 6 / 16 | 2 / 7 / 15 | 2 / 1 / 21 | +2.8% · 1 / 5 / 6 | +4.3% · 1 / 1 / 10 | +3.3%, p 0.0342, B2 higher |
| TabPFN v2 | `sw_score` (E248) | +5.8% | 3 / 3 / 18 | 3 / 4 / 17 | 4 / 1 / 19 | +4.0% · 2 / 3 / 7 | +6.1% · 1 / 0 / 11 | +5.3%, p 0.0342, B2 higher |
| MaCoDE | lowest loss (H) | -11.1% | 20 / 4 / 0 | 20 / 4 / 0 | 20 / 3 / 1 | -12.1% · 10 / 2 / 0 | -10.8% · 10 / 2 / 0 | -11.2%, p 0.000488, B2 lower |
| MaCoDE | `sw_score` (E248) | -9.1% | 18 / 6 / 0 | 18 / 6 / 0 | 20 / 3 / 1 | -9.1% · 9 / 3 / 0 | -7.9% · 9 / 3 / 0 | -8.6%, p 0.000488, B2 lower |

Variants whose reading changes from H to the epoch by `sw_score` (NB 1/4):

- best strong classic, picked on the score read: better → worse 2, none → better 1, none → worse 1.
- HyperImpute (transductive): better → none 5, better → worse 1, none → better 1.
- TabPFN v2: none → better 1, none → worse 3, worse → none 1.
- MaCoDE: better → none 3, none → better 1.

### The best strong classic: runs in which each is the opponent, of 72

| picked on | missForest | condexp | SoftImpute | ICE |
|---|---|---|---|---|
| sw_score | 27 | 1 | 27 | 17 |
| dist_score | 30 | 3 | 23 | 16 |
| impute_score | 24 | 40 | 2 | 6 |

### Per variant: mean sw_score

| variant | B2, lowest loss (H) | B2, `sw_score` (E248) | best strong classic, picked on the score read | HyperImpute (transductive) | TabPFN v2 | MaCoDE |
|---|---|---|---|---|---|---|
| churn_60nan | 0.7645 | 0.5964 | 0.6465 | 0.5785 | 0.7845 | 0.5488 |
| churn_80nan | 0.8647 | 0.5472 | 0.6438 | 0.7133 | 0.8732 | 0.5138 |
| climate-model-simulation-crashes_60nan | 0.9940 | 0.8341 | 0.6493 | 0.8293 | 0.9918 | 0.7065 |
| climate-model-simulation-crashes_80nan | 0.9627 | 0.6307 | 0.6613 | 0.6062 | 0.9776 | 0.6710 |
| cmc_60nan | 0.6057 | 0.5201 | 0.5163 | 0.4334 | 0.7104 | 0.9986 |
| cmc_80nan | 0.7277 | 0.5929 | 0.7553 | 0.6651 | 0.8376 | 1.0140 |
| diabetes_60nan | 0.8288 | 0.6437 | 0.6742 | 0.6742 | 0.8530 | 0.6022 |
| diabetes_80nan | 0.8642 | 0.6341 | 0.7145 | 0.6380 | 0.9365 | 0.6189 |
| mfeat-zernike_60nan | 0.2948 | 0.2909 | 0.2531 | 0.3125 | 0.3007 | 0.4918 |
| mfeat-zernike_80nan | 0.4104 | 0.3964 | 0.3457 | 0.6018 | 0.5113 | 0.5642 |
| segment_60nan | 0.3165 | 0.2911 | 0.4067 | 0.3975 | 0.3776 | 0.3357 |
| segment_80nan | 0.3719 | 0.3197 | 0.5466 | 0.6662 | 0.5139 | 0.4545 |
| splice_60nan | 0.5961 | 0.2244 | 0.1514 | 0.3415 | 0.6839 | 0.2001 |
| splice_80nan | 0.7245 | 0.2165 | 0.1553 | 0.2308 | 0.9030 | 0.1705 |
| steel-plates-fault_60nan | 0.3292 | 0.3118 | 0.3397 | 0.3690 | 0.3709 | 0.4097 |
| steel-plates-fault_80nan | 0.4148 | 0.3642 | 0.5170 | 0.5819 | 0.5568 | 0.4403 |
| texture_60nan | 0.0702 | 0.0699 | 0.1213 | 0.0763 | 0.0775 | 0.1048 |
| texture_80nan | 0.1113 | 0.1068 | 0.1582 | 0.1548 | 0.1445 | 0.1932 |
| tic-tac-toe_60nan | 0.5279 | 0.3710 | 0.4301 | 0.5424 | 0.6250 | 0.3535 |
| tic-tac-toe_80nan | 0.6194 | 0.3364 | 0.6122 | 0.5799 | 0.7970 | 0.3739 |
| wall-robot-navigation_60nan | 0.3135 | 0.2831 | 0.4805 | 0.2813 | 0.4437 | 0.2591 |
| wall-robot-navigation_80nan | 0.4735 | 0.3897 | 0.5558 | 0.3836 | 0.6448 | 0.3408 |
| wdbc_60nan | 0.4504 | 0.4490 | 0.3926 | 0.3763 | 0.4078 | 0.5858 |
| wdbc_80nan | 0.4751 | 0.4787 | 0.4615 | 0.5222 | 0.6336 | 0.6963 |

### Per variant: mean dist_score

| variant | B2, lowest loss (H) | B2, `sw_score` (E248) | best strong classic, picked on the score read | HyperImpute (transductive) | TabPFN v2 | MaCoDE |
|---|---|---|---|---|---|---|
| churn_60nan | 0.7325 | 0.4625 | 0.5167 | 0.5203 | 0.7927 | 0.3911 |
| churn_80nan | 0.7986 | 0.4258 | 0.5198 | 0.6117 | 0.8744 | 0.4046 |
| climate-model-simulation-crashes_60nan | 0.9177 | 0.6763 | 0.4265 | 0.6027 | 0.9389 | 0.5151 |
| climate-model-simulation-crashes_80nan | 0.8880 | 0.4914 | 0.5182 | 0.3866 | 0.9291 | 0.5541 |
| cmc_60nan | 0.5355 | 0.4306 | 0.3787 | 0.2925 | 0.6663 | 1.0041 |
| cmc_80nan | 0.7399 | 0.5837 | 0.6769 | 0.5825 | 0.8449 | 1.0387 |
| diabetes_60nan | 0.6883 | 0.4971 | 0.4794 | 0.4793 | 0.7054 | 0.4367 |
| diabetes_80nan | 0.7903 | 0.5188 | 0.5284 | 0.4488 | 0.8471 | 0.5032 |
| mfeat-zernike_60nan | 0.1855 | 0.1834 | 0.1348 | 0.2129 | 0.1986 | 0.3334 |
| mfeat-zernike_80nan | 0.2974 | 0.2855 | 0.2624 | 0.4838 | 0.4243 | 0.4406 |
| segment_60nan | 0.2208 | 0.1940 | 0.2859 | 0.2693 | 0.2241 | 0.2124 |
| segment_80nan | 0.2953 | 0.2390 | 0.4001 | 0.5695 | 0.3679 | 0.3443 |
| splice_60nan | 0.5797 | 0.1821 | 0.0914 | 0.3036 | 0.6767 | 0.1583 |
| splice_80nan | 0.7484 | 0.2041 | 0.1268 | 0.2109 | 0.9163 | 0.1552 |
| steel-plates-fault_60nan | 0.2250 | 0.2078 | 0.2516 | 0.2599 | 0.2471 | 0.2526 |
| steel-plates-fault_80nan | 0.3354 | 0.2873 | 0.4095 | 0.4674 | 0.4528 | 0.3321 |
| texture_60nan | 0.0427 | 0.0424 | 0.0827 | 0.0478 | 0.0431 | 0.0678 |
| texture_80nan | 0.0707 | 0.0677 | 0.1044 | 0.1031 | 0.0859 | 0.1181 |
| tic-tac-toe_60nan | 0.4746 | 0.2918 | 0.3216 | 0.4061 | 0.5889 | 0.2756 |
| tic-tac-toe_80nan | 0.6156 | 0.2722 | 0.5090 | 0.4418 | 0.8053 | 0.3166 |
| wall-robot-navigation_60nan | 0.2446 | 0.2240 | 0.4214 | 0.2693 | 0.3404 | 0.1997 |
| wall-robot-navigation_80nan | 0.3954 | 0.3214 | 0.4886 | 0.3287 | 0.5391 | 0.3065 |
| wdbc_60nan | 0.2708 | 0.2705 | 0.2360 | 0.2186 | 0.2576 | 0.3845 |
| wdbc_80nan | 0.3313 | 0.3362 | 0.3121 | 0.3785 | 0.5077 | 0.5400 |

### Per variant: mean impute_score

| variant | B2, lowest loss (H) | B2, `sw_score` (E248) | best strong classic, picked on the score read | HyperImpute (transductive) | TabPFN v2 | MaCoDE |
|---|---|---|---|---|---|---|
| churn_60nan | 0.9104 | 0.9713 | 0.9218 | 1.0107 | 0.8968 | 1.0740 |
| churn_80nan | 0.9892 | 1.0773 | 0.9682 | 1.0201 | 0.9497 | 1.1444 |
| climate-model-simulation-crashes_60nan | 1.0138 | 1.1022 | 1.0149 | 1.1025 | 1.0068 | 1.1634 |
| climate-model-simulation-crashes_80nan | 1.0249 | 1.1830 | 1.0834 | 1.2405 | 1.0065 | 1.1424 |
| cmc_60nan | 0.9708 | 0.9983 | 0.9868 | 1.1385 | 0.9382 | 1.0340 |
| cmc_80nan | 1.0321 | 1.0463 | 0.9918 | 1.0854 | 0.9889 | 1.0413 |
| diabetes_60nan | 0.9940 | 1.0239 | 0.9524 | 1.0240 | 0.9516 | 1.1208 |
| diabetes_80nan | 1.0410 | 1.0902 | 0.9992 | 1.1076 | 0.9916 | 1.1362 |
| mfeat-zernike_60nan | 0.5503 | 0.5495 | 0.5551 | 0.5580 | 0.5435 | 0.8874 |
| mfeat-zernike_80nan | 0.7948 | 0.7965 | 0.7580 | 0.7926 | 0.7478 | 1.0759 |
| segment_60nan | 0.6824 | 0.6723 | 0.6941 | 0.6907 | 0.6621 | 0.7656 |
| segment_80nan | 0.8303 | 0.8361 | 0.8410 | 0.8994 | 0.8079 | 0.9291 |
| splice_60nan | 0.9943 | 0.9634 | 0.9780 | 0.9800 | 0.9706 | 0.9812 |
| splice_80nan | 1.0099 | 1.0129 | 1.0000 | 1.0202 | 0.9976 | 1.0241 |
| steel-plates-fault_60nan | 0.6648 | 0.6590 | 0.7034 | 0.7113 | 0.6415 | 0.8097 |
| steel-plates-fault_80nan | 0.8224 | 0.8322 | 0.8306 | 0.8616 | 0.7821 | 0.9539 |
| texture_60nan | 0.1742 | 0.1743 | 0.2344 | 0.1936 | 0.2020 | 0.2909 |
| texture_80nan | 0.2885 | 0.2889 | 0.4066 | 0.3497 | 0.3426 | 0.4976 |
| tic-tac-toe_60nan | 0.9891 | 0.9860 | 1.0000 | 0.9993 | 0.9366 | 0.9923 |
| tic-tac-toe_80nan | 1.0411 | 1.0592 | 1.0000 | 1.0756 | 0.9924 | 1.0635 |
| wall-robot-navigation_60nan | 0.7116 | 0.7043 | 0.8436 | 0.8820 | 0.7110 | 0.7678 |
| wall-robot-navigation_80nan | 0.8820 | 0.8846 | 0.9383 | 1.0619 | 0.8719 | 0.9907 |
| wdbc_60nan | 0.6600 | 0.6547 | 0.6174 | 0.5927 | 0.5923 | 0.9157 |
| wdbc_80nan | 0.8386 | 0.8410 | 0.7744 | 0.7735 | 0.7956 | 1.0560 |
