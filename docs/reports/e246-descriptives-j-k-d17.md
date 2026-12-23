# E246 · Descriptives J, K and D17 (ticket 124; no call)

Read 2026-12-23 02:51 GMT-3 from commit `e76d6b8cfb3dd1018976946434063f0deffcc9e1`, command `scripts/explore/e246_read.py read`, 6 processes.

## Coverage

| what | found / expected |
|---|---|
| runs of `e236-b1-v2` (five folds, ledgers) | 144 / 144 |
| runs of `e236-b1-v1` (five folds, ledgers) | 144 / 144 |
| runs of `e236-b2-v2` (five folds, ledgers) | 48 / 48 |
| runs of `e236-b2-v1` (five folds, ledgers) | 48 / 48 |
| runs of `e236-b2-v1row` (five folds, ledgers) | 48 / 48 |
| runs of `e236-b2-b2` (five folds, ledgers) | 48 / 48 |
| runs of `e236-b3-v2` (five folds, ledgers) | 24 / 24 |
| runs of `e236-b3-v1` (five folds, ledgers) | 24 / 24 |
| runs of `e236-b4-v2` (five folds, ledgers) | 18 / 18 |
| runs of `e236-b4-v1` (five folds, ledgers) | 18 / 18 |
| runs of `e236-b4-b2` (five folds, ledgers) | 18 / 18 |
| runs of `e237-b1-b2` (five folds, ledgers) | 144 / 144 |
| runs of `e237-b3-b2` (five folds, ledgers) | 24 / 24 |
| recorded reports | 17 / 17 |
| K's tables | 12 / 12 |

B2's records and every rival's, as E238's panel counts them:

| block | method | records (items found / expected) | fills (items with 5 folds / expected) |
|---|---|---|---|
| 1 | B2 (`e237-b1-b2`, ledgers) | 144 / 144 | — |
| 1 | mean/mode | 144 / 144 | computed |
| 1 | kNN-5 | 144 / 144 | 144 / 144 |
| 1 | kNN-10 | 144 / 144 | 144 / 144 |
| 1 | HGB | 144 / 144 | 144 / 144 |
| 1 | LightGBM | 144 / 144 | 144 / 144 |
| 1 | missForest | 144 / 144 | 144 / 144 |
| 1 | ICE | 144 / 144 | 144 / 144 |
| 1 | SoftImpute | 144 / 144 | 144 / 144 |
| 1 | condexp | 144 / 144 | 144 / 144 |
| 1 | ReMasker | 96 / 96 | 96 / 96 |
| 1 | MaCoDE | 144 / 144 | 144 / 144 |
| 1 | TabPFN v2 | 144 / 144 | 144 / 144 |
| 2 | B2 (`e236-b2-b2`, ledgers) | 48 / 48 | — |
| 2 | mean/mode | 48 / 48 | computed |
| 2 | kNN-5 | 48 / 48 | 48 / 48 |
| 2 | kNN-10 | 48 / 48 | 48 / 48 |
| 2 | HGB | 48 / 48 | 48 / 48 |
| 2 | LightGBM | 48 / 48 | 48 / 48 |
| 2 | missForest | 48 / 48 | 48 / 48 |
| 2 | ICE | 48 / 48 | 48 / 48 |
| 2 | SoftImpute | 48 / 48 | 48 / 48 |
| 2 | condexp | 48 / 48 | 48 / 48 |
| 2 | ReMasker | 48 / 48 | 48 / 48 |
| 2 | MaCoDE | 48 / 48 | 48 / 48 |
| 2 | TabPFN v2 | 48 / 48 | 48 / 48 |
| 3 | B2 (`e237-b3-b2`, ledgers) | 24 / 24 | — |
| 3 | mean/mode | 24 / 24 | computed |
| 3 | kNN-5 | 24 / 24 | 24 / 24 |
| 3 | kNN-10 | 24 / 24 | 24 / 24 |
| 3 | HGB | 24 / 24 | 24 / 24 |
| 3 | LightGBM | 24 / 24 | 24 / 24 |
| 3 | missForest | 24 / 24 | 24 / 24 |
| 3 | ICE | 24 / 24 | 24 / 24 |
| 3 | SoftImpute | 24 / 24 | 24 / 24 |
| 3 | condexp | 24 / 24 | 24 / 24 |
| 3 | ReMasker | 24 / 24 | 24 / 24 |
| 3 | MaCoDE | 24 / 24 | 24 / 24 |
| 3 | not-MIWAE | 12 / 12 | 12 / 12 |
| 3 | not-MIWAE draws (beside) | 12 / 12 | 12 / 12 |
| 3 | TabPFN v2 | 24 / 24 | 24 / 24 |
| 4 | B2 (`e236-b4-b2`, ledgers) | 18 / 18 | — |
| 4 | mean/mode | 18 / 18 | computed |
| 4 | kNN-5 | 18 / 18 | 18 / 18 |
| 4 | kNN-10 | 18 / 18 | 18 / 18 |
| 4 | HGB | 18 / 18 | 18 / 18 |
| 4 | LightGBM | 18 / 18 | 18 / 18 |
| 4 | missForest | 18 / 18 | 18 / 18 |
| 4 | ICE | 18 / 18 | 18 / 18 |
| 4 | SoftImpute | 18 / 18 | 18 / 18 |
| 4 | condexp | 18 / 18 | 18 / 18 |
| 4 | MaCoDE | 18 / 18 | 18 / 18 |
| 4 | TabPFN v2 | 18 / 18 | 18 / 18 |
| 4 | TabPFN v2 PM | 9 / 9 | 9 / 9 |

## J. The relative cost of MNAR: (probit_60nan − 60nan) / 60nan in impute_score

Mean over the 15 (seed, fold) pairs of the fold's relative cost, with its Nadeau–Bengio 95% interval at test/train 1/4; above 0, the method scores worse under MNAR. impute_score is relative to the mean/mode fill on the same cells, so mean/mode's own cost is 0 by construction and every other cost is beyond what mean/mode loses. not-MIWAE has no 60nan side.

| method | pendigits | letter | vehicle | biodeg |
|---|---|---|---|---|
| B2 | -8.3% [-10.4%, -6.2%] | -2.5% [-3.9%, -1.2%] | -7.3% [-14.0%, -0.7%] | +16.6% [+9.3%, +23.9%] |
| mean/mode | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] | +0.0% [+0.0%, +0.0%] |
| kNN-5 | +0.4% [-0.2%, +1.0%] | -2.6% [-2.9%, -2.2%] | +2.0% [-2.7%, +6.7%] | +2.6% [+1.4%, +3.8%] |
| kNN-10 | +2.1% [+1.6%, +2.7%] | -1.1% [-1.4%, -0.8%] | +3.1% [-2.7%, +8.8%] | +5.1% [+4.0%, +6.3%] |
| HGB | -8.8% [-9.7%, -7.9%] | -4.1% [-4.7%, -3.5%] | -7.0% [-12.6%, -1.4%] | +7.6% [+4.4%, +10.8%] |
| LightGBM | -8.8% [-9.6%, -7.9%] | -4.0% [-4.6%, -3.4%] | -6.9% [-12.1%, -1.8%] | +7.3% [+4.1%, +10.5%] |
| missForest | -2.1% [-4.3%, +0.2%] | +3.0% [+1.5%, +4.4%] | -7.1% [-14.1%, -0.0%] | +16.8% [+10.1%, +23.6%] |
| ICE | -3.0% [-6.0%, +0.0%] | -0.6% [-1.8%, +0.6%] | -4.1% [-12.2%, +4.0%] | +7.4% [+1.3%, +13.5%] |
| SoftImpute | +2.7% [-2.2%, +7.5%] | +0.6% [-2.4%, +3.7%] | +2.0% [-3.7%, +7.8%] | -12.5% [-18.6%, -6.4%] |
| condexp | +14.0% [+13.2%, +14.8%] | +5.0% [+4.6%, +5.4%] | +5.7% [+0.9%, +10.4%] | +6.8% [+1.7%, +11.9%] |
| ReMasker | -7.4% [-9.0%, -5.8%] | +1.4% [+0.3%, +2.5%] | -2.2% [-8.7%, +4.3%] | +10.3% [+5.1%, +15.5%] |
| MaCoDE | -6.3% [-7.6%, -5.0%] | -1.7% [-3.2%, -0.3%] | -2.7% [-8.1%, +2.7%] | +8.0% [+5.8%, +10.2%] |
| TabPFN v2 | -7.2% [-8.5%, -5.9%] | -2.2% [-2.9%, -1.5%] | -5.1% [-12.1%, +1.9%] | +17.0% [+13.9%, +20.0%] |

Beside: the interval at 2/7, and the sign the older t rule reads (plain t interval off 0 with every seed agreeing).

| method | pendigits | letter | vehicle | biodeg |
|---|---|---|---|---|
| B2 | -8.3% [-10.5%, -6.1%] · below 0 | -2.5% [-4.0%, -1.1%] · below 0 | -7.3% [-14.4%, -0.3%] · below 0 | +16.6% [+8.9%, +24.3%] · above 0 |
| mean/mode | +0.0% [+0.0%, +0.0%] · no sign | +0.0% [+0.0%, +0.0%] · no sign | +0.0% [+0.0%, +0.0%] · no sign | +0.0% [+0.0%, +0.0%] · no sign |
| kNN-5 | +0.4% [-0.2%, +1.0%] · above 0 | -2.6% [-3.0%, -2.2%] · below 0 | +2.0% [-3.0%, +6.9%] · no sign | +2.6% [+1.3%, +3.9%] · above 0 |
| kNN-10 | +2.1% [+1.6%, +2.7%] · above 0 | -1.1% [-1.5%, -0.8%] · below 0 | +3.1% [-3.0%, +9.1%] · above 0 | +5.1% [+3.9%, +6.3%] · above 0 |
| HGB | -8.8% [-9.7%, -7.9%] · below 0 | -4.1% [-4.7%, -3.5%] · below 0 | -7.0% [-12.9%, -1.1%] · below 0 | +7.6% [+4.2%, +11.0%] · above 0 |
| LightGBM | -8.8% [-9.7%, -7.9%] · below 0 | -4.0% [-4.6%, -3.4%] · below 0 | -6.9% [-12.4%, -1.5%] · below 0 | +7.3% [+4.0%, +10.7%] · above 0 |
| missForest | -2.1% [-4.4%, +0.3%] · below 0 | +3.0% [+1.5%, +4.5%] · above 0 | -7.1% [-14.5%, +0.4%] · below 0 | +16.8% [+9.7%, +24.0%] · above 0 |
| ICE | -3.0% [-6.2%, +0.2%] · below 0 | -0.6% [-1.9%, +0.7%] · below 0 | -4.1% [-12.7%, +4.4%] · below 0 | +7.4% [+0.9%, +13.8%] · above 0 |
| SoftImpute | +2.7% [-2.4%, +7.8%] · above 0 | +0.6% [-2.6%, +3.9%] · no sign | +2.0% [-4.0%, +8.1%] · no sign | -12.5% [-18.9%, -6.1%] · below 0 |
| condexp | +14.0% [+13.1%, +14.8%] · above 0 | +5.0% [+4.6%, +5.4%] · above 0 | +5.7% [+0.7%, +10.7%] · above 0 | +6.8% [+1.4%, +12.2%] · above 0 |
| ReMasker | -7.4% [-9.1%, -5.7%] · below 0 | +1.4% [+0.2%, +2.5%] · above 0 | -2.2% [-9.0%, +4.6%] · no sign | +10.3% [+4.8%, +15.8%] · above 0 |
| MaCoDE | -6.3% [-7.7%, -5.0%] · below 0 | -1.7% [-3.3%, -0.2%] · below 0 | -2.7% [-8.4%, +3.0%] · below 0 | +8.0% [+5.7%, +10.3%] · above 0 |
| TabPFN v2 | -7.2% [-8.6%, -5.8%] · below 0 | -2.2% [-3.0%, -1.4%] · below 0 | -5.1% [-12.4%, +2.3%] · below 0 | +17.0% [+13.7%, +20.2%] · above 0 |

## K. A check of the MAR files: hidden minus observed, in the complete table's standard deviations

Per column, the truth's mean over the hidden cells minus its mean over the observed ones, divided by the complete (`_00nan`) column's standard deviation. The drivers lose no cell. The control hides as many cells uniformly. A column shifts under MAR as far as it is correlated with its drivers, so a small shift is no fault of the file.

| table | columns with hidden cells | drivers | median abs. shift, marf | largest, marf | median abs. shift, control | largest, control |
|---|---|---|---|---|---|---|
| pendigits | 11 | input1, input10, input13, input15, input16 | 0.318 | 0.656 | 0.012 | 0.029 |
| letter | 11 | x-box, xybar, x-ege, y-ege, yegvx | 0.235 | 0.714 | 0.010 | 0.041 |
| vehicle | 13 | COMPACTNESS, SCALED_VARIANCE_MINOR, SKEWNESS_ABOUT_MAJOR, SKEWNESS_ABOUT_MINOR, KURTOSIS_ABOUT_MINOR | 0.347 | 0.960 | 0.043 | 0.126 |
| biodeg | 29 | V2, V3, V9, V10, V22, V23, V26, V30, V31, V36, V37, V40 | 0.120 | 0.379 | 0.045 | 0.172 |

### K · pendigits

| column | hidden, marf | shift, marf | hidden, control | shift, control |
|---|---|---|---|---|
| input1 | 0.0% | driver | 0.0% | driver |
| input2 | 60.0% | -0.315 | 60.0% | -0.011 |
| input3 | 60.0% | +0.346 | 60.0% | +0.008 |
| input4 | 60.0% | -0.002 | 60.0% | +0.012 |
| input5 | 60.0% | -0.392 | 60.0% | +0.022 |
| input6 | 60.0% | +0.188 | 60.0% | +0.017 |
| input7 | 60.0% | -0.122 | 60.0% | -0.007 |
| input8 | 60.0% | -0.591 | 60.0% | -0.000 |
| input9 | 60.0% | +0.318 | 60.0% | +0.013 |
| input10 | 0.0% | driver | 0.0% | driver |
| input11 | 60.0% | -0.656 | 60.0% | -0.023 |
| input12 | 60.0% | -0.181 | 60.0% | -0.008 |
| input13 | 0.0% | driver | 0.0% | driver |
| input14 | 60.0% | +0.488 | 60.0% | +0.029 |
| input15 | 0.0% | driver | 0.0% | driver |
| input16 | 0.0% | driver | 0.0% | driver |

### K · letter

| column | hidden, marf | shift, marf | hidden, control | shift, control |
|---|---|---|---|---|
| x-box | 0.0% | driver | 0.0% | driver |
| y-box | 60.0% | +0.131 | 60.0% | +0.008 |
| width | 60.0% | +0.714 | 60.0% | -0.000 |
| high | 60.0% | +0.338 | 60.0% | +0.015 |
| onpix | 60.0% | +0.587 | 60.0% | -0.010 |
| x-bar | 60.0% | -0.254 | 60.0% | +0.025 |
| y-bar | 60.0% | -0.043 | 60.0% | -0.041 |
| x2bar | 60.0% | +0.237 | 60.0% | +0.002 |
| y2bar | 60.0% | -0.235 | 60.0% | -0.001 |
| xybar | 0.0% | driver | 0.0% | driver |
| x2ybr | 60.0% | -0.235 | 60.0% | -0.023 |
| xy2br | 60.0% | +0.083 | 60.0% | +0.029 |
| x-ege | 0.0% | driver | 0.0% | driver |
| xegvy | 60.0% | -0.039 | 60.0% | -0.006 |
| y-ege | 0.0% | driver | 0.0% | driver |
| yegvx | 0.0% | driver | 0.0% | driver |

### K · vehicle

| column | hidden, marf | shift, marf | hidden, control | shift, control |
|---|---|---|---|---|
| COMPACTNESS | 0.0% | driver | 0.0% | driver |
| CIRCULARITY | 60.0% | +0.530 | 60.0% | +0.058 |
| DISTANCE_CIRCULARITY | 60.0% | +0.536 | 60.0% | -0.098 |
| RADIUS_RATIO | 60.0% | +0.465 | 60.0% | +0.126 |
| PR.AXIS_ASPECT_RATIO | 60.0% | +0.121 | 60.0% | +0.017 |
| MAX.LENGTH_ASPECT_RATIO | 60.0% | -0.118 | 60.0% | -0.009 |
| SCATTER_RATIO | 60.0% | +0.587 | 60.0% | -0.026 |
| ELONGATEDNESS | 60.0% | +0.960 | 60.0% | +0.031 |
| PR.AXIS_RECTANGULARITY | 60.0% | +0.415 | 60.0% | +0.070 |
| MAX.LENGTH_RECTANGULARITY | 60.0% | +0.262 | 60.0% | -0.029 |
| SCALED_VARIANCE_MAJOR | 60.0% | -0.245 | 60.0% | -0.113 |
| SCALED_VARIANCE_MINOR | 0.0% | driver | 0.0% | driver |
| SCALED_RADIUS_OF_GYRATION | 60.0% | +0.347 | 60.0% | -0.043 |
| SKEWNESS_ABOUT_MAJOR | 0.0% | driver | 0.0% | driver |
| SKEWNESS_ABOUT_MINOR | 0.0% | driver | 0.0% | driver |
| KURTOSIS_ABOUT_MAJOR | 60.0% | +0.114 | 60.0% | +0.046 |
| KURTOSIS_ABOUT_MINOR | 0.0% | driver | 0.0% | driver |
| HOLLOWS_RATIO | 60.0% | +0.109 | 60.0% | -0.025 |

### K · biodeg

| column | hidden, marf | shift, marf | hidden, control | shift, control |
|---|---|---|---|---|
| V1 | 60.0% | +0.120 | 60.0% | +0.048 |
| V2 | 0.0% | driver | 0.0% | driver |
| V3 | 0.0% | driver | 0.0% | driver |
| V4 | 60.0% | +0.108 | 60.0% | -0.062 |
| V5 | 60.0% | +0.125 | 60.0% | -0.096 |
| V6 | 60.0% | +0.031 | 60.0% | +0.020 |
| V7 | 60.0% | -0.045 | 60.0% | -0.034 |
| V8 | 60.0% | -0.083 | 60.0% | +0.078 |
| V9 | 0.0% | driver | 0.0% | driver |
| V10 | 0.0% | driver | 0.0% | driver |
| V11 | 60.0% | -0.060 | 60.0% | -0.001 |
| V12 | 60.0% | +0.164 | 60.0% | +0.045 |
| V13 | 60.0% | +0.215 | 60.0% | -0.096 |
| V14 | 60.0% | +0.198 | 60.0% | -0.104 |
| V15 | 60.0% | +0.087 | 60.0% | +0.021 |
| V16 | 60.0% | +0.379 | 60.0% | -0.034 |
| V17 | 60.0% | +0.136 | 60.0% | -0.052 |
| V18 | 60.0% | +0.116 | 60.0% | +0.028 |
| V19 | 60.0% | -0.016 | 60.0% | +0.023 |
| V20 | 60.0% | +0.127 | 60.0% | -0.035 |
| V21 | 60.0% | -0.047 | 60.0% | +0.044 |
| V22 | 0.0% | driver | 0.0% | driver |
| V23 | 0.0% | driver | 0.0% | driver |
| V24 | 60.0% | -0.347 | 60.0% | -0.004 |
| V25 | 60.0% | +0.149 | 60.0% | +0.060 |
| V26 | 0.0% | driver | 0.0% | driver |
| V27 | 60.0% | +0.069 | 60.0% | +0.147 |
| V28 | 60.0% | -0.003 | 60.0% | -0.050 |
| V29 | 60.0% | -0.339 | 60.0% | +0.079 |
| V30 | 0.0% | driver | 0.0% | driver |
| V31 | 0.0% | driver | 0.0% | driver |
| V32 | 60.0% | +0.177 | 60.0% | -0.056 |
| V33 | 60.0% | -0.029 | 60.0% | +0.010 |
| V34 | 60.0% | -0.129 | 60.0% | +0.040 |
| V35 | 60.0% | +0.222 | 60.0% | -0.004 |
| V36 | 0.0% | driver | 0.0% | driver |
| V37 | 0.0% | driver | 0.0% | driver |
| V38 | 60.0% | -0.107 | 60.0% | -0.074 |
| V39 | 60.0% | -0.132 | 60.0% | +0.004 |
| V40 | 0.0% | driver | 0.0% | driver |
| V41 | 60.0% | +0.020 | 60.0% | +0.172 |

## D17. The interval's ratio: E236, E237 and E238 at test/train 2/7 beside 1/4

At 1/4 the 17 reports were rendered again from the frozen files and equal the recorded ones in `docs/reports/` line for line. At 2/7 every interval is wider around the same centre, so a verdict can only move to none. The recorded outcomes are not rewritten.

### D17.1 Per-variant verdicts

| report | verdicts | change | better → none | worse → none | better / none / worse at 1/4 | at 2/7 |
|---|---|---|---|---|---|---|
| `e236-block1` | 1088 | 25 | 13 | 12 | 421 / 450 / 217 | 408 / 475 / 205 |
| `e236-block1-baselines` | 1056 | 11 | 5 | 6 | 716 / 261 / 79 | 711 / 272 / 73 |
| `e236-block2` | 368 | 0 | 0 | 0 | 141 / 170 / 57 | 141 / 170 / 57 |
| `e236-block2-ablation-by-rate` | 64 | 0 | 0 | 0 | 14 / 39 / 11 | 14 / 39 / 11 |
| `e236-block3` | 160 | 4 | 2 | 2 | 65 / 71 / 24 | 63 / 75 / 22 |
| `e236-block4` | 312 | 4 | 1 | 3 | 131 / 169 / 12 | 130 / 173 / 9 |
| `e237-block1` | 1504 | 24 | 9 | 15 | 527 / 705 / 272 | 518 / 729 / 257 |
| `e237-block1-baselines` | 1584 | 23 | 10 | 13 | 1081 / 377 / 126 | 1071 / 400 / 113 |
| `e237-block3` | 224 | 8 | 4 | 4 | 97 / 97 / 30 | 93 / 105 / 26 |
| `e238-macode-b1` | 136 | 0 | 0 | 0 | 91 / 21 / 24 | 91 / 21 / 24 |
| `e238-macode-b2` | 48 | 0 | 0 | 0 | 29 / 11 / 8 | 29 / 11 / 8 |
| `e238-macode-b3` | 24 | 1 | 1 | 0 | 20 / 2 / 2 | 19 / 3 / 2 |
| `e238-macode-b4` | 15 | 0 | 0 | 0 | 12 / 2 / 1 | 12 / 2 / 1 |
| `e238-metrics-panel` | 4672 | 45 | 25 | 20 | 3127 / 962 / 583 | 3102 / 1007 / 563 |
| `e238-notmiwae` | 24 | 0 | 0 | 0 | 10 / 8 / 6 | 10 / 8 / 6 |
| `e238-remasker-b2` | 48 | 0 | 0 | 0 | 38 / 8 / 2 | 38 / 8 / 2 |
| `e238-remasker-b3` | 24 | 0 | 0 | 0 | 24 / 0 / 0 | 24 / 0 / 0 |
| **E236, as printed** | 3048 | 44 | 21 | 23 | 1488 / 1160 / 400 | 1467 / 1204 / 377 |
| **E237, as printed** | 3312 | 55 | 23 | 32 | 1705 / 1179 / 428 | 1682 / 1234 / 396 |
| **E238, as printed** | 4991 | 46 | 26 | 20 | 3351 / 1014 / 626 | 3325 / 1060 / 606 |
| **all, as printed** | 11351 | 145 | 70 | 75 | 6544 / 3353 / 1454 | 6474 / 3498 / 1379 |
| **all, each comparison once** | 8096 | 93 | 47 | 46 | 4636 / 2455 / 1005 | 4589 / 2548 / 959 |

Every measure a report tallies is counted, one verdict per (A, B, measure, variant). The reports repeat one another (E237 repeats E236's v1 and v2 rows, the panel E238's impute_score); the last row counts each comparison once, as the first report listed above has it. Comparisons on which two reports differ: none. E238's downstream tallies (F1, PR-AUC, ARI) are not measures of the fills and are not here.

### D17.2 The verdicts that change

| A | B | measure | change | variants | which | reports |
|---|---|---|---|---|---|---|
| B2 | HGB | dist_score | better → none | 2 | segment_60nan, wdbc_60nan | e238-metrics-panel |
| B2 | HGB | sw_score | worse → none | 2 | diabetes_20nan, letter_80nan | e238-metrics-panel |
| B2 | ICE | RMSE (z) | better → none | 2 | biodeg_probit_60nan, segment_40nan | e238-metrics-panel |
| B2 | ICE | dist_score | worse → none | 1 | cmc_60nan | e238-metrics-panel |
| B2 | ICE | impute_score | better → none | 1 | churn_80nan | e237-block1-baselines, e238-metrics-panel |
| B2 | ICE | impute_score | worse → none | 1 | texture_20nan | e237-block1-baselines, e238-metrics-panel |
| B2 | ICE | sw_score | better → none | 1 | diabetes_20nan | e238-metrics-panel |
| B2 | LightGBM | sw_score | better → none | 1 | biodeg_40nan | e238-metrics-panel |
| B2 | LightGBM | sw_score | worse → none | 1 | letter_80nan | e238-metrics-panel |
| B2 | MaCoDE | MAE (z) | better → none | 1 | biodeg_marf_60nan | e238-macode-b3, e238-metrics-panel |
| B2 | MaCoDE | sw_score | worse → none | 1 | splice_20nan | e238-metrics-panel |
| B2 | ReMasker | MAE (z) | better → none | 1 | climate-model-simulation-crashes_20nan | e237-block1, e238-metrics-panel |
| B2 | ReMasker | dist_score | better → none | 1 | segment_40nan | e238-metrics-panel |
| B2 | ReMasker | sw_score | worse → none | 1 | climate-model-simulation-crashes_60nan | e238-metrics-panel |
| B2 | SoftImpute | RMSE (z) | better → none | 1 | wdbc_40nan | e238-metrics-panel |
| B2 | SoftImpute | impute_score | worse → none | 1 | tic-tac-toe_80nan | e237-block1-baselines, e238-metrics-panel |
| B2 | TabPFN v2 | RMSE (z) | better → none | 1 | biodeg_probit_60nan | e237-block3, e238-metrics-panel |
| B2 | TabPFN v2 | RMSE (z) | worse → none | 1 | diabetes_80nan | e237-block1, e238-metrics-panel |
| B2 | TabPFN v2 | dist_score | better → none | 2 | climate-model-simulation-crashes_20nan, vehicle_probit_60nan | e238-metrics-panel |
| B2 | TabPFN v2 | impute_score | worse → none | 1 | diabetes_80nan | e237-block1, e238-metrics-panel |
| B2 | TabPFN v2 | sw_score | better → none | 1 | segment_20nan | e238-metrics-panel |
| B2 | bar | impute_score | better → none | 1 | cmc_20nan | e237-block1, e237-block1-baselines |
| B2 | bar | impute_score | worse → none | 1 | tic-tac-toe_80nan | e237-block1, e237-block1-baselines |
| B2 | condexp | RMSE (z) | worse → none | 1 | churn_80nan | e238-metrics-panel |
| B2 | condexp | impute_score | worse → none | 1 | tic-tac-toe_80nan | e237-block1-baselines, e238-metrics-panel |
| B2 | condexp | sw_score | better → none | 1 | biodeg_60nan | e238-metrics-panel |
| B2 | kNN-10 | MAE (z) | better → none | 1 | vehicle_20nan | e238-metrics-panel |
| B2 | kNN-10 | impute_score | better → none | 1 | diabetes_20nan | e237-block1-baselines, e238-metrics-panel |
| B2 | kNN-10 | macro-F1 | better → none | 1 | cmc_20nan | e238-metrics-panel |
| B2 | kNN-10 | sw_score | better → none | 2 | mimic-cardio-donor_tmatch_20nan, mimic-wide-donor_tmatch_20nan | e238-metrics-panel |
| B2 | kNN-10 | sw_score | worse → none | 1 | climate-model-simulation-crashes_80nan | e238-metrics-panel |
| B2 | mean/mode | dist_score | better → none | 2 | climate-model-simulation-crashes_40nan, diabetes_80nan | e238-metrics-panel |
| B2 | mean/mode | impute_score | worse → none | 1 | tic-tac-toe_80nan | e237-block1-baselines, e238-metrics-panel |
| B2 | missForest | MAE (z) | worse → none | 1 | vehicle_60nan | e238-metrics-panel |
| B2 | missForest | RMSE (z) | worse → none | 2 | vehicle_80nan, vehicle_probit_60nan | e237-block3, e238-metrics-panel |
| B2 | missForest | impute_score | better → none | 1 | steel-plates-fault_60nan | e237-block1, e237-block1-baselines, e238-metrics-panel |
| B2 | missForest | impute_score | worse → none | 1 | vehicle_probit_60nan | e237-block3, e238-metrics-panel |
| B2 | missForest | sw_score | better → none | 1 | wall-robot-navigation_80nan | e238-metrics-panel |
| B2 | missForest | sw_score | worse → none | 2 | churn_40nan, diabetes_60nan | e238-metrics-panel |
| B2 | strong_live | MAE (z) | worse → none | 1 | cmc_80nan | e237-block1 |
| B2 | strong_live | RMSE (z) | worse → none | 2 | churn_80nan, vehicle_probit_60nan | e237-block1, e237-block3 |
| B2 | strong_live | impute_score | better → none | 1 | steel-plates-fault_60nan | e237-block1, e237-block1-baselines |
| B2 | strong_live | impute_score | worse → none | 3 | texture_20nan, tic-tac-toe_80nan, vehicle_probit_60nan | e237-block1, e237-block1-baselines, e237-block3 |
| B2 | v1 | RMSE (z) | worse → none | 1 | mimic-wide-donor_tmatch_20nan | e236-block4 |
| B2 | v1 | impute_score | worse → none | 1 | mimic-wide-donor_tmatch_20nan | e236-block4 |
| B2 | v2 | RMSE (z) | better → none | 1 | pendigits_probit_60nan | e237-block3 |
| B2 | v2 | impute_score | better → none | 1 | pendigits_probit_60nan | e237-block3 |
| v1 | ReMasker | impute_score | better → none | 2 | segment_20nan, wall-robot-navigation_20nan | e236-block1, e237-block1 |
| v1 | TabPFN v2 | impute_score | worse → none | 2 | cmc_40nan, wdbc_40nan | e236-block1, e237-block1 |
| v1 | condexp | impute_score | better → none | 1 | segment_20nan | e236-block1-baselines, e237-block1-baselines |
| v1 | kNN-10 | impute_score | worse → none | 1 | splice_60nan | e236-block1-baselines, e237-block1-baselines |
| v1 | missForest | impute_score | better → none | 1 | diabetes_80nan | e236-block1, e236-block1-baselines, e237-block1, e237-block1-baselines |
| v1 | missForest | impute_score | worse → none | 1 | wdbc_60nan | e236-block1, e236-block1-baselines, e237-block1, e237-block1-baselines |
| v1 | strong_live | impute_score | worse → none | 1 | wdbc_60nan | e236-block1, e236-block1-baselines, e237-block1, e237-block1-baselines |
| v2 | ICE | impute_score | better → none | 1 | tic-tac-toe_40nan | e236-block1-baselines, e237-block1-baselines |
| v2 | ReMasker | MAE (z) | worse → none | 1 | wall-robot-navigation_60nan | e236-block1 |
| v2 | TabPFN v2 | RMSE (z) | better → none | 2 | biodeg_probit_60nan, texture_40nan | e236-block1, e236-block3 |
| v2 | TabPFN v2 | impute_score | worse → none | 3 | cmc_80nan, mimic-sofa-donor_tmatch_20nan, tic-tac-toe_60nan | e236-block1, e236-block4, e237-block1 |
| v2 | TabPFN v2 | macro-F1 | better → none | 1 | mimic-cardio_natural | e236-block4 |
| v2 | bar | MAE (z) | better → none | 1 | diabetes_60nan | e236-block1 |
| v2 | bar | MAE (z) | worse → none | 1 | climate-model-simulation-crashes_20nan | e236-block1 |
| v2 | bar | impute_score | better → none | 1 | biodeg_probit_60nan | e236-block3, e237-block3 |
| v2 | bar | impute_score | worse → none | 2 | cmc_80nan, splice_40nan | e236-block1, e236-block1-baselines, e237-block1, e237-block1-baselines |
| v2 | bar | macro-F1 | better → none | 1 | cmc_80nan | e236-block1 |
| v2 | mean/mode | impute_score | worse → none | 1 | cmc_80nan | e236-block1-baselines, e237-block1-baselines |
| v2 | missForest | RMSE (z) | worse → none | 1 | biodeg_probit_60nan | e236-block3 |
| v2 | missForest | impute_score | better → none | 1 | cmc_20nan | e236-block1, e236-block1-baselines, e237-block1, e237-block1-baselines |
| v2 | missForest | macro-F1 | worse → none | 1 | cmc_80nan | e236-block1 |
| v2 | strong_live | MAE (z) | better → none | 1 | churn_60nan | e236-block1 |
| v2 | strong_live | MAE (z) | worse → none | 1 | climate-model-simulation-crashes_20nan | e236-block1 |
| v2 | strong_live | RMSE (z) | worse → none | 1 | biodeg_probit_60nan | e236-block3 |
| v2 | strong_live | impute_score | better → none | 1 | tic-tac-toe_40nan | e236-block1, e236-block1-baselines, e237-block1, e237-block1-baselines |
| v2 | strong_live | macro-F1 | better → none | 1 | cmc_80nan | e236-block1 |
| v2 | v1 | MAE (z) | better → none | 1 | steel-plates-fault_60nan | e236-block1 |
| v2 | v1 | RMSE (z) | better → none | 1 | texture_80nan | e236-block1 |
| v2 | v1 | impute_score | better → none | 1 | texture_80nan | e236-block1 |

### D17.3 Block-level calls that change: 2 of 35

- `e237-block3`, B2 against missForest: mixed (5 / 1 / 2) → supported (5 / 2 / 1)
- `e237-block3`, B2 against strong_live: mixed (5 / 1 / 2) → supported (5 / 2 / 1)

Every call, with its impute_score tally (better / none / worse). The calls against single opponents in Block 1 rest on a Wilcoxon over the gaps, which no interval enters:

| report | comparison | call at 1/4 | tally at 1/4 | call at 2/7 | tally at 2/7 | changes |
|---|---|---|---|---|---|---|
| `e236-block1` | v2 against v1 | MIXED | 9 / 34 / 5 | MIXED | 8 / 35 / 5 | no |
| `e236-block1` | v2 against bar | v2 ahead of bar | 30 / 13 / 5 | v2 ahead of bar | 30 / 15 / 3 | no |
| `e236-block1` | v2 against missForest | v2 ahead of missForest | 28 / 16 / 4 | v2 ahead of missForest | 27 / 17 / 4 | no |
| `e236-block1` | v2 against strong_live | no call | 15 / 22 / 11 | no call | 14 / 23 / 11 | no |
| `e236-block1` | v2 against TabPFN v2 | no call | 3 / 22 / 23 | no call | 3 / 24 / 21 | no |
| `e236-block1` | v2 against ReMasker | v2 ahead of ReMasker | 28 / 3 / 1 | v2 ahead of ReMasker | 28 / 3 / 1 | no |
| `e236-block2` | v2 against v1 | mixed | 5 / 10 / 1 | mixed | 5 / 10 / 1 | no |
| `e236-block2` | v2 against bar | supported | 15 / 1 / 0 | supported | 15 / 1 / 0 | no |
| `e236-block2` | v2 against missForest | mixed | 6 / 9 / 1 | mixed | 6 / 9 / 1 | no |
| `e236-block2` | v2 against strong_live | mixed | 6 / 9 / 1 | mixed | 6 / 9 / 1 | no |
| `e236-block2` | v2 against TabPFN v2 | mixed | 5 / 6 / 5 | mixed | 5 / 6 / 5 | no |
| `e236-block3` | v2 against v1 | refuted | 1 / 5 / 2 | refuted | 1 / 5 / 2 | no |
| `e236-block3` | v2 against bar | supported | 6 / 2 / 0 | supported | 5 / 3 / 0 | no |
| `e236-block3` | v2 against missForest | supported | 4 / 4 / 0 | supported | 4 / 4 / 0 | no |
| `e236-block3` | v2 against strong_live | supported | 4 / 4 / 0 | supported | 4 / 4 / 0 | no |
| `e236-block3` | v2 against TabPFN v2 | mixed | 2 / 4 / 2 | mixed | 2 / 4 / 2 | no |
| `e237-block1` | B2 against v1 | MIXED | 6 / 37 / 5 | MIXED | 6 / 37 / 5 | no |
| `e237-block1` | B2 against v2 | MIXED | 1 / 46 / 1 | MIXED | 1 / 46 / 1 | no |
| `e237-block1` | B2 against bar | B2 ahead of bar | 29 / 13 / 6 | B2 ahead of bar | 28 / 15 / 5 | no |
| `e237-block1` | B2 against missForest | B2 ahead of missForest | 26 / 17 / 5 | B2 ahead of missForest | 25 / 18 / 5 | no |
| `e237-block1` | B2 against strong_live | no call | 17 / 18 / 13 | no call | 16 / 21 / 11 | no |
| `e237-block1` | B2 against TabPFN v2 | no call | 3 / 20 / 25 | no call | 3 / 21 / 24 | no |
| `e237-block1` | B2 against ReMasker | B2 ahead of ReMasker | 27 / 4 / 1 | B2 ahead of ReMasker | 27 / 4 / 1 | no |
| `e237-block3` | B2 against v1 | mixed | 1 / 7 / 0 | mixed | 1 / 7 / 0 | no |
| `e237-block3` | B2 against v2 | mixed | 3 / 5 / 0 | mixed | 2 / 6 / 0 | no |
| `e237-block3` | B2 against bar | supported | 6 / 2 / 0 | supported | 6 / 2 / 0 | no |
| `e237-block3` | B2 against missForest | mixed | 5 / 1 / 2 | supported | 5 / 2 / 1 | **yes** |
| `e237-block3` | B2 against strong_live | mixed | 5 / 1 / 2 | supported | 5 / 2 / 1 | **yes** |
| `e237-block3` | B2 against TabPFN v2 | mixed | 2 / 4 / 2 | mixed | 2 / 4 / 2 | no |
| `e238-macode-b1` | B2 against MaCoDE | B2 AHEAD OF MACODE | 39 / 9 / 0 | B2 AHEAD OF MACODE | 39 / 9 / 0 | no |
| `e238-macode-b2` | B2 against MaCoDE | B2 AHEAD | 15 / 0 / 1 | B2 AHEAD | 15 / 0 / 1 | no |
| `e238-macode-b3` | B2 against MaCoDE | B2 AHEAD | 8 / 0 / 0 | B2 AHEAD | 8 / 0 / 0 | no |
| `e238-notmiwae` | B2 against not-MIWAE (mean fill) | B2 AHEAD | 2 / 1 / 1 | B2 AHEAD | 2 / 1 / 1 | no |
| `e238-remasker-b2` | B2 against ReMasker | B2 AHEAD | 16 / 0 / 0 | B2 AHEAD | 16 / 0 / 0 | no |
| `e238-remasker-b3` | B2 against ReMasker | B2 AHEAD | 8 / 0 / 0 | B2 AHEAD | 8 / 0 / 0 | no |
