# E263: B2 under MAR on Block 1's 12 tables (ticket 132)

Read 2026-12-24 13:29 GMT-3 from commit `c929d993b9c97ff8fd366549fb6b9dcd936360df`, command `scripts/explore/e263_read.py read e263`, 8 processes.

These tables and seeds were read under MCAR (E236 to E242, E253) and B2 was chosen knowing part of that; the gaps are new.

## Coverage and checks

| source: items present / expected | marf_20nan | marfctl_20nan | marf_60nan | marfctl_60nan |
|---|---|---|---|---|
| B2, its ledgers and nine live baselines | 36 / 36 | 36 / 36 | 36 / 36 | 36 / 36 |
| classics | 36 / 36 | 36 / 36 | 36 / 36 | 36 / 36 |
| tabpfn | 36 / 36 | 36 / 36 | 36 / 36 | 36 / 36 |
| macode | 36 / 36 | - | 36 / 36 | - |
| remasker | 24 / 24 | - | 24 / 24 | - |
| hyperimpute | 36 / 36 | - | 36 / 36 | - |
| gain | 36 / 36 | - | 36 / 36 | - |

Every check passed: mean/mode of every offline CSV equal to the B2 run's (rel 1e-6); every ledger the gaps of its rebuilt fold, with the complete table's values; every fills file on the ledger's cells; every fill, the refitted classics' against the B2 run's record, rescoring within 0.005; both variants of a MAR pair on the same rows. None is beyond rel 1e-6.

Fewer than 15 fold pairs:

none.

Lower is better on every score. Gap = (B2 − opponent) / opponent of the paired fold means; negative, B2 is ahead. NB: Nadeau–Bengio's 95% interval over the (seed, fold) pairs at that test/train ratio, better / none / worse for B2; 1/4 is the registered one and 2/7 the folds' real ratio. `bar` is the best of mean/mode, kNN-5, kNN-10, HGB and LightGBM, `strong_live` the best of missForest, condexp, SoftImpute and ICE, `strong` those four and TabPFN v2; each is chosen per run on the five-fold mean of the score being read. HyperImpute (transductive) sees the test rows' observed cells; every other method is fitted on the training rows only.

## 1. Level under MAR, `impute_score`

Two-sided Wilcoxon over the tables' gaps, Holm over the eight opponents within a rate. B2 ahead or behind at Holm p < 0.05, the side being the sign of the rank sum; no call otherwise. ReMasker has the 8 numerical tables, so its raw p is never under 0.0078 and it can be called only when at least two other opponents have a smaller p.

### MAR at 20nan

| B2 against | tables | median gap | Wilcoxon p | Holm p | call | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|---|---|
| `bar` | 12 | -2.2% | 0.0522 | 0.209 | **no call** | 3 / 8 / 1 | 3 / 8 / 1 |
| missForest | 12 | -4.1% | 0.0771 | 0.231 | **no call** | 4 / 7 / 1 | 4 / 7 / 1 |
| `strong_live` | 12 | +1.0% | 0.569 | 1 | **no call** | 1 / 8 / 3 | 1 / 8 / 3 |
| TabPFN v2 | 12 | +3.3% | 0.00488 | 0.0293 | **B2 behind TabPFN v2** | 0 / 5 / 7 | 0 / 6 / 6 |
| MaCoDE | 12 | -12.2% | 0.000977 | 0.00684 | **B2 ahead of MaCoDE** | 8 / 4 / 0 | 8 / 4 / 0 |
| ReMasker | 8 | -27.3% | 0.00781 | 0.0391 | **B2 ahead of ReMasker** | 6 / 2 / 0 | 6 / 2 / 0 |
| HyperImpute (transductive) | 12 | -0.3% | 0.91 | 1 | **no call** | 2 / 6 / 4 | 2 / 6 / 4 |
| GAIN (inductive) | 12 | -27.5% | 0.000488 | 0.00391 | **B2 ahead of GAIN (inductive)** | 11 / 1 / 0 | 11 / 1 / 0 |

### MAR at 60nan

| B2 against | tables | median gap | Wilcoxon p | Holm p | call | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|---|---|
| `bar` | 12 | -3.5% | 0.0122 | 0.0488 | **B2 ahead of `bar`** | 4 / 6 / 2 | 4 / 6 / 2 |
| missForest | 12 | -7.0% | 0.000488 | 0.00391 | **B2 ahead of missForest** | 8 / 4 / 0 | 8 / 4 / 0 |
| `strong_live` | 12 | -4.7% | 0.064 | 0.128 | **no call** | 8 / 2 / 2 | 7 / 3 / 2 |
| TabPFN v2 | 12 | +3.3% | 0.0425 | 0.127 | **no call** | 0 / 6 / 6 | 0 / 7 / 5 |
| MaCoDE | 12 | -11.2% | 0.000488 | 0.00391 | **B2 ahead of MaCoDE** | 10 / 2 / 0 | 10 / 2 / 0 |
| ReMasker | 8 | -16.5% | 0.00781 | 0.0391 | **B2 ahead of ReMasker** | 8 / 0 / 0 | 8 / 0 / 0 |
| HyperImpute (transductive) | 12 | -6.2% | 0.11 | 0.128 | **no call** | 6 / 4 / 2 | 6 / 4 / 2 |
| GAIN (inductive) | 12 | -21.0% | 0.000488 | 0.00391 | **B2 ahead of GAIN (inductive)** | 11 / 1 / 0 | 11 / 1 / 0 |

## 2. Cost of the mechanism, `impute_score`

Per table, (B2 − rival) on `marf` minus the same on `marfctl`, paired by seed and fold, in the score's points; above 0, MAR costs B2 ground. The rival is chosen in each variant apart. Two-sided Wilcoxon over the tables, Holm over the two rates within a rival. `strong` is primary, `bar` secondary.

| rival | rate | tables | median contrast | tables above 0 | Wilcoxon p | Holm p | call | B2 gains / none / loses, NB 1/4 | B2 gains / none / loses, NB 2/7 |
|---|---|---|---|---|---|---|---|---|---|
| `strong` | 20nan | 12 | +0.0040 | 8 of 12 | 0.301 | 0.603 | **no cost detected** | 1 / 10 / 1 | 1 / 10 / 1 |
| `strong` | 60nan | 12 | -0.0014 | 5 of 12 | 0.622 | 0.622 | **no cost detected** | 1 / 11 / 0 | 1 / 11 / 0 |
| `bar` | 20nan | 12 | +0.0014 | 7 of 12 | 0.519 | 0.519 | **no cost detected** | 0 / 12 / 0 | 0 / 12 / 0 |
| `bar` | 60nan | 12 | +0.0062 | 8 of 12 | 0.11 | 0.22 | **no cost detected** | 0 / 12 / 0 | 0 / 12 / 0 |

### Per table

| rival | rate | table | fold pairs | B2 − rival, MAR | same, control | contrast | NB 1/4, 95% | NB 2/7, 95% |
|---|---|---|---|---|---|---|---|---|
| `strong` | 20nan | climate-model-simulation-crashes | 15 | +0.0140 | +0.0162 | -0.0023 | [-0.0338, +0.0293] none | [-0.0355, +0.0310] none |
| `strong` | 20nan | wall-robot-navigation | 15 | +0.0176 | +0.0128 | +0.0048 | [-0.0149, +0.0245] none | [-0.0160, +0.0255] none |
| `strong` | 20nan | tic-tac-toe | 15 | -0.0142 | +0.0054 | -0.0196 | [-0.1182, +0.0789] none | [-0.1236, +0.0843] none |
| `strong` | 20nan | mfeat-zernike | 15 | +0.0878 | +0.0794 | +0.0084 | [-0.0035, +0.0203] none | [-0.0041, +0.0209] none |
| `strong` | 20nan | segment | 15 | +0.0368 | +0.0218 | +0.0150 | [-0.1486, +0.1786] none | [-0.1576, +0.1875] none |
| `strong` | 20nan | cmc | 15 | +0.0152 | +0.0284 | -0.0132 | [-0.1024, +0.0759] none | [-0.1073, +0.0808] none |
| `strong` | 20nan | steel-plates-fault | 15 | +0.0718 | +0.0324 | +0.0394 | [+0.0028, +0.0760] worse | [+0.0008, +0.0780] worse |
| `strong` | 20nan | wdbc | 15 | +0.0896 | +0.0670 | +0.0226 | [-0.0348, +0.0800] none | [-0.0379, +0.0831] none |
| `strong` | 20nan | texture | 15 | +0.0095 | +0.0169 | -0.0075 | [-0.0118, -0.0031] better | [-0.0121, -0.0029] better |
| `strong` | 20nan | churn | 15 | +0.0099 | +0.0059 | +0.0039 | [-0.0062, +0.0140] none | [-0.0067, +0.0146] none |
| `strong` | 20nan | diabetes | 15 | +0.0277 | +0.0236 | +0.0040 | [-0.0437, +0.0517] none | [-0.0463, +0.0544] none |
| `strong` | 20nan | splice | 15 | +0.0341 | +0.0310 | +0.0031 | [-0.0115, +0.0177] none | [-0.0123, +0.0185] none |
| `strong` | 60nan | climate-model-simulation-crashes | 15 | +0.0203 | +0.0096 | +0.0108 | [-0.0125, +0.0340] none | [-0.0137, +0.0352] none |
| `strong` | 60nan | wall-robot-navigation | 15 | +0.0379 | +0.0365 | +0.0014 | [-0.0083, +0.0111] none | [-0.0088, +0.0117] none |
| `strong` | 60nan | tic-tac-toe | 15 | -0.0062 | +0.0304 | -0.0367 | [-0.0974, +0.0241] none | [-0.1008, +0.0274] none |
| `strong` | 60nan | mfeat-zernike | 15 | +0.0662 | +0.0685 | -0.0023 | [-0.0097, +0.0051] none | [-0.0101, +0.0055] none |
| `strong` | 60nan | segment | 15 | +0.0038 | -0.0008 | +0.0046 | [-0.0639, +0.0731] none | [-0.0676, +0.0769] none |
| `strong` | 60nan | cmc | 15 | +0.0250 | +0.0265 | -0.0014 | [-0.0706, +0.0678] none | [-0.0744, +0.0716] none |
| `strong` | 60nan | steel-plates-fault | 15 | +0.0263 | +0.0390 | -0.0128 | [-0.0372, +0.0116] none | [-0.0385, +0.0130] none |
| `strong` | 60nan | wdbc | 15 | +0.0982 | +0.0996 | -0.0014 | [-0.0589, +0.0562] none | [-0.0620, +0.0593] none |
| `strong` | 60nan | texture | 15 | -0.0135 | +0.0116 | -0.0251 | [-0.0382, -0.0120] better | [-0.0389, -0.0113] better |
| `strong` | 60nan | churn | 15 | +0.0292 | +0.0197 | +0.0095 | [-0.0022, +0.0212] none | [-0.0029, +0.0219] none |
| `strong` | 60nan | diabetes | 15 | +0.0397 | +0.0279 | +0.0119 | [-0.0316, +0.0553] none | [-0.0340, +0.0577] none |
| `strong` | 60nan | splice | 15 | +0.0035 | +0.0117 | -0.0082 | [-0.0208, +0.0044] none | [-0.0215, +0.0051] none |
| `bar` | 20nan | climate-model-simulation-crashes | 15 | +0.0088 | +0.0132 | -0.0044 | [-0.0356, +0.0269] none | [-0.0374, +0.0286] none |
| `bar` | 20nan | wall-robot-navigation | 15 | -0.0105 | -0.0131 | +0.0026 | [-0.0197, +0.0250] none | [-0.0210, +0.0262] none |
| `bar` | 20nan | tic-tac-toe | 15 | -0.2239 | -0.2062 | -0.0177 | [-0.1136, +0.0782] none | [-0.1188, +0.0835] none |
| `bar` | 20nan | mfeat-zernike | 15 | -0.0035 | -0.0093 | +0.0058 | [-0.0030, +0.0146] none | [-0.0035, +0.0151] none |
| `bar` | 20nan | segment | 15 | +0.0058 | +0.0109 | -0.0051 | [-0.1203, +0.1101] none | [-0.1267, +0.1164] none |
| `bar` | 20nan | cmc | 15 | -0.0517 | -0.0600 | +0.0083 | [-0.1165, +0.1330] none | [-0.1233, +0.1399] none |
| `bar` | 20nan | steel-plates-fault | 15 | +0.0008 | -0.0055 | +0.0063 | [-0.0430, +0.0557] none | [-0.0458, +0.0584] none |
| `bar` | 20nan | wdbc | 15 | -0.0249 | -0.0236 | -0.0012 | [-0.0429, +0.0404] none | [-0.0452, +0.0427] none |
| `bar` | 20nan | texture | 15 | -0.0079 | -0.0080 | +0.0002 | [-0.0044, +0.0047] none | [-0.0046, +0.0050] none |
| `bar` | 20nan | churn | 15 | -0.0347 | -0.0337 | -0.0010 | [-0.0221, +0.0202] none | [-0.0233, +0.0213] none |
| `bar` | 20nan | diabetes | 15 | -0.0242 | -0.0391 | +0.0149 | [-0.0264, +0.0562] none | [-0.0286, +0.0584] none |
| `bar` | 20nan | splice | 15 | +0.0403 | +0.0373 | +0.0030 | [-0.0128, +0.0188] none | [-0.0136, +0.0197] none |
| `bar` | 60nan | climate-model-simulation-crashes | 15 | +0.0182 | +0.0110 | +0.0071 | [-0.0126, +0.0269] none | [-0.0137, +0.0280] none |
| `bar` | 60nan | wall-robot-navigation | 15 | -0.0299 | -0.0324 | +0.0025 | [-0.0108, +0.0158] none | [-0.0115, +0.0165] none |
| `bar` | 60nan | tic-tac-toe | 15 | -0.0362 | -0.0515 | +0.0153 | [-0.0429, +0.0735] none | [-0.0461, +0.0767] none |
| `bar` | 60nan | mfeat-zernike | 15 | -0.0206 | -0.0165 | -0.0040 | [-0.0144, +0.0063] none | [-0.0149, +0.0068] none |
| `bar` | 60nan | segment | 15 | -0.0286 | -0.0414 | +0.0128 | [-0.0495, +0.0752] none | [-0.0529, +0.0786] none |
| `bar` | 60nan | cmc | 15 | -0.0194 | -0.0446 | +0.0252 | [-0.0462, +0.0966] none | [-0.0501, +0.1005] none |
| `bar` | 60nan | steel-plates-fault | 15 | -0.0167 | -0.0101 | -0.0065 | [-0.0273, +0.0142] none | [-0.0284, +0.0153] none |
| `bar` | 60nan | wdbc | 15 | -0.0091 | -0.0186 | +0.0095 | [-0.0138, +0.0329] none | [-0.0151, +0.0342] none |
| `bar` | 60nan | texture | 15 | -0.0395 | -0.0330 | -0.0065 | [-0.0146, +0.0017] none | [-0.0151, +0.0021] none |
| `bar` | 60nan | churn | 15 | -0.0415 | -0.0468 | +0.0053 | [-0.0095, +0.0201] none | [-0.0103, +0.0209] none |
| `bar` | 60nan | diabetes | 15 | +0.0081 | -0.0150 | +0.0231 | [-0.0179, +0.0640] none | [-0.0201, +0.0663] none |
| `bar` | 60nan | splice | 15 | +0.0159 | +0.0235 | -0.0075 | [-0.0179, +0.0028] none | [-0.0184, +0.0034] none |

## 3. Per table, `impute_score`

### MAR at 20nan

| table | opponent (a tier's member per seed) | fold pairs | B2 | opponent | gap | B2 − opponent | NB 1/4, 95% | NB 2/7, 95% |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | `bar` (mean_mode, mean_mode, mean_mode) | 15 | 1.0088 | 1.0000 | +0.9% | +0.0088 | [-0.0040, +0.0216] none | [-0.0047, +0.0223] none |
| climate-model-simulation-crashes | missForest | 15 | 1.0088 | 1.0277 | -1.8% | -0.0189 | [-0.0396, +0.0018] none | [-0.0407, +0.0029] none |
| climate-model-simulation-crashes | `strong_live` (ice, ice, ice) | 15 | 1.0088 | 1.0002 | +0.9% | +0.0087 | [-0.0041, +0.0214] none | [-0.0048, +0.0221] none |
| climate-model-simulation-crashes | TabPFN v2 | 15 | 1.0088 | 0.9949 | +1.4% | +0.0140 | [+0.0001, +0.0278] worse | [-0.0006, +0.0286] none |
| climate-model-simulation-crashes | MaCoDE | 15 | 1.0088 | 1.1402 | -11.5% | -0.1314 | [-0.1749, -0.0879] better | [-0.1773, -0.0855] better |
| climate-model-simulation-crashes | ReMasker | 15 | 1.0088 | 1.1029 | -8.5% | -0.0940 | [-0.1909, +0.0028] none | [-0.1962, +0.0081] none |
| climate-model-simulation-crashes | HyperImpute (transductive) | 15 | 1.0088 | 1.0092 | -0.0% | -0.0004 | [-0.0162, +0.0155] none | [-0.0171, +0.0164] none |
| climate-model-simulation-crashes | GAIN (inductive) | 15 | 1.0088 | 1.1644 | -13.4% | -0.1556 | [-0.2106, -0.1005] better | [-0.2137, -0.0975] better |
| wall-robot-navigation | `bar` (hgb, hgb, hgb) | 15 | 0.5276 | 0.5381 | -1.9% | -0.0105 | [-0.0237, +0.0027] none | [-0.0244, +0.0035] none |
| wall-robot-navigation | missForest | 15 | 0.5276 | 0.5385 | -2.0% | -0.0109 | [-0.0266, +0.0048] none | [-0.0275, +0.0057] none |
| wall-robot-navigation | `strong_live` (missforest, missforest, missforest) | 15 | 0.5276 | 0.5385 | -2.0% | -0.0109 | [-0.0266, +0.0048] none | [-0.0275, +0.0057] none |
| wall-robot-navigation | TabPFN v2 | 15 | 0.5276 | 0.5100 | +3.5% | +0.0176 | [+0.0041, +0.0312] worse | [+0.0033, +0.0320] worse |
| wall-robot-navigation | MaCoDE | 15 | 0.5276 | 0.5537 | -4.7% | -0.0261 | [-0.0485, -0.0037] better | [-0.0497, -0.0025] better |
| wall-robot-navigation | ReMasker | 15 | 0.5276 | 0.5913 | -10.8% | -0.0636 | [-0.0793, -0.0480] better | [-0.0801, -0.0472] better |
| wall-robot-navigation | HyperImpute (transductive) | 15 | 0.5276 | 0.5507 | -4.2% | -0.0230 | [-0.0406, -0.0055] better | [-0.0416, -0.0045] better |
| wall-robot-navigation | GAIN (inductive) | 15 | 0.5276 | 0.9875 | -46.6% | -0.4599 | [-0.4919, -0.4279] better | [-0.4937, -0.4261] better |
| tic-tac-toe | `bar` (hgb, hgb, hgb) | 15 | 0.6214 | 0.8453 | -26.5% | -0.2239 | [-0.2888, -0.1589] better | [-0.2924, -0.1553] better |
| tic-tac-toe | missForest | 15 | 0.6214 | 0.9967 | -37.7% | -0.3753 | [-0.4622, -0.2884] better | [-0.4670, -0.2836] better |
| tic-tac-toe | `strong_live` (ice, ice, ice) | 15 | 0.6214 | 0.6428 | -3.3% | -0.0214 | [-0.0757, +0.0329] none | [-0.0787, +0.0359] none |
| tic-tac-toe | TabPFN v2 | 15 | 0.6214 | 0.6406 | -3.0% | -0.0191 | [-0.0654, +0.0272] none | [-0.0679, +0.0297] none |
| tic-tac-toe | MaCoDE | 15 | 0.6214 | 0.6281 | -1.1% | -0.0066 | [-0.0366, +0.0234] none | [-0.0383, +0.0250] none |
| tic-tac-toe | HyperImpute (transductive) | 15 | 0.6214 | 0.8537 | -27.2% | -0.2323 | [-0.3006, -0.1640] better | [-0.3044, -0.1602] better |
| tic-tac-toe | GAIN (inductive) | 15 | 0.6214 | 0.9485 | -34.5% | -0.3271 | [-0.4050, -0.2491] better | [-0.4092, -0.2449] better |
| mfeat-zernike | `bar` (lgbm, lgbm, lgbm) | 15 | 0.3037 | 0.3071 | -1.1% | -0.0035 | [-0.0111, +0.0042] none | [-0.0116, +0.0046] none |
| mfeat-zernike | missForest | 15 | 0.3037 | 0.3211 | -5.4% | -0.0174 | [-0.0245, -0.0104] better | [-0.0249, -0.0100] better |
| mfeat-zernike | `strong_live` (ice, ice, ice) | 15 | 0.3037 | 0.3116 | -2.6% | -0.0080 | [-0.0178, +0.0019] none | [-0.0184, +0.0025] none |
| mfeat-zernike | TabPFN v2 | 15 | 0.3037 | 0.2159 | +40.7% | +0.0878 | [+0.0800, +0.0956] worse | [+0.0796, +0.0960] worse |
| mfeat-zernike | MaCoDE | 15 | 0.3037 | 0.6019 | -49.5% | -0.2982 | [-0.3191, -0.2772] better | [-0.3203, -0.2761] better |
| mfeat-zernike | ReMasker | 15 | 0.3037 | 0.5022 | -39.5% | -0.1985 | [-0.2230, -0.1741] better | [-0.2243, -0.1727] better |
| mfeat-zernike | HyperImpute (transductive) | 15 | 0.3037 | 0.2912 | +4.3% | +0.0124 | [+0.0028, +0.0221] worse | [+0.0023, +0.0226] worse |
| mfeat-zernike | GAIN (inductive) | 15 | 0.3037 | 0.5918 | -48.7% | -0.2881 | [-0.3075, -0.2687] better | [-0.3086, -0.2676] better |
| segment | `bar` (hgb, hgb, hgb) | 15 | 0.5407 | 0.5348 | +1.1% | +0.0058 | [-0.0929, +0.1045] none | [-0.0983, +0.1099] none |
| segment | missForest | 15 | 0.5407 | 0.5048 | +7.1% | +0.0358 | [-0.0868, +0.1585] none | [-0.0936, +0.1652] none |
| segment | `strong_live` (missforest, missforest, missforest) | 15 | 0.5407 | 0.5048 | +7.1% | +0.0358 | [-0.0868, +0.1585] none | [-0.0936, +0.1652] none |
| segment | TabPFN v2 | 15 | 0.5407 | 0.5068 | +6.7% | +0.0338 | [-0.1061, +0.1738] none | [-0.1138, +0.1814] none |
| segment | MaCoDE | 15 | 0.5407 | 0.5710 | -5.3% | -0.0303 | [-0.1418, +0.0812] none | [-0.1479, +0.0873] none |
| segment | ReMasker | 15 | 0.5407 | 0.8429 | -35.9% | -0.3022 | [-0.6180, +0.0136] none | [-0.6354, +0.0309] none |
| segment | HyperImpute (transductive) | 15 | 0.5407 | 0.5297 | +2.1% | +0.0109 | [-0.0961, +0.1180] none | [-0.1020, +0.1239] none |
| segment | GAIN (inductive) | 15 | 0.5407 | 0.7534 | -28.2% | -0.2127 | [-0.3388, -0.0866] better | [-0.3457, -0.0797] better |
| cmc | `bar` (knn10, knn10, knn10) | 15 | 0.8714 | 0.9231 | -5.6% | -0.0517 | [-0.1409, +0.0374] none | [-0.1458, +0.0423] none |
| cmc | missForest | 15 | 0.8714 | 0.9408 | -7.4% | -0.0694 | [-0.1483, +0.0095] none | [-0.1527, +0.0139] none |
| cmc | `strong_live` (ice, ice, ice) | 15 | 0.8714 | 0.8664 | +0.6% | +0.0050 | [-0.0494, +0.0594] none | [-0.0524, +0.0623] none |
| cmc | TabPFN v2 | 15 | 0.8714 | 0.8562 | +1.8% | +0.0152 | [-0.0444, +0.0748] none | [-0.0476, +0.0780] none |
| cmc | MaCoDE | 15 | 0.8714 | 0.9327 | -6.6% | -0.0613 | [-0.1280, +0.0054] none | [-0.1316, +0.0091] none |
| cmc | HyperImpute (transductive) | 15 | 0.8714 | 0.9178 | -5.1% | -0.0464 | [-0.1359, +0.0430] none | [-0.1408, +0.0479] none |
| cmc | GAIN (inductive) | 15 | 0.8714 | 1.1884 | -26.7% | -0.3169 | [-0.4816, -0.1522] better | [-0.4907, -0.1432] better |
| steel-plates-fault | `bar` (lgbm, hgb, hgb) | 15 | 0.3612 | 0.3604 | +0.2% | +0.0008 | [-0.0453, +0.0469] none | [-0.0478, +0.0494] none |
| steel-plates-fault | missForest | 15 | 0.3612 | 0.4254 | -15.1% | -0.0641 | [-0.1115, -0.0168] better | [-0.1141, -0.0142] better |
| steel-plates-fault | `strong_live` (missforest, missforest, missforest) | 15 | 0.3612 | 0.4254 | -15.1% | -0.0641 | [-0.1115, -0.0168] better | [-0.1141, -0.0142] better |
| steel-plates-fault | TabPFN v2 | 15 | 0.3612 | 0.2894 | +24.8% | +0.0718 | [+0.0391, +0.1046] worse | [+0.0373, +0.1064] worse |
| steel-plates-fault | MaCoDE | 15 | 0.3612 | 0.4840 | -25.4% | -0.1227 | [-0.1733, -0.0722] better | [-0.1760, -0.0695] better |
| steel-plates-fault | ReMasker | 15 | 0.3612 | 0.5772 | -37.4% | -0.2159 | [-0.3068, -0.1251] better | [-0.3117, -0.1201] better |
| steel-plates-fault | HyperImpute (transductive) | 15 | 0.3612 | 0.4422 | -18.3% | -0.0809 | [-0.1785, +0.0167] none | [-0.1839, +0.0221] none |
| steel-plates-fault | GAIN (inductive) | 15 | 0.3612 | 0.6458 | -44.1% | -0.2845 | [-0.3358, -0.2332] better | [-0.3386, -0.2304] better |
| wdbc | `bar` (hgb, lgbm, hgb) | 15 | 0.4739 | 0.4988 | -5.0% | -0.0249 | [-0.0535, +0.0037] none | [-0.0550, +0.0053] none |
| wdbc | missForest | 15 | 0.4739 | 0.4958 | -4.4% | -0.0219 | [-0.0583, +0.0145] none | [-0.0603, +0.0165] none |
| wdbc | `strong_live` (ice, ice, condexp) | 15 | 0.4739 | 0.4640 | +2.1% | +0.0099 | [-0.0680, +0.0877] none | [-0.0723, +0.0920] none |
| wdbc | TabPFN v2 | 15 | 0.4739 | 0.3843 | +23.3% | +0.0896 | [+0.0471, +0.1321] worse | [+0.0448, +0.1344] worse |
| wdbc | MaCoDE | 15 | 0.4739 | 0.7496 | -36.8% | -0.2757 | [-0.3176, -0.2339] better | [-0.3199, -0.2316] better |
| wdbc | ReMasker | 15 | 0.4739 | 0.7000 | -32.3% | -0.2261 | [-0.2947, -0.1575] better | [-0.2985, -0.1538] better |
| wdbc | HyperImpute (transductive) | 15 | 0.4739 | 0.4005 | +18.3% | +0.0734 | [+0.0302, +0.1166] worse | [+0.0278, +0.1190] worse |
| wdbc | GAIN (inductive) | 15 | 0.4739 | 0.5929 | -20.1% | -0.1190 | [-0.1628, -0.0752] better | [-0.1652, -0.0728] better |
| texture | `bar` (lgbm, lgbm, lgbm) | 15 | 0.1077 | 0.1156 | -6.8% | -0.0079 | [-0.0130, -0.0027] better | [-0.0133, -0.0024] better |
| texture | missForest | 15 | 0.1077 | 0.1147 | -6.1% | -0.0070 | [-0.0140, +0.0001] none | [-0.0144, +0.0004] none |
| texture | `strong_live` (ice, ice, ice) | 15 | 0.1077 | 0.0983 | +9.6% | +0.0095 | [+0.0033, +0.0156] worse | [+0.0030, +0.0159] worse |
| texture | TabPFN v2 | 15 | 0.1077 | 0.1072 | +0.5% | +0.0006 | [-0.0261, +0.0272] none | [-0.0276, +0.0287] none |
| texture | MaCoDE | 15 | 0.1077 | 0.1746 | -38.3% | -0.0669 | [-0.0871, -0.0466] better | [-0.0882, -0.0455] better |
| texture | ReMasker | 15 | 0.1077 | 0.1385 | -22.2% | -0.0308 | [-0.0373, -0.0243] better | [-0.0376, -0.0239] better |
| texture | HyperImpute (transductive) | 15 | 0.1077 | 0.0853 | +26.2% | +0.0224 | [+0.0206, +0.0242] worse | [+0.0205, +0.0243] worse |
| texture | GAIN (inductive) | 15 | 0.1077 | 0.2075 | -48.1% | -0.0998 | [-0.1141, -0.0855] better | [-0.1149, -0.0847] better |
| churn | `bar` (hgb, lgbm, hgb) | 15 | 0.7179 | 0.7526 | -4.6% | -0.0347 | [-0.0540, -0.0153] better | [-0.0551, -0.0142] better |
| churn | missForest | 15 | 0.7179 | 0.7460 | -3.8% | -0.0281 | [-0.0490, -0.0071] better | [-0.0502, -0.0060] better |
| churn | `strong_live` (ice, ice, ice) | 15 | 0.7179 | 0.7101 | +1.1% | +0.0078 | [+0.0009, +0.0147] worse | [+0.0005, +0.0151] worse |
| churn | TabPFN v2 | 15 | 0.7179 | 0.7080 | +1.4% | +0.0099 | [+0.0033, +0.0165] worse | [+0.0029, +0.0169] worse |
| churn | MaCoDE | 15 | 0.7179 | 0.8266 | -13.2% | -0.1087 | [-0.1281, -0.0893] better | [-0.1292, -0.0882] better |
| churn | HyperImpute (transductive) | 15 | 0.7179 | 0.7538 | -4.8% | -0.0358 | [-0.0973, +0.0256] none | [-0.1007, +0.0290] none |
| churn | GAIN (inductive) | 15 | 0.7179 | 0.8755 | -18.0% | -0.1576 | [-0.2235, -0.0917] better | [-0.2271, -0.0881] better |
| diabetes | `bar` (knn10, knn10, knn10) | 15 | 0.9265 | 0.9507 | -2.5% | -0.0242 | [-0.0517, +0.0033] none | [-0.0532, +0.0048] none |
| diabetes | missForest | 15 | 0.9265 | 0.9062 | +2.2% | +0.0203 | [-0.0094, +0.0500] none | [-0.0111, +0.0517] none |
| diabetes | `strong_live` (missforest, missforest, missforest) | 15 | 0.9265 | 0.9062 | +2.2% | +0.0203 | [-0.0094, +0.0500] none | [-0.0111, +0.0517] none |
| diabetes | TabPFN v2 | 15 | 0.9265 | 0.8988 | +3.1% | +0.0277 | [-0.0111, +0.0665] none | [-0.0133, +0.0686] none |
| diabetes | MaCoDE | 15 | 0.9265 | 1.0644 | -13.0% | -0.1379 | [-0.1874, -0.0884] better | [-0.1901, -0.0857] better |
| diabetes | ReMasker | 15 | 0.9265 | 1.1525 | -19.6% | -0.2260 | [-0.3650, -0.0871] better | [-0.3726, -0.0795] better |
| diabetes | HyperImpute (transductive) | 15 | 0.9265 | 0.9320 | -0.6% | -0.0055 | [-0.0464, +0.0354] none | [-0.0486, +0.0377] none |
| diabetes | GAIN (inductive) | 15 | 0.9265 | 0.9618 | -3.7% | -0.0353 | [-0.0840, +0.0135] none | [-0.0867, +0.0161] none |
| splice | `bar` (hgb, lgbm, hgb) | 15 | 0.8698 | 0.8294 | +4.9% | +0.0403 | [+0.0215, +0.0592] worse | [+0.0204, +0.0602] worse |
| splice | missForest | 15 | 0.8698 | 0.8384 | +3.7% | +0.0313 | [+0.0134, +0.0493] worse | [+0.0124, +0.0503] worse |
| splice | `strong_live` (missforest, missforest, missforest) | 15 | 0.8698 | 0.8384 | +3.7% | +0.0313 | [+0.0134, +0.0493] worse | [+0.0124, +0.0503] worse |
| splice | TabPFN v2 | 15 | 0.8698 | 0.8359 | +4.1% | +0.0339 | [+0.0191, +0.0488] worse | [+0.0182, +0.0496] worse |
| splice | MaCoDE | 15 | 0.8698 | 0.8649 | +0.6% | +0.0049 | [-0.0091, +0.0189] none | [-0.0098, +0.0196] none |
| splice | HyperImpute (transductive) | 15 | 0.8698 | 0.8232 | +5.7% | +0.0466 | [+0.0312, +0.0620] worse | [+0.0304, +0.0628] worse |
| splice | GAIN (inductive) | 15 | 0.8698 | 0.9479 | -8.2% | -0.0781 | [-0.0889, -0.0673] better | [-0.0894, -0.0668] better |

### MAR at 60nan

| table | opponent (a tier's member per seed) | fold pairs | B2 | opponent | gap | B2 − opponent | NB 1/4, 95% | NB 2/7, 95% |
|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | `bar` (mean_mode, mean_mode, mean_mode) | 15 | 1.0182 | 1.0000 | +1.8% | +0.0182 | [+0.0042, +0.0322] worse | [+0.0034, +0.0330] worse |
| climate-model-simulation-crashes | missForest | 15 | 1.0182 | 1.0639 | -4.3% | -0.0457 | [-0.0998, +0.0084] none | [-0.1028, +0.0114] none |
| climate-model-simulation-crashes | `strong_live` (ice, ice, ice) | 15 | 1.0182 | 1.0016 | +1.7% | +0.0166 | [+0.0010, +0.0321] worse | [+0.0002, +0.0330] worse |
| climate-model-simulation-crashes | TabPFN v2 | 15 | 1.0182 | 0.9979 | +2.0% | +0.0203 | [+0.0053, +0.0353] worse | [+0.0045, +0.0362] worse |
| climate-model-simulation-crashes | MaCoDE | 15 | 1.0182 | 1.1425 | -10.9% | -0.1243 | [-0.1485, -0.1001] better | [-0.1499, -0.0988] better |
| climate-model-simulation-crashes | ReMasker | 15 | 1.0182 | 1.0900 | -6.6% | -0.0718 | [-0.1053, -0.0383] better | [-0.1071, -0.0365] better |
| climate-model-simulation-crashes | HyperImpute (transductive) | 15 | 1.0182 | 1.0878 | -6.4% | -0.0696 | [-0.0937, -0.0455] better | [-0.0950, -0.0442] better |
| climate-model-simulation-crashes | GAIN (inductive) | 15 | 1.0182 | 1.1020 | -7.6% | -0.0838 | [-0.1314, -0.0362] better | [-0.1340, -0.0336] better |
| wall-robot-navigation | `bar` (lgbm, lgbm, lgbm) | 15 | 0.6235 | 0.6535 | -4.6% | -0.0299 | [-0.0421, -0.0178] better | [-0.0428, -0.0171] better |
| wall-robot-navigation | missForest | 15 | 0.6235 | 0.7171 | -13.0% | -0.0936 | [-0.1090, -0.0782] better | [-0.1098, -0.0773] better |
| wall-robot-navigation | `strong_live` (missforest, missforest, missforest) | 15 | 0.6235 | 0.7171 | -13.0% | -0.0936 | [-0.1090, -0.0782] better | [-0.1098, -0.0773] better |
| wall-robot-navigation | TabPFN v2 | 15 | 0.6235 | 0.5856 | +6.5% | +0.0379 | [+0.0285, +0.0474] worse | [+0.0280, +0.0479] worse |
| wall-robot-navigation | MaCoDE | 15 | 0.6235 | 0.6734 | -7.4% | -0.0499 | [-0.0647, -0.0351] better | [-0.0655, -0.0343] better |
| wall-robot-navigation | ReMasker | 15 | 0.6235 | 0.6760 | -7.8% | -0.0524 | [-0.0733, -0.0316] better | [-0.0744, -0.0305] better |
| wall-robot-navigation | HyperImpute (transductive) | 15 | 0.6235 | 0.7044 | -11.5% | -0.0809 | [-0.0934, -0.0684] better | [-0.0941, -0.0677] better |
| wall-robot-navigation | GAIN (inductive) | 15 | 0.6235 | 0.9966 | -37.4% | -0.3731 | [-0.3876, -0.3585] better | [-0.3884, -0.3577] better |
| tic-tac-toe | `bar` (hgb, lgbm, lgbm) | 15 | 0.8612 | 0.8974 | -4.0% | -0.0362 | [-0.0772, +0.0048] none | [-0.0795, +0.0070] none |
| tic-tac-toe | missForest | 15 | 0.8612 | 0.9633 | -10.6% | -0.1021 | [-0.1421, -0.0621] better | [-0.1443, -0.0599] better |
| tic-tac-toe | `strong_live` (ice, ice, ice) | 15 | 0.8612 | 0.9345 | -7.8% | -0.0733 | [-0.1179, -0.0288] better | [-0.1203, -0.0263] better |
| tic-tac-toe | TabPFN v2 | 15 | 0.8612 | 0.8674 | -0.7% | -0.0062 | [-0.0620, +0.0495] none | [-0.0650, +0.0526] none |
| tic-tac-toe | MaCoDE | 15 | 0.8612 | 0.8639 | -0.3% | -0.0027 | [-0.0490, +0.0435] none | [-0.0515, +0.0460] none |
| tic-tac-toe | HyperImpute (transductive) | 15 | 0.8612 | 0.9162 | -6.0% | -0.0550 | [-0.0874, -0.0225] better | [-0.0892, -0.0208] better |
| tic-tac-toe | GAIN (inductive) | 15 | 0.8612 | 1.0026 | -14.1% | -0.1414 | [-0.1956, -0.0873] better | [-0.1985, -0.0844] better |
| mfeat-zernike | `bar` (hgb, lgbm, lgbm) | 15 | 0.4495 | 0.4701 | -4.4% | -0.0206 | [-0.0279, -0.0133] better | [-0.0283, -0.0129] better |
| mfeat-zernike | missForest | 15 | 0.4495 | 0.4740 | -5.2% | -0.0245 | [-0.0344, -0.0146] better | [-0.0349, -0.0141] better |
| mfeat-zernike | `strong_live` (missforest, missforest, missforest) | 15 | 0.4495 | 0.4740 | -5.2% | -0.0245 | [-0.0344, -0.0146] better | [-0.0349, -0.0141] better |
| mfeat-zernike | TabPFN v2 | 15 | 0.4495 | 0.3833 | +17.3% | +0.0662 | [+0.0594, +0.0730] worse | [+0.0591, +0.0734] worse |
| mfeat-zernike | MaCoDE | 15 | 0.4495 | 0.7605 | -40.9% | -0.3111 | [-0.3228, -0.2994] better | [-0.3234, -0.2987] better |
| mfeat-zernike | ReMasker | 15 | 0.4495 | 0.6435 | -30.2% | -0.1940 | [-0.2156, -0.1725] better | [-0.2168, -0.1713] better |
| mfeat-zernike | HyperImpute (transductive) | 15 | 0.4495 | 0.4466 | +0.6% | +0.0028 | [-0.0078, +0.0135] none | [-0.0084, +0.0140] none |
| mfeat-zernike | GAIN (inductive) | 15 | 0.4495 | 0.7987 | -43.7% | -0.3492 | [-0.4506, -0.2478] better | [-0.4561, -0.2422] better |
| segment | `bar` (lgbm, lgbm, lgbm) | 15 | 0.6150 | 0.6436 | -4.4% | -0.0286 | [-0.0779, +0.0207] none | [-0.0806, +0.0234] none |
| segment | missForest | 15 | 0.6150 | 0.6416 | -4.1% | -0.0266 | [-0.0896, +0.0365] none | [-0.0930, +0.0399] none |
| segment | `strong_live` (missforest, missforest, missforest) | 15 | 0.6150 | 0.6416 | -4.1% | -0.0266 | [-0.0896, +0.0365] none | [-0.0930, +0.0399] none |
| segment | TabPFN v2 | 15 | 0.6150 | 0.6112 | +0.6% | +0.0038 | [-0.0441, +0.0517] none | [-0.0468, +0.0544] none |
| segment | MaCoDE | 15 | 0.6150 | 0.6947 | -11.5% | -0.0796 | [-0.1194, -0.0399] better | [-0.1215, -0.0378] better |
| segment | ReMasker | 15 | 0.6150 | 0.7334 | -16.1% | -0.1183 | [-0.2104, -0.0263] better | [-0.2154, -0.0213] better |
| segment | HyperImpute (transductive) | 15 | 0.6150 | 0.6995 | -12.1% | -0.0845 | [-0.2115, +0.0425] none | [-0.2184, +0.0495] none |
| segment | GAIN (inductive) | 15 | 0.6150 | 0.7720 | -20.3% | -0.1570 | [-0.2676, -0.0463] better | [-0.2737, -0.0403] better |
| cmc | `bar` (knn10, knn10, knn10) | 15 | 0.8550 | 0.8744 | -2.2% | -0.0194 | [-0.0701, +0.0312] none | [-0.0729, +0.0340] none |
| cmc | missForest | 15 | 0.8550 | 0.9450 | -9.5% | -0.0900 | [-0.1590, -0.0209] better | [-0.1628, -0.0171] better |
| cmc | `strong_live` (ice, ice, ice) | 15 | 0.8550 | 0.9165 | -6.7% | -0.0615 | [-0.1089, -0.0142] better | [-0.1115, -0.0116] better |
| cmc | TabPFN v2 | 15 | 0.8550 | 0.8299 | +3.0% | +0.0250 | [-0.0219, +0.0720] none | [-0.0245, +0.0746] none |
| cmc | MaCoDE | 15 | 0.8550 | 0.8909 | -4.0% | -0.0359 | [-0.1158, +0.0440] none | [-0.1202, +0.0484] none |
| cmc | HyperImpute (transductive) | 15 | 0.8550 | 0.9887 | -13.5% | -0.1337 | [-0.2212, -0.0462] better | [-0.2260, -0.0414] better |
| cmc | GAIN (inductive) | 15 | 0.8550 | 1.1390 | -24.9% | -0.2841 | [-0.4533, -0.1149] better | [-0.4626, -0.1056] better |
| steel-plates-fault | `bar` (lgbm, hgb, lgbm) | 15 | 0.5485 | 0.5652 | -2.9% | -0.0167 | [-0.0364, +0.0031] none | [-0.0375, +0.0041] none |
| steel-plates-fault | missForest | 15 | 0.5485 | 0.6083 | -9.8% | -0.0598 | [-0.0957, -0.0238] better | [-0.0977, -0.0218] better |
| steel-plates-fault | `strong_live` (missforest, missforest, missforest) | 15 | 0.5485 | 0.6083 | -9.8% | -0.0598 | [-0.0957, -0.0238] better | [-0.0977, -0.0218] better |
| steel-plates-fault | TabPFN v2 | 15 | 0.5485 | 0.5222 | +5.0% | +0.0263 | [-0.0009, +0.0534] none | [-0.0024, +0.0549] none |
| steel-plates-fault | MaCoDE | 15 | 0.5485 | 0.6856 | -20.0% | -0.1371 | [-0.2182, -0.0559] better | [-0.2227, -0.0515] better |
| steel-plates-fault | ReMasker | 15 | 0.5485 | 0.6836 | -19.8% | -0.1351 | [-0.2186, -0.0516] better | [-0.2232, -0.0470] better |
| steel-plates-fault | HyperImpute (transductive) | 15 | 0.5485 | 0.6250 | -12.2% | -0.0765 | [-0.1438, -0.0093] better | [-0.1475, -0.0056] better |
| steel-plates-fault | GAIN (inductive) | 15 | 0.5485 | 0.7725 | -29.0% | -0.2240 | [-0.3695, -0.0785] better | [-0.3775, -0.0705] better |
| wdbc | `bar` (hgb, lgbm, hgb) | 15 | 0.6179 | 0.6270 | -1.4% | -0.0091 | [-0.0273, +0.0092] none | [-0.0283, +0.0102] none |
| wdbc | missForest | 15 | 0.6179 | 0.6200 | -0.3% | -0.0021 | [-0.0263, +0.0222] none | [-0.0276, +0.0235] none |
| wdbc | `strong_live` (ice, ice, ice) | 15 | 0.6179 | 0.5668 | +9.0% | +0.0511 | [+0.0115, +0.0907] worse | [+0.0094, +0.0928] worse |
| wdbc | TabPFN v2 | 15 | 0.6179 | 0.5197 | +18.9% | +0.0982 | [+0.0726, +0.1239] worse | [+0.0712, +0.1253] worse |
| wdbc | MaCoDE | 15 | 0.6179 | 0.8405 | -26.5% | -0.2226 | [-0.2501, -0.1951] better | [-0.2516, -0.1936] better |
| wdbc | ReMasker | 15 | 0.6179 | 0.7424 | -16.8% | -0.1245 | [-0.1643, -0.0846] better | [-0.1665, -0.0825] better |
| wdbc | HyperImpute (transductive) | 15 | 0.6179 | 0.5287 | +16.9% | +0.0892 | [+0.0618, +0.1166] worse | [+0.0603, +0.1181] worse |
| wdbc | GAIN (inductive) | 15 | 0.6179 | 0.7879 | -21.6% | -0.1699 | [-0.2269, -0.1130] better | [-0.2300, -0.1099] better |
| texture | `bar` (lgbm, lgbm, lgbm) | 15 | 0.1296 | 0.1691 | -23.4% | -0.0395 | [-0.0492, -0.0298] better | [-0.0497, -0.0292] better |
| texture | missForest | 15 | 0.1296 | 0.1931 | -32.9% | -0.0635 | [-0.0749, -0.0522] better | [-0.0755, -0.0515] better |
| texture | `strong_live` (ice, ice, ice) | 15 | 0.1296 | 0.1431 | -9.4% | -0.0135 | [-0.0206, -0.0064] better | [-0.0210, -0.0060] better |
| texture | TabPFN v2 | 15 | 0.1296 | 0.1464 | -11.5% | -0.0168 | [-0.0375, +0.0039] none | [-0.0387, +0.0050] none |
| texture | MaCoDE | 15 | 0.1296 | 0.2413 | -46.3% | -0.1117 | [-0.1297, -0.0936] better | [-0.1307, -0.0927] better |
| texture | ReMasker | 15 | 0.1296 | 0.1540 | -15.9% | -0.0244 | [-0.0335, -0.0154] better | [-0.0340, -0.0149] better |
| texture | HyperImpute (transductive) | 15 | 0.1296 | 0.1239 | +4.6% | +0.0057 | [+0.0011, +0.0102] worse | [+0.0009, +0.0104] worse |
| texture | GAIN (inductive) | 15 | 0.1296 | 0.4295 | -69.8% | -0.2999 | [-0.3532, -0.2466] better | [-0.3561, -0.2437] better |
| churn | `bar` (lgbm, lgbm, lgbm) | 15 | 0.8471 | 0.8886 | -4.7% | -0.0415 | [-0.0526, -0.0305] better | [-0.0532, -0.0298] better |
| churn | missForest | 15 | 0.8471 | 0.9291 | -8.8% | -0.0821 | [-0.1372, -0.0269] better | [-0.1402, -0.0239] better |
| churn | `strong_live` (condexp, condexp, condexp) | 15 | 0.8471 | 0.8588 | -1.4% | -0.0117 | [-0.0229, -0.0006] better | [-0.0235, +0.0000] none |
| churn | TabPFN v2 | 15 | 0.8471 | 0.8179 | +3.6% | +0.0292 | [+0.0171, +0.0412] worse | [+0.0165, +0.0418] worse |
| churn | MaCoDE | 15 | 0.8471 | 1.0150 | -16.5% | -0.1679 | [-0.1878, -0.1480] better | [-0.1889, -0.1469] better |
| churn | HyperImpute (transductive) | 15 | 0.8471 | 0.9897 | -14.4% | -0.1426 | [-0.1794, -0.1058] better | [-0.1814, -0.1038] better |
| churn | GAIN (inductive) | 15 | 0.8471 | 1.0320 | -17.9% | -0.1849 | [-0.3105, -0.0594] better | [-0.3174, -0.0525] better |
| diabetes | `bar` (mean_mode, mean_mode, knn10) | 15 | 1.0073 | 0.9992 | +0.8% | +0.0081 | [-0.0257, +0.0419] none | [-0.0276, +0.0437] none |
| diabetes | missForest | 15 | 1.0073 | 1.0308 | -2.3% | -0.0235 | [-0.0728, +0.0258] none | [-0.0755, +0.0286] none |
| diabetes | `strong_live` (condexp, condexp, condexp) | 15 | 1.0073 | 0.9688 | +4.0% | +0.0385 | [-0.0096, +0.0866] none | [-0.0123, +0.0893] none |
| diabetes | TabPFN v2 | 15 | 1.0073 | 0.9709 | +3.7% | +0.0364 | [+0.0018, +0.0710] worse | [-0.0001, +0.0729] none |
| diabetes | MaCoDE | 15 | 1.0073 | 1.1254 | -10.5% | -0.1181 | [-0.1528, -0.0835] better | [-0.1547, -0.0816] better |
| diabetes | ReMasker | 15 | 1.0073 | 1.3818 | -27.1% | -0.3745 | [-0.6552, -0.0938] better | [-0.6706, -0.0784] better |
| diabetes | HyperImpute (transductive) | 15 | 1.0073 | 1.0689 | -5.8% | -0.0616 | [-0.1458, +0.0225] none | [-0.1504, +0.0271] none |
| diabetes | GAIN (inductive) | 15 | 1.0073 | 1.0630 | -5.2% | -0.0557 | [-0.1261, +0.0147] none | [-0.1299, +0.0186] none |
| splice | `bar` (hgb, hgb, hgb) | 15 | 0.9319 | 0.9159 | +1.7% | +0.0159 | [+0.0070, +0.0249] worse | [+0.0065, +0.0254] worse |
| splice | missForest | 15 | 0.9319 | 0.9496 | -1.9% | -0.0177 | [-0.0288, -0.0066] better | [-0.0295, -0.0060] better |
| splice | `strong_live` (missforest, missforest, missforest) | 15 | 0.9319 | 0.9496 | -1.9% | -0.0177 | [-0.0288, -0.0066] better | [-0.0295, -0.0060] better |
| splice | TabPFN v2 | 15 | 0.9319 | 0.9284 | +0.4% | +0.0035 | [-0.0077, +0.0146] none | [-0.0083, +0.0153] none |
| splice | MaCoDE | 15 | 0.9319 | 0.9480 | -1.7% | -0.0161 | [-0.0265, -0.0058] better | [-0.0270, -0.0052] better |
| splice | HyperImpute (transductive) | 15 | 0.9319 | 0.9283 | +0.4% | +0.0035 | [-0.0071, +0.0141] none | [-0.0076, +0.0147] none |
| splice | GAIN (inductive) | 15 | 0.9319 | 0.9970 | -6.5% | -0.0652 | [-0.0802, -0.0501] better | [-0.0810, -0.0493] better |

## 4. Beside, no call: `dist_score`, `sw_score` and MAE on the exported fills

Raw Wilcoxon p, no Holm. MAE is in the fold's scaled units and is absent on a table without numerical columns.

### `dist_score`, MAR at 20nan

| B2 against | tables | median gap | Wilcoxon p | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|
| `bar` | 12 | +20.0% | 0.00928 | 1 / 6 / 5 | 1 / 6 / 5 |
| missForest | 12 | +0.6% | 0.97 | 5 / 3 / 4 | 5 / 3 / 4 |
| `strong_live` | 12 | +17.7% | 0.0771 | 2 / 3 / 7 | 2 / 3 / 7 |
| TabPFN v2 | 12 | -1.6% | 0.47 | 4 / 3 / 5 | 3 / 4 / 5 |
| MaCoDE | 12 | +6.9% | 0.733 | 5 / 3 / 4 | 4 / 4 / 4 |
| ReMasker | 8 | -45.0% | 0.0156 | 7 / 1 / 0 | 7 / 1 / 0 |
| HyperImpute (transductive) | 12 | +6.5% | 0.266 | 1 / 5 / 6 | 1 / 6 / 5 |
| GAIN (inductive) | 12 | -34.6% | 0.0122 | 8 / 3 / 1 | 8 / 3 / 1 |

Means; after each opponent, B2's verdict at 1/4 / at 2/7.

| table | B2 | `bar` | missForest | `strong_live` | TabPFN v2 | MaCoDE | ReMasker | HyperImpute (transductive) | GAIN (inductive) |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.9497 | 0.6423 worse / worse | 0.8366 worse / worse | 0.4695 worse / worse | 0.9776 better / none | 0.5797 worse / worse | 0.9069 none / none | 0.9203 worse / none | 0.6219 worse / worse |
| wall-robot-navigation | 0.1637 | 0.2018 better / better | 0.2613 better / better | 0.2613 better / better | 0.1735 better / better | 0.1223 worse / worse | 0.1977 better / better | 0.2118 better / better | 0.7417 better / better |
| tic-tac-toe | 0.3153 | 0.1972 worse / worse | 0.2448 worse / worse | 0.2448 worse / worse | 0.4440 better / better | 0.2911 none / none | - | 0.2174 worse / worse | 0.4321 none / none |
| mfeat-zernike | 0.1141 | 0.1145 none / none | 0.1525 better / better | 0.0964 worse / worse | 0.0662 worse / worse | 0.2169 better / better | 0.2559 better / better | 0.0929 worse / worse | 0.4393 better / better |
| segment | 0.1932 | 0.1750 none / none | 0.1838 none / none | 0.1838 none / none | 0.1282 worse / worse | 0.1546 worse / worse | 0.4766 better / better | 0.1758 none / none | 0.4746 better / better |
| cmc | 0.5450 | 0.3298 worse / worse | 0.3695 worse / worse | 0.3695 worse / worse | 0.5580 none / none | 0.7152 better / better | - | 0.6285 none / none | 0.6798 none / none |
| steel-plates-fault | 0.1338 | 0.1194 none / none | 0.1787 better / better | 0.1787 better / better | 0.0739 worse / worse | 0.1575 better / none | 0.2999 better / better | 0.1761 none / none | 0.4587 better / better |
| wdbc | 0.2579 | 0.2499 none / none | 0.2865 better / better | 0.2209 none / none | 0.1891 worse / worse | 0.3687 better / better | 0.4640 better / better | 0.2011 worse / worse | 0.4456 better / better |
| texture | 0.0389 | 0.0375 none / none | 0.0380 none / none | 0.0311 worse / worse | 0.0293 worse / worse | 0.0533 better / better | 0.0714 better / better | 0.0281 worse / worse | 0.1183 better / better |
| churn | 0.5138 | 0.3179 worse / worse | 0.4657 worse / worse | 0.4387 worse / worse | 0.5211 none / none | 0.2748 worse / worse | - | 0.5670 none / none | 0.6514 better / better |
| diabetes | 0.5539 | 0.4224 worse / worse | 0.5616 none / none | 0.4779 none / none | 0.5639 none / none | 0.4999 none / none | 0.7580 better / better | 0.5933 none / none | 0.6572 better / better |
| splice | 0.1886 | 0.1474 none / none | 0.2449 better / better | 0.1221 worse / worse | 0.2837 better / better | 0.1789 none / none | - | 0.1287 worse / worse | 0.1855 none / none |

### `dist_score`, MAR at 60nan

| B2 against | tables | median gap | Wilcoxon p | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|
| `bar` | 12 | +24.1% | 0.0771 | 2 / 4 / 6 | 2 / 4 / 6 |
| missForest | 12 | -13.8% | 0.339 | 6 / 3 / 3 | 6 / 3 / 3 |
| `strong_live` | 12 | +10.5% | 0.339 | 4 / 3 / 5 | 4 / 3 / 5 |
| TabPFN v2 | 12 | -8.6% | 0.519 | 5 / 3 / 4 | 4 / 4 / 4 |
| MaCoDE | 12 | +14.8% | 0.47 | 5 / 2 / 5 | 5 / 2 / 5 |
| ReMasker | 8 | -32.6% | 0.0391 | 5 / 2 / 1 | 5 / 2 / 1 |
| HyperImpute (transductive) | 12 | +14.6% | 0.204 | 4 / 2 / 6 | 3 / 3 / 6 |
| GAIN (inductive) | 12 | -45.3% | 0.00244 | 10 / 1 / 1 | 10 / 1 / 1 |

Means; after each opponent, B2's verdict at 1/4 / at 2/7.

| table | B2 | `bar` | missForest | `strong_live` | TabPFN v2 | MaCoDE | ReMasker | HyperImpute (transductive) | GAIN (inductive) |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.8581 | 0.5612 worse / worse | 0.7044 worse / worse | 0.4106 worse / worse | 0.9489 better / better | 0.5345 worse / worse | 0.7673 worse / worse | 0.6099 worse / worse | 0.6621 worse / worse |
| wall-robot-navigation | 0.2004 | 0.2693 better / better | 0.3744 better / better | 0.3744 better / better | 0.2205 better / better | 0.1656 worse / worse | 0.2099 none / none | 0.2443 better / better | 0.7397 better / better |
| tic-tac-toe | 0.3421 | 0.1628 worse / worse | 0.3858 none / none | 0.2499 none / none | 0.4786 none / none | 0.2311 none / none | - | 0.5171 better / better | 0.5467 better / better |
| mfeat-zernike | 0.1424 | 0.1576 better / better | 0.1998 better / better | 0.1964 better / better | 0.1207 worse / worse | 0.2871 better / better | 0.2732 better / better | 0.1599 better / none | 0.6135 better / better |
| segment | 0.2097 | 0.1909 none / none | 0.2273 none / none | 0.2273 none / none | 0.1651 worse / worse | 0.1930 none / none | 0.3088 better / better | 0.2185 none / none | 0.4558 better / better |
| cmc | 0.4907 | 0.2446 worse / worse | 0.3771 worse / worse | 0.3492 worse / worse | 0.6052 better / better | 0.7160 better / better | - | 0.2748 worse / worse | 0.7201 better / better |
| steel-plates-fault | 0.1864 | 0.1965 none / none | 0.2533 better / better | 0.2533 better / better | 0.1804 none / none | 0.2316 better / better | 0.2911 better / better | 0.2485 better / better | 0.5483 better / better |
| wdbc | 0.2435 | 0.2533 none / none | 0.2909 better / better | 0.2597 none / none | 0.2053 worse / worse | 0.3587 better / better | 0.3637 better / better | 0.2111 worse / worse | 0.5191 better / better |
| texture | 0.0335 | 0.0363 none / none | 0.0634 better / better | 0.0413 better / better | 0.0285 worse / worse | 0.0614 better / better | 0.0535 better / better | 0.0294 worse / worse | 0.2521 better / better |
| churn | 0.6153 | 0.3854 worse / worse | 0.4863 worse / worse | 0.4833 worse / worse | 0.6692 none / none | 0.3439 worse / worse | - | 0.3988 worse / worse | 0.7768 better / better |
| diabetes | 0.6097 | 0.4405 worse / worse | 0.5107 none / none | 0.4659 worse / worse | 0.7464 better / none | 0.4646 worse / worse | 0.6723 none / none | 0.4803 none / none | 0.6382 none / none |
| splice | 0.2518 | 0.1400 worse / worse | 0.3497 better / better | 0.0918 worse / worse | 0.4894 better / better | 0.1598 worse / worse | - | 0.1133 worse / worse | 0.3744 better / better |

### `dist_score`, cost of the mechanism

| rival | rate | tables | median contrast | tables above 0 | Wilcoxon p | B2 gains / none / loses, NB 1/4 | B2 gains / none / loses, NB 2/7 |
|---|---|---|---|---|---|---|---|
| `strong` | 20nan | 12 | +0.0006 | 7 of 12 | 0.569 | 0 / 12 / 0 | 0 / 12 / 0 |
| `strong` | 60nan | 12 | -0.0133 | 1 of 12 | 0.0161 | 4 / 8 / 0 | 2 / 10 / 0 |
| `bar` | 20nan | 12 | +0.0044 | 11 of 12 | 0.00244 | 0 / 12 / 0 | 0 / 12 / 0 |
| `bar` | 60nan | 12 | -0.0047 | 2 of 12 | 0.021 | 1 / 11 / 0 | 0 / 12 / 0 |

### `sw_score`, MAR at 20nan

| B2 against | tables | median gap | Wilcoxon p | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|
| `bar` | 12 | +5.5% | 0.064 | 1 / 7 / 4 | 1 / 7 / 4 |
| missForest | 12 | -2.7% | 0.176 | 4 / 7 / 1 | 3 / 8 / 1 |
| `strong_live` | 12 | +1.3% | 0.266 | 2 / 7 / 3 | 2 / 7 / 3 |
| TabPFN v2 | 12 | +1.7% | 0.47 | 3 / 5 / 4 | 3 / 5 / 4 |
| MaCoDE | 12 | -0.3% | 0.38 | 5 / 5 / 2 | 5 / 5 / 2 |
| ReMasker | 8 | -35.9% | 0.00781 | 7 / 1 / 0 | 7 / 1 / 0 |
| HyperImpute (transductive) | 12 | +0.8% | 0.85 | 1 / 7 / 4 | 1 / 7 / 4 |
| GAIN (inductive) | 12 | -29.6% | 0.000488 | 10 / 2 / 0 | 10 / 2 / 0 |

Means; after each opponent, B2's verdict at 1/4 / at 2/7.

| table | B2 | `bar` | missForest | `strong_live` | TabPFN v2 | MaCoDE | ReMasker | HyperImpute (transductive) | GAIN (inductive) |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 1.0115 | 0.9781 none / none | 1.0022 none / none | 0.9996 none / none | 0.9862 none / none | 0.9850 none / none | 1.1639 none / none | 1.0044 none / none | 1.0580 none / none |
| wall-robot-navigation | 0.2906 | 0.3305 better / better | 0.3984 better / better | 0.3984 better / better | 0.3130 better / better | 0.2713 worse / worse | 0.3719 better / better | 0.3462 better / better | 0.9900 better / better |
| tic-tac-toe | 0.4480 | 0.4252 none / none | 0.4740 none / none | 0.4105 none / none | 0.5391 better / better | 0.4323 none / none | - | 0.4379 none / none | 0.5918 better / better |
| mfeat-zernike | 0.2953 | 0.2952 none / none | 0.3244 better / better | 0.2934 none / none | 0.2229 worse / worse | 0.4686 better / better | 0.5111 better / better | 0.2823 worse / worse | 0.5937 better / better |
| segment | 0.2814 | 0.2652 none / none | 0.2812 none / none | 0.2812 none / none | 0.2712 none / none | 0.2735 none / none | 0.7048 better / better | 0.2791 none / none | 0.5843 better / better |
| cmc | 0.7015 | 0.5655 worse / worse | 0.5959 worse / worse | 0.5959 worse / worse | 0.7091 none / none | 0.8215 better / better | - | 0.7366 none / none | 0.8855 better / better |
| steel-plates-fault | 0.2863 | 0.2708 none / none | 0.3382 better / better | 0.3382 better / better | 0.2089 worse / worse | 0.3542 better / better | 0.5956 better / better | 0.3260 none / none | 0.6064 better / better |
| wdbc | 0.4742 | 0.4810 none / none | 0.4964 none / none | 0.4450 none / none | 0.3934 worse / worse | 0.6555 better / better | 0.7415 better / better | 0.4088 worse / worse | 0.6159 better / better |
| texture | 0.0705 | 0.0708 none / none | 0.0712 none / none | 0.0636 worse / worse | 0.0612 worse / worse | 0.0904 better / better | 0.1097 better / better | 0.0584 worse / worse | 0.1629 better / better |
| churn | 0.5955 | 0.4595 worse / worse | 0.5875 none / none | 0.5875 none / none | 0.6215 none / none | 0.4690 worse / worse | - | 0.6766 none / none | 0.9143 better / better |
| diabetes | 0.8235 | 0.7676 worse / worse | 0.8284 none / none | 0.8284 none / none | 0.8169 none / none | 0.8521 none / none | 1.1689 better / better | 0.8485 none / none | 0.9120 better / better |
| splice | 0.3521 | 0.3217 worse / worse | 0.3806 better / none | 0.3196 worse / worse | 0.4064 better / better | 0.3428 none / none | - | 0.3116 worse / worse | 0.3554 none / none |

### `sw_score`, MAR at 60nan

| B2 against | tables | median gap | Wilcoxon p | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|
| `bar` | 12 | +12.0% | 0.129 | 3 / 3 / 6 | 3 / 3 / 6 |
| missForest | 12 | -11.7% | 0.0342 | 7 / 3 / 2 | 7 / 3 / 2 |
| `strong_live` | 12 | +6.4% | 1 | 5 / 3 / 4 | 5 / 4 / 3 |
| TabPFN v2 | 12 | -8.7% | 0.11 | 4 / 6 / 2 | 3 / 7 / 2 |
| MaCoDE | 12 | -0.6% | 0.677 | 5 / 4 / 3 | 5 / 4 / 3 |
| ReMasker | 8 | -33.1% | 0.00781 | 6 / 2 / 0 | 6 / 2 / 0 |
| HyperImpute (transductive) | 12 | +10.4% | 0.47 | 4 / 2 / 6 | 4 / 2 / 6 |
| GAIN (inductive) | 12 | -38.6% | 0.000977 | 10 / 2 / 0 | 10 / 2 / 0 |

Means; after each opponent, B2's verdict at 1/4 / at 2/7.

| table | B2 | `bar` | missForest | `strong_live` | TabPFN v2 | MaCoDE | ReMasker | HyperImpute (transductive) | GAIN (inductive) |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.9786 | 0.8290 worse / worse | 0.9119 worse / worse | 0.7419 worse / worse | 0.9760 none / none | 0.8119 worse / worse | 1.0480 none / none | 0.8802 worse / worse | 0.9472 none / none |
| wall-robot-navigation | 0.2614 | 0.3552 better / better | 0.4850 better / better | 0.4845 better / better | 0.3144 better / better | 0.2487 none / none | 0.3151 better / better | 0.2949 better / better | 0.9089 better / better |
| tic-tac-toe | 0.4280 | 0.2800 worse / worse | 0.4739 none / none | 0.3682 none / none | 0.5450 none / none | 0.3390 none / none | - | 0.6062 better / better | 0.6210 better / better |
| mfeat-zernike | 0.2316 | 0.2470 better / better | 0.2926 better / better | 0.2915 better / better | 0.2008 worse / worse | 0.4318 better / better | 0.4671 better / better | 0.2512 none / none | 0.7741 better / better |
| segment | 0.2456 | 0.2318 none / none | 0.2847 better / better | 0.2847 better / better | 0.2804 better / better | 0.2620 none / none | 0.3840 better / better | 0.3072 better / better | 0.5319 better / better |
| cmc | 0.5582 | 0.3642 worse / worse | 0.4807 worse / worse | 0.4773 worse / none | 0.6307 better / none | 0.7299 better / better | - | 0.4094 worse / worse | 0.7943 better / better |
| steel-plates-fault | 0.2708 | 0.2822 none / none | 0.4217 better / better | 0.4171 better / better | 0.2901 none / none | 0.3841 better / better | 0.4459 better / better | 0.3623 better / better | 0.7087 better / better |
| wdbc | 0.3987 | 0.4016 none / none | 0.4351 better / better | 0.4025 none / none | 0.3488 worse / worse | 0.5367 better / better | 0.5708 better / better | 0.3478 worse / worse | 0.6757 better / better |
| texture | 0.0448 | 0.0496 better / better | 0.0757 better / better | 0.0558 better / better | 0.0459 none / none | 0.0733 better / better | 0.0711 better / better | 0.0402 worse / worse | 0.3793 better / better |
| churn | 0.6424 | 0.4796 worse / worse | 0.6590 none / none | 0.5647 worse / worse | 0.6960 none / none | 0.5198 worse / worse | - | 0.4705 worse / worse | 1.0070 better / better |
| diabetes | 0.8262 | 0.6467 worse / worse | 0.7672 none / none | 0.7262 none / none | 0.9144 none / none | 0.7224 none / none | 1.1330 none / none | 0.7539 none / none | 0.9100 none / none |
| splice | 0.2974 | 0.1982 worse / worse | 0.3877 better / better | 0.1656 worse / worse | 0.5062 better / better | 0.2118 worse / worse | - | 0.1812 worse / worse | 0.4138 better / better |

### `sw_score`, cost of the mechanism

| rival | rate | tables | median contrast | tables above 0 | Wilcoxon p | B2 gains / none / loses, NB 1/4 | B2 gains / none / loses, NB 2/7 |
|---|---|---|---|---|---|---|---|
| `strong` | 20nan | 12 | +0.0009 | 7 of 12 | 0.569 | 1 / 11 / 0 | 1 / 11 / 0 |
| `strong` | 60nan | 12 | -0.0147 | 1 of 12 | 0.00146 | 2 / 10 / 0 | 1 / 11 / 0 |
| `bar` | 20nan | 12 | +0.0031 | 8 of 12 | 0.129 | 0 / 12 / 0 | 0 / 12 / 0 |
| `bar` | 60nan | 12 | -0.0051 | 3 of 12 | 0.0425 | 1 / 11 / 0 | 0 / 12 / 0 |

### `mae_num_z`, MAR at 20nan

| B2 against | tables | median gap | Wilcoxon p | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|
| `bar` | 10 | +0.6% | 0.625 | 2 / 6 / 2 | 2 / 6 / 2 |
| missForest | 10 | +0.0% | 0.77 | 1 / 7 / 2 | 1 / 7 / 2 |
| `strong_live` | 10 | +6.3% | 0.0645 | 1 / 5 / 4 | 1 / 5 / 4 |
| TabPFN v2 | 10 | +31.1% | 0.00195 | 0 / 2 / 8 | 0 / 2 / 8 |
| MaCoDE | 10 | -15.8% | 0.0488 | 8 / 1 / 1 | 8 / 1 / 1 |
| ReMasker | 8 | -32.2% | 0.00781 | 7 / 1 / 0 | 7 / 1 / 0 |
| HyperImpute (transductive) | 10 | +1.2% | 0.492 | 1 / 6 / 3 | 1 / 6 / 3 |
| GAIN (inductive) | 10 | -36.1% | 0.00195 | 10 / 0 / 0 | 9 / 1 / 0 |

Means; after each opponent, B2's verdict at 1/4 / at 2/7.

| table | B2 | `bar` | missForest | `strong_live` | TabPFN v2 | MaCoDE | ReMasker | HyperImpute (transductive) | GAIN (inductive) |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.8754 | 0.8705 none / none | 0.8847 none / none | 0.8706 none / none | 0.8678 none / none | 0.9571 better / better | 0.9304 none / none | 0.8756 none / none | 0.9758 better / better |
| wall-robot-navigation | 0.2814 | 0.3015 better / better | 0.2934 better / better | 0.2934 better / better | 0.2309 worse / worse | 0.2243 worse / worse | 0.3193 better / better | 0.3212 better / better | 0.7296 better / better |
| mfeat-zernike | 0.2007 | 0.1862 worse / worse | 0.1985 none / none | 0.1693 worse / worse | 0.1062 worse / worse | 0.4042 better / better | 0.3596 better / better | 0.1596 worse / worse | 0.3951 better / better |
| segment | 0.1581 | 0.1519 none / none | 0.1418 worse / worse | 0.1418 worse / worse | 0.0932 worse / worse | 0.1518 none / none | 0.3396 better / better | 0.1461 none / none | 0.2980 better / better |
| cmc | 0.6231 | 0.6553 none / none | 0.6250 none / none | 0.6163 none / none | 0.6220 none / none | 0.7473 better / better | - | 0.6081 none / none | 0.7888 better / better |
| steel-plates-fault | 0.1634 | 0.1421 none / none | 0.1727 none / none | 0.1727 none / none | 0.0772 worse / worse | 0.2063 better / better | 0.2955 better / better | 0.1866 none / none | 0.3768 better / better |
| wdbc | 0.3260 | 0.3242 none / none | 0.3249 none / none | 0.2826 none / none | 0.2324 worse / worse | 0.5471 better / better | 0.5267 better / better | 0.2565 worse / worse | 0.4165 better / better |
| texture | 0.0736 | 0.0743 none / none | 0.0698 worse / worse | 0.0611 worse / worse | 0.0497 worse / worse | 0.1009 better / better | 0.0999 better / better | 0.0539 worse / worse | 0.1404 better / better |
| churn | 0.3782 | 0.3584 worse / worse | 0.3801 none / none | 0.3236 worse / worse | 0.3220 worse / worse | 0.4450 better / better | - | 0.4061 none / none | 0.5059 better / better |
| diabetes | 0.6657 | 0.6938 better / better | 0.6605 none / none | 0.6605 none / none | 0.6371 worse / worse | 0.7487 better / better | 0.8472 better / better | 0.6804 none / none | 0.6980 better / none |

### `mae_num_z`, MAR at 60nan

| B2 against | tables | median gap | Wilcoxon p | better / none / worse, NB 1/4 | better / none / worse, NB 2/7 |
|---|---|---|---|---|---|
| `bar` | 10 | -0.0% | 0.557 | 2 / 7 / 1 | 2 / 7 / 1 |
| missForest | 10 | -2.6% | 0.0371 | 3 / 6 / 1 | 3 / 6 / 1 |
| `strong_live` | 10 | +1.5% | 0.922 | 3 / 5 / 2 | 3 / 5 / 2 |
| TabPFN v2 | 10 | +25.3% | 0.00195 | 0 / 0 / 10 | 0 / 0 / 10 |
| MaCoDE | 10 | -16.5% | 0.0137 | 8 / 1 / 1 | 8 / 1 / 1 |
| ReMasker | 8 | -22.4% | 0.00781 | 8 / 0 / 0 | 8 / 0 / 0 |
| HyperImpute (transductive) | 10 | -4.8% | 0.77 | 5 / 2 / 3 | 5 / 2 / 3 |
| GAIN (inductive) | 10 | -29.8% | 0.00195 | 9 / 1 / 0 | 9 / 1 / 0 |

Means; after each opponent, B2's verdict at 1/4 / at 2/7.

| table | B2 | `bar` | missForest | `strong_live` | TabPFN v2 | MaCoDE | ReMasker | HyperImpute (transductive) | GAIN (inductive) |
|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 0.8966 | 0.8857 worse / worse | 0.9267 none / none | 0.8868 none / none | 0.8840 worse / worse | 0.9763 better / better | 0.9419 better / better | 0.9425 better / better | 0.9496 better / better |
| wall-robot-navigation | 0.3676 | 0.4185 better / better | 0.4528 better / better | 0.4528 better / better | 0.2998 worse / worse | 0.3272 worse / worse | 0.3915 better / better | 0.4444 better / better | 0.7676 better / better |
| mfeat-zernike | 0.3148 | 0.3122 none / none | 0.3131 none / none | 0.3079 none / none | 0.2332 worse / worse | 0.5713 better / better | 0.4759 better / better | 0.2805 worse / worse | 0.5703 better / better |
| segment | 0.2166 | 0.2148 none / none | 0.2205 none / none | 0.2205 none / none | 0.1322 worse / worse | 0.2367 none / none | 0.3008 better / better | 0.2553 better / better | 0.3386 better / better |
| cmc | 0.6631 | 0.6632 none / none | 0.6717 none / none | 0.6503 none / none | 0.6365 worse / worse | 0.7662 better / better | - | 0.7552 better / better | 0.8459 better / better |
| steel-plates-fault | 0.2769 | 0.2896 none / none | 0.3028 better / better | 0.3028 better / better | 0.2053 worse / worse | 0.3832 better / better | 0.3976 better / better | 0.3264 better / better | 0.5391 better / better |
| wdbc | 0.4623 | 0.4625 none / none | 0.4477 worse / worse | 0.4056 worse / worse | 0.3493 worse / worse | 0.6565 better / better | 0.5680 better / better | 0.3785 worse / worse | 0.6005 better / better |
| texture | 0.1017 | 0.1205 better / better | 0.1233 better / better | 0.1075 better / better | 0.0794 worse / worse | 0.1619 better / better | 0.1194 better / better | 0.0874 worse / worse | 0.2933 better / better |
| churn | 0.5444 | 0.5431 none / none | 0.5733 none / none | 0.5067 worse / worse | 0.4720 worse / worse | 0.6774 better / better | - | 0.5294 none / none | 0.7120 better / better |
| diabetes | 0.7254 | 0.7290 none / none | 0.7396 none / none | 0.6990 none / none | 0.6868 worse / worse | 0.7986 better / better | 0.9840 better / better | 0.7617 none / none | 0.7635 none / none |

### `mae_num_z`, cost of the mechanism

| rival | rate | tables | median contrast | tables above 0 | Wilcoxon p | B2 gains / none / loses, NB 1/4 | B2 gains / none / loses, NB 2/7 |
|---|---|---|---|---|---|---|---|
| `strong` | 20nan | 10 | +0.0044 | 6 of 10 | 0.557 | 0 / 10 / 0 | 0 / 10 / 0 |
| `strong` | 60nan | 10 | +0.0025 | 7 of 10 | 0.322 | 1 / 9 / 0 | 1 / 9 / 0 |
| `bar` | 20nan | 10 | +0.0038 | 7 of 10 | 0.322 | 0 / 10 / 0 | 0 / 10 / 0 |
| `bar` | 60nan | 10 | +0.0011 | 5 of 10 | 0.322 | 0 / 10 / 0 | 0 / 10 / 0 |
