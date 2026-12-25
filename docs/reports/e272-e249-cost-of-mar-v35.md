# E272, E249 and E263 with TabPFN v3.5 in v2's place (ticket 138)

Reader at `4c91cac`, seeds 7001 to 7003.

Each study's own measure, comparison and rule. Both versions are read on the same variants; v3.5 has no cap on rows or classes, so a difference mixes the model and the caps where v2's 10,000 rows bind (`letter`, `gas-drift`, `mimic-wide`). A robustness check of the study's conclusion, not new evidence for it.

- v3.5 items: 168 of 168 whole. FAILED: none.
- Left out of both versions: none.

## Stands or changes

**STANDS**: 3 of 3 lines keep their call (or their Nadeau-Bengio 1/4 word, where the study makes no call). Lines TabPFN does not enter are not listed, except E261's P1 and P3, which cannot move.

| study | line | TabPFN v2 | TabPFN v3.5 | result |
|---|---|---|---|---|
| E249 | B2 − `strong` | NO COST DETECTED (LOW POWER); tables worse / none / better 0 / 3 / 1 | NO COST DETECTED (LOW POWER); tables worse / none / better 0 / 4 / 0 | stands |
| E263 | MAR minus its control at 20nan, B2 − `strong` | no cost detected; median +0.0040, Holm p 0.603, 8 of 12 above 0 | no cost detected; median -0.0007, Holm p 0.848, 5 of 12 above 0 | stands |
| E263 | MAR minus its control at 60nan, B2 − `strong` | no cost detected; median -0.0014, Holm p 0.622, 5 of 12 above 0 | no cost detected; median -0.0024, Holm p 0.848, 6 of 12 above 0 | stands |

## E249, MAR minus its control, four tables: v3.5's tables, by the study's own reader (v2's: `docs/reports/e249-mar-against-its-control.md`)

### 2. The difference of differences per table (mean, Nadeau–Bengio 95% interval, NB 1/4)

| opponent | pendigits | letter | vehicle | biodeg |
|---|---|---|---|---|
| `strong` | -0.0095 [-0.0193, +0.0003] none | -0.0059 [-0.0129, +0.0012] none | -0.0448 [-0.1702, +0.0807] none | +0.0006 [-0.0535, +0.0546] none |
| `bar` | -0.0020 [-0.0126, +0.0085] none | +0.0082 [+0.0029, +0.0135] worse | +0.0201 [-0.0205, +0.0606] none | +0.0105 [-0.0451, +0.0660] none |
| `strong_live` | -0.0050 [-0.0217, +0.0117] none | -0.0281 [-0.0402, -0.0161] better | +0.0163 [-0.0456, +0.0783] none | -0.0025 [-0.0554, +0.0504] none |
| TabPFN v3.5 | -0.0095 [-0.0193, +0.0003] none | -0.0059 [-0.0129, +0.0012] none | -0.0448 [-0.1702, +0.0807] none | +0.0006 [-0.0535, +0.0546] none |
| tuned bar (oracle) | -0.0060 [-0.0162, +0.0042] none | +0.0078 [+0.0034, +0.0123] worse | +0.0200 [-0.0209, +0.0609] none | +0.0161 [-0.0379, +0.0700] none |
| tuned bar (masked) | -0.0051 [-0.0149, +0.0048] none | +0.0078 [+0.0025, +0.0131] worse | +0.0183 [-0.0184, +0.0549] none | +0.0133 [-0.0499, +0.0765] none |

### 3. Tables better / none / worse for B2 under MAR, by interval rule

Only NB 1/4 on `strong` and `bar` carries a call.

| opponent | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|
| `strong` | 0 / 4 / 0 | 0 / 4 / 0 | 2 / 2 / 0 |
| `bar` | 0 / 3 / 1 | 0 / 3 / 1 | 0 / 2 / 2 |
| `strong_live` | 1 / 3 / 0 | 1 / 3 / 0 | 1 / 3 / 0 |
| TabPFN v3.5 | 0 / 4 / 0 | 0 / 4 / 0 | 2 / 2 / 0 |
| tuned bar (oracle) | 0 / 3 / 1 | 0 / 3 / 1 | 1 / 1 / 2 |
| tuned bar (masked) | 0 / 3 / 1 | 0 / 3 / 1 | 1 / 1 / 2 |

### 4. `impute_score` on each side, with the member chosen per seed

| variant | B2 | `strong` | `bar` | `strong_live` | TabPFN v3.5 | tuned bar (oracle) | tuned bar (masked) |
|---|---|---|---|---|---|---|---|
| pendigits_marf_60nan | 0.3851 | 0.3010 (tabpfn, tabpfn, tabpfn) | 0.4120 (knn5, knn5, knn5) | 0.4800 (missforest, missforest, missforest) | 0.3010 | 0.4084 (hgb_tuned, lgbm_tuned, hgb_tuned) | 0.4093 (hgb_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked) |
| letter_marf_60nan | 0.5157 | 0.4144 (tabpfn, tabpfn, tabpfn) | 0.5386 (lgbm, lgbm, lgbm) | 0.6611 (missforest, missforest, missforest) | 0.4144 | 0.5255 (lgbm_tuned, lgbm_tuned, lgbm_tuned) | 0.5253 (lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked) |
| vehicle_marf_60nan | 0.4966 | 0.4095 (tabpfn, tabpfn, tabpfn) | 0.4967 (hgb, lgbm, lgbm) | 0.4772 (ice, ice, ice) | 0.4095 | 0.4956 (hgb_tuned, hgb_tuned, lgbm_tuned) | 0.4946 (hgb_tuned_masked, lgbm_tuned_masked, hgb_tuned_masked) |
| biodeg_marf_60nan | 0.6861 | 0.5770 (tabpfn, tabpfn, tabpfn) | 0.7116 (lgbm, lgbm, lgbm) | 0.7245 (missforest, missforest, missforest) | 0.5770 | 0.7085 (hgb_tuned, hgb_tuned, lgbm_tuned) | 0.7093 (hgb_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked) |
| pendigits_marfctl_60nan | 0.4055 | 0.3120 (tabpfn, tabpfn, tabpfn) | 0.4304 (hgb, lgbm, lgbm) | 0.4954 (missforest, missforest, missforest) | 0.3120 | 0.4228 (hgb_tuned, lgbm_tuned, hgb_tuned) | 0.4246 (hgb_tuned_masked, hgb_tuned_masked, hgb_tuned_masked) |
| letter_marfctl_60nan | 0.5234 | 0.4162 (tabpfn, tabpfn, tabpfn) | 0.5544 (lgbm, lgbm, lgbm) | 0.6407 (missforest, missforest, missforest) | 0.4162 | 0.5410 (lgbm_tuned, lgbm_tuned, lgbm_tuned) | 0.5408 (lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked) |
| vehicle_marfctl_60nan | 0.5479 | 0.4160 (tabpfn, tabpfn, tabpfn) | 0.5680 (hgb, hgb, lgbm) | 0.5448 (ice, missforest, ice) | 0.4160 | 0.5669 (hgb_tuned, lgbm_tuned, lgbm_tuned) | 0.5642 (hgb_tuned_masked, hgb_tuned_masked, hgb_tuned_masked) |
| biodeg_marfctl_60nan | 0.6787 | 0.5702 (tabpfn, tabpfn, tabpfn) | 0.7147 (lgbm, lgbm, hgb) | 0.7146 (missforest, missforest, missforest) | 0.5702 | 0.7172 (hgb_tuned, lgbm_tuned, hgb_tuned) | 0.7152 (lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked) |

## E263, MAR minus its control, 12 tables: v3.5's tables, by the study's own reader (v2's: `docs/reports/e263-mar.md`)

### 2. Cost of the mechanism, `impute_score`

Per table, (B2 − rival) on `marf` minus the same on `marfctl`, paired by seed and fold, in the score's points; above 0, MAR costs B2 ground. The rival is chosen in each variant apart. Two-sided Wilcoxon over the tables, Holm over the two rates within a rival. `strong` is primary, `bar` secondary.

| rival | rate | tables | median contrast | tables above 0 | Wilcoxon p | Holm p | call | B2 gains / none / loses, NB 1/4 | B2 gains / none / loses, NB 2/7 |
|---|---|---|---|---|---|---|---|---|---|
| `strong` | 20nan | 12 | -0.0007 | 5 of 12 | 0.424 | 0.848 | **no cost detected** | 0 / 12 / 0 | 0 / 12 / 0 |
| `strong` | 60nan | 12 | -0.0024 | 6 of 12 | 0.47 | 0.848 | **no cost detected** | 2 / 10 / 0 | 2 / 10 / 0 |
| `bar` | 20nan | 12 | +0.0014 | 7 of 12 | 0.519 | 0.519 | **no cost detected** | 0 / 12 / 0 | 0 / 12 / 0 |
| `bar` | 60nan | 12 | +0.0062 | 8 of 12 | 0.11 | 0.22 | **no cost detected** | 0 / 12 / 0 | 0 / 12 / 0 |

#### Per table

| rival | rate | table | fold pairs | B2 − rival, MAR | same, control | contrast | NB 1/4, 95% | NB 2/7, 95% |
|---|---|---|---|---|---|---|---|---|
| `strong` | 20nan | climate-model-simulation-crashes | 15 | +0.0115 | +0.0141 | -0.0026 | [-0.0340, +0.0288] none | [-0.0357, +0.0305] none |
| `strong` | 20nan | wall-robot-navigation | 15 | +0.0457 | +0.0491 | -0.0034 | [-0.0186, +0.0119] none | [-0.0195, +0.0127] none |
| `strong` | 20nan | tic-tac-toe | 15 | +0.1123 | +0.1124 | -0.0001 | [-0.0578, +0.0577] none | [-0.0610, +0.0608] none |
| `strong` | 20nan | mfeat-zernike | 15 | +0.1570 | +0.1603 | -0.0033 | [-0.0131, +0.0066] none | [-0.0137, +0.0071] none |
| `strong` | 20nan | segment | 15 | +0.0932 | +0.0556 | +0.0376 | [-0.0781, +0.1534] none | [-0.0845, +0.1597] none |
| `strong` | 20nan | cmc | 15 | +0.0351 | +0.0247 | +0.0104 | [-0.0902, +0.1109] none | [-0.0957, +0.1164] none |
| `strong` | 20nan | steel-plates-fault | 15 | +0.1325 | +0.1167 | +0.0159 | [-0.0428, +0.0745] none | [-0.0460, +0.0777] none |
| `strong` | 20nan | wdbc | 15 | +0.1235 | +0.1153 | +0.0082 | [-0.0986, +0.1150] none | [-0.1045, +0.1209] none |
| `strong` | 20nan | texture | 15 | +0.0541 | +0.0555 | -0.0014 | [-0.0038, +0.0010] none | [-0.0039, +0.0012] none |
| `strong` | 20nan | churn | 15 | +0.0160 | +0.0100 | +0.0061 | [-0.0039, +0.0160] none | [-0.0044, +0.0166] none |
| `strong` | 20nan | diabetes | 15 | +0.0355 | +0.0385 | -0.0030 | [-0.0503, +0.0444] none | [-0.0529, +0.0470] none |
| `strong` | 20nan | splice | 15 | +0.0902 | +0.0942 | -0.0040 | [-0.0208, +0.0127] none | [-0.0217, +0.0136] none |
| `strong` | 60nan | climate-model-simulation-crashes | 15 | +0.0207 | +0.0122 | +0.0085 | [-0.0128, +0.0297] none | [-0.0140, +0.0309] none |
| `strong` | 60nan | wall-robot-navigation | 15 | +0.0690 | +0.0661 | +0.0030 | [-0.0074, +0.0133] none | [-0.0080, +0.0139] none |
| `strong` | 60nan | tic-tac-toe | 15 | +0.0340 | +0.0424 | -0.0084 | [-0.0569, +0.0400] none | [-0.0596, +0.0427] none |
| `strong` | 60nan | mfeat-zernike | 15 | +0.1248 | +0.1366 | -0.0118 | [-0.0208, -0.0029] better | [-0.0213, -0.0024] better |
| `strong` | 60nan | segment | 15 | +0.0669 | +0.0666 | +0.0003 | [-0.0636, +0.0641] none | [-0.0671, +0.0676] none |
| `strong` | 60nan | cmc | 15 | +0.0380 | +0.0286 | +0.0094 | [-0.0610, +0.0799] none | [-0.0649, +0.0838] none |
| `strong` | 60nan | steel-plates-fault | 15 | +0.0784 | +0.1084 | -0.0301 | [-0.0819, +0.0218] none | [-0.0848, +0.0247] none |
| `strong` | 60nan | wdbc | 15 | +0.0904 | +0.1424 | -0.0520 | [-0.1596, +0.0555] none | [-0.1655, +0.0614] none |
| `strong` | 60nan | texture | 15 | +0.0401 | +0.0453 | -0.0051 | [-0.0107, +0.0004] none | [-0.0110, +0.0007] none |
| `strong` | 60nan | churn | 15 | +0.0326 | +0.0243 | +0.0083 | [-0.0024, +0.0190] none | [-0.0030, +0.0196] none |
| `strong` | 60nan | diabetes | 15 | +0.0510 | +0.0383 | +0.0128 | [-0.0225, +0.0480] none | [-0.0245, +0.0500] none |
| `strong` | 60nan | splice | 15 | +0.0627 | +0.0865 | -0.0237 | [-0.0357, -0.0118] better | [-0.0364, -0.0111] better |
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
