# E272, E236 block 4 and E247 with TabPFN v3.5 in v2's place (ticket 138)

Reader at `4c91cac`, seeds 7001 to 7003.

Each study's own measure, comparison and rule. Both versions are read on the same variants; v3.5 has no cap on rows or classes, so a difference mixes the model and the caps where v2's 10,000 rows bind (`letter`, `gas-drift`, `mimic-wide`). A robustness check of the study's conclusion, not new evidence for it.

- v3.5 items: 54 of 54 whole. FAILED: none.
- Left out of both versions: none.

## Stands or changes

**CHANGES**: 14 of 27 lines keep their call (or their Nadeau-Bengio 1/4 word, where the study makes no call). Lines TabPFN does not enter are not listed, except E261's P1 and P3, which cannot move.

| study | line | TabPFN v2 | TabPFN v3.5 | result |
|---|---|---|---|---|
| E236 block 4 | mimic-sofa_natural, B2 against TabPFN | none; -1.2% | none; +1.4% | stands |
| E236 block 4 | mimic-sofa_natural, B2 against TabPFN PM | none; -0.7% | worse; +1.5% | **changes** |
| E236 block 4 | mimic-cardio_natural, B2 against TabPFN | better; -4.3% | worse; +2.2% | **changes** |
| E236 block 4 | mimic-cardio_natural, B2 against TabPFN PM | none; -0.4% | worse; +2.8% | **changes** |
| E236 block 4 | mimic-wide_natural, B2 against TabPFN | better; -12.7% | better; -1.2% | stands |
| E236 block 4 | mimic-wide_natural, B2 against TabPFN PM | better; -3.3% | worse; +3.2% | **changes** |
| E236 block 4 | mimic-sofa-donor_tmatch_20nan, B2 against TabPFN | none; +3.6% | worse; +4.3% | **changes** |
| E236 block 4 | mimic-cardio-donor_tmatch_20nan, B2 against TabPFN | better; -5.7% | worse; +3.1% | **changes** |
| E236 block 4 | mimic-wide-donor_tmatch_20nan, B2 against TabPFN | better; -5.6% | none; +0.2% | **changes** |
| E247 | mimic-sofa-donor, TabPFN, tmatch − trand | no difference; -0.0065 [-0.0433, +0.0304] | no difference; +0.0053 [-0.0395, +0.0501] | stands |
| E247 | mimic-sofa-donor, TabPFN, trand − mcar | no difference; +0.0040 [-0.0230, +0.0310] | no difference; -0.0053 [-0.0424, +0.0318] | stands |
| E247 | mimic-sofa-donor, B2 − TabPFN, tmatch − trand | no difference; +0.0086 [-0.0362, +0.0534] | no difference; -0.0032 [-0.0449, +0.0384] | stands |
| E247 | mimic-sofa-donor, B2 − TabPFN, trand − mcar | no difference; -0.0054 [-0.0371, +0.0262] | no difference; +0.0038 [-0.0354, +0.0431] | stands |
| E247 | mimic-cardio-donor, TabPFN, tmatch − trand | higher; +0.0248 [+0.0062, +0.0433] | no difference; +0.0129 [-0.0169, +0.0427] | **changes** |
| E247 | mimic-cardio-donor, TabPFN, trand − mcar | higher; +0.1293 [+0.0836, +0.1750] | higher; +0.0909 [+0.0475, +0.1344] | stands |
| E247 | mimic-cardio-donor, B2 − TabPFN, tmatch − trand | lower; -0.0243 [-0.0425, -0.0060] | no difference; -0.0124 [-0.0296, +0.0048] | **changes** |
| E247 | mimic-cardio-donor, B2 − TabPFN, trand − mcar | lower; -0.0768 [-0.1185, -0.0351] | lower; -0.0385 [-0.0731, -0.0038] | stands |
| E247 | mimic-wide-donor, TabPFN, tmatch − trand | no difference; -0.0009 [-0.0069, +0.0050] | no difference; -0.0016 [-0.0061, +0.0029] | stands |
| E247 | mimic-wide-donor, TabPFN, trand − mcar | higher; +0.2443 [+0.2331, +0.2555] | higher; +0.2170 [+0.2091, +0.2249] | stands |
| E247 | mimic-wide-donor, B2 − TabPFN, tmatch − trand | no difference; -0.0015 [-0.0097, +0.0067] | no difference; -0.0009 [-0.0047, +0.0030] | stands |
| E247 | mimic-wide-donor, B2 − TabPFN, trand − mcar | lower; -0.0512 [-0.0585, -0.0439] | lower; -0.0239 [-0.0271, -0.0207] | stands |
| E247 | mimic-sofa-donor, PM − TabPFN, tmatch | higher; +0.0111 [+0.0006, +0.0216] | no difference; +0.0106 [-0.0041, +0.0253] | **changes** |
| E247 | mimic-sofa-donor, PM − B2, tmatch | no difference; -0.0211 [-0.0587, +0.0166] | no difference; -0.0275 [-0.0696, +0.0145] | stands |
| E247 | mimic-cardio-donor, PM − TabPFN, tmatch | lower; -0.0495 [-0.0690, -0.0299] | no difference; +0.0006 [-0.0106, +0.0118] | **changes** |
| E247 | mimic-cardio-donor, PM − B2, tmatch | no difference; +0.0034 [-0.0220, +0.0287] | lower; -0.0260 [-0.0405, -0.0114] | **changes** |
| E247 | mimic-wide-donor, PM − TabPFN, tmatch | lower; -0.0281 [-0.0302, -0.0260] | lower; -0.0090 [-0.0110, -0.0069] | stands |
| E247 | mimic-wide-donor, PM − B2, tmatch | higher; +0.0259 [+0.0222, +0.0296] | lower; -0.0107 [-0.0134, -0.0080] | **changes** |

## E236 block 4, MIMIC (`v1` and `v2` are TRIDENT's): v3.5's tables, by the study's own reader (v2's: `docs/reports/e236-block4.md`)

### 2. Against each source: median gap · better / none / worse over the variants (descriptive)

|  | impute_score | RMSE (z) | MAE (z) | macro-F1 | dist_score |
|---|---|---|---|---|---|
| v2 vs v1 | +0.1% · 0 / 6 / 0 | +0.1% · 0 / 6 / 0 | +0.1% · 0 / 6 / 0 | +1.7% · 0 / 4 / 0 | -1.1% · 0 / 6 / 0 |
| v2 vs B2 | -0.2% · 0 / 6 / 0 | -0.2% · 0 / 6 / 0 | -0.2% · 0 / 6 / 0 | -0.8% · 0 / 4 / 0 | +0.9% · 0 / 6 / 0 |
| v2 vs bar | -3.0% · 3 / 3 / 0 | -3.0% · 4 / 2 / 0 | -3.8% · 4 / 2 / 0 | +4.8% · 3 / 1 / 0 | - |
| v2 vs missForest | -5.1% · 6 / 0 / 0 | -5.4% · 6 / 0 / 0 | -7.4% · 6 / 0 / 0 | +8.3% · 2 / 2 / 0 | - |
| v2 vs strong_live | -2.3% · 3 / 3 / 0 | -2.7% · 3 / 3 / 0 | -4.5% · 5 / 1 / 0 | +13.2% · 4 / 0 / 0 | - |
| v2 vs TabPFN v3.5 | +1.5% · 1 / 3 / 2 | +1.4% · 1 / 4 / 1 | +2.1% · 1 / 2 / 3 | +0.2% · 0 / 4 / 0 | -1.2% · 2 / 4 / 0 |
| v2 vs TabPFN v3.5 PM | +2.5% · 0 / 1 / 2 | +2.3% · 0 / 1 / 2 | +6.5% · 0 / 0 / 3 | -0.6% · 0 / 3 / 0 | +1.9% · 0 / 3 / 0 |
| B2 vs v2 | +0.2% · 0 / 6 / 0 | +0.2% · 0 / 6 / 0 | +0.2% · 0 / 6 / 0 | +0.8% · 0 / 4 / 0 | -0.9% · 0 / 6 / 0 |
| B2 vs v1 | +0.4% · 0 / 5 / 1 | +0.6% · 0 / 5 / 1 | +0.7% · 0 / 6 / 0 | +2.4% · 0 / 4 / 0 | -1.0% · 0 / 6 / 0 |
| B2 vs bar | -2.6% · 3 / 3 / 0 | -2.8% · 3 / 3 / 0 | -3.6% · 4 / 2 / 0 | +5.6% · 3 / 1 / 0 | - |
| B2 vs missForest | -4.9% · 6 / 0 / 0 | -4.8% · 6 / 0 / 0 | -7.8% · 6 / 0 / 0 | +9.2% · 3 / 1 / 0 | - |
| B2 vs strong_live | -1.9% · 3 / 3 / 0 | -1.9% · 3 / 3 / 0 | -3.8% · 4 / 2 / 0 | +13.7% · 4 / 0 / 0 | - |
| B2 vs TabPFN v3.5 | +1.8% · 1 / 2 / 3 | +1.6% · 1 / 3 / 2 | +2.7% · 0 / 3 / 3 | +0.9% · 1 / 3 / 0 | -3.5% · 2 / 4 / 0 |
| B2 vs TabPFN v3.5 PM | +2.8% · 0 / 0 / 3 | +2.6% · 0 / 1 / 2 | +7.0% · 0 / 0 / 3 | +0.0% · 0 / 3 / 0 | +1.8% · 0 / 2 / 1 |

No test across tables: the six variants are three cohorts twice (natural and tmatch). The TabPFN v3.5 PM rows cover the 3 natural variants only, the other rows all 6; plain against PM like for like is section 3's natural column. macro-F1 is higher-is-better; an em dash means no source logs the metric.

### 3. Natural and tmatch: impute_score median gap · better / none / worse (descriptive)

|  | natural | tmatch_20nan |
|---|---|---|
| v2 vs v1 | +0.0% · 0 / 3 / 0 | +0.2% · 0 / 3 / 0 |
| v2 vs B2 | -0.2% · 0 / 3 / 0 | -0.2% · 0 / 3 / 0 |
| v2 vs bar | -1.6% · 1 / 2 / 0 | -3.2% · 2 / 1 / 0 |
| v2 vs missForest | -4.5% · 3 / 0 / 0 | -6.1% · 3 / 0 / 0 |
| v2 vs strong_live | -4.4% · 2 / 1 / 0 | -1.5% · 1 / 2 / 0 |
| v2 vs TabPFN v3.5 | +1.1% · 1 / 2 / 0 | +3.0% · 0 / 1 / 2 |
| v2 vs TabPFN v3.5 PM | +2.5% · 0 / 1 / 2 | - |
| B2 vs v2 | +0.2% · 0 / 3 / 0 | +0.2% · 0 / 3 / 0 |
| B2 vs v1 | +0.1% · 0 / 3 / 0 | +0.4% · 0 / 2 / 1 |
| B2 vs bar | -1.4% · 1 / 2 / 0 | -2.6% · 2 / 1 / 0 |
| B2 vs missForest | -4.4% · 3 / 0 / 0 | -5.4% · 3 / 0 / 0 |
| B2 vs strong_live | -4.2% · 2 / 1 / 0 | -0.8% · 1 / 2 / 0 |
| B2 vs TabPFN v3.5 | +1.4% · 1 / 1 / 1 | +3.1% · 0 / 1 / 2 |
| B2 vs TabPFN v3.5 PM | +2.8% · 0 / 0 / 3 | - |

### 4. Per variant, side by side (descriptive)

Mean over folds: v2 on its own folds, each other source on the folds it shares with v2. `*` = fewer than 15 folds or fold pairs. TabPFN v3.5 PM ran on the natural variants only (em dash on tmatch).

impute_score:

| variant | v2 | v1 | B2 | bar | missForest | strong_live | TabPFN v3.5 | TabPFN v3.5 PM |
|---|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | 0.8833 | 0.8842 | 0.8854 | 0.8976 | 0.9376 | 0.9241 | 0.8734 | 0.8726 |
| mimic-cardio_natural | 0.8101 | 0.8040 | 0.8125 | 0.8170 | 0.8295 | 0.8203 | 0.7948 | 0.7901 |
| mimic-wide_natural | 0.6664 | 0.6663 | 0.6671 | 0.6882 | 0.6976 | 0.6976 | 0.6752 | 0.6466 |
| mimic-sofa-donor_tmatch_20nan | 0.9171 | 0.9196 | 0.9236 | 0.9479 | 0.9764 | 0.9306 | 0.8855 | - |
| mimic-cardio-donor_tmatch_20nan | 0.8729 | 0.8665 | 0.8736 | 0.9055 | 0.9080 | 0.8666 | 0.8471 | - |
| mimic-wide-donor_tmatch_20nan | 0.9098 | 0.9084 | 0.9112 | 0.9359 | 1.0229 | 0.9386 | 0.9095 | - |

RMSE (z):

| variant | v2 | v1 | B2 | bar | missForest | strong_live | TabPFN v3.5 | TabPFN v3.5 PM |
|---|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | 0.8980 | 0.8971 | 0.9000 | 0.9102 | 0.9577 | 0.9330 | 0.8887 | 0.8888 |
| mimic-cardio_natural | 0.8190 | 0.8143 | 0.8214 | 0.8245 | 0.8383 | 0.8289 | 0.8052 | 0.8004 |
| mimic-wide_natural | 0.6550 | 0.6551 | 0.6559 | 0.6761 | 0.6859 | 0.6859 | 0.6654 | 0.6352 |
| mimic-sofa-donor_tmatch_20nan | 0.8125 | 0.8157 | 0.8250 | 0.8571 | 0.8713 | 0.8311 | 0.7976 | - |
| mimic-cardio-donor_tmatch_20nan | 0.8967 | 0.8906 | 0.8977 | 0.9299 | 0.9322 | 0.8906 | 0.8710 | - |
| mimic-wide-donor_tmatch_20nan | 0.9283 | 0.9269 | 0.9297 | 0.9549 | 1.0437 | 0.9577 | 0.9279 | - |

MAE (z):

| variant | v2 | v1 | B2 | bar | missForest | strong_live | TabPFN v3.5 | TabPFN v3.5 PM |
|---|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | 0.4920 | 0.4929 | 0.4910 | 0.4996 | 0.5366 | 0.5389 | 0.4752 | 0.4718 |
| mimic-cardio_natural | 0.4503 | 0.4496 | 0.4538 | 0.4558 | 0.4675 | 0.4653 | 0.4268 | 0.4229 |
| mimic-wide_natural | 0.4085 | 0.4087 | 0.4098 | 0.4272 | 0.4343 | 0.4343 | 0.4117 | 0.3828 |
| mimic-sofa-donor_tmatch_20nan | 0.5437 | 0.5461 | 0.5519 | 0.5826 | 0.6151 | 0.5769 | 0.5405 | - |
| mimic-cardio-donor_tmatch_20nan | 0.5686 | 0.5567 | 0.5649 | 0.6062 | 0.6082 | 0.5639 | 0.5339 | - |
| mimic-wide-donor_tmatch_20nan | 0.6382 | 0.6352 | 0.6386 | 0.6594 | 0.7560 | 0.6602 | 0.6389 | - |

macro-F1:

| variant | v2 | v1 | B2 | bar | missForest | strong_live | TabPFN v3.5 | TabPFN v3.5 PM |
|---|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | 0.4785 | 0.4660 | 0.4831 | 0.4509 | 0.4455 | 0.4134 | 0.4803 | 0.4808 |
| mimic-cardio_natural | 0.4060 | 0.4029 | 0.4053 | 0.3655 | 0.3653 | 0.3666 | 0.4006 | 0.4144 |
| mimic-wide_natural | 0.4467 | 0.4450 | 0.4498 | 0.4319 | 0.4091 | 0.4091 | 0.4431 | 0.4496 |
| mimic-sofa-donor_tmatch_20nan | 0.5269 | 0.4752 | 0.5452 | 0.5587 | 0.5033 | 0.4267 | 0.5446 | - |
| mimic-cardio-donor_tmatch_20nan | - | - | - | - | - | - | - | - |
| mimic-wide-donor_tmatch_20nan | - | - | - | - | - | - | - | - |

dist_score:

| variant | v2 | v1 | B2 | bar | missForest | strong_live | TabPFN v3.5 | TabPFN v3.5 PM |
|---|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | 0.5017 | 0.5129 | 0.4930 | - | - | - | 0.5106 | 0.5028 |
| mimic-cardio_natural | 0.3937 | 0.3973 | 0.3948 | - | - | - | 0.3964 | 0.3738 |
| mimic-wide_natural | 0.2777 | 0.2813 | 0.2775 | - | - | - | 0.2960 | 0.2726 |
| mimic-sofa-donor_tmatch_20nan | 0.6629 | 0.6815 | 0.6413 | - | - | - | 0.6655 | - |
| mimic-cardio-donor_tmatch_20nan | 0.5770 | 0.5575 | 0.5635 | - | - | - | 0.5783 | - |
| mimic-wide-donor_tmatch_20nan | 0.6344 | 0.6317 | 0.6414 | - | - | - | 0.7190 | - |

### 5. Per variant, impute_score gap (Nadeau–Bengio call per variant, descriptive)

| variant | v2 vs v1 | v2 vs B2 | v2 vs bar | v2 vs missForest | v2 vs strong_live | v2 vs TabPFN v3.5 | v2 vs TabPFN v3.5 PM |
|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | -0.1% (none) | -0.2% (none) | -1.6% (none) | -5.8% (better) | -4.4% (better) | +1.1% (none) | +1.2% (none) |
| mimic-cardio_natural | +0.8% (none) | -0.3% (none) | -0.8% (none) | -2.3% (better) | -1.2% (none) | +1.9% (none) | +2.5% (worse) |
| mimic-wide_natural | +0.0% (none) | -0.1% (none) | -3.2% (better) | -4.5% (better) | -4.5% (better) | -1.3% (better) | +3.1% (worse) |
| mimic-sofa-donor_tmatch_20nan | -0.3% (none) | -0.7% (none) | -3.2% (none) | -6.1% (better) | -1.5% (none) | +3.6% (worse) | - |
| mimic-cardio-donor_tmatch_20nan | +0.7% (none) | -0.1% (none) | -3.6% (better) | -3.9% (better) | +0.7% (none) | +3.0% (worse) | - |
| mimic-wide-donor_tmatch_20nan | +0.2% (none) | -0.2% (none) | -2.8% (better) | -11.1% (better) | -3.1% (better) | +0.0% (none) | - |

| variant | B2 vs v2 | B2 vs v1 | B2 vs bar | B2 vs missForest | B2 vs strong_live | B2 vs TabPFN v3.5 | B2 vs TabPFN v3.5 PM |
|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | +0.2% (none) | +0.1% (none) | -1.4% (none) | -5.6% (better) | -4.2% (better) | +1.4% (none) | +1.5% (worse) |
| mimic-cardio_natural | +0.3% (none) | +1.1% (none) | -0.6% (none) | -2.1% (better) | -0.9% (none) | +2.2% (worse) | +2.8% (worse) |
| mimic-wide_natural | +0.1% (none) | +0.1% (none) | -3.1% (better) | -4.4% (better) | -4.4% (better) | -1.2% (better) | +3.2% (worse) |
| mimic-sofa-donor_tmatch_20nan | +0.7% (none) | +0.4% (none) | -2.6% (none) | -5.4% (better) | -0.8% (none) | +4.3% (worse) | - |
| mimic-cardio-donor_tmatch_20nan | +0.1% (none) | +0.8% (none) | -3.5% (better) | -3.8% (better) | +0.8% (none) | +3.1% (worse) | - |
| mimic-wide-donor_tmatch_20nan | +0.2% (none) | +0.3% (worse) | -2.6% (better) | -10.9% (better) | -2.9% (better) | +0.2% (none) | - |

## E247, the gap patterns of MIMIC moved and scattered: v3.5's tables, by the study's own reader (v2's: `docs/reports/e247-mimic-transplants.md`)

### mimic-sofa-donor

| quantity | tmatch | trand | mcar | tmatch − trand | trand − mcar |
|---|---|---|---|---|---|
| B2 | 0.9236 | 0.9215 | 0.9230 | +0.0021 [-0.0544, +0.0586] · no difference / no difference / no difference | -0.0015 [-0.0446, +0.0417] · no difference / no difference / no difference |
| TabPFN v3.5 | 0.8855 | 0.8802 | 0.8855 | +0.0053 [-0.0395, +0.0501] · no difference / no difference / no difference | -0.0053 [-0.0424, +0.0318] · no difference / no difference / no difference |
| bar | 0.9479 | 0.9648 | 0.9460 | -0.0169 [-0.0696, +0.0358] · no difference / no difference / no difference | +0.0188 [-0.0160, +0.0536] · no difference / no difference / higher |
| strong_live | 0.9306 | 0.9412 | 0.9186 | -0.0105 [-0.0335, +0.0124] · no difference / no difference / no difference | +0.0225 [+0.0041, +0.0410] · higher / higher / higher |
| B2 − TabPFN v3.5 | +0.0382 | +0.0414 | +0.0375 | -0.0032 [-0.0449, +0.0384] · no difference / no difference / no difference | +0.0038 [-0.0354, +0.0431] · no difference / no difference / no difference |
| B2 − bar | -0.0242 | -0.0432 | -0.0230 | +0.0190 [-0.0449, +0.0829] · no difference / no difference / no difference | -0.0203 [-0.0747, +0.0341] · no difference / no difference / no difference |
| B2 − strong_live | -0.0070 | -0.0196 | +0.0044 | +0.0126 [-0.0389, +0.0642] · no difference / no difference / no difference | -0.0240 [-0.0673, +0.0193] · no difference / no difference / lower |

### mimic-cardio-donor

| quantity | tmatch | trand | mcar | tmatch − trand | trand − mcar |
|---|---|---|---|---|---|
| B2 | 0.8736 | 0.8732 | 0.8207 | +0.0005 [-0.0231, +0.0240] · no difference / no difference / no difference | +0.0525 [+0.0181, +0.0868] · higher / higher / higher |
| TabPFN v3.5 | 0.8471 | 0.8342 | 0.7432 | +0.0129 [-0.0169, +0.0427] · no difference / no difference / no difference | +0.0909 [+0.0475, +0.1344] · higher / higher / higher |
| bar | 0.9055 | 0.9094 | 0.8280 | -0.0039 [-0.0406, +0.0328] · no difference / no difference / no difference | +0.0815 [+0.0350, +0.1279] · higher / higher / higher |
| strong_live | 0.8666 | 0.8685 | 0.7916 | -0.0019 [-0.0448, +0.0410] · no difference / no difference / no difference | +0.0769 [+0.0358, +0.1180] · higher / higher / higher |
| B2 − TabPFN v3.5 | +0.0266 | +0.0390 | +0.0775 | -0.0124 [-0.0296, +0.0048] · no difference / no difference / lower | -0.0385 [-0.0731, -0.0038] · lower / lower / lower |
| B2 − bar | -0.0319 | -0.0363 | -0.0073 | +0.0044 [-0.0256, +0.0344] · no difference / no difference / no difference | -0.0290 [-0.0575, -0.0004] · lower / no difference / lower |
| B2 − strong_live | +0.0070 | +0.0047 | +0.0291 | +0.0024 [-0.0313, +0.0361] · no difference / no difference / no difference | -0.0244 [-0.0592, +0.0103] · no difference / no difference / lower |

### mimic-wide-donor

| quantity | tmatch | trand | mcar | tmatch − trand | trand − mcar |
|---|---|---|---|---|---|
| B2 | 0.9112 | 0.9137 | 0.7206 | -0.0024 [-0.0087, +0.0038] · no difference / no difference / no difference | +0.1931 [+0.1849, +0.2013] · higher / higher / higher |
| TabPFN v3.5 | 0.9095 | 0.9111 | 0.6941 | -0.0016 [-0.0061, +0.0029] · no difference / no difference / no difference | +0.2170 [+0.2091, +0.2249] · higher / higher / higher |
| bar | 0.9359 | 0.9339 | 0.7293 | +0.0020 [-0.0014, +0.0054] · no difference / no difference / higher | +0.2047 [+0.1969, +0.2125] · higher / higher / higher |
| strong_live | 0.9386 | 0.9383 | 0.7584 | +0.0004 [-0.0032, +0.0039] · no difference / no difference / no difference | +0.1799 [+0.1732, +0.1865] · higher / higher / higher |
| B2 − TabPFN v3.5 | +0.0017 | +0.0026 | +0.0265 | -0.0009 [-0.0047, +0.0030] · no difference / no difference / no difference | -0.0239 [-0.0271, -0.0207] · lower / lower / lower |
| B2 − bar | -0.0247 | -0.0203 | -0.0087 | -0.0044 [-0.0087, -0.0002] · lower / no difference / lower | -0.0116 [-0.0160, -0.0072] · lower / lower / lower |
| B2 − strong_live | -0.0274 | -0.0246 | -0.0378 | -0.0028 [-0.0076, +0.0020] · no difference / no difference / lower | +0.0132 [+0.0092, +0.0173] · higher / higher / higher |

### TabPFN v3.5 with 20% extra gaps in its context (PM), on tmatch

| table | B2 | TabPFN v3.5 | PM | PM − TabPFN v3.5 | PM − B2 |
|---|---|---|---|---|---|
| mimic-sofa-donor | 0.9236 | 0.8855 | 0.8961 | +0.0106 [-0.0041, +0.0253] · no difference / no difference / higher | -0.0275 [-0.0696, +0.0145] · no difference / no difference / lower |
| mimic-cardio-donor | 0.8736 | 0.8471 | 0.8477 | +0.0006 [-0.0106, +0.0118] · no difference / no difference / no difference | -0.0260 [-0.0405, -0.0114] · lower / lower / lower |
| mimic-wide-donor | 0.9112 | 0.9095 | 0.9005 | -0.0090 [-0.0110, -0.0069] · lower / lower / lower | -0.0107 [-0.0134, -0.0080] · lower / lower / lower |
