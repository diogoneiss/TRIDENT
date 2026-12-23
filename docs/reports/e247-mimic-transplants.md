# E247: MIMIC transplants, B2 and TabPFN v2 (ticket 125, S11 and B-15)

Read 2026-12-23 06:38 GMT-3 from commit `9864f257719c555e4949b4795265957e2da221a0`, command `scripts/explore/e247_read.py e247 read`, 8 processes.

Descriptive, **no call**. Induced `impute_score`; a gap is B2 − opponent in score units, negative when B2 is ahead. `tmatch − trand`: what the gaps' dependence on the row costs; `trand − mcar`: what the blocks cost; above 0 is a cost, and for a gap it is ground B2 loses. `bar` and `strong_live` are each run's best member, which may change from one variant to another. NB: Nadeau–Bengio 95% interval over the 15 (seed, fold) pairs at that test/train ratio; old t: the plain t interval with every seed agreeing. Lower is better for every score here.

Each contrast: mean fold difference [NB 1/4] · reading at NB 1/4 / NB 2/7 / old t.

## Coverage

| source | found / expected | missing |
|---|---|---|
| B2, tmatch (`e236-b4-b2`) | 9 / 9 | none |
| B2, trand and mcar (`e247-b2`) | 18 / 18 | none |
| TabPFN v2, tmatch (E236's CSVs) | 9 / 9 | none |
| TabPFN v2, trand and mcar (`e247-tabpfn/tabpfn`) | 18 / 18 | none |
| TabPFN v2 PM, tmatch (`e247-tabpfn/tabpfn`) | 9 / 9 | none |

## mimic-sofa-donor

| quantity | tmatch | trand | mcar | tmatch − trand | trand − mcar |
|---|---|---|---|---|---|
| B2 | 0.9236 | 0.9215 | 0.9230 | +0.0021 [-0.0544, +0.0586] · no difference / no difference / no difference | -0.0015 [-0.0446, +0.0417] · no difference / no difference / no difference |
| TabPFN v2 | 0.8914 | 0.8979 | 0.8939 | -0.0065 [-0.0433, +0.0304] · no difference / no difference / no difference | +0.0040 [-0.0230, +0.0310] · no difference / no difference / no difference |
| bar | 0.9479 | 0.9648 | 0.9460 | -0.0169 [-0.0696, +0.0358] · no difference / no difference / no difference | +0.0188 [-0.0160, +0.0536] · no difference / no difference / higher |
| strong_live | 0.9306 | 0.9412 | 0.9186 | -0.0105 [-0.0335, +0.0124] · no difference / no difference / no difference | +0.0225 [+0.0041, +0.0410] · higher / higher / higher |
| B2 − TabPFN v2 | +0.0322 | +0.0236 | +0.0291 | +0.0086 [-0.0362, +0.0534] · no difference / no difference / no difference | -0.0054 [-0.0371, +0.0262] · no difference / no difference / no difference |
| B2 − bar | -0.0242 | -0.0432 | -0.0230 | +0.0190 [-0.0449, +0.0829] · no difference / no difference / no difference | -0.0203 [-0.0747, +0.0341] · no difference / no difference / no difference |
| B2 − strong_live | -0.0070 | -0.0196 | +0.0044 | +0.0126 [-0.0389, +0.0642] · no difference / no difference / no difference | -0.0240 [-0.0673, +0.0193] · no difference / no difference / lower |

## mimic-cardio-donor

| quantity | tmatch | trand | mcar | tmatch − trand | trand − mcar |
|---|---|---|---|---|---|
| B2 | 0.8736 | 0.8732 | 0.8207 | +0.0005 [-0.0231, +0.0240] · no difference / no difference / no difference | +0.0525 [+0.0181, +0.0868] · higher / higher / higher |
| TabPFN v2 | 0.9265 | 0.9017 | 0.7724 | +0.0248 [+0.0062, +0.0433] · higher / higher / higher | +0.1293 [+0.0836, +0.1750] · higher / higher / higher |
| bar | 0.9055 | 0.9094 | 0.8280 | -0.0039 [-0.0406, +0.0328] · no difference / no difference / no difference | +0.0815 [+0.0350, +0.1279] · higher / higher / higher |
| strong_live | 0.8666 | 0.8685 | 0.7916 | -0.0019 [-0.0448, +0.0410] · no difference / no difference / no difference | +0.0769 [+0.0358, +0.1180] · higher / higher / higher |
| B2 − TabPFN v2 | -0.0528 | -0.0285 | +0.0483 | -0.0243 [-0.0425, -0.0060] · lower / lower / lower | -0.0768 [-0.1185, -0.0351] · lower / lower / lower |
| B2 − bar | -0.0319 | -0.0363 | -0.0073 | +0.0044 [-0.0256, +0.0344] · no difference / no difference / no difference | -0.0290 [-0.0575, -0.0004] · lower / no difference / lower |
| B2 − strong_live | +0.0070 | +0.0047 | +0.0291 | +0.0024 [-0.0313, +0.0361] · no difference / no difference / no difference | -0.0244 [-0.0592, +0.0103] · no difference / no difference / lower |

## mimic-wide-donor

| quantity | tmatch | trand | mcar | tmatch − trand | trand − mcar |
|---|---|---|---|---|---|
| B2 | 0.9112 | 0.9137 | 0.7206 | -0.0024 [-0.0087, +0.0038] · no difference / no difference / no difference | +0.1931 [+0.1849, +0.2013] · higher / higher / higher |
| TabPFN v2 | 0.9652 | 0.9662 | 0.7219 | -0.0009 [-0.0069, +0.0050] · no difference / no difference / no difference | +0.2443 [+0.2331, +0.2555] · higher / higher / higher |
| bar | 0.9359 | 0.9339 | 0.7293 | +0.0020 [-0.0014, +0.0054] · no difference / no difference / higher | +0.2047 [+0.1969, +0.2125] · higher / higher / higher |
| strong_live | 0.9386 | 0.9383 | 0.7584 | +0.0004 [-0.0032, +0.0039] · no difference / no difference / no difference | +0.1799 [+0.1732, +0.1865] · higher / higher / higher |
| B2 − TabPFN v2 | -0.0540 | -0.0525 | -0.0013 | -0.0015 [-0.0097, +0.0067] · no difference / no difference / no difference | -0.0512 [-0.0585, -0.0439] · lower / lower / lower |
| B2 − bar | -0.0247 | -0.0203 | -0.0087 | -0.0044 [-0.0087, -0.0002] · lower / no difference / lower | -0.0116 [-0.0160, -0.0072] · lower / lower / lower |
| B2 − strong_live | -0.0274 | -0.0246 | -0.0378 | -0.0028 [-0.0076, +0.0020] · no difference / no difference / lower | +0.0132 [+0.0092, +0.0173] · higher / higher / higher |

## TabPFN v2 with 20% extra gaps in its context (PM), on tmatch

| table | B2 | TabPFN v2 | PM | PM − TabPFN v2 | PM − B2 |
|---|---|---|---|---|---|
| mimic-sofa-donor | 0.9236 | 0.8914 | 0.9025 | +0.0111 [+0.0006, +0.0216] · higher / no difference / higher | -0.0211 [-0.0587, +0.0166] · no difference / no difference / lower |
| mimic-cardio-donor | 0.8736 | 0.9265 | 0.8770 | -0.0495 [-0.0690, -0.0299] · lower / lower / lower | +0.0034 [-0.0220, +0.0287] · no difference / no difference / no difference |
| mimic-wide-donor | 0.9112 | 0.9652 | 0.9371 | -0.0281 [-0.0302, -0.0260] · lower / lower / lower | +0.0259 [+0.0222, +0.0296] · higher / higher / higher |

