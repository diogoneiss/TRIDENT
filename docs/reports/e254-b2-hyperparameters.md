# E254: sensitivity of B2 to its hyperparameters (ticket 127)

Read 2026-12-23 15:52 GMT-3 from commit `f3b4305fc207b5af4621604958bd70f5419a7165`, command `scripts/explore/e254_read.py e254 read`, 7 processes.

Descriptive, **no call**. A is B2 with the one change named, B is B2 (`e236-b2-b2`). These tables and seeds were read for B2 in E236: an arm that wins here was picked on read data and would need its own confirmation. B2's configuration does not change on this page.

Gap = (A − B) / B of the paired means, negative when A is ahead; every measure is lower-is-better. NB: Nadeau–Bengio 95% interval over the 15 (seed, fold) pairs at that test/train ratio; old t: the plain t interval with every seed agreeing.

Fills used whose rescored `impute_score` is off the record by more than 1e-6 relative, within 0.005: none.

## Coverage

| source | found / expected | missing or refused |
|---|---|---|
| layers1 (`e254-layers1`) | 12 / 12 | none |
| layers4 (`e254-layers4`) | 12 / 12 | none |
| dim64 (`e254-dim64`) | 12 / 12 | none |
| dim256 (`e254-dim256`) | 12 / 12 | none |
| masklow (`e254-masklow`) | 12 / 12 | none |
| maskhigh (`e254-maskhigh`) | 12 / 12 | none |
| ep300 (`e254-ep300`) | 12 / 12 | none |
| ep1200 (`e254-ep1200`) | 12 / 12 | none |
| B2 (`e236-b2-b2`) | 12 / 12 | none |
| B2, cluster (`e254-ref`) | 4 / 4 | none |

## 1. Median gap, and variants better / none / worse for A

| measure | A | B | variants | median gap | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|
| impute_score | layers1 | B2 | all (4) | +0.9% | 0 / 2 / 2 | 0 / 2 / 2 | 0 / 2 / 2 |
| impute_score | layers4 | B2 | all (4) | -0.7% | 1 / 3 / 0 | 1 / 3 / 0 | 1 / 3 / 0 |
| impute_score | dim64 | B2 | all (4) | +0.2% | 0 / 2 / 2 | 0 / 2 / 2 | 1 / 1 / 2 |
| impute_score | dim256 | B2 | all (4) | +0.1% | 0 / 4 / 0 | 0 / 4 / 0 | 0 / 4 / 0 |
| impute_score | masklow | B2 | all (4) | +0.8% | 0 / 3 / 1 | 0 / 3 / 1 | 0 / 3 / 1 |
| impute_score | maskhigh | B2 | all (4) | -0.4% | 0 / 4 / 0 | 0 / 4 / 0 | 0 / 4 / 0 |
| impute_score | ep300 | B2 | all (4) | +1.1% | 0 / 2 / 2 | 0 / 2 / 2 | 0 / 1 / 3 |
| impute_score | ep1200 | B2 | all (4) | -0.6% | 0 / 4 / 0 | 0 / 4 / 0 | 1 / 3 / 0 |
| dist_score | layers1 | B2 | all (4) | +12.1% | 0 / 2 / 2 | 0 / 2 / 2 | 0 / 2 / 2 |
| dist_score | layers4 | B2 | all (4) | -7.7% | 2 / 2 / 0 | 2 / 2 / 0 | 2 / 2 / 0 |
| dist_score | dim64 | B2 | all (4) | +5.0% | 0 / 2 / 2 | 0 / 2 / 2 | 0 / 2 / 2 |
| dist_score | dim256 | B2 | all (4) | -1.7% | 0 / 4 / 0 | 0 / 4 / 0 | 1 / 3 / 0 |
| dist_score | masklow | B2 | all (4) | -2.2% | 0 / 4 / 0 | 0 / 4 / 0 | 1 / 3 / 0 |
| dist_score | maskhigh | B2 | all (4) | +0.7% | 0 / 4 / 0 | 0 / 4 / 0 | 0 / 4 / 0 |
| dist_score | ep300 | B2 | all (4) | +4.1% | 0 / 3 / 1 | 0 / 3 / 1 | 0 / 1 / 3 |
| dist_score | ep1200 | B2 | all (4) | -1.0% | 0 / 4 / 0 | 0 / 4 / 0 | 0 / 4 / 0 |
| sw_score | layers1 | B2 | all (4) | +15.0% | 0 / 2 / 2 | 0 / 2 / 2 | 0 / 1 / 3 |
| sw_score | layers4 | B2 | all (4) | -10.2% | 2 / 2 / 0 | 2 / 2 / 0 | 4 / 0 / 0 |
| sw_score | dim64 | B2 | all (4) | +4.6% | 0 / 2 / 2 | 0 / 2 / 2 | 0 / 2 / 2 |
| sw_score | dim256 | B2 | all (4) | -2.6% | 1 / 3 / 0 | 0 / 4 / 0 | 2 / 1 / 1 |
| sw_score | masklow | B2 | all (4) | -2.0% | 0 / 4 / 0 | 0 / 4 / 0 | 1 / 3 / 0 |
| sw_score | maskhigh | B2 | all (4) | +0.5% | 0 / 4 / 0 | 0 / 4 / 0 | 0 / 4 / 0 |
| sw_score | ep300 | B2 | all (4) | +2.3% | 0 / 3 / 1 | 0 / 3 / 1 | 1 / 1 / 2 |
| sw_score | ep1200 | B2 | all (4) | -0.6% | 0 / 4 / 0 | 0 / 4 / 0 | 0 / 4 / 0 |

## 2. Per variant

| measure | A | B | variant | A mean | B mean | gap | A − B [NB 1/4] | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|---|---|
| impute_score | layers1 | B2 | pendigits_60nan | 0.5898 | 0.5703 | +3.4% | +0.0195 [+0.0102, +0.0288] | worse | worse | worse |
| impute_score | layers1 | B2 | letter_60nan | 0.7231 | 0.7107 | +1.7% | +0.0124 [+0.0072, +0.0175] | worse | worse | worse |
| impute_score | layers1 | B2 | vehicle_60nan | 0.6793 | 0.6867 | -1.1% | -0.0073 [-0.0259, +0.0113] | none | none | none |
| impute_score | layers1 | B2 | biodeg_60nan | 0.7838 | 0.7832 | +0.1% | +0.0006 [-0.0361, +0.0373] | none | none | none |
| impute_score | layers4 | B2 | pendigits_60nan | 0.5643 | 0.5703 | -1.0% | -0.0059 [-0.0114, -0.0005] | better | better | better |
| impute_score | layers4 | B2 | letter_60nan | 0.7083 | 0.7107 | -0.3% | -0.0025 [-0.0087, +0.0038] | none | none | none |
| impute_score | layers4 | B2 | vehicle_60nan | 0.6874 | 0.6867 | +0.1% | +0.0008 [-0.0145, +0.0160] | none | none | none |
| impute_score | layers4 | B2 | biodeg_60nan | 0.7676 | 0.7832 | -2.0% | -0.0155 [-0.0543, +0.0232] | none | none | none |
| impute_score | dim64 | B2 | pendigits_60nan | 0.5839 | 0.5703 | +2.4% | +0.0137 [+0.0044, +0.0229] | worse | worse | worse |
| impute_score | dim64 | B2 | letter_60nan | 0.7166 | 0.7107 | +0.8% | +0.0058 [+0.0015, +0.0102] | worse | worse | worse |
| impute_score | dim64 | B2 | vehicle_60nan | 0.6844 | 0.6867 | -0.3% | -0.0023 [-0.0194, +0.0148] | none | none | none |
| impute_score | dim64 | B2 | biodeg_60nan | 0.7676 | 0.7832 | -2.0% | -0.0156 [-0.0478, +0.0166] | none | none | better |
| impute_score | dim256 | B2 | pendigits_60nan | 0.5680 | 0.5703 | -0.4% | -0.0023 [-0.0112, +0.0067] | none | none | none |
| impute_score | dim256 | B2 | letter_60nan | 0.7131 | 0.7107 | +0.3% | +0.0024 [-0.0061, +0.0108] | none | none | none |
| impute_score | dim256 | B2 | vehicle_60nan | 0.6878 | 0.6867 | +0.2% | +0.0011 [-0.0117, +0.0139] | none | none | none |
| impute_score | dim256 | B2 | biodeg_60nan | 0.7828 | 0.7832 | -0.0% | -0.0004 [-0.0342, +0.0335] | none | none | none |
| impute_score | masklow | B2 | pendigits_60nan | 0.5719 | 0.5703 | +0.3% | +0.0016 [-0.0047, +0.0079] | none | none | none |
| impute_score | masklow | B2 | letter_60nan | 0.7158 | 0.7107 | +0.7% | +0.0050 [+0.0010, +0.0091] | worse | worse | worse |
| impute_score | masklow | B2 | vehicle_60nan | 0.6929 | 0.6867 | +0.9% | +0.0063 [-0.0078, +0.0204] | none | none | none |
| impute_score | masklow | B2 | biodeg_60nan | 0.7939 | 0.7832 | +1.4% | +0.0107 [-0.0333, +0.0548] | none | none | none |
| impute_score | maskhigh | B2 | pendigits_60nan | 0.5736 | 0.5703 | +0.6% | +0.0033 [-0.0045, +0.0112] | none | none | none |
| impute_score | maskhigh | B2 | letter_60nan | 0.7101 | 0.7107 | -0.1% | -0.0007 [-0.0068, +0.0055] | none | none | none |
| impute_score | maskhigh | B2 | vehicle_60nan | 0.6825 | 0.6867 | -0.6% | -0.0042 [-0.0138, +0.0054] | none | none | none |
| impute_score | maskhigh | B2 | biodeg_60nan | 0.7757 | 0.7832 | -1.0% | -0.0075 [-0.0310, +0.0161] | none | none | none |
| impute_score | ep300 | B2 | pendigits_60nan | 0.5874 | 0.5703 | +3.0% | +0.0172 [+0.0115, +0.0229] | worse | worse | worse |
| impute_score | ep300 | B2 | letter_60nan | 0.7169 | 0.7107 | +0.9% | +0.0062 [+0.0016, +0.0107] | worse | worse | worse |
| impute_score | ep300 | B2 | vehicle_60nan | 0.6861 | 0.6867 | -0.1% | -0.0005 [-0.0150, +0.0139] | none | none | none |
| impute_score | ep300 | B2 | biodeg_60nan | 0.7940 | 0.7832 | +1.4% | +0.0109 [-0.0104, +0.0322] | none | none | worse |
| impute_score | ep1200 | B2 | pendigits_60nan | 0.5649 | 0.5703 | -0.9% | -0.0053 [-0.0118, +0.0011] | none | none | better |
| impute_score | ep1200 | B2 | letter_60nan | 0.7084 | 0.7107 | -0.3% | -0.0024 [-0.0083, +0.0035] | none | none | none |
| impute_score | ep1200 | B2 | vehicle_60nan | 0.6844 | 0.6867 | -0.3% | -0.0023 [-0.0300, +0.0255] | none | none | none |
| impute_score | ep1200 | B2 | biodeg_60nan | 0.7715 | 0.7832 | -1.5% | -0.0116 [-0.0381, +0.0149] | none | none | none |
| dist_score | layers1 | B2 | pendigits_60nan | 0.2257 | 0.1685 | +34.0% | +0.0572 [+0.0503, +0.0642] | worse | worse | worse |
| dist_score | layers1 | B2 | letter_60nan | 0.3756 | 0.3091 | +21.5% | +0.0665 [+0.0530, +0.0800] | worse | worse | worse |
| dist_score | layers1 | B2 | vehicle_60nan | 0.2544 | 0.2478 | +2.7% | +0.0066 [-0.0246, +0.0378] | none | none | none |
| dist_score | layers1 | B2 | biodeg_60nan | 0.3702 | 0.3624 | +2.2% | +0.0078 [-0.0312, +0.0468] | none | none | none |
| dist_score | layers4 | B2 | pendigits_60nan | 0.1404 | 0.1685 | -16.7% | -0.0281 [-0.0339, -0.0224] | better | better | better |
| dist_score | layers4 | B2 | letter_60nan | 0.2763 | 0.3091 | -10.6% | -0.0328 [-0.0559, -0.0097] | better | better | better |
| dist_score | layers4 | B2 | vehicle_60nan | 0.2380 | 0.2478 | -4.0% | -0.0098 [-0.0452, +0.0256] | none | none | none |
| dist_score | layers4 | B2 | biodeg_60nan | 0.3454 | 0.3624 | -4.7% | -0.0170 [-0.0585, +0.0245] | none | none | none |
| dist_score | dim64 | B2 | pendigits_60nan | 0.1914 | 0.1685 | +13.6% | +0.0229 [+0.0113, +0.0346] | worse | worse | worse |
| dist_score | dim64 | B2 | letter_60nan | 0.3366 | 0.3091 | +8.9% | +0.0275 [+0.0116, +0.0433] | worse | worse | worse |
| dist_score | dim64 | B2 | vehicle_60nan | 0.2508 | 0.2478 | +1.2% | +0.0030 [-0.0210, +0.0270] | none | none | none |
| dist_score | dim64 | B2 | biodeg_60nan | 0.3536 | 0.3624 | -2.4% | -0.0089 [-0.0464, +0.0287] | none | none | none |
| dist_score | dim256 | B2 | pendigits_60nan | 0.1598 | 0.1685 | -5.2% | -0.0087 [-0.0228, +0.0054] | none | none | better |
| dist_score | dim256 | B2 | letter_60nan | 0.3020 | 0.3091 | -2.3% | -0.0071 [-0.0290, +0.0148] | none | none | none |
| dist_score | dim256 | B2 | vehicle_60nan | 0.2451 | 0.2478 | -1.1% | -0.0027 [-0.0341, +0.0287] | none | none | none |
| dist_score | dim256 | B2 | biodeg_60nan | 0.3708 | 0.3624 | +2.3% | +0.0084 [-0.0298, +0.0466] | none | none | none |
| dist_score | masklow | B2 | pendigits_60nan | 0.1622 | 0.1685 | -3.8% | -0.0064 [-0.0151, +0.0024] | none | none | better |
| dist_score | masklow | B2 | letter_60nan | 0.3068 | 0.3091 | -0.8% | -0.0023 [-0.0232, +0.0186] | none | none | none |
| dist_score | masklow | B2 | vehicle_60nan | 0.2392 | 0.2478 | -3.5% | -0.0086 [-0.0405, +0.0232] | none | none | none |
| dist_score | masklow | B2 | biodeg_60nan | 0.3589 | 0.3624 | -1.0% | -0.0036 [-0.0548, +0.0476] | none | none | none |
| dist_score | maskhigh | B2 | pendigits_60nan | 0.1737 | 0.1685 | +3.1% | +0.0052 [-0.0049, +0.0153] | none | none | none |
| dist_score | maskhigh | B2 | letter_60nan | 0.3107 | 0.3091 | +0.5% | +0.0016 [-0.0143, +0.0175] | none | none | none |
| dist_score | maskhigh | B2 | vehicle_60nan | 0.2489 | 0.2478 | +0.4% | +0.0011 [-0.0218, +0.0239] | none | none | none |
| dist_score | maskhigh | B2 | biodeg_60nan | 0.3658 | 0.3624 | +0.9% | +0.0034 [-0.0335, +0.0403] | none | none | none |
| dist_score | ep300 | B2 | pendigits_60nan | 0.1882 | 0.1685 | +11.7% | +0.0197 [+0.0151, +0.0243] | worse | worse | worse |
| dist_score | ep300 | B2 | letter_60nan | 0.3198 | 0.3091 | +3.5% | +0.0107 [-0.0053, +0.0267] | none | none | worse |
| dist_score | ep300 | B2 | vehicle_60nan | 0.2596 | 0.2478 | +4.8% | +0.0118 [-0.0116, +0.0352] | none | none | worse |
| dist_score | ep300 | B2 | biodeg_60nan | 0.3748 | 0.3624 | +3.4% | +0.0123 [-0.0166, +0.0413] | none | none | none |
| dist_score | ep1200 | B2 | pendigits_60nan | 0.1690 | 0.1685 | +0.3% | +0.0005 [-0.0090, +0.0100] | none | none | none |
| dist_score | ep1200 | B2 | letter_60nan | 0.3052 | 0.3091 | -1.3% | -0.0040 [-0.0241, +0.0162] | none | none | none |
| dist_score | ep1200 | B2 | vehicle_60nan | 0.2461 | 0.2478 | -0.7% | -0.0017 [-0.0352, +0.0317] | none | none | none |
| dist_score | ep1200 | B2 | biodeg_60nan | 0.3558 | 0.3624 | -1.8% | -0.0066 [-0.0419, +0.0286] | none | none | none |
| sw_score | layers1 | B2 | pendigits_60nan | 0.3132 | 0.2198 | +42.5% | +0.0934 [+0.0834, +0.1035] | worse | worse | worse |
| sw_score | layers1 | B2 | letter_60nan | 0.5088 | 0.4117 | +23.6% | +0.0971 [+0.0771, +0.1172] | worse | worse | worse |
| sw_score | layers1 | B2 | vehicle_60nan | 0.4071 | 0.4004 | +1.7% | +0.0067 [-0.0219, +0.0353] | none | none | none |
| sw_score | layers1 | B2 | biodeg_60nan | 0.5393 | 0.5065 | +6.5% | +0.0327 [-0.0018, +0.0672] | none | none | worse |
| sw_score | layers4 | B2 | pendigits_60nan | 0.1713 | 0.2198 | -22.1% | -0.0485 [-0.0603, -0.0367] | better | better | better |
| sw_score | layers4 | B2 | letter_60nan | 0.3527 | 0.4117 | -14.3% | -0.0589 [-0.0945, -0.0234] | better | better | better |
| sw_score | layers4 | B2 | vehicle_60nan | 0.3831 | 0.4004 | -4.3% | -0.0173 [-0.0528, +0.0183] | none | none | better |
| sw_score | layers4 | B2 | biodeg_60nan | 0.4756 | 0.5065 | -6.1% | -0.0309 [-0.0741, +0.0122] | none | none | better |
| sw_score | dim64 | B2 | pendigits_60nan | 0.2505 | 0.2198 | +14.0% | +0.0307 [+0.0173, +0.0441] | worse | worse | worse |
| sw_score | dim64 | B2 | letter_60nan | 0.4508 | 0.4117 | +9.5% | +0.0391 [+0.0178, +0.0604] | worse | worse | worse |
| sw_score | dim64 | B2 | vehicle_60nan | 0.3989 | 0.4004 | -0.4% | -0.0015 [-0.0234, +0.0204] | none | none | none |
| sw_score | dim64 | B2 | biodeg_60nan | 0.4911 | 0.5065 | -3.0% | -0.0154 [-0.0496, +0.0187] | none | none | none |
| sw_score | dim256 | B2 | pendigits_60nan | 0.2007 | 0.2198 | -8.7% | -0.0190 [-0.0371, -0.0010] | better | none | better |
| sw_score | dim256 | B2 | letter_60nan | 0.3939 | 0.4117 | -4.3% | -0.0178 [-0.0522, +0.0166] | none | none | better |
| sw_score | dim256 | B2 | vehicle_60nan | 0.3972 | 0.4004 | -0.8% | -0.0032 [-0.0332, +0.0268] | none | none | none |
| sw_score | dim256 | B2 | biodeg_60nan | 0.5274 | 0.5065 | +4.1% | +0.0209 [-0.0182, +0.0600] | none | none | worse |
| sw_score | masklow | B2 | pendigits_60nan | 0.2114 | 0.2198 | -3.8% | -0.0084 [-0.0197, +0.0028] | none | none | better |
| sw_score | masklow | B2 | letter_60nan | 0.4036 | 0.4117 | -2.0% | -0.0080 [-0.0383, +0.0223] | none | none | none |
| sw_score | masklow | B2 | vehicle_60nan | 0.3920 | 0.4004 | -2.1% | -0.0084 [-0.0471, +0.0304] | none | none | none |
| sw_score | masklow | B2 | biodeg_60nan | 0.4965 | 0.5065 | -2.0% | -0.0101 [-0.0411, +0.0210] | none | none | none |
| sw_score | maskhigh | B2 | pendigits_60nan | 0.2233 | 0.2198 | +1.6% | +0.0036 [-0.0095, +0.0167] | none | none | none |
| sw_score | maskhigh | B2 | letter_60nan | 0.4143 | 0.4117 | +0.6% | +0.0027 [-0.0203, +0.0256] | none | none | none |
| sw_score | maskhigh | B2 | vehicle_60nan | 0.4020 | 0.4004 | +0.4% | +0.0016 [-0.0211, +0.0244] | none | none | none |
| sw_score | maskhigh | B2 | biodeg_60nan | 0.5064 | 0.5065 | -0.0% | -0.0001 [-0.0332, +0.0330] | none | none | none |
| sw_score | ep300 | B2 | pendigits_60nan | 0.2398 | 0.2198 | +9.1% | +0.0200 [+0.0137, +0.0262] | worse | worse | worse |
| sw_score | ep300 | B2 | letter_60nan | 0.4274 | 0.4117 | +3.8% | +0.0157 [-0.0083, +0.0397] | none | none | worse |
| sw_score | ep300 | B2 | vehicle_60nan | 0.4032 | 0.4004 | +0.7% | +0.0028 [-0.0205, +0.0260] | none | none | none |
| sw_score | ep300 | B2 | biodeg_60nan | 0.4924 | 0.5065 | -2.8% | -0.0142 [-0.0394, +0.0111] | none | none | better |
| sw_score | ep1200 | B2 | pendigits_60nan | 0.2223 | 0.2198 | +1.1% | +0.0025 [-0.0120, +0.0170] | none | none | none |
| sw_score | ep1200 | B2 | letter_60nan | 0.4050 | 0.4117 | -1.6% | -0.0066 [-0.0377, +0.0245] | none | none | none |
| sw_score | ep1200 | B2 | vehicle_60nan | 0.3942 | 0.4004 | -1.5% | -0.0062 [-0.0428, +0.0304] | none | none | none |
| sw_score | ep1200 | B2 | biodeg_60nan | 0.5086 | 0.5065 | +0.4% | +0.0021 [-0.0357, +0.0400] | none | none | none |

## 3. Training seconds, indicative

The median over the five folds of the decoder's training loop (B2 has no pre-training), seed 7001 on both sides, and its ratio to B2's own run on the cluster (`e254-ref`). From the logs' progress bars, in whole seconds: the runs' `total_seconds` also holds the baselines' fits, which only the first run on a fold pays. `e236-b2-b2` ran on another machine and is not here. Jobs share a GPU.

| arm | pendigits_60nan | letter_60nan | vehicle_60nan | biodeg_60nan | median ratio |
|---|---|---|---|---|---|
| layers1 | 201 (×0.98) | 460 (×1.31) | 9 (×0.64) | 13 (×0.76) | ×0.87 |
| layers4 | 231 (×1.13) | 479 (×1.37) | 14 (×1.00) | 23 (×1.35) | ×1.24 |
| dim64 | 200 (×0.98) | 435 (×1.24) | 10 (×0.71) | 18 (×1.06) | ×1.02 |
| dim256 | 232 (×1.13) | 436 (×1.25) | 14 (×1.00) | 17 (×1.00) | ×1.07 |
| masklow | 155 (×0.76) | 366 (×1.05) | 10 (×0.71) | 15 (×0.88) | ×0.82 |
| maskhigh | 126 (×0.61) | 363 (×1.04) | 13 (×0.93) | 16 (×0.94) | ×0.93 |
| ep300 | 79 (×0.39) | 140 (×0.40) | 4 (×0.29) | 8 (×0.47) | ×0.39 |
| ep1200 | 300 (×1.46) | 561 (×1.60) | 18 (×1.29) | 24 (×1.41) | ×1.44 |
| B2, cluster | 205 (×1.00) | 350 (×1.00) | 14 (×1.00) | 17 (×1.00) | ×1.00 |
