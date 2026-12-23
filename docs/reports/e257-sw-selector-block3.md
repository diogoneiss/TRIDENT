# E257: B2's epoch kept by sw_score on Block 3 (X35) (ticket 127)

Read 2026-12-23 16:07 GMT-3 from commit `6a8f7f9c08dc8fc6129e6313ed9c524ecb33cc59`, command `scripts/explore/e254_read.py e257 read`, 7 processes.

Descriptive, **no call**. A is B2 with the epoch kept by `sw_score` on masked observed cells, B is B2 with the epoch of the lowest loss (`e237-b3-b2`). E248 carries X35's call, on Block 1.

Gap = (A − B) / B of the paired means, negative when A is ahead; every measure is lower-is-better. NB: Nadeau–Bengio 95% interval over the 15 (seed, fold) pairs at that test/train ratio; old t: the plain t interval with every seed agreeing.

Fills used whose rescored `impute_score` is off the record by more than 1e-6 relative, within 0.005: none.

## Coverage

| source | found / expected | missing or refused |
|---|---|---|
| epoch by sw_score (`e257-sw`) | 24 / 24 | none |
| B2 (`e237-b3-b2`) | 24 / 24 | none |

## 1. Median gap, and variants better / none / worse for A

| measure | A | B | variants | median gap | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|
| sw_score | epoch by sw_score | B2 | all (8) | -1.6% | 1 / 7 / 0 | 1 / 7 / 0 | 3 / 5 / 0 |
| sw_score | epoch by sw_score | B2 | MAR (4) | -1.6% | 0 / 4 / 0 | 0 / 4 / 0 | 1 / 3 / 0 |
| sw_score | epoch by sw_score | B2 | MNAR (4) | -2.6% | 1 / 3 / 0 | 1 / 3 / 0 | 2 / 2 / 0 |
| dist_score | epoch by sw_score | B2 | all (8) | -2.3% | 1 / 7 / 0 | 1 / 7 / 0 | 4 / 4 / 0 |
| dist_score | epoch by sw_score | B2 | MAR (4) | -2.6% | 0 / 4 / 0 | 0 / 4 / 0 | 2 / 2 / 0 |
| dist_score | epoch by sw_score | B2 | MNAR (4) | -2.3% | 1 / 3 / 0 | 1 / 3 / 0 | 2 / 2 / 0 |
| impute_score | epoch by sw_score | B2 | all (8) | +0.1% | 0 / 7 / 1 | 0 / 7 / 1 | 1 / 6 / 1 |
| impute_score | epoch by sw_score | B2 | MAR (4) | +0.2% | 0 / 3 / 1 | 0 / 3 / 1 | 1 / 2 / 1 |
| impute_score | epoch by sw_score | B2 | MNAR (4) | +0.1% | 0 / 4 / 0 | 0 / 4 / 0 | 0 / 4 / 0 |

## 2. Per variant

| measure | A | B | variant | A mean | B mean | gap | A − B [NB 1/4] | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|---|---|
| sw_score | epoch by sw_score | B2 | pendigits_marf_60nan | 0.1221 | 0.1200 | +1.8% | +0.0021 [-0.0088, +0.0131] | none | none | none |
| sw_score | epoch by sw_score | B2 | letter_marf_60nan | 0.1914 | 0.1929 | -0.8% | -0.0015 [-0.0157, +0.0127] | none | none | none |
| sw_score | epoch by sw_score | B2 | vehicle_marf_60nan | 0.2668 | 0.2795 | -4.6% | -0.0127 [-0.0381, +0.0127] | none | none | better |
| sw_score | epoch by sw_score | B2 | biodeg_marf_60nan | 0.4614 | 0.4732 | -2.5% | -0.0118 [-0.0467, +0.0230] | none | none | none |
| sw_score | epoch by sw_score | B2 | pendigits_probit_60nan | 0.2309 | 0.2430 | -5.0% | -0.0121 [-0.0250, +0.0008] | none | none | better |
| sw_score | epoch by sw_score | B2 | letter_probit_60nan | 0.4467 | 0.4679 | -4.5% | -0.0211 [-0.0388, -0.0035] | better | better | better |
| sw_score | epoch by sw_score | B2 | vehicle_probit_60nan | 0.4033 | 0.4059 | -0.7% | -0.0026 [-0.0256, +0.0203] | none | none | none |
| sw_score | epoch by sw_score | B2 | biodeg_probit_60nan | 0.7233 | 0.7127 | +1.5% | +0.0106 [-0.0205, +0.0416] | none | none | none |
| dist_score | epoch by sw_score | B2 | pendigits_marf_60nan | 0.1059 | 0.1049 | +0.9% | +0.0009 [-0.0092, +0.0111] | none | none | none |
| dist_score | epoch by sw_score | B2 | letter_marf_60nan | 0.2008 | 0.2005 | +0.2% | +0.0004 [-0.0091, +0.0098] | none | none | none |
| dist_score | epoch by sw_score | B2 | vehicle_marf_60nan | 0.1916 | 0.2095 | -8.5% | -0.0179 [-0.0376, +0.0019] | none | none | better |
| dist_score | epoch by sw_score | B2 | biodeg_marf_60nan | 0.3049 | 0.3220 | -5.3% | -0.0171 [-0.0421, +0.0080] | none | none | better |
| dist_score | epoch by sw_score | B2 | pendigits_probit_60nan | 0.2034 | 0.2105 | -3.4% | -0.0071 [-0.0166, +0.0023] | none | none | better |
| dist_score | epoch by sw_score | B2 | letter_probit_60nan | 0.3597 | 0.3732 | -3.6% | -0.0136 [-0.0256, -0.0016] | better | better | better |
| dist_score | epoch by sw_score | B2 | vehicle_probit_60nan | 0.2677 | 0.2709 | -1.2% | -0.0032 [-0.0214, +0.0151] | none | none | none |
| dist_score | epoch by sw_score | B2 | biodeg_probit_60nan | 0.5219 | 0.5248 | -0.6% | -0.0029 [-0.0323, +0.0264] | none | none | none |
| impute_score | epoch by sw_score | B2 | pendigits_marf_60nan | 0.3887 | 0.3851 | +0.9% | +0.0037 [-0.0044, +0.0117] | none | none | none |
| impute_score | epoch by sw_score | B2 | letter_marf_60nan | 0.5259 | 0.5157 | +2.0% | +0.0102 [+0.0007, +0.0196] | worse | worse | worse |
| impute_score | epoch by sw_score | B2 | vehicle_marf_60nan | 0.4936 | 0.4966 | -0.6% | -0.0030 [-0.0198, +0.0139] | none | none | none |
| impute_score | epoch by sw_score | B2 | biodeg_marf_60nan | 0.6773 | 0.6861 | -1.3% | -0.0088 [-0.0230, +0.0054] | none | none | better |
| impute_score | epoch by sw_score | B2 | pendigits_probit_60nan | 0.5231 | 0.5228 | +0.1% | +0.0003 [-0.0070, +0.0076] | none | none | none |
| impute_score | epoch by sw_score | B2 | letter_probit_60nan | 0.6911 | 0.6927 | -0.2% | -0.0017 [-0.0086, +0.0053] | none | none | none |
| impute_score | epoch by sw_score | B2 | vehicle_probit_60nan | 0.6383 | 0.6364 | +0.3% | +0.0019 [-0.0072, +0.0110] | none | none | none |
| impute_score | epoch by sw_score | B2 | biodeg_probit_60nan | 0.9125 | 0.9113 | +0.1% | +0.0012 [-0.0041, +0.0065] | none | none | none |
