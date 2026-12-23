# E256: not-MIWAE on seven more MNAR variants (ticket 127)

Read 2026-12-23 08:22 GMT-3 from commit `e5485ea6f474d861ad345c8ace71715dde0173a6`, command `scripts/explore/e254_read.py e256 read`, 7 processes.

Descriptive, **no call**. A is B2 (E250's and E251's runs), B is not-MIWAE's mean fill, as in E238.

Gap = (A − B) / B of the paired means, negative when A is ahead; every measure is lower-is-better. NB: Nadeau–Bengio 95% interval over the 15 (seed, fold) pairs at that test/train ratio; old t: the plain t interval with every seed agreeing.

Fills used whose rescored `impute_score` is off the record by more than 1e-6 relative, within 0.005: none.

## Coverage

| source | found / expected | missing or refused |
|---|---|---|
| B2 (`e250-b2`) | 12 / 12 | none |
| B2 (`e251-b2`) | 9 / 9 | none |
| B2 (`e237-b3-b2`) | 3 / 3 | none |
| not-MIWAE | 24 / 24 | none |

## 1. Median gap, and variants better / none / worse for A

| measure | A | B | variants | median gap | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|
| impute_score | B2 | not-MIWAE | all (7) | -7.6% | 7 / 0 / 0 | 7 / 0 / 0 | 7 / 0 / 0 |
| impute_score | B2 | not-MIWAE | 80nan (4) | -12.8% | 4 / 0 / 0 | 4 / 0 / 0 | 4 / 0 / 0 |
| impute_score | B2 | not-MIWAE | biodeg's slopes (3) | -7.6% | 3 / 0 / 0 | 3 / 0 / 0 | 3 / 0 / 0 |
| MAE (z) | B2 | not-MIWAE | all (7) | -11.1% | 5 / 2 / 0 | 5 / 2 / 0 | 6 / 1 / 0 |
| MAE (z) | B2 | not-MIWAE | 80nan (4) | -6.3% | 2 / 2 / 0 | 2 / 2 / 0 | 3 / 1 / 0 |
| MAE (z) | B2 | not-MIWAE | biodeg's slopes (3) | -13.6% | 3 / 0 / 0 | 3 / 0 / 0 | 3 / 0 / 0 |
| dist_score | B2 | not-MIWAE | all (7) | -16.6% | 6 / 1 / 0 | 5 / 2 / 0 | 7 / 0 / 0 |
| dist_score | B2 | not-MIWAE | 80nan (4) | -16.0% | 3 / 1 / 0 | 2 / 2 / 0 | 4 / 0 / 0 |
| dist_score | B2 | not-MIWAE | biodeg's slopes (3) | -23.8% | 3 / 0 / 0 | 3 / 0 / 0 | 3 / 0 / 0 |

## 2. Per variant

| measure | A | B | variant | A mean | B mean | gap | A − B [NB 1/4] | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|---|---|
| impute_score | B2 | not-MIWAE | pendigits_probit_80nan | 0.7448 | 0.9389 | -20.7% | -0.1940 [-0.2176, -0.1705] | better | better | better |
| impute_score | B2 | not-MIWAE | letter_probit_80nan | 0.8538 | 0.9083 | -6.0% | -0.0545 [-0.0821, -0.0268] | better | better | better |
| impute_score | B2 | not-MIWAE | vehicle_probit_80nan | 0.7942 | 0.9870 | -19.5% | -0.1928 [-0.3323, -0.0532] | better | better | better |
| impute_score | B2 | not-MIWAE | biodeg_probit_80nan | 0.9749 | 1.0190 | -4.3% | -0.0441 [-0.0630, -0.0252] | better | better | better |
| impute_score | B2 | not-MIWAE | biodeg_probit0p25_60nan | 0.8973 | 0.9774 | -8.2% | -0.0801 [-0.1174, -0.0428] | better | better | better |
| impute_score | B2 | not-MIWAE | biodeg_probit1p0_60nan | 0.9244 | 1.0003 | -7.6% | -0.0759 [-0.1030, -0.0488] | better | better | better |
| impute_score | B2 | not-MIWAE | biodeg_probit2p0_60nan | 0.9427 | 1.0078 | -6.5% | -0.0651 [-0.0849, -0.0454] | better | better | better |
| MAE (z) | B2 | not-MIWAE | pendigits_probit_80nan | 0.7874 | 1.0082 | -21.9% | -0.2208 [-0.2565, -0.1851] | better | better | better |
| MAE (z) | B2 | not-MIWAE | letter_probit_80nan | 0.8425 | 0.9022 | -6.6% | -0.0597 [-0.0894, -0.0301] | better | better | better |
| MAE (z) | B2 | not-MIWAE | vehicle_probit_80nan | 0.8206 | 0.8726 | -6.0% | -0.0520 [-0.1741, +0.0701] | none | none | none |
| MAE (z) | B2 | not-MIWAE | biodeg_probit_80nan | 0.8287 | 0.8690 | -4.6% | -0.0404 [-0.1244, +0.0437] | none | none | better |
| MAE (z) | B2 | not-MIWAE | biodeg_probit0p25_60nan | 0.5098 | 0.5736 | -11.1% | -0.0638 [-0.1239, -0.0037] | better | better | better |
| MAE (z) | B2 | not-MIWAE | biodeg_probit1p0_60nan | 0.7912 | 0.9476 | -16.5% | -0.1564 [-0.2234, -0.0894] | better | better | better |
| MAE (z) | B2 | not-MIWAE | biodeg_probit2p0_60nan | 1.6506 | 1.9094 | -13.6% | -0.2588 [-0.3723, -0.1453] | better | better | better |
| dist_score | B2 | not-MIWAE | pendigits_probit_80nan | 0.5094 | 0.7457 | -31.7% | -0.2364 [-0.2783, -0.1945] | better | better | better |
| dist_score | B2 | not-MIWAE | letter_probit_80nan | 0.6192 | 0.7317 | -15.4% | -0.1125 [-0.1603, -0.0646] | better | better | better |
| dist_score | B2 | not-MIWAE | vehicle_probit_80nan | 0.5001 | 0.5824 | -14.1% | -0.0824 [-0.1938, +0.0290] | none | none | better |
| dist_score | B2 | not-MIWAE | biodeg_probit_80nan | 0.7087 | 0.8500 | -16.6% | -0.1413 [-0.2803, -0.0024] | better | none | better |
| dist_score | B2 | not-MIWAE | biodeg_probit0p25_60nan | 0.4668 | 0.6728 | -30.6% | -0.2060 [-0.2551, -0.1568] | better | better | better |
| dist_score | B2 | not-MIWAE | biodeg_probit1p0_60nan | 0.6162 | 0.8087 | -23.8% | -0.1926 [-0.2547, -0.1304] | better | better | better |
| dist_score | B2 | not-MIWAE | biodeg_probit2p0_60nan | 0.7802 | 0.9087 | -14.1% | -0.1285 [-0.1821, -0.0749] | better | better | better |

## 3. Beside: the signed bias along the slope of `biodeg_60nan`

Fill minus truth, averaged within a column and then over columns, in the standard deviations of the complete table's training rows (E244's unit); negative is below the truth. Mean over the 15 folds [NB 1/4]. It is the bias on the MNAR variant itself: not-MIWAE has no run on the MCAR partner, so E244's shift cannot be formed. Slope 0.5 is E237's and E238's `biodeg_probit_60nan`.

| slope | B2 | not-MIWAE |
|---|---|---|
| 0.25 | -0.1793 [-0.2088, -0.1498] | -0.2861 [-0.3239, -0.2483] |
| 0.5 | -0.2539 [-0.2829, -0.2248] | -0.3686 [-0.4048, -0.3324] |
| 1 | -0.3728 [-0.4051, -0.3406] | -0.5008 [-0.5442, -0.4574] |
| 2 | -0.5648 [-0.6009, -0.5287] | -0.6567 [-0.7382, -0.5752] |
