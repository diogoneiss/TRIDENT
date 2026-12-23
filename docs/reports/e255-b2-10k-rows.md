# E255: B2 trained on 10,000 rows of mimic-wide (B-22) (ticket 127)

Read 2026-12-23 17:50 GMT-3 from commit `8c9fa5c3501e530307f4d221a863dab178cd135e`, command `scripts/explore/e254_read.py e255 read`, 7 processes.

Descriptive, **no call**. A is B2 with `TRAIN_ROWS=10000`. The epochs stay at 750, so the capped run also takes about a fifth of the optimiser steps: rows and steps change together. The sample is the repository's fixed one (`training_rows`), not the rows TabPFN draws, and the fold's scaler still sees every training row. PM: TabPFN v2 with 20% of its context hidden. `natural` is read on its masked cells, `tmatch` on its induced ones.

Gap = (A − B) / B of the paired means, negative when A is ahead; every measure is lower-is-better. NB: Nadeau–Bengio 95% interval over the 15 (seed, fold) pairs at that test/train ratio; old t: the plain t interval with every seed agreeing.

Fills used whose rescored `impute_score` is off the record by more than 1e-6 relative, within 0.005: none.

## Coverage

| source | found / expected | missing or refused |
|---|---|---|
| B2, 10,000 rows (`e255-b2-10k`) | 6 / 6 | none |
| B2 (`e236-b4-b2`) | 6 / 6 | none |
| TabPFN v2 | 6 / 6 | none |
| TabPFN v2 PM | 6 / 6 | none |

## 1. Median gap, and variants better / none / worse for A

| measure | A | B | variants | median gap | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|
| impute_score | B2, 10,000 rows | B2 | both (2) | +2.7% | 0 / 0 / 2 | 0 / 0 / 2 | 0 / 0 / 2 |
| impute_score | B2, 10,000 rows | TabPFN v2 | both (2) | -6.7% | 2 / 0 / 0 | 2 / 0 / 0 | 2 / 0 / 0 |
| impute_score | B2, 10,000 rows | TabPFN v2 PM | both (2) | -0.4% | 1 / 0 / 1 | 1 / 0 / 1 | 1 / 0 / 1 |
| MAE (z) | B2, 10,000 rows | B2 | both (2) | +4.5% | 0 / 0 / 2 | 0 / 0 / 2 | 0 / 0 / 2 |
| MAE (z) | B2, 10,000 rows | TabPFN v2 | both (2) | -5.2% | 2 / 0 / 0 | 2 / 0 / 0 | 2 / 0 / 0 |
| MAE (z) | B2, 10,000 rows | TabPFN v2 PM | both (2) | +2.9% | 0 / 0 / 2 | 0 / 0 / 2 | 0 / 0 / 2 |
| dist_score | B2, 10,000 rows | B2 | both (2) | +6.5% | 0 / 0 / 2 | 0 / 0 / 2 | 0 / 0 / 2 |
| dist_score | B2, 10,000 rows | TabPFN v2 | both (2) | -10.2% | 1 / 1 / 0 | 1 / 1 / 0 | 2 / 0 / 0 |
| dist_score | B2, 10,000 rows | TabPFN v2 PM | both (2) | -7.0% | 1 / 1 / 0 | 1 / 1 / 0 | 2 / 0 / 0 |

## 2. Per variant

| measure | A | B | variant | A mean | B mean | gap | A − B [NB 1/4] | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|---|---|
| impute_score | B2, 10,000 rows | B2 | mimic-wide_natural | 0.6932 | 0.6671 | +3.9% | +0.0261 [+0.0233, +0.0289] | worse | worse | worse |
| impute_score | B2, 10,000 rows | B2 | mimic-wide-donor_tmatch_20nan | 0.9249 | 0.9112 | +1.5% | +0.0137 [+0.0101, +0.0173] | worse | worse | worse |
| impute_score | B2, 10,000 rows | TabPFN v2 | mimic-wide_natural | 0.6932 | 0.7639 | -9.3% | -0.0707 [-0.0767, -0.0647] | better | better | better |
| impute_score | B2, 10,000 rows | TabPFN v2 | mimic-wide-donor_tmatch_20nan | 0.9249 | 0.9652 | -4.2% | -0.0404 [-0.0453, -0.0354] | better | better | better |
| impute_score | B2, 10,000 rows | TabPFN v2 PM | mimic-wide_natural | 0.6932 | 0.6896 | +0.5% | +0.0036 [+0.0008, +0.0065] | worse | worse | worse |
| impute_score | B2, 10,000 rows | TabPFN v2 PM | mimic-wide-donor_tmatch_20nan | 0.9249 | 0.9371 | -1.3% | -0.0122 [-0.0161, -0.0084] | better | better | better |
| MAE (z) | B2, 10,000 rows | B2 | mimic-wide_natural | 0.4389 | 0.4098 | +7.1% | +0.0290 [+0.0256, +0.0325] | worse | worse | worse |
| MAE (z) | B2, 10,000 rows | B2 | mimic-wide-donor_tmatch_20nan | 0.6511 | 0.6386 | +2.0% | +0.0125 [+0.0042, +0.0209] | worse | worse | worse |
| MAE (z) | B2, 10,000 rows | TabPFN v2 | mimic-wide_natural | 0.4389 | 0.4770 | -8.0% | -0.0382 [-0.0427, -0.0336] | better | better | better |
| MAE (z) | B2, 10,000 rows | TabPFN v2 | mimic-wide-donor_tmatch_20nan | 0.6511 | 0.6676 | -2.5% | -0.0165 [-0.0222, -0.0107] | better | better | better |
| MAE (z) | B2, 10,000 rows | TabPFN v2 PM | mimic-wide_natural | 0.4389 | 0.4179 | +5.0% | +0.0210 [+0.0176, +0.0244] | worse | worse | worse |
| MAE (z) | B2, 10,000 rows | TabPFN v2 PM | mimic-wide-donor_tmatch_20nan | 0.6511 | 0.6456 | +0.9% | +0.0055 [+0.0004, +0.0107] | worse | worse | worse |
| dist_score | B2, 10,000 rows | B2 | mimic-wide_natural | 0.3052 | 0.2775 | +10.0% | +0.0277 [+0.0179, +0.0376] | worse | worse | worse |
| dist_score | B2, 10,000 rows | B2 | mimic-wide-donor_tmatch_20nan | 0.6609 | 0.6414 | +3.0% | +0.0195 [+0.0053, +0.0336] | worse | worse | worse |
| dist_score | B2, 10,000 rows | TabPFN v2 | mimic-wide_natural | 0.3052 | 0.3112 | -1.9% | -0.0059 [-0.0181, +0.0062] | none | none | better |
| dist_score | B2, 10,000 rows | TabPFN v2 | mimic-wide-donor_tmatch_20nan | 0.6609 | 0.8108 | -18.5% | -0.1499 [-0.1644, -0.1354] | better | better | better |
| dist_score | B2, 10,000 rows | TabPFN v2 PM | mimic-wide_natural | 0.3052 | 0.3152 | -3.2% | -0.0100 [-0.0210, +0.0009] | none | none | better |
| dist_score | B2, 10,000 rows | TabPFN v2 PM | mimic-wide-donor_tmatch_20nan | 0.6609 | 0.7413 | -10.8% | -0.0804 [-0.0919, -0.0690] | better | better | better |
