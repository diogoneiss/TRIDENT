# E270, stage 4: TabPFN v3.5 against v2, and B2 against v3.5 (ticket 136)

Reader at `6fd3ccd`, 90 items, seeds 7001–7003.

Gap = (A − B) / B in paired fold means, negative is A ahead (macro-F1: positive). Better / none / worse is for A, per variant, by the Nadeau–Bengio 95% interval at 1/4. Wilcoxon over tables, each the mean gap of its variants.

## 1. Coverage

- Variants read: 30 of 30. FAILED items: none.
- Left out: none.

## 3. Tallies by mechanism (E236's rule, no general claim)

- MCAR, TabPFN v3.5 against TabPFN v2: **SUPPORTED** (16 / 0 / 0 of 16)
- MCAR, B2 against TabPFN v3.5: **REFUTED** (0 / 0 / 16 of 16)
- MAR 60nan, TabPFN v3.5 against TabPFN v2: **SUPPORTED** (4 / 0 / 0 of 4)
- MAR 60nan, B2 against TabPFN v3.5: **REFUTED** (0 / 0 / 4 of 4)
- self-masking 60nan, TabPFN v3.5 against TabPFN v2: **SUPPORTED** (4 / 0 / 0 of 4)
- self-masking 60nan, B2 against TabPFN v3.5: **REFUTED** (0 / 0 / 4 of 4)
- MIMIC, natural gaps, TabPFN v3.5 against TabPFN v2: **SUPPORTED** (3 / 0 / 0 of 3)
- MIMIC, natural gaps, B2 against TabPFN v3.5: **MIXED** (1 / 1 / 1 of 3)
- MIMIC, `tmatch` 20nan, TabPFN v3.5 against TabPFN v2: **SUPPORTED** (2 / 1 / 0 of 3)
- MIMIC, `tmatch` 20nan, B2 against TabPFN v3.5: **REFUTED** (0 / 1 / 2 of 3)

## 4. Every score, no call (p uncorrected)

| variants | A against B | score | tables | median gap | p | better / none / worse |
|---|---|---|---|---|---|---|
| MCAR | TabPFN v3.5 against TabPFN v2 | `impute_score` | 4 | -17.9% | n/a | 16 / 0 / 0 |
| MCAR | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 4 | -21.3% | n/a | 15 / 1 / 0 |
| MCAR | TabPFN v3.5 against TabPFN v2 | `dist_score` | 4 | -25.2% | n/a | 16 / 0 / 0 |
| MCAR | TabPFN v3.5 against TabPFN v2 | `sw_score` | 4 | -23.3% | n/a | 16 / 0 / 0 |
| MCAR | B2 against TabPFN v3.5 | `impute_score` | 4 | +20.7% | n/a | 0 / 0 / 16 |
| MCAR | B2 against TabPFN v3.5 | `mae_num_z` | 4 | +36.5% | n/a | 0 / 0 / 16 |
| MCAR | B2 against TabPFN v3.5 | `dist_score` | 4 | +25.1% | n/a | 2 / 4 / 10 |
| MCAR | B2 against TabPFN v3.5 | `sw_score` | 4 | +13.4% | n/a | 2 / 4 / 10 |
| MCAR | B2 against TabPFN v2 | `impute_score` | 4 | -1.6% | n/a | 4 / 10 / 2 |
| MCAR | B2 against TabPFN v2 | `mae_num_z` | 4 | +8.3% | n/a | 3 / 1 / 12 |
| MCAR | B2 against TabPFN v2 | `dist_score` | 4 | -7.5% | n/a | 8 / 5 / 3 |
| MCAR | B2 against TabPFN v2 | `sw_score` | 4 | -14.1% | n/a | 11 / 5 / 0 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 4 | -15.2% | n/a | 4 / 0 / 0 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 4 | -16.6% | n/a | 4 / 0 / 0 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 4 | -25.1% | n/a | 4 / 0 / 0 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 4 | -23.9% | n/a | 4 / 0 / 0 |
| MAR 60nan | B2 against TabPFN v3.5 | `impute_score` | 4 | +22.9% | n/a | 0 / 0 / 4 |
| MAR 60nan | B2 against TabPFN v3.5 | `mae_num_z` | 4 | +42.8% | n/a | 0 / 0 / 4 |
| MAR 60nan | B2 against TabPFN v3.5 | `dist_score` | 4 | +45.6% | n/a | 0 / 0 / 4 |
| MAR 60nan | B2 against TabPFN v3.5 | `sw_score` | 4 | +23.2% | n/a | 0 / 0 / 4 |
| MAR 60nan | B2 against TabPFN v2 | `impute_score` | 4 | +7.0% | n/a | 0 / 2 / 2 |
| MAR 60nan | B2 against TabPFN v2 | `mae_num_z` | 4 | +24.7% | n/a | 0 / 0 / 4 |
| MAR 60nan | B2 against TabPFN v2 | `dist_score` | 4 | +16.5% | n/a | 1 / 0 / 3 |
| MAR 60nan | B2 against TabPFN v2 | `sw_score` | 4 | -3.7% | n/a | 1 / 3 / 0 |
| self-masking 60nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 4 | -9.3% | n/a | 4 / 0 / 0 |
| self-masking 60nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 4 | -13.9% | n/a | 4 / 0 / 0 |
| self-masking 60nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 4 | -21.7% | n/a | 4 / 0 / 0 |
| self-masking 60nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 4 | -20.1% | n/a | 4 / 0 / 0 |
| self-masking 60nan | B2 against TabPFN v3.5 | `impute_score` | 4 | +8.3% | n/a | 0 / 0 / 4 |
| self-masking 60nan | B2 against TabPFN v3.5 | `mae_num_z` | 4 | +20.3% | n/a | 0 / 0 / 4 |
| self-masking 60nan | B2 against TabPFN v3.5 | `dist_score` | 4 | +8.7% | n/a | 0 / 0 / 4 |
| self-masking 60nan | B2 against TabPFN v3.5 | `sw_score` | 4 | +4.7% | n/a | 0 / 2 / 2 |
| self-masking 60nan | B2 against TabPFN v2 | `impute_score` | 4 | -3.3% | n/a | 2 / 2 / 0 |
| self-masking 60nan | B2 against TabPFN v2 | `mae_num_z` | 4 | +1.5% | n/a | 2 / 0 / 2 |
| self-masking 60nan | B2 against TabPFN v2 | `dist_score` | 4 | -13.2% | n/a | 3 / 1 / 0 |
| self-masking 60nan | B2 against TabPFN v2 | `sw_score` | 4 | -16.1% | n/a | 3 / 1 / 0 |
| MIMIC, natural gaps | TabPFN v3.5 against TabPFN v2 | `impute_score` | 3 | -6.4% | n/a | 3 / 0 / 0 |
| MIMIC, natural gaps | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 3 | -5.3% | n/a | 2 / 0 / 1 |
| MIMIC, natural gaps | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 3 | +5.3% | n/a | 2 / 1 / 0 |
| MIMIC, natural gaps | TabPFN v3.5 against TabPFN v2 | `dist_score` | 3 | +2.7% | n/a | 1 / 0 / 2 |
| MIMIC, natural gaps | TabPFN v3.5 against TabPFN v2 | `sw_score` | 3 | +2.0% | n/a | 0 / 1 / 2 |
| MIMIC, natural gaps | B2 against TabPFN v3.5 | `impute_score` | 3 | +1.4% | n/a | 1 / 1 / 1 |
| MIMIC, natural gaps | B2 against TabPFN v3.5 | `mae_num_z` | 3 | +3.3% | n/a | 0 / 1 / 2 |
| MIMIC, natural gaps | B2 against TabPFN v3.5 | `macro_f1_cat` | 3 | +1.2% | n/a | 1 / 2 / 0 |
| MIMIC, natural gaps | B2 against TabPFN v3.5 | `dist_score` | 3 | -3.5% | n/a | 1 / 2 / 0 |
| MIMIC, natural gaps | B2 against TabPFN v3.5 | `sw_score` | 3 | -3.4% | n/a | 3 / 0 / 0 |
| MIMIC, natural gaps | B2 against TabPFN v2 | `impute_score` | 3 | -4.3% | n/a | 2 / 1 / 0 |
| MIMIC, natural gaps | B2 against TabPFN v2 | `mae_num_z` | 3 | +0.7% | n/a | 1 / 1 / 1 |
| MIMIC, natural gaps | B2 against TabPFN v2 | `macro_f1_cat` | 3 | +6.5% | n/a | 2 / 1 / 0 |
| MIMIC, natural gaps | B2 against TabPFN v2 | `dist_score` | 3 | -0.7% | n/a | 1 / 2 / 0 |
| MIMIC, natural gaps | B2 against TabPFN v2 | `sw_score` | 3 | -1.5% | n/a | 1 / 2 / 0 |
| MIMIC, `tmatch` 20nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 3 | -5.8% | n/a | 2 / 1 / 0 |
| MIMIC, `tmatch` 20nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 3 | -4.3% | n/a | 2 / 0 / 1 |
| MIMIC, `tmatch` 20nan | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 1 | +17.6% | n/a | 1 / 0 / 0 |
| MIMIC, `tmatch` 20nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 3 | -11.3% | n/a | 2 / 1 / 0 |
| MIMIC, `tmatch` 20nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 3 | -7.6% | n/a | 2 / 1 / 0 |
| MIMIC, `tmatch` 20nan | B2 against TabPFN v3.5 | `impute_score` | 3 | +3.1% | n/a | 0 / 1 / 2 |
| MIMIC, `tmatch` 20nan | B2 against TabPFN v3.5 | `mae_num_z` | 3 | +2.1% | n/a | 0 / 2 / 1 |
| MIMIC, `tmatch` 20nan | B2 against TabPFN v3.5 | `macro_f1_cat` | 1 | +0.1% | n/a | 0 / 1 / 0 |
| MIMIC, `tmatch` 20nan | B2 against TabPFN v3.5 | `dist_score` | 3 | -3.6% | n/a | 1 / 2 / 0 |
| MIMIC, `tmatch` 20nan | B2 against TabPFN v3.5 | `sw_score` | 3 | -0.7% | n/a | 1 / 2 / 0 |
| MIMIC, `tmatch` 20nan | B2 against TabPFN v2 | `impute_score` | 3 | -5.6% | n/a | 2 / 1 / 0 |
| MIMIC, `tmatch` 20nan | B2 against TabPFN v2 | `mae_num_z` | 3 | -3.7% | n/a | 1 / 1 / 1 |
| MIMIC, `tmatch` 20nan | B2 against TabPFN v2 | `macro_f1_cat` | 1 | +17.7% | n/a | 1 / 0 / 0 |
| MIMIC, `tmatch` 20nan | B2 against TabPFN v2 | `dist_score` | 3 | -20.9% | n/a | 2 / 1 / 0 |
| MIMIC, `tmatch` 20nan | B2 against TabPFN v2 | `sw_score` | 3 | -11.7% | n/a | 2 / 1 / 0 |

## 5. The distribution scores beside the shuffled control (E269)

Median over variants. The control has the right distributions and the wrong rows; its `dist_score` is 0 (E269).

| variants | B2, `dist_score` | TabPFN v2, `dist_score` | TabPFN v3.5, `dist_score` | B2, `sw_score` | TabPFN v2, `sw_score` | TabPFN v3.5, `sw_score` | shuffled truth, `sw_score` |
|---|---|---|---|---|---|---|---|
| MCAR | 0.263 | 0.269 | 0.186 | 0.400 | 0.458 | 0.371 | 0.586 |
| MAR 60nan | 0.205 | 0.201 | 0.159 | 0.236 | 0.244 | 0.193 | 0.562 |
| self-masking 60nan | 0.322 | 0.386 | 0.308 | 0.437 | 0.515 | 0.419 | 0.392 |
| MIMIC, natural gaps | 0.395 | 0.386 | 0.396 | 0.581 | 0.582 | 0.602 | 0.399 |
| MIMIC, `tmatch` 20nan | 0.641 | 0.744 | 0.665 | 0.767 | 0.866 | 0.772 | 0.665 |

## 6. Per variant, `impute_score`

| variant | B2 | TabPFN v2 | TabPFN v3.5 | v3.5 against v2 | B2 against v3.5 |
|---|---|---|---|---|---|
| `pendigits_20nan` | 0.321 | 0.307 | 0.215 | -30.0%, better | +48.9%, worse |
| `pendigits_40nan` | 0.414 | 0.436 | 0.315 | -27.8%, better | +31.3%, worse |
| `pendigits_60nan` | 0.570 | 0.604 | 0.497 | -17.6%, better | +14.6%, worse |
| `pendigits_80nan` | 0.816 | 0.815 | 0.769 | -5.6%, better | +6.1%, worse |
| `letter_20nan` | 0.449 | 0.454 | 0.304 | -33.0%, better | +47.9%, worse |
| `letter_40nan` | 0.553 | 0.594 | 0.451 | -24.1%, better | +22.6%, worse |
| `letter_60nan` | 0.711 | 0.748 | 0.655 | -12.4%, better | +8.5%, worse |
| `letter_80nan` | 0.885 | 0.888 | 0.859 | -3.3%, better | +3.0%, worse |
| `vehicle_20nan` | 0.435 | 0.419 | 0.347 | -17.2%, better | +25.6%, worse |
| `vehicle_40nan` | 0.547 | 0.521 | 0.418 | -19.7%, better | +30.9%, worse |
| `vehicle_60nan` | 0.687 | 0.661 | 0.594 | -10.2%, better | +15.7%, worse |
| `vehicle_80nan` | 0.804 | 0.757 | 0.718 | -5.1%, better | +11.9%, worse |
| `biodeg_20nan` | 0.602 | 0.627 | 0.465 | -25.8%, better | +29.4%, worse |
| `biodeg_40nan` | 0.682 | 0.718 | 0.555 | -22.7%, better | +23.1%, worse |
| `biodeg_60nan` | 0.783 | 0.789 | 0.658 | -16.7%, better | +19.0%, worse |
| `biodeg_80nan` | 0.945 | 0.921 | 0.874 | -5.0%, better | +8.1%, worse |
| `pendigits_marf_60nan` | 0.385 | 0.355 | 0.301 | -15.2%, better | +27.9%, worse |
| `letter_marf_60nan` | 0.516 | 0.488 | 0.414 | -15.1%, better | +24.4%, worse |
| `vehicle_marf_60nan` | 0.497 | 0.455 | 0.410 | -9.9%, better | +21.3%, worse |
| `biodeg_marf_60nan` | 0.686 | 0.709 | 0.577 | -18.6%, better | +18.9%, worse |
| `pendigits_probit_60nan` | 0.523 | 0.561 | 0.469 | -16.3%, better | +11.5%, worse |
| `letter_probit_60nan` | 0.693 | 0.731 | 0.640 | -12.4%, better | +8.2%, worse |
| `vehicle_probit_60nan` | 0.636 | 0.626 | 0.587 | -6.3%, better | +8.5%, worse |
| `biodeg_probit_60nan` | 0.911 | 0.923 | 0.868 | -5.9%, better | +4.9%, worse |
| `mimic-sofa_natural` | 0.885 | 0.896 | 0.873 | -2.5%, better | +1.4%, none |
| `mimic-cardio_natural` | 0.812 | 0.849 | 0.795 | -6.4%, better | +2.2%, worse |
| `mimic-wide_natural` | 0.667 | 0.764 | 0.675 | -11.6%, better | -1.2%, better |
| `mimic-sofa-donor_tmatch_20nan` | 0.924 | 0.891 | 0.885 | -0.7%, none | +4.3%, worse |
| `mimic-cardio-donor_tmatch_20nan` | 0.874 | 0.926 | 0.847 | -8.6%, better | +3.1%, worse |
| `mimic-wide-donor_tmatch_20nan` | 0.911 | 0.965 | 0.909 | -5.8%, better | +0.2%, none |

## 7. What the longer context adds, no call

The first pair is the context alone, the second the version alone, the third both.

| variant | A against B | score | gap | A is |
|---|---|---|---|---|
| `letter_20nan` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `impute_score` | -1.4% | better |
| `letter_marf_60nan` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `impute_score` | +0.0% | none |
| `mimic-wide-donor_tmatch_20nan` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `impute_score` | -0.4% | better |
| `mimic-wide_natural` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `impute_score` | -0.6% | none |
| `letter_20nan` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `mae_num_z` | -1.6% | better |
| `letter_marf_60nan` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `mae_num_z` | +0.0% | none |
| `mimic-wide-donor_tmatch_20nan` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `mae_num_z` | -0.5% | better |
| `mimic-wide_natural` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `mae_num_z` | -0.7% | better |
| `mimic-wide_natural` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `macro_f1_cat` | +3.2% | better |
| `letter_20nan` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `dist_score` | -1.0% | better |
| `letter_marf_60nan` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `dist_score` | +0.0% | none |
| `mimic-wide-donor_tmatch_20nan` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `dist_score` | -1.1% | better |
| `mimic-wide_natural` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `dist_score` | -2.6% | better |
| `letter_20nan` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `sw_score` | -1.8% | better |
| `letter_marf_60nan` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `sw_score` | +0.0% | none |
| `mimic-wide-donor_tmatch_20nan` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `sw_score` | -0.9% | better |
| `mimic-wide_natural` | TabPFN v3.5 against TabPFN v3.5, 10,000 rows | `sw_score` | -2.1% | better |
| `letter_20nan` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `impute_score` | -32.1% | better |
| `letter_marf_60nan` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `impute_score` | -15.1% | better |
| `mimic-wide-donor_tmatch_20nan` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `impute_score` | -5.4% | better |
| `mimic-wide_natural` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `impute_score` | -11.0% | better |
| `letter_20nan` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `mae_num_z` | -35.6% | better |
| `letter_marf_60nan` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `mae_num_z` | -17.0% | better |
| `mimic-wide-donor_tmatch_20nan` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `mae_num_z` | -3.8% | better |
| `mimic-wide_natural` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `mae_num_z` | -13.1% | better |
| `mimic-wide_natural` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `macro_f1_cat` | +3.8% | better |
| `letter_20nan` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `dist_score` | -34.5% | better |
| `letter_marf_60nan` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `dist_score` | -25.7% | better |
| `mimic-wide-donor_tmatch_20nan` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `dist_score` | -10.4% | better |
| `mimic-wide_natural` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `dist_score` | -2.3% | better |
| `letter_20nan` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `sw_score` | -47.8% | better |
| `letter_marf_60nan` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `sw_score` | -31.1% | better |
| `mimic-wide-donor_tmatch_20nan` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `sw_score` | -6.8% | better |
| `mimic-wide_natural` | TabPFN v3.5, 10,000 rows against TabPFN v2 | `sw_score` | +4.2% | worse |
| `letter_20nan` | TabPFN v3.5 against TabPFN v2 | `impute_score` | -33.0% | better |
| `letter_marf_60nan` | TabPFN v3.5 against TabPFN v2 | `impute_score` | -15.1% | better |
| `mimic-wide-donor_tmatch_20nan` | TabPFN v3.5 against TabPFN v2 | `impute_score` | -5.8% | better |
| `mimic-wide_natural` | TabPFN v3.5 against TabPFN v2 | `impute_score` | -11.6% | better |
| `letter_20nan` | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | -36.6% | better |
| `letter_marf_60nan` | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | -17.0% | better |
| `mimic-wide-donor_tmatch_20nan` | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | -4.3% | better |
| `mimic-wide_natural` | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | -13.7% | better |
| `mimic-wide_natural` | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | +7.1% | better |
| `letter_20nan` | TabPFN v3.5 against TabPFN v2 | `dist_score` | -35.1% | better |
| `letter_marf_60nan` | TabPFN v3.5 against TabPFN v2 | `dist_score` | -25.7% | better |
| `mimic-wide-donor_tmatch_20nan` | TabPFN v3.5 against TabPFN v2 | `dist_score` | -11.3% | better |
| `mimic-wide_natural` | TabPFN v3.5 against TabPFN v2 | `dist_score` | -4.9% | better |
| `letter_20nan` | TabPFN v3.5 against TabPFN v2 | `sw_score` | -48.7% | better |
| `letter_marf_60nan` | TabPFN v3.5 against TabPFN v2 | `sw_score` | -31.1% | better |
| `mimic-wide-donor_tmatch_20nan` | TabPFN v3.5 against TabPFN v2 | `sw_score` | -7.6% | better |
| `mimic-wide_natural` | TabPFN v3.5 against TabPFN v2 | `sw_score` | +2.0% | worse |
