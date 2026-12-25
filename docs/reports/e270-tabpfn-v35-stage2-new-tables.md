# E270, stage 2: TabPFN v3.5 against v2, and B2 against v3.5 (ticket 136)

Reader at `ac0b74e`, 132 items, seeds 7001–7003.

Gap = (A − B) / B in paired fold means, negative is A ahead (macro-F1: positive). Better / none / worse is for A, per variant, by the Nadeau–Bengio 95% interval at 1/4. Wilcoxon over tables, each the mean gap of its variants.

## 1. Coverage

- Variants read: 44 of 44. FAILED items: none.
- Left out: none.

## 2. Calls, MCAR, `impute_score`

- **P1, TabPFN v3.5 against TabPFN v2: TabPFN v3.5 ahead of TabPFN v2** (Holm p over two = 0.0156, median gap -3.3%, 8 tables, 26 / 6 / 0 of 32)
- **P2, B2 against TabPFN v3.5: B2 behind TabPFN v3.5** (Holm p over two = 0.0156, median gap +4.6%, 8 tables, 0 / 8 / 24 of 32)

## 3. Tallies by mechanism (E236's rule, no general claim)

- MAR 60nan, TabPFN v3.5 against TabPFN v2: **SUPPORTED** (5 / 3 / 0 of 8)
- MAR 60nan, B2 against TabPFN v3.5: **REFUTED** (0 / 3 / 5 of 8)
- self-masking 60nan, TabPFN v3.5 against TabPFN v2: **SUPPORTED** (2 / 1 / 1 of 4)
- self-masking 60nan, B2 against TabPFN v3.5: **REFUTED** (1 / 0 / 3 of 4)

## 4. Every score, no call (p uncorrected)

| variants | A against B | score | tables | median gap | p | better / none / worse |
|---|---|---|---|---|---|---|
| MCAR, every rate | TabPFN v3.5 against TabPFN v2 | `impute_score` | 8 | -3.3% | 0.00781 | 26 / 6 / 0 |
| MCAR, every rate | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 8 | -0.6% | 0.0781 | 19 / 10 / 3 |
| MCAR, every rate | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +3.1% | 0.25 | 10 / 5 / 1 |
| MCAR, every rate | TabPFN v3.5 against TabPFN v2 | `dist_score` | 8 | -3.9% | 0.0156 | 22 / 8 / 2 |
| MCAR, every rate | TabPFN v3.5 against TabPFN v2 | `sw_score` | 8 | -6.6% | 0.0156 | 23 / 8 / 1 |
| MCAR, every rate | B2 against TabPFN v3.5 | `impute_score` | 8 | +4.6% | 0.00781 | 0 / 8 / 24 |
| MCAR, every rate | B2 against TabPFN v3.5 | `mae_num_z` | 8 | +6.8% | 0.00781 | 0 / 5 / 27 |
| MCAR, every rate | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | +4.4% | 0.25 | 3 / 13 / 0 |
| MCAR, every rate | B2 against TabPFN v3.5 | `dist_score` | 8 | +4.9% | 0.461 | 5 / 18 / 9 |
| MCAR, every rate | B2 against TabPFN v3.5 | `sw_score` | 8 | +2.8% | 0.383 | 9 / 14 / 9 |
| MCAR, every rate | B2 against TabPFN v2 | `impute_score` | 8 | +0.5% | 0.461 | 6 / 22 / 4 |
| MCAR, every rate | B2 against TabPFN v2 | `mae_num_z` | 8 | +1.6% | 0.109 | 3 / 12 / 17 |
| MCAR, every rate | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +8.0% | 0.125 | 13 / 3 / 0 |
| MCAR, every rate | B2 against TabPFN v2 | `dist_score` | 8 | -5.3% | 0.383 | 13 / 17 / 2 |
| MCAR, every rate | B2 against TabPFN v2 | `sw_score` | 8 | -6.7% | 0.0391 | 16 / 15 / 1 |
| MCAR 20nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 8 | -4.8% | 0.00781 | 6 / 2 / 0 |
| MCAR 20nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 8 | -1.2% | 0.00781 | 5 / 3 / 0 |
| MCAR 20nan | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +2.9% | 0.875 | 2 / 1 / 1 |
| MCAR 20nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 8 | -6.1% | 0.0781 | 6 / 1 / 1 |
| MCAR 20nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 8 | -8.5% | 0.0391 | 6 / 1 / 1 |
| MCAR 20nan | B2 against TabPFN v3.5 | `impute_score` | 8 | +6.3% | 0.00781 | 0 / 4 / 4 |
| MCAR 20nan | B2 against TabPFN v3.5 | `mae_num_z` | 8 | +6.5% | 0.00781 | 0 / 0 / 8 |
| MCAR 20nan | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | +3.5% | 0.25 | 1 / 3 / 0 |
| MCAR 20nan | B2 against TabPFN v3.5 | `dist_score` | 8 | +4.2% | 0.383 | 1 / 4 / 3 |
| MCAR 20nan | B2 against TabPFN v3.5 | `sw_score` | 8 | +2.3% | 0.461 | 3 / 2 / 3 |
| MCAR 20nan | B2 against TabPFN v2 | `impute_score` | 8 | -0.2% | 0.844 | 2 / 5 / 1 |
| MCAR 20nan | B2 against TabPFN v2 | `mae_num_z` | 8 | +1.6% | 0.148 | 1 / 3 / 4 |
| MCAR 20nan | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +6.4% | 0.125 | 3 / 1 / 0 |
| MCAR 20nan | B2 against TabPFN v2 | `dist_score` | 8 | -2.1% | 1 | 2 / 4 / 2 |
| MCAR 20nan | B2 against TabPFN v2 | `sw_score` | 8 | -2.2% | 0.383 | 2 / 5 / 1 |
| MCAR 40nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 8 | -5.0% | 0.00781 | 7 / 1 / 0 |
| MCAR 40nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 8 | -0.3% | 0.0234 | 4 / 4 / 0 |
| MCAR 40nan | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +3.2% | 0.25 | 3 / 1 / 0 |
| MCAR 40nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 8 | -5.6% | 0.0156 | 7 / 1 / 0 |
| MCAR 40nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 8 | -10.7% | 0.0156 | 7 / 1 / 0 |
| MCAR 40nan | B2 against TabPFN v3.5 | `impute_score` | 8 | +6.7% | 0.00781 | 0 / 2 / 6 |
| MCAR 40nan | B2 against TabPFN v3.5 | `mae_num_z` | 8 | +6.2% | 0.00781 | 0 / 2 / 6 |
| MCAR 40nan | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | +2.9% | 0.25 | 1 / 3 / 0 |
| MCAR 40nan | B2 against TabPFN v3.5 | `dist_score` | 8 | +4.6% | 0.383 | 2 / 3 / 3 |
| MCAR 40nan | B2 against TabPFN v3.5 | `sw_score` | 8 | +2.2% | 0.461 | 3 / 2 / 3 |
| MCAR 40nan | B2 against TabPFN v2 | `impute_score` | 8 | +0.6% | 0.742 | 2 / 6 / 0 |
| MCAR 40nan | B2 against TabPFN v2 | `mae_num_z` | 8 | +1.4% | 0.148 | 1 / 2 / 5 |
| MCAR 40nan | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +7.4% | 0.125 | 4 / 0 / 0 |
| MCAR 40nan | B2 against TabPFN v2 | `dist_score` | 8 | -4.6% | 0.25 | 4 / 4 / 0 |
| MCAR 40nan | B2 against TabPFN v2 | `sw_score` | 8 | -5.0% | 0.0781 | 5 / 3 / 0 |
| MCAR 60nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 8 | -2.2% | 0.00781 | 7 / 1 / 0 |
| MCAR 60nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 8 | -0.5% | 0.148 | 5 / 2 / 1 |
| MCAR 60nan | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +2.3% | 0.125 | 2 / 2 / 0 |
| MCAR 60nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 8 | -3.6% | 0.00781 | 5 / 3 / 0 |
| MCAR 60nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 8 | -5.3% | 0.00781 | 6 / 2 / 0 |
| MCAR 60nan | B2 against TabPFN v3.5 | `impute_score` | 8 | +2.7% | 0.00781 | 0 / 1 / 7 |
| MCAR 60nan | B2 against TabPFN v3.5 | `mae_num_z` | 8 | +7.1% | 0.00781 | 0 / 1 / 7 |
| MCAR 60nan | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | +4.9% | 0.25 | 0 / 4 / 0 |
| MCAR 60nan | B2 against TabPFN v3.5 | `dist_score` | 8 | -0.8% | 0.844 | 0 / 5 / 3 |
| MCAR 60nan | B2 against TabPFN v3.5 | `sw_score` | 8 | -0.7% | 0.742 | 1 / 4 / 3 |
| MCAR 60nan | B2 against TabPFN v2 | `impute_score` | 8 | +0.2% | 0.945 | 1 / 6 / 1 |
| MCAR 60nan | B2 against TabPFN v2 | `mae_num_z` | 8 | +1.1% | 0.195 | 1 / 3 / 4 |
| MCAR 60nan | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +8.5% | 0.125 | 3 / 1 / 0 |
| MCAR 60nan | B2 against TabPFN v2 | `dist_score` | 8 | -6.4% | 0.0391 | 4 / 4 / 0 |
| MCAR 60nan | B2 against TabPFN v2 | `sw_score` | 8 | -8.1% | 0.00781 | 5 / 3 / 0 |
| MCAR 80nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 8 | -1.8% | 0.00781 | 6 / 2 / 0 |
| MCAR 80nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 8 | -0.7% | 0.25 | 5 / 1 / 2 |
| MCAR 80nan | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +4.1% | 0.125 | 3 / 1 / 0 |
| MCAR 80nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 8 | -2.8% | 0.0781 | 4 / 3 / 1 |
| MCAR 80nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 8 | -2.3% | 0.00781 | 4 / 4 / 0 |
| MCAR 80nan | B2 against TabPFN v3.5 | `impute_score` | 8 | +2.9% | 0.00781 | 0 / 1 / 7 |
| MCAR 80nan | B2 against TabPFN v3.5 | `mae_num_z` | 8 | +5.2% | 0.00781 | 0 / 2 / 6 |
| MCAR 80nan | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | +6.4% | 0.25 | 1 / 3 / 0 |
| MCAR 80nan | B2 against TabPFN v3.5 | `dist_score` | 8 | -3.9% | 0.461 | 2 / 6 / 0 |
| MCAR 80nan | B2 against TabPFN v3.5 | `sw_score` | 8 | -4.7% | 0.547 | 2 / 6 / 0 |
| MCAR 80nan | B2 against TabPFN v2 | `impute_score` | 8 | +0.1% | 0.547 | 1 / 5 / 2 |
| MCAR 80nan | B2 against TabPFN v2 | `mae_num_z` | 8 | -0.0% | 0.641 | 0 / 4 / 4 |
| MCAR 80nan | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +10.8% | 0.125 | 3 / 1 / 0 |
| MCAR 80nan | B2 against TabPFN v2 | `dist_score` | 8 | -7.3% | 0.109 | 3 / 5 / 0 |
| MCAR 80nan | B2 against TabPFN v2 | `sw_score` | 8 | -7.8% | 0.0234 | 4 / 4 / 0 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 8 | -3.3% | 0.0156 | 5 / 3 / 0 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 8 | -0.1% | 0.461 | 4 / 1 / 3 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 4 | +0.7% | 0.625 | 0 / 4 / 0 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 8 | -2.8% | 0.0781 | 4 / 4 / 0 |
| MAR 60nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 8 | -3.6% | 0.0156 | 5 / 3 / 0 |
| MAR 60nan | B2 against TabPFN v3.5 | `impute_score` | 8 | +4.0% | 0.0156 | 0 / 3 / 5 |
| MAR 60nan | B2 against TabPFN v3.5 | `mae_num_z` | 8 | +7.3% | 0.0391 | 1 / 0 / 7 |
| MAR 60nan | B2 against TabPFN v3.5 | `macro_f1_cat` | 4 | +2.8% | 0.375 | 1 / 3 / 0 |
| MAR 60nan | B2 against TabPFN v3.5 | `dist_score` | 8 | +3.3% | 0.547 | 2 / 3 / 3 |
| MAR 60nan | B2 against TabPFN v3.5 | `sw_score` | 8 | +1.8% | 0.641 | 3 / 2 / 3 |
| MAR 60nan | B2 against TabPFN v2 | `impute_score` | 8 | +2.3% | 0.109 | 1 / 4 / 3 |
| MAR 60nan | B2 against TabPFN v2 | `mae_num_z` | 8 | +5.8% | 0.00781 | 0 / 2 / 6 |
| MAR 60nan | B2 against TabPFN v2 | `macro_f1_cat` | 4 | +3.5% | 0.125 | 1 / 3 / 0 |
| MAR 60nan | B2 against TabPFN v2 | `dist_score` | 8 | -1.9% | 0.945 | 1 / 6 / 1 |
| MAR 60nan | B2 against TabPFN v2 | `sw_score` | 8 | -2.4% | 0.461 | 2 / 5 / 1 |
| self-masking 60nan | TabPFN v3.5 against TabPFN v2 | `impute_score` | 4 | -8.2% | 0.625 | 2 / 1 / 1 |
| self-masking 60nan | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 4 | -8.2% | 0.125 | 4 / 0 / 0 |
| self-masking 60nan | TabPFN v3.5 against TabPFN v2 | `dist_score` | 4 | -19.8% | 0.125 | 3 / 1 / 0 |
| self-masking 60nan | TabPFN v3.5 against TabPFN v2 | `sw_score` | 4 | -16.7% | 0.125 | 3 / 1 / 0 |
| self-masking 60nan | B2 against TabPFN v3.5 | `impute_score` | 4 | +9.0% | 0.25 | 1 / 0 / 3 |
| self-masking 60nan | B2 against TabPFN v3.5 | `mae_num_z` | 4 | +14.3% | 0.125 | 0 / 0 / 4 |
| self-masking 60nan | B2 against TabPFN v3.5 | `dist_score` | 4 | +21.3% | 0.125 | 0 / 1 / 3 |
| self-masking 60nan | B2 against TabPFN v3.5 | `sw_score` | 4 | +18.3% | 0.125 | 0 / 1 / 3 |
| self-masking 60nan | B2 against TabPFN v2 | `impute_score` | 4 | +0.4% | 0.875 | 1 / 2 / 1 |
| self-masking 60nan | B2 against TabPFN v2 | `mae_num_z` | 4 | +1.6% | 0.625 | 1 / 1 / 2 |
| self-masking 60nan | B2 against TabPFN v2 | `dist_score` | 4 | -7.8% | 0.625 | 2 / 1 / 1 |
| self-masking 60nan | B2 against TabPFN v2 | `sw_score` | 4 | -7.6% | 0.375 | 2 / 1 / 1 |
| MCAR without the two tables over v2's ten classes | TabPFN v3.5 against TabPFN v2 | `impute_score` | 6 | -7.3% | 0.0312 | 20 / 4 / 0 |
| MCAR without the two tables over v2's ten classes | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 6 | -5.8% | 0.0312 | 19 / 5 / 0 |
| MCAR without the two tables over v2's ten classes | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 2 | +0.3% | 1 | 3 / 4 / 1 |
| MCAR without the two tables over v2's ten classes | TabPFN v3.5 against TabPFN v2 | `dist_score` | 6 | -8.0% | 0.0625 | 17 / 6 / 1 |
| MCAR without the two tables over v2's ten classes | TabPFN v3.5 against TabPFN v2 | `sw_score` | 6 | -9.9% | 0.0625 | 17 / 6 / 1 |
| MCAR without the two tables over v2's ten classes | B2 against TabPFN v3.5 | `impute_score` | 6 | +7.8% | 0.0312 | 0 / 7 / 17 |
| MCAR without the two tables over v2's ten classes | B2 against TabPFN v3.5 | `mae_num_z` | 6 | +5.5% | 0.0312 | 0 / 4 / 20 |
| MCAR without the two tables over v2's ten classes | B2 against TabPFN v3.5 | `macro_f1_cat` | 2 | +7.7% | 0.5 | 3 / 5 / 0 |
| MCAR without the two tables over v2's ten classes | B2 against TabPFN v3.5 | `dist_score` | 6 | +15.7% | 0.219 | 4 / 11 / 9 |
| MCAR without the two tables over v2's ten classes | B2 against TabPFN v3.5 | `sw_score` | 6 | +10.3% | 0.156 | 5 / 10 / 9 |
| MCAR without the two tables over v2's ten classes | B2 against TabPFN v2 | `impute_score` | 6 | +0.5% | 0.438 | 4 / 17 / 3 |
| MCAR without the two tables over v2's ten classes | B2 against TabPFN v2 | `mae_num_z` | 6 | +0.0% | 0.438 | 3 / 11 / 10 |
| MCAR without the two tables over v2's ten classes | B2 against TabPFN v2 | `macro_f1_cat` | 2 | +7.8% | 0.5 | 6 / 2 / 0 |
| MCAR without the two tables over v2's ten classes | B2 against TabPFN v2 | `dist_score` | 6 | -5.3% | 0.688 | 9 / 13 / 2 |
| MCAR without the two tables over v2's ten classes | B2 against TabPFN v2 | `sw_score` | 6 | -5.7% | 0.156 | 9 / 14 / 1 |
| MCAR, those two tables | TabPFN v3.5 against TabPFN v2 | `impute_score` | 2 | -2.3% | 0.5 | 6 / 2 / 0 |
| MCAR, those two tables | TabPFN v3.5 against TabPFN v2 | `mae_num_z` | 2 | +1.0% | 1 | 0 / 5 / 3 |
| MCAR, those two tables | TabPFN v3.5 against TabPFN v2 | `macro_f1_cat` | 2 | +6.5% | 0.5 | 7 / 1 / 0 |
| MCAR, those two tables | TabPFN v3.5 against TabPFN v2 | `dist_score` | 2 | -3.0% | 0.5 | 5 / 2 / 1 |
| MCAR, those two tables | TabPFN v3.5 against TabPFN v2 | `sw_score` | 2 | -5.0% | 0.5 | 6 / 2 / 0 |
| MCAR, those two tables | B2 against TabPFN v3.5 | `impute_score` | 2 | +2.7% | 0.5 | 0 / 1 / 7 |
| MCAR, those two tables | B2 against TabPFN v3.5 | `mae_num_z` | 2 | +6.9% | 0.5 | 0 / 1 / 7 |
| MCAR, those two tables | B2 against TabPFN v3.5 | `macro_f1_cat` | 2 | +1.5% | 1 | 0 / 8 / 0 |
| MCAR, those two tables | B2 against TabPFN v3.5 | `dist_score` | 2 | -5.9% | 0.5 | 1 / 7 / 0 |
| MCAR, those two tables | B2 against TabPFN v3.5 | `sw_score` | 2 | -7.5% | 0.5 | 4 / 4 / 0 |
| MCAR, those two tables | B2 against TabPFN v2 | `impute_score` | 2 | +0.4% | 1 | 2 / 5 / 1 |
| MCAR, those two tables | B2 against TabPFN v2 | `mae_num_z` | 2 | +7.9% | 0.5 | 0 / 1 / 7 |
| MCAR, those two tables | B2 against TabPFN v2 | `macro_f1_cat` | 2 | +8.0% | 0.5 | 7 / 1 / 0 |
| MCAR, those two tables | B2 against TabPFN v2 | `dist_score` | 2 | -8.7% | 0.5 | 4 / 4 / 0 |
| MCAR, those two tables | B2 against TabPFN v2 | `sw_score` | 2 | -12.1% | 0.5 | 7 / 1 / 0 |

## 5. The distribution scores beside the shuffled control (E269)

Median over variants. The control has the right distributions and the wrong rows; its `dist_score` is 0 (E269).

| variants | B2, `dist_score` | TabPFN v2, `dist_score` | TabPFN v3.5, `dist_score` | B2, `sw_score` | TabPFN v2, `sw_score` | TabPFN v3.5, `sw_score` | shuffled truth, `sw_score` |
|---|---|---|---|---|---|---|---|
| MCAR, every rate | 0.551 | 0.534 | 0.522 | 0.654 | 0.637 | 0.610 | 0.407 |
| MCAR 20nan | 0.397 | 0.334 | 0.307 | 0.573 | 0.593 | 0.527 | 0.538 |
| MCAR 40nan | 0.494 | 0.432 | 0.409 | 0.596 | 0.614 | 0.548 | 0.422 |
| MCAR 60nan | 0.581 | 0.653 | 0.635 | 0.647 | 0.748 | 0.709 | 0.309 |
| MCAR 80nan | 0.701 | 0.755 | 0.763 | 0.729 | 0.809 | 0.801 | 0.190 |
| MAR 60nan | 0.474 | 0.566 | 0.555 | 0.549 | 0.703 | 0.652 | 0.309 |
| self-masking 60nan | 0.287 | 0.279 | 0.234 | 0.381 | 0.370 | 0.319 | 0.565 |
| MCAR without the two tables over v2's ten classes | 0.497 | 0.425 | 0.386 | 0.648 | 0.608 | 0.537 | 0.577 |
| MCAR, those two tables | 0.553 | 0.635 | 0.621 | 0.678 | 0.751 | 0.736 | 0.300 |

## 6. Per variant, `impute_score`

| variant | B2 | TabPFN v2 | TabPFN v3.5 | v3.5 against v2 | B2 against v3.5 |
|---|---|---|---|---|---|
| `satimage_20nan` | 0.179 | 0.185 | 0.164 | -11.2%, better | +9.2%, worse |
| `hazelnut_20nan` | 0.325 | 0.313 | 0.227 | -27.5%, better | +43.6%, worse |
| `gesture-phase_20nan` | 0.596 | 0.595 | 0.448 | -24.8%, better | +33.2%, worse |
| `taiwan-bankruptcy_20nan` | 0.916 | 0.879 | 0.828 | -5.8%, none | +10.7%, none |
| `ecommerce-shipping_20nan` | 0.910 | 0.914 | 0.903 | -1.2%, better | +0.7%, none |
| `bank-churn_20nan` | 0.978 | 0.983 | 0.972 | -1.1%, better | +0.6%, none |
| `good-customer_20nan` | 0.930 | 0.910 | 0.899 | -1.3%, none | +3.5%, worse |
| `online-shoppers_20nan` | 0.753 | 0.775 | 0.745 | -3.8%, better | +1.2%, none |
| `satimage_40nan` | 0.202 | 0.217 | 0.184 | -15.3%, better | +9.8%, worse |
| `hazelnut_40nan` | 0.387 | 0.384 | 0.278 | -27.6%, better | +39.2%, worse |
| `gesture-phase_40nan` | 0.705 | 0.701 | 0.612 | -12.8%, better | +15.4%, worse |
| `taiwan-bankruptcy_40nan` | 0.906 | 0.868 | 0.816 | -6.0%, none | +10.9%, none |
| `ecommerce-shipping_40nan` | 0.941 | 0.941 | 0.933 | -0.9%, better | +0.8%, none |
| `bank-churn_40nan` | 0.992 | 0.983 | 0.979 | -0.5%, better | +1.4%, worse |
| `good-customer_40nan` | 0.942 | 0.926 | 0.909 | -1.8%, better | +3.6%, worse |
| `online-shoppers_40nan` | 0.792 | 0.807 | 0.775 | -4.0%, better | +2.3%, worse |
| `satimage_60nan` | 0.247 | 0.266 | 0.224 | -15.8%, better | +10.2%, worse |
| `hazelnut_60nan` | 0.491 | 0.497 | 0.390 | -21.5%, better | +25.7%, worse |
| `gesture-phase_60nan` | 0.824 | 0.801 | 0.758 | -5.3%, better | +8.6%, worse |
| `taiwan-bankruptcy_60nan` | 0.982 | 0.980 | 0.975 | -0.5%, none | +0.7%, none |
| `ecommerce-shipping_60nan` | 0.969 | 0.966 | 0.959 | -0.7%, better | +1.0%, worse |
| `bank-churn_60nan` | 1.000 | 0.998 | 0.988 | -1.0%, better | +1.2%, worse |
| `good-customer_60nan` | 0.974 | 0.959 | 0.947 | -1.3%, better | +2.9%, worse |
| `online-shoppers_60nan` | 0.859 | 0.864 | 0.838 | -3.1%, better | +2.5%, worse |
| `satimage_80nan` | 0.379 | 0.391 | 0.345 | -11.5%, better | +9.8%, worse |
| `hazelnut_80nan` | 0.689 | 0.691 | 0.621 | -10.2%, better | +10.9%, worse |
| `gesture-phase_80nan` | 0.932 | 0.883 | 0.863 | -2.3%, better | +8.1%, worse |
| `taiwan-bankruptcy_80nan` | 0.982 | 0.981 | 0.976 | -0.5%, none | +0.7%, none |
| `ecommerce-shipping_80nan` | 0.997 | 0.992 | 0.987 | -0.5%, better | +1.0%, worse |
| `bank-churn_80nan` | 1.009 | 1.008 | 0.995 | -1.3%, better | +1.4%, worse |
| `good-customer_80nan` | 1.020 | 0.987 | 0.985 | -0.3%, none | +3.6%, worse |
| `online-shoppers_80nan` | 0.937 | 0.940 | 0.916 | -2.5%, better | +2.3%, worse |
| `satimage_marf_60nan` | 0.189 | 0.181 | 0.172 | -4.7%, better | +9.7%, worse |
| `hazelnut_marf_60nan` | 0.392 | 0.361 | 0.314 | -13.0%, better | +24.8%, worse |
| `gesture-phase_marf_60nan` | 0.729 | 0.708 | 0.608 | -14.1%, better | +19.8%, worse |
| `taiwan-bankruptcy_marf_60nan` | 0.953 | 0.938 | 0.919 | -1.9%, none | +3.7%, none |
| `ecommerce-shipping_marf_60nan` | 0.950 | 0.948 | 0.950 | +0.2%, none | -0.0%, none |
| `bank-churn_marf_60nan` | 0.993 | 0.997 | 0.986 | -1.1%, better | +0.7%, none |
| `good-customer_marf_60nan` | 0.980 | 0.942 | 0.939 | -0.4%, none | +4.3%, worse |
| `online-shoppers_marf_60nan` | 0.797 | 0.816 | 0.773 | -5.3%, better | +3.2%, worse |
| `satimage_probit_60nan` | 0.240 | 0.262 | 0.219 | -16.4%, better | +9.9%, worse |
| `hazelnut_probit_60nan` | 0.450 | 0.447 | 0.364 | -18.5%, better | +23.6%, worse |
| `gesture-phase_probit_60nan` | 0.807 | 0.738 | 0.747 | +1.2%, worse | +8.1%, worse |
| `taiwan-bankruptcy_probit_60nan` | 1.000 | 1.000 | 1.000 | +0.0%, none | -0.0%, better |
