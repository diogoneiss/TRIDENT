# E273: OTBench's way to impute with TabPFN v3.5 against ours (ticket 139)

Reader at `e85c039`, seeds 7001–7003.

Gap = (A − B) / B in paired fold means, negative is A ahead (macro-F1: positive); downstream, the difference A − B, positive is A ahead. Better / none / worse is for A, per variant, by the Nadeau–Bengio 95% interval at 1/4. Wilcoxon over tables, two-sided, each the mean gap of its variants. The three draws' scores are averaged, never their fills.

## 1. Coverage

- Variants read: 132 of 132, 396 items. FAILED: none.
- Left out: none.

## 2. Calls, MCAR

Block 1:

- **P1, OTBench's way against the mean (ours), `impute_score`: OTBench's way behind the mean (ours)** (Holm p over 3 = 0.00146, median gap +22.2%, 12 tables, 0 / 11 / 37 of 48)
- **P2, OTBench's way against the mean (ours), `sw_score`: no call** (Holm p over 3 = 0.85, median gap +7.0%, 12 tables, 18 / 10 / 20 of 48)
- **P3, B2 against OTBench's way, `impute_score`: no call** (Holm p over 3 = 0.22, median gap -11.4%, 12 tables, 31 / 12 / 5 of 48)

X37's tables:

- **P1, OTBench's way against the mean (ours), `impute_score`: OTBench's way behind the mean (ours)** (Holm p over 3 = 0.0234, median gap +21.8%, 8 tables, 0 / 5 / 27 of 32)
- **P2, OTBench's way against the mean (ours), `sw_score`: no call** (Holm p over 3 = 0.844, median gap +0.7%, 8 tables, 12 / 9 / 11 of 32)
- **P3, B2 against OTBench's way, `impute_score`: no call** (Holm p over 3 = 0.156, median gap -17.0%, 8 tables, 23 / 6 / 3 of 32)

General only when both sets call it the same way:

- P1: **general, OTBench's way behind the mean (ours)** (Block 1: OTBench's way behind the mean (ours); X37: OTBench's way behind the mean (ours))
- P2: **not general** (Block 1: no call; X37: no call)
- P3: **not general** (Block 1: no call; X37: no call)

## 3. MAR, self-masking and censoring (E236's tally rule, no general claim)

| variants | A against B | score | tally | better / none / worse |
|---|---|---|---|---|
| Block 1, MAR 20nan | OTBench's way against the mean (ours) | `impute_score` | REFUTED | 0 / 3 / 9 of 12 |
| Block 1, MAR 20nan | OTBench's way against the mean (ours) | `sw_score` | REFUTED | 3 / 5 / 4 of 12 |
| Block 1, MAR 20nan | B2 against OTBench's way | `impute_score` | MIXED | 5 / 5 / 2 of 12 |
| Block 1, MAR 60nan | OTBench's way against the mean (ours) | `impute_score` | REFUTED | 0 / 2 / 10 of 12 |
| Block 1, MAR 60nan | OTBench's way against the mean (ours) | `sw_score` | REFUTED | 3 / 3 / 6 of 12 |
| Block 1, MAR 60nan | B2 against OTBench's way | `impute_score` | SUPPORTED | 9 / 2 / 1 of 12 |
| Block 1, self-masking 60nan | OTBench's way against the mean (ours) | `impute_score` | REFUTED | 0 / 2 / 6 of 8 |
| Block 1, self-masking 60nan | OTBench's way against the mean (ours) | `sw_score` | REFUTED | 0 / 1 / 7 of 8 |
| Block 1, self-masking 60nan | B2 against OTBench's way | `impute_score` | SUPPORTED | 6 / 2 / 0 of 8 |
| Block 1, censoring 60nan | OTBench's way against the mean (ours) | `impute_score` | SUPPORTED | 4 / 4 / 0 of 8 |
| Block 1, censoring 60nan | OTBench's way against the mean (ours) | `sw_score` | SUPPORTED | 8 / 0 / 0 of 8 |
| Block 1, censoring 60nan | B2 against OTBench's way | `impute_score` | REFUTED | 0 / 4 / 4 of 8 |
| X37, MAR 60nan | OTBench's way against the mean (ours) | `impute_score` | REFUTED | 0 / 2 / 6 of 8 |
| X37, MAR 60nan | OTBench's way against the mean (ours) | `sw_score` | REFUTED | 1 / 4 / 3 of 8 |
| X37, MAR 60nan | B2 against OTBench's way | `impute_score` | SUPPORTED | 6 / 2 / 0 of 8 |
| X37, self-masking 60nan | OTBench's way against the mean (ours) | `impute_score` | REFUTED | 0 / 2 / 2 of 4 |
| X37, self-masking 60nan | OTBench's way against the mean (ours) | `sw_score` | REFUTED | 1 / 1 / 2 of 4 |
| X37, self-masking 60nan | B2 against OTBench's way | `impute_score` | SUPPORTED | 2 / 2 / 0 of 4 |
| all of them | OTBench's way against the mean (ours) | `impute_score` | REFUTED | 4 / 15 / 33 of 52 |
| all of them | OTBench's way against the mean (ours) | `sw_score` | REFUTED | 16 / 14 / 22 of 52 |
| all of them | B2 against OTBench's way | `impute_score` | MIXED | 28 / 17 / 7 of 52 |

## 4. Every score, no call (p uncorrected)

| variants | A against B | score | tables | median gap | p | better / none / worse |
|---|---|---|---|---|---|---|
| Block 1, MCAR | OTBench's way against the mean (ours) | `impute_score` | 12 | +22.2% | 0.000488 | 0 / 11 / 37 |
| Block 1, MCAR | OTBench's way against the mean (ours) | `mae_num_z` | 10 | +8.4% | 0.0371 | 3 / 11 / 26 |
| Block 1, MCAR | OTBench's way against the mean (ours) | `macro_f1_cat` | 4 | +6.7% | 0.125 | 8 / 5 / 3 |
| Block 1, MCAR | OTBench's way against the mean (ours) | `dist_score` | 12 | -3.3% | 0.339 | 21 / 15 / 12 |
| Block 1, MCAR | OTBench's way against the mean (ours) | `sw_score` | 12 | +7.0% | 0.85 | 18 / 10 / 20 |
| Block 1, MCAR | B2 against OTBench's way | `impute_score` | 12 | -11.4% | 0.11 | 31 / 12 / 5 |
| Block 1, MCAR | B2 against OTBench's way | `mae_num_z` | 10 | +26.3% | 0.0645 | 5 / 13 / 22 |
| Block 1, MCAR | B2 against OTBench's way | `macro_f1_cat` | 4 | -4.5% | 0.125 | 2 / 7 / 7 |
| Block 1, MCAR | B2 against OTBench's way | `dist_score` | 12 | +36.9% | 0.00928 | 7 / 10 / 31 |
| Block 1, MCAR | B2 against OTBench's way | `sw_score` | 12 | +14.5% | 0.301 | 12 / 12 / 24 |
| Block 1, MCAR | B2 against the mean (ours) | `impute_score` | 12 | +8.4% | 0.000488 | 0 / 4 / 44 |
| Block 1, MCAR | B2 against the mean (ours) | `mae_num_z` | 10 | +36.6% | 0.00195 | 0 / 6 / 34 |
| Block 1, MCAR | B2 against the mean (ours) | `macro_f1_cat` | 4 | +3.1% | 0.875 | 4 / 8 / 4 |
| Block 1, MCAR | B2 against the mean (ours) | `dist_score` | 12 | +1.5% | 0.266 | 9 / 24 / 15 |
| Block 1, MCAR | B2 against the mean (ours) | `sw_score` | 12 | +1.5% | 0.38 | 9 / 24 / 15 |
| Block 1, MCAR | `e1_alone_mean` against the mean (ours) | `impute_score` | 12 | +0.1% | 0.424 | 3 / 28 / 17 |
| Block 1, MCAR | `e1_alone_mean` against the mean (ours) | `mae_num_z` | 10 | +0.8% | 0.0137 | 0 / 18 / 22 |
| Block 1, MCAR | `e1_alone_mean` against the mean (ours) | `macro_f1_cat` | 4 | +0.1% | 0.875 | 1 / 13 / 2 |
| Block 1, MCAR | `e1_alone_mean` against the mean (ours) | `dist_score` | 12 | -0.2% | 0.569 | 9 / 33 / 6 |
| Block 1, MCAR | `e1_alone_mean` against the mean (ours) | `sw_score` | 12 | -0.1% | 0.339 | 10 / 32 / 6 |
| Block 1, MCAR | `e1_fed_mean` against `e1_alone_mean` | `impute_score` | 12 | +0.6% | 0.204 | 6 / 28 / 14 |
| Block 1, MCAR | `e1_fed_mean` against `e1_alone_mean` | `mae_num_z` | 10 | -0.5% | 0.557 | 12 / 22 / 6 |
| Block 1, MCAR | `e1_fed_mean` against `e1_alone_mean` | `macro_f1_cat` | 4 | -1.2% | 0.625 | 0 / 12 / 4 |
| Block 1, MCAR | `e1_fed_mean` against `e1_alone_mean` | `dist_score` | 12 | -0.1% | 0.91 | 13 / 20 / 15 |
| Block 1, MCAR | `e1_fed_mean` against `e1_alone_mean` | `sw_score` | 12 | +0.7% | 0.0269 | 4 / 28 / 16 |
| Block 1, MCAR | `e1_alone_near` against `e1_alone_mean` | `impute_score` | 12 | +22.0% | 0.000488 | 0 / 6 / 42 |
| Block 1, MCAR | `e1_alone_near` against `e1_alone_mean` | `mae_num_z` | 10 | +5.7% | 0.0371 | 3 / 10 / 27 |
| Block 1, MCAR | `e1_alone_near` against `e1_alone_mean` | `macro_f1_cat` | 4 | +6.5% | 0.125 | 9 / 4 / 3 |
| Block 1, MCAR | `e1_alone_near` against `e1_alone_mean` | `dist_score` | 12 | -1.6% | 0.38 | 22 / 14 / 12 |
| Block 1, MCAR | `e1_alone_near` against `e1_alone_mean` | `sw_score` | 12 | +1.9% | 0.677 | 18 / 11 / 19 |
| Block 1, MCAR | OTBench's way against `e1_alone_near` | `impute_score` | 12 | +0.0% | 1 | 6 / 38 / 4 |
| Block 1, MCAR | OTBench's way against `e1_alone_near` | `mae_num_z` | 10 | +0.0% | 0.846 | 6 / 30 / 4 |
| Block 1, MCAR | OTBench's way against `e1_alone_near` | `macro_f1_cat` | 4 | -0.0% | 0.875 | 1 / 15 / 0 |
| Block 1, MCAR | OTBench's way against `e1_alone_near` | `dist_score` | 12 | -0.5% | 0.622 | 8 / 37 / 3 |
| Block 1, MCAR | OTBench's way against `e1_alone_near` | `sw_score` | 12 | -0.8% | 0.266 | 8 / 37 / 3 |
| Block 1, MCAR | `e8_alone_median` against the mean (ours) | `impute_score` | 12 | +0.3% | 0.0645 | 2 / 18 / 28 |
| Block 1, MCAR | `e8_alone_median` against the mean (ours) | `mae_num_z` | 10 | -1.6% | 0.00391 | 29 / 10 / 1 |
| Block 1, MCAR | `e8_alone_median` against the mean (ours) | `macro_f1_cat` | 4 | +0.0% | 1 | 0 / 16 / 0 |
| Block 1, MCAR | `e8_alone_median` against the mean (ours) | `dist_score` | 12 | -1.9% | 0.00586 | 31 / 16 / 1 |
| Block 1, MCAR | `e8_alone_median` against the mean (ours) | `sw_score` | 12 | -0.4% | 0.275 | 17 / 23 / 8 |
| X37, MCAR | OTBench's way against the mean (ours) | `impute_score` | 8 | +21.8% | 0.00781 | 0 / 5 / 27 |
| X37, MCAR | OTBench's way against the mean (ours) | `mae_num_z` | 8 | +9.6% | 0.00781 | 0 / 2 / 30 |
| X37, MCAR | OTBench's way against the mean (ours) | `macro_f1_cat` | 4 | +12.6% | 0.25 | 10 / 4 / 2 |
| X37, MCAR | OTBench's way against the mean (ours) | `dist_score` | 8 | -15.3% | 0.461 | 20 / 3 / 9 |
| X37, MCAR | OTBench's way against the mean (ours) | `sw_score` | 8 | +0.7% | 0.844 | 12 / 9 / 11 |
| X37, MCAR | B2 against OTBench's way | `impute_score` | 8 | -17.0% | 0.0781 | 23 / 6 / 3 |
| X37, MCAR | B2 against OTBench's way | `mae_num_z` | 8 | +0.1% | 0.844 | 12 / 10 / 10 |
| X37, MCAR | B2 against OTBench's way | `macro_f1_cat` | 4 | -6.9% | 0.25 | 2 / 4 / 10 |
| X37, MCAR | B2 against OTBench's way | `dist_score` | 8 | +37.5% | 0.0547 | 5 / 6 / 21 |
| X37, MCAR | B2 against OTBench's way | `sw_score` | 8 | +4.5% | 0.461 | 8 / 17 / 7 |
| X37, MCAR | B2 against the mean (ours) | `impute_score` | 8 | +4.6% | 0.00781 | 0 / 8 / 24 |
| X37, MCAR | B2 against the mean (ours) | `mae_num_z` | 8 | +6.8% | 0.00781 | 0 / 5 / 27 |
| X37, MCAR | B2 against the mean (ours) | `macro_f1_cat` | 4 | +4.4% | 0.25 | 2 / 14 / 0 |
| X37, MCAR | B2 against the mean (ours) | `dist_score` | 8 | +4.9% | 0.461 | 5 / 18 / 9 |
| X37, MCAR | B2 against the mean (ours) | `sw_score` | 8 | +2.8% | 0.383 | 9 / 14 / 9 |
| X37, MCAR | `e1_alone_mean` against the mean (ours) | `impute_score` | 8 | +0.4% | 0.148 | 2 / 19 / 11 |
| X37, MCAR | `e1_alone_mean` against the mean (ours) | `mae_num_z` | 8 | +0.7% | 0.0391 | 1 / 7 / 24 |
| X37, MCAR | `e1_alone_mean` against the mean (ours) | `macro_f1_cat` | 4 | -0.0% | 1 | 0 / 16 / 0 |
| X37, MCAR | `e1_alone_mean` against the mean (ours) | `dist_score` | 8 | -0.2% | 0.25 | 7 / 23 / 2 |
| X37, MCAR | `e1_alone_mean` against the mean (ours) | `sw_score` | 8 | -0.1% | 0.195 | 10 / 17 / 5 |
| X37, MCAR | `e1_fed_mean` against `e1_alone_mean` | `impute_score` | 8 | +0.9% | 0.00781 | 1 / 16 / 15 |
| X37, MCAR | `e1_fed_mean` against `e1_alone_mean` | `mae_num_z` | 8 | +0.3% | 0.148 | 6 / 13 / 13 |
| X37, MCAR | `e1_fed_mean` against `e1_alone_mean` | `macro_f1_cat` | 4 | -0.3% | 0.625 | 1 / 14 / 1 |
| X37, MCAR | `e1_fed_mean` against `e1_alone_mean` | `dist_score` | 8 | +0.5% | 0.461 | 5 / 17 / 10 |
| X37, MCAR | `e1_fed_mean` against `e1_alone_mean` | `sw_score` | 8 | +0.1% | 0.312 | 6 / 17 / 9 |
| X37, MCAR | `e1_alone_near` against `e1_alone_mean` | `impute_score` | 8 | +22.2% | 0.00781 | 0 / 5 / 27 |
| X37, MCAR | `e1_alone_near` against `e1_alone_mean` | `mae_num_z` | 8 | +7.7% | 0.00781 | 0 / 4 / 28 |
| X37, MCAR | `e1_alone_near` against `e1_alone_mean` | `macro_f1_cat` | 4 | +13.0% | 0.25 | 10 / 4 / 2 |
| X37, MCAR | `e1_alone_near` against `e1_alone_mean` | `dist_score` | 8 | -15.2% | 0.547 | 20 / 3 / 9 |
| X37, MCAR | `e1_alone_near` against `e1_alone_mean` | `sw_score` | 8 | +8.9% | 0.461 | 9 / 11 / 12 |
| X37, MCAR | OTBench's way against `e1_alone_near` | `impute_score` | 8 | -0.4% | 0.25 | 6 / 25 / 1 |
| X37, MCAR | OTBench's way against `e1_alone_near` | `mae_num_z` | 8 | +0.0% | 0.844 | 8 / 23 / 1 |
| X37, MCAR | OTBench's way against `e1_alone_near` | `macro_f1_cat` | 4 | -0.1% | 0.125 | 0 / 16 / 0 |
| X37, MCAR | OTBench's way against `e1_alone_near` | `dist_score` | 8 | -1.1% | 0.383 | 10 / 19 / 3 |
| X37, MCAR | OTBench's way against `e1_alone_near` | `sw_score` | 8 | -0.8% | 0.547 | 9 / 19 / 4 |
| X37, MCAR | `e8_alone_median` against the mean (ours) | `impute_score` | 8 | +1.3% | 0.00781 | 0 / 8 / 24 |
| X37, MCAR | `e8_alone_median` against the mean (ours) | `mae_num_z` | 8 | -3.2% | 0.00781 | 31 / 1 / 0 |
| X37, MCAR | `e8_alone_median` against the mean (ours) | `macro_f1_cat` | 4 | +0.0% | 1 | 0 / 16 / 0 |
| X37, MCAR | `e8_alone_median` against the mean (ours) | `dist_score` | 8 | -4.9% | 0.00781 | 22 / 9 / 1 |
| X37, MCAR | `e8_alone_median` against the mean (ours) | `sw_score` | 8 | -2.7% | 0.547 | 16 / 5 / 11 |
| the 52 under a mechanism | OTBench's way against the mean (ours) | `impute_score` | 20 | +30.1% | 1.91e-06 | 4 / 15 / 33 |
| the 52 under a mechanism | OTBench's way against the mean (ours) | `mae_num_z` | 18 | +11.9% | 0.000107 | 8 / 8 / 32 |
| the 52 under a mechanism | OTBench's way against the mean (ours) | `macro_f1_cat` | 8 | +5.8% | 0.383 | 5 / 3 / 4 |
| the 52 under a mechanism | OTBench's way against the mean (ours) | `dist_score` | 20 | -1.4% | 0.985 | 22 / 11 / 19 |
| the 52 under a mechanism | OTBench's way against the mean (ours) | `sw_score` | 20 | +9.6% | 0.0266 | 16 / 14 / 22 |
| the 52 under a mechanism | B2 against OTBench's way | `impute_score` | 20 | -13.8% | 0.00199 | 28 / 17 / 7 |
| the 52 under a mechanism | B2 against OTBench's way | `mae_num_z` | 18 | +0.1% | 0.325 | 9 / 17 / 22 |
| the 52 under a mechanism | B2 against OTBench's way | `macro_f1_cat` | 8 | -2.1% | 0.25 | 0 / 8 / 4 |
| the 52 under a mechanism | B2 against OTBench's way | `dist_score` | 20 | +21.5% | 0.0136 | 14 / 11 / 27 |
| the 52 under a mechanism | B2 against OTBench's way | `sw_score` | 20 | -6.7% | 1 | 18 / 12 / 22 |
| the 52 under a mechanism | B2 against the mean (ours) | `impute_score` | 20 | +8.3% | 3.81e-06 | 3 / 15 / 34 |
| the 52 under a mechanism | B2 against the mean (ours) | `mae_num_z` | 18 | +13.6% | 5.34e-05 | 3 / 4 / 41 |
| the 52 under a mechanism | B2 against the mean (ours) | `macro_f1_cat` | 8 | -0.7% | 1 | 3 / 6 / 3 |
| the 52 under a mechanism | B2 against the mean (ours) | `dist_score` | 20 | +0.7% | 0.231 | 7 / 19 / 26 |
| the 52 under a mechanism | B2 against the mean (ours) | `sw_score` | 20 | +1.3% | 0.231 | 8 / 22 / 22 |
| the 52 under a mechanism | `e1_alone_mean` against the mean (ours) | `impute_score` | 20 | +0.4% | 0.00944 | 6 / 31 / 15 |
| the 52 under a mechanism | `e1_alone_mean` against the mean (ours) | `mae_num_z` | 18 | +0.2% | 0.00401 | 5 / 22 / 21 |
| the 52 under a mechanism | `e1_alone_mean` against the mean (ours) | `macro_f1_cat` | 8 | -0.1% | 0.297 | 0 / 10 / 2 |
| the 52 under a mechanism | `e1_alone_mean` against the mean (ours) | `dist_score` | 20 | -0.1% | 0.956 | 9 / 32 / 11 |
| the 52 under a mechanism | `e1_alone_mean` against the mean (ours) | `sw_score` | 20 | +0.1% | 0.784 | 9 / 33 / 10 |
| the 52 under a mechanism | `e1_fed_mean` against `e1_alone_mean` | `impute_score` | 20 | +0.5% | 0.024 | 9 / 30 / 13 |
| the 52 under a mechanism | `e1_fed_mean` against `e1_alone_mean` | `mae_num_z` | 18 | +0.2% | 1 | 11 / 25 / 12 |
| the 52 under a mechanism | `e1_fed_mean` against `e1_alone_mean` | `macro_f1_cat` | 8 | +0.0% | 0.688 | 2 / 9 / 1 |
| the 52 under a mechanism | `e1_fed_mean` against `e1_alone_mean` | `dist_score` | 20 | +1.0% | 0.349 | 12 / 24 / 16 |
| the 52 under a mechanism | `e1_fed_mean` against `e1_alone_mean` | `sw_score` | 20 | +0.4% | 0.349 | 10 / 25 / 17 |
| the 52 under a mechanism | `e1_alone_near` against `e1_alone_mean` | `impute_score` | 20 | +25.4% | 1.91e-06 | 3 / 10 / 39 |
| the 52 under a mechanism | `e1_alone_near` against `e1_alone_mean` | `mae_num_z` | 18 | +10.2% | 0.000145 | 8 / 8 / 32 |
| the 52 under a mechanism | `e1_alone_near` against `e1_alone_mean` | `macro_f1_cat` | 8 | +5.7% | 0.312 | 5 / 3 / 4 |
| the 52 under a mechanism | `e1_alone_near` against `e1_alone_mean` | `dist_score` | 20 | -0.6% | 0.841 | 21 / 11 / 20 |
| the 52 under a mechanism | `e1_alone_near` against `e1_alone_mean` | `sw_score` | 20 | +10.3% | 0.0328 | 16 / 13 / 23 |
| the 52 under a mechanism | OTBench's way against `e1_alone_near` | `impute_score` | 20 | -0.1% | 0.956 | 6 / 42 / 4 |
| the 52 under a mechanism | OTBench's way against `e1_alone_near` | `mae_num_z` | 18 | +0.1% | 0.766 | 6 / 37 / 5 |
| the 52 under a mechanism | OTBench's way against `e1_alone_near` | `macro_f1_cat` | 8 | -0.0% | 0.383 | 1 / 10 / 1 |
| the 52 under a mechanism | OTBench's way against `e1_alone_near` | `dist_score` | 20 | +0.1% | 0.898 | 10 / 38 / 4 |
| the 52 under a mechanism | OTBench's way against `e1_alone_near` | `sw_score` | 20 | -0.7% | 0.452 | 10 / 34 / 8 |
| the 52 under a mechanism | `e8_alone_median` against the mean (ours) | `impute_score` | 20 | +1.0% | 0.00842 | 5 / 19 / 28 |
| the 52 under a mechanism | `e8_alone_median` against the mean (ours) | `mae_num_z` | 18 | -2.1% | 0.000252 | 35 / 7 / 6 |
| the 52 under a mechanism | `e8_alone_median` against the mean (ours) | `macro_f1_cat` | 8 | +0.0% | 1 | 0 / 12 / 0 |
| the 52 under a mechanism | `e8_alone_median` against the mean (ours) | `dist_score` | 20 | -1.9% | 0.00434 | 28 / 14 / 10 |
| the 52 under a mechanism | `e8_alone_median` against the mean (ours) | `sw_score` | 20 | +0.2% | 0.711 | 18 / 18 / 16 |

## 5. Beside the shuffled truth, `sw_score`, no call

The control has the right distributions and the wrong rows (E269): where an arm does not lead it, `sw_score` says nothing of the arm's rows.

| variants | B2 against the control | the mean (ours) against the control | OTBench's way against the control |
|---|---|---|---|
| Block 1, MCAR | +47.4% (20 / 3 / 25) | +60.2% (19 / 1 / 28) | -0.1% (19 / 3 / 26) |
| X37, MCAR | +140.3% (11 / 4 / 17) | +162.9% (12 / 3 / 17) | +131.2% (11 / 3 / 18) |
| the 52 under a mechanism | +66.9% (20 / 3 / 29) | +88.0% (23 / 4 / 25) | +84.4% (18 / 7 / 27) |

| variant | control | B2 | the mean (ours) | OTBench's way |
|---|---|---|---|---|
| `climate-model-simulation-crashes_20nan` | 0.806 | 1.006 (+24.8%, worse) | 0.998 (+23.8%, worse) | 1.709 (+112.1%, worse) |
| `wall-robot-navigation_20nan` | 0.599 | 0.294 (-50.9%, better) | 0.312 (-48.0%, better) | 0.274 (-54.3%, better) |
| `tic-tac-toe_20nan` | 0.394 | 0.474 (+20.2%, worse) | 0.469 (+18.9%, worse) | 0.392 (-0.5%, none) |
| `mfeat-zernike_20nan` | 0.837 | 0.273 (-67.4%, better) | 0.170 (-79.8%, better) | 0.179 (-78.6%, better) |
| `segment_20nan` | 0.956 | 0.309 (-67.7%, better) | 0.278 (-70.9%, better) | 0.418 (-56.2%, better) |
| `cmc_20nan` | 0.491 | 0.613 (+25.0%, worse) | 0.614 (+25.1%, worse) | 0.493 (+0.6%, none) |
| `steel-plates-fault_20nan` | 0.884 | 0.280 (-68.4%, better) | 0.180 (-79.6%, better) | 0.184 (-79.1%, better) |
| `wdbc_20nan` | 1.020 | 0.489 (-52.1%, better) | 0.346 (-66.1%, better) | 0.442 (-56.7%, better) |
| `texture_20nan` | 1.142 | 0.076 (-93.3%, better) | 0.050 (-95.6%, better) | 0.052 (-95.4%, better) |
| `churn_20nan` | 0.468 | 0.625 (+33.4%, worse) | 0.630 (+34.6%, worse) | 0.576 (+23.0%, worse) |
| `diabetes_20nan` | 0.706 | 0.771 (+9.2%, worse) | 0.780 (+10.5%, worse) | 0.979 (+38.6%, worse) |
| `splice_20nan` | 0.273 | 0.349 (+27.5%, worse) | 0.341 (+24.6%, worse) | 0.284 (+4.0%, worse) |
| `climate-model-simulation-crashes_40nan` | 0.548 | 0.993 (+81.3%, worse) | 0.991 (+80.9%, worse) | 1.666 (+204.1%, worse) |
| `wall-robot-navigation_40nan` | 0.441 | 0.276 (-37.5%, better) | 0.301 (-31.8%, better) | 0.246 (-44.3%, better) |
| `tic-tac-toe_40nan` | 0.260 | 0.435 (+67.2%, worse) | 0.524 (+101.5%, worse) | 0.303 (+16.3%, worse) |
| `mfeat-zernike_40nan` | 0.655 | 0.243 (-62.8%, better) | 0.171 (-73.8%, better) | 0.181 (-72.4%, better) |
| `segment_40nan` | 0.857 | 0.301 (-64.9%, better) | 0.254 (-70.4%, better) | 0.388 (-54.7%, better) |
| `cmc_40nan` | 0.353 | 0.610 (+72.8%, worse) | 0.594 (+68.3%, worse) | 0.417 (+18.1%, worse) |
| `steel-plates-fault_40nan` | 0.699 | 0.282 (-59.6%, better) | 0.216 (-69.0%, better) | 0.259 (-63.0%, better) |
| `wdbc_40nan` | 0.885 | 0.433 (-51.0%, better) | 0.339 (-61.7%, better) | 0.474 (-46.4%, better) |
| `texture_40nan` | 1.054 | 0.065 (-93.8%, better) | 0.046 (-95.6%, better) | 0.048 (-95.4%, better) |
| `churn_40nan` | 0.319 | 0.690 (+116.6%, worse) | 0.696 (+118.4%, worse) | 0.618 (+93.9%, worse) |
| `diabetes_40nan` | 0.522 | 0.764 (+46.2%, worse) | 0.797 (+52.6%, worse) | 1.050 (+101.0%, worse) |
| `splice_40nan` | 0.159 | 0.323 (+103.2%, worse) | 0.327 (+105.6%, worse) | 0.185 (+16.0%, worse) |
| `climate-model-simulation-crashes_60nan` | 0.373 | 0.994 (+166.3%, worse) | 0.989 (+164.9%, worse) | 1.497 (+301.1%, worse) |
| `wall-robot-navigation_60nan` | 0.334 | 0.314 (-6.0%, none) | 0.353 (+5.8%, worse) | 0.261 (-21.8%, better) |
| `tic-tac-toe_60nan` | 0.190 | 0.528 (+177.2%, worse) | 0.603 (+216.8%, worse) | 0.245 (+28.5%, worse) |
| `mfeat-zernike_60nan` | 0.506 | 0.295 (-41.8%, better) | 0.235 (-53.6%, better) | 0.212 (-58.2%, better) |
| `segment_60nan` | 0.663 | 0.316 (-52.2%, better) | 0.314 (-52.6%, better) | 0.457 (-31.1%, better) |
| `cmc_60nan` | 0.275 | 0.606 (+120.3%, worse) | 0.678 (+146.5%, worse) | 0.377 (+37.2%, worse) |
| `steel-plates-fault_60nan` | 0.559 | 0.329 (-41.1%, better) | 0.284 (-49.3%, better) | 0.339 (-39.4%, better) |
| `wdbc_60nan` | 0.764 | 0.450 (-41.1%, better) | 0.354 (-53.6%, better) | 0.487 (-36.3%, better) |
| `texture_60nan` | 0.938 | 0.070 (-92.5%, better) | 0.051 (-94.6%, better) | 0.055 (-94.2%, better) |
| `churn_60nan` | 0.239 | 0.765 (+219.9%, worse) | 0.778 (+225.5%, worse) | 0.736 (+207.9%, worse) |
| `diabetes_60nan` | 0.380 | 0.829 (+118.1%, worse) | 0.866 (+127.8%, worse) | 1.053 (+177.2%, worse) |
| `splice_60nan` | 0.110 | 0.596 (+442.4%, worse) | 0.469 (+326.7%, worse) | 0.137 (+24.3%, worse) |
| `climate-model-simulation-crashes_80nan` | 0.255 | 0.963 (+277.6%, worse) | 0.985 (+286.5%, worse) | 1.173 (+360.1%, worse) |
| `wall-robot-navigation_80nan` | 0.245 | 0.474 (+93.6%, worse) | 0.560 (+128.9%, worse) | 0.333 (+36.3%, worse) |
| `tic-tac-toe_80nan` | 0.137 | 0.619 (+352.2%, worse) | 0.763 (+456.7%, worse) | 0.192 (+40.1%, worse) |
| `mfeat-zernike_80nan` | 0.378 | 0.410 (+8.6%, none) | 0.451 (+19.3%, worse) | 0.492 (+30.3%, worse) |
| `segment_80nan` | 0.506 | 0.372 (-26.4%, better) | 0.454 (-10.3%, better) | 0.561 (+11.0%, none) |
| `cmc_80nan` | 0.198 | 0.728 (+266.7%, worse) | 0.890 (+348.6%, worse) | 0.428 (+115.8%, worse) |
| `steel-plates-fault_80nan` | 0.414 | 0.415 (+0.2%, none) | 0.484 (+16.9%, worse) | 0.672 (+62.4%, worse) |
| `wdbc_80nan` | 0.591 | 0.475 (-19.7%, better) | 0.526 (-11.0%, none) | 0.787 (+33.1%, worse) |
| `texture_80nan` | 0.762 | 0.111 (-85.4%, better) | 0.098 (-87.2%, better) | 0.125 (-83.6%, better) |
| `churn_80nan` | 0.176 | 0.865 (+390.8%, worse) | 0.870 (+393.6%, worse) | 0.786 (+346.2%, worse) |
| `diabetes_80nan` | 0.282 | 0.864 (+206.4%, worse) | 0.948 (+236.0%, worse) | 1.156 (+309.9%, worse) |
| `splice_80nan` | 0.079 | 0.724 (+812.1%, worse) | 0.703 (+784.7%, worse) | 0.111 (+39.3%, worse) |
| `satimage_20nan` | 1.133 | 0.095 (-91.6%, better) | 0.089 (-92.2%, better) | 0.100 (-91.2%, better) |
| `hazelnut_20nan` | 1.025 | 0.245 (-76.0%, better) | 0.194 (-81.1%, better) | 0.197 (-80.7%, better) |
| `gesture-phase_20nan` | 1.341 | 0.370 (-72.4%, better) | 0.251 (-81.3%, better) | 0.202 (-84.9%, better) |
| `taiwan-bankruptcy_20nan` | 0.610 | 0.648 (+6.2%, none) | 0.528 (-13.5%, none) | 0.686 (+12.4%, none) |
| `ecommerce-shipping_20nan` | 0.325 | 0.730 (+124.5%, worse) | 0.802 (+146.7%, worse) | 0.699 (+114.8%, worse) |
| `bank-churn_20nan` | 0.245 | 0.840 (+243.3%, worse) | 0.859 (+250.9%, worse) | 1.007 (+311.4%, worse) |
| `good-customer_20nan` | 0.466 | 0.697 (+49.5%, worse) | 0.748 (+60.4%, worse) | 0.681 (+46.2%, worse) |
| `online-shoppers_20nan` | 0.449 | 0.499 (+11.0%, worse) | 0.526 (+17.1%, worse) | 0.606 (+35.0%, worse) |
| `satimage_40nan` | 1.018 | 0.080 (-92.1%, better) | 0.075 (-92.6%, better) | 0.094 (-90.8%, better) |
| `hazelnut_40nan` | 0.861 | 0.206 (-76.0%, better) | 0.159 (-81.5%, better) | 0.158 (-81.7%, better) |
| `gesture-phase_40nan` | 1.105 | 0.437 (-60.5%, better) | 0.341 (-69.1%, better) | 0.255 (-76.9%, better) |
| `taiwan-bankruptcy_40nan` | 0.480 | 0.668 (+39.2%, none) | 0.546 (+13.8%, none) | 0.671 (+39.8%, none) |
| `ecommerce-shipping_40nan` | 0.242 | 0.737 (+205.0%, worse) | 0.809 (+234.9%, worse) | 0.713 (+195.1%, worse) |
| `bank-churn_40nan` | 0.159 | 0.859 (+441.0%, worse) | 0.885 (+457.2%, worse) | 0.788 (+396.4%, worse) |
| `good-customer_40nan` | 0.312 | 0.660 (+111.7%, worse) | 0.736 (+136.1%, worse) | 0.640 (+105.1%, worse) |
| `online-shoppers_40nan` | 0.364 | 0.531 (+45.7%, worse) | 0.550 (+50.8%, worse) | 0.623 (+70.8%, worse) |
| `satimage_60nan` | 0.877 | 0.086 (-90.2%, better) | 0.080 (-90.9%, better) | 0.109 (-87.6%, better) |
| `hazelnut_60nan` | 0.705 | 0.221 (-68.6%, better) | 0.195 (-72.4%, better) | 0.172 (-75.7%, better) |
| `gesture-phase_60nan` | 0.888 | 0.538 (-39.4%, better) | 0.480 (-46.0%, better) | 0.558 (-37.2%, better) |
| `taiwan-bankruptcy_60nan` | 0.329 | 0.930 (+183.0%, none) | 0.918 (+179.4%, none) | 0.947 (+188.0%, none) |
| `ecommerce-shipping_60nan` | 0.185 | 0.806 (+336.5%, worse) | 0.849 (+360.2%, worse) | 0.733 (+297.3%, worse) |
| `bank-churn_60nan` | 0.119 | 0.873 (+634.5%, worse) | 0.898 (+655.5%, worse) | 0.734 (+517.5%, worse) |
| `good-customer_60nan` | 0.225 | 0.726 (+222.4%, worse) | 0.809 (+259.3%, worse) | 0.686 (+204.7%, worse) |
| `online-shoppers_60nan` | 0.289 | 0.568 (+96.5%, worse) | 0.610 (+111.0%, worse) | 0.611 (+111.6%, worse) |
| `satimage_80nan` | 0.696 | 0.139 (-80.1%, better) | 0.122 (-82.4%, better) | 0.196 (-71.9%, better) |
| `hazelnut_80nan` | 0.544 | 0.335 (-38.5%, better) | 0.386 (-29.1%, better) | 0.281 (-48.4%, better) |
| `gesture-phase_80nan` | 0.690 | 0.648 (-6.1%, none) | 0.610 (-11.6%, better) | 1.060 (+53.6%, worse) |
| `taiwan-bankruptcy_80nan` | 0.102 | 0.914 (+797.8%, worse) | 0.908 (+791.4%, worse) | 0.979 (+861.6%, worse) |
| `ecommerce-shipping_80nan` | 0.135 | 0.821 (+509.6%, worse) | 0.917 (+581.4%, worse) | 0.765 (+467.9%, worse) |
| `bank-churn_80nan` | 0.083 | 0.888 (+970.6%, worse) | 0.936 (+1028.5%, worse) | 0.888 (+971.2%, worse) |
| `good-customer_80nan` | 0.163 | 0.754 (+362.3%, worse) | 0.865 (+430.7%, worse) | 0.584 (+258.4%, worse) |
| `online-shoppers_80nan` | 0.218 | 0.705 (+223.7%, worse) | 0.736 (+238.0%, worse) | 0.691 (+217.5%, worse) |
| `climate-model-simulation-crashes_marf_20nan` | 0.882 | 1.012 (+14.7%, worse) | 0.992 (+12.6%, worse) | 1.876 (+112.9%, worse) |
| `wall-robot-navigation_marf_20nan` | 0.692 | 0.291 (-58.0%, better) | 0.290 (-58.1%, better) | 0.279 (-59.7%, better) |
| `tic-tac-toe_marf_20nan` | 0.410 | 0.448 (+9.2%, none) | 0.402 (-2.1%, none) | 0.347 (-15.5%, better) |
| `mfeat-zernike_marf_20nan` | 0.838 | 0.295 (-64.8%, better) | 0.173 (-79.4%, better) | 0.193 (-77.0%, better) |
| `segment_marf_20nan` | 0.780 | 0.281 (-63.9%, better) | 0.232 (-70.2%, better) | 0.386 (-50.6%, better) |
| `cmc_marf_20nan` | 0.601 | 0.702 (+16.7%, worse) | 0.675 (+12.2%, none) | 0.581 (-3.3%, none) |
| `steel-plates-fault_marf_20nan` | 0.886 | 0.286 (-67.7%, better) | 0.163 (-81.6%, better) | 0.184 (-79.2%, better) |
| `wdbc_marf_20nan` | 0.950 | 0.474 (-50.1%, better) | 0.346 (-63.6%, better) | 0.504 (-47.0%, better) |
| `texture_marf_20nan` | 0.851 | 0.071 (-91.7%, better) | 0.043 (-94.9%, better) | 0.046 (-94.6%, better) |
| `churn_marf_20nan` | 0.551 | 0.596 (+8.0%, worse) | 0.615 (+11.6%, worse) | 0.652 (+18.3%, none) |
| `diabetes_marf_20nan` | 0.763 | 0.824 (+7.9%, worse) | 0.807 (+5.7%, none) | 1.111 (+45.6%, worse) |
| `splice_marf_20nan` | 0.300 | 0.352 (+17.2%, worse) | 0.348 (+15.7%, worse) | 0.306 (+1.9%, worse) |
| `climate-model-simulation-crashes_marf_60nan` | 0.501 | 0.979 (+95.5%, worse) | 0.981 (+95.9%, worse) | 1.917 (+282.9%, worse) |
| `wall-robot-navigation_marf_60nan` | 0.425 | 0.261 (-38.5%, better) | 0.286 (-32.7%, better) | 0.281 (-33.8%, better) |
| `tic-tac-toe_marf_60nan` | 0.206 | 0.428 (+107.5%, worse) | 0.512 (+148.4%, worse) | 0.259 (+25.4%, worse) |
| `mfeat-zernike_marf_60nan` | 0.516 | 0.232 (-55.1%, better) | 0.170 (-67.1%, better) | 0.189 (-63.4%, better) |
| `segment_marf_60nan` | 0.550 | 0.246 (-55.3%, better) | 0.230 (-58.1%, better) | 0.558 (+1.6%, none) |
| `cmc_marf_60nan` | 0.335 | 0.558 (+66.6%, worse) | 0.562 (+67.8%, worse) | 0.394 (+17.6%, none) |
| `steel-plates-fault_marf_60nan` | 0.610 | 0.271 (-55.6%, better) | 0.239 (-60.7%, better) | 0.323 (-47.1%, better) |
| `wdbc_marf_60nan` | 0.650 | 0.399 (-38.6%, better) | 0.332 (-49.0%, better) | 0.652 (+0.3%, none) |
| `texture_marf_60nan` | 0.582 | 0.045 (-92.3%, better) | 0.030 (-94.9%, better) | 0.034 (-94.1%, better) |
| `churn_marf_60nan` | 0.339 | 0.642 (+89.6%, worse) | 0.685 (+102.0%, worse) | 0.797 (+135.1%, worse) |
| `diabetes_marf_60nan` | 0.472 | 0.826 (+75.2%, worse) | 0.876 (+85.8%, worse) | 1.363 (+189.0%, worse) |
| `splice_marf_60nan` | 0.127 | 0.297 (+133.6%, worse) | 0.369 (+190.1%, worse) | 0.152 (+19.2%, worse) |
| `climate-model-simulation-crashes_probit_60nan` | 0.266 | 0.980 (+268.0%, worse) | 0.956 (+259.1%, worse) | 2.022 (+659.4%, worse) |
| `wall-robot-navigation_probit_60nan` | 0.225 | 0.454 (+102.1%, worse) | 0.487 (+116.8%, worse) | 0.483 (+115.0%, worse) |
| `mfeat-zernike_probit_60nan` | 0.376 | 0.436 (+15.9%, worse) | 0.351 (-6.8%, better) | 0.431 (+14.5%, none) |
| `segment_probit_60nan` | 0.484 | 0.398 (-17.8%, better) | 0.376 (-22.3%, better) | 0.659 (+36.0%, worse) |
| `steel-plates-fault_probit_60nan` | 0.403 | 0.411 (+1.9%, none) | 0.359 (-11.0%, better) | 0.566 (+40.5%, worse) |
| `wdbc_probit_60nan` | 0.639 | 0.576 (-9.9%, none) | 0.448 (-29.9%, better) | 0.626 (-2.1%, none) |
| `texture_probit_60nan` | 0.714 | 0.088 (-87.6%, better) | 0.065 (-90.8%, better) | 0.159 (-77.7%, better) |
| `diabetes_probit_60nan` | 0.311 | 0.886 (+185.1%, worse) | 0.888 (+185.9%, worse) | 1.236 (+297.7%, worse) |
| `climate-model-simulation-crashes_censor_60nan` | 0.098 | 0.999 (+914.6%, worse) | 1.000 (+916.0%, worse) | 0.937 (+851.6%, worse) |
| `wall-robot-navigation_censor_60nan` | 0.111 | 0.956 (+765.2%, worse) | 0.967 (+774.7%, worse) | 0.948 (+757.5%, worse) |
| `mfeat-zernike_censor_60nan` | 0.129 | 0.888 (+585.6%, worse) | 0.885 (+584.0%, worse) | 0.769 (+494.0%, worse) |
| `segment_censor_60nan` | 0.136 | 0.970 (+613.5%, worse) | 0.962 (+607.7%, worse) | 0.945 (+595.5%, worse) |
| `steel-plates-fault_censor_60nan` | 0.424 | 0.982 (+131.5%, worse) | 0.981 (+131.4%, worse) | 0.978 (+130.6%, worse) |
| `wdbc_censor_60nan` | 0.256 | 0.869 (+240.0%, worse) | 0.897 (+250.8%, worse) | 0.800 (+213.0%, worse) |
| `texture_censor_60nan` | 0.188 | 0.782 (+315.5%, worse) | 0.730 (+288.1%, worse) | 0.652 (+246.8%, worse) |
| `diabetes_censor_60nan` | 0.128 | 0.984 (+670.0%, worse) | 0.984 (+670.0%, worse) | 0.929 (+626.9%, worse) |
| `satimage_marf_60nan` | 0.691 | 0.060 (-91.3%, better) | 0.054 (-92.2%, better) | 0.065 (-90.6%, better) |
| `hazelnut_marf_60nan` | 0.674 | 0.167 (-75.2%, better) | 0.139 (-79.4%, better) | 0.139 (-79.3%, better) |
| `gesture-phase_marf_60nan` | 0.921 | 0.427 (-53.6%, better) | 0.349 (-62.0%, better) | 0.242 (-73.7%, better) |
| `taiwan-bankruptcy_marf_60nan` | 0.184 | 0.834 (+353.5%, worse) | 0.789 (+329.2%, none) | 0.874 (+375.7%, worse) |
| `ecommerce-shipping_marf_60nan` | 0.234 | 0.781 (+234.0%, worse) | 0.831 (+255.4%, worse) | 0.882 (+277.1%, worse) |
| `bank-churn_marf_60nan` | 0.144 | 0.900 (+524.1%, worse) | 0.920 (+537.7%, worse) | 1.248 (+765.1%, worse) |
| `good-customer_marf_60nan` | 0.267 | 0.625 (+134.0%, worse) | 0.772 (+189.0%, worse) | 0.744 (+178.5%, worse) |
| `online-shoppers_marf_60nan` | 0.352 | 0.472 (+34.2%, worse) | 0.531 (+51.0%, worse) | 0.891 (+153.4%, worse) |
| `satimage_probit_60nan` | 0.661 | 0.094 (-85.8%, better) | 0.076 (-88.5%, better) | 0.115 (-82.5%, better) |
| `hazelnut_probit_60nan` | 0.470 | 0.221 (-53.0%, better) | 0.191 (-59.4%, better) | 0.167 (-64.5%, better) |
| `gesture-phase_probit_60nan` | 0.771 | 0.541 (-29.9%, better) | 0.448 (-41.9%, better) | 0.520 (-32.6%, better) |
| `taiwan-bankruptcy_probit_60nan` | 0.081 | 1.000 (+1133.1%, worse) | 1.000 (+1133.1%, worse) | 1.000 (+1133.1%, worse) |
