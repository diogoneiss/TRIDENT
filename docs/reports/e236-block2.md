<!-- Single read of E236 Block 2 (ticket imputation-protocol/118), run 2026-12-18 09:20 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e236_read.py 2` at commit 436b7b4; copied verbatim. -->

# E236 block 2: e236-b2-v2, e236-b2-v1, e236-b2-v1row, e236-b2-b2

Gap = (A − B) / B of paired fold means (negative is A ahead, but positive for macro-F1); tally = variants whose Nadeau–Bengio 95% interval says better / none / worse for A; "ahead" in a test = the sign of the Wilcoxon signed-rank sum over the per-table mean gaps.

## 1. Coverage

- **v2** (`e236-b2-v2`): 48 / 48 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 11.9 h (indicative, shared cards).
- **v1** (`e236-b2-v1`): 48 / 48 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 10.3 h (indicative, shared cards).
- **v1+row** (`e236-b2-v1row`): 48 / 48 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 11.2 h (indicative, shared cards).
- **B2** (`e236-b2-b2`): 48 / 48 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 9.4 h (indicative, shared cards).
- **TabPFN v2** offline CSVs: 48 / 48. Missing: none.
- **TabPFN mean/mode check** (CSV against each run's own, every mean/mode metric, rel tol 1e-6): every shared fold matches.
- Read on fewer than 15 fold pairs (v2 against v1, impute_score, NaN folds dropped): none.
- TabPFN's context is capped at 10,000 observed rows per column (`CONTEXT_ROWS`, src/training/tabpfn_baseline.py). A training fold is 4/5 of a table, so the cap can bind only on `letter` (20,000 rows, about 16,000 per fold), and there only at low rates (about 12,800 observed at 20nan, under 10,000 from 40nan on); `pendigits` (10,992 rows, about 8,800 per fold) and every block 1 table stay under it.

## 2. Calls

- v2 against v1: **mixed**, better / none / worse 5 / 10 / 1 of 16 paired (16 in the block)
- v2 against bar: **supported**, better / none / worse 15 / 1 / 0 of 16 paired (16 in the block)
- v2 against missForest: **mixed**, better / none / worse 6 / 9 / 1 of 16 paired (16 in the block)
- v2 against strong_live: **mixed**, better / none / worse 6 / 9 / 1 of 16 paired (16 in the block)
- v2 against TabPFN v2: **mixed**, better / none / worse 5 / 6 / 5 of 16 paired (16 in the block)
- Rule: supported if better on at least half the variants and worse on at most one; refuted if worse > better; mixed otherwise.

## 3. Opponents (impute_score)

| A | B | tables | variants | median gap | Wilcoxon p | Holm p | call | better / none / worse |
|---|---|---|---|---|---|---|---|---|
| v2 | v1 | 4 | 16 | -0.6% | 0.875 | — | tally, above | 5 / 10 / 1 |
| v2 | bar | 4 | 16 | -7.0% | 0.125 | 0.5 | supported | 15 / 1 / 0 |
| v2 | missForest | 4 | 16 | -3.8% | 0.375 | 1 | mixed | 6 / 9 / 1 |
| v2 | strong_live | 4 | 16 | -2.7% | 0.625 | 1 | mixed | 6 / 9 / 1 |
| v2 | TabPFN v2 | 4 | 16 | -0.3% | 1 | 1 | mixed | 5 / 6 / 5 |
| v1 | bar | 4 | 16 | -6.8% | 0.125 | 0.5 | — | 12 / 4 / 0 |
| v1 | missForest | 4 | 16 | -4.1% | 0.375 | 1 | — | 6 / 8 / 2 |
| v1 | strong_live | 4 | 16 | -2.9% | 0.375 | 1 | — | 6 / 8 / 2 |
| v1 | TabPFN v2 | 4 | 16 | +0.7% | 0.875 | 1 | — | 4 / 6 / 6 |

Holm runs over the opponents other than v1, per A; v1's rows carry no call.

## 4. Panel, v2 against each

| metric | B | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| RMSE (z) | v1 | 4 | 16 | -0.6% | 0.875 | 5 / 10 / 1 |
| RMSE (z) | bar | 4 | 16 | -6.7% | 0.125 | 15 / 1 / 0 |
| RMSE (z) | missForest | 4 | 16 | -3.9% | 0.25 | 6 / 9 / 1 |
| RMSE (z) | strong_live | 4 | 16 | -2.6% | 0.625 | 6 / 9 / 1 |
| RMSE (z) | TabPFN v2 | 4 | 16 | -0.2% | 1 | 5 / 6 / 5 |
| MAE (z) | v1 | 4 | 16 | -0.6% | 0.625 | 2 / 12 / 2 |
| MAE (z) | bar | 4 | 16 | -8.1% | 0.125 | 14 / 2 / 0 |
| MAE (z) | missForest | 4 | 16 | +2.8% | 0.625 | 5 / 6 / 5 |
| MAE (z) | strong_live | 4 | 16 | +1.6% | 0.625 | 5 / 7 / 4 |
| MAE (z) | TabPFN v2 | 4 | 16 | +9.5% | 0.125 | 3 / 2 / 11 |
| dist_score | v1 | 4 | 16 | +0.2% | 0.625 | 0 / 16 / 0 |
| dist_score | bar | — | — | — | — | — |
| dist_score | missForest | — | — | — | — | — |
| dist_score | strong_live | — | — | — | — | — |
| dist_score | TabPFN v2 | — | — | — | — | — |
| macro-F1 | v1 | — | — | — | — | — |
| macro-F1 | bar | — | — | — | — | — |
| macro-F1 | missForest | — | — | — | — | — |
| macro-F1 | strong_live | — | — | — | — | — |
| macro-F1 | TabPFN v2 | — | — | — | — | — |

macro-F1 is higher-is-better and reported by tally only; an em dash means no source logs the metric.

## 5. Per table (descriptive)

Mean over levels of paired means: v2 and v1 on the folds they share, each other source on the folds it shares with v2. `*` = read on fewer levels, or fewer than 15 fold pairs on a level.

impute_score:

| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | v2 vs v1 gap |
|---|---|---|---|---|---|---|---|
| pendigits | 0.5394 | 0.5466 | 0.5847 | 0.6188 | 0.5951 | 0.5406 | -1.0% |
| letter | 0.6551 | 0.6578 | 0.6854 | 0.7147 | 0.6961 | 0.6710 | -0.3% |
| vehicle | 0.6116 | 0.6092 | 0.6511 | 0.6094 | 0.6061 | 0.5893 | +1.1% |
| biodeg | 0.7553 | 0.7642 | 0.8157 | 0.7513 | 0.7513 | 0.7635 | -1.0% |

RMSE (z):

| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | v2 vs v1 gap |
|---|---|---|---|---|---|---|---|
| pendigits | 0.5383 | 0.5455 | 0.5836 | 0.6176 | 0.5940 | 0.5395 | -1.0% |
| letter | 0.6548 | 0.6575 | 0.6851 | 0.7145 | 0.6958 | 0.6707 | -0.3% |
| vehicle | 0.6454 | 0.6427 | 0.6873 | 0.6446 | 0.6408 | 0.6233 | +1.1% |
| biodeg | 0.8868 | 0.8960 | 0.9518 | 0.8836 | 0.8836 | 0.8952 | -1.0% |

MAE (z):

| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | v2 vs v1 gap |
|---|---|---|---|---|---|---|---|
| pendigits | 0.3840 | 0.3909 | 0.4245 | 0.4010 | 0.4038 | 0.3695 | -1.0% |
| letter | 0.4766 | 0.4787 | 0.5001 | 0.4997 | 0.4889 | 0.4742 | -0.3% |
| vehicle | 0.3957 | 0.3955 | 0.4272 | 0.3706 | 0.3784 | 0.3594 | +1.1% |
| biodeg | 0.3704 | 0.3774 | 0.4321 | 0.3414 | 0.3414 | 0.3026 | -1.5% |

macro-F1:

| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | v2 vs v1 gap |
|---|---|---|---|---|---|---|---|
| pendigits | — | — | — | — | — | — | — |
| letter | — | — | — | — | — | — | — |
| vehicle | — | — | — | — | — | — | — |
| biodeg | — | — | — | — | — | — | — |

dist_score:

| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | v2 vs v1 gap |
|---|---|---|---|---|---|---|---|
| pendigits | 0.1932 | 0.2037 | — | — | — | — | -1.0% |
| letter | 0.3147 | 0.3188 | — | — | — | — | -0.7% |
| vehicle | 0.2540 | 0.2499 | — | — | — | — | +2.4% |
| biodeg | 0.3719 | 0.3679 | — | — | — | — | +1.1% |

## 6. Per missingness rate: median gap · better / none / worse (descriptive)

|  | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|
| v2 vs v1 | +0.4% · 0 / 4 / 0 | +0.9% · 0 / 3 / 1 | -1.3% · 2 / 2 / 0 | -2.3% · 3 / 1 / 0 |
| v2 vs bar | -5.4% · 3 / 1 / 0 | -8.5% · 4 / 0 / 0 | -8.2% · 4 / 0 / 0 | -3.9% · 4 / 0 / 0 |
| v2 vs missForest | -1.2% · 0 / 4 / 0 | -5.1% · 2 / 2 / 0 | -5.1% · 2 / 2 / 0 | -3.4% · 2 / 1 / 1 |
| v2 vs strong_live | -1.2% · 0 / 4 / 0 | -5.1% · 2 / 2 / 0 | -5.1% · 2 / 2 / 0 | +0.3% · 2 / 1 / 1 |
| v2 vs TabPFN v2 | +2.8% · 0 / 2 / 2 | -2.8% · 2 / 1 / 1 | -3.2% · 2 / 2 / 0 | +1.7% · 1 / 1 / 2 |

## 8. pendigits and letter

| variant | v2 | v1 | TabPFN v2 | B2 | v2 vs v1 | v2 vs TabPFN v2 | v2 vs B2 |
|---|---|---|---|---|---|---|---|
| pendigits_20nan | 0.3342 | 0.3332 | 0.3074 | 0.3207 | +0.3% (none) | +8.7% (worse) | +4.2% (worse) |
| pendigits_40nan | 0.4286 | 0.4285 | 0.4364 | 0.4138 | +0.0% (none) | -1.8% (better) | +3.6% (worse) |
| pendigits_60nan | 0.5780 | 0.5891 | 0.6041 | 0.5703 | -1.9% (better) | -4.3% (better) | +1.4% (worse) |
| pendigits_80nan | 0.8168 | 0.8353 | 0.8145 | 0.8164 | -2.2% (better) | +0.3% (none) | +0.0% (none) |
| letter_20nan | 0.4612 | 0.4592 | 0.4537 | 0.4495 | +0.4% (none) | +1.6% (worse) | +2.6% (worse) |
| letter_40nan | 0.5631 | 0.5597 | 0.5944 | 0.5530 | +0.6% (worse) | -5.3% (better) | +1.8% (worse) |
| letter_60nan | 0.7130 | 0.7214 | 0.7475 | 0.7107 | -1.2% (better) | -4.6% (better) | +0.3% (none) |
| letter_80nan | 0.8831 | 0.8911 | 0.8883 | 0.8849 | -0.9% (better) | -0.6% (better) | -0.2% (none) |

Ablation, each row against the one before (time on shared cards, indicative; the dedicated pass is separate):

| step | median gap | better / none / worse | summed hours |
|---|---|---|---|
| v1 | — | — | 10.3 |
| v1+row vs v1 | -0.7% | 5 / 7 / 4 | 11.2 |
| B2 vs v1+row | -0.2% | 5 / 11 / 0 | 9.4 |
| v2 vs B2 | +0.4% | 0 / 11 / 5 | 11.9 |
