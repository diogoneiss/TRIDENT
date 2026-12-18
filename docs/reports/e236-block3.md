<!-- Single read of E236 Block 3 (ticket imputation-protocol/118), run 2026-12-18 09:20 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e236_read.py 3` at commit 436b7b4; copied verbatim. -->

# E236 block 3: e236-b3-v2, e236-b3-v1

Gap = (A − B) / B of paired fold means (negative is A ahead, but positive for macro-F1); tally = variants whose Nadeau–Bengio 95% interval says better / none / worse for A; "ahead" in a test = the sign of the Wilcoxon signed-rank sum over the per-table mean gaps.

## 1. Coverage

- **v2** (`e236-b3-v2`): 24 / 24 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 5.6 h (indicative, shared cards).
- **v1** (`e236-b3-v1`): 24 / 24 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 5.0 h (indicative, shared cards).
- **TabPFN v2** offline CSVs: 24 / 24. Missing: none.
- **TabPFN mean/mode check** (CSV against each run's own, every mean/mode metric, rel tol 1e-6): every shared fold matches.
- Read on fewer than 15 fold pairs (v2 against v1, impute_score, NaN folds dropped): none.
- TabPFN's context is capped at 10,000 observed rows per column (`CONTEXT_ROWS`, src/training/tabpfn_baseline.py). A training fold is 4/5 of a table, so the cap can bind only on `letter` (20,000 rows, about 16,000 per fold), and there only at low rates (about 12,800 observed at 20nan, under 10,000 from 40nan on); `pendigits` (10,992 rows, about 8,800 per fold) and every block 1 table stay under it.

## 2. Calls

- v2 against v1: **refuted**, better / none / worse 1 / 5 / 2 of 8 paired (8 in the block); marf_60nan: 0 / 2 / 2, probit_60nan: 1 / 3 / 0
- v2 against bar: **supported**, better / none / worse 6 / 2 / 0 of 8 paired (8 in the block); marf_60nan: 2 / 2 / 0, probit_60nan: 4 / 0 / 0
- v2 against missForest: **supported**, better / none / worse 4 / 4 / 0 of 8 paired (8 in the block); marf_60nan: 2 / 2 / 0, probit_60nan: 2 / 2 / 0
- v2 against strong_live: **supported**, better / none / worse 4 / 4 / 0 of 8 paired (8 in the block); marf_60nan: 2 / 2 / 0, probit_60nan: 2 / 2 / 0
- v2 against TabPFN v2: **mixed**, better / none / worse 2 / 4 / 2 of 8 paired (8 in the block); marf_60nan: 0 / 2 / 2, probit_60nan: 2 / 2 / 0
- Rule: supported if better on at least half the variants and worse on at most one; refuted if worse > better; mixed otherwise. Pooled over MAR and MNAR, each family's tally beside.

## 3. Opponents (impute_score)

| A | B | tables | variants | median gap | Wilcoxon p | Holm p | call | better / none / worse |
|---|---|---|---|---|---|---|---|---|
| v2 | v1 | 4 | 8 | +0.6% | 0.25 | — | tally, above | 1 / 5 / 2 |
| v2 | bar | 4 | 8 | -3.5% | 0.125 | 0.5 | supported | 6 / 2 / 0 |
| v2 | missForest | 4 | 8 | -9.4% | 0.125 | 0.5 | supported | 4 / 4 / 0 |
| v2 | strong_live | 4 | 8 | -9.4% | 0.375 | 0.75 | supported | 4 / 4 / 0 |
| v2 | TabPFN v2 | 4 | 8 | +2.2% | 0.375 | 0.75 | mixed | 2 / 4 / 2 |
| v1 | bar | 4 | 8 | -5.0% | 0.125 | 0.5 | — | 5 / 3 / 0 |
| v1 | missForest | 4 | 8 | -10.7% | 0.125 | 0.5 | — | 4 / 3 / 1 |
| v1 | strong_live | 4 | 8 | -9.7% | 0.125 | 0.5 | — | 4 / 3 / 1 |
| v1 | TabPFN v2 | 4 | 8 | +1.0% | 0.375 | 0.5 | — | 2 / 4 / 2 |

Holm runs over the opponents other than v1, per A; v1's rows carry no call.

## 4. Panel, v2 against each

| metric | B | tables | variants | median gap | Wilcoxon p | better / none / worse |
|---|---|---|---|---|---|---|
| RMSE (z) | v1 | 4 | 8 | +0.6% | 0.25 | 1 / 5 / 2 |
| RMSE (z) | bar | 4 | 8 | -3.4% | 0.125 | 6 / 2 / 0 |
| RMSE (z) | missForest | 4 | 8 | -9.5% | 0.125 | 4 / 3 / 1 |
| RMSE (z) | strong_live | 4 | 8 | -9.5% | 0.375 | 4 / 3 / 1 |
| RMSE (z) | TabPFN v2 | 4 | 8 | +2.2% | 0.375 | 3 / 3 / 2 |
| MAE (z) | v1 | 4 | 8 | +1.2% | 0.125 | 0 / 6 / 2 |
| MAE (z) | bar | 4 | 8 | -4.5% | 0.125 | 5 / 2 / 1 |
| MAE (z) | missForest | 4 | 8 | -4.7% | 0.625 | 4 / 3 / 1 |
| MAE (z) | strong_live | 4 | 8 | -5.8% | 0.625 | 4 / 3 / 1 |
| MAE (z) | TabPFN v2 | 4 | 8 | +13.4% | 0.125 | 2 / 1 / 5 |
| dist_score | v1 | 4 | 8 | +3.4% | 0.125 | 0 / 8 / 0 |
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
| pendigits | 0.4634 | 0.4640 | 0.4987 | 0.5847 | 0.5847 | 0.4577 | +0.2% |
| letter | 0.6089 | 0.6042 | 0.6297 | 0.7432 | 0.7432 | 0.6097 | +0.9% |
| vehicle | 0.5611 | 0.5503 | 0.5841 | 0.5608 | 0.5494 | 0.5402 | +2.3% |
| biodeg | 0.8042 | 0.8058 | 0.8182 | 0.8065 | 0.8065 | 0.8159 | -0.1% |

RMSE (z):

| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | v2 vs v1 gap |
|---|---|---|---|---|---|---|---|
| pendigits | 0.5431 | 0.5438 | 0.5845 | 0.6853 | 0.6853 | 0.5366 | +0.2% |
| letter | 0.6914 | 0.6863 | 0.7152 | 0.8430 | 0.8430 | 0.6940 | +0.9% |
| vehicle | 0.7191 | 0.7055 | 0.7481 | 0.7180 | 0.7040 | 0.6934 | +2.5% |
| biodeg | 1.2367 | 1.2410 | 1.2584 | 1.2325 | 1.2325 | 1.2555 | -0.1% |

MAE (z):

| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | v2 vs v1 gap |
|---|---|---|---|---|---|---|---|
| pendigits | 0.3706 | 0.3686 | 0.3975 | 0.4369 | 0.4369 | 0.3457 | +0.8% |
| letter | 0.4951 | 0.4910 | 0.5155 | 0.5875 | 0.5875 | 0.4803 | +1.0% |
| vehicle | 0.4179 | 0.4094 | 0.4412 | 0.3988 | 0.4065 | 0.3668 | +2.2% |
| biodeg | 0.4634 | 0.4632 | 0.4981 | 0.4395 | 0.4395 | 0.3885 | +1.3% |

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
| pendigits | 0.1654 | 0.1638 | — | — | — | — | +2.0% |
| letter | 0.2910 | 0.2851 | — | — | — | — | +2.3% |
| vehicle | 0.2432 | 0.2320 | — | — | — | — | +4.5% |
| biodeg | 0.4416 | 0.4282 | — | — | — | — | +4.6% |

## 6. MAR (marf_60nan) and MNAR (probit_60nan): median gap · better / none / worse (descriptive)

|  | marf_60nan | probit_60nan |
|---|---|---|
| v2 vs v1 | +2.0% · 0 / 2 / 2 | -0.5% · 1 / 3 / 0 |
| v2 vs bar | -2.4% · 2 / 2 / 0 | -4.5% · 4 / 0 / 0 |
| v2 vs missForest | -10.4% · 2 / 2 / 0 | -7.0% · 2 / 2 / 0 |
| v2 vs strong_live | -10.4% · 2 / 2 / 0 | -7.0% · 2 / 2 / 0 |
| v2 vs TabPFN v2 | +7.1% · 0 / 2 / 2 | -3.5% · 2 / 2 / 0 |
