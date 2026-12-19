<!-- E237's descriptive addendum (ticket imputation-protocol/119), run 2026-12-19 06:46 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e236_baselines.py --e237` at 77dd5d5; copied verbatim. -->

E237 (ticket imputation-protocol/119), descriptive, no call: B2 beside E236's v2 and v1 against each classical baseline on Block 1.

# E237 block 1: B2, v2 and v1 against each classical baseline (descriptive)

Computed with `uv run --python 3.11 python -B scripts/explore/e236_baselines.py > docs/reports/e236-block1-baselines.md` on the committed reader (`scripts/explore/e236_read.py` as of eca4973), reading only `e236-b1-v2` and `e236-b1-v1` and `e237-b1-b2`. Same definitions as [the Block 1 read](e236-block1.md): gap = (A − B) / B of paired fold means (negative is A ahead); median gap = median over tables of the per-table mean gap; Wilcoxon p = two-sided signed-rank test over those per-table means, **unadjusted and descriptive** (no Holm, no call: the 16 comparisons against the eight other single baselines are new; the missForest, bar and strong_live rows repeat the Block 1 read's, whose Holm p and calls stand there); tally = variants whose Nadeau–Bengio 95% interval on the fold differences says better / none / worse for A. Each baseline is read from the arm's own run, on the same (seed, fold); bar and strong_live are chosen per run on its impute_score CV mean (`report_common.opponent`).

## Coverage and checks

- **v2** (`e236-b1-v2`): 144 / 144 runs, population induced; **v1** (`e236-b1-v1`): 144 / 144 runs, population induced; **B2** (`e237-b1-b2`): 144 / 144 runs, population induced.
- Baselines logged: mean_mode, kNN5, kNN10, HGB, LightGBM (`lgbm`), missForest, ICE, softImpute, condexp; the runs name LightGBM `lgbm`. An em dash means a baseline not logged on any paired fold (tables then counts the tables it was read on).
- **Reproduction check, passed:** the bar, strong_live and missForest rows below (median gap, Wilcoxon p, better / none / worse, tables, variants) equal section 3 of docs/reports/e236-block1.md for both arms, and the matrix's v2, v1 and missForest columns equal its section 5 impute_score table, cell for cell. missForest is the check on this script's own per-baseline columns; bar and strong_live go through the reader's.
- Same baseline values in both arms' runs: every baseline, every shared (variant, seed, fold) (max |difference| < 1e-9), so the matrix's baseline columns, read from v2's runs, hold for v1's folds too.

## Against each baseline (impute_score)

| A | B | tables | variants | median gap | Wilcoxon p (unadjusted) | better / none / worse |
|---|---|---|---|---|---|---|
| v2 | mean_mode | 12 | 48 | -21.1% | 0.000977 | 38 / 7 / 3 |
| v2 | kNN5 | 12 | 48 | -16.9% | 0.000488 | 43 / 5 / 0 |
| v2 | kNN10 | 12 | 48 | -12.6% | 0.000488 | 42 / 6 / 0 |
| v2 | HGB | 12 | 48 | -7.0% | 0.000977 | 37 / 10 / 1 |
| v2 | LightGBM (`lgbm`) | 12 | 48 | -6.5% | 0.000977 | 36 / 10 / 2 |
| v2 | missForest | 12 | 48 | -6.8% | 0.00928 | 28 / 16 / 4 |
| v2 | ICE | 12 | 48 | -4.8% | 0.00146 | 32 / 13 / 3 |
| v2 | softImpute | 12 | 48 | -17.2% | 0.000488 | 40 / 6 / 2 |
| v2 | condexp | 12 | 48 | -7.7% | 0.000977 | 31 / 12 / 5 |
| v2 | bar | 12 | 48 | -5.3% | 0.00244 | 30 / 13 / 5 |
| v2 | strong_live | 12 | 48 | -0.8% | 0.233 | 15 / 22 / 11 |
| v1 | mean_mode | 12 | 48 | -18.9% | 0.000977 | 35 / 10 / 3 |
| v1 | kNN5 | 12 | 48 | -16.5% | 0.000488 | 42 / 6 / 0 |
| v1 | kNN10 | 12 | 48 | -12.2% | 0.000488 | 36 / 11 / 1 |
| v1 | HGB | 12 | 48 | -6.6% | 0.00146 | 33 / 12 / 3 |
| v1 | LightGBM (`lgbm`) | 12 | 48 | -5.8% | 0.00146 | 33 / 12 / 3 |
| v1 | missForest | 12 | 48 | -4.9% | 0.00928 | 28 / 13 / 7 |
| v1 | ICE | 12 | 48 | -4.2% | 0.000488 | 28 / 20 / 0 |
| v1 | softImpute | 12 | 48 | -17.4% | 0.000488 | 37 / 9 / 2 |
| v1 | condexp | 12 | 48 | -7.6% | 0.000977 | 32 / 9 / 7 |
| v1 | bar | 12 | 48 | -3.7% | 0.00928 | 23 / 19 / 6 |
| v1 | strong_live | 12 | 48 | -0.8% | 0.47 | 17 / 20 / 11 |
| B2 | mean_mode | 12 | 48 | -21.1% | 0.000977 | 36 / 9 / 3 |
| B2 | kNN5 | 12 | 48 | -16.5% | 0.000488 | 44 / 4 / 0 |
| B2 | kNN10 | 12 | 48 | -12.2% | 0.000488 | 40 / 7 / 1 |
| B2 | HGB | 12 | 48 | -7.0% | 0.000977 | 36 / 9 / 3 |
| B2 | LightGBM (`lgbm`) | 12 | 48 | -6.6% | 0.000977 | 36 / 9 / 3 |
| B2 | missForest | 12 | 48 | -7.0% | 0.0161 | 26 / 17 / 5 |
| B2 | ICE | 12 | 48 | -4.0% | 0.00146 | 31 / 14 / 3 |
| B2 | softImpute | 12 | 48 | -17.3% | 0.000488 | 38 / 7 / 3 |
| B2 | condexp | 12 | 48 | -7.2% | 0.00146 | 32 / 9 / 7 |
| B2 | bar | 12 | 48 | -5.2% | 0.00488 | 29 / 13 / 6 |
| B2 | strong_live | 12 | 48 | -0.7% | 0.266 | 17 / 18 / 13 |

bar = the best weak baseline per run (mean_mode, kNN5, kNN10, HGB, LightGBM); strong_live = the best of missForest, ICE, softImpute and condexp per run. Descriptive: no p here supports a claim.

## Per table, impute_score

Mean over the 4 rates of paired means: v2 and v1 on the folds they share, each baseline from v2's runs on v2's folds. `*` = read on fewer levels, or fewer than 15 fold pairs on a level.

| table | v2 | v1 | mean_mode | kNN5 | kNN10 | HGB | LightGBM (`lgbm`) | missForest | ICE | softImpute | condexp | B2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes | 1.0216 | 1.0155 | 1.0000 | 1.1020 | 1.0536 | 1.1197 | 1.1175 | 1.1071 | 1.0261 | 1.3166 | 1.0678 | 1.0165 |
| wall-robot-navigation | 0.7038 | 0.7452 | 1.0000 | 0.7960 | 0.7744 | 0.7487 | 0.7488 | 0.7852 | 0.9115 | 1.0384 | 0.8679 | 0.6996 |
| tic-tac-toe | 0.8992 | 0.9062 | 1.0000 | 1.0745 | 1.0164 | 0.9751 | 0.9549 | 1.0139 | 0.9391 | 1.0000 | 1.0000 | 0.9040 |
| mfeat-zernike | 0.5065 | 0.5019 | 1.0000 | 0.6969 | 0.6740 | 0.5701 | 0.5700 | 0.5152 | 0.6021 | 0.6518 | 0.5428 | 0.5120 |
| segment | 0.6512 | 0.6663 | 1.0000 | 0.8478 | 0.8170 | 0.6910 | 0.6904 | 0.6619 | 0.7575 | 0.8490 | 0.7143 | 0.6533 |
| cmc | 0.9565 | 0.9607 | 1.0000 | 1.0788 | 1.0284 | 1.0325 | 1.0268 | 1.0185 | 0.9860 | 0.9871 | 0.9832 | 0.9565 |
| steel-plates-fault | 0.6171 | 0.6363 | 1.0000 | 0.8006 | 0.7706 | 0.6630 | 0.6642 | 0.6694 | 0.7410 | 0.8137 | 0.7074 | 0.6194 |
| wdbc | 0.6313 | 0.6279 | 1.0000 | 0.7644 | 0.7471 | 0.7076 | 0.7115 | 0.6142 | 0.6348 | 0.6873 | 0.6785 | 0.6340 |
| texture | 0.1802 | 0.1782 | 1.0000 | 0.3421 | 0.3226 | 0.2639 | 0.2632 | 0.2419 | 0.3455 | 0.3302 | 0.2642 | 0.1785 |
| churn | 0.8749 | 0.8761 | 1.0000 | 1.0565 | 1.0092 | 0.9340 | 0.9327 | 0.9553 | 0.9064 | 1.0116 | 0.8959 | 0.8790 |
| diabetes | 0.9560 | 0.9579 | 1.0000 | 1.0235 | 0.9834 | 1.0025 | 1.0015 | 0.9800 | 1.0111 | 1.0711 | 0.9447 | 0.9680 |
| splice | 0.9502 | 0.9574 | 1.0000 | 0.9652 | 0.9650 | 0.9398 | 0.9386 | 0.9304 | 0.9823 | 1.0000 | 1.0000 | 0.9539 |

B2's column: its mean on the folds it shares with v2 (all, when both are complete).
