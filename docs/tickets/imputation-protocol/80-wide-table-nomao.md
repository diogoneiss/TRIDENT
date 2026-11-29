# Does the default's standing on a wide table repeat on `nomao`? (E191, T68; pre-registered 2026-11-27 00:25 GMT-3)

## Why

E190 ([ticket 79](79-wide-table-standing.md)) read the imputation default on `gas-drift`, the development table of
the two wide tables a reviewer asked for: better than the bar's best baseline on 4 of 4 levels of gaps. One table
is not a claim about wide tables. `nomao` (OpenML 1486; 34,465 rows, 89 numerical and 29 categorical features, 2
classes, every row kept) is the confirmation table: nothing is tuned or chosen on it, and reading the unchanged
default there chooses nothing.

The user's go: 2026-11-26, "vamos no 1", to my proposal of the same day (the same study on `nomao`, 12 cells,
about 55 h, one cell at a time).

- **Hypothesis:** E190's reading repeats: on `nomao` the default decoder's fills are better than the best baseline
  of the bar's at every level of gaps.

## Design and rule (fixed before the first cell)

Ticket 79's, on the other table. Restated in full:

- **Table:** `nomao` as committed in `5d23f15`; variants `nomao_20nan`, `_40nan`, `_60nan`, `_80nan`, MCAR gaps cut
  by `generate_splits.py`'s `inject_nans` with its seeds (`datasets/build_wide_tables.py`).
- **Arm:** `K`, the imputation defaults of the checkout with no other flag. The baselines are scored by the run
  itself on the same cells.
- **Cells:** 4 variants × seeds 42/7/13, five folds each: 12 runs. These seeds have never run on this table.
- **Population and readout:** the induced cells; the default's output, which is the run's headline
  `impute/induced/impute_score` (calibrated from 40nan up by ADR 0027, the uncalibrated output at 20nan).
- **Primary:** per variant, the decoder's `impute_score` minus the bar's best baseline's
  (`report_common.opponent(frame, "bar")`: the best of mean/mode, kNN-5, kNN-10, HGB and LightGBM, chosen once per
  run on its cross-validation mean), paired per (seed, fold), 15 replicates. Called by `report_common.verdict`:
  **better** (or **worse**) when the plain 95% t interval of the pooled fold differences lies below (above) zero and
  every seed's mean difference agrees in sign; **equivalent** when neither holds and the interval lies within 1% of
  the opponent's mean score; otherwise no difference.
- **Study-level call:** **supported** with "better" on all four variants (E190's reading replicated on the second
  table), **refuted** with "better" on none, **mixed** otherwise.
- **Secondary, from E190's descriptive reading (same rule, no study-level call):** per variant, the decoder's
  `mae_num_z` minus missForest's on the same cells, margin 1% of missForest's mean. On `gas-drift` missForest had
  the lower mean absolute error at 20, 40 and 60nan and the decoder at 80nan, untested. Stated before the first
  cell: I expect the same pattern here. It covers the 89 numerical columns only.
- **Beside it, same rule, no study-level call:** the decoder's `impute_score` against the strong tier the runs log
  (`report_common.opponent(frame, "strong_live")`: the best of missForest, ICE, the conditional expectation and
  SoftImpute; ADR 0021).
- **Descriptive:** every scored imputer's mean `impute_score`, `rmse_num_z`, `mae_num_z`, `acc_cat` and
  `macro_f1_cat` per variant; the mean fill's `rmse_num_z` per fold; wall time per cell.
- **What this cannot say:** TabPFN v2 is not in it (the table is over its 10,000-row limit; how to cap it is the
  user's decision), so "strong tier" is only what the runs log. MCAR only, one seed set. 27 of the 29 categorical
  columns take three values, and whether one of them encodes "missing" in the original data was not checked. With
  E190 this makes two wide tables, both numerical or mostly numerical.
- **What follows:** no default change and no ADR either way.
- **Read once, only with all 12 runs done,** by
  `WIDE_TABLE=nomao QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/wide_table_report.py`,
  which refuses a missing cell. The report is E190's with the table taken from `WIDE_TABLE`, the secondary above and
  the two categorical means added; the additions were tested with `--check` on two old `credit-g` runs from the
  store (20nan, uncalibrated, and 40nan, calibrated), never on a `nomao` cell.

## Prior looks

- **One cell on `nomao_40nan`, seed 3131** (the cost test, 2026-11-24 14:03 to 18:39 GMT-3, off the store, alone on
  gorgona8's GPU, 4 h 36): decoder's induced `impute_score` 0.155 against the best baseline's 0.241 (HGB), lower on
  5 of 5 folds. The roles of the two tables (the user's decision, 2026-11-25) were set after that cell. Nothing was
  run at 20, 60 or 80nan, and nothing on seeds 42, 7 or 13.
- **E190 itself,** on the other table, is why the hypothesis and the secondary are worded as they are.

## Run

- Runner `scripts/experiments/wide_table_run.py` with `WIDE_TABLE=nomao`, through `c15_queue.sh`. Tracked in
  MLflow on the leader (gorgona8): tag `experiment = wide-table-nomao-2026-11-27`, arm `K`.
- **gorgona8, one cell at a time:** the cost test saw 20 GB of the 24 GB card during scoring. State directory
  `/scratch2/diogoneiss/trident-2026-11-27-wide-nomao`. Seed by seed (42, then 7, then 13), each through its four
  levels, 16 threads a cell (`QUEUE_THREADS`, new in `c15_queue.sh`; E190's cells had 2).
- **medusa1, one cell at a time on GPU 1 until 2026-11-27 10:00 GMT-3** (the user's instruction of 2026-11-27,
  "voce pode colocar uma celula na medusa para acelerar tambem, rode algo la ate as 10h de amanha. a gpu 1 cabe +1
  com folga"): seed 13 from 20nan upward, as many cells as end by 10:00; no cell is started that cannot, and one
  still running at 10:00 is interrupted and rerun on gorgona8. State directory
  `/scratch/diogoneiss/trident-2026-11-27-wide-nomao`; a finished cell's run directory is copied into gorgona8's
  state directory, where the report reads it and gorgona8's seed-13 queue skips it. This splits seed 13 between the
  machines cell by cell, on the user's instruction; ADR 0035 covers a split by seed, not this one. Every comparison
  the study reads is within one run, so within one machine, and the runs carry the `host` tag. medusa1's variants are built by the same
  script and compared by hash before its first cell.
- A cell that fails for memory is rerun on gorgona8 alone, and the failure is recorded here.

## Outcome (read once 2026-11-29 00:51 GMT-3; written 2026-11-29 00:57 GMT-3)

**Supported by the registered rule, and not a clean repeat of E190.** The default's output is "better" than the
bar's best baseline on all four variants. At 20 and 40nan the difference is large. At 60 and 80nan the numerical
half of the score is degenerate (every method, the mean fill included, has the same squared error to three
figures), the differences are small, and the 80nan call holds by an upper end of −0.000029.

| variant | decoder | bar's best | decoder − bar [95%] | by seed (42, 7, 13) | call |
|---|---|---|---|---|---|
| `nomao_20nan` | 0.1182 | 0.1890 | −0.0708 [−0.1001, −0.0415] | −0.0686, −0.0716, −0.0723 | better |
| `nomao_40nan` | 0.1576 | 0.2479 | −0.0903 [−0.1184, −0.0622] | −0.0935, −0.0936, −0.0838 | better |
| `nomao_60nan` | 0.7339 | 0.7400 | −0.0061 [−0.0109, −0.0013] | −0.0039, −0.0105, −0.0039 | better |
| `nomao_80nan` | 0.7796 | 0.7871 | −0.0076 [−0.0151, −0.0000] | −0.0043, −0.0140, −0.0044 | better |

Induced `impute_score`, lower is better, 15 fold pairs per variant. The bar's best is HGB or LightGBM by run at 20
and 40nan, HGB at 60nan, LightGBM at 80nan. The 20nan readout is the uncalibrated output (ADR 0027 calibrates from
40nan up).

- **60 and 80nan do not measure what E190 measured.** The means of `rmse_num_z` run from 41.40 to 41.46 at 60nan
  and from 51.38 to 51.42 at 80nan for all ten imputers, and the mean fill's `rmse_num_z` per fold runs from 0.96 to
  60.6 and to 75.1. The cause is in the post hoc section below: a near-constant column whose scale collapses, so
  that one to three scored cells sit 21,000 standard deviations out and carry the whole squared error for every
  method alike.
- **What the 60 and 80nan differences rest on.** `impute_score` weights the numerical ratio and the categorical
  ratio by their shares of the scored cells (`src/training/imputation_metrics.py`), 75.4% numerical here. Split
  by script, post hoc, with the recomposed score equal to the logged one in every fold: in the 14 collapsed folds
  the decoder-minus-bar difference is −0.0039 at 60nan, of which the numerical part is +0.00005 and the categorical
  part −0.0039; at 80nan −0.0041, numerical +0.0001 (above zero in all 14, so slightly against the decoder) and
  categorical −0.0042. The decoder's `acc_cat` is 0.9845 against HGB's 0.9804 at 60nan and 0.9472 against
  LightGBM's 0.9429 at 80nan. The 15th fold (seed 7, fold 3) holds none of those cells and reads −0.0372 at 60nan
  and −0.0566 at 80nan, nearly all of it numerical (−0.0338 and −0.0543). The fold differences are below zero in
  15 of 15 folds at both levels. For comparison, at 20 and 40nan the numerical part is −0.0685 and −0.0870 and the
  categorical part −0.0023 and −0.0033.
- **The 80nan interval, unrounded:** mean −0.007570, [−0.015112, −0.000029]. The 4 of 4 hinges on it, and nothing
  here is corrected for the four variants.
- **E190's "by more as the gaps grow" did not repeat as scored:** −0.071 and −0.090, then −0.006 and −0.008.
- **20 and 40nan are not degenerate, but the size of the lead there leans on the same eight rows** (post hoc). The
  mean fill's `rmse_num_z` is 0.94 to 1.05 in every fold. In the folds with no scored cell beyond 20 standard
  deviations the difference is −0.0231 at 20nan (6 folds) and −0.0329 at 40nan (5 folds); in the folds with one or
  more it is −0.1026 (9 folds) and −0.1190 (10 folds). Below zero in 15 of 15 folds at both levels.
- **Secondary, the decoder's `mae_num_z` minus missForest's (same rule, no study-level call):**
  - 20nan +0.0055 [+0.0047, +0.0063], worse: missForest is ahead (0.0410 against 0.0465).
  - 40nan −0.0193 [−0.0207, −0.0180], better (0.0592 against 0.0785).
  - 60nan −0.0542 [−0.0563, −0.0521], better (0.1829 against 0.2371).
  - 80nan −0.0960 [−0.1005, −0.0914], better (0.3181 against 0.4141).
  - The stated expectation (missForest ahead at 20, 40 and 60nan) held at 20nan only.
  - Post hoc: the difference is about the same in the folds with and without an extreme cell at every level, so
    the cells 21,000 standard deviations out do not make it. They do inflate the level: they add 0.092 to the
    decoder's `mae_num_z` at 60nan and 0.140 at 80nan (0.0953 and 0.1858 on the other 83 columns alone).
  - A limit on the 60 and 80nan lines: the collapsed column's ordinary cells (1.0 against 0.999758, about 5
    standard deviations apart at that scale) are scored in every fold, the clean one included. They add 0.002 and
    0.005 to the decoder's `mae_num_z`; missForest's error on them is unknown, since the runs keep per-cell fills
    for the decoder only. 40nan is the only level without a collapsed column where the decoder is ahead.
  - Descriptive, no call: the decoder has the lowest mean `mae_num_z` of the ten imputers at 40, 60 and 80nan; at
    20nan missForest, LightGBM and HGB are below it.
- **Beside it, the strong tier the runs log (no study-level call), "better" at every level:** 20nan −0.0428
  [−0.0505, −0.0351] against 0.1610 (ICE or missForest by run); 40nan −0.1202 [−0.1438, −0.0966] against 0.2777 (ICE
  or missForest by run); 60nan −0.0389 [−0.0555, −0.0223] against ICE's 0.7728; 80nan −0.0750 [−0.1064, −0.0435]
  against ICE's 0.8546. The 60 and 80nan lines carry the same degeneracy.
- **Categorical columns (descriptive means, no call):** the decoder has the highest `acc_cat` and `macro_f1_cat` at
  every level (`macro_f1_cat` 0.9927, 0.9810, 0.9500, 0.8460 against the next best's 0.9728, 0.9317, 0.8791, 0.8079).
- **Runs:** 12 `FINISHED` parent runs under `experiment = wide-table-nomao-2026-11-27` (and their 12 mirrors), none
  failed: 10 on gorgona8 and 2 on medusa1 (`host = medusa`). First cell started 2026-11-27 00:28 GMT-3, last ended
  2026-11-28 21:00 GMT-3. Wall time 4.12 to 4.96 h per cell on gorgona8 (one at a time, 16 threads); medusa1's two
  cells took 3.74 and 3.60 h by its own `progress.log`, which is why the printout's last line lists ten.
- **Deviations:** none of design, rule or margin. medusa1 ran `nomao_20nan` and `nomao_40nan` on seed 13 on its GPU
  1 (2026-11-27 00:29 to 04:13 and 04:18 to 07:54 GMT-3; the cell peaked at 20.7 GB, the card at 25.1 of 32.6 GB);
  no third cell was started, since it could not end by 10:00. Both run directories were copied into gorgona8's
  state before its seed-13 queue started, with equal checksums. The read came 3 h 51 after the last cell: the
  watcher that should have reported the queue's end matched its own command line and never fired.

### Post hoc, after the read (not registered; descriptive)

- **The columns.** `V81` to `V86` each take three values: 1.0 in 33,104 rows, 0.999758 in 1,353 and 0.0 in 8, and
  the eight rows are the same in all six columns.
- **The scale.** A run standardises each numerical column once, on the variant's observed cells
  (`src/training/data.py`), before the folds are cut. In `nomao_60nan` every zero of `V85` is hidden, so its
  observed cells are 1.0 and 0.999758 and its standard deviation is 4.72e-05; a hidden zero then sits at −21,206
  standard deviations, and every method fills about 1. In `nomao_80nan` the same happens to `V82` (4.57e-05) and
  `V86` (4.74e-05); `V82`'s hidden zero sits at −21,893. Elsewhere those columns' standard deviations are 0.009 to
  0.021.
- **The folds.** 24 scored cells beyond 1,000 standard deviations over the 15 folds at 60nan (8 cells in each
  seed's folds) and 48 at 80nan. 14 of 15 folds hold at least one. There `V85` holds 100.0% of the decoder's
  squared error at 60nan; at 80nan `V82` holds 51.9% and the six columns together 100.0%. Seed 7's fold 3 holds
  none at either level.
- **At 20 and 40nan** no column lost all its zeros, and a hidden zero sits 54 to 72 standard deviations out. In
  `nomao_40nan`, seed 13, fold 2, one `V84` cell at −71.9 holds 33% of the decoder's squared error.
- These were computed by four scratch scripts from the runs' per-cell files (`imputation_fold_<n>_cells.csv`) and
  `raw_fold_metrics.csv` in the state directory; the scripts are not committed, and their printouts are below.

**What this does not say.**
- That the default imputes numbers better than the bar at 60 and 80nan on `nomao`: by squared error nothing can be
  told apart there, and "better" at those two levels is a statement about the 29 categorical columns and one fold.
  The absolute-error secondary, against missForest only, does favour the decoder at both.
- Nothing was fixed: no row or column dropped, no rerun, no other primary. `nomao` is the confirmation table, and
  any of those would be chosen on it after seeing this result. Whether `nomao` gets a declared rule, as `gas-drift`
  got its row rule, is the user's decision and a new pre-registered study.
- Whether other tables' 60 and 80nan variants carry a collapsed column was not checked.
- TabPFN v2 is not in it. MCAR only, one seed set. With E190: two wide tables, the sign repeats at every level,
  the growth with the gaps does not as scored.
- No default change and no ADR.

**The printout, unedited** (`wide_table_report.py`, stdout and stderr, exit 0; nothing omitted):

```
nomao_20nan: decoder 0.1182 over 15 folds
  decoder - bar (0.1890, best by run: ['hgb', 'lgbm']): -0.0708 [-0.1001, -0.0415], by seed -0.0686, -0.0716, -0.0723 -> better
  decoder - strong_live (0.1610, best by run: ['ice', 'missforest']): -0.0428 [-0.0505, -0.0351], by seed -0.0434, -0.0425, -0.0425 -> better
  mae_num_z, decoder - missforest: +0.0055 [+0.0047, +0.0063], by seed +0.0049, +0.0054, +0.0061 -> worse
  mean impute_score: decoder 0.1182, missforest 0.1659, hgb 0.1893, lgbm 0.1910, knn5 0.2943, knn10 0.3171, condexp 0.4361, ice 0.4739, softimpute 0.5248, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1533, missforest 0.2053, lgbm 0.2417, hgb 0.2466, condexp 0.2489, knn5 0.3402, knn10 0.3648, softimpute 0.3651, ice 0.6085, mean_mode 0.9874
  mean mae_num_z: missforest 0.0410, lgbm 0.0426, hgb 0.0427, decoder 0.0465, condexp 0.1002, knn5 0.1005, ice 0.1073, knn10 0.1091, softimpute 0.1616, mean_mode 0.4923
  mean acc_cat: mean_mode 0.7414, condexp 0.7414, softimpute 0.7414, knn10 0.9591, knn5 0.9638, missforest 0.9897, ice 0.9915, lgbm 0.9918, hgb 0.9973, decoder 0.9989
  mean macro_f1_cat: mean_mode 0.3124, condexp 0.3124, softimpute 0.3124, knn10 0.8810, knn5 0.8995, hgb 0.9389, lgbm 0.9417, ice 0.9715, missforest 0.9728, decoder 0.9927
  mean fill's rmse_num_z per fold: 0.9406 to 1.0465
nomao_40nan: decoder 0.1576 over 15 folds
  decoder - bar (0.2479, best by run: ['hgb', 'lgbm']): -0.0903 [-0.1184, -0.0622], by seed -0.0935, -0.0936, -0.0838 -> better
  decoder - strong_live (0.2777, best by run: ['ice', 'missforest']): -0.1202 [-0.1438, -0.0966], by seed -0.1373, -0.1083, -0.1149 -> better
  mae_num_z, decoder - missforest: -0.0193 [-0.0207, -0.0180], by seed -0.0192, -0.0194, -0.0194 -> better
  mean impute_score: decoder 0.1576, hgb 0.2479, lgbm 0.2505, missforest 0.2927, knn5 0.4432, knn10 0.4449, ice 0.4736, condexp 0.4951, softimpute 0.5418, mean_mode 1.0000
  mean rmse_num_z: decoder 0.2025, hgb 0.3198, lgbm 0.3210, condexp 0.3295, missforest 0.3375, softimpute 0.3910, knn10 0.5194, knn5 0.5201, ice 0.5933, mean_mode 0.9967
  mean mae_num_z: decoder 0.0592, lgbm 0.0669, hgb 0.0671, missforest 0.0785, ice 0.1286, condexp 0.1356, knn5 0.1524, knn10 0.1576, softimpute 0.1583, mean_mode 0.4945
  mean acc_cat: mean_mode 0.7408, condexp 0.7408, softimpute 0.7408, knn10 0.9448, knn5 0.9471, missforest 0.9603, ice 0.9782, lgbm 0.9906, hgb 0.9923, decoder 0.9955
  mean macro_f1_cat: mean_mode 0.3033, condexp 0.3033, softimpute 0.3033, knn10 0.8040, knn5 0.8223, missforest 0.9040, lgbm 0.9048, hgb 0.9048, ice 0.9317, decoder 0.9810
  mean fill's rmse_num_z per fold: 0.9505 to 1.0474
nomao_60nan: decoder 0.7339 over 15 folds
  decoder - bar (0.7400, best by run: ['hgb']): -0.0061 [-0.0109, -0.0013], by seed -0.0039, -0.0105, -0.0039 -> better
  decoder - strong_live (0.7728, best by run: ['ice']): -0.0389 [-0.0555, -0.0223], by seed -0.0316, -0.0546, -0.0305 -> better
  mae_num_z, decoder - missforest: -0.0542 [-0.0563, -0.0521], by seed -0.0546, -0.0549, -0.0532 -> better
  mean impute_score: decoder 0.7339, hgb 0.7400, lgbm 0.7426, ice 0.7728, missforest 0.8109, knn10 0.8354, knn5 0.8458, condexp 0.9729, softimpute 0.9787, mean_mode 1.0000
  mean rmse_num_z: hgb 41.3981, decoder 41.3983, lgbm 41.3987, missforest 41.4067, ice 41.4069, condexp 41.4097, softimpute 41.4162, knn10 41.4320, knn5 41.4340, mean_mode 41.4556
  mean mae_num_z: decoder 0.1829, lgbm 0.2109, hgb 0.2113, missforest 0.2371, ice 0.2539, condexp 0.2915, softimpute 0.3186, knn10 0.3689, knn5 0.3772, mean_mode 0.5915
  mean acc_cat: mean_mode 0.7404, condexp 0.7404, softimpute 0.7404, knn5 0.8895, knn10 0.8990, missforest 0.9114, ice 0.9517, lgbm 0.9782, hgb 0.9804, decoder 0.9845
  mean macro_f1_cat: mean_mode 0.3013, condexp 0.3013, softimpute 0.3013, knn10 0.6707, knn5 0.6745, missforest 0.8028, lgbm 0.8713, hgb 0.8785, ice 0.8791, decoder 0.9500
  mean fill's rmse_num_z per fold: 0.9560 to 60.5996
nomao_80nan: decoder 0.7796 over 15 folds
  decoder - bar (0.7871, best by run: ['lgbm']): -0.0076 [-0.0151, -0.0000], by seed -0.0043, -0.0140, -0.0044 -> better
  decoder - strong_live (0.8546, best by run: ['ice']): -0.0750 [-0.1064, -0.0435], by seed -0.0599, -0.1042, -0.0609 -> better
  mae_num_z, decoder - missforest: -0.0960 [-0.1005, -0.0914], by seed -0.0975, -0.0943, -0.0960 -> better
  mean impute_score: decoder 0.7796, lgbm 0.7871, hgb 0.7919, ice 0.8546, missforest 0.8929, knn10 0.9590, knn5 0.9731, condexp 0.9825, softimpute 0.9892, mean_mode 1.0000
  mean rmse_num_z: hgb 51.3815, lgbm 51.3817, decoder 51.3844, missforest 51.3946, condexp 51.3953, ice 51.4011, softimpute 51.4014, knn10 51.4213, mean_mode 51.4240, knn5 51.4248
  mean mae_num_z: decoder 0.3181, hgb 0.3917, lgbm 0.3924, missforest 0.4141, condexp 0.4473, ice 0.5172, softimpute 0.5207, knn10 0.6395, mean_mode 0.6444, knn5 0.6581
  mean acc_cat: mean_mode 0.7406, condexp 0.7406, softimpute 0.7406, knn5 0.7696, knn10 0.7821, missforest 0.8373, ice 0.8834, hgb 0.9377, lgbm 0.9429, decoder 0.9472
  mean macro_f1_cat: mean_mode 0.2996, condexp 0.2996, softimpute 0.2996, knn10 0.4115, knn5 0.4210, missforest 0.6547, ice 0.7227, hgb 0.7921, lgbm 0.8079, decoder 0.8460
  mean fill's rmse_num_z per fold: 0.9591 to 75.1420
AGAINST THE BAR over 4 variants: better 4 / no difference 0 / worse 0 (fold-pair t, seed agreement) -> supported
wall time per cell, hours (from progress.log): K_nomao_20nan_s42 4.26, K_nomao_40nan_s42 4.34, K_nomao_60nan_s42 4.22, K_nomao_80nan_s42 4.87, K_nomao_20nan_s7 4.12, K_nomao_40nan_s7 4.35, K_nomao_60nan_s7 4.21, K_nomao_80nan_s7 4.95, K_nomao_60nan_s13 4.25, K_nomao_80nan_s13 4.96
```

**Post hoc printouts, unedited.** Per fold: the mean fill's and the decoder's `rmse_num_z`, the column holding most
of the decoder's squared error, its worst cell, that column's scale, the scored cells beyond 20 standard deviations,
and the two fold differences.

```
20nan s42 f1: mean-fill rmse    1.040 | decoder rmse    0.159 | top column V114 holds   6.7% of decoder sq. error, top 6  32.1% | worst cell z        1.1 raw 0.777778 filled 0.496 | V114 scale 1.24e-01 | cells |z|>20: 4 of 122493 | decoder-bar(hgb) -0.1686 | mae dec-mF +0.0049
20nan s42 f2: mean-fill rmse    1.003 | decoder rmse    0.153 | top column V110 holds   7.1% of decoder sq. error, top 6  34.0% | worst cell z        1.6 raw 0.833333 filled 0.545 | V110 scale 1.38e-01 | cells |z|>20: 2 of 123241 | decoder-bar(hgb) -0.0673 | mae dec-mF +0.0039
20nan s42 f3: mean-fill rmse    0.950 | decoder rmse    0.147 | top column V114 holds   8.0% of decoder sq. error, top 6  38.0% | worst cell z        1.1 raw 0.777778 filled 0.476 | V114 scale 1.24e-01 | cells |z|>20: 0 of 122365 | decoder-bar(hgb) -0.0084 | mae dec-mF +0.0070
20nan s42 f4: mean-fill rmse    0.980 | decoder rmse    0.149 | top column V110 holds   7.7% of decoder sq. error, top 6  36.7% | worst cell z        2.0 raw 0.888889 filled 0.576 | V110 scale 1.38e-01 | cells |z|>20: 1 of 122427 | decoder-bar(hgb) -0.0599 | mae dec-mF +0.0033
20nan s42 f5: mean-fill rmse    0.964 | decoder rmse    0.154 | top column V110 holds   8.2% of decoder sq. error, top 6  36.7% | worst cell z        1.2 raw 0.777778 filled 0.47 | V110 scale 1.38e-01 | cells |z|>20: 0 of 122951 | decoder-bar(hgb) -0.0387 | mae dec-mF +0.0054
20nan s7 f1: mean-fill rmse    0.979 | decoder rmse    0.155 | top column V110 holds   8.7% of decoder sq. error, top 6  36.6% | worst cell z       -3.2 raw 0.166667 filled 0.493 | V110 scale 1.38e-01 | cells |z|>20: 0 of 122801 | decoder-bar(lgbm) -0.0208 | mae dec-mF +0.0052
20nan s7 f2: mean-fill rmse    1.008 | decoder rmse    0.153 | top column V114 holds   7.0% of decoder sq. error, top 6  35.2% | worst cell z        1.1 raw 0.777778 filled 0.541 | V114 scale 1.24e-01 | cells |z|>20: 2 of 123202 | decoder-bar(lgbm) -0.1181 | mae dec-mF +0.0053
20nan s7 f3: mean-fill rmse    0.941 | decoder rmse    0.151 | top column V114 holds   7.4% of decoder sq. error, top 6  36.9% | worst cell z       -2.0 raw 0.4 filled 0.131 | V114 scale 1.24e-01 | cells |z|>20: 0 of 122539 | decoder-bar(lgbm) -0.0304 | mae dec-mF +0.0057
20nan s7 f4: mean-fill rmse    1.047 | decoder rmse    0.162 | top column V110 holds   7.2% of decoder sq. error, top 6  33.2% | worst cell z       -0.4 raw 0.555556 filled 0.193 | V110 scale 1.38e-01 | cells |z|>20: 4 of 122243 | decoder-bar(lgbm) -0.1078 | mae dec-mF +0.0049
20nan s7 f5: mean-fill rmse    0.962 | decoder rmse    0.149 | top column V5 holds   7.4% of decoder sq. error, top 6  35.5% | worst cell z       -1.4 raw 0.076923 filled 0.928 | V5 scale 3.26e-01 | cells |z|>20: 1 of 122692 | decoder-bar(lgbm) -0.0808 | mae dec-mF +0.0060
20nan s13 f1: mean-fill rmse    1.004 | decoder rmse    0.161 | top column V110 holds   7.4% of decoder sq. error, top 6  34.3% | worst cell z       -2.0 raw 0.333333 filled 0.639 | V110 scale 1.38e-01 | cells |z|>20: 2 of 122052 | decoder-bar(hgb) -0.0765 | mae dec-mF +0.0055
20nan s13 f2: mean-fill rmse    1.037 | decoder rmse    0.148 | top column V110 holds   7.5% of decoder sq. error, top 6  36.0% | worst cell z       -3.2 raw 0.166667 filled 0.499 | V110 scale 1.38e-01 | cells |z|>20: 4 of 122976 | decoder-bar(hgb) -0.1774 | mae dec-mF +0.0037
20nan s13 f3: mean-fill rmse    0.974 | decoder rmse    0.155 | top column V114 holds   7.3% of decoder sq. error, top 6  35.1% | worst cell z       -5.2 raw 0 filled 0.286 | V114 scale 1.24e-01 | cells |z|>20: 1 of 122581 | decoder-bar(hgb) -0.0674 | mae dec-mF +0.0050
20nan s13 f4: mean-fill rmse    0.967 | decoder rmse    0.152 | top column V110 holds   7.7% of decoder sq. error, top 6  35.7% | worst cell z        1.8 raw 0.857143 filled 0.513 | V110 scale 1.38e-01 | cells |z|>20: 0 of 122896 | decoder-bar(hgb) -0.0297 | mae dec-mF +0.0090
20nan s13 f5: mean-fill rmse    0.956 | decoder rmse    0.151 | top column V110 holds   7.9% of decoder sq. error, top 6  36.0% | worst cell z        1.2 raw 0.777778 filled 0.44 | V110 scale 1.38e-01 | cells |z|>20: 0 of 122972 | decoder-bar(hgb) -0.0105 | mae dec-mF +0.0072
40nan s42 f1: mean-fill rmse    1.039 | decoder rmse    0.197 | top column V94 holds   5.8% of decoder sq. error, top 6  28.0% | worst cell z      -14.7 raw 0.1 filled 0.748 | V94 scale 4.48e-02 | cells |z|>20: 7 of 245227 | decoder-bar(hgb) -0.1570 | mae dec-mF -0.0212
40nan s42 f2: mean-fill rmse    0.993 | decoder rmse    0.205 | top column V94 holds   6.0% of decoder sq. error, top 6  28.3% | worst cell z      -10.3 raw 0.3 filled 0.694 | V94 scale 4.48e-02 | cells |z|>20: 4 of 244850 | decoder-bar(hgb) -0.1090 | mae dec-mF -0.0194
40nan s42 f3: mean-fill rmse    0.977 | decoder rmse    0.196 | top column V114 holds   5.2% of decoder sq. error, top 6  27.9% | worst cell z        0.2 raw 0.666667 filled 0.967 | V114 scale 1.23e-01 | cells |z|>20: 1 of 245892 | decoder-bar(hgb) -0.0599 | mae dec-mF -0.0205
40nan s42 f4: mean-fill rmse    1.013 | decoder rmse    0.209 | top column V114 holds   5.3% of decoder sq. error, top 6  26.3% | worst cell z        2.9 raw 1 filled 0.676 | V114 scale 1.23e-01 | cells |z|>20: 4 of 246177 | decoder-bar(hgb) -0.1087 | mae dec-mF -0.0189
40nan s42 f5: mean-fill rmse    0.962 | decoder rmse    0.194 | top column V110 holds   5.4% of decoder sq. error, top 6  27.0% | worst cell z       -2.0 raw 0.333333 filled 0.754 | V110 scale 1.38e-01 | cells |z|>20: 0 of 244808 | decoder-bar(hgb) -0.0329 | mae dec-mF -0.0159
40nan s7 f1: mean-fill rmse    0.975 | decoder rmse    0.197 | top column V110 holds   5.3% of decoder sq. error, top 6  27.8% | worst cell z       -2.6 raw 0.25 filled 0.745 | V110 scale 1.38e-01 | cells |z|>20: 0 of 245595 | decoder-bar(lgbm) -0.0358 | mae dec-mF -0.0145
40nan s7 f2: mean-fill rmse    0.995 | decoder rmse    0.204 | top column V94 holds   7.8% of decoder sq. error, top 6  29.0% | worst cell z       -0.0 raw 0.760775 filled 0.344 | V94 scale 4.48e-02 | cells |z|>20: 1 of 245251 | decoder-bar(lgbm) -0.0783 | mae dec-mF -0.0190
40nan s7 f3: mean-fill rmse    0.950 | decoder rmse    0.198 | top column V114 holds   5.3% of decoder sq. error, top 6  27.6% | worst cell z        2.0 raw 0.888889 filled 0.587 | V114 scale 1.23e-01 | cells |z|>20: 0 of 245697 | decoder-bar(lgbm) -0.0429 | mae dec-mF -0.0192
40nan s7 f4: mean-fill rmse    1.047 | decoder rmse    0.196 | top column V114 holds   5.6% of decoder sq. error, top 6  26.0% | worst cell z       -2.1 raw 0.388889 filled 0.744 | V114 scale 1.23e-01 | cells |z|>20: 8 of 245125 | decoder-bar(lgbm) -0.1604 | mae dec-mF -0.0243
40nan s7 f5: mean-fill rmse    1.016 | decoder rmse    0.198 | top column V94 holds   5.9% of decoder sq. error, top 6  28.8% | worst cell z      -14.7 raw 0.1 filled 0.664 | V94 scale 4.48e-02 | cells |z|>20: 7 of 245286 | decoder-bar(lgbm) -0.1504 | mae dec-mF -0.0198
40nan s13 f1: mean-fill rmse    0.998 | decoder rmse    0.202 | top column V114 holds   5.1% of decoder sq. error, top 6  28.4% | worst cell z        2.0 raw 0.888889 filled 0.577 | V114 scale 1.23e-01 | cells |z|>20: 3 of 245643 | decoder-bar(hgb) -0.1052 | mae dec-mF -0.0197
40nan s13 f2: mean-fill rmse    1.025 | decoder rmse    0.248 | top column V84 holds  33.0% of decoder sq. error, top 6  49.1% | worst cell z      -71.9 raw 0 filled 0.983 | V84 scale 1.39e-02 | cells |z|>20: 6 of 245169 | decoder-bar(hgb) -0.1065 | mae dec-mF -0.0199
40nan s13 f3: mean-fill rmse    1.036 | decoder rmse    0.203 | top column V94 holds   5.3% of decoder sq. error, top 6  26.8% | worst cell z      -12.5 raw 0.2 filled 0.689 | V94 scale 4.48e-02 | cells |z|>20: 7 of 245548 | decoder-bar(hgb) -0.1544 | mae dec-mF -0.0162
40nan s13 f4: mean-fill rmse    0.958 | decoder rmse    0.197 | top column V114 holds   5.2% of decoder sq. error, top 6  28.4% | worst cell z       -2.7 raw 0.307692 filled 0.673 | V114 scale 1.23e-01 | cells |z|>20: 0 of 245554 | decoder-bar(hgb) -0.0279 | mae dec-mF -0.0201
40nan s13 f5: mean-fill rmse    0.967 | decoder rmse    0.195 | top column V94 holds   5.6% of decoder sq. error, top 6  28.8% | worst cell z       -0.0 raw 0.760775 filled 0.176 | V94 scale 4.48e-02 | cells |z|>20: 0 of 245040 | decoder-bar(hgb) -0.0252 | mae dec-mF -0.0212
60nan s42 f1: mean-fill rmse   60.588 | decoder rmse   60.580 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 14 of 367633 | decoder-bar(hgb) -0.0029 | mae dec-mF -0.0590
60nan s42 f2: mean-fill rmse   34.972 | decoder rmse   34.955 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 6 of 367999 | decoder-bar(hgb) -0.0052 | mae dec-mF -0.0528
60nan s42 f3: mean-fill rmse   34.963 | decoder rmse   34.950 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 4 of 368175 | decoder-bar(hgb) -0.0045 | mae dec-mF -0.0467
60nan s42 f4: mean-fill rmse   49.436 | decoder rmse   49.426 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 9 of 368183 | decoder-bar(hgb) -0.0043 | mae dec-mF -0.0573
60nan s42 f5: mean-fill rmse   34.950 | decoder rmse   34.936 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 3 of 368441 | decoder-bar(hgb) -0.0024 | mae dec-mF -0.0574
60nan s7 f1: mean-fill rmse   34.978 | decoder rmse   34.964 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 3 of 367875 | decoder-bar(hgb) -0.0045 | mae dec-mF -0.0509
60nan s7 f2: mean-fill rmse   34.947 | decoder rmse   34.928 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 5 of 368527 | decoder-bar(hgb) -0.0051 | mae dec-mF -0.0527
60nan s7 f3: mean-fill rmse    0.956 | decoder rmse    0.295 | top column V98 holds   3.5% of decoder sq. error, top 6  19.6% | worst cell z       -5.0 raw 0 filled 0.846 | V98 scale 1.77e-01 | cells |z|>20: 0 of 368683 | decoder-bar(hgb) -0.0372 | mae dec-mF -0.0596
60nan s7 f4: mean-fill rmse   60.569 | decoder rmse   60.557 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 16 of 367865 | decoder-bar(hgb) -0.0029 | mae dec-mF -0.0584
60nan s7 f5: mean-fill rmse   60.600 | decoder rmse   60.592 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 12 of 367481 | decoder-bar(hgb) -0.0026 | mae dec-mF -0.0528
60nan s13 f1: mean-fill rmse   34.993 | decoder rmse   34.970 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 6 of 367570 | decoder-bar(hgb) -0.0043 | mae dec-mF -0.0575
60nan s13 f2: mean-fill rmse   60.512 | decoder rmse   60.504 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 15 of 368558 | decoder-bar(hgb) -0.0031 | mae dec-mF -0.0517
60nan s13 f3: mean-fill rmse   49.432 | decoder rmse   49.418 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 8 of 368237 | decoder-bar(hgb) -0.0033 | mae dec-mF -0.0533
60nan s13 f4: mean-fill rmse   34.973 | decoder rmse   34.950 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 4 of 367966 | decoder-bar(hgb) -0.0020 | mae dec-mF -0.0507
60nan s13 f5: mean-fill rmse   34.967 | decoder rmse   34.949 | top column V85 holds 100.0% of decoder sq. error, top 6 100.0% | worst cell z   -21206.1 raw 0 filled 1 | V85 scale 4.72e-05 | cells |z|>20: 3 of 368100 | decoder-bar(hgb) -0.0070 | mae dec-mF -0.0527
80nan s42 f1: mean-fill rmse   75.141 | decoder rmse   75.133 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 14 of 490784 | decoder-bar(lgbm) -0.0022 | mae dec-mF -0.1004
80nan s42 f2: mean-fill rmse   43.419 | decoder rmse   43.408 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 5 of 490120 | decoder-bar(lgbm) -0.0063 | mae dec-mF -0.0995
80nan s42 f3: mean-fill rmse   43.374 | decoder rmse   43.366 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 4 of 491140 | decoder-bar(lgbm) -0.0030 | mae dec-mF -0.0918
80nan s42 f4: mean-fill rmse   61.346 | decoder rmse   61.335 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 10 of 490937 | decoder-bar(lgbm) -0.0055 | mae dec-mF -0.1086
80nan s42 f5: mean-fill rmse   43.384 | decoder rmse   43.376 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 5 of 490927 | decoder-bar(lgbm) -0.0048 | mae dec-mF -0.0875
80nan s7 f1: mean-fill rmse   43.381 | decoder rmse   43.372 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 5 of 491001 | decoder-bar(lgbm) -0.0041 | mae dec-mF -0.0878
80nan s7 f2: mean-fill rmse   43.425 | decoder rmse   43.416 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 5 of 489995 | decoder-bar(lgbm) -0.0033 | mae dec-mF -0.1023
80nan s7 f3: mean-fill rmse    0.959 | decoder rmse    0.490 | top column V94 holds   2.8% of decoder sq. error, top 6  15.4% | worst cell z      -15.3 raw 0.1 filled 0.761 | V94 scale 4.31e-02 | cells |z|>20: 0 of 491202 | decoder-bar(lgbm) -0.0566 | mae dec-mF -0.0891
80nan s7 f4: mean-fill rmse   75.129 | decoder rmse   75.114 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 14 of 490939 | decoder-bar(lgbm) -0.0040 | mae dec-mF -0.0983
80nan s7 f5: mean-fill rmse   75.142 | decoder rmse   75.131 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 14 of 490771 | decoder-bar(lgbm) -0.0018 | mae dec-mF -0.0943
80nan s13 f1: mean-fill rmse   43.383 | decoder rmse   43.375 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 5 of 490946 | decoder-bar(lgbm) -0.0055 | mae dec-mF -0.0984
80nan s13 f2: mean-fill rmse   75.109 | decoder rmse   75.105 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 14 of 491201 | decoder-bar(lgbm) -0.0043 | mae dec-mF -0.0893
80nan s13 f3: mean-fill rmse   61.373 | decoder rmse   61.367 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 10 of 490501 | decoder-bar(lgbm) -0.0028 | mae dec-mF -0.1117
80nan s13 f4: mean-fill rmse   43.398 | decoder rmse   43.390 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 4 of 490593 | decoder-bar(lgbm) -0.0055 | mae dec-mF -0.0817
80nan s13 f5: mean-fill rmse   43.395 | decoder rmse   43.387 | top column V82 holds  51.9% of decoder sq. error, top 6 100.0% | worst cell z   -21892.8 raw 0 filled 1 | V82 scale 4.57e-05 | cells |z|>20: 5 of 490667 | decoder-bar(lgbm) -0.0038 | mae dec-mF -0.0989
```

The six columns' scale per variant, the 60 and 80nan intervals unrounded, and the decoder's absolute error inside
and outside the six columns:

```
full table, cells different from the column's mode: {'V81': 1361, 'V82': 1361, 'V83': 1361, 'V84': 1361, 'V85': 1361, 'V86': 1361} | distinct values: {'V81': 3, 'V82': 3, 'V83': 3, 'V84': 3, 'V85': 3, 'V86': 3}
20nan observed cells: V81 off-mode 1106, SD 1.59e-02; V82 off-mode 1059, SD 1.48e-02; V83 off-mode 1087, SD 1.70e-02; V84 off-mode 1078, SD 1.48e-02; V85 off-mode 1094, SD 1.59e-02; V86 off-mode 1076, SD 1.59e-02
40nan observed cells: V81 off-mode 771, SD 1.55e-02; V82 off-mode 826, SD 1.70e-02; V83 off-mode 829, SD 1.55e-02; V84 off-mode 825, SD 1.39e-02; V85 off-mode 827, SD 1.84e-02; V86 off-mode 797, SD 1.55e-02
60nan observed cells: V81 off-mode 543, SD 1.20e-02; V82 off-mode 551, SD 8.52e-03; V83 off-mode 525, SD 1.48e-02; V84 off-mode 539, SD 1.70e-02; V85 off-mode 545, SD 4.72e-05; V86 off-mode 549, SD 1.20e-02
80nan observed cells: V81 off-mode 279, SD 1.70e-02; V82 off-mode 255, SD 4.57e-05; V83 off-mode 260, SD 2.09e-02; V84 off-mode 267, SD 2.09e-02; V85 off-mode 287, SD 1.70e-02; V86 off-mode 276, SD 4.74e-05
60nan decoder - bar, 15 folds: mean -0.006090, 95% t interval [-0.010915, -0.001265]; folds below zero 15 of 15; without the one clean fold (seed 7 fold 3): mean -0.003867
80nan decoder - bar, 15 folds: mean -0.007570, 95% t interval [-0.015112, -0.000029]; folds below zero 15 of 15; without the one clean fold (seed 7 fold 3): mean -0.004071
40nan decoder mae_num_z, mean of 15 folds: all cells 0.0592 | the other 83 columns alone 0.0633 | share of the total from the six columns' ordinary cells 0.0002, from cells beyond 1000 SDs 0.0000 (0 such cells over the 15 folds)
60nan decoder mae_num_z, mean of 15 folds: all cells 0.1829 | the other 83 columns alone 0.0953 | share of the total from the six columns' ordinary cells 0.0018, from cells beyond 1000 SDs 0.0922 (24 such cells over the 15 folds)
80nan decoder mae_num_z, mean of 15 folds: all cells 0.3181 | the other 83 columns alone 0.1858 | share of the total from the six columns' ordinary cells 0.0048, from cells beyond 1000 SDs 0.1401 (48 such cells over the 15 folds)
```

The six columns' values, and the fold differences split by whether the fold holds a scored cell beyond 20 standard
deviations:

```
V81 {0.0: 8, 0.999758: 1353, 1.0: 33104}
V82 {0.0: 8, 0.999758: 1353, 1.0: 33104}
V83 {0.0: 8, 0.999758: 1353, 1.0: 33104}
V84 {0.0: 8, 0.999758: 1353, 1.0: 33104}
V85 {0.0: 8, 0.999758: 1353, 1.0: 33104}
V86 {0.0: 8, 0.999758: 1353, 1.0: 33104}
rows where any of the six is at its lowest value: 8 | where all six are: 8
20nan decoder - bar: folds with no scored cell beyond 20 SDs: 6, mean -0.0231, range -0.0387 to -0.0084 | folds with one or more: 9, mean -0.1026, range -0.1774 to -0.0599 | folds whose mean fill's rmse_num_z is over 2: 0 | folds below zero: 15 of 15
20nan mae_num_z, decoder - missForest: no extreme cell +0.0066 (6 folds) | one or more +0.0047 (9 folds)
40nan decoder - bar: folds with no scored cell beyond 20 SDs: 5, mean -0.0329, range -0.0429 to -0.0252 | folds with one or more: 10, mean -0.1190, range -0.1604 to -0.0599 | folds whose mean fill's rmse_num_z is over 2: 0 | folds below zero: 15 of 15
40nan mae_num_z, decoder - missForest: no extreme cell -0.0182 (5 folds) | one or more -0.0199 (10 folds)
60nan decoder - bar: folds with no scored cell beyond 20 SDs: 1, mean -0.0372, range -0.0372 to -0.0372 | folds with one or more: 14, mean -0.0039, range -0.0070 to -0.0020 | folds whose mean fill's rmse_num_z is over 2: 14 | folds below zero: 15 of 15
60nan mae_num_z, decoder - missForest: no extreme cell -0.0596 (1 folds) | one or more -0.0539 (14 folds)
80nan decoder - bar: folds with no scored cell beyond 20 SDs: 1, mean -0.0566, range -0.0566 to -0.0566 | folds with one or more: 14, mean -0.0041, range -0.0063 to -0.0018 | folds whose mean fill's rmse_num_z is over 2: 14 | folds below zero: 15 of 15
80nan mae_num_z, decoder - missForest: no extreme cell -0.0891 (1 folds) | one or more -0.0965 (14 folds)
```

Each fold's decoder-minus-bar difference split into its numerical and categorical parts (the recomposed score is
asserted equal to the logged `impute_score` in every fold):

```
20nan: numerical share of the scored cells 0.7523 to 0.7560; recomposed score equals the logged impute_score in all 15 folds, decoder and bar
  all 15 folds (15): decoder - bar -0.070822 = numerical part -0.068518 (range -0.175945 to -0.007097) + categorical part -0.002304 (range -0.008618 to -0.000527)
  the other folds (15): decoder - bar -0.070822 = numerical part -0.068518 (range -0.175945 to -0.007097) + categorical part -0.002304 (range -0.008618 to -0.000527)
40nan: numerical share of the scored cells 0.7534 to 0.7550; recomposed score equals the logged impute_score in all 15 folds, decoder and bar
  all 15 folds (15): decoder - bar -0.090314 = numerical part -0.087049 (range -0.155713 to -0.022516) + categorical part -0.003265 (range -0.004736 to -0.001677)
  the other folds (15): decoder - bar -0.090314 = numerical part -0.087049 (range -0.155713 to -0.022516) + categorical part -0.003265 (range -0.004736 to -0.001677)
60nan: numerical share of the scored cells 0.7538 to 0.7546; recomposed score equals the logged impute_score in all 15 folds, decoder and bar
  all 15 folds (15): decoder - bar -0.006090 = numerical part -0.002209 (range -0.033787 to +0.000163) + categorical part -0.003881 (range -0.007086 to -0.001883)
  folds where the mean fill's rmse_num_z is over 2 (14): decoder - bar -0.003867 = numerical part +0.000046 (range -0.000238 to +0.000163) + categorical part -0.003913 (range -0.007086 to -0.001883)
  the other folds (1): decoder - bar -0.037219 = numerical part -0.033787 (range -0.033787 to -0.033787) + categorical part -0.003432 (range -0.003432 to -0.003432)
80nan: numerical share of the scored cells 0.7538 to 0.7546; recomposed score equals the logged impute_score in all 15 folds, decoder and bar
  all 15 folds (15): decoder - bar -0.007570 = numerical part -0.003512 (range -0.054280 to +0.000169) + categorical part -0.004058 (range -0.006428 to -0.001901)
  folds where the mean fill's rmse_num_z is over 2 (14): decoder - bar -0.004071 = numerical part +0.000114 (range +0.000024 to +0.000169) + categorical part -0.004184 (range -0.006428 to -0.001901)
  the other folds (1): decoder - bar -0.056570 = numerical part -0.054280 (range -0.054280 to -0.054280) + categorical part -0.002291 (range -0.002291 to -0.002291)
```
