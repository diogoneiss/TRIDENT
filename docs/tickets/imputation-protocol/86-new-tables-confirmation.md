# Does the default's standing hold on tables never run? (E197, T75; pre-registered 2026-11-30 22:37 GMT-3)

## Why

Every imputation default was chosen on nine tables, and E44, the confirmation of October, read new draws and
levels of six of them. ADR 0026 (2026-11-30) records the user's reading that levels of one table on both sides
still leak, and that only a table never run is clean. Among the mid-size tables there is none: `biodeg` is held
out from 2026-11-30 only (E195), and `nomao` is a wide table. This study is the confirmation the plan of
2026-10-17 left for later (D13: "add them later as a second confirmation if the thesis needs new tables").

The user's go: 2026-11-30, "Rode 1 2 e 3", to my proposal of the same day (study 1: three OpenML tables chosen by
a rule written before any download, the frozen default against the bar at 20 to 80nan, three seeds, 36 cells).

- **Hypothesis:** on tables no run has seen, the default decoder's fills are better than the bar's best baseline,
  tuned or not, on most variants.
- **Expectation, written before any table is known:** wins on 7 or more of 12, the losses at 80nan.

## The selection rule (fixed before any table's metadata is fetched)

By `datasets/select_new_tables.py`, committed with the selection's record. Nothing below uses a score.

- **Pool:** the datasets of the OpenML-CC18 suite (OpenML study 99), as its API lists them on the day.
- **Eligible, by OpenML's metadata only:**
  1. not one of the eleven tables in the repository (`kr-vs-kp`, `spambase`, `credit-g`, `vehicle`,
     `qsar-biodeg`, `kc2`, `pendigits`, `letter`, `electricity`, `gas-drift`, `nomao`) and not a NASA
     defect table, `kc2`'s family (`kc1`, `pc1`, `pc3`, `pc4`, `jm1`);
  2. no missing value;
  3. 500 to 6,000 rows (the cost cap);
  4. 8 to 60 features, the label apart;
  5. a smallest class of 20 rows or more.
- **Strata, one table each:**
  - **S:** 500 to 2,000 rows, no categorical feature;
  - **M:** 2,001 to 6,000 rows, no categorical feature;
  - **C:** 3 or more categorical features, any eligible size.
  - A table fitting no stratum (1 or 2 categorical features) is not drawn.
- **Order:** the eligible tables sorted by OpenML data id and permuted once by
  `numpy.random.default_rng(20261130).permutation`; each stratum takes its first table in that order.
- **Substitution:** the stratum's next table in that order, and only for a table that cannot be built (download or
  checksum failure, a missing value the metadata did not declare) or whose first cell cannot train (a crash, not a
  score). Never after a score is seen. Each substitution is recorded here with its cause.
- **No row and no column is removed** from a selected table. A level that turns out degenerate (as `nomao`'s 60
  and 80nan did) is reported as such and still counted.
- **The tables are confirmation tables from their first cell** (ADR 0026): nothing is tuned or chosen on them.

## Design and rule (fixed before the first cell)

- **Tables and variants:** each selected table at 20, 40, 60 and 80nan, MCAR gaps cut by `generate_splits.py`'s
  `inject_nans` with its seeds, as every other table's: 12 variants.
- **Arm:** `K`, the imputation defaults of the checkout with no other flag and no promoted file. Each variant's
  resolved configuration is printed in the selection's record.
- **Cells:** 12 variants × seeds 6237/5080/9623, five folds each: 36 runs on gorgona8. The seeds appear in no store
  parameter, document, script or state directory (checked by script on this date).
- **Splits:** ADR 0026's, the development set's: `StratifiedKFold` with 5 folds by the run's seed, no grouped
  splits, the scored cells induced at `EVAL_MASK_RATE` 0.2.
- **Readout:** the run's headline `impute/induced/impute_score` (calibrated from 40nan up by ADR 0027).
- **Opponents:**
  - **the bar:** the best of mean/mode, kNN-5, kNN-10, HGB and LightGBM, as the run scores them
    (`report_common.opponent(frame, "bar")`);
  - **the tuned bar:** E42's validation-only tuning of kNN, HGB and LightGBM on these folds, computed offline on
    CPU by `baseline_budget_run.py`, unchanged (its `impute/induced/baseline/tuned_bar/impute_score`).
- **Per variant,** each difference (decoder minus opponent, paired per seed and fold, 15 replicates) is called by
  `report_common.verdict` with a margin of 1% of the opponent's mean. As in E44:
  - **win:** "better" against both the bar and the tuned bar;
  - **loss:** "worse" against either;
  - **neither** otherwise.
- **Study-level call over the 12 variants** (E44's thresholds, 8 and 2 and 5 and 4 of 15, scaled to 12 and rounded
  to the nearest count): **supported** with 7 or more wins and at most 1 loss (E44's 2 of 15 scales to 1.6: rounded
  down, the stricter side); **refuted** with 4 or more losses or 3 or fewer wins; **mixed** otherwise. The 80nan
  subset and each table are reported apart, without a call.
- **Beside, same rule, no study-level call:** the decoder against the strong tier the runs log
  (`report_common.opponent(frame, "strong_live")`). Descriptive: every scored imputer's means; wall times.
- **Twins (ADR 0026):** per table, the share of rows whose complete feature vector appears in another row, printed.
  The twin and no-twin score split is read only for a table where that share is 5% or more.
- **What it cannot say:** three tables; MCAR only; one seed set; no TabPFN and no offline strong-tier arm; the
  tables come from a benchmark suite many methods were developed on, though this one was not.
- **If the tuned bar is not finished when the 36 runs are,** the read waits for it: no score is read before both
  are complete.
- **A crashed cell** is fixed and rerun from the start, and noted here.
- **What follows:** no default change and no ADR either way. A thesis sentence is the user's call.
- **Read once,** by `scripts/experiments/new_tables_report.py`, committed with the selection's record before the
  first cell; it refuses a missing run or a missing tuned-bar file.

## Selection record

Not run yet: no metadata of any candidate had been fetched when this was committed.

## Outcome

Not read yet.
