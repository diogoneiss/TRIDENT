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

## Selection record (2026-11-30 22:40 GMT-3, before the first cell)

`datasets/select_new_tables.py select`, run once, after the commit that fixed the rule (`461fb54`):

- **Selected:** S `climate-model-simulation-crashes` (OpenML 40994; 540 rows, 20 numerical features, 2 classes),
  M `wall-robot-navigation` (OpenML 1497; 5,456 rows, 24 numerical features, 4 classes), C `tic-tac-toe`
  (OpenML 50; 958 rows, 9 categorical features, 2 classes). No substitution.
- **The pool:** 72 datasets in the suite, 14 eligible. `vowel` and `ilpd` are eligible and fit no stratum (1 or 2
  categorical features).
- **Built** by `datasets/select_new_tables.py build`: OpenML's ARFF files (md5 checked against OpenML's), no row
  and no column removed, variants by `generate_splits.py`'s functions and seeds. The raw tables, the categorical
  list and `datasets/new_tables.json` are in the repository; the variants are rebuilt by the script and pinned by
  the hashes below.
- **Seen while building, nothing changed for it:** `climate-model-simulation-crashes` keeps its `Study` and `Run`
  columns, which number the simulations; no table has a constant column or a missing value.
- **Twins:** 0.0% of rows have a twin on each of the three tables, so the twin split is not read.
- **Resolved configuration:** the 12 variants resolve to one configuration, the task's defaults (sha256 of the
  sorted JSON starts `4e9b95103659`, the same as `biodeg`'s in E195's ticket).
- **The reader** (`scripts/experiments/new_tables_report.py`) is committed here; `--selftest` passed (the variant
  outcomes, the study thresholds and the three calls on fabricated folds). It was run on no cell.
- **The tuned bar** runs on CPU beside the cells: `baseline_budget_run.py <state>/tuned_bar <variant> 6237 5080 9623`.

The selection's printout, unedited:

```
     3 kr-vs-kp                                 rows   3196 features   36 categorical  36 classes   2 -> in the repository or of kc2's family
     6 letter                                   rows  20000 features   16 categorical   0 classes  26 -> in the repository or of kc2's family
    11 balance-scale                            rows    625 features    4 categorical   0 classes   3 -> features
    12 mfeat-factors                            rows   2000 features  216 categorical   0 classes  10 -> features
    14 mfeat-fourier                            rows   2000 features   76 categorical   0 classes  10 -> features
    15 breast-w                                 rows    699 features    9 categorical   0 classes   2 -> missing values
    16 mfeat-karhunen                           rows   2000 features   64 categorical   0 classes  10 -> features
    18 mfeat-morphological                      rows   2000 features    6 categorical   0 classes  10 -> features
    22 mfeat-zernike                            rows   2000 features   47 categorical   0 classes  10 -> eligible, stratum S
    23 cmc                                      rows   1473 features    9 categorical   7 classes   3 -> eligible, stratum C
    28 optdigits                                rows   5620 features   64 categorical   0 classes  10 -> features
    29 credit-approval                          rows    690 features   15 categorical   9 classes   2 -> missing values
    31 credit-g                                 rows   1000 features   20 categorical  13 classes   2 -> in the repository or of kc2's family
    32 pendigits                                rows  10992 features   16 categorical   0 classes  10 -> in the repository or of kc2's family
    37 diabetes                                 rows    768 features    8 categorical   0 classes   2 -> eligible, stratum S
    38 sick                                     rows   3772 features   29 categorical  22 classes   2 -> missing values
    44 spambase                                 rows   4601 features   57 categorical   0 classes   2 -> in the repository or of kc2's family
    46 splice                                   rows   3190 features   60 categorical  60 classes   3 -> eligible, stratum C
    50 tic-tac-toe                              rows    958 features    9 categorical   9 classes   2 -> eligible, stratum C
    54 vehicle                                  rows    846 features   18 categorical   0 classes   4 -> in the repository or of kc2's family
   151 electricity                              rows  45312 features    8 categorical   1 classes   2 -> in the repository or of kc2's family
   182 satimage                                 rows   6430 features   36 categorical   0 classes   6 -> rows
   188 eucalyptus                               rows    736 features   19 categorical   5 classes   5 -> missing values
   300 isolet                                   rows   7797 features  617 categorical   0 classes  26 -> rows
   307 vowel                                    rows    990 features   12 categorical   2 classes  11 -> eligible, stratum None
   458 analcatdata_authorship                   rows    841 features   70 categorical   0 classes   4 -> features
   469 analcatdata_dmft                         rows    797 features    4 categorical   4 classes   6 -> features
   554 mnist_784                                rows  70000 features  784 categorical   0 classes  10 -> rows
  1049 pc4                                      rows   1458 features   37 categorical   0 classes   2 -> in the repository or of kc2's family
  1050 pc3                                      rows   1563 features   37 categorical   0 classes   2 -> in the repository or of kc2's family
  1053 jm1                                      rows  10885 features   21 categorical   0 classes   2 -> in the repository or of kc2's family
  1063 kc2                                      rows    522 features   21 categorical   0 classes   2 -> in the repository or of kc2's family
  1067 kc1                                      rows   2109 features   21 categorical   0 classes   2 -> in the repository or of kc2's family
  1068 pc1                                      rows   1109 features   21 categorical   0 classes   2 -> in the repository or of kc2's family
  1461 bank-marketing                           rows  45211 features   16 categorical   9 classes   2 -> rows
  1462 banknote-authentication                  rows   1372 features    4 categorical   0 classes   2 -> features
  1464 blood-transfusion-service-center         rows    748 features    4 categorical   0 classes   2 -> features
  1468 cnae-9                                   rows   1080 features  856 categorical   0 classes   9 -> features
  1475 first-order-theorem-proving              rows   6118 features   51 categorical   0 classes   6 -> rows
  1478 har                                      rows  10299 features  561 categorical   0 classes   6 -> rows
  1480 ilpd                                     rows    583 features   10 categorical   1 classes   2 -> eligible, stratum None
  1485 madelon                                  rows   2600 features  500 categorical   0 classes   2 -> features
  1486 nomao                                    rows  34465 features  118 categorical  29 classes   2 -> in the repository or of kc2's family
  1487 ozone-level-8hr                          rows   2534 features   72 categorical   0 classes   2 -> features
  1489 phoneme                                  rows   5404 features    5 categorical   0 classes   2 -> features
  1494 qsar-biodeg                              rows   1055 features   41 categorical   0 classes   2 -> in the repository or of kc2's family
  1497 wall-robot-navigation                    rows   5456 features   24 categorical   0 classes   4 -> eligible, stratum M
  1501 semeion                                  rows   1593 features  256 categorical   0 classes  10 -> features
  1510 wdbc                                     rows    569 features   30 categorical   0 classes   2 -> eligible, stratum S
  1590 adult                                    rows  48842 features   14 categorical   8 classes   2 -> missing values
  4134 Bioresponse                              rows   3751 features 1776 categorical   0 classes   2 -> features
  4534 PhishingWebsites                         rows  11055 features   30 categorical  30 classes   2 -> rows
  4538 GesturePhaseSegmentationProcessed        rows   9873 features   32 categorical   0 classes   5 -> rows
  6332 cylinder-bands                           rows    540 features   39 categorical  21 classes   2 -> missing values
 23381 dresses-sales                            rows    500 features   12 categorical  11 classes   2 -> missing values
 23517 numerai28.6                              rows  96320 features   21 categorical   0 classes   2 -> rows
 40499 texture                                  rows   5500 features   40 categorical   0 classes  11 -> eligible, stratum M
 40668 connect-4                                rows  67557 features   42 categorical  42 classes   3 -> rows
 40670 dna                                      rows   3186 features  180 categorical 180 classes   3 -> features
 40701 churn                                    rows   5000 features   20 categorical   4 classes   2 -> eligible, stratum C
 40923 Devnagari-Script                         rows  92000 features 1024 categorical   0 classes  46 -> rows
 40927 CIFAR_10                                 rows  60000 features 3072 categorical   0 classes  10 -> rows
 40966 MiceProtein                              rows   1080 features   81 categorical   4 classes   8 -> missing values
 40975 car                                      rows   1728 features    6 categorical   6 classes   4 -> features
 40978 Internet-Advertisements                  rows   3279 features 1558 categorical 1555 classes   2 -> features
 40979 mfeat-pixel                              rows   2000 features  240 categorical   0 classes  10 -> features
 40982 steel-plates-fault                       rows   1941 features   27 categorical   0 classes   7 -> eligible, stratum S
 40983 wilt                                     rows   4839 features    5 categorical   0 classes   2 -> features
 40984 segment                                  rows   2310 features   19 categorical   0 classes   7 -> eligible, stratum M
 40994 climate-model-simulation-crashes         rows    540 features   20 categorical   0 classes   2 -> eligible, stratum S
 40996 Fashion-MNIST                            rows  70000 features  784 categorical   0 classes  10 -> rows
 41027 jungle_chess_2pcs_raw_endgame_complete   rows  44819 features    6 categorical   0 classes   3 -> rows

72 datasets in the suite, 14 eligible; the order (seed 20261130):
vowel[None], wall-robot-navigation[M], tic-tac-toe[C], cmc[C], splice[C], climate-model-simulation-crashes[S], mfeat-zernike[S], diabetes[S], steel-plates-fault[S], segment[M], churn[C], ilpd[None], wdbc[S], texture[M]
stratum S: climate-model-simulation-crashes, mfeat-zernike, diabetes, steel-plates-fault, wdbc (first is selected)
stratum M: wall-robot-navigation, segment, texture (first is selected)
stratum C: tic-tac-toe, cmc, splice, churn (first is selected)
```

The build's printout (the library's class-distribution log lines left out):

```
S climate-model-simulation-crashes (OpenML 40994): (540, 21), categorical 0, classes {1: 494, 0: 46}, rows with a twin 0.0%, constant columns []
  sha256 5ebf3143b0ddb7ec  processed_datasets/climate-model-simulation-crashes/climate-model-simulation-crashes_00nan.csv
  sha256 b7a89781923eb643  processed_datasets/climate-model-simulation-crashes/climate-model-simulation-crashes_20nan.csv
  sha256 c713c4a59a608f3c  processed_datasets/climate-model-simulation-crashes/climate-model-simulation-crashes_40nan.csv
  sha256 5b8124f2db0f97e1  processed_datasets/climate-model-simulation-crashes/climate-model-simulation-crashes_60nan.csv
  sha256 70dd649c7b924479  processed_datasets/climate-model-simulation-crashes/climate-model-simulation-crashes_80nan.csv
  sha256 01fab4207ede342b  datasets_raw/climate-model-simulation-crashes.csv
M wall-robot-navigation (OpenML 1497): (5456, 25), categorical 0, classes {1: 2205, 2: 2097, 4: 826, 3: 328}, rows with a twin 0.0%, constant columns []
  sha256 ee5bcb26eb653c27  processed_datasets/wall-robot-navigation/wall-robot-navigation_00nan.csv
  sha256 35924291277aa879  processed_datasets/wall-robot-navigation/wall-robot-navigation_20nan.csv
  sha256 7225c582e81d8d15  processed_datasets/wall-robot-navigation/wall-robot-navigation_40nan.csv
  sha256 2d71b3c1b0e8df0b  processed_datasets/wall-robot-navigation/wall-robot-navigation_60nan.csv
  sha256 5e657f9f2cba8f06  processed_datasets/wall-robot-navigation/wall-robot-navigation_80nan.csv
  sha256 ee5bcb26eb653c27  datasets_raw/wall-robot-navigation.csv
C tic-tac-toe (OpenML 50): (958, 10), categorical 9, classes {'positive': 626, 'negative': 332}, rows with a twin 0.0%, constant columns []
  sha256 0b2ceb1c8cb0b062  processed_datasets/tic-tac-toe/tic-tac-toe_00nan.csv
  sha256 dccc152d1181e4f1  processed_datasets/tic-tac-toe/tic-tac-toe_20nan.csv
  sha256 208ddf6275ae4a5e  processed_datasets/tic-tac-toe/tic-tac-toe_40nan.csv
  sha256 162113fa94d30958  processed_datasets/tic-tac-toe/tic-tac-toe_60nan.csv
  sha256 fe340313db8864c7  processed_datasets/tic-tac-toe/tic-tac-toe_80nan.csv
  sha256 0b2ceb1c8cb0b062  datasets_raw/tic-tac-toe.csv
```

The resolved configuration:

```
{"BATCH": 256, "DECODER_HEADS": "batched", "DECODE_CALIBRATION": "auto", "DECODE_CHECKPOINT": "induced", "DECODE_ENCODER_LR_SCALE": 1.0, "DECODE_FREEZE_EPOCHS": 0, "DECODE_GAP_TOKEN": "mask", "DECODE_MASK_WEIGHTING": "uniform", "DECODE_METRIC": "impute_score", "DECODE_PATIENCE": 0, "DECODE_SW_WEIGHT": 0.0, "DIM": 128, "DIM_FEED": 32, "DROPOUT": 0.2, "EMBEDDING_LOOKUP": "per_column", "ENCODER_FINAL_NORM": "none", "EPOCHS_DECODE": 450, "EPOCHS_PRE": 300, "EVAL_MASK_RATE": 0.2, "HEADS": 16, "HIDDEN_DIM": 16, "LAMBDA_NUM": 1.0, "LAYERS": 2, "LR_DECODE": 0.001, "LR_PRE": 0.00034, "LR_SCHEDULER": "cosine", "MIN_STEPS_PER_EPOCH": 0, "PRETRAIN_GAP_TOKEN": "null", "PRETRAIN_OBJECTIVE": "embedding_normalized", "PROB_MASCARA": 0.5, "TRAIN_ROWS": 0, "WEIGHT_DECAY_DECODE": 0.0019, "WEIGHT_DECAY_PRE": 0.005}
```

## Note (2026-12-01 00:41 GMT-3): the tuned bar's lanes restarted with OpenMP capped at four threads

- **What happened:** the four tuned-bar lanes launched at 22:40 GMT-3 on 2026-11-30 had written no file and no
  `DONE` line by 00:35 GMT-3 on 2026-12-01, on the 540-row table whose seeds earlier passes of this size finished
  in 4 to 17 minutes. Each process held 79 threads, 16 of them runnable, at about 440% CPU; the machine's load
  average was above 80 on 32 cores, with up to 14 trainings beside them.
- **What was done:** the four lanes were killed at 00:35 with nothing written (no CSV, no choices file) and nothing
  read, and relaunched with `OMP_NUM_THREADS=4` in their environment: the same script, arguments, seeds and output
  directory. The first attempt's empty logs are kept in `tuned_bar/logs_first_attempt/`.
- **The cause is inferred, not observed:** `baseline_budget_run.py`'s `THREADS = 4` caps LightGBM and missForest
  only, so scikit-learn's OpenMP code (HGB) took 16 threads per process, 64 across the lanes. No stack was taken.
  After the relaunch the load average fell below 30 within three minutes and the first seed finished in 270 s
  (`climate-model-simulation-crashes_40nan`, seed 6237), then 211 s, 142 s and 148 s for the next three.
- **What it changes:** the thread count of the tuned bar's fits, nothing else. The pass is still E42's script,
  unchanged; it is not claimed identical to E42's own pass, whose thread environment was never recorded. The
  reader's check stands (the offline file's mean-fill columns must equal the run's).
- **Scheduling:** E196's queues were relaunched at 00:39 GMT-3 (ticket 85), so E197's last cells share the GPU
  with four of E196's.

## Note (2026-12-01 02:30 GMT-3): the first read attempt crashed in its summary line; the reader's count is fixed before the read

- **Before the read, no score shown:** 36 runs with five fold ledgers each, 36 tuned-bar files and 36 choices
  files, no failed cell and no traceback in the lanes' logs; the reader's fold-alignment check passed alone on all
  36 (variant, seed) pairs (first on one pair at 01:21 GMT-3); every run's `hyperparameters.json` differs from the
  pre-registered default in `DECODE_CALIBRATION` only (`auto` resolved to `none` at 20nan and `gaps` above, ADR
  0027); no source file changed since c44db31.
- **The attempt (02:29 GMT-3):** the reader exited 1. Its standard output was deleted unopened. Its error stream
  was read: `KeyError: 'loss'` in `report_common.tally`, which counts verdict labels and was given the outcomes
  (win, neither, loss) on the study's summary line. The self-test had not run that line.
- **What leaked:** the traceback names the label, so it is known before the read that at least one variant's
  outcome is a loss. Nothing else of the scores was seen.
- **The fix:** a local `counts` for the three outcome labels on the summary's three lines, added to the self-test;
  the summary's lines and `wall_times` were then run on fabricated outcomes. `outcome`, `study`, `against`,
  `tuned_bar` and `block` are untouched: the rule is the one committed in c44db31.

## Outcome (read 2026-12-01 02:30 GMT-3, written 2026-12-01 02:33 GMT-3): refuted

Read once the 36 runs and the 36 tuned-bar files were done (runs 02:13 GMT-3, tuned bar 02:28 GMT-3, no failed
cell). This is the second attempt: the first crashed on the summary line and its output was deleted unopened (the
note of 02:29 above). The reader exited 0 with nothing on its error stream; its printout is below, unedited and
whole.

```
climate-model-simulation-crashes_20nan: decoder 1.0120 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0120 [+0.0020, +0.0220], by seed +0.0088, +0.0236, +0.0036 -> worse
  decoder - tuned bar (1.0000): +0.0120 [+0.0020, +0.0220], by seed +0.0088, +0.0236, +0.0036 -> worse
  decoder - strong tier (beside), best by run ['ice'] (1.0005): +0.0115 [+0.0016, +0.0213], by seed +0.0083, +0.0232, +0.0029 -> worse
  mean impute_score: mean_mode 1.0000, ice 1.0005, decoder 1.0120, condexp 1.0400, missforest 1.0416, knn10 1.0628, knn5 1.1080, lgbm 1.1124, hgb 1.1147, softimpute 1.5277
  mean rmse_num_z: mean_mode 0.9923, ice 0.9929, decoder 1.0043, condexp 1.0320, missforest 1.0334, knn10 1.0546, knn5 1.0997, lgbm 1.1037, hgb 1.1059, softimpute 1.5160
  mean mae_num_z: mean_mode 0.8547, ice 0.8548, decoder 0.8627, condexp 0.8837, missforest 0.8857, knn10 0.8967, knn5 0.9268, lgbm 0.9330, hgb 0.9385, softimpute 1.2412
  -> loss
climate-model-simulation-crashes_40nan: decoder 1.0051 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0051 [+0.0019, +0.0082], by seed +0.0051, +0.0045, +0.0055 -> worse
  decoder - tuned bar (1.0000): +0.0051 [+0.0019, +0.0082], by seed +0.0051, +0.0045, +0.0055 -> worse
  decoder - strong tier (beside), best by run ['ice'] (1.0065): -0.0015 [-0.0072, +0.0043], by seed +0.0004, -0.0010, -0.0038 -> equivalent
  mean impute_score: mean_mode 1.0000, decoder 1.0051, ice 1.0065, condexp 1.0476, knn10 1.0552, missforest 1.0730, knn5 1.1069, lgbm 1.1184, hgb 1.1184, softimpute 1.3351
  mean rmse_num_z: mean_mode 0.9858, decoder 0.9908, ice 0.9922, condexp 1.0327, knn10 1.0402, missforest 1.0577, knn5 1.0911, lgbm 1.1024, hgb 1.1025, softimpute 1.3158
  mean mae_num_z: mean_mode 0.8504, decoder 0.8544, ice 0.8550, condexp 0.8844, knn10 0.8868, missforest 0.8992, knn5 0.9175, hgb 0.9282, lgbm 0.9287, softimpute 1.0785
  -> loss
climate-model-simulation-crashes_60nan: decoder 1.0042 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0042 [+0.0021, +0.0064], by seed +0.0048, +0.0017, +0.0061 -> worse
  decoder - tuned bar (1.0000): +0.0042 [+0.0021, +0.0064], by seed +0.0048, +0.0017, +0.0061 -> worse
  decoder - strong tier (beside), best by run ['ice'] (1.0180): -0.0138 [-0.0194, -0.0081], by seed -0.0143, -0.0132, -0.0138 -> better
  mean impute_score: mean_mode 1.0000, decoder 1.0042, ice 1.0180, knn10 1.0456, condexp 1.0815, knn5 1.0981, missforest 1.1366, hgb 1.1420, lgbm 1.1423, softimpute 1.2354
  mean rmse_num_z: mean_mode 0.9984, decoder 1.0026, ice 1.0163, knn10 1.0439, condexp 1.0797, knn5 1.0963, missforest 1.1347, hgb 1.1401, lgbm 1.1403, softimpute 1.2333
  mean mae_num_z: mean_mode 0.8628, decoder 0.8654, ice 0.8733, knn10 0.8916, condexp 0.9143, knn5 0.9259, missforest 0.9511, hgb 0.9528, lgbm 0.9532, softimpute 1.0151
  -> loss
climate-model-simulation-crashes_80nan: decoder 1.0028 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0028 [+0.0010, +0.0045], by seed +0.0040, +0.0009, +0.0034 -> worse
  decoder - tuned bar (1.0000): +0.0028 [+0.0010, +0.0045], by seed +0.0040, +0.0009, +0.0034 -> worse
  decoder - strong tier (beside), best by run ['ice'] (1.0756): -0.0728 [-0.0883, -0.0574], by seed -0.0599, -0.0740, -0.0845 -> better
  mean impute_score: mean_mode 1.0000, decoder 1.0028, knn10 1.0437, ice 1.0756, knn5 1.0942, condexp 1.1086, lgbm 1.1148, hgb 1.1180, softimpute 1.1646, missforest 1.1993
  mean rmse_num_z: mean_mode 1.0020, decoder 1.0048, knn10 1.0458, ice 1.0777, knn5 1.0963, condexp 1.1108, lgbm 1.1170, hgb 1.1202, softimpute 1.1669, missforest 1.2016
  mean mae_num_z: mean_mode 0.8642, decoder 0.8663, knn10 0.8923, ice 0.9106, knn5 0.9247, condexp 0.9312, lgbm 0.9362, hgb 0.9392, softimpute 0.9694, missforest 0.9949
  -> loss
wall-robot-navigation_20nan: decoder 0.6174 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.6072): +0.0102 [+0.0056, +0.0148], by seed +0.0090, +0.0063, +0.0154 -> worse
  decoder - tuned bar (0.5988): +0.0186 [+0.0147, +0.0226], by seed +0.0204, +0.0152, +0.0204 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.5968): +0.0206 [+0.0158, +0.0253], by seed +0.0235, +0.0155, +0.0227 -> worse
  mean impute_score: missforest 0.5968, lgbm 0.6075, hgb 0.6090, decoder 0.6174, knn5 0.6588, knn10 0.6678, condexp 0.8146, ice 0.8192, mean_mode 1.0000, softimpute 1.0402
  mean rmse_num_z: missforest 0.5934, lgbm 0.6040, hgb 0.6055, decoder 0.6139, knn5 0.6550, knn10 0.6640, condexp 0.8100, ice 0.8145, mean_mode 0.9944, softimpute 1.0342
  mean mae_num_z: missforest 0.3189, decoder 0.3274, knn5 0.3324, lgbm 0.3369, hgb 0.3375, knn10 0.3662, condexp 0.5501, ice 0.5515, mean_mode 0.7446, softimpute 0.7526
  -> loss
wall-robot-navigation_40nan: decoder 0.6618 over 15 folds
  decoder - bar, best by run ['knn5'] (0.6636): -0.0019 [-0.0077, +0.0039], by seed -0.0052, -0.0006, +0.0002 -> none
  decoder - tuned bar (0.6652): -0.0034 [-0.0091, +0.0022], by seed -0.0052, -0.0027, -0.0024 -> none
  decoder - strong tier (beside), best by run ['missforest'] (0.6851): -0.0233 [-0.0286, -0.0180], by seed -0.0244, -0.0215, -0.0241 -> better
  mean impute_score: decoder 0.6618, knn5 0.6636, knn10 0.6722, hgb 0.6805, lgbm 0.6809, missforest 0.6851, condexp 0.8416, ice 0.9225, mean_mode 1.0000, softimpute 1.1331
  mean rmse_num_z: decoder 0.6600, knn5 0.6618, knn10 0.6703, hgb 0.6786, lgbm 0.6790, missforest 0.6832, condexp 0.8393, ice 0.9199, mean_mode 0.9972, softimpute 1.1299
  mean mae_num_z: knn5 0.3564, decoder 0.3772, knn10 0.3910, missforest 0.3985, lgbm 0.4149, hgb 0.4152, condexp 0.5782, ice 0.6431, mean_mode 0.7473, softimpute 0.8172
  -> neither
wall-robot-navigation_60nan: decoder 0.7614 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.7808): -0.0194 [-0.0228, -0.0160], by seed -0.0238, -0.0180, -0.0164 -> better
  decoder - tuned bar (0.7763): -0.0150 [-0.0183, -0.0116], by seed -0.0183, -0.0143, -0.0124 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.8436): -0.0822 [-0.0928, -0.0716], by seed -0.0914, -0.0786, -0.0767 -> better
  mean impute_score: decoder 0.7614, lgbm 0.7808, hgb 0.7819, knn10 0.8195, missforest 0.8436, condexp 0.8783, knn5 0.8799, ice 0.9207, softimpute 0.9973, mean_mode 1.0000
  mean rmse_num_z: decoder 0.7619, lgbm 0.7813, hgb 0.7824, knn10 0.8201, missforest 0.8441, condexp 0.8789, knn5 0.8806, ice 0.9213, softimpute 0.9980, mean_mode 1.0007
  mean mae_num_z: decoder 0.4675, lgbm 0.5142, hgb 0.5151, missforest 0.5260, knn10 0.5559, knn5 0.5924, condexp 0.6158, ice 0.6483, softimpute 0.7188, mean_mode 0.7463
  -> win
wall-robot-navigation_80nan: decoder 0.9135 over 15 folds
  decoder - bar, best by run ['hgb'] (0.9278): -0.0144 [-0.0163, -0.0124], by seed -0.0133, -0.0132, -0.0166 -> better
  decoder - tuned bar (0.8981): +0.0154 [+0.0131, +0.0177], by seed +0.0173, +0.0147, +0.0141 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (0.9383): -0.0248 [-0.0268, -0.0228], by seed -0.0230, -0.0258, -0.0257 -> better
  mean impute_score: decoder 0.9135, hgb 0.9278, lgbm 0.9297, condexp 0.9383, knn10 0.9388, knn5 0.9829, ice 0.9901, softimpute 0.9905, mean_mode 1.0000, missforest 1.0127
  mean rmse_num_z: decoder 0.9186, hgb 0.9331, lgbm 0.9349, condexp 0.9436, knn10 0.9441, knn5 0.9885, ice 0.9957, softimpute 0.9961, mean_mode 1.0057, missforest 1.0184
  mean mae_num_z: decoder 0.6459, hgb 0.6577, lgbm 0.6600, knn10 0.6683, missforest 0.6768, condexp 0.6774, knn5 0.6949, softimpute 0.7268, ice 0.7320, mean_mode 0.7482
  -> loss
tic-tac-toe_20nan: decoder 0.7214 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.8403): -0.1189 [-0.1424, -0.0953], by seed -0.1118, -0.1084, -0.1365 -> better
  decoder - tuned bar (0.7842): -0.0627 [-0.0920, -0.0335], by seed -0.0910, -0.0427, -0.0545 -> better
  decoder - strong tier (beside), best by run ['ice'] (0.7668): -0.0454 [-0.0712, -0.0195], by seed -0.0545, -0.0317, -0.0499 -> better
  mean impute_score: decoder 0.7214, ice 0.7668, lgbm 0.8513, hgb 0.8573, knn10 0.9539, missforest 0.9578, condexp 1.0000, mean_mode 1.0000, softimpute 1.0000, knn5 1.0593
  mean acc_cat: knn5 0.3746, mean_mode 0.4080, condexp 0.4080, softimpute 0.4080, missforest 0.4340, knn10 0.4364, hgb 0.4934, lgbm 0.4970, ice 0.5463, decoder 0.5736
  mean macro_f1_cat: mean_mode 0.1916, condexp 0.1916, softimpute 0.1916, knn5 0.3511, missforest 0.3724, knn10 0.3862, hgb 0.4406, lgbm 0.4435, decoder 0.4636, ice 0.4689
  -> win
tic-tac-toe_40nan: decoder 0.8780 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.9434): -0.0654 [-0.0867, -0.0441], by seed -0.0903, -0.0426, -0.0633 -> better
  decoder - tuned bar (0.8886): -0.0107 [-0.0370, +0.0157], by seed -0.0473, +0.0003, +0.0150 -> none
  decoder - strong tier (beside), best by run ['ice'] (0.9344): -0.0565 [-0.0786, -0.0343], by seed -0.0844, -0.0637, -0.0214 -> better
  mean impute_score: decoder 0.8780, ice 0.9344, lgbm 0.9480, hgb 0.9540, condexp 1.0000, mean_mode 1.0000, softimpute 1.0000, missforest 1.0092, knn10 1.0115, knn5 1.0771
  mean acc_cat: knn5 0.3724, knn10 0.4105, missforest 0.4119, mean_mode 0.4169, condexp 0.4169, softimpute 0.4169, hgb 0.4439, lgbm 0.4474, ice 0.4554, decoder 0.4883
  mean macro_f1_cat: mean_mode 0.1953, condexp 0.1953, softimpute 0.1953, missforest 0.3409, knn5 0.3521, knn10 0.3626, decoder 0.3743, hgb 0.3978, ice 0.3985, lgbm 0.3986
  -> neither
tic-tac-toe_60nan: decoder 0.9670 over 15 folds
  decoder - bar, best by run ['lgbm', 'mean_mode'] (0.9958): -0.0288 [-0.0455, -0.0121], by seed -0.0409, -0.0240, -0.0216 -> better
  decoder - tuned bar (0.9645): +0.0025 [-0.0077, +0.0127], by seed -0.0026, +0.0065, +0.0037 -> none
  decoder - strong tier (beside), best by run ['condexp'] (1.0000): -0.0330 [-0.0525, -0.0135], by seed -0.0533, -0.0240, -0.0216 -> better
  mean impute_score: decoder 0.9670, mean_mode 1.0000, condexp 1.0000, softimpute 1.0000, lgbm 1.0098, ice 1.0250, hgb 1.0320, missforest 1.0330, knn10 1.0365, knn5 1.0913
  mean acc_cat: knn5 0.3625, knn10 0.3945, missforest 0.3963, hgb 0.3970, ice 0.4012, lgbm 0.4102, condexp 0.4152, mean_mode 0.4152, softimpute 0.4152, decoder 0.4349
  mean macro_f1_cat: mean_mode 0.1946, condexp 0.1946, softimpute 0.1946, missforest 0.3043, decoder 0.3262, ice 0.3422, knn5 0.3431, knn10 0.3498, hgb 0.3551, lgbm 0.3638
  -> neither
tic-tac-toe_80nan: decoder 1.0111 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0111 [-0.0021, +0.0243], by seed +0.0124, +0.0112, +0.0098 -> none
  decoder - tuned bar (1.0000): +0.0111 [-0.0021, +0.0243], by seed +0.0124, +0.0112, +0.0098 -> none
  decoder - strong tier (beside), best by run ['condexp'] (1.0000): +0.0111 [-0.0021, +0.0243], by seed +0.0124, +0.0112, +0.0098 -> none
  mean impute_score: mean_mode 1.0000, condexp 1.0000, softimpute 1.0000, decoder 1.0111, lgbm 1.0183, missforest 1.0388, knn10 1.0398, ice 1.0518, hgb 1.0664, knn5 1.0760
  mean acc_cat: knn5 0.3667, hgb 0.3724, ice 0.3808, knn10 0.3879, missforest 0.3884, lgbm 0.4006, decoder 0.4047, mean_mode 0.4112, condexp 0.4112, softimpute 0.4112
  mean macro_f1_cat: mean_mode 0.1935, condexp 0.1935, softimpute 0.1935, decoder 0.2586, missforest 0.2614, lgbm 0.2824, ice 0.2935, knn10 0.3271, hgb 0.3290, knn5 0.3316
  -> neither

OVER 12 VARIANTS: win 2 / neither 4 / loss 6 -> refuted
  climate-model-simulation-crashes: win 0 / neither 0 / loss 4
  wall-robot-navigation: win 1 / neither 1 / loss 2
  tic-tac-toe: win 1 / neither 3 / loss 0
  80nan: win 0 / neither 1 / loss 2
wall time per cell, minutes (from progress.log): K_wall-robot-navigation_80nan_s6237 66, K_wall-robot-navigation_60nan_s5080 72, K_wall-robot-navigation_60nan_s6237 67, K_wall-robot-navigation_80nan_s9623 68, K_wall-robot-navigation_80nan_s5080 67, K_wall-robot-navigation_60nan_s9623 72, K_wall-robot-navigation_40nan_s6237 53, K_wall-robot-navigation_20nan_s6237 52, K_wall-robot-navigation_40nan_s5080 51, K_wall-robot-navigation_40nan_s9623 50, K_wall-robot-navigation_20nan_s5080 50, K_wall-robot-navigation_20nan_s9623 50, K_tic-tac-toe_60nan_s6237 25, K_tic-tac-toe_80nan_s5080 25, K_tic-tac-toe_80nan_s9623 25, K_tic-tac-toe_80nan_s6237 25, K_tic-tac-toe_60nan_s9623 22, K_tic-tac-toe_60nan_s5080 22, K_tic-tac-toe_20nan_s6237 27, K_tic-tac-toe_40nan_s6237 26, K_tic-tac-toe_20nan_s9623 24, K_tic-tac-toe_40nan_s9623 27, K_tic-tac-toe_40nan_s5080 24, K_tic-tac-toe_20nan_s5080 26, K_climate-model-simulation-crashes_60nan_s9623 27, K_climate-model-simulation-crashes_80nan_s5080 26, K_climate-model-simulation-crashes_80nan_s6237 26, K_climate-model-simulation-crashes_60nan_s5080 26, K_climate-model-simulation-crashes_60nan_s6237 25, K_climate-model-simulation-crashes_80nan_s9623 25, K_climate-model-simulation-crashes_40nan_s5080 16, K_climate-model-simulation-crashes_20nan_s9623 15, K_climate-model-simulation-crashes_40nan_s6237 16, K_climate-model-simulation-crashes_20nan_s5080 17, K_climate-model-simulation-crashes_40nan_s9623 16, K_climate-model-simulation-crashes_20nan_s6237 17
```

**The call: refuted.** Of 12 variants, 2 wins, 4 neither and 6 losses. Both arms of the rule fire (4 or more
losses; 3 or fewer wins). On tables no run had seen, the default's standing against the bar, tuned or not, does not
hold.

**Per variant, by script from the printout** (differences in induced `impute_score`, plain 95% interval; the
opponent's mean after the comma):

| Variant | Decoder | Decoder − bar (best by run) | Call | Decoder − tuned bar | Call | Outcome |
|---|---|---|---|---|---|---|
| `climate-model-simulation-crashes_20nan` | 1.0120 | +0.0120 [+0.0020, +0.0220], mean_mode 1.0000 | worse | +0.0120 [+0.0020, +0.0220], 1.0000 | worse | loss |
| `climate-model-simulation-crashes_40nan` | 1.0051 | +0.0051 [+0.0019, +0.0082], mean_mode 1.0000 | worse | +0.0051 [+0.0019, +0.0082], 1.0000 | worse | loss |
| `climate-model-simulation-crashes_60nan` | 1.0042 | +0.0042 [+0.0021, +0.0064], mean_mode 1.0000 | worse | +0.0042 [+0.0021, +0.0064], 1.0000 | worse | loss |
| `climate-model-simulation-crashes_80nan` | 1.0028 | +0.0028 [+0.0010, +0.0045], mean_mode 1.0000 | worse | +0.0028 [+0.0010, +0.0045], 1.0000 | worse | loss |
| `wall-robot-navigation_20nan` | 0.6174 | +0.0102 [+0.0056, +0.0148], hgb, lgbm 0.6072 | worse | +0.0186 [+0.0147, +0.0226], 0.5988 | worse | loss |
| `wall-robot-navigation_40nan` | 0.6618 | -0.0019 [-0.0077, +0.0039], knn5 0.6636 | none | -0.0034 [-0.0091, +0.0022], 0.6652 | none | neither |
| `wall-robot-navigation_60nan` | 0.7614 | -0.0194 [-0.0228, -0.0160], lgbm 0.7808 | better | -0.0150 [-0.0183, -0.0116], 0.7763 | better | win |
| `wall-robot-navigation_80nan` | 0.9135 | -0.0144 [-0.0163, -0.0124], hgb 0.9278 | better | +0.0154 [+0.0131, +0.0177], 0.8981 | worse | loss |
| `tic-tac-toe_20nan` | 0.7214 | -0.1189 [-0.1424, -0.0953], hgb, lgbm 0.8403 | better | -0.0627 [-0.0920, -0.0335], 0.7842 | better | win |
| `tic-tac-toe_40nan` | 0.8780 | -0.0654 [-0.0867, -0.0441], hgb, lgbm 0.9434 | better | -0.0107 [-0.0370, +0.0157], 0.8886 | none | neither |
| `tic-tac-toe_60nan` | 0.9670 | -0.0288 [-0.0455, -0.0121], lgbm, mean_mode 0.9958 | better | +0.0025 [-0.0077, +0.0127], 0.9645 | none | neither |
| `tic-tac-toe_80nan` | 1.0111 | +0.0111 [-0.0021, +0.0243], mean_mode 1.0000 | none | +0.0111 [-0.0021, +0.0243], 1.0000 | none | neither |

**What the read shows:**

- **`climate-model-simulation-crashes`: four losses, all to the mean fill.** At every level the bar's best
  baseline and the tuned bar are the mean fill (1.0000): no imputer beats it, and the decoder is the nearest to it
  (+1.2%, +0.5%, +0.4%, +0.3% of the bar from 20 to 80nan). The ticket said before the first cell that a
  degenerate level is reported and counted, so they count. Post hoc and beside (by script on the complete table):
  the largest absolute pairwise correlation among its 20 features is 0.106 and the median 0.007, so the columns
  carry almost nothing about each other; the table was built from OpenML's file with no row or column removed
  (the selection record's hashes).
- **`wall-robot-navigation`: one win, one neither, two losses.** At 20nan the decoder is worse than both bars
  (HGB and LightGBM; +1.7% and +3.1%). At 80nan it is better than the untuned bar and worse than the tuned one.
- **`tic-tac-toe`: one win, three neither, no loss.** Better than the untuned bar at 20, 40 and 60nan; against the
  tuned bar only at 20nan.
- **The tuned bar moves three calls:** `wall-robot-navigation_80nan` from better to worse, `tic-tac-toe_40nan` and
  `_60nan` from better to none. Against the untuned bar alone the calls read 5 better, 2 no difference, 5 worse.
- **The call does not hinge on the degenerate table:** with its four losses counted as neither, the rule on 2 wins,
  8 neither and 2 losses still reads refuted (3 or fewer wins). No call is made on any subset.
- **Beside, the strong tier the runs log:** printed per variant above, no study-level call.

**Against the expectation** (wins on 7 or more of 12, the losses at 80nan): it failed on both halves. Two wins;
the six losses are at 20nan (2), 40nan (1), 60nan (1) and 80nan (2).

**What this cannot say** (as stated before the first cell): three tables, MCAR only, one seed set, no TabPFN. It
does not say why `wall-robot-navigation` at 20nan is lost: nothing was examined there. No table was substituted
and nothing was tuned on these tables.

**What follows:** no default change and no ADR. E195's "supported" on `biodeg` was against the untuned bar only,
its stated limit; this read shows the tuned bar moving three calls of twelve. A thesis sentence is the user's
call.

**Cost:** 36 cells in 3 h 33 min of wall time (22:40 to 02:13 GMT-3) on six queues, sharing the GPU with E195 and
E196; the tuned bar in 1 h 53 min on four lanes after its relaunch (00:35 to 02:28 GMT-3).

**Correction (2026-12-01 02:36 GMT-3), three sentences of this Outcome; the call does not change:**

- **"The decoder is the nearest to it" holds at 40, 60 and 80nan only.** At 20nan ICE is nearer the mean fill
  (1.0005 against the decoder's 1.0120), and the beside line calls the decoder worse than it.
- **"The columns carry almost nothing about each other" overstates a linear measure.** The check is Pearson
  correlation, which sees linear dependence only. What the printout adds: HGB, LightGBM and missForest, which can
  fit non-linear dependence, do not beat the mean fill at any level either.
- **The count of 2 wins, 8 neither and 2 losses is post hoc,** not a call of the study.
- Also from the printout: three of this table's four "worse" intervals lie wholly inside the 1% margin (40, 60 and
  80nan); the rule calls them worse because the interval excludes zero and every seed agrees.

**Pointer (2026-12-01 16:04 GMT-3):** the next table of each stratum in this ticket's order (`mfeat-zernike`, `segment`, `cmc`) was read as E198 ([ticket 87](87-new-tables-second-set.md)): supported, 7 wins, 5 neither and 0 losses of 12, exactly at the threshold. The two studies are not pooled; this Outcome stays refuted. Side by side, the evidence over six tables never run is mixed, one set each way.

**Pointer (2026-12-01 20:46 GMT-3):** the six tables left in this draw (`diabetes`, `steel-plates-fault`, `wdbc`, `texture`, `splice`, `churn`) were read as E200 ([ticket 89](89-new-tables-remaining.md)): mixed, 16 wins, 3 neither and 5 losses of 24, `splice` losing at all four levels. The three studies are not pooled; this Outcome stands as written.
