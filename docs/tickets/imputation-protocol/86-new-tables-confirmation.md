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

## Outcome

Not read yet.
