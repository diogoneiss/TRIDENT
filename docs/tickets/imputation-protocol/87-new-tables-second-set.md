# Does the default's standing hold on the next three tables never run? (E198, T76; pre-registered 2026-12-01 13:00 GMT-3)

## Why

E197 ([ticket 86](86-new-tables-confirmation.md)) read the frozen default on three OpenML tables never run and
was refuted: 2 wins, 4 neither and 6 losses of 12, four of the losses on a table whose columns are nearly
uncorrelated (post hoc). Three tables are few, and one of them was degenerate for every imputer. This study reads
the next table of each stratum in the order E197 fixed before any metadata was fetched.

The user's go: 2026-12-01, "ok, rode! pode ocupar alguns gb da placa 1 da medusa1 tambem, acho que 16gb ta bom lá
como rule of thumb", to my proposal of the same day (the next tables in E197's seeded order, 36 runs, with the
tuned bar on CPU).

- **Hypothesis:** on these three tables, which no run has seen, the default decoder's fills are better than the
  bar's best baseline, tuned or not, on most variants.
- **Expectation, written before the first cell:** 3 to 5 wins and 1 to 3 losses of 12, so "refuted" or "mixed" by
  the rule below; I do not expect "supported". It rests on E197's two non-degenerate tables (2 wins and 2 losses
  of 8).

## What is and is not new here (disclosures)

- **The study was decided after E197's read.** Its tables come from an order fixed before that read
  (`datasets/new_tables.json`, seed 20261130, committed in `461fb54` before any metadata was fetched): the second
  table of each stratum. No table was chosen by hand.
- **Their metadata is seen** (rows, features, classes, in ticket 86's pool listing) **and so is what the build
  printed** (below). No score of any imputer on them exists: the store holds no parameter or tag starting with
  `mfeat-zernike`, `segment` or `cmc`, and no state directory on gorgona8 names them (checked by script on this
  date).
- **It is never pooled with E197.** E197 stays refuted whatever this reads.

## The tables (E197's selection rule, unchanged)

`mfeat-zernike` (stratum S: 2,000 rows, 47 numerical features, 10 classes), `segment` (stratum M: 2,310 rows, 19
numerical features, 7 classes) and `cmc` (stratum C: 1,473 rows, 2 numerical and 7 categorical features, 3
classes). Built by `datasets/select_new_tables.py build <dir> S=1 M=1 C=1`: OpenML's ARFF files (md5 checked
against OpenML's), no row and no column removed, variants by `generate_splits.py`'s functions and seeds. The raw
tables and `cmc`'s categorical list are in the repository; the variants are rebuilt by the script and pinned by
the hashes below.

- **Substitution** (E197's rule): the stratum's next table in the order, and only for a table whose first cell
  cannot train (a crash, not a score). Never after a score is seen. Recorded here with its cause.
- **No row and no column is removed.** A level that turns out degenerate is reported as such and still counted.
- **Confirmation tables from their first cell** (ADR 0026): nothing is tuned or chosen on them.
- **Seen while building, nothing changed for it:**
  - `segment` has a constant column, `region.pixel.count`. It stays.
  - Rows with a twin (a row whose complete feature vector appears in another row): `segment` 19.3%, `cmc` 14.3%,
    `mfeat-zernike` 0.6%.

The build's printout (the library's class-distribution log lines left out):

```
S mfeat-zernike (OpenML 22): (2000, 48), categorical 0, classes {1: 200, 2: 200, 3: 200, 4: 200, 5: 200, 6: 200, 7: 200, 8: 200, 9: 200, 10: 200}, rows with a twin 0.6%, constant columns []
  sha256 641de97eb0b28428  processed_datasets/mfeat-zernike/mfeat-zernike_00nan.csv
  sha256 cb99dd16753672ca  processed_datasets/mfeat-zernike/mfeat-zernike_20nan.csv
  sha256 b1d24cba1dfe7c0d  processed_datasets/mfeat-zernike/mfeat-zernike_40nan.csv
  sha256 e6f284fd6773b8d3  processed_datasets/mfeat-zernike/mfeat-zernike_60nan.csv
  sha256 25ee8cea54ccdb2b  processed_datasets/mfeat-zernike/mfeat-zernike_80nan.csv
  sha256 641de97eb0b28428  datasets_raw/mfeat-zernike.csv
M segment (OpenML 40984): (2310, 20), categorical 0, classes {'path': 330, 'foliage': 330, 'sky': 330, 'grass': 330, 'brickface': 330, 'cement': 330, 'window': 330}, rows with a twin 19.3%, constant columns ['region.pixel.count']
  sha256 eac26be79f3e20c0  processed_datasets/segment/segment_00nan.csv
  sha256 d9db7248f49ec109  processed_datasets/segment/segment_20nan.csv
  sha256 64cc85241d1d63cc  processed_datasets/segment/segment_40nan.csv
  sha256 1f2f1207837e383f  processed_datasets/segment/segment_60nan.csv
  sha256 ea160d6c4a1aa59e  processed_datasets/segment/segment_80nan.csv
  sha256 eac26be79f3e20c0  datasets_raw/segment.csv
C cmc (OpenML 23): (1473, 10), categorical 7, classes {1: 629, 3: 511, 2: 333}, rows with a twin 14.3%, constant columns []
  sha256 9757589cacaca0b2  processed_datasets/cmc/cmc_00nan.csv
  sha256 af0cde9bd7cd17d8  processed_datasets/cmc/cmc_20nan.csv
  sha256 c81eeba5a3739732  processed_datasets/cmc/cmc_40nan.csv
  sha256 72a9b110d5491cce  processed_datasets/cmc/cmc_60nan.csv
  sha256 c4875afb5a31eb5c  processed_datasets/cmc/cmc_80nan.csv
  sha256 9757589cacaca0b2  datasets_raw/cmc.csv
```

## Design and rule (fixed before the first cell; E197's, unchanged)

- **Variants:** each table at 20, 40, 60 and 80nan, MCAR gaps cut by `inject_nans` with its seeds: 12 variants.
- **Arm:** `K`, the imputation defaults of the checkout with no other flag and no promoted file. The 12 variants
  resolve to one configuration, the same hash E197's variants resolve to (`4e9b95103659`, printout below).
- **Cells:** 12 variants × seeds 3362/5477/8126, five folds each: 36 runs. The seeds appear in no store parameter,
  in no state directory of gorgona8 or medusa1, and in the repository only as data values of
  `datasets/datasets_raw/gas-drift.csv` (checked by script on this date; the store was the replica, with no run
  active).
- **Splits:** ADR 0026's, the development set's: `StratifiedKFold` with 5 folds by the run's seed, no grouped
  splits, the scored cells induced at `EVAL_MASK_RATE` 0.2.
- **Readout:** the run's headline `impute/induced/impute_score` (calibrated from 40nan up by ADR 0027).
- **Opponents:** the bar (the best of mean/mode, kNN-5, kNN-10, HGB and LightGBM, as the run scores them) and the
  tuned bar (E42's validation-only tuning of kNN, HGB and LightGBM on these folds, offline on CPU by
  `baseline_budget_run.py`, unchanged, with `OMP_NUM_THREADS=4`, all of it on gorgona8).
- **Per variant,** each difference (decoder minus opponent, paired per seed and fold, 15 replicates) is called by
  `report_common.verdict` with a margin of 1% of the opponent's mean. **Win:** "better" against both. **Loss:**
  "worse" against either. **Neither** otherwise.
- **Study-level call over the 12 variants:** **supported** with 7 or more wins and at most 1 loss; **refuted**
  with 4 or more losses or 3 or fewer wins; **mixed** otherwise. The 80nan subset and each table are reported
  apart, without a call.
- **What each call would mean, written now:**
  - **supported:** on these three tables the default beats both bars on most variants. With E197 refuted, the
    evidence over six tables never run would be mixed, one set each way. It would not show that the default
    generalises.
  - **refuted:** a second set of tables never run on which the standing does not hold. Claims about the standing
    against the bar would then be scoped to the tables the default was developed on and to `biodeg`.
  - **mixed:** neither of the above.
- **Beside, same rule, no study-level call:** the decoder against the strong tier the runs log. Descriptive:
  every scored imputer's means; wall times.
- **Beside, no call: column dependence.** E197's post hoc observation was that its lost table has nearly
  uncorrelated columns. The same statistic on the complete tables, computed before the first cell (absolute
  pairwise Pearson correlation between feature columns, categorical columns as dummies, constant columns left
  out; a linear measure):

  | table | columns | largest | median |
  |---|---|---|---|
  | `mfeat-zernike` | 47 | 0.998 | 0.205 |
  | `segment` | 18 | 0.999 | 0.080 |
  | `cmc` | 24 | 1.000 | 0.090 |
  | E197: `climate-model-simulation-crashes` | 20 | 0.106 | 0.007 |
  | E197: `wall-robot-navigation` | 24 | 0.627 | 0.157 |
  | E197: `tic-tac-toe` | 27 | 0.710 | 0.037 |

  None of the three new tables is near the lost table's level, so this study cannot test that observation at its
  low end. The numbers are printed for a later reading across tables; nothing is called from them. On a table with
  categorical columns the largest value can be between two dummies of one column.
- **Twins (ADR 0026):** for `segment` and `cmc` (5% or more of rows with a twin) the twin and no-twin score split
  is read beside, after the primary's read, by `metric_panel.py --baselines --cell_suffix _K` on the runs' fold
  ledgers: the decoder's and each baseline's `impute_score` on the cells of rows with a twin in the training fold
  and on the other cells. Descriptive, no call; it changes nothing above.
- **What it cannot say:** three tables; MCAR only; one seed set; no TabPFN and no offline strong-tier arm; the
  tables come from a benchmark suite many methods were developed on, though this one was not.
- **A crashed cell** is fixed and rerun from the start, and noted here.
- **What follows:** no default change and no ADR either way. A thesis sentence is the user's call.
- **Read once,** with the 36 runs and the 36 tuned-bar files done, by
  `NEW_TABLES_PICK=1 uv run --python 3.11 python -B scripts/experiments/new_tables_report.py`, which refuses a
  missing run, a cell with two finished runs or a missing tuned-bar file. Its self-test now walks the summary
  lines, where E197's first read crashed.

## Machines (fixed before the first cell)

- **gorgona8:** seeds 3362 and 5477, 24 cells in six queues (`QUEUE_SEEDS=3362,5477`). State directory
  `/scratch2/diogoneiss/trident-2026-12-01-new-tables-2`. MLflow tag `experiment = new-tables-2-2026-12-01`.
- **medusa1, GPU 1 only** (the user's words above; my reading: about 16 GB of that card for my processes): seed
  8126, 12 cells (`QUEUE_SEEDS=8126`), one queue at first and a second only if the first cell's peak memory leaves
  the total under 16 GB. State directory `/scratch/diogoneiss/trident-2026-12-01-new-tables-2`; runs logged to the
  leader's store and tagged by host. This is ADR 0035's split by seed. Every comparison the study reads against
  the bar is within one run, so within one machine. The tuned bar is computed on gorgona8 for all three seeds; the
  reader asserts that its mean fill scores equal the run's within 1e-6, which for seed 8126 is across machines.
  That assert is run alone, with no score printed, once the first medusa1 cell and its tuned-bar file exist.
- **Before medusa1's first cell:** its checkout is pulled to this commit, the variants are copied from gorgona8 and
  compared by sha256, and `--check` must print the same configuration hash.
- **Fallback, on scheduling grounds only:** a medusa1 cell that fails, or that has not started when gorgona8's 24
  cells are done, is run from the start on gorgona8. medusa1 is dropped with a dated note if a check above fails.
  Finished run directories are copied into gorgona8's state directory before the read. No score is read to decide
  any of this.
- **The tuned bar's lanes** start after E199's (the tuned bar on `biodeg`, [ticket 88](88-biodeg-tuned-bar.md)), so
  the 32 cores are not oversubscribed.

## Before the first cell (by script)

- `new_tables_report.py --selftest` with and without `NEW_TABLES_PICK=1`: passed. With the switch unset the runner
  still names E197's tables, seeds, state directory and experiment (asserted).
- `NEW_TABLES_PICK=1 new_tables_run.py --check`:

```
mfeat-zernike_20nan 4e9b95103659
mfeat-zernike_40nan 4e9b95103659
mfeat-zernike_60nan 4e9b95103659
mfeat-zernike_80nan 4e9b95103659
segment_20nan 4e9b95103659
segment_40nan 4e9b95103659
segment_60nan 4e9b95103659
segment_80nan 4e9b95103659
cmc_20nan 4e9b95103659
cmc_40nan 4e9b95103659
cmc_60nan 4e9b95103659
cmc_80nan 4e9b95103659
{"BATCH": 256, "DECODER_HEADS": "batched", "DECODE_CALIBRATION": "auto", "DECODE_CHECKPOINT": "induced", "DECODE_ENCODER_LR_SCALE": 1.0, "DECODE_FREEZE_EPOCHS": 0, "DECODE_GAP_TOKEN": "mask", "DECODE_MASK_WEIGHTING": "uniform", "DECODE_METRIC": "impute_score", "DECODE_PATIENCE": 0, "DECODE_SW_WEIGHT": 0.0, "DIM": 128, "DIM_FEED": 32, "DROPOUT": 0.2, "EMBEDDING_LOOKUP": "per_column", "ENCODER_FINAL_NORM": "none", "EPOCHS_DECODE": 450, "EPOCHS_PRE": 300, "EVAL_MASK_RATE": 0.2, "HEADS": 16, "HIDDEN_DIM": 16, "LAMBDA_NUM": 1.0, "LAYERS": 2, "LR_DECODE": 0.001, "LR_PRE": 0.00034, "LR_SCHEDULER": "cosine", "MIN_STEPS_PER_EPOCH": 0, "PRETRAIN_GAP_TOKEN": "null", "PRETRAIN_OBJECTIVE": "embedding_normalized", "PROB_MASCARA": 0.5, "TRAIN_ROWS": 0, "WEIGHT_DECAY_DECODE": 0.0019, "WEIGHT_DECAY_PRE": 0.005}
```

## Note (2026-12-01 13:36 GMT-3): launch, and medusa1's second queue

- Launched after the pre-registration commit (`afee44f`, pushed): gorgona8's six queues at 13:03 GMT-3; the tuned
  bar's lanes at 13:04 (E199's first, this study's after); medusa1's queue at 13:04, after its checkout was pulled
  to that commit, the 18 variant and split files compared equal by sha256 and `--check` printed the same hash
  (`4e9b95103659`).
- medusa1's first cell (`segment_80nan`, seed 8126) took 18 minutes and held 0.8 GB of GPU 1. As stated above, the
  single queue was stopped by its STOP file after its second cell (13:33) and relaunched as two queues
  (13:33 and 13:34), about 1.6 GB together. Another user's job holds 27 GB of that card since about 13:30.
- No score has been read.

## Note (2026-12-01 14:49 GMT-3): the 36 runs are done; no fallback was needed

- **gorgona8:** 24 of 24 cells, none failed, the last ended at 14:44:36 GMT-3. **medusa1:** 12 of 12 cells on GPU
  1, none failed, the last ended at 14:48:20. medusa1's last two cells started at 14:37:46 and 14:38:19, before
  gorgona8's last cell ended, so the fallback did not apply and no cell changed machine.
- **The cross-machine check passed (14:48 GMT-3, no score printed):** for `mfeat-zernike_80nan` seed 8126, the
  tuned bar's mean fill scores (gorgona8's CPU) equal the medusa1 run's within 1e-6. The same assert had passed
  within gorgona8 on seed 3362 at 14:28.
- **medusa1's twelve run directories were copied into gorgona8's state directory after that** (14:49): 216 files,
  their sha256 list identical on both sides. The 36 cells each have one finished run.
- The tuned bar has 6 of 36 files; the read waits for it. No score has been read.

## Outcome

Not read yet.
