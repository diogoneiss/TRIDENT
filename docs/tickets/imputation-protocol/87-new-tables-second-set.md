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

## Outcome (read once 2026-12-01 16:01 GMT-3; written 2026-12-01 16:04 GMT-3)

**Correction of 2026-12-01 16:07 GMT-3** (the run record only; the call and every number of the read stand). As first written at 16:04 GMT-3 this Outcome (a) listed the times the tuned bar's `DONE` lines were seen as 15:06, 15:26 and after the read: one was also seen at 14:26. (b) said the third "by seed" value is seed 8126 without having checked it. Checked after: `report_common.verdict` keeps the order it is given, the runner's (3362, 5477, 8126), and seed 8126's own mean for `segment_20nan` against the bar, recomputed from its run, is +0.0247, the printed third value.

**Supported: 7 wins, 5 neither and 0 losses of 12.** The call sits exactly on the threshold: seven wins were
needed, and one fewer reads "mixed".

| table | win | neither | loss |
|---|---|---|---|
| `mfeat-zernike` | 4 | 0 | 0 |
| `segment` | 3 | 1 | 0 |
| `cmc` | 0 | 4 | 0 |
| 80nan, the three tables | 2 | 1 | 0 |

**What it means, as written before the first cell:** on these three tables the default beats both bars on most
variants. With E197 refuted, the evidence over six tables never run would be mixed, one set each way. It would not
show that the default generalises. The two studies are not pooled and no combined count is given; E197 stays
refuted.

**The expectation failed on both parts:** I expected 3 to 5 wins and 1 to 3 losses, "refuted" or "mixed".

### Per table

- **`mfeat-zernike`: four wins.** Better than both bars at every level, every seed agreeing, by −0.0416 to −0.0893
  against the tuned bar.
- **`segment`: three wins and one neither.** Better than both bars at 40, 60 and 80nan (−0.0452, −0.0399, −0.0320
  against the tuned bar). At 20nan no difference against either (+0.0004 against the bar, +0.0050 against the tuned
  bar, the seeds disagreeing in sign).
- **`cmc`: four neither.** Against the untuned bar the decoder is better at 20, 40 and 60nan (−0.0584, −0.0779,
  −0.0293); from 40nan up that bar's best is the mean fill. Against the tuned bar the three read "none" (−0.0089,
  −0.0101, −0.0145, the seeds disagreeing in sign in each). At 80nan both bars are the mean fill (1.0000) and the
  decoder reads 1.0050, "none". "Neither" is not equivalence: these lines carry no margin claim.
- **The tuned bar moved three calls,** all on `cmc` at 20 to 60nan, from "better" to "none". Its mean is below the
  untuned bar's on every variant but `cmc_80nan`, where both are the mean fill.

### Beside, no call

- **The strong tier the runs log:** `mfeat-zernike` better at 20 to 60nan and worse at 80nan (+0.0185, against
  `condexp`); `segment` no difference at all four levels; `cmc` no difference at 20nan, better at 40 and 60nan,
  worse at 80nan (+0.0133).
- **Column dependence** (the table recorded before the first cell): it does not order the three tables. `segment`
  (median 0.080) has three wins and `cmc` (0.090) has none; `mfeat-zernike` (0.205) has four. Nothing is called.
- **Machines.** In every "by seed" triple the third value is seed 8126, which ran on medusa1: seed and machine are
  not separable there. For that seed the decoder against the tuned bar is across machines; the mean-fill assert
  passed on all twelve of its cells. Post hoc, by script over the printout: of the five "none" lines with one seed
  alone in its sign, that seed is 8126 in three (`segment_20nan` against each bar, `cmc_20nan` against the tuned
  bar) and 3362 in two (`cmc_40nan` and `cmc_60nan` against the tuned bar). `cmc_80nan`'s lines print +0.0131, +0.0000
  and +0.0019 and are left out of the count. No call and no explanation.
- **Wall times:** the printed line covers gorgona8's 24 cells only (12 to 32 minutes a cell, six at a time).
  medusa1's twelve took 10 to 18 minutes each, two at a time after the first two (from its `progress.log`).

### What this does not say

- Not that the default generalises: three tables, exactly at the threshold, beside a refuted set of three.
- Nothing about `cmc` beyond "not better than the tuned bar there by this rule"; no equivalence is claimed.
- MCAR only; one seed set; no TabPFN and no offline strong-tier arm; a benchmark suite's tables.
- The twin split for `segment` and `cmc` is not read yet (below).
- No default change, no ADR. A thesis sentence is the user's call.

### Run record

- **Runs:** 36 of 36, none failed: gorgona8's 24 (seeds 3362 and 5477) from 13:03 to 14:44 GMT-3, medusa1's 12
  (seed 8126, GPU 1) from 13:04 to 14:48. The store holds 36 finished parent runs under
  `experiment = new-tables-2-2026-12-01`: 24 with `host = gorgona8`, 12 with `host = medusa` (queried after the
  read).
- **The tuned bar:** 36 files on gorgona8's CPU, four lanes with `OMP_NUM_THREADS=4`, the first at 14:19 and the
  last at 16:00 GMT-3, no failure; 174 s to 2,441 s a seed (means: `mfeat-zernike` 1,668 s, `segment` 386 s, `cmc`
  292 s). Only the `DONE` lines of its logs were read (durations), at 15:06, 15:26 and after the read.
- **Before the read, no score printed:** the mean-fill assert on `mfeat-zernike_80nan` for seed 3362 (14:28) and,
  across machines, for seed 8126 (14:48); the copy of medusa1's run directories compared by hash (14:49); at 16:00,
  on all 36 cells, the tuned-bar files' shape, the mean-fill assert, a count of non-finite values in the score
  columns (none; `segment` has a constant column), and `block()`, `summary()` and `wall_times()` on the real
  frames with fabricated tuned arrays, their output discarded. Counts and exit codes were seen.
- **The read:** 16:01:01 GMT-3, exit 0, nothing on stderr, the output opened once. It is below, whole.
- **After the read:** the post hoc seed count, the store query and the tuned bar's durations, by script.
- **Owed, a dated addition:** the twin split for `segment` and `cmc` (`metric_panel.py --baselines
  --cell_suffix _K`), launched on CPU at 16:01 GMT-3 after the read; descriptive, no call.

### The read, unedited

```
mfeat-zernike_20nan: decoder 0.2846 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.3297): -0.0452 [-0.0491, -0.0413], by seed -0.0476, -0.0434, -0.0444 -> better
  decoder - tuned bar (0.3262): -0.0416 [-0.0457, -0.0376], by seed -0.0446, -0.0398, -0.0406 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.3175): -0.0330 [-0.0369, -0.0290], by seed -0.0329, -0.0309, -0.0351 -> better
  mean impute_score: decoder 0.2846, missforest 0.3175, hgb 0.3300, lgbm 0.3301, ice 0.3473, condexp 0.3492, knn5 0.4600, softimpute 0.4635, knn10 0.4639, mean_mode 1.0000
  mean rmse_num_z: decoder 0.2819, missforest 0.3147, hgb 0.3270, lgbm 0.3271, ice 0.3441, condexp 0.3460, knn5 0.4558, softimpute 0.4594, knn10 0.4598, mean_mode 0.9911
  mean mae_num_z: decoder 0.1836, ice 0.1858, missforest 0.1895, lgbm 0.2005, hgb 0.2007, condexp 0.2298, softimpute 0.3203, knn5 0.3406, knn10 0.3458, mean_mode 0.7938
  -> win
mfeat-zernike_40nan: decoder 0.3824 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.4638): -0.0814 [-0.0851, -0.0778], by seed -0.0821, -0.0807, -0.0815 -> better
  decoder - tuned bar (0.4592): -0.0768 [-0.0805, -0.0730], by seed -0.0775, -0.0764, -0.0764 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.4136): -0.0312 [-0.0351, -0.0274], by seed -0.0321, -0.0308, -0.0308 -> better
  mean impute_score: decoder 0.3824, missforest 0.4136, ice 0.4624, lgbm 0.4638, hgb 0.4643, condexp 0.4706, knn10 0.5353, knn5 0.5376, softimpute 0.5426, mean_mode 1.0000
  mean rmse_num_z: decoder 0.3815, missforest 0.4127, ice 0.4613, lgbm 0.4628, hgb 0.4632, condexp 0.4696, knn10 0.5342, knn5 0.5365, softimpute 0.5414, mean_mode 0.9978
  mean mae_num_z: decoder 0.2538, missforest 0.2587, ice 0.2851, lgbm 0.3076, hgb 0.3080, condexp 0.3316, softimpute 0.3632, knn5 0.3974, knn10 0.3990, mean_mode 0.7957
  -> win
mfeat-zernike_60nan: decoder 0.5299 over 15 folds
  decoder - bar, best by run ['hgb'] (0.6238): -0.0939 [-0.0976, -0.0901], by seed -0.0961, -0.0912, -0.0943 -> better
  decoder - tuned bar (0.6192): -0.0893 [-0.0934, -0.0853], by seed -0.0914, -0.0865, -0.0901 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.5553): -0.0254 [-0.0292, -0.0215], by seed -0.0259, -0.0227, -0.0274 -> better
  mean impute_score: decoder 0.5299, missforest 0.5553, condexp 0.5921, hgb 0.6238, lgbm 0.6243, ice 0.6588, knn10 0.7412, softimpute 0.7512, knn5 0.7818, mean_mode 1.0000
  mean rmse_num_z: decoder 0.5334, missforest 0.5589, condexp 0.5960, hgb 0.6279, lgbm 0.6285, ice 0.6632, knn10 0.7462, softimpute 0.7562, knn5 0.7870, mean_mode 1.0067
  mean mae_num_z: decoder 0.3713, missforest 0.3723, condexp 0.4369, hgb 0.4491, lgbm 0.4498, ice 0.4816, softimpute 0.4920, knn10 0.5602, knn5 0.5887, mean_mode 0.8036
  -> win
mfeat-zernike_80nan: decoder 0.7784 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.8641): -0.0857 [-0.0890, -0.0824], by seed -0.0888, -0.0831, -0.0852 -> better
  decoder - tuned bar (0.8390): -0.0606 [-0.0638, -0.0575], by seed -0.0642, -0.0577, -0.0601 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.7598): +0.0185 [+0.0157, +0.0214], by seed +0.0154, +0.0216, +0.0186 -> worse
  mean impute_score: condexp 0.7598, decoder 0.7784, missforest 0.7833, softimpute 0.8591, hgb 0.8642, lgbm 0.8647, ice 0.9444, knn10 0.9584, mean_mode 1.0000, knn5 1.0120
  mean rmse_num_z: condexp 0.7567, decoder 0.7751, missforest 0.7800, softimpute 0.8555, hgb 0.8606, lgbm 0.8611, ice 0.9405, knn10 0.9544, mean_mode 0.9958, knn5 1.0077
  mean mae_num_z: missforest 0.5646, condexp 0.5788, decoder 0.5872, softimpute 0.6402, hgb 0.6591, lgbm 0.6595, ice 0.7406, knn10 0.7450, knn5 0.7856, mean_mode 0.7962
  -> win
segment_20nan: decoder 0.5604 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.5600): +0.0004 [-0.0350, +0.0358], by seed -0.0162, -0.0072, +0.0247 -> none
  decoder - tuned bar (0.5555): +0.0050 [-0.0280, +0.0379], by seed -0.0022, -0.0063, +0.0234 -> none
  decoder - strong tier (beside), best by run ['missforest'] (0.5448): +0.0156 [-0.0126, +0.0439], by seed -0.0026, +0.0071, +0.0423 -> none
  mean impute_score: missforest 0.5448, decoder 0.5604, lgbm 0.5617, hgb 0.5642, knn5 0.6139, knn10 0.6221, ice 0.6407, condexp 0.6549, softimpute 0.8289, mean_mode 1.0000
  mean rmse_num_z: missforest 0.5803, decoder 0.5946, lgbm 0.5978, hgb 0.6010, knn5 0.6574, knn10 0.6666, ice 0.6798, condexp 0.6955, softimpute 0.8759, mean_mode 1.0602
  mean mae_num_z: missforest 0.1783, lgbm 0.2014, hgb 0.2022, knn5 0.2071, decoder 0.2084, knn10 0.2159, ice 0.2657, condexp 0.3028, softimpute 0.4163, mean_mode 0.6532
  -> neither
segment_40nan: decoder 0.5437 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.5964): -0.0527 [-0.0773, -0.0281], by seed -0.0554, -0.0444, -0.0583 -> better
  decoder - tuned bar (0.5889): -0.0452 [-0.0694, -0.0210], by seed -0.0531, -0.0385, -0.0440 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.5299): +0.0138 [-0.0066, +0.0342], by seed +0.0057, +0.0195, +0.0162 -> none
  mean impute_score: missforest 0.5299, decoder 0.5437, lgbm 0.5964, hgb 0.6000, condexp 0.6157, knn10 0.6733, ice 0.6792, knn5 0.7187, softimpute 0.8493, mean_mode 1.0000
  mean rmse_num_z: missforest 0.5085, decoder 0.5225, lgbm 0.5731, hgb 0.5765, condexp 0.5903, knn10 0.6475, ice 0.6517, knn5 0.6898, softimpute 0.8132, mean_mode 0.9584
  mean mae_num_z: missforest 0.1908, decoder 0.2187, lgbm 0.2357, hgb 0.2368, knn10 0.3049, ice 0.3074, condexp 0.3102, knn5 0.3384, softimpute 0.4151, mean_mode 0.6250
  -> win
segment_60nan: decoder 0.6649 over 15 folds
  decoder - bar, best by run ['hgb'] (0.7085): -0.0436 [-0.0637, -0.0234], by seed -0.0432, -0.0489, -0.0386 -> better
  decoder - tuned bar (0.7048): -0.0399 [-0.0586, -0.0211], by seed -0.0330, -0.0496, -0.0370 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6852): -0.0203 [-0.0479, +0.0073], by seed -0.0138, -0.0302, -0.0169 -> none
  mean impute_score: decoder 0.6649, missforest 0.6852, hgb 0.7085, condexp 0.7095, lgbm 0.7106, ice 0.7543, softimpute 0.8445, knn10 0.9767, mean_mode 1.0000, knn5 1.0385
  mean rmse_num_z: decoder 0.6736, missforest 0.6919, condexp 0.7158, hgb 0.7168, lgbm 0.7189, ice 0.7612, softimpute 0.8511, knn10 0.9837, mean_mode 1.0069, knn5 1.0448
  mean mae_num_z: missforest 0.2856, decoder 0.2934, hgb 0.3350, lgbm 0.3366, condexp 0.3665, ice 0.3999, softimpute 0.4287, knn10 0.5896, knn5 0.6312, mean_mode 0.6346
  -> win
segment_80nan: decoder 0.8319 over 15 folds
  decoder - bar, best by run ['hgb'] (0.8791): -0.0472 [-0.0589, -0.0355], by seed -0.0420, -0.0529, -0.0467 -> better
  decoder - tuned bar (0.8639): -0.0320 [-0.0412, -0.0228], by seed -0.0240, -0.0412, -0.0308 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.8403): -0.0085 [-0.0201, +0.0032], by seed -0.0084, -0.0114, -0.0055 -> none
  mean impute_score: decoder 0.8319, condexp 0.8403, missforest 0.8624, hgb 0.8791, lgbm 0.8810, softimpute 0.8876, ice 0.9469, knn10 0.9712, mean_mode 1.0000, knn5 1.0026
  mean rmse_num_z: decoder 0.9173, condexp 0.9242, missforest 0.9465, hgb 0.9662, lgbm 0.9681, softimpute 0.9737, ice 1.0364, knn10 1.0635, mean_mode 1.0941, knn5 1.0965
  mean mae_num_z: missforest 0.4295, decoder 0.4498, condexp 0.4793, hgb 0.5083, lgbm 0.5106, softimpute 0.5304, knn10 0.5909, ice 0.6021, knn5 0.6092, mean_mode 0.6537
  -> win
cmc_20nan: decoder 0.8992 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.9575): -0.0584 [-0.0812, -0.0355], by seed -0.0592, -0.0383, -0.0775 -> better
  decoder - tuned bar (0.9080): -0.0089 [-0.0298, +0.0121], by seed +0.0061, +0.0044, -0.0372 -> none
  decoder - strong tier (beside), best by run ['ice'] (0.8954): +0.0037 [-0.0160, +0.0235], by seed +0.0062, +0.0136, -0.0087 -> none
  mean impute_score: ice 0.8954, decoder 0.8992, missforest 0.9482, lgbm 0.9575, condexp 0.9728, hgb 0.9751, softimpute 0.9786, mean_mode 1.0000, knn10 1.0086, knn5 1.0620
  mean rmse_num_z: missforest 0.8687, decoder 0.8718, ice 0.8759, condexp 0.8771, softimpute 0.9023, lgbm 0.9046, hgb 0.9076, knn10 0.9750, mean_mode 0.9997, knn5 1.0389
  mean mae_num_z: ice 0.6752, decoder 0.6764, missforest 0.6781, condexp 0.6936, lgbm 0.6971, hgb 0.7020, softimpute 0.7033, knn10 0.7809, mean_mode 0.8132, knn5 0.8311
  mean acc_cat: knn5 0.5959, knn10 0.6146, mean_mode 0.6204, condexp 0.6204, softimpute 0.6204, hgb 0.6233, lgbm 0.6316, missforest 0.6321, decoder 0.6561, ice 0.6588
  mean macro_f1_cat: mean_mode 0.2851, condexp 0.2851, softimpute 0.2851, knn10 0.3981, decoder 0.4101, knn5 0.4153, hgb 0.4311, lgbm 0.4374, missforest 0.4415, ice 0.4491
  -> neither
cmc_40nan: decoder 0.9221 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): -0.0779 [-0.0908, -0.0651], by seed -0.0616, -0.0831, -0.0891 -> better
  decoder - tuned bar (0.9321): -0.0101 [-0.0251, +0.0050], by seed +0.0079, -0.0170, -0.0211 -> none
  decoder - strong tier (beside), best by run ['condexp', 'ice'] (0.9795): -0.0574 [-0.0707, -0.0441], by seed -0.0424, -0.0600, -0.0699 -> better
  mean impute_score: decoder 0.9221, condexp 0.9807, softimpute 0.9856, ice 0.9858, mean_mode 1.0000, knn10 1.0155, hgb 1.0162, lgbm 1.0192, missforest 1.0248, knn5 1.0815
  mean rmse_num_z: decoder 0.9313, condexp 0.9481, missforest 0.9637, softimpute 0.9711, lgbm 0.9798, hgb 0.9866, ice 1.0078, mean_mode 1.0378, knn10 1.0580, knn5 1.1095
  mean mae_num_z: decoder 0.7224, condexp 0.7339, missforest 0.7471, softimpute 0.7482, lgbm 0.7520, hgb 0.7562, ice 0.7783, knn10 0.8290, mean_mode 0.8327, knn5 0.8729
  mean acc_cat: knn5 0.5986, missforest 0.6107, lgbm 0.6151, hgb 0.6173, knn10 0.6249, mean_mode 0.6299, condexp 0.6299, softimpute 0.6299, ice 0.6339, decoder 0.6564
  mean macro_f1_cat: mean_mode 0.2864, condexp 0.2864, softimpute 0.2864, knn10 0.3782, knn5 0.3830, decoder 0.3873, missforest 0.3978, lgbm 0.4273, hgb 0.4314, ice 0.4341
  -> neither
cmc_60nan: decoder 0.9707 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): -0.0293 [-0.0405, -0.0181], by seed -0.0140, -0.0302, -0.0437 -> better
  decoder - tuned bar (0.9852): -0.0145 [-0.0300, +0.0009], by seed +0.0095, -0.0229, -0.0302 -> none
  decoder - strong tier (beside), best by run ['condexp'] (0.9868): -0.0161 [-0.0280, -0.0043], by seed -0.0007, -0.0171, -0.0307 -> better
  mean impute_score: decoder 0.9707, condexp 0.9868, softimpute 0.9923, mean_mode 1.0000, ice 1.0260, knn10 1.0341, missforest 1.0524, lgbm 1.0660, hgb 1.0746, knn5 1.1025
  mean rmse_num_z: condexp 0.9197, decoder 0.9256, softimpute 0.9436, lgbm 0.9545, missforest 0.9649, hgb 0.9750, mean_mode 0.9777, knn10 0.9957, knn5 1.0392, ice 1.0503
  mean mae_num_z: decoder 0.7359, condexp 0.7400, softimpute 0.7520, lgbm 0.7573, missforest 0.7624, hgb 0.7669, knn10 0.7999, mean_mode 0.8027, ice 0.8250, knn5 0.8274
  mean acc_cat: knn5 0.5878, hgb 0.5941, lgbm 0.5960, missforest 0.6037, knn10 0.6156, ice 0.6252, condexp 0.6297, mean_mode 0.6297, softimpute 0.6297, decoder 0.6381
  mean macro_f1_cat: mean_mode 0.2864, condexp 0.2864, softimpute 0.2864, decoder 0.3651, knn5 0.3667, knn10 0.3686, lgbm 0.3921, missforest 0.3952, hgb 0.3958, ice 0.3993
  -> neither
cmc_80nan: decoder 1.0050 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0050 [-0.0044, +0.0145], by seed +0.0131, +0.0000, +0.0019 -> none
  decoder - tuned bar (1.0000): +0.0050 [-0.0044, +0.0145], by seed +0.0131, +0.0000, +0.0019 -> none
  decoder - strong tier (beside), best by run ['condexp', 'softimpute'] (0.9917): +0.0133 [+0.0040, +0.0227], by seed +0.0212, +0.0083, +0.0106 -> worse
  mean impute_score: condexp 0.9917, softimpute 0.9919, mean_mode 1.0000, decoder 1.0050, knn10 1.0362, ice 1.0374, lgbm 1.0446, hgb 1.0544, missforest 1.0699, knn5 1.0814
  mean rmse_num_z: condexp 0.9298, softimpute 0.9305, lgbm 0.9552, decoder 0.9557, mean_mode 0.9662, hgb 0.9818, knn10 0.9878, missforest 1.0071, knn5 1.0236, ice 1.0400
  mean mae_num_z: softimpute 0.7472, condexp 0.7482, lgbm 0.7639, decoder 0.7692, mean_mode 0.7801, hgb 0.7808, missforest 0.7925, knn10 0.7936, knn5 0.8207, ice 0.8226
  mean acc_cat: knn5 0.5907, missforest 0.5945, hgb 0.5992, lgbm 0.6011, knn10 0.6086, ice 0.6137, decoder 0.6201, mean_mode 0.6237, condexp 0.6237, softimpute 0.6237
  mean macro_f1_cat: mean_mode 0.2847, condexp 0.2847, softimpute 0.2847, decoder 0.3081, knn10 0.3338, ice 0.3374, lgbm 0.3409, missforest 0.3415, knn5 0.3464, hgb 0.3547
  -> neither

OVER 12 VARIANTS: win 7 / neither 5 / loss 0 -> supported
  mfeat-zernike: win 4 / neither 0 / loss 0
  segment: win 3 / neither 1 / loss 0
  cmc: win 0 / neither 4 / loss 0
  80nan: win 2 / neither 1 / loss 0
wall time per cell, minutes (from progress.log): K_segment_80nan_s3362 26, K_segment_60nan_s5477 26, K_segment_80nan_s5477 26, K_segment_40nan_s5477 26, K_segment_60nan_s3362 28, K_segment_40nan_s3362 28, K_segment_20nan_s3362 20, K_mfeat-zernike_80nan_s5477 28, K_mfeat-zernike_60nan_s5477 27, K_segment_20nan_s5477 19, K_mfeat-zernike_80nan_s3362 27, K_mfeat-zernike_60nan_s3362 27, K_cmc_80nan_s5477 12, K_cmc_80nan_s3362 12, K_mfeat-zernike_20nan_s5477 32, K_mfeat-zernike_40nan_s5477 31, K_mfeat-zernike_40nan_s3362 32, K_mfeat-zernike_20nan_s3362 31, K_cmc_60nan_s3362 19, K_cmc_60nan_s5477 17, K_cmc_20nan_s5477 14, K_cmc_40nan_s5477 14, K_cmc_40nan_s3362 15, K_cmc_20nan_s3362 13
```

## Addition (2026-12-01 16:10 GMT-3): the twin split for `segment` and `cmc`, beside, no call

Registered before the first cell and run after the primary's read: `metric_panel.py --baselines --cell_suffix _K`
on the 24 runs of the two tables (CPU, 16:01 to 16:09 GMT-3, no failure), then one table by script
(shape checked first with no value printed; read at 16:10 GMT-3, exit 0, pasted whole below).

- **What it is:** `impute_score` on the scored cells of rows whose complete feature vector also appears in the
  training fold (twin) and on the other cells, for the decoder's ledger fills and for each baseline family as
  `metric_panel.py` refits it (untuned). Each subset is normalised by the mean fill on that subset. The "bar's
  best there" is picked per subset by its mean, which favours the bar. Means over 15 folds, no interval, no call.
- **Shares:** 9.5% to 10.6% of `cmc`'s scored cells and 13.8% to 14.0% of `segment`'s are in twin rows. These count
  twins in the training fold; the build's 14.3% and 19.3% are rows with a twin anywhere in the table.
- **The decoder minus the bar's best has the same sign on twin and other cells on 7 of 8 variants.** The exception
  is `segment_20nan`: on twin cells LightGBM is ahead by 0.0817, on the other cells the decoder is ahead by 0.0136.
  That variant is the table's one "neither" in the primary.
- On `cmc_80nan` the decoder is behind the mean fill on both subsets (+0.0193 and +0.0040), as in the primary.
- **It changes no call.** It does not say twins explain `segment_20nan`: one variant, means only, the subset's
  opponent chosen after the fact.

```
impute_score on the scored cells of rows with a twin in the training fold (twin) and on the other cells (other); means over 3 seeds x 5 folds; 'model' is the decoder
cmc_20nan: share of scored cells in twin rows 0.095
  twin: model 0.7889, mean_mode 1.0000, knn5 1.1014, knn10 0.9442, hgb 0.8491, lgbm 0.8765, missforest 0.7911; decoder minus the bar's best there (hgb) -0.0602
  other: model 0.9069, mean_mode 1.0000, knn5 1.0628, knn10 1.0097, hgb 0.9851, lgbm 0.9640, missforest 0.9602; decoder minus the bar's best there (lgbm) -0.0571
cmc_40nan: share of scored cells in twin rows 0.099
  twin: model 0.7535, mean_mode 1.0000, knn5 1.1410, knn10 0.9093, hgb 1.0842, lgbm 1.0583, missforest 0.9948; decoder minus the bar's best there (knn10) -0.1558
  other: model 0.9324, mean_mode 1.0000, knn5 1.0760, knn10 1.0231, hgb 1.0121, lgbm 1.0162, missforest 1.0258; decoder minus the bar's best there (mean_mode) -0.0676
cmc_60nan: share of scored cells in twin rows 0.105
  twin: model 0.9104, mean_mode 1.0000, knn5 1.2140, knn10 1.0549, hgb 1.2223, lgbm 1.1826, missforest 1.2496; decoder minus the bar's best there (mean_mode) -0.0896
  other: model 0.9750, mean_mode 1.0000, knn5 1.0942, knn10 1.0318, hgb 1.0647, lgbm 1.0577, missforest 1.0387; decoder minus the bar's best there (mean_mode) -0.0250
cmc_80nan: share of scored cells in twin rows 0.106
  twin: model 1.0193, mean_mode 1.0000, knn5 1.2582, knn10 1.1384, hgb 1.1033, lgbm 1.1252, missforest 1.2174; decoder minus the bar's best there (mean_mode) +0.0193
  other: model 1.0040, mean_mode 1.0000, knn5 1.0682, knn10 1.0281, hgb 1.0504, lgbm 1.0387, missforest 1.0595; decoder minus the bar's best there (mean_mode) +0.0040
segment_20nan: share of scored cells in twin rows 0.138
  twin: model 0.5557, mean_mode 1.0000, knn5 0.5494, knn10 0.5945, hgb 0.4761, lgbm 0.4740, missforest 0.5146; decoder minus the bar's best there (lgbm) +0.0817
  other: model 0.5589, mean_mode 1.0000, knn5 0.6138, knn10 0.6142, hgb 0.5753, lgbm 0.5724, missforest 0.5458; decoder minus the bar's best there (lgbm) -0.0136
segment_40nan: share of scored cells in twin rows 0.138
  twin: model 0.5539, mean_mode 1.0000, knn5 0.6948, knn10 0.6969, hgb 0.6198, lgbm 0.6198, missforest 0.5678; decoder minus the bar's best there (hgb) -0.0659
  other: model 0.5425, mean_mode 1.0000, knn5 0.7229, knn10 0.6650, hgb 0.5915, lgbm 0.5874, missforest 0.5193; decoder minus the bar's best there (lgbm) -0.0449
segment_60nan: share of scored cells in twin rows 0.139
  twin: model 0.7120, mean_mode 1.0000, knn5 1.0075, knn10 0.9617, hgb 0.7257, lgbm 0.7290, missforest 0.7109; decoder minus the bar's best there (hgb) -0.0137
  other: model 0.6440, mean_mode 1.0000, knn5 1.0454, knn10 0.9787, hgb 0.6951, lgbm 0.6974, missforest 0.6736; decoder minus the bar's best there (hgb) -0.0511
segment_80nan: share of scored cells in twin rows 0.140
  twin: model 0.8607, mean_mode 1.0000, knn5 1.0014, knn10 0.9794, hgb 0.8956, lgbm 0.8970, missforest 0.8969; decoder minus the bar's best there (hgb) -0.0349
  other: model 0.8161, mean_mode 1.0000, knn5 1.0033, knn10 0.9681, hgb 0.8686, lgbm 0.8706, missforest 0.8489; decoder minus the bar's best there (hgb) -0.0525
```

**Pointer (2026-12-01 20:46 GMT-3):** the six tables left in this draw (`diabetes`, `steel-plates-fault`, `wdbc`, `texture`, `splice`, `churn`) were read as E200 ([ticket 89](89-new-tables-remaining.md)): mixed, 16 wins, 3 neither and 5 losses of 24, `splice` losing at all four levels. The three studies are not pooled; this Outcome stands as written.
