# Does the default's standing hold on the six tables left in the draw? (E200, T78; pre-registered 2026-12-01 17:04 GMT-3)

## Why

Two sets of three OpenML tables never run have been read by one rule: E197 ([ticket 86](86-new-tables-confirmation.md))
refuted, 2 wins, 4 neither and 6 losses of 12; E198 ([ticket 87](87-new-tables-second-set.md)) supported, 7 wins, 5
neither and 0 losses, exactly at the threshold. The draw E197 fixed before any metadata was fetched holds six more
eligible tables. This study reads all six at once.

The user's go: 2026-12-01, "rode as tabelas restantes, medusa sim pode entrar", to my proposal of the same day.

- **Hypothesis:** on these six tables, which no run has seen, the default decoder's fills are better than the
  bar's best baseline, tuned or not, on most variants.
- **Expectation, written before the first cell:** 8 to 13 wins and 1 to 5 losses of 24, most likely "mixed". Per
  table, no call: `texture` 3 or 4 wins; `wdbc` and `steel-plates-fault` 2 or 3 each; `diabetes` 0 to 2; `splice`
  0 or 1; `churn` 0 or 1 wins and 1 to 3 losses.

## What this study is and is not (disclosures)

- **It was decided after both reads,** with the two earlier sets at one call each. It will look like a
  tie-breaker. It is not one: it is a call on its own 24 variants and overturns neither earlier study. The three
  stand side by side.
- **It is the last set this draw allows.** After it the pool of eligible tables is used up; no further set can be
  added by this rule.
- **My proposal of 15:06 GMT-3 said it would be decided before E198's read.** It was not: the go came after.
- **Their metadata is seen** (ticket 86's pool listing) **and so is what the build printed** (below). No score of
  any imputer on them exists: the store holds no parameter or tag starting with `diabetes`,
  `steel-plates-fault`, `wdbc`, `texture`, `splice` or `churn`, and no state directory on gorgona8 names them
  (checked by script on this date, on the live store).
- **Composition:** three tables of stratum S (`diabetes`, `steel-plates-fault`, `wdbc`), one of M (`texture`) and
  two of C (`splice`, `churn`), as the draw left them: half of the 24 variants are small numerical tables.

## The tables (E197's selection rule; one departure, for `splice`)

| table | stratum | rows | features | categorical | classes | rows with a twin |
|---|---|---|---|---|---|---|
| `diabetes` | S | 768 | 8 | 0 | 2 | 0.0% |
| `steel-plates-fault` | S | 1,941 | 27 | 0 | 7 | 0.0% |
| `wdbc` | S | 569 | 30 | 0 | 2 | 0.0% |
| `texture` | M | 5,500 | 40 | 0 | 11 | 1.0% |
| `splice` | C | 3,190 | 60 | 60 | 3 | 9.7% |
| `churn` | C | 5,000 | 20 | 4 | 2 | 0.0% |

Built by `datasets/select_new_tables.py build <dir>` with `S=2 M=2 C=2`, then `S=3 C=3`, then `S=4`: OpenML's ARFF
files (md5 checked), variants by `generate_splits.py`'s functions and seeds. The raw tables and the two
categorical lists are in the repository; the variants are pinned by the hashes below.

- **The departure: `splice` loses one column, `Instance_name`.** OpenML's file has 62 columns; its metadata counts
  60 features and marks `Instance_name` (the sequence's identifier) as an attribute to ignore. The first build
  attempt refused the table on its shape check. The rule applied, before any score: **the built table has exactly
  the columns OpenML's metadata counts.** With `Instance_name` the table would have 61 features and fail the
  selection's own 8-to-60 rule, so the table the draw selected is the 60-feature one.
  - This departs from E197's clause "no row and no column is removed". `climate-model-simulation-crashes` (E197)
    and `segment` (E198) kept their ignore-marked columns because the metadata counts them; `splice`'s is the
    only one the metadata leaves out.
  - The alternative not taken: drop `splice`, which has no substitute left in stratum C, and read 20 variants.
  - The user is told at launch and can object until the read; an amendment before any score would be recorded
    here.
- **Substitution:** none is possible (each stratum's order is used up). A table whose first cell cannot train (a
  crash, not a score) would be dropped, recorded here, and the thresholds rescaled by the arithmetic below.
- **No other row or column is removed.** A degenerate level is reported as such and still counted.
- **Confirmation tables from their first cell** (ADR 0026): nothing is tuned or chosen on them.

The build's printout (the library's class-distribution log lines left out; `splice` from its second attempt):

```
S diabetes (OpenML 37): (768, 9), categorical 0, classes {'tested_negative': 500, 'tested_positive': 268}, rows with a twin 0.0%, constant columns []
  sha256 55df503d66c3200b  processed_datasets/diabetes/diabetes_00nan.csv
  sha256 85f0183659c929fb  processed_datasets/diabetes/diabetes_20nan.csv
  sha256 6b7f187b973765cd  processed_datasets/diabetes/diabetes_40nan.csv
  sha256 c203f32cdd4244fe  processed_datasets/diabetes/diabetes_60nan.csv
  sha256 be96700fbc97a9c4  processed_datasets/diabetes/diabetes_80nan.csv
  sha256 55df503d66c3200b  datasets_raw/diabetes.csv
M texture (OpenML 40499): (5500, 41), categorical 0, classes {5: 500, 6: 500, 7: 500, 11: 500, 1: 500, 9: 500, 8: 500, 10: 500, 2: 500, 3: 500, 4: 500}, rows with a twin 1.0%, constant columns []
  sha256 e006bf3d6a9ca460  processed_datasets/texture/texture_00nan.csv
  sha256 46c31546c4de3c04  processed_datasets/texture/texture_20nan.csv
  sha256 8f926aba4fdfdbda  processed_datasets/texture/texture_40nan.csv
  sha256 8af10a6b190332e5  processed_datasets/texture/texture_60nan.csv
  sha256 beb172240362b0f3  processed_datasets/texture/texture_80nan.csv
  sha256 e006bf3d6a9ca460  datasets_raw/texture.csv
S steel-plates-fault (OpenML 40982): (1941, 28), categorical 0, classes {'Other_Faults': 673, 'Bumps': 402, 'K_Scratch': 391, 'Z_Scratch': 190, 'Pastry': 158, 'Stains': 72, 'Dirtiness': 55}, rows with a twin 0.0%, constant columns []
  sha256 bf477e90f2dc9aed  processed_datasets/steel-plates-fault/steel-plates-fault_00nan.csv
  sha256 e0a6692ffe2dfc6b  processed_datasets/steel-plates-fault/steel-plates-fault_20nan.csv
  sha256 824e760c3c19535a  processed_datasets/steel-plates-fault/steel-plates-fault_40nan.csv
  sha256 8e2114e0a831bdb8  processed_datasets/steel-plates-fault/steel-plates-fault_60nan.csv
  sha256 37d705c330fb1ce7  processed_datasets/steel-plates-fault/steel-plates-fault_80nan.csv
  sha256 bf477e90f2dc9aed  datasets_raw/steel-plates-fault.csv
C churn (OpenML 40701): (5000, 21), categorical 4, classes {0: 4293, 1: 707}, rows with a twin 0.0%, constant columns []
  sha256 d0ce4a9a1f18f636  processed_datasets/churn/churn_00nan.csv
  sha256 794bb682a6d56df1  processed_datasets/churn/churn_20nan.csv
  sha256 0491559223e1f799  processed_datasets/churn/churn_40nan.csv
  sha256 51a8c277c69e27d3  processed_datasets/churn/churn_60nan.csv
  sha256 2c1db775e5937539  processed_datasets/churn/churn_80nan.csv
  sha256 d0ce4a9a1f18f636  datasets_raw/churn.csv
S wdbc (OpenML 1510): (569, 31), categorical 0, classes {1: 357, 2: 212}, rows with a twin 0.0%, constant columns []
  sha256 af359facb61ca441  processed_datasets/wdbc/wdbc_00nan.csv
  sha256 a658366597b1aac7  processed_datasets/wdbc/wdbc_20nan.csv
  sha256 b0ab3d945d410439  processed_datasets/wdbc/wdbc_40nan.csv
  sha256 4653bcb4ff1ef308  processed_datasets/wdbc/wdbc_60nan.csv
  sha256 72bb2975cf33d7ae  processed_datasets/wdbc/wdbc_80nan.csv
  sha256 af359facb61ca441  datasets_raw/wdbc.csv
splice: dropped ['Instance_name'], outside the metadata's 60 features
C splice (OpenML 46): (3190, 61), categorical 60, classes {'N': 1655, 'IE': 768, 'EI': 767}, rows with a twin 9.7%, constant columns []
  sha256 6f68dc32d19b6f8c  processed_datasets/splice/splice_00nan.csv
  sha256 534dfc51427422f0  processed_datasets/splice/splice_20nan.csv
  sha256 e6f5a76017db0ab2  processed_datasets/splice/splice_40nan.csv
  sha256 b778211fe8218d7a  processed_datasets/splice/splice_60nan.csv
  sha256 d360e76609c310bb  processed_datasets/splice/splice_80nan.csv
  sha256 6f68dc32d19b6f8c  datasets_raw/splice.csv
```

## Design and rule (fixed before the first cell; E197's, scaled to 24 variants)

- **Variants:** each table at 20, 40, 60 and 80nan, MCAR gaps cut by `inject_nans` with its seeds: 24 variants.
- **Arm:** `K`, the imputation defaults of the checkout with no other flag and no promoted file. The 24 variants
  resolve to one configuration, the hash E197's and E198's variants resolve to (`4e9b95103659`, printout below).
- **Cells:** 24 variants × seeds 6391/4586/7025, five folds each: 72 runs. The seeds appear in no parameter of the
  live store, in no state directory of gorgona8 or medusa1, and in the repository only as data values of
  `datasets/datasets_raw/gas-drift.csv` (checked by script on this date).
- **Splits, readout, opponents and the per-variant outcome:** E197's, unchanged. `StratifiedKFold` with 5 folds
  by the run's seed; the run's headline `impute/induced/impute_score`; the bar (the best of mean/mode, kNN-5,
  kNN-10, HGB and LightGBM, as the run scores them) and the tuned bar (E42's validation-only tuning, offline, by
  `baseline_budget_run.py`, unchanged, `OMP_NUM_THREADS=4`); each difference over 15 fold pairs by
  `report_common.verdict` with a margin of 1% of the opponent's mean. **Win:** "better" against both. **Loss:**
  "worse" against either. **Neither** otherwise.
- **Study-level call over the 24 variants:** E44's thresholds (8, 2, 5 and 4 of 15) scaled by 24/15 and rounded
  to the nearest count, as E197 scaled them to 12: 12.8 → 13, 3.2 → 3, 8.0 → 8, 6.4 → 6.
  - **supported** with 13 or more wins and at most 3 losses;
  - **refuted** with 8 or more losses or 6 or fewer wins;
  - **mixed** otherwise.
  - Each table and the 80nan subset are printed apart, without a call.
- **What each call would mean, written now:**
  - **supported:** on these six tables the default beats both bars on most variants. Side by side with E197
    (refuted) and E198 (supported at the threshold), two sets of three would have read for the standing and one
    against. E197's refutation stands, and with it at least one table on which the default loses to the mean fill.
  - **refuted:** on these six tables the standing does not hold. Side by side, two sets would have read against
    it and one for it; claims about the standing against the bar would be scoped to the tables the default was
    developed on and to `biodeg`.
  - **mixed:** no call for or against on these six tables; the per-table counts are the result.
  - In no case is a pooled verdict over the twelve tables given.
- **Beside, no call, registered now:**
  - **The twelve tables listed:** each table's wins, neither and losses over its four levels, from the three
    studies' printouts, by script, with counts per stratum. A listing only: no pooled threshold and no call.
  - The decoder against the strong tier the runs log; every scored imputer's means; wall times.
  - **Column dependence** (absolute pairwise Pearson correlation between feature columns, categorical columns as
    dummies, constant columns left out; a linear measure, computed before the first cell):

    | table | columns | largest | median |
    |---|---|---|---|
    | `diabetes` | 8 | 0.544 | 0.141 |
    | `steel-plates-fault` | 27 | 1.000 | 0.177 |
    | `wdbc` | 30 | 0.998 | 0.345 |
    | `texture` | 40 | 1.000 | 0.777 |
    | `splice` | 287 | 1.000 | 0.016 |
    | `churn` | 33 | 1.000 | 0.011 |

    Unlike E198's, this set reaches the low end E197's lost table sat at (`climate-model-simulation-crashes`,
    median 0.007): `churn` and `splice`. Dummies dilute the median, so `splice`'s value does not compare with a
    numerical table's, and a largest value of 1.000 can be two dummies of one column or two columns that are
    multiples of each other. The per-table expectation above is the prediction; nothing is called from it.
  - **Twins (ADR 0026):** for `splice` (9.7% of rows with a twin) the twin and no-twin split is read after the
    primary's read by `metric_panel.py --baselines --cell_suffix _K`, as in E198. The other five tables are under
    5% and are not split.
- **What it cannot say:** six tables; MCAR only; one seed set; no TabPFN and no offline strong-tier arm; the tables
  come from a benchmark suite many methods were developed on, though this one was not.
- **A crashed cell** is fixed and rerun from the start, and noted here.
- **What follows:** no default change and no ADR either way. A thesis sentence is the user's call.
- **Read once,** with the 72 runs and the 72 tuned-bar files done, by
  `NEW_TABLES_PICK=2 uv run --python 3.11 python -B scripts/experiments/new_tables_report.py`, which refuses a
  missing run, a cell with two finished runs or a missing tuned-bar file. Before it, with no score printed: the
  checks E198's read ran (the files' shape, the mean-fill assert on every cell, non-finite counts, the blocks and
  the summary on fabricated tuned arrays).

## Machines (fixed before the first cell)

- **gorgona8:** seeds 6391 and 4586: 48 runs in six queues (`QUEUE_SEEDS=6391,4586`) and their 48 tuned-bar files
  on its CPU, five lanes of four threads. State directory `/scratch2/diogoneiss/trident-2026-12-01-new-tables-3`.
  MLflow tag `experiment = new-tables-3-2026-12-01`.
- **medusa1, GPU 1 only, never GPU 0** (the user's words above; my reading: about 16 GB of that card for my
  processes, for this study): seed 7025: 24 runs in four queues launched together (`QUEUE_SEEDS=7025`), and that
  seed's 24 tuned-bar files on medusa1's CPU, six lanes of four threads. State directory
  `/scratch/diogoneiss/trident-2026-12-01-new-tables-3`. This is ADR 0035's split by seed: for every seed the runs
  and the tuned bar are on one machine. The first `texture` and `splice` cells' peak memory is measured; the queue
  count changes only by STOP and relaunch, to keep my total under 16 GB.
- **Before medusa1's first cell:** its checkout is pulled to this commit, the 36 variant and split files are
  copied from gorgona8 and compared by sha256, and `--check` must print the same configuration hash.
- **Fallback, on scheduling grounds only:** a medusa1 cell or tuned-bar file that fails, or a cell that has not
  started when gorgona8's 48 are done, is run from the start on gorgona8. medusa1 is dropped with a dated note if
  a check above fails. Finished run directories and tuned-bar files are copied into gorgona8's state directory,
  compared by hash, before the read. No score is read to decide any of this.
- **The tuned bar is the bottleneck** and `texture` and `splice` are unmeasured: no end time is promised.

## Before the first cell (by script)

- `new_tables_report.py --selftest` with `NEW_TABLES_PICK` unset, 1 and 2: passed, the 24-variant thresholds
  included. With the switch unset or at 1 the runner still names E197's and E198's tables, seeds, state directory
  and experiment (asserted).
- `NEW_TABLES_PICK=2 new_tables_run.py --check`:

```
diabetes_20nan 4e9b95103659
diabetes_40nan 4e9b95103659
diabetes_60nan 4e9b95103659
diabetes_80nan 4e9b95103659
steel-plates-fault_20nan 4e9b95103659
steel-plates-fault_40nan 4e9b95103659
steel-plates-fault_60nan 4e9b95103659
steel-plates-fault_80nan 4e9b95103659
wdbc_20nan 4e9b95103659
wdbc_40nan 4e9b95103659
wdbc_60nan 4e9b95103659
wdbc_80nan 4e9b95103659
texture_20nan 4e9b95103659
texture_40nan 4e9b95103659
texture_60nan 4e9b95103659
texture_80nan 4e9b95103659
splice_20nan 4e9b95103659
splice_40nan 4e9b95103659
splice_60nan 4e9b95103659
splice_80nan 4e9b95103659
churn_20nan 4e9b95103659
churn_40nan 4e9b95103659
churn_60nan 4e9b95103659
churn_80nan 4e9b95103659
{"BATCH": 256, "DECODER_HEADS": "batched", "DECODE_CALIBRATION": "auto", "DECODE_CHECKPOINT": "induced", "DECODE_ENCODER_LR_SCALE": 1.0, "DECODE_FREEZE_EPOCHS": 0, "DECODE_GAP_TOKEN": "mask", "DECODE_MASK_WEIGHTING": "uniform", "DECODE_METRIC": "impute_score", "DECODE_PATIENCE": 0, "DECODE_SW_WEIGHT": 0.0, "DIM": 128, "DIM_FEED": 32, "DROPOUT": 0.2, "EMBEDDING_LOOKUP": "per_column", "ENCODER_FINAL_NORM": "none", "EPOCHS_DECODE": 450, "EPOCHS_PRE": 300, "EVAL_MASK_RATE": 0.2, "HEADS": 16, "HIDDEN_DIM": 16, "LAMBDA_NUM": 1.0, "LAYERS": 2, "LR_DECODE": 0.001, "LR_PRE": 0.00034, "LR_SCHEDULER": "cosine", "MIN_STEPS_PER_EPOCH": 0, "PRETRAIN_GAP_TOKEN": "null", "PRETRAIN_OBJECTIVE": "embedding_normalized", "PROB_MASCARA": 0.5, "TRAIN_ROWS": 0, "WEIGHT_DECAY_DECODE": 0.0019, "WEIGHT_DECAY_PRE": 0.005}
```

## Note (2026-12-01 17:10 GMT-3): launch

- Launched after the pre-registration commit (`5a2fb67`, pushed). **gorgona8:** six queues at 17:05 GMT-3 and five
  tuned-bar lanes, one (variant, seed) a line, largest tables first.
- **medusa1:** its checkout pulled to that commit, the 36 variant and split files compared equal by sha256,
  `--check` printing the same hash on all 24 variants (`4e9b95103659`). Four queues on GPU 1 from 17:06 to 17:07
  and six tuned-bar lanes for seed 7025 at 17:08. With four `texture` cells running, my processes hold 5.4 GB of
  that card (1.35 GB each); nobody else is on it. `splice`'s peak is not measured yet.
- No score has been read.

## Amendment (2026-12-01 17:15 GMT-3): more of the work moves to medusa1, on the user's instruction

The user, 2026-12-01 about 17:11 GMT-3, after the launch: "vc pode usar mais coisa na medusa, ela esta ociosa". No
score has been read; every move below is on scheduling grounds, to finish sooner. Tables, variants, seeds, rule,
thresholds and read are unchanged.

- **Seed 4586's tuned bar moves to medusa1's CPU.** gorgona8's lanes are stopped (nothing finished yet) and
  relaunched with seed 6391 only; medusa1 runs seeds 7025 and 4586.
- **Seed 4586's cells not yet started on gorgona8 move to medusa1's GPU 1.** gorgona8's queues were given their
  STOP file at 17:12 GMT-3 and exit as their running cells end (three of them are seed 4586's: `texture` at 40,
  60 and 80nan). Those finished run directories are copied to medusa1 so its queues skip them; gorgona8 is
  relaunched with seed 6391 only and medusa1 gets four more queues for seed 4586.
- **What this replaces in "Machines" above:**
  - gorgona8 holding seeds 6391 and 4586: it now holds seed 6391 and three cells of seed 4586;
  - "for every seed the runs and the tuned bar are on one machine": true for seeds 6391 and 7025; for seed 4586
    the tuned bar is on medusa1 and three of its 24 runs are on gorgona8, so for those three the reader's
    mean-fill assert is across machines, as it was for seed 8126 in E198;
  - the split by seed (ADR 0035): seed 4586 is now split cell by cell, which that ADR does not cover; E191
    (`nomao`) is the precedent, also on the user's instruction. Every comparison against the bar stays within one
    run, and each run carries its `host` tag;
  - four queues and about 16 GB on medusa1's GPU 1: eight queues, about 11 GB at `texture`'s 1.35 GB a cell
    (`splice` unmeasured). Still GPU 1 only: the user named no card;
  - the fallback's direction: a cell or tuned-bar file not started on the slower machine when the other is done
    may move either way, from the start, on scheduling grounds only.
- An earlier note of mine said adding medusa1's CPU after the launch would be a deviation. It is one; the user's
  instruction is its reason.

## Note (2026-12-01 17:45 GMT-3): medusa1's GPU 0 too

I asked the user whether "mais coisa" included GPU 0; the answer, about 17:44 GMT-3: "sim, pode usar a 0". The
amendment above said "still GPU 1 only"; that is replaced: seed 4586's four queues go to medusa1's GPU 0 and seed
7025's four stay on GPU 1. Nothing else changes. At 17:45 gorgona8's six `texture` cells were still running (40
minutes in, six at a time) and medusa1's four had ended in about 28 minutes; the hand-over waits for gorgona8's
queues to stop. No score has been read.

## Note (2026-12-01 18:19 GMT-3): the hand-over happened

- gorgona8's six queues stopped between 18:09 and 18:15 GMT-3, each after its `texture` cell (64 to 70 minutes a
  cell, six at a time; medusa1's four took about 28). Its three finished cells of seed 4586 (`texture` at 40, 60
  and 80nan) were copied to medusa1, whose list for that seed then held the other 21 and none of the three.
- medusa1's GPU 0: four queues for seed 4586 from 18:15 to 18:17. gorgona8: six queues for seed 6391 only, from
  18:17. medusa1's GPU 1 keeps seed 7025's four queues (6.9 GB of the card at 18:19, `splice` cells among them).
- No score has been read.

## Note (2026-12-01 19:35 GMT-3): seed 6391's cells not yet started move to medusa1's GPU 1

- **Why.** medusa1's GPU 1 ended seed 7025's 24 runs at 19:19 GMT-3 and stood idle; gorgona8 runs a cell two to
  three times slower with six at a time (64 to 74 minutes for a `texture` or `splice` cell against about 28 and 33
  on medusa1, four at a time). Scheduling only: no score has been read.
- **What moved.** gorgona8's queues got their STOP file at 19:27 GMT-3. Seed 6391 there: eight cells finished by
  19:31 (`texture` at all four levels, `splice` at 60 and 80nan, `churn` at 60 and 80nan), four running to their
  end (`splice_40nan`, `churn_40nan`, `churn_20nan`, `steel-plates-fault_80nan`), and twelve never started:
  `splice_20nan`, `steel-plates-fault` at 20, 40 and 60nan, and `wdbc` and `diabetes` at all four levels. Those
  twelve started on medusa1's GPU 1 between 19:29 and 19:32 GMT-3, six at a time. gorgona8 starts no further cell.
- **How no cell is trained twice.** Each of the twelve is its own queue (`--todo n 24` with `QUEUE_SEEDS=6391`
  deals one cell to each of 24 queues), run one after another by `lane_6391.sh` in medusa1's state directory. The
  queue numbers 12 and 14 to 24 were printed on both machines before the launch and named the same twelve cells;
  gorgona8's four cells still running are queues 7, 8, 11 and 13, which medusa1 was not given.
- **How far the amendment covers it.** Its fallback reads "a cell or tuned-bar file not started on the slower
  machine when the other is done may move either way". medusa1's GPU 1 was done with its seed; its GPU 0 was
  still on seed 4586 (14 of 24 run directories at 19:26, the three copied from gorgona8 among them) and its CPU
  on five tuned-bar files. So the move is by card, not by machine: a step past the amendment's wording, on the
  same ground (the user's "vc pode usar mais coisa na medusa, ela esta ociosa").
- **What this replaces above.** "For every seed the runs and the tuned bar are on one machine" now holds for seed
  7025 only: seed 6391 has twelve runs on each machine and its tuned bar on gorgona8, so for the twelve on
  medusa1 the reader's mean-fill assert is across machines, as for seed 4586's three and for seed 8126 in E198.
  Seed 6391 is split cell by cell, like seed 4586 (E191's precedent, not ADR 0035). Every comparison against the
  bar stays within one run, and each run carries its `host` tag.
- **Code.** medusa1's checkout is at 5a2fb67 and gorgona8's at 2e9f9ef; `git diff --stat 5a2fb67 2e9f9ef` over
  `scripts`, `src`, `train.py`, `main.py` and `datasets` is empty (the commits between are this ticket's notes).
- medusa1's GPU 1 held 5.9 GB with the six cells at 19:32.

## Outcome (read once 2026-12-01 20:41 GMT-3; written 2026-12-01 20:46 GMT-3)

**Correction of 2026-12-01 21:44 GMT-3** (the run record and one beside line; the call and every number of the read stand). As first written this Outcome (a) said that at 20:26, on 66 cells, `block()`, `summary()` and `wall_times()` ran on fabricated tuned arrays: `summary()` ran only at 20:41, on all 72 cells, because the partial check skips it below 24 variants; (b) described gorgona8's cells as "six at a time": six ran together until 19:31 GMT-3 and four or fewer after, when two queues had stopped.

**Mixed: 16 wins, 3 neither and 5 losses of 24.** The wins pass the 13 that "supported" needs; the losses pass
the 3 it allows and stay under the 8 that "refuted" needs.

| table | win | neither | loss |
|---|---|---|---|
| `diabetes` | 1 | 2 | 1 |
| `steel-plates-fault` | 4 | 0 | 0 |
| `wdbc` | 4 | 0 | 0 |
| `texture` | 4 | 0 | 0 |
| `splice` | 0 | 0 | 4 |
| `churn` | 3 | 1 | 0 |
| 80nan, the six tables | 4 | 0 | 2 |

**What it means, as written before the first cell:** no call for or against on these six tables; the per-table
counts are the result. No pooled verdict over the twelve tables is given. E197 stays refuted and E198 stays
supported at its threshold; this study overturns neither and breaks no tie.

**The expectation, against the result:** I expected 8 to 13 wins and 1 to 5 losses, most likely "mixed". The call
is the expected one; the wins (16) are above the range and the losses (5) at its upper end. Per table: `texture`
(4 wins; 3 or 4 expected), `diabetes` (1; 0 to 2) and `splice` (0; 0 or 1) are inside; `wdbc` and
`steel-plates-fault` (4 each; 2 or 3 expected) are above; `churn` was wrong on both parts (3 wins and no loss; 0 or
1 wins and 1 to 3 losses expected).

### Per table

Differences are the decoder's induced `impute_score` minus the opponent's, lower is better. In every "by seed"
triple the order is seeds 6391, 4586, 7025 (recomputed for `diabetes_20nan` against the tuned bar after the read).

- **`steel-plates-fault`, `wdbc`, `texture`: four wins each.** Better than both bars at every level, every seed
  agreeing in sign. Against the tuned bar: `steel-plates-fault` −0.0118, −0.0428, −0.0409, −0.0148 (20 to 80nan);
  `wdbc` −0.0513, −0.0795, −0.0995, −0.0758; `texture` −0.0228, −0.0519, −0.0935, −0.1560.
- **`churn`: three wins and one neither.** Better than both bars at 40, 60 and 80nan (−0.0072, −0.0093, −0.0116
  against the tuned bar). At 20nan better than the untuned bar (−0.0371) and equivalent to the tuned bar (+0.0004,
  the seeds disagreeing in sign).
- **`diabetes`: one win, two neither, one loss.** Better than the untuned bar at 20, 40 and 60nan (−0.0413,
  −0.0633, −0.0292). Against the tuned bar: "none" at 20nan (+0.0136, the seeds disagreeing in sign), better at
  40nan (−0.0124), equivalent at 60nan (+0.0031), worse at 80nan (+0.0125). At 80nan the untuned bar's best by run
  is kNN-10 or the mean fill and the decoder reads "none" against it (+0.0056).
- **`splice`: four losses.** Worse than both bars at 20, 40 and 80nan (+0.0320, +0.0103, +0.0083 against the tuned
  bar; +0.0297, +0.0096, +0.0072 against the untuned bar), every seed agreeing. At 60nan equivalent to the untuned
  bar (+0.0022) and worse than the tuned bar (+0.0054): a loss by the tuned bar alone. At 80nan the untuned bar's
  best is the mean fill (1.0000) and the decoder reads 1.0072. The table is all categorical, so its score is the
  categorical part only.
- **The tuned bar moved five calls:** three from win to neither (`diabetes_20nan`, `diabetes_60nan`,
  `churn_20nan`) and two from neither to loss (`diabetes_80nan`, `splice_60nan`). Against the untuned bar alone the
  counts would be 19 wins, 2 neither and 3 losses; that is not the rule and gets no call. The tuned bar's mean is
  below the untuned bar's on 20 of 24 variants, equal to four decimals on one (`texture_40nan`) and above on three
  (`steel-plates-fault_40nan`, `wdbc_20nan`, `wdbc_80nan`).
- **`splice` and the call.** Its four losses alone pass the limit of three. The table is in the study by the
  departure recorded above (`Instance_name` dropped); the alternative, dropping the table and reading 20 variants,
  was not taken, no rule for 20 variants was registered, and none is computed here.

### Beside, no call

- **The strong tier the runs log** (24 variants): better on 10, "none" on 6, equivalent on 2, worse on 6. By
  table: `steel-plates-fault` better at 20 to 60nan, "none" at 80nan; `texture` "none" at 20nan, better at 40 to
  80nan; `churn` equivalent at 20 and 80nan, better at 40 and 60nan; `diabetes` "none" at 20, 40 and 80nan, worse
  at 60nan (+0.0162, against `condexp`); `wdbc` better at 20nan, worse at 40nan (+0.0160, against ICE), "none" at
  60nan, worse at 80nan (+0.0420, against missForest); `splice` worse at 20, 40 and 80nan (+0.0366, +0.0287,
  +0.0072), better at 60nan (−0.0057).
- **Column dependence** (the table recorded before the first cell): it does not order these tables. `churn` has
  the lowest median (0.011), three wins and no loss; `splice` (0.016) has four losses; they differ in other ways
  too (`splice` is all categorical and has twins). Nothing is called and no cause is claimed.
- **Machines.** Seed 7025, the third value of every triple, ran whole on medusa1. Seeds 6391 and 4586 are split
  cell by cell (the lists are in the run record), so within those triples seed and machine are not separable
  either. For 15 runs the tuned bar was computed on the other machine (seed 6391's twelve on medusa1, seed 4586's
  three on gorgona8); the mean-fill assert passed on all 72 cells.
- **Wall times:** the printed line covers the 15 cells of gorgona8's `progress.log` only (36 to 90 minutes a cell,
  six at a time). medusa1's 57, from its own log and not part of the printout: 7 to 38 minutes a cell (`texture`
  27 to 28, `splice` 31 to 38, `churn` 21 to 23, `steel-plates-fault` 14 to 30, `diabetes` 7 to 25, `wdbc` 8 to 27).

### What this does not say

- Not that the default generalises, and not that it fails to: a mixed call on six tables, beside a refuted set
  and a set supported at its threshold. No count over the twelve tables is a call.
- Nothing about why `splice` is lost. One all-categorical table of 60 columns; `tic-tac-toe` (E197) is the only
  other all-categorical table of the draw.
- The three "neither" are not equivalence claims beyond the lines that print "equivalent".
- MCAR only; one seed set; no TabPFN and no offline strong-tier arm; a benchmark suite's tables.
- The twin split for `splice` and the twelve-table listing are not here yet (dated additions below).
- No default change, no ADR. A thesis sentence is the user's call.

### Deviations and disclosures, in one place

- Decided after E197's and E198's reads (disclosed before the first cell).
- `splice` without `Instance_name`: a departure from "no row and no column is removed", decided before any score.
  The user was told at launch and again in my 20:29 update, and had not objected when the read ran. That update
  gave "about 20:55" for the read; it ran at 20:41, as soon as the last two tuned-bar files landed.
- The 17:15 amendment (seed 4586's tuned bar and unstarted cells to medusa1) and the 17:45 note (medusa1's GPU 0),
  both on the user's words.
- The 19:35 move of seed 6391's twelve unstarted cells to medusa1's GPU 1: by card, a step past the amendment's
  "when the other is done", without a consultation of the reviewer before it.
- Seeds 6391 and 4586 split cell by cell (E191's precedent, not ADR 0035); 15 runs with the tuned bar on the other
  machine.
- All of these are scheduling or were fixed before any score. No score was read before the one read.

### Run record

- **Runs:** 72 of 72, none failed. gorgona8: 15 (seed 6391's `texture` and `churn` at all four levels, `splice` at 40, 60 and
  80nan and `steel-plates-fault_80nan`; seed 4586's `texture` at 40, 60 and 80nan), first start 17:05, last end 20:05 GMT-3.
  medusa1: 57 (seed 7025's 24 on GPU 1; seed 4586's other 21 on GPU 0; seed 6391's other 12 on GPU 1), first start
  17:06, last end 20:21. The store holds 72 finished parent runs under `experiment = new-tables-3-2026-12-01`: 15
  with `host = gorgona8` (12 of seed 6391, 3 of seed 4586) and 57 with `host = medusa` (24, 21 and 12), queried
  after the read.
- **The tuned bar:** 72 files, no failure, `OMP_NUM_THREADS=4`. gorgona8's CPU: seed 6391's 24, lanes ended
  20:40:56 GMT-3 (seconds a file: `diabetes` 70 to 178, `wdbc` 250 to 713, `steel-plates-fault` 554 to 1,602,
  `churn` 768 to 1,408, `texture` 2,089 to 3,065, `splice` 6,203 to 9,434). medusa1's CPU: seeds 7025 and 4586,
  48 files, lanes ended 19:35:13 and 19:47:50 (`diabetes` 56 to 153, `wdbc` 195 to 747, `steel-plates-fault` 397
  to 882, `churn` 671 to 929, `texture` 1,269 to 2,116, `splice` 4,158 to 7,539). Only the `DONE` lines of its
  logs were read (durations).
- **Before the read, no score printed:** at 20:26 GMT-3 medusa1's run directories and tuned-bar files were copied
  into gorgona8's state directory with nothing of gorgona8's overwritten; 1,176 files compared by sha256, and
  medusa1's list hashed again after the copy with the same digest; no process of mine was left on medusa1. Cells
  logged done: 15 on gorgona8 and 57 on medusa1, none on both, 0 `FAILED` lines. At 20:26 on 66 cells and at 20:41
  on all 72: the tuned-bar files' shape, one finished run a cell, the mean-fill assert, a count of non-finite
  values in the score columns (none), and `block()`, `summary()` and `wall_times()` on the real frames with
  fabricated tuned arrays, their output discarded. The reader's self-test passed. Counts and exit codes were seen.
  The reviewer was consulted before the read and before this Outcome.
- **The read:** 20:41:39 GMT-3, exit 0, nothing on stderr, the output opened once. It is below, whole.
- **After the read:** the tuned bar's moved calls, the strong tier's counts, the machine of each run, the wall
  times and the store query, by script over the printout and the two logs; one recomputation
  (`diabetes_20nan`, decoder minus tuned bar by seed) to fix the triples' order. The full unit suite passed at
  20:45 GMT-3 (545 passed), the first whole run since this study's code change.
- **Owed, dated additions:** the twin split for `splice` (`metric_panel.py --baselines --cell_suffix _K`,
  launched on CPU at 20:45 GMT-3) and the twelve-table listing; both descriptive, no call.

### The read, unedited

```
diabetes_20nan: decoder 0.8885 over 15 folds
  decoder - bar, best by run ['hgb', 'knn10'] (0.9298): -0.0413 [-0.0622, -0.0203], by seed -0.0585, -0.0461, -0.0192 -> better
  decoder - tuned bar (0.8749): +0.0136 [-0.0027, +0.0298], by seed -0.0059, +0.0224, +0.0242 -> none
  decoder - strong tier (beside), best by run ['missforest'] (0.8828): +0.0057 [-0.0116, +0.0229], by seed -0.0058, +0.0129, +0.0099 -> none
  mean impute_score: missforest 0.8828, ice 0.8883, decoder 0.8885, condexp 0.8905, knn10 0.9313, hgb 0.9348, lgbm 0.9391, knn5 0.9702, mean_mode 1.0000, softimpute 1.0373
  mean rmse_num_z: missforest 0.8867, ice 0.8919, decoder 0.8920, condexp 0.8943, knn10 0.9354, hgb 0.9387, lgbm 0.9429, knn5 0.9747, mean_mode 1.0050, softimpute 1.0421
  mean mae_num_z: missforest 0.6477, decoder 0.6504, ice 0.6604, condexp 0.6661, knn10 0.6940, lgbm 0.6941, hgb 0.6943, knn5 0.7241, softimpute 0.7738, mean_mode 0.7773
  -> neither
diabetes_40nan: decoder 0.9315 over 15 folds
  decoder - bar, best by run ['knn10'] (0.9948): -0.0633 [-0.0750, -0.0517], by seed -0.0575, -0.0676, -0.0649 -> better
  decoder - tuned bar (0.9439): -0.0124 [-0.0173, -0.0075], by seed -0.0104, -0.0112, -0.0156 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.9376): -0.0062 [-0.0144, +0.0020], by seed -0.0009, -0.0057, -0.0119 -> none
  mean impute_score: decoder 0.9315, condexp 0.9376, missforest 0.9469, knn10 0.9948, mean_mode 1.0000, hgb 1.0123, lgbm 1.0148, knn5 1.0471, ice 1.0835, softimpute 1.1595
  mean rmse_num_z: decoder 0.9456, condexp 0.9519, missforest 0.9611, knn10 1.0100, mean_mode 1.0154, hgb 1.0270, lgbm 1.0295, knn5 1.0627, ice 1.0993, softimpute 1.1765
  mean mae_num_z: decoder 0.6949, missforest 0.6978, condexp 0.7037, knn10 0.7520, hgb 0.7601, lgbm 0.7637, mean_mode 0.7794, knn5 0.7901, ice 0.7973, softimpute 0.8592
  -> win
diabetes_60nan: decoder 0.9679 over 15 folds
  decoder - bar, best by run ['knn10'] (0.9971): -0.0292 [-0.0384, -0.0200], by seed -0.0290, -0.0300, -0.0287 -> better
  decoder - tuned bar (0.9648): +0.0031 [-0.0027, +0.0088], by seed +0.0022, +0.0033, +0.0038 -> equivalent
  decoder - strong tier (beside), best by run ['condexp'] (0.9518): +0.0162 [+0.0079, +0.0244], by seed +0.0141, +0.0146, +0.0197 -> worse
  mean impute_score: condexp 0.9518, decoder 0.9679, knn10 0.9971, mean_mode 1.0000, missforest 1.0216, ice 1.0245, hgb 1.0323, lgbm 1.0329, knn5 1.0463, softimpute 1.0643
  mean rmse_num_z: condexp 0.9848, decoder 1.0015, knn10 1.0314, mean_mode 1.0347, missforest 1.0567, ice 1.0603, hgb 1.0677, lgbm 1.0683, knn5 1.0821, softimpute 1.1014
  mean mae_num_z: condexp 0.7353, decoder 0.7413, knn10 0.7760, missforest 0.7832, ice 0.7906, mean_mode 0.7912, hgb 0.7959, lgbm 0.7967, softimpute 0.8097, knn5 0.8165
  -> neither
diabetes_80nan: decoder 1.0042 over 15 folds
  decoder - bar, best by run ['knn10', 'mean_mode'] (0.9987): +0.0056 [-0.0004, +0.0115], by seed +0.0115, +0.0048, +0.0004 -> none
  decoder - tuned bar (0.9917): +0.0125 [+0.0070, +0.0180], by seed +0.0167, +0.0135, +0.0074 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (1.0001): +0.0042 [-0.0044, +0.0127], by seed +0.0170, +0.0017, -0.0062 -> none
  mean impute_score: knn10 0.9994, mean_mode 1.0000, condexp 1.0001, decoder 1.0042, lgbm 1.0311, hgb 1.0314, knn5 1.0318, ice 1.0455, softimpute 1.0536, missforest 1.0726
  mean rmse_num_z: knn10 1.0259, condexp 1.0266, mean_mode 1.0266, decoder 1.0307, lgbm 1.0584, hgb 1.0587, knn5 1.0590, ice 1.0731, softimpute 1.0814, missforest 1.1011
  mean mae_num_z: condexp 0.7707, knn10 0.7754, decoder 0.7832, mean_mode 0.7842, hgb 0.7962, lgbm 0.7975, knn5 0.7979, ice 0.8044, softimpute 0.8087, missforest 0.8186
  -> loss
steel-plates-fault_20nan: decoder 0.4565 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.4684): -0.0119 [-0.0209, -0.0030], by seed -0.0114, -0.0114, -0.0129 -> better
  decoder - tuned bar (0.4683): -0.0118 [-0.0200, -0.0037], by seed -0.0112, -0.0115, -0.0128 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.5010): -0.0446 [-0.0556, -0.0336], by seed -0.0460, -0.0447, -0.0430 -> better
  mean impute_score: decoder 0.4565, lgbm 0.4684, hgb 0.4691, missforest 0.5010, ice 0.5644, knn5 0.5966, knn10 0.6000, condexp 0.6116, softimpute 0.6774, mean_mode 1.0000
  mean rmse_num_z: decoder 0.5408, lgbm 0.5527, hgb 0.5533, missforest 0.5863, ice 0.6484, knn5 0.6877, knn10 0.6914, condexp 0.6953, softimpute 0.7630, mean_mode 1.1039
  mean mae_num_z: hgb 0.1765, lgbm 0.1767, decoder 0.1809, missforest 0.1886, ice 0.2639, knn5 0.2950, knn10 0.3071, condexp 0.3281, softimpute 0.3660, mean_mode 0.7808
  -> win
steel-plates-fault_40nan: decoder 0.5546 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.5973): -0.0427 [-0.0549, -0.0306], by seed -0.0435, -0.0420, -0.0427 -> better
  decoder - tuned bar (0.5974): -0.0428 [-0.0556, -0.0300], by seed -0.0419, -0.0453, -0.0412 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6121): -0.0575 [-0.0714, -0.0437], by seed -0.0601, -0.0582, -0.0543 -> better
  mean impute_score: decoder 0.5546, lgbm 0.5973, hgb 0.5989, missforest 0.6121, condexp 0.6622, ice 0.6723, knn10 0.6974, knn5 0.7133, softimpute 0.7921, mean_mode 1.0000
  mean rmse_num_z: decoder 0.8484, lgbm 0.8923, hgb 0.8940, missforest 0.9082, condexp 0.9549, ice 0.9656, knn10 1.0005, knn5 1.0158, softimpute 1.0856, mean_mode 1.3095
  mean mae_num_z: decoder 0.2522, missforest 0.2660, lgbm 0.2813, hgb 0.2822, ice 0.3725, condexp 0.3845, knn10 0.3957, knn5 0.3991, softimpute 0.4374, mean_mode 0.7828
  -> win
steel-plates-fault_60nan: decoder 0.6636 over 15 folds
  decoder - bar, best by run ['hgb'] (0.7107): -0.0471 [-0.0585, -0.0358], by seed -0.0454, -0.0440, -0.0520 -> better
  decoder - tuned bar (0.7045): -0.0409 [-0.0504, -0.0313], by seed -0.0396, -0.0401, -0.0430 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.7034): -0.0397 [-0.0507, -0.0288], by seed -0.0378, -0.0366, -0.0448 -> better
  mean impute_score: decoder 0.6636, missforest 0.7034, hgb 0.7107, lgbm 0.7114, condexp 0.7293, ice 0.7736, knn10 0.8543, softimpute 0.8821, knn5 0.9126, mean_mode 1.0000
  mean rmse_num_z: decoder 0.8913, missforest 0.9322, hgb 0.9404, lgbm 0.9411, condexp 0.9533, ice 0.9998, knn10 1.0907, softimpute 1.1079, knn5 1.1497, mean_mode 1.2406
  mean mae_num_z: missforest 0.3615, decoder 0.3619, hgb 0.4129, lgbm 0.4145, condexp 0.4687, ice 0.5069, softimpute 0.5368, knn10 0.5825, knn5 0.6258, mean_mode 0.7862
  -> win
steel-plates-fault_80nan: decoder 0.8442 over 15 folds
  decoder - bar, best by run ['hgb'] (0.8903): -0.0461 [-0.0541, -0.0382], by seed -0.0469, -0.0423, -0.0492 -> better
  decoder - tuned bar (0.8590): -0.0148 [-0.0208, -0.0088], by seed -0.0172, -0.0086, -0.0186 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.8352): +0.0089 [-0.0024, +0.0203], by seed +0.0066, +0.0149, +0.0053 -> none
  mean impute_score: condexp 0.8352, decoder 0.8442, missforest 0.8807, hgb 0.8903, lgbm 0.8912, softimpute 0.9191, knn10 0.9316, ice 0.9556, knn5 0.9792, mean_mode 1.0000
  mean rmse_num_z: condexp 0.8129, decoder 0.8226, missforest 0.8577, hgb 0.8668, lgbm 0.8677, softimpute 0.8941, knn10 0.9071, ice 0.9300, knn5 0.9530, mean_mode 0.9732
  mean mae_num_z: missforest 0.5398, decoder 0.5665, condexp 0.5769, hgb 0.5989, lgbm 0.6001, softimpute 0.6201, knn10 0.6473, knn5 0.6707, ice 0.6969, mean_mode 0.7484
  -> win
wdbc_20nan: decoder 0.4629 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.5130): -0.0501 [-0.0619, -0.0383], by seed -0.0427, -0.0611, -0.0464 -> better
  decoder - tuned bar (0.5142): -0.0513 [-0.0629, -0.0397], by seed -0.0493, -0.0601, -0.0444 -> better
  decoder - strong tier (beside), best by run ['ice', 'softimpute'] (0.4892): -0.0262 [-0.0458, -0.0067], by seed -0.0121, -0.0324, -0.0342 -> better
  mean impute_score: decoder 0.4629, ice 0.4903, softimpute 0.4961, condexp 0.4999, lgbm 0.5130, missforest 0.5132, hgb 0.5157, knn5 0.6122, knn10 0.6217, mean_mode 1.0000
  mean rmse_num_z: decoder 0.4826, ice 0.5122, softimpute 0.5174, condexp 0.5220, lgbm 0.5359, missforest 0.5371, hgb 0.5385, knn5 0.6386, knn10 0.6488, mean_mode 1.0393
  mean mae_num_z: ice 0.2582, decoder 0.2716, missforest 0.2868, lgbm 0.2988, hgb 0.3000, softimpute 0.3024, condexp 0.3098, knn5 0.3771, knn10 0.3795, mean_mode 0.7548
  -> win
wdbc_40nan: decoder 0.5234 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.6093): -0.0860 [-0.0956, -0.0764], by seed -0.0866, -0.0851, -0.0861 -> better
  decoder - tuned bar (0.6029): -0.0795 [-0.0913, -0.0678], by seed -0.0823, -0.0766, -0.0798 -> better
  decoder - strong tier (beside), best by run ['ice'] (0.5073): +0.0160 [+0.0036, +0.0285], by seed +0.0141, +0.0180, +0.0159 -> worse
  mean impute_score: ice 0.5073, decoder 0.5234, missforest 0.5487, softimpute 0.5795, lgbm 0.6095, hgb 0.6100, knn10 0.6726, knn5 0.6786, condexp 0.7298, mean_mode 1.0000
  mean rmse_num_z: ice 0.5116, decoder 0.5271, missforest 0.5530, softimpute 0.5827, lgbm 0.6141, hgb 0.6146, knn10 0.6782, knn5 0.6839, condexp 0.7337, mean_mode 1.0066
  mean mae_num_z: ice 0.3101, decoder 0.3168, missforest 0.3215, softimpute 0.3516, hgb 0.3767, lgbm 0.3770, knn10 0.4142, knn5 0.4189, condexp 0.4801, mean_mode 0.7465
  -> win
wdbc_60nan: decoder 0.6310 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.7359): -0.1050 [-0.1123, -0.0976], by seed -0.1045, -0.1024, -0.1080 -> better
  decoder - tuned bar (0.7305): -0.0995 [-0.1079, -0.0912], by seed -0.0985, -0.0955, -0.1045 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6187): +0.0123 [-0.0013, +0.0258], by seed +0.0141, +0.0118, +0.0109 -> none
  mean impute_score: missforest 0.6187, decoder 0.6310, ice 0.6808, condexp 0.7171, hgb 0.7360, lgbm 0.7376, softimpute 0.7572, knn10 0.7947, knn5 0.8357, mean_mode 1.0000
  mean rmse_num_z: missforest 0.6369, decoder 0.6492, ice 0.7000, condexp 0.7370, hgb 0.7578, lgbm 0.7595, softimpute 0.7789, knn10 0.8186, knn5 0.8606, mean_mode 1.0290
  mean mae_num_z: missforest 0.3928, decoder 0.4098, ice 0.4583, softimpute 0.5005, condexp 0.5036, hgb 0.5073, lgbm 0.5090, knn10 0.5299, knn5 0.5665, mean_mode 0.7599
  -> win
wdbc_80nan: decoder 0.8195 over 15 folds
  decoder - bar, best by run ['knn10'] (0.8937): -0.0742 [-0.0894, -0.0591], by seed -0.0842, -0.0630, -0.0755 -> better
  decoder - tuned bar (0.8952): -0.0758 [-0.0913, -0.0602], by seed -0.0886, -0.0616, -0.0772 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.7775): +0.0420 [+0.0288, +0.0552], by seed +0.0334, +0.0521, +0.0406 -> worse
  mean impute_score: missforest 0.7775, condexp 0.7943, decoder 0.8195, knn10 0.8937, ice 0.9132, softimpute 0.9239, knn5 0.9261, hgb 0.9727, lgbm 0.9787, mean_mode 1.0000
  mean rmse_num_z: missforest 0.8032, condexp 0.8208, decoder 0.8470, knn10 0.9240, ice 0.9439, softimpute 0.9541, knn5 0.9573, hgb 1.0048, lgbm 1.0110, mean_mode 1.0336
  mean mae_num_z: missforest 0.5263, condexp 0.5695, decoder 0.5756, knn10 0.6283, knn5 0.6574, softimpute 0.6618, ice 0.6674, hgb 0.7292, lgbm 0.7352, mean_mode 0.7601
  -> win
texture_20nan: decoder 0.1087 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.1366): -0.0279 [-0.0291, -0.0266], by seed -0.0284, -0.0274, -0.0278 -> better
  decoder - tuned bar (0.1315): -0.0228 [-0.0241, -0.0214], by seed -0.0233, -0.0221, -0.0228 -> better
  decoder - strong tier (beside), best by run ['ice'] (0.1108): -0.0021 [-0.0049, +0.0007], by seed -0.0009, +0.0006, -0.0060 -> none
  mean impute_score: decoder 0.1087, ice 0.1108, missforest 0.1203, lgbm 0.1366, hgb 0.1384, knn5 0.1526, condexp 0.1595, knn10 0.1601, softimpute 0.2689, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1088, ice 0.1109, missforest 0.1204, lgbm 0.1367, hgb 0.1385, knn5 0.1527, condexp 0.1596, knn10 0.1603, softimpute 0.2689, mean_mode 1.0009
  mean mae_num_z: ice 0.0711, decoder 0.0759, missforest 0.0771, lgbm 0.0895, hgb 0.0898, knn5 0.1083, knn10 0.1129, condexp 0.1160, softimpute 0.1999, mean_mode 0.7918
  -> win
texture_40nan: decoder 0.1289 over 15 folds
  decoder - bar, best by run ['knn5'] (0.1808): -0.0519 [-0.0543, -0.0495], by seed -0.0518, -0.0515, -0.0523 -> better
  decoder - tuned bar (0.1808): -0.0519 [-0.0543, -0.0495], by seed -0.0518, -0.0515, -0.0523 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.1482): -0.0193 [-0.0217, -0.0169], by seed -0.0197, -0.0185, -0.0197 -> better
  mean impute_score: decoder 0.1289, missforest 0.1482, ice 0.1768, knn5 0.1808, knn10 0.1859, lgbm 0.1874, hgb 0.1892, condexp 0.2063, softimpute 0.2649, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1294, missforest 0.1488, ice 0.1774, knn5 0.1815, knn10 0.1867, lgbm 0.1882, hgb 0.1900, condexp 0.2071, softimpute 0.2659, mean_mode 1.0039
  mean mae_num_z: decoder 0.0895, missforest 0.0935, ice 0.1115, lgbm 0.1244, hgb 0.1249, knn5 0.1253, knn10 0.1283, condexp 0.1536, softimpute 0.1959, mean_mode 0.7941
  -> win
texture_60nan: decoder 0.1703 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.2684): -0.0980 [-0.1017, -0.0944], by seed -0.0992, -0.0969, -0.0981 -> better
  decoder - tuned bar (0.2638): -0.0935 [-0.0969, -0.0900], by seed -0.0948, -0.0926, -0.0931 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.2331): -0.0628 [-0.0661, -0.0595], by seed -0.0634, -0.0620, -0.0630 -> better
  mean impute_score: decoder 0.1703, missforest 0.2331, lgbm 0.2684, hgb 0.2697, ice 0.2802, condexp 0.2822, softimpute 0.2859, knn10 0.3446, knn5 0.3893, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1685, missforest 0.2307, lgbm 0.2656, hgb 0.2669, ice 0.2773, condexp 0.2792, softimpute 0.2828, knn10 0.3410, knn5 0.3853, mean_mode 0.9896
  mean mae_num_z: decoder 0.1171, missforest 0.1400, lgbm 0.1826, hgb 0.1832, ice 0.1863, softimpute 0.2069, condexp 0.2100, knn10 0.2269, knn5 0.2569, mean_mode 0.7860
  -> win
texture_80nan: decoder 0.2977 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.4566): -0.1590 [-0.1627, -0.1553], by seed -0.1598, -0.1582, -0.1590 -> better
  decoder - tuned bar (0.4537): -0.1560 [-0.1599, -0.1522], by seed -0.1574, -0.1545, -0.1562 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.4073): -0.1096 [-0.1127, -0.1066], by seed -0.1103, -0.1093, -0.1093 -> better
  mean impute_score: decoder 0.2977, condexp 0.4073, hgb 0.4567, lgbm 0.4570, missforest 0.4611, softimpute 0.4951, knn10 0.5961, knn5 0.6448, ice 0.8201, mean_mode 1.0000
  mean rmse_num_z: decoder 0.2950, condexp 0.4036, hgb 0.4526, lgbm 0.4529, missforest 0.4569, softimpute 0.4906, knn10 0.5908, knn5 0.6390, ice 0.8131, mean_mode 0.9911
  mean mae_num_z: decoder 0.2058, missforest 0.2970, condexp 0.2993, hgb 0.3207, lgbm 0.3208, softimpute 0.3458, knn10 0.4292, knn5 0.4663, ice 0.6093, mean_mode 0.7855
  -> win
splice_20nan: decoder 0.8806 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.8508): +0.0297 [+0.0256, +0.0339], by seed +0.0342, +0.0265, +0.0285 -> worse
  decoder - tuned bar (0.8486): +0.0320 [+0.0269, +0.0372], by seed +0.0321, +0.0302, +0.0338 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.8440): +0.0366 [+0.0311, +0.0420], by seed +0.0408, +0.0372, +0.0317 -> worse
  mean impute_score: missforest 0.8440, lgbm 0.8508, hgb 0.8576, decoder 0.8806, knn5 0.9170, knn10 0.9236, ice 0.9266, mean_mode 1.0000, condexp 1.0000, softimpute 1.0000
  mean acc_cat: mean_mode 0.2982, condexp 0.2982, softimpute 0.2982, ice 0.3497, knn10 0.3519, knn5 0.3565, decoder 0.3820, hgb 0.3982, lgbm 0.4029, missforest 0.4077
  mean macro_f1_cat: mean_mode 0.1132, condexp 0.1132, softimpute 0.1132, knn10 0.3199, knn5 0.3298, ice 0.3318, decoder 0.3553, hgb 0.3562, missforest 0.3701, lgbm 0.3769
  -> loss
splice_40nan: decoder 0.9292 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.9196): +0.0096 [+0.0070, +0.0121], by seed +0.0098, +0.0112, +0.0077 -> worse
  decoder - tuned bar (0.9189): +0.0103 [+0.0072, +0.0134], by seed +0.0090, +0.0123, +0.0096 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.9005): +0.0287 [+0.0231, +0.0342], by seed +0.0300, +0.0306, +0.0253 -> worse
  mean impute_score: missforest 0.9005, lgbm 0.9199, hgb 0.9207, decoder 0.9292, knn5 0.9375, knn10 0.9400, ice 0.9777, mean_mode 1.0000, condexp 1.0000, softimpute 1.0000
  mean acc_cat: mean_mode 0.2983, condexp 0.2983, softimpute 0.2983, ice 0.3139, knn10 0.3403, knn5 0.3422, decoder 0.3480, hgb 0.3539, lgbm 0.3545, missforest 0.3681
  mean macro_f1_cat: mean_mode 0.1123, condexp 0.1123, softimpute 0.1123, ice 0.2961, decoder 0.3033, knn10 0.3054, knn5 0.3129, hgb 0.3187, lgbm 0.3250, missforest 0.3253
  -> loss
splice_60nan: decoder 0.9708 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.9687): +0.0022 [-0.0012, +0.0056], by seed +0.0020, +0.0007, +0.0038 -> equivalent
  decoder - tuned bar (0.9654): +0.0054 [+0.0032, +0.0076], by seed +0.0050, +0.0059, +0.0052 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.9765): -0.0057 [-0.0084, -0.0030], by seed -0.0085, -0.0026, -0.0061 -> better
  mean impute_score: lgbm 0.9687, decoder 0.9708, hgb 0.9710, knn5 0.9758, knn10 0.9765, missforest 0.9765, mean_mode 1.0000, condexp 1.0000, softimpute 1.0000, ice 1.0024
  mean acc_cat: ice 0.2943, mean_mode 0.2960, softimpute 0.2960, condexp 0.2960, missforest 0.3125, knn10 0.3125, knn5 0.3130, hgb 0.3164, decoder 0.3165, lgbm 0.3181
  mean macro_f1_cat: mean_mode 0.1112, condexp 0.1112, softimpute 0.1112, missforest 0.2543, decoder 0.2601, ice 0.2755, knn10 0.2764, hgb 0.2833, knn5 0.2834, lgbm 0.2880
  -> loss
splice_80nan: decoder 1.0072 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0072 [+0.0052, +0.0092], by seed +0.0062, +0.0067, +0.0088 -> worse
  decoder - tuned bar (0.9989): +0.0083 [+0.0055, +0.0112], by seed +0.0068, +0.0095, +0.0088 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (1.0000): +0.0072 [+0.0052, +0.0092], by seed +0.0062, +0.0067, +0.0088 -> worse
  mean impute_score: mean_mode 1.0000, condexp 1.0000, softimpute 1.0000, decoder 1.0072, missforest 1.0082, lgbm 1.0135, hgb 1.0149, knn10 1.0240, ice 1.0246, knn5 1.0338
  mean acc_cat: knn5 0.2723, ice 0.2788, knn10 0.2792, hgb 0.2856, lgbm 0.2866, missforest 0.2903, decoder 0.2910, mean_mode 0.2961, condexp 0.2961, softimpute 0.2961
  mean macro_f1_cat: mean_mode 0.1100, condexp 0.1100, softimpute 0.1100, decoder 0.1718, missforest 0.2107, lgbm 0.2206, knn10 0.2425, knn5 0.2425, ice 0.2531, hgb 0.2565
  -> loss
churn_20nan: decoder 0.7704 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.8075): -0.0371 [-0.0416, -0.0326], by seed -0.0360, -0.0349, -0.0403 -> better
  decoder - tuned bar (0.7700): +0.0004 [-0.0024, +0.0031], by seed -0.0015, +0.0035, -0.0008 -> equivalent
  decoder - strong tier (beside), best by run ['ice'] (0.7675): +0.0029 [-0.0001, +0.0058], by seed +0.0031, +0.0046, +0.0010 -> equivalent
  mean impute_score: ice 0.7675, decoder 0.7704, missforest 0.8029, lgbm 0.8077, hgb 0.8091, condexp 0.8206, knn10 0.9280, knn5 0.9701, mean_mode 1.0000, softimpute 1.1056
  mean rmse_num_z: ice 0.7416, decoder 0.7419, hgb 0.7700, lgbm 0.7704, condexp 0.7741, missforest 0.7755, knn10 0.9037, knn5 0.9487, mean_mode 0.9979, softimpute 1.1297
  mean mae_num_z: ice 0.4436, decoder 0.4692, lgbm 0.4817, hgb 0.4818, missforest 0.4947, condexp 0.5175, softimpute 0.6850, knn10 0.6856, knn5 0.7157, mean_mode 0.8013
  mean acc_cat: knn5 0.5984, knn10 0.6099, mean_mode 0.6166, condexp 0.6166, softimpute 0.6166, hgb 0.6323, lgbm 0.6357, missforest 0.6528, decoder 0.6633, ice 0.6684
  mean macro_f1_cat: mean_mode 0.2955, condexp 0.2955, softimpute 0.2955, knn10 0.4160, ice 0.4178, knn5 0.4226, decoder 0.4245, missforest 0.4350, lgbm 0.4460, hgb 0.4472
  -> neither
churn_40nan: decoder 0.8376 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.8888): -0.0512 [-0.0542, -0.0482], by seed -0.0521, -0.0512, -0.0504 -> better
  decoder - tuned bar (0.8448): -0.0072 [-0.0097, -0.0047], by seed -0.0074, -0.0072, -0.0070 -> better
  decoder - strong tier (beside), best by run ['condexp', 'ice'] (0.8717): -0.0341 [-0.0387, -0.0296], by seed -0.0361, -0.0360, -0.0303 -> better
  mean impute_score: decoder 0.8376, condexp 0.8730, ice 0.8784, lgbm 0.8904, hgb 0.8907, missforest 0.9150, softimpute 0.9959, mean_mode 1.0000, knn10 1.0036, knn5 1.0532
  mean rmse_num_z: decoder 0.8285, condexp 0.8476, hgb 0.8714, lgbm 0.8717, ice 0.8742, missforest 0.9025, knn10 0.9983, softimpute 1.0024, mean_mode 1.0076, knn5 1.0525
  mean mae_num_z: decoder 0.5687, ice 0.5696, hgb 0.5978, lgbm 0.5985, condexp 0.5998, missforest 0.6153, softimpute 0.6604, knn10 0.7778, mean_mode 0.8097, knn5 0.8200
  mean acc_cat: knn5 0.5838, knn10 0.5960, mean_mode 0.6171, condexp 0.6171, softimpute 0.6171, hgb 0.6194, missforest 0.6203, lgbm 0.6205, ice 0.6471, decoder 0.6558
  mean macro_f1_cat: mean_mode 0.2957, condexp 0.2957, softimpute 0.2957, knn10 0.3607, knn5 0.3752, decoder 0.4034, missforest 0.4075, ice 0.4120, lgbm 0.4278, hgb 0.4299
  -> win
churn_60nan: decoder 0.9015 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.9720): -0.0706 [-0.0730, -0.0682], by seed -0.0699, -0.0729, -0.0689 -> better
  decoder - tuned bar (0.9108): -0.0093 [-0.0114, -0.0072], by seed -0.0090, -0.0086, -0.0102 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.9219): -0.0205 [-0.0216, -0.0193], by seed -0.0194, -0.0210, -0.0210 -> better
  mean impute_score: decoder 0.9015, condexp 0.9219, ice 0.9577, softimpute 0.9654, lgbm 0.9722, hgb 0.9735, mean_mode 1.0000, missforest 1.0129, knn10 1.0481, knn5 1.1019
  mean rmse_num_z: decoder 0.8921, condexp 0.9019, ice 0.9500, lgbm 0.9507, hgb 0.9511, softimpute 0.9561, mean_mode 0.9994, missforest 1.0044, knn10 1.0373, knn5 1.0889
  mean mae_num_z: decoder 0.6558, condexp 0.6695, ice 0.6786, softimpute 0.6854, lgbm 0.7006, hgb 0.7014, missforest 0.7223, mean_mode 0.8030, knn10 0.8224, knn5 0.8611
  mean acc_cat: knn5 0.5678, knn10 0.5912, hgb 0.6018, lgbm 0.6038, missforest 0.6081, mean_mode 0.6247, condexp 0.6247, softimpute 0.6247, ice 0.6298, decoder 0.6484
  mean macro_f1_cat: mean_mode 0.2964, condexp 0.2964, softimpute 0.2964, knn10 0.3393, knn5 0.3516, decoder 0.3775, missforest 0.3943, ice 0.3958, lgbm 0.4079, hgb 0.4097
  -> win
churn_80nan: decoder 0.9658 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): -0.0342 [-0.0368, -0.0316], by seed -0.0354, -0.0318, -0.0354 -> better
  decoder - tuned bar (0.9774): -0.0116 [-0.0148, -0.0083], by seed -0.0146, -0.0076, -0.0126 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.9682): -0.0024 [-0.0044, -0.0004], by seed -0.0037, +0.0003, -0.0038 -> equivalent
  mean impute_score: decoder 0.9658, condexp 0.9682, softimpute 0.9929, mean_mode 1.0000, ice 1.0089, knn10 1.0534, lgbm 1.0599, hgb 1.0620, missforest 1.0839, knn5 1.1022
  mean rmse_num_z: condexp 0.9622, decoder 0.9644, softimpute 0.9932, mean_mode 1.0020, ice 1.0066, knn10 1.0426, lgbm 1.0466, hgb 1.0484, knn5 1.0917, missforest 1.0966
  mean mae_num_z: condexp 0.7494, decoder 0.7543, softimpute 0.7638, ice 0.7805, mean_mode 0.8057, lgbm 0.8127, hgb 0.8138, missforest 0.8267, knn10 0.8298, knn5 0.8662
  mean acc_cat: knn5 0.5669, hgb 0.5774, lgbm 0.5786, knn10 0.5849, missforest 0.6085, ice 0.6145, condexp 0.6243, mean_mode 0.6243, softimpute 0.6243, decoder 0.6321
  mean macro_f1_cat: mean_mode 0.2954, condexp 0.2954, softimpute 0.2954, knn10 0.3360, decoder 0.3444, knn5 0.3523, ice 0.3688, missforest 0.3705, lgbm 0.3850, hgb 0.3854
  -> win

OVER 24 VARIANTS: win 16 / neither 3 / loss 5 -> mixed
  diabetes: win 1 / neither 2 / loss 1
  steel-plates-fault: win 4 / neither 0 / loss 0
  wdbc: win 4 / neither 0 / loss 0
  texture: win 4 / neither 0 / loss 0
  splice: win 0 / neither 0 / loss 4
  churn: win 3 / neither 1 / loss 0
  80nan: win 4 / neither 0 / loss 2
wall time per cell, minutes (from progress.log): K_texture_80nan_s6391 69, K_texture_80nan_s4586 64, K_texture_60nan_s4586 69, K_texture_60nan_s6391 71, K_texture_40nan_s6391 71, K_texture_40nan_s4586 68, K_texture_20nan_s6391 73, K_splice_40nan_s6391 90, K_splice_80nan_s6391 66, K_churn_80nan_s6391 56, K_splice_60nan_s6391 74, K_churn_60nan_s6391 58, K_churn_40nan_s6391 52, K_churn_20nan_s6391 50, K_steel-plates-fault_80nan_s6391 36
```

## Addition (2026-12-01 20:47 GMT-3): the twelve tables listed, beside, no call

Registered before the first cell. Each table's outcomes over its four levels, parsed by script from the printouts
recorded in tickets [86](86-new-tables-confirmation.md), [87](87-new-tables-second-set.md) and this one; no
reader was rerun, and each ticket's parsed counts were asserted equal to its own `OVER ... VARIANTS` line. Tables
in each stratum's draw order.

| stratum | table | study | win | neither | loss | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|---|---|---|---|---|
| S | `climate-model-simulation-crashes` | E197 | 0 | 0 | 4 | loss | loss | loss | loss |
| S | `mfeat-zernike` | E198 | 4 | 0 | 0 | win | win | win | win |
| S | `diabetes` | E200 | 1 | 2 | 1 | neither | win | neither | loss |
| S | `steel-plates-fault` | E200 | 4 | 0 | 0 | win | win | win | win |
| S | `wdbc` | E200 | 4 | 0 | 0 | win | win | win | win |
| M | `wall-robot-navigation` | E197 | 1 | 1 | 2 | loss | neither | win | loss |
| M | `segment` | E198 | 3 | 1 | 0 | neither | win | win | win |
| M | `texture` | E200 | 4 | 0 | 0 | win | win | win | win |
| C | `tic-tac-toe` | E197 | 1 | 3 | 0 | win | neither | neither | neither |
| C | `cmc` | E198 | 0 | 4 | 0 | neither | neither | neither | neither |
| C | `splice` | E200 | 0 | 0 | 4 | loss | loss | loss | loss |
| C | `churn` | E200 | 3 | 1 | 0 | neither | win | win | win |

| stratum | tables | variants | win | neither | loss |
|---|---|---|---|---|---|
| S | 5 | 20 | 13 | 2 | 5 |
| M | 3 | 12 | 8 | 2 | 2 |
| C | 4 | 16 | 4 | 8 | 4 |

- **A listing, not a result.** No threshold is applied to it, no total over the twelve tables is given, and no
  call is made. The three sets were read at different times, the third decided after the first two were read; each
  study's own call stands (E197 refuted, E198 supported at its threshold, E200 mixed).
- **What the listing shows, counted from it:** four tables have a win at every level (`mfeat-zernike`,
  `steel-plates-fault`, `wdbc`, `texture`) and two a loss at every level (`climate-model-simulation-crashes`,
  `splice`). The strata hold different numbers of tables (5, 3 and 4), so their rows do not compare as rates
  without that in view.
- Strata are E197's: S and M are numerical tables by row count, C the tables with three or more categorical
  features. Nothing is claimed about why a stratum reads as it does.

## Addition (2026-12-01 21:40 GMT-3): the twin split for `splice`, beside, no call

Registered before the first cell and run after the primary's read: `metric_panel.py --baselines --cell_suffix _K`
on the table's 12 runs (CPU, 20:45 to 21:35 GMT-3, no failure), then one table by script (shape checked first with
no value printed; read at 21:39 GMT-3, exit 0, pasted whole below).

- **What it is:** as in E198's addition. `impute_score` on the scored cells of rows whose complete feature vector
  also appears in the training fold (twin) and on the other cells, for the decoder's ledger fills and for each
  baseline family as `metric_panel.py` refits it (untuned). Each subset is normalised by the mean fill on that
  subset. The "bar's best there" is picked per subset by its mean, which favours the bar. Means over 15 folds, no
  interval, no call.
- **Shares:** 7.8% to 8.0% of the scored cells are in twin rows (twins in the training fold; the build's 9.7% is
  rows with a twin anywhere in the table).
- **The decoder is behind the bar's best on both subsets at all four levels,** the same sign as the primary. The
  gap is much larger on twin cells (+0.2769, +0.1983, +0.1950, +0.0248 from 20 to 80nan) than on the other cells
  (+0.0116, +0.0036, +0.0001, +0.0060).
- On twin cells at 20 and 40nan missForest (0.1364, 0.4565), outside the bar, is far ahead of every other
  imputer; the decoder (0.6352, 0.8048) is behind kNN, HGB and LightGBM there too.
- **It changes no call.** It does not say twins explain `splice`'s four losses: the decoder is behind on the other
  cells as well, these are means with the subset's opponent chosen after the fact, and no margin is applied.

```
impute_score on the scored cells of rows with a twin in the training fold (twin) and on the other cells (other); means over 3 seeds x 5 folds; 'model' is the decoder
splice_20nan: share of scored cells in twin rows 0.080
  twin: model 0.6352, mean_mode 1.0000, knn5 0.4881, knn10 0.6043, hgb 0.3583, lgbm 0.3757, missforest 0.1364; decoder minus the bar's best there (hgb) +0.2769
  other: model 0.9005, mean_mode 1.0000, knn5 0.9508, knn10 0.9496, hgb 0.8977, lgbm 0.8889, missforest 0.9010; decoder minus the bar's best there (lgbm) +0.0116
splice_40nan: share of scored cells in twin rows 0.078
  twin: model 0.8048, mean_mode 1.0000, knn5 0.6065, knn10 0.6947, hgb 0.6989, lgbm 0.7187, missforest 0.4565; decoder minus the bar's best there (knn5) +0.1983
  other: model 0.9389, mean_mode 1.0000, knn5 0.9627, knn10 0.9589, hgb 0.9377, lgbm 0.9353, missforest 0.9345; decoder minus the bar's best there (lgbm) +0.0036
splice_60nan: share of scored cells in twin rows 0.078
  twin: model 0.9389, mean_mode 1.0000, knn5 0.7439, knn10 0.8102, hgb 0.9153, lgbm 0.9104, missforest 0.9198; decoder minus the bar's best there (knn5) +0.1950
  other: model 0.9734, mean_mode 1.0000, knn5 0.9936, knn10 0.9888, hgb 0.9753, lgbm 0.9732, missforest 0.9809; decoder minus the bar's best there (lgbm) +0.0001
splice_80nan: share of scored cells in twin rows 0.079
  twin: model 1.0248, mean_mode 1.0000, knn5 1.0744, knn10 1.0480, hgb 1.0444, lgbm 1.0365, missforest 1.0250; decoder minus the bar's best there (mean_mode) +0.0248
  other: model 1.0060, mean_mode 1.0000, knn5 1.0308, knn10 1.0222, hgb 1.0126, lgbm 1.0118, missforest 1.0068; decoder minus the bar's best there (mean_mode) +0.0060
```
