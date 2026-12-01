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

## Outcome

Not read yet.
