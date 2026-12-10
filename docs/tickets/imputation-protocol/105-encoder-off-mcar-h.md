# Does the bigger encoder's gain off MCAR on pendigits and letter hold on H, the deployable readout? (E218; pre-registered 2026-12-09 18:43 GMT-3)

This ticket was written and committed before the study's first cell. The smoke runs under its own tag and directory,
with five decode epochs, and prints no score.

- **Why:** ADR 0037's decision 3 (the bigger encoder on pendigits and letter at 40 and 60nan under MAR and MNAR, from
  E119, ticket [49](49-bigger-encoder-mar-mnar.md)) and ADR 0018's decision 4 (the same at 20nan, from E121, ticket
  [50](50-bigger-encoder-20nan-mar-mnar.md)) rest on reads at K or KC: the epoch is chosen, and on six variants the
  output calibrated, on the validation gaps' truth (ADR 0015, ADR 0027). ADR 0024's decision 2 reads MNAR claims on H,
  the epoch of the lowest validation loss with no calibration, and E119 and E121 logged nothing on H but the loss
  checkpoint's epoch. A contrast between two trainings cannot be estimated from K (plan, "What can and cannot be
  estimated"), so it is measured.
- **The user's go (2026-12-09):** "quero replicar os experimentos relevantes anteriores em H para ter suas metricas
  comparativas", then "concordo com tudo, va" to the plan
  [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md), whose step 1b this is. A GPU study under
  ADR 0024's amendment of 2026-12-09. It follows E215 on both machines and E217 (`biodeg` on H) on gorgona8.
- **Task:** T86.
- **Code:** no training code changes, flags only. `scripts/experiments/encoder_off_mcar_h_run.py` (new): E119's and
  E121's units with `--decode_checkpoint loss --decode_calibration none --score_induced_checkpoint --score_calibrated`
  on every cell, passed beside the same override `large_batch.py` built. `--selftest` resolves the namespace each
  cell trains with and asserts the loss checkpoint, no calibration, both score flags and `DECODE_PATIENCE` 0 on every
  arm and unit, that the arms differ in the three encoder keys only, that BIG equals the variant's own promoted
  file, and the 36 units by machine. `train` refuses to start unless `OMP_NUM_THREADS` is 4, the originals' threads
  a cell (`c15_queue.sh` defaults to 2). `scripts/experiments/encoder_off_mcar_h_report.py` (new): `--checks`,
  `--gate` and the read.

## The two original studies, as established on 2026-12-09

From tickets 49 and 50, the log, `large_batch.py` and the recorded state directories
(`trident-2026-10-30-large-batch-e119` and `-e121`; medusa1's cells as copied under `medusa/` on gorgona8).

| | E119 | E121 |
|---|---|---|
| Arms | `M` (the MCAR sibling's resolved configuration with LAYERS 2, DIM_FEED 32, ENCODER_FINAL_NORM none) and `BIG` (the same with LAYERS 4, DIM_FEED 256, ENCODER_FINAL_NORM layer) | the same |
| Variants | 8: {pendigits, letter} × {`marf`, `probit`} × {40, 60}nan | 4: {pendigits, letter} × {`marf`, `probit`} × 20nan |
| Seeds, folds | 42, 7, 13; five folds; 48 cells | 42, 7, 13; five folds; 24 cells |
| Machines | seed 42 on gorgona8 (14 cells), seeds 7 and 13 on medusa1 (32 cells), and the pair `letter_probit_60nan` seed 42 on medusa1 by amendment | seed 42 on gorgona8 (6 cells), seeds 7 and 13 on medusa1 (16 cells), and the pair `letter_probit_20nan` seed 42 on medusa1 by amendment |
| Run start stamps | 2026-11-03 15:21 to 19:17 GMT-3 | 2026-11-03 20:55 to 22:17 GMT-3 |
| torch | 2.11.0 (in use since 2026-10-28; `uv.lock` last changed 2026-10-30; today's environment prints 2.11.0+cu128) | the same |
| MLflow | off: no store runs, no `host` tag; the machine is known from the state directories and the tickets | the same |
| Readout of the rule | the run's headline. **K on the two `marf_40nan` variants, KC on the other six** | the run's headline. **K on all four** |
| Rule | per variant BIG − M on the induced `impute_score`, relative to M, 15 fold pairs, the project's rule, 1% SESOI; per mechanism (4 variants each) holds if BIG is better on 3 or more and worse on none, does not hold if better on 1 or fewer or worse on any, partial otherwise | the same per variant; per mechanism (2 variants each) holds if BIG is better on both and worse on none, does not hold if better on neither or worse on any, partial otherwise |
| Outcome | holds under MAR (4 of 4) and under MNAR (4 of 4) | holds under MAR (2 of 2) and under MNAR (2 of 2) |

- **How the readout was established.** The headers of all 72 recorded fold tables were read, names only. A run that
  ADR 0027 calibrated carries the family `impute/induced/uncalibrated/*` and its headline is KC. 36 of E119's 48
  tables carry it and 12 do not; none of E121's 24 does. The twelve without it in E119 are the two `marf_40nan`
  variants: `auto` goes by the share of cells missing, which is 0.275 there (ticket 49), under the 30% line. The 20
  `hyperparameters.json` on gorgona8 agree: `DECODE_CHECKPOINT` induced everywhere, `DECODE_CALIBRATION` `none` or
  `gaps` as above. The survey behind the plan had not checked E121's readout.
- **`DECODE_PATIENCE` is 0 in the recorded configuration of all 12 variants.** The 20 `hyperparameters.json` on
  gorgona8 cover 10 variants and both arms. The two variants recorded on medusa1 only (`letter_probit_60nan`,
  `letter_probit_20nan`) have no `hyperparameters.json` in the copies, but the override is built per MCAR sibling
  and arm, not per mechanism: they received the override that `letter_marf_60nan` and `letter_marf_20nan` received
  the same day from the same siblings (`letter_60`, `letter_20`), and those recorded files hold `DECODE_PATIENCE` 0
  in both arms (checked 2026-12-09). Today's resolution also gives 0 on all 12 variants and both arms
  (`--selftest`). With patience 0 the decode stage trains every epoch (600, and 450 on letter at 60nan) whatever the
  checkpoint.

## What this study is and is not (disclosures)

- **It is a second readout of E119's and E121's trainings, not a replication.** Same arms, variants, seeds and
  machines, the two moved pairs on medusa1 again, and patience 0, so each cell is expected to retrain the recorded
  trajectory and score it at another epoch. No model was saved, so the trajectory has to be trained again. The 15
  fold pairs per variant are the originals'. The study adds no independent evidence that the bigger encoder helps
  off MCAR, only what the effect is at the deployable epoch.
- **Every number of the two original studies is seen**: the per-variant differences, intervals, seed means and masked
  means of tickets 49 and 50 and the tables of ADR 0037 decision 3 and ADR 0018 decision 4 (BIG better on 12 of 12,
  −1.79% to −6.89%). Also seen while preparing this ticket: the five per-fold `impute_score` values at K of one
  recorded cell (E119's `M`, `pendigits_marf_40nan`, seed 42, from its `tracking/diagnostic_manifest.json`); the
  recorded loss and induced checkpoint epochs of `pendigits_marf_40nan`, both arms, as ranges in a dry run of the
  report; every recorded cell's wall time and the pretraining seconds of the smoke's two variants on medusa1.
- **Ticket 81's numbers are seen.** E192 (ticket [81](81-off-mcar-utility.md), 2026-11-29) printed BIG's readout
  against the bar's best baseline on `pendigits_marf_{20,40,60}nan`, seeds 3141, 5926 and 8979, on gorgona8 (the
  promoted file, so the bigger encoder; K at 20 and 40nan, KC at 60nan). They are other seeds and another readout,
  but they foreshadow the line "each arm at H against the bar" beside the primary. No H of any of the twelve
  variants exists in the store or the tickets: E192's parents log only the two epoch columns.
- **H is already inside 7 of the 360 recorded folds.** The recorded runs score nothing at the loss checkpoint, but in
  7 folds the loss and induced epochs coincide (counted from the two epoch columns only), so those folds' recorded
  uncalibrated K equals H if the cell reproduces. In E121, where the published headline was K, four of them sit
  inside ticket 50's means: BIG `letter_marf_20nan` seed 42 fold 2, BIG `pendigits_marf_20nan` seed 42 fold 3, and
  BIG `letter_probit_20nan` seed 13 folds 3 and 4. In E119 three sit on KC variants, where the published headline
  was KC and the uncalibrated K was not printed: BIG `letter_probit_40nan` seed 42 fold 1, BIG `letter_marf_60nan`
  seed 13 fold 4, and `M` (SMALL) `pendigits_marf_60nan` seed 13 fold 5.
- **What moves besides the checkpoint.**
  - **The calibration, on six of block A's eight variants.** There the recorded headline was KC, so H differs from
    the recorded readout in the epoch and in the calibration. On the two `marf_40nan` variants and in block B only
    the epoch moves. K and KC beside separate the two.
  - **The selector is the same rule in both arms** (the lowest validation loss on the fixed mask), but each arm's
    loss bottoms out at its own epoch. BIG − SMALL at H is the encoder together with where each arm's loss stops,
    which is what a deployed model gets.
  - **MLflow is on here** (tag `experiment = encoder-off-mcar-h-2026-12-09`, `arm`, `block`, and ADR 0034's `host`);
    the recorded runs had it off. The tag carries the pre-registration date, as E215's does, though the cells start
    after midnight.
  - **The source.** 21 commits touched `src/` or `train.py` since 2026-11-03, each behind a default-off flag
    (`DECODE_METRIC` 4ecbb0d, `--train_rows` 9e780d3, 1722fcd, the sliced term 40a90d8, the Huber loss 43c1a31 among
    them). Today's resolved configuration equals the recorded one on every key the recorded file holds but
    `DECODE_CHECKPOINT` and `DECODE_CALIBRATION`, on all 20 files (checked); four keys are new, at their off values
    (`DECODE_SW_WEIGHT` 0.0, `DECODE_HUBER_DELTA` 0.0, `TRAIN_ROWS` 0, `DECODE_METRIC` impute_score).
  - **Earlier same-machine reproductions of two of these cells.** ADR 0018's verification of decision 4
    (2026-11-03 23:05 GMT-3) reran BIG `pendigits_marf_20nan` seed 7 on medusa1, and ADR 0037's verification of
    decision 3 (2026-11-03 20:46 GMT-3) reran BIG `pendigits_marf_40nan` seed 7 on medusa1, both with no override and
    MLflow off. Each equalled E121's or E119's recorded cell on all 68 numeric fold columns. The smoke of E215 (ticket
    [102](102-wide-huber-h.md)) reproduced E212's smoke bit for bit on medusa1 on 2026-12-09, on one source
    (43c1a31) with MLflow on. None of the three crossed a commit and none crossed MLflow off to on, so reproduction of
    a cell of 2026-11-03 today is expected and not shown. This study's gate is the first test across source commits
    and across MLflow off to on.
  - **The baselines are refit.** 1722fcd (2026-11-17) changed a module the cache key hashes, so no entry of
    2026-11-03 is read. The only later runs of these variants (E192, seeds 3141/5926/8979, gorgona8) use other
    folds. The pair's first cell (SMALL) refits them and BIG reads them from the cache.
  - The promoted files of the twelve variants (64aa5de, 92a5ce9) now exist. The runner does not read them: both arms
    are overrides over the MCAR sibling, as recorded. `--selftest` asserts that BIG equals the variant's own file.
- **Arm names.** `SMALL` is E119's and E121's arm `M`, renamed because M is a readout (E43). `BIG` is unchanged.
  H, K and KC are readouts of one run.
- **Tables (ADR 0026).** pendigits and letter are development tables: their 20nan variants are among the 21
  development variants, and ADR 0036 and ADR 0037 were decided on their 40 and 60nan variants. The off-MCAR files are
  other masks on the same rows and labels. The encoder was chosen on these tables under MCAR. No confirmation table
  (`biodeg`, `nomao`, the twelve new OpenML tables) is read, and nothing is tuned or chosen here.
- **One study, two blocks, never pooled.** Block A is E119's variants and rule and speaks to ADR 0037 decision 3;
  block B is E121's and speaks to ADR 0018 decision 4. One runner, one launch and one read, because the arms, seeds,
  machines, code and recipe are the same and a second read after the first would be a read with knowledge. Four
  calls, one per block and mechanism; no count is formed across blocks or across mechanisms.
- **Never pooled with and never differenced against E119, E121, E113, E116 or E38.** Against the originals the only
  comparison is the gate below, which prints equalities, and the H − K contrasts are read inside each run.
- **The rules are E119's and E121's**, word for word but for the readout and the arm's name. Written before the
  first cell.
- **Expectation, written before the first cell:** block A: holds under MAR about 70, under MNAR about 60; block B:
  about 75 under each. I expect BIG's lead to shrink at H, where the epoch is chosen on the loss and not on the gaps.

## Design and rule (fixed before the first cell)

- **Arms:** `SMALL` (LAYERS 2, DIM_FEED 32, ENCODER_FINAL_NORM none) and `BIG` (LAYERS 4, DIM_FEED 256,
  ENCODER_FINAL_NORM layer), each over the MCAR sibling's resolved configuration (`<base>_<level>nan`, ADR 0036's
  P600 where it applies). Every cell also passes the recipe: `--decode_checkpoint loss --decode_calibration none
  --score_induced_checkpoint --score_calibrated`.
- **Variants:** block A, {pendigits, letter} × {`marf`, `probit`} × {40, 60}nan (8); block B, the same × 20nan (4).
  The data files are those of 2026-11-03 (unmodified on gorgona8 since 15:18 and 20:54 GMT-3 that day).
- **Seeds and units:** 42, 7, 13; five folds; 72 runs. A unit is one variant and seed, SMALL then BIG in one queue;
  36 units. Four threads a cell, as recorded (`QUEUE_THREADS=4`; `train` refuses any other value).
- **Machines by seed (ADR 0035), each unit where its recorded run trained:**
  - gorgona8: seed 42, but for the two moved pairs. 10 units, 20 cells (block A 7 units, block B 3).
  - medusa1: seeds 7 and 13, and `letter_probit_60nan` and `letter_probit_20nan` at seed 42. 26 units, 52 cells
    (block A 17 units, block B 9).
  - Both arms of a pair on one machine. `train` refuses a unit that is not this machine's.
- **Baselines and the source freeze:** SMALL fits the fold's baselines and BIG reads them from the cache (the key
  holds the machine, data, cells and module sources, never the model's flags). Both checkouts hold the same `src/`
  at launch (`git diff --stat <launch commit> HEAD -- src train.py main.py opt.py` empty on both, checked before the
  first cell), and no `src/` change is pulled on either machine until the study's last cell ends.
- **Readout:** induced cells, the run's headline, which is H: loss checkpoint, uncalibrated at every level.
- **Primary, per block and never pooled.** Per variant, BIG − SMALL on the induced `impute_score` at H, relative to
  SMALL, 15 fold pairs, the project's rule (`report_common.verdict`: 95% t interval of the fold differences excluding
  zero with every seed agreeing in sign), 1% SESOI.
  - **Block A (E119's rule), per mechanism (4 variants each):** **holds** if BIG is better on 3 or more and worse on
    none; **does not hold** if better on 1 or fewer, or worse on any; **partial** otherwise.
  - **Block B (E121's rule), per mechanism (2 variants each):** **holds** if BIG is better on both and worse on none;
    **does not hold** if better on neither, or worse on any; **partial** otherwise.
- **What each call would put before the user, written now.** Nothing changes on its own; the ADRs change only on the
  user's decision.
  - **holds** (a block and mechanism): that decision's statement for that mechanism is also found at the readout a
    deployed model uses. The user may have ADR 0037 decision 3 (block A) or ADR 0018 decision 4 (block B) say which
    readout each of its numbers is on.
  - **does not hold:** for that mechanism at those levels, the gain was read only with the oracle epoch or the
    oracle calibration. Under MNAR that is the reading ADR 0024's decision 2 rules out. The question for the user is
    whether that decision's scope for the mechanism stays as written, is marked as an oracle-readout result, or is
    narrowed, and whether those variants' promoted files keep the bigger encoder.
  - **partial:** no reading for that block and mechanism; the per-variant lines go to the user as they are.
- **Secondary, no call:** per variant, BIG − SMALL on the masked cells' `impute_score` at H, relative, as the
  originals printed it.
- **Beside, no call:**
  - BIG − SMALL at K and at KC, same arithmetic. The line says which of the two the recorded study read; the gate
    expects that one to equal the recorded numbers.
  - per arm, H − K and H − KC on the same trajectory (what deployability costs each encoder);
  - each arm at H against the bar's best baseline by `impute_score` (absolute differences, margin 1% of the bar's
    mean). The bar's member is named in the report only; no thesis-facing sentence names a GBDT.
  - the loss and induced checkpoint epochs; wall time.
- **Gate (no score, in the morning, before the read):**
  `encoder_off_mcar_h_report.py --gate`. For every finished cell against the recorded run of the same arm, variant
  and seed, whether these are equal per fold, as counts of cells, exactly and within 1e-9: the loss checkpoint's
  epoch; the induced checkpoint's epoch; K beside (the recorded headline where it was K, its `uncalibrated` family
  where it was KC); K beside on the masked cells; KC beside (the recorded headline, on the 36 cells where it was
  KC); every baseline column, counted apart; the configuration but for the checkpoint and calibration, where the
  record holds a `hyperparameters.json`. On gorgona8 the recorded tables of all 72 cells are found (checked with no
  cell run: "one recorded fold table for 72 of 72 cells"); medusa1 gates against its own state
  (`E119_STATE`, `E121_STATE`).
  - **If the model's lines pass,** K and KC beside are E119's and E121's numbers and the note says so.
  - **If they fail on any cell,** the study stands on its own runs (H, K and KC come from one trajectory inside each
    run), the note lists what differed, K and KC beside are this study's own, the study is then a rerun on the
    recorded seeds and not a second readout of the recorded trainings, and the plan's assumption that a cell of
    2026-11-03 reproduces on the same machine is dropped for its later steps.
  - **If only the baselines differ,** the primary is untouched (it reads the model only); the arms against the bar
    are then against today's refit baselines, and the note says so.
  - The gate changes neither the rule nor the read.
- **Report:** `encoder_off_mcar_h_report.py`, committed with this ticket. `--checks` prints no score and exits
  non-zero on any failure: one finished run per cell, five folds; in every `hyperparameters.json`
  `DECODE_CHECKPOINT = loss`, `DECODE_CALIBRATION = none`, `DECODE_PATIENCE = 0` and the arm's encoder; every
  column the read and the gate use present with no null (`impute/{induced,masked}/impute_score`,
  `impute/induced/induced_checkpoint/*`, `impute/masked/induced_checkpoint/*`,
  `impute/induced/induced_checkpoint_calibrated/*` for `rmse_num_z`, `mae_num_z` and `impute_score`, both epoch
  columns, `total_seconds`, `finetune_seconds`); the H, K and KC keys the read uses equal to what
  `report_common.readout_key` resolves; `report_common.opponent(frame, "bar")` called on every run, printing
  nothing, so a baseline no class names fails here and never halfway through the read. It also counts the pairs
  whose baselines are equal and prints each arm's `finetune_seconds` range. medusa1's run directories are copied into
  `<gorgona8 state>/medusa1/results` before the read. Before it, in the store: 72 parents `FINISHED` under the tag,
  none `RUNNING`, any `FAILED` listed and explained, mirrors, `decode_checkpoint = loss` and
  `decode_calibration = none` on each, hosts as the units say. Read once, with every cell done; a cut stays partial.

## Smoke (with the launch)

- There is no recorded five-epoch run of these variants, so the smoke tests the mechanics and the gate waits for the
  first full cells.
- medusa1, after its E215 queues end (between 00:00 and 01:15 GMT-3 on 2026-12-10), so no E215 cell shares its
  cards or its baseline cache. Two queues through `c15_queue.sh` (`--todo <q> 2`), one per card, each `SMALL` then
  `BIG`: `pendigits_probit_20nan` and `pendigits_probit_60nan` at seed 9903 (in no store tag; one variant on each
  side of the 30% line), `ENCODER_H_SMOKE=1`, `QUEUE_THREADS=4`, five decode epochs, tag
  `encoder-off-mcar-h-smoke-2026-12-09`, state `/scratch/diogoneiss/e218-smoke`. The arms run one after the other so
  that BIG can read what SMALL cached, as in the study.
- **Its time.** The smoke pretrains in full (300 epochs). The record on medusa1 gives 12 to 47 s a fold of
  pretraining for these two variants, so 1 to 4 minutes a cell; with five decode epochs a cell costs at most its
  recorded time (74 to 165 s a fold, so at most about 14 minutes a cell), under 30 minutes a queue. E216's
  CPU lanes may still run on medusa1 then and slow it.
- **Gate for the queues:** the chain starts medusa1's four queues only if `--checks` on the smoke's state exits 0. A
  smoke cell that failed leaves no summary, so `--checks` fails on it (`c15_queue.sh` itself exits 0 whatever its
  cells did).
- **The checks' column names against a real table.** Before this ticket, the 15 names `--checks` asserts were found
  in the header (names only) of a fold table of E215, written today under the same recipe on gorgona8
  (`gas-drift_20nan` seed 7346, `SQ`), and `report_common.readout_key` resolved H, K and KC on it to the keys the
  read uses.
- **Read in the morning, not gating:** four parents `FINISHED` under the smoke's tag with mirrors; the cache, by
  `finetune_seconds` and not by the growth of `results/baseline_cache`, which other studies' cells write on the same
  machine. A hit shows as BIG's fine-tuning a small part of SMALL's on the same fold (E215's cached smoke cells took
  12 to 13 s a fold). A miss costs time only.
- gorgona8's queues start before the smoke (see below): its cells resume and nothing reads a score. If the smoke's
  checks fail, medusa1's queues do not start; in the morning the failure is read, and if it is a fault in the runner
  gorgona8's queues are stopped, their run directories moved aside and the cells run again.
- `--gate` runs on each machine in the morning, on whatever cells have finished, and again on the whole study before
  the read. Its result is noted whatever it is.

## Machines and projection

- **Queues:** `c15_queue.sh` with `QUEUE_RUNNER=scripts/experiments/encoder_off_mcar_h_run.py`, `QUEUE_STATE` and
  `QUEUE_THREADS=4`. gorgona8: `--todo <q> 2`, two queues on its card, state
  `/scratch2/diogoneiss/trident-2026-12-09-encoder-off-mcar-h`. medusa1: `--todo <q> 4`, queues 1 and 3 on card 0,
  2 and 4 on card 1, state `/scratch/diogoneiss/trident-2026-12-09-encoder-off-mcar-h`. medusa1's lines run in a
  login shell, so that `MLFLOW_TRACKING_URI` is the one `~/.bashrc` exports. The launch is automatic, by a chain
  script: the smoke, then `--checks` on its state with exit code 0 required, then medusa1's queues. Nobody reads a
  score at night.
- **What the projection rests on:** the recorded cells' wall times (the folds' `total_seconds`), which were run the
  same way: two queues on gorgona8 and four on medusa1, four threads a cell, the first arm of each pair fitting the
  baselines and BIG reading them. Beside E215, the recipe's extra scoring did not show in the cell times (about
  33 minutes a fold against 2.85 to 2.9 h a cell, ticket 102). Not in it: MLflow logging (the record had it off) and
  other users' load.
- **Other work on the machines.** E215's two queues hold gorgona8's card until about 21:15 GMT-3 (peak card memory
  22,099 MiB of 24,564, so nothing shares the card with them), and E217 (`biodeg` on H, about 2 h) follows them
  there. E215's four queues hold medusa1's cards until between 00:00 and 01:15 GMT-3 on 2026-12-10. E216's tuned-bar
  CPU lanes (ticket [103](103-new-tables-h.md)) run until about 21:00 GMT-3 on gorgona8, before this study starts
  there, and up to about 01:30 GMT-3 on 2026-12-10 on medusa1, where they overlap the smoke and possibly the first
  cells.
- **gorgona8, 20 cells:** recorded SMALL 20 to 55 minutes a cell, BIG 27 to 75. E119's 14 cells sum to 519 minutes
  and E121's 6 to 206: 726 minutes. The unit order deals them as 364 and 362 minutes: **about 6.1 h**. Start after
  E217 ends, about 23:30 GMT-3 on 2026-12-09; end about 05:35 GMT-3 on 2026-12-10.
- **medusa1, 52 cells:** recorded 7 to 44 minutes a cell. E119's 34 cells sum to 662 minutes and E121's 18 to 233:
  896 minutes. The unit order deals them as 231, 222, 210 and 234 minutes: **about 3.9 h**. With the smoke and its
  checks (up to about 30 minutes) starting between 00:00 and 01:15 GMT-3, the queues start between about 00:30 and
  01:45 and end between about 04:25 and 05:40 GMT-3 on 2026-12-10. Seed 7's recorded cells were slower than seed
  13's on most variants. medusa1 was shared that day with E120 and another user's job on card 0 (ticket 49); which
  card each seed ran on is not recorded.
- 72 cells, 27 h of cell time.
- **The 10:00 cut.** Everything stops at 10:00 GMT-3 on 2026-12-10 by a STOP file in each state directory;
  `c15_queue.sh` checks it between cells, so no cell starts after 10:00 and a cell already running finishes (up to
  about 75 minutes on gorgona8 by the record). On gorgona8 the window from 23:30 to 10:00 is 630 minutes against
  364 projected for the longer queue, so the queues are cut only if the cells run more than 1.7 times slower than
  recorded. On medusa1 the window from 01:45 at the latest is 495 minutes against 234, a cut only past 2.1 times.
  **A study cut at 10:00 stays partial:** it is not read, the cells left resume later from the same states, and the
  note records which cells were missing.
- **Stop rule for cost:** if a queue's first SMALL cell took more than twice its recorded time, that machine's
  queues are stopped between cells (STOP file) and the user is asked. Nobody watches at night, so the rule is
  applied when the progress logs are read in the morning; the 10:00 STOP bounds the night.

## Notes
- **2026-12-09 18:48 GMT-3, before the launch (no score).** Started by `scripts/experiments/h_overnight_chain.sh`, one per machine, on
  the user's go for the night (2026-12-09): "pode ja agendar coisas pra toda a madrugada? deixar rodando ate 10h de
  amanha". The chain waits for E215's queues on each machine, runs the smoke, requires `--checks` exit 0 on it, then
  starts the queues; it writes STOP files at 10:00 GMT-3 on 2026-12-10. Its bare `wait` was checked on a stub not to
  wait for the 10:00 timer.
- **2026-12-09 18:48 GMT-3, configuration against the record (no score).** For each of the 20 recorded `hyperparameters.json` on
  gorgona8 (E119 and E121, arms M and BIG, seed 42), the configuration `train` resolves today for the same arm, variant
  and seed (override and recipe) equals the recorded one on every recorded key but `DECODE_CHECKPOINT` and
  `DECODE_CALIBRATION`: 20 of 20, 0 differing. Keys added since and absent in the records: `DECODE_HUBER_DELTA`,
  `DECODE_METRIC`, `DECODE_SW_WEIGHT`, `TRAIN_ROWS`, each at its default, which the code treats as the earlier
  behaviour. medusa1's records were not compared.
- **2026-12-09 18:51 GMT-3, chains launched (no score).** At e0f303d on both machines (medusa1 pulled it; `git diff --stat f028729
  HEAD` empty there for `src/`, `train.py`, `main.py`, `opt.py`, `c15_queue.sh` and `wide_huber_run.py`, so E215's
  running cells are untouched). medusa1: `MLFLOW_TRACKING_URI` the leader's tunnel; E218's `--selftest` passed for the
  study and the smoke; `--todo` lists 14, 14, 12 and 12 cells in its four queues; the twelve MAR and MNAR variant files
  equal gorgona8's by md5. Chains started 18:50:55 (gorgona8) and 18:50:57 GMT-3 (medusa1), each waiting for E215's
  queues on its machine; each 10:00 timer process is running.
- **2026-12-09 22:10 GMT-3, gorgona8's queues started (no score).** E217 ended on gorgona8 at 22:06:02, and the chain
  started E218's two gorgona8 queues then (no smoke on this machine, as written above); first cells
  `SMALL_pendigits_marf_40nan_s42` and `SMALL_pendigits_probit_40nan_s42`. Projected end on gorgona8 about 04:00 GMT-3
  on 2026-12-10, from the recorded wall times. medusa1 still runs E215 (9 cells done, 0 failed); its smoke follows.
- **2026-12-10 00:20 GMT-3, medusa1's smoke passed, queues launched; gate on gorgona8's first cells (no score).** E215 ended on
  medusa1 at 23:56:58 (14 cells, 0 failed). The smoke (seed 9903, `pendigits_probit_20nan` and `_60nan`, state
  `/scratch/diogoneiss/e218-smoke`) ran from 23:56:58; `--checks` exit 0 at 00:13:55, stderr empty: "checks passed: 4
  runs, five folds each; loss checkpoint, no calibration, DECODE_PATIENCE 0 and the arm's encoder in every run; the 15
  columns the read uses present with no null, H, K and KC keys as report_common resolves them, the bar resolved on
  every run; baselines equal within the pair on 2 of 2; finetune_seconds a fold SMALL 27 to 33, BIG 1 to 1; units by
  machine: gorgona8 0, medusa1 2" (BIG at 1 s: the fold's baselines read from the cache SMALL wrote). The four queues
  started at 00:13:55. On gorgona8, which ran without a smoke of its own, `--gate` on the 6 cells finished by then,
  exit 0, stderr empty: one recorded fold table for 72 of 72 cells; loss epoch, induced epoch, K beside, K beside on
  masked cells, baselines and the configuration but for the checkpoint and calibration equal on 6 of 6 (exactly and
  within 1e-9), KC beside on 3 of 3. So the risk named above for gorgona8's cells did not occur on those six.
- **2026-12-10 05:07 GMT-3, all 72 cells done, checks and gate (no score).** medusa1's four queues ended at 04:54:03 (52
  cells, 0 failed), gorgona8's two at 05:05:51 (20 cells, 0 failed); both chains ended. medusa1's `results` copied to
  `<gorgona8 state>/medusa1/results` with `rsync --ignore-existing` (52 cell directories). `--checks` exit 0, stderr
  empty: "checks passed: 72 runs, five folds each; loss checkpoint, no calibration, DECODE_PATIENCE 0 and the arm's
  encoder in every run; the 15 columns the read uses present with no null, H, K and KC keys as report_common resolves
  them, the bar resolved on every run; baselines equal within the pair on 36 of 36; finetune_seconds a fold SMALL 46
  to 542, BIG 41 to 654; units by machine: gorgona8 10, medusa1 26". `--gate` against E119's and E121's states, exit
  0, stderr empty: one recorded fold table for 72 of 72 cells, 72 finished of 72; loss epoch, induced epoch, K beside,
  K beside on masked cells and baselines equal on 72 of 72 (exactly and within 1e-9); KC beside on 36 of 36; the
  configuration but for the checkpoint and calibration on 20 of 20 (the recorded `hyperparameters.json` exists only for
  gorgona8's cells; medusa1's copies on gorgona8 hold none). So the H read is a second readout of E119's and E121's
  trainings. The read, and the cost stop rule from the progress logs, wait for the morning, after the advisor.
