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

## Note (2026-12-10 16:49 GMT-3): the cost stop rule, applied from the progress logs (times only)

- Not triggered. Each queue's first SMALL cell against the recorded wall of the same variant and seed in arm `M`
  (E119's and E121's `progress.log`, each machine its own): gorgona8 queue 1 `pendigits_marf_40nan` s42 25 against
  22 minutes (1.14), queue 2 `pendigits_probit_40nan` s42 25 against 20 (1.24); medusa1 queues 1 to 4
  (`letter_*_60nan`, seeds 13 and 7) 28/24 (1.18), 29/23 (1.30), 32/32 (1.01), 32/44 (0.72). The limit was 2.
- A first pass of the script matched both recorded arms (`M_` and `BIG_`) and was redone against `M` alone; the
  figures above are the second pass. Script: the session scratchpad's `cost218.py` (timestamps only).

## Outcome (read once 2026-12-10 16:46 GMT-3; written 2026-12-10 16:49 GMT-3): all four calls hold

Read once at 16:46:33 GMT-3 at 888cace, `QUEUE_STATE=/scratch2/diogoneiss/trident-2026-12-09-encoder-off-mcar-h`,
`ENCODER_H_SMOKE` unset; `git diff --stat e0f303d 888cace` empty on `encoder_off_mcar_h_report.py`,
`encoder_off_mcar_h_run.py` and `report_common.py`, working tree clean on them. Before it: `--checks` exit 0, stderr
empty ("checks passed: 72 runs, five folds each; … baselines equal within the pair on 36 of 36; finetune_seconds a
fold SMALL 46 to 542, BIG 41 to 654; units by machine: gorgona8 10, medusa1 26"); in the store, 72 parents
`FINISHED` and active (gorgona8 10 SMALL and 10 BIG, `medusa` 26 and 26), `loss`/`none`, none `RUNNING`, 72 mirrors.
Exit 0, stderr empty, 231 lines, `/scratch2/diogoneiss/trident-2026-12-09-encoder-off-mcar-h/read.out`, copied
unedited below.

**Four calls, never merged (BIG − SMALL on induced `impute_score` at H, relative to SMALL):**

| Block | Mechanism | Better / no difference / worse | Call |
|---|---|---|---|
| A (E119's variants, 40 and 60nan, ADR 0037 decision 3) | MAR (`marf`) | 4 / 0 / 0 of 4 | holds |
| A | MNAR (`probit`) | 4 / 0 / 0 of 4 | holds |
| B (E121's variants, 20nan, ADR 0018 decision 4) | MAR | 2 / 0 / 0 of 2 | holds |
| B | MNAR | 2 / 0 / 0 of 2 | holds |

- **What it means, as written before the first cell:** each decision's statement for that mechanism is also found at
  the readout a deployed model uses. The user may have ADR 0037 decision 3 (block A) and ADR 0018 decision 4 (block
  B) say which readout each of its numbers is on. Nothing changes on its own.
- **A second readout, not a replication.** The gate found epochs, K, the masked cells and the baselines equal to
  E119's and E121's runs on 72 of 72 and KC on 36 of 36; the configuration was compared on gorgona8's 20 cells only
  (medusa1's copies hold no recorded `hyperparameters.json`).
- **The thinnest call:** `letter_probit_60nan`, −1.05% [−1.42%, −0.68%], about the size of the 1% margin, seeds
  −0.76%, −1.47%, −0.92%.
- **Beside, no call (counted by script from this printout):**
  - Each arm at H against the bar: better on 11 of 12 variants for each arm; on `letter_marf_20nan` both arms are
    worse than the bar, so there "BIG better than SMALL" is not "ahead of the bar".
  - H − KC on the same trajectory is "worse" for both arms on all 12 variants; H − K is "worse" for each arm on 6 of
    block A's 8 and, in block B, on 2 of 4 for SMALL and none for BIG ("equivalent" on 4).
- **The expectation:** the four calls went better than guessed (holds about 70 and 60 in block A, 75 in block B).
  "BIG's lead shrinks at H": against the recorded readout (K on the two `marf_40nan` variants, KC on the other six),
  the lead is smaller at H on 8 of block A's 8; in block B (recorded readout K) it is smaller on 1 of 4 and larger on
  3, by at most 0.13 points. Counts only, no test.
- No ADR or default change; E220's band is not set beside any line here. The thesis sentences are the user's.

<details><summary>Printout (unedited)</summary>

```
checks passed: 72 runs, five folds each; loss checkpoint, no calibration, DECODE_PATIENCE 0 and the arm's encoder in every run; the 15 columns the read uses present with no null, H, K and KC keys as report_common resolves them, the bar resolved on every run; baselines equal within the pair on 36 of 36; finetune_seconds a fold SMALL 46 to 542, BIG 41 to 654; units by machine: gorgona8 10, medusa1 26

## Block A (E119's variants, 40 and 60nan, ADR 0037 decision 3): BIG − SMALL on impute/induced/impute_score at H, relative to SMALL (fold-pair t, seed agreement, SESOI 0.01)

pendigits_marf_40nan (seeds [42, 7, 13], 15 fold pairs; H: loss checkpoint, no calibration, induced cells; the recorded study read K)
  PRIMARY BIG − SMALL impute_score at H: -3.53% [-4.74%, -2.33%], by seed -4.00%, -2.45%, -4.15% -> better; masked -4.22%
  beside, no call:
  BIG − SMALL impute_score at K: -3.61% [-4.41%, -2.81%], by seed -3.81%, -2.97%, -4.05% -> better
  BIG − SMALL impute_score at KC: -5.48% [-6.32%, -4.64%], by seed -5.71%, -4.89%, -5.84% -> better
  SMALL: H − K impute_score: 0.3284 against 0.3269: +0.0015 [-0.0004, +0.0034], by seed +0.0026, -0.0006, +0.0024 -> none
  SMALL: H − KC impute_score: 0.3284 against 0.3254: +0.0030 [+0.0011, +0.0050], by seed +0.0044, +0.0008, +0.0039 -> worse
  SMALL at H − bar (knn5) impute_score: 0.3284 against 0.3549: -0.0264 [-0.0300, -0.0228], by seed -0.0254, -0.0298, -0.0241 -> better
  SMALL: loss checkpoint epoch per fold 423 to 571 (median 541)
  SMALL: induced checkpoint epoch per fold 477 to 588 (median 538)
  SMALL: 0.20 h per run (folds' total_seconds)
  BIG: H − K impute_score: 0.3169 against 0.3152: +0.0017 [-0.0002, +0.0035], by seed +0.0019, +0.0012, +0.0020 -> none
  BIG: H − KC impute_score: 0.3169 against 0.3076: +0.0093 [+0.0072, +0.0114], by seed +0.0098, +0.0087, +0.0093 -> worse
  BIG at H − bar (knn5) impute_score: 0.3169 against 0.3549: -0.0380 [-0.0425, -0.0336], by seed -0.0386, -0.0377, -0.0378 -> better
  BIG: loss checkpoint epoch per fold 362 to 547 (median 514)
  BIG: induced checkpoint epoch per fold 385 to 586 (median 526)
  BIG: 0.29 h per run (folds' total_seconds)

pendigits_marf_60nan (seeds [42, 7, 13], 15 fold pairs; H: loss checkpoint, no calibration, induced cells; the recorded study read KC)
  PRIMARY BIG − SMALL impute_score at H: -2.77% [-3.55%, -1.99%], by seed -3.17%, -3.14%, -2.01% -> better; masked -2.97%
  beside, no call:
  BIG − SMALL impute_score at K: -3.02% [-3.57%, -2.48%], by seed -3.31%, -2.92%, -2.84% -> better
  BIG − SMALL impute_score at KC: -4.73% [-5.25%, -4.21%], by seed -4.96%, -4.59%, -4.65% -> better
  SMALL: H − K impute_score: 0.3733 against 0.3701: +0.0032 [+0.0016, +0.0047], by seed +0.0008, +0.0044, +0.0043 -> worse
  SMALL: H − KC impute_score: 0.3733 against 0.3677: +0.0056 [+0.0040, +0.0072], by seed +0.0026, +0.0069, +0.0073 -> worse
  SMALL at H − bar (knn5) impute_score: 0.3733 against 0.4107: -0.0374 [-0.0412, -0.0335], by seed -0.0388, -0.0369, -0.0365 -> better
  SMALL: loss checkpoint epoch per fold 423 to 575 (median 486)
  SMALL: induced checkpoint epoch per fold 490 to 592 (median 542)
  SMALL: 0.20 h per run (folds' total_seconds)
  BIG: H − K impute_score: 0.3629 against 0.3589: +0.0040 [+0.0009, +0.0071], by seed +0.0013, +0.0034, +0.0073 -> worse
  BIG: H − KC impute_score: 0.3629 against 0.3503: +0.0126 [+0.0094, +0.0158], by seed +0.0091, +0.0119, +0.0169 -> worse
  BIG at H − bar (knn5) impute_score: 0.3629 against 0.4107: -0.0477 [-0.0518, -0.0437], by seed -0.0506, -0.0486, -0.0440 -> better
  BIG: loss checkpoint epoch per fold 322 to 571 (median 494)
  BIG: induced checkpoint epoch per fold 450 to 562 (median 513)
  BIG: 0.28 h per run (folds' total_seconds)

letter_marf_40nan (seeds [42, 7, 13], 15 fold pairs; H: loss checkpoint, no calibration, induced cells; the recorded study read K)
  PRIMARY BIG − SMALL impute_score at H: -5.84% [-6.20%, -5.49%], by seed -5.78%, -5.81%, -5.93% -> better; masked -5.24%
  beside, no call:
  BIG − SMALL impute_score at K: -5.94% [-6.26%, -5.63%], by seed -6.02%, -5.92%, -5.89% -> better
  BIG − SMALL impute_score at KC: -7.38% [-7.75%, -7.02%], by seed -7.47%, -7.33%, -7.36% -> better
  SMALL: H − K impute_score: 0.4445 against 0.4440: +0.0004 [-0.0001, +0.0009], by seed +0.0000, +0.0002, +0.0010 -> equivalent
  SMALL: H − KC impute_score: 0.4445 against 0.4423: +0.0022 [+0.0016, +0.0028], by seed +0.0017, +0.0020, +0.0028 -> worse
  SMALL at H − bar (knn5) impute_score: 0.4445 against 0.4652: -0.0208 [-0.0225, -0.0191], by seed -0.0211, -0.0207, -0.0205 -> better
  SMALL: loss checkpoint epoch per fold 500 to 587 (median 536)
  SMALL: induced checkpoint epoch per fold 496 to 595 (median 532)
  SMALL: 0.30 h per run (folds' total_seconds)
  BIG: H − K impute_score: 0.4185 against 0.4176: +0.0009 [-0.0001, +0.0018], by seed +0.0011, +0.0007, +0.0008 -> equivalent
  BIG: H − KC impute_score: 0.4185 against 0.4096: +0.0089 [+0.0078, +0.0099], by seed +0.0090, +0.0086, +0.0090 -> worse
  BIG at H − bar (knn5) impute_score: 0.4185 against 0.4652: -0.0467 [-0.0485, -0.0449], by seed -0.0468, -0.0465, -0.0469 -> better
  BIG: loss checkpoint epoch per fold 432 to 571 (median 501)
  BIG: induced checkpoint epoch per fold 441 to 563 (median 523)
  BIG: 0.46 h per run (folds' total_seconds)

letter_marf_60nan (seeds [42, 7, 13], 15 fold pairs; H: loss checkpoint, no calibration, induced cells; the recorded study read KC)
  PRIMARY BIG − SMALL impute_score at H: -3.44% [-3.84%, -3.03%], by seed -3.29%, -3.42%, -3.61% -> better; masked -2.18%
  beside, no call:
  BIG − SMALL impute_score at K: -3.58% [-3.93%, -3.22%], by seed -3.28%, -3.64%, -3.81% -> better
  BIG − SMALL impute_score at KC: -5.06% [-5.41%, -4.70%], by seed -4.86%, -4.98%, -5.33% -> better
  SMALL: H − K impute_score: 0.5153 against 0.5141: +0.0012 [+0.0005, +0.0019], by seed +0.0012, +0.0014, +0.0009 -> worse
  SMALL: H − KC impute_score: 0.5153 against 0.5116: +0.0037 [+0.0031, +0.0043], by seed +0.0035, +0.0040, +0.0037 -> worse
  SMALL at H − bar (lgbm) impute_score: 0.5153 against 0.5387: -0.0234 [-0.0247, -0.0221], by seed -0.0250, -0.0233, -0.0218 -> better
  SMALL: loss checkpoint epoch per fold 323 to 422 (median 387)
  SMALL: induced checkpoint epoch per fold 366 to 442 (median 404)
  SMALL: 0.56 h per run (folds' total_seconds)
  BIG: H − K impute_score: 0.4976 against 0.4957: +0.0019 [+0.0005, +0.0032], by seed +0.0012, +0.0024, +0.0019 -> worse
  BIG: H − KC impute_score: 0.4976 against 0.4857: +0.0119 [+0.0102, +0.0135], by seed +0.0114, +0.0118, +0.0124 -> worse
  BIG at H − bar (lgbm) impute_score: 0.4976 against 0.5387: -0.0411 [-0.0429, -0.0393], by seed -0.0419, -0.0409, -0.0405 -> better
  BIG: loss checkpoint epoch per fold 314 to 413 (median 365)
  BIG: induced checkpoint epoch per fold 332 to 431 (median 391)
  BIG: 0.86 h per run (folds' total_seconds)

pendigits_probit_40nan (seeds [42, 7, 13], 15 fold pairs; H: loss checkpoint, no calibration, induced cells; the recorded study read KC)
  PRIMARY BIG − SMALL impute_score at H: -4.84% [-5.82%, -3.87%], by seed -5.38%, -3.95%, -5.20% -> better; masked -3.78%
  beside, no call:
  BIG − SMALL impute_score at K: -5.48% [-5.96%, -5.00%], by seed -5.82%, -4.76%, -5.86% -> better
  BIG − SMALL impute_score at KC: -6.89% [-7.34%, -6.43%], by seed -7.17%, -6.22%, -7.27% -> better
  SMALL: H − K impute_score: 0.3896 against 0.3875: +0.0021 [+0.0006, +0.0037], by seed +0.0006, +0.0027, +0.0030 -> worse
  SMALL: H − KC impute_score: 0.3896 against 0.3866: +0.0030 [+0.0015, +0.0045], by seed +0.0016, +0.0036, +0.0039 -> worse
  SMALL at H − bar (hgb, lgbm) impute_score: 0.3896 against 0.4589: -0.0693 [-0.0720, -0.0666], by seed -0.0704, -0.0696, -0.0679 -> better
  SMALL: loss checkpoint epoch per fold 420 to 591 (median 538)
  SMALL: induced checkpoint epoch per fold 495 to 578 (median 551)
  SMALL: 0.20 h per run (folds' total_seconds)
  BIG: H − K impute_score: 0.3706 against 0.3662: +0.0044 [+0.0021, +0.0067], by seed +0.0023, +0.0056, +0.0054 -> worse
  BIG: H − KC impute_score: 0.3706 against 0.3599: +0.0107 [+0.0084, +0.0130], by seed +0.0084, +0.0120, +0.0116 -> worse
  BIG at H − bar (hgb, lgbm) impute_score: 0.3706 against 0.4589: -0.0882 [-0.0918, -0.0847], by seed -0.0914, -0.0851, -0.0882 -> better
  BIG: loss checkpoint epoch per fold 348 to 548 (median 478)
  BIG: induced checkpoint epoch per fold 460 to 586 (median 528)
  BIG: 0.29 h per run (folds' total_seconds)

pendigits_probit_60nan (seeds [42, 7, 13], 15 fold pairs; H: loss checkpoint, no calibration, induced cells; the recorded study read KC)
  PRIMARY BIG − SMALL impute_score at H: -2.31% [-3.33%, -1.29%], by seed -3.48%, -1.46%, -1.98% -> better; masked -0.54%
  beside, no call:
  BIG − SMALL impute_score at K: -2.83% [-3.24%, -2.42%], by seed -2.73%, -2.64%, -3.13% -> better
  BIG − SMALL impute_score at KC: -3.55% [-3.93%, -3.18%], by seed -3.49%, -3.32%, -3.85% -> better
  SMALL: H − K impute_score: 0.5345 against 0.5258: +0.0088 [+0.0052, +0.0123], by seed +0.0122, +0.0060, +0.0080 -> worse
  SMALL: H − KC impute_score: 0.5345 against 0.5248: +0.0097 [+0.0062, +0.0132], by seed +0.0131, +0.0072, +0.0088 -> worse
  SMALL at H − bar (hgb, lgbm) impute_score: 0.5345 against 0.5858: -0.0512 [-0.0554, -0.0470], by seed -0.0478, -0.0551, -0.0508 -> better
  SMALL: loss checkpoint epoch per fold 214 to 539 (median 396)
  SMALL: induced checkpoint epoch per fold 429 to 550 (median 479)
  SMALL: 0.20 h per run (folds' total_seconds)
  BIG: H − K impute_score: 0.5221 against 0.5109: +0.0112 [+0.0071, +0.0153], by seed +0.0078, +0.0121, +0.0138 -> worse
  BIG: H − KC impute_score: 0.5221 against 0.5062: +0.0159 [+0.0119, +0.0200], by seed +0.0126, +0.0169, +0.0184 -> worse
  BIG at H − bar (hgb, lgbm) impute_score: 0.5221 against 0.5858: -0.0637 [-0.0681, -0.0592], by seed -0.0666, -0.0629, -0.0614 -> better
  BIG: loss checkpoint epoch per fold 212 to 434 (median 338)
  BIG: induced checkpoint epoch per fold 358 to 544 (median 473)
  BIG: 0.27 h per run (folds' total_seconds)

letter_probit_40nan (seeds [42, 7, 13], 15 fold pairs; H: loss checkpoint, no calibration, induced cells; the recorded study read KC)
  PRIMARY BIG − SMALL impute_score at H: -4.12% [-4.68%, -3.55%], by seed -4.95%, -4.08%, -3.32% -> better; masked -3.41%
  beside, no call:
  BIG − SMALL impute_score at K: -4.57% [-4.95%, -4.19%], by seed -4.99%, -4.41%, -4.32% -> better
  BIG − SMALL impute_score at KC: -5.30% [-5.64%, -4.96%], by seed -5.65%, -5.14%, -5.11% -> better
  SMALL: H − K impute_score: 0.5434 against 0.5421: +0.0013 [+0.0004, +0.0023], by seed +0.0008, +0.0017, +0.0015 -> worse
  SMALL: H − KC impute_score: 0.5434 against 0.5415: +0.0019 [+0.0010, +0.0027], by seed +0.0013, +0.0021, +0.0022 -> worse
  SMALL at H − bar (lgbm) impute_score: 0.5434 against 0.6028: -0.0593 [-0.0614, -0.0573], by seed -0.0596, -0.0584, -0.0600 -> better
  SMALL: loss checkpoint epoch per fold 462 to 575 (median 521)
  SMALL: induced checkpoint epoch per fold 442 to 563 (median 532)
  SMALL: 0.36 h per run (folds' total_seconds)
  BIG: H − K impute_score: 0.5210 against 0.5173: +0.0037 [+0.0010, +0.0065], by seed +0.0009, +0.0033, +0.0069 -> worse
  BIG: H − KC impute_score: 0.5210 against 0.5128: +0.0082 [+0.0053, +0.0111], by seed +0.0050, +0.0078, +0.0118 -> worse
  BIG at H − bar (lgbm) impute_score: 0.5210 against 0.6028: -0.0817 [-0.0849, -0.0786], by seed -0.0865, -0.0807, -0.0780 -> better
  BIG: loss checkpoint epoch per fold 343 to 567 (median 493)
  BIG: induced checkpoint epoch per fold 474 to 548 (median 506)
  BIG: 0.42 h per run (folds' total_seconds)

letter_probit_60nan (seeds [42, 7, 13], 15 fold pairs; H: loss checkpoint, no calibration, induced cells; the recorded study read KC)
  PRIMARY BIG − SMALL impute_score at H: -1.05% [-1.42%, -0.68%], by seed -0.76%, -1.47%, -0.92% -> better; masked +0.18%
  beside, no call:
  BIG − SMALL impute_score at K: -1.46% [-1.63%, -1.30%], by seed -1.55%, -1.23%, -1.61% -> better
  BIG − SMALL impute_score at KC: -1.79% [-1.97%, -1.61%], by seed -1.88%, -1.56%, -1.92% -> better
  SMALL: H − K impute_score: 0.6929 against 0.6879: +0.0050 [+0.0031, +0.0069], by seed +0.0050, +0.0070, +0.0029 -> worse
  SMALL: H − KC impute_score: 0.6929 against 0.6874: +0.0055 [+0.0035, +0.0075], by seed +0.0055, +0.0077, +0.0033 -> worse
  SMALL at H − bar (lgbm) impute_score: 0.6929 against 0.7205: -0.0276 [-0.0302, -0.0250], by seed -0.0284, -0.0250, -0.0294 -> better
  SMALL: loss checkpoint epoch per fold 221 to 350 (median 303)
  SMALL: induced checkpoint epoch per fold 250 to 393 (median 311)
  SMALL: 0.37 h per run (folds' total_seconds)
  BIG: H − K impute_score: 0.6856 against 0.6779: +0.0078 [+0.0052, +0.0103], by seed +0.0104, +0.0052, +0.0076 -> worse
  BIG: H − KC impute_score: 0.6856 against 0.6751: +0.0105 [+0.0078, +0.0133], by seed +0.0132, +0.0082, +0.0102 -> worse
  BIG at H − bar (lgbm) impute_score: 0.6856 against 0.7205: -0.0349 [-0.0374, -0.0323], by seed -0.0336, -0.0352, -0.0358 -> better
  BIG: loss checkpoint epoch per fold 115 to 354 (median 245)
  BIG: induced checkpoint epoch per fold 216 to 346 (median 282)
  BIG: 0.63 h per run (folds' total_seconds)

PRIMARY (E218 block A, BIG − SMALL at H), MAR (marf): better 4 / no difference 0 / worse 0 (fold-pair t, seed agreement) of 4 -> holds

PRIMARY (E218 block A, BIG − SMALL at H), MNAR (probit): better 4 / no difference 0 / worse 0 (fold-pair t, seed agreement) of 4 -> holds

## Block B (E121's variants, 20nan, ADR 0018 decision 4): BIG − SMALL on impute/induced/impute_score at H, relative to SMALL (fold-pair t, seed agreement, SESOI 0.01)

pendigits_marf_20nan (seeds [42, 7, 13], 15 fold pairs; H: loss checkpoint, no calibration, induced cells; the recorded study read K)
  PRIMARY BIG − SMALL impute_score at H: -4.69% [-5.83%, -3.55%], by seed -5.29%, -4.70%, -4.08% -> better; masked -5.86%
  beside, no call:
  BIG − SMALL impute_score at K: -4.59% [-5.56%, -3.62%], by seed -5.58%, -4.15%, -4.05% -> better
  BIG − SMALL impute_score at KC: -6.95% [-7.79%, -6.11%], by seed -7.65%, -6.76%, -6.44% -> better
  SMALL: H − K impute_score: 0.2952 against 0.2946: +0.0006 [-0.0003, +0.0015], by seed -0.0000, +0.0004, +0.0015 -> equivalent
  SMALL: H − KC impute_score: 0.2952 against 0.2927: +0.0025 [+0.0014, +0.0035], by seed +0.0019, +0.0022, +0.0033 -> worse
  SMALL at H − bar (knn10, knn5) impute_score: 0.2952 against 0.3012: -0.0060 [-0.0099, -0.0021], by seed -0.0039, -0.0040, -0.0100 -> better
  SMALL: loss checkpoint epoch per fold 454 to 582 (median 519)
  SMALL: induced checkpoint epoch per fold 449 to 574 (median 520)
  SMALL: 0.19 h per run (folds' total_seconds)
  BIG: H − K impute_score: 0.2812 against 0.2809: +0.0003 [-0.0014, +0.0019], by seed +0.0009, -0.0014, +0.0013 -> equivalent
  BIG: H − KC impute_score: 0.2812 against 0.2723: +0.0090 [+0.0071, +0.0108], by seed +0.0088, +0.0081, +0.0100 -> worse
  BIG at H − bar (knn10, knn5) impute_score: 0.2812 against 0.3012: -0.0199 [-0.0243, -0.0156], by seed -0.0197, -0.0181, -0.0220 -> better
  BIG: loss checkpoint epoch per fold 452 to 583 (median 524)
  BIG: induced checkpoint epoch per fold 428 to 582 (median 515)
  BIG: 0.24 h per run (folds' total_seconds)

letter_marf_20nan (seeds [42, 7, 13], 15 fold pairs; H: loss checkpoint, no calibration, induced cells; the recorded study read K)
  PRIMARY BIG − SMALL impute_score at H: -5.94% [-6.33%, -5.54%], by seed -5.67%, -5.97%, -6.17% -> better; masked -6.49%
  beside, no call:
  BIG − SMALL impute_score at K: -5.81% [-6.25%, -5.37%], by seed -5.51%, -5.85%, -6.06% -> better
  BIG − SMALL impute_score at KC: -7.61% [-7.99%, -7.23%], by seed -7.42%, -7.83%, -7.58% -> better
  SMALL: H − K impute_score: 0.4027 against 0.4022: +0.0005 [-0.0001, +0.0011], by seed +0.0001, +0.0008, +0.0005 -> equivalent
  SMALL: H − KC impute_score: 0.4027 against 0.3993: +0.0034 [+0.0026, +0.0042], by seed +0.0033, +0.0031, +0.0039 -> worse
  SMALL at H − bar (knn5) impute_score: 0.4027 against 0.3745: +0.0282 [+0.0264, +0.0300], by seed +0.0274, +0.0289, +0.0282 -> worse
  SMALL: loss checkpoint epoch per fold 484 to 586 (median 529)
  SMALL: induced checkpoint epoch per fold 477 to 573 (median 517)
  SMALL: 0.32 h per run (folds' total_seconds)
  BIG: H − K impute_score: 0.3788 against 0.3789: -0.0001 [-0.0005, +0.0004], by seed -0.0005, +0.0003, +0.0000 -> equivalent
  BIG: H − KC impute_score: 0.3788 against 0.3689: +0.0099 [+0.0090, +0.0108], by seed +0.0100, +0.0104, +0.0093 -> worse
  BIG at H − bar (knn5) impute_score: 0.3788 against 0.3745: +0.0043 [+0.0019, +0.0066], by seed +0.0046, +0.0049, +0.0033 -> worse
  BIG: loss checkpoint epoch per fold 490 to 573 (median 551)
  BIG: induced checkpoint epoch per fold 456 to 584 (median 513)
  BIG: 0.39 h per run (folds' total_seconds)

pendigits_probit_20nan (seeds [42, 7, 13], 15 fold pairs; H: loss checkpoint, no calibration, induced cells; the recorded study read K)
  PRIMARY BIG − SMALL impute_score at H: -4.93% [-5.58%, -4.28%], by seed -5.22%, -4.30%, -5.28% -> better; masked -5.68%
  beside, no call:
  BIG − SMALL impute_score at K: -5.00% [-5.61%, -4.39%], by seed -4.97%, -4.70%, -5.33% -> better
  BIG − SMALL impute_score at KC: -7.15% [-7.73%, -6.56%], by seed -7.10%, -6.80%, -7.54% -> better
  SMALL: H − K impute_score: 0.3047 against 0.3039: +0.0008 [+0.0001, +0.0015], by seed +0.0012, +0.0006, +0.0006 -> worse
  SMALL: H − KC impute_score: 0.3047 against 0.3030: +0.0017 [+0.0011, +0.0023], by seed +0.0018, +0.0015, +0.0018 -> worse
  SMALL at H − bar (lgbm) impute_score: 0.3047 against 0.3474: -0.0427 [-0.0451, -0.0403], by seed -0.0416, -0.0438, -0.0428 -> better
  SMALL: loss checkpoint epoch per fold 464 to 586 (median 521)
  SMALL: induced checkpoint epoch per fold 470 to 582 (median 534)
  SMALL: 0.20 h per run (folds' total_seconds)
  BIG: H − K impute_score: 0.2897 against 0.2887: +0.0010 [-0.0002, +0.0021], by seed +0.0003, +0.0018, +0.0008 -> equivalent
  BIG: H − KC impute_score: 0.2897 against 0.2814: +0.0083 [+0.0071, +0.0096], by seed +0.0074, +0.0090, +0.0086 -> worse
  BIG at H − bar (lgbm) impute_score: 0.2897 against 0.3474: -0.0577 [-0.0605, -0.0550], by seed -0.0575, -0.0569, -0.0588 -> better
  BIG: loss checkpoint epoch per fold 460 to 598 (median 515)
  BIG: induced checkpoint epoch per fold 432 to 592 (median 553)
  BIG: 0.27 h per run (folds' total_seconds)

letter_probit_20nan (seeds [42, 7, 13], 15 fold pairs; H: loss checkpoint, no calibration, induced cells; the recorded study read K)
  PRIMARY BIG − SMALL impute_score at H: -6.55% [-7.03%, -6.07%], by seed -6.74%, -6.12%, -6.79% -> better; masked -5.95%
  beside, no call:
  BIG − SMALL impute_score at K: -6.50% [-6.98%, -6.02%], by seed -6.70%, -6.11%, -6.69% -> better
  BIG − SMALL impute_score at KC: -7.69% [-8.14%, -7.25%], by seed -7.94%, -7.32%, -7.82% -> better
  SMALL: H − K impute_score: 0.4395 against 0.4387: +0.0008 [+0.0003, +0.0013], by seed +0.0012, +0.0007, +0.0006 -> worse
  SMALL: H − KC impute_score: 0.4395 against 0.4373: +0.0023 [+0.0015, +0.0030], by seed +0.0028, +0.0019, +0.0021 -> worse
  SMALL at H − bar (knn10) impute_score: 0.4395 against 0.4846: -0.0451 [-0.0480, -0.0422], by seed -0.0438, -0.0474, -0.0439 -> better
  SMALL: loss checkpoint epoch per fold 495 to 585 (median 547)
  SMALL: induced checkpoint epoch per fold 510 to 573 (median 542)
  SMALL: 0.19 h per run (folds' total_seconds)
  BIG: H − K impute_score: 0.4107 against 0.4102: +0.0005 [-0.0001, +0.0011], by seed +0.0009, +0.0006, +0.0001 -> equivalent
  BIG: H − KC impute_score: 0.4107 against 0.4036: +0.0071 [+0.0062, +0.0080], by seed +0.0079, +0.0070, +0.0065 -> worse
  BIG at H − bar (knn10) impute_score: 0.4107 against 0.4846: -0.0739 [-0.0759, -0.0719], by seed -0.0735, -0.0743, -0.0738 -> better
  BIG: loss checkpoint epoch per fold 468 to 562 (median 533)
  BIG: induced checkpoint epoch per fold 462 to 574 (median 526)
  BIG: 0.20 h per run (folds' total_seconds)

PRIMARY (E218 block B, BIG − SMALL at H), MAR (marf): better 2 / no difference 0 / worse 0 (fold-pair t, seed agreement) of 2 -> holds

PRIMARY (E218 block B, BIG − SMALL at H), MNAR (probit): better 2 / no difference 0 / worse 0 (fold-pair t, seed agreement) of 2 -> holds

  (block A, per mechanism: holds if BIG is better on 3 or more of 4 and worse on none; does not hold if better on 1 or fewer, or worse on any; partial otherwise. Block B: holds if better on both and worse on none; does not hold if better on neither, or worse on any; partial otherwise. The blocks are never pooled.)
```

</details>
