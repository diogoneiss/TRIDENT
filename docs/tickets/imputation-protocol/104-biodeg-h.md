# Does the default's standing on `biodeg` against the bar, tuned or not, hold on H, the deployable readout? (E217; pre-registered 2026-12-09 18:43 GMT-3)

This ticket was written and committed before the study's first cell. The smoke runs under its own tag, state
directory and cell directories, with five decode epochs, and its scores are never read.

- **Why:** E195 ([84](84-biodeg-confirmation.md)) read the default on `biodeg`, a confirmation table (ADR 0026),
  better than the bar's best baseline on 4 of 4 levels, and E199 ([88](88-biodeg-tuned-bar.md)) read the same twelve
  runs better than the tuned bar on 4 of 4. Every number of both reads is on K or KC: the epoch is chosen, and from
  40nan the output calibrated, on the validation gaps' truth (ADR 0015, ADR 0027). H, the epoch of the lowest
  validation loss with no calibration (ADR 0024), is the only readout a deployed model can use. E195's runs logged
  nothing on it but the loss checkpoint's epoch.
- **The user's go (2026-12-09):** "quero replicar os experimentos relevantes anteriores em H para ter suas metricas
  comparativas", then "concordo com tudo, va" to the plan
  [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md), whose step 1c this is. It runs under ADR 0024's
  amendment of 2026-12-09.
- **Task:** T86.
- **Code:** no training code changes, flags only. New: `scripts/experiments/biodeg_h_run.py` (E195's twelve cells
  with `--decode_checkpoint loss --decode_calibration none --score_induced_checkpoint --score_calibrated`; `train`
  refuses a cell off gorgona8 and a cell at any thread count but two; the smoke's cell directories carry the suffix
  `_smoke`; `--selftest` asserts the resolved checkpoint and calibration, and that today's resolved configuration is
  E195's recorded one but for the readout) and `scripts/experiments/biodeg_h_report.py` (`--checks`, `--gate`,
  `--selftest` on fabricated runs, the read). Both pass mypy strict. `wide_table_run.py`, `wide_table_report.py` and
  `biodeg_tuned_report.py` are untouched, so E195's and E199's reads still reprint.

## What the two original studies are (established 2026-12-09, from the tickets, the files and the store)

| | E195 (ticket 84, T73) | E199 (ticket 88, T77) |
|---|---|---|
| Pre-registered, read | 2026-11-30 22:29 GMT-3, read 2026-12-01 00:38 GMT-3 | 2026-12-01 13:00 GMT-3, read 2026-12-01 14:28 GMT-3 |
| Runs | 12 trainings: `biodeg_20nan`, `_40nan`, `_60nan`, `_80nan` by seeds 1123, 5813, 2917, five folds, arm `K` (the default, no flag) | E195's twelve, no training |
| Machine | gorgona8 (`host = gorgona8` on 12 of 12 parents), four queues, 22:29 to 00:30 GMT-3; torch 2.11.0+cu128; commits 1d05f6c (4 runs) and c44db31 (8), equal in `src/` | gorgona8's CPU, four lanes, 13:04 to 14:00 GMT-3 |
| Files | `/scratch2/diogoneiss/trident-2026-11-30-biodeg-confirmation/results/<variant>_s<seed>_K/<variant>/<stamp>/`; store tag `experiment = biodeg-confirmation-2026-11-30` | twelve files `<that state>/tuned_bar/csv/<variant>_s<seed>.csv` by `baseline_budget_run.py` |
| Readout | the run's headline on the induced cells: K at 20nan, KC from 40nan | the same |
| Rule | per variant, decoder minus the bar's best by run, 15 fold pairs, `report_common.verdict`, margin 1% of the opponent's mean; supported with "better" on all four, refuted on none, mixed otherwise | per variant, a win is "better" against both the bar and the tuned bar, a loss is "worse" against either, neither otherwise; supported with a win on all four, refuted with a win on none, mixed otherwise |
| Recorded outcome | supported, better 4 of 4: −0.0480, −0.0771, −0.1025, −0.0506 at 20 to 80nan | supported, win 4 of 4: against the tuned bar −0.0438, −0.0764, −0.0858, −0.0206 |

## What this study is and is not (disclosures)

- **It is a second readout of E195's trainings, not a replication, if the gate below passes.** Same variants, seeds
  and machine as E195. `DECODE_PATIENCE` is 0 in all twelve of E195's `hyperparameters.json`, so the decode stage
  trains all 450 epochs whatever the checkpoint, and each cell is expected to retrain E195's trajectory and score it
  at another epoch. No model was saved, so the trajectory has to be trained again. The 15 fold pairs per variant are
  E195's. The study adds no independent evidence on the default's standing on `biodeg`. It says what that standing
  is at the deployable epoch.
- **Reproduction is expected, not shown.** E195's cells ran on 2026-11-30 on gorgona8 with torch 2.11.0, after
  2026-10-28, the side expected to reproduce on the same machine. What was shown today (E215's smoke gate, ticket
  [102](102-wide-huber-h.md)) is on medusa1, for five decode epochs, between two runs both made after commit
  43c1a31. Three commits touched `src/` after E195's runs: 1d36a3b and c9a47c9 (classification only) and 43c1a31
  (the Huber flag, default 0.0, bit-identical on the CPU by both integration fixtures). E215's gate on its first two gorgona8 cells (ticket 102, 18:30 GMT-3) already
  showed a gorgona8 rerun equal to a recorded run (E212's, made at 43c1a31 itself): epochs, K, KC and baselines. **This
  study's gate is the first on gorgona8 across 43c1a31**, from runs made before it.
- **Threads.** Two per cell, four queues (`QUEUE_THREADS=2`), fixed here; `train` refuses any other count. E195's
  count is recorded nowhere (not in ticket 84, its `progress.log`, its cell logs or the experimentation log). Two is
  `c15_queue.sh`'s default, unchanged since E191, and the value E195 most likely ran with. Whether the thread count
  can move a fold's last digits was not tested; if the gate fails on last digits only, that is one candidate cause.
- **What moves besides the readout.**
  - At 20nan only the epoch moves: E195's headline there is K with no calibration, and H is the loss checkpoint
    with no calibration.
  - From 40nan two things move at once: the epoch, and the calibration on the validation gaps' truth that E195's
    headline (KC) carries and H does not. Beside, H − K isolates the epoch and H − KC is both.
  - The configuration: `--selftest` passed on 2026-12-09 18:30 GMT-3: for all twelve cells today's resolved
    configuration equals E195's recorded `hyperparameters.json` on its 33 keys but `DECODE_CHECKPOINT` and
    `DECODE_CALIBRATION`, with one key new since (`DECODE_HUBER_DELTA` 0.0). `uv.lock` and `pyproject.toml` are
    unchanged since 1d05f6c.
  - Nothing else: the variant files, the seeds, the folds, the mask, the machine, the baselines (read from the
    cache) and the tuned-bar files (E199's, reused) are E195's.
- **Every number of the original studies is seen.** E195's printout (ticket 84): the decoder's headline means
  0.5935, 0.6695, 0.7561, 0.9494; the bar's 0.6416, 0.7466, 0.8586, 1.0000; decoder minus bar −0.0480, −0.0771,
  −0.1025, −0.0506, with intervals and seed means; against missForest better at 20 and 40nan, no difference at
  60nan, worse at 80nan (+0.0230); every scored imputer's means. E199's printout (ticket 88): the tuned bar's means
  0.6373, 0.7459, 0.8420, 0.9700; decoder minus tuned bar −0.0438, −0.0764, −0.0858, −0.0206.
- **So both opponents are fully known on these folds, and each call turns on H's 60 fold scores alone.** At 80nan
  the bar is the mean fill alone, 1.0000 on every seed (ticket 84), and the tuned bar is 0.9700. No score at the loss
  checkpoint on these seeds was printed, queried or opened: by a scripted search of every committed Markdown file,
  the seeds 1123, 5813 and 2917 appear only in tickets 84 and 88, the log's E195 and E199 entries and
  `docs/TASKS.md` (and as digits inside unrelated numbers in tickets 85 and 89), and neither ticket 84 nor 88 holds an
  H.
- **Seen at design, epochs only:** E195's fold files hold `decode/loss_checkpoint_epoch` and
  `decode/induced_checkpoint_epoch`. On 60 of 60 folds the two differ, so H is another epoch than K on every fold.
  The epochs' values were not printed. **Not seen:** E195's uncalibrated K at 40 to 80nan (in its fold files, never
  printed by any read; it appears here as "K beside").
- **H on `biodeg` on other seeds is seen in 22 committed tickets and one log line.** Found by a script over every
  committed `.md` under `docs/tickets` and `docs/EXPERIMENTATION_LOG.md` at HEAD (ef56fc5): lines naming
  `biodeg_20nan`, `_40nan`, `_60nan` or `_80nan` with a four-digit number and an `H` in the line or its table header.
  It matched 28 tickets and the log. Six tickets hold no H score on an MCAR `biodeg` variant (30, 32, 42 and 45 print
  interval widths and rank measures; 20 and 23 are off-MCAR), and of the log's four lines one holds one (L1255;
  L2316 and L2407 are off-MCAR, L4606 is a hybrid's line). The
  search is line-based, so a value wrapped onto a line without the variant's name is missed. All are on other seeds
  and other runs; none is pooled with or differenced against this study.

  | level | H means printed (seeds; study; ticket) | range | other H lines |
  |---|---|---|---|
  | 20nan | 0.5991 (101/202/303; [token-shape 04](../imputation-token-shape/04-checkpoint-and-calibration.md), E76 [29](29-remask-development.md)); 0.5954 (42/7/13; [token-shape 05](../imputation-token-shape/05-checkpoint-replication.md)); 0.5930 (4545/5656/6767; E95 [36](36-hybrid-20nan.md), again in 60, 61, 63); 0.5906 (101/202/303; E174 [67](67-hybrid-thesis-seeds.md)); 0.5862 (42/7/13; E169 [64](64-crossfit-generality.md)) | 0.5862 to 0.5991 | H − bar −0.0518 "better" (1001/2002/3003; E51 [08](08-default-refresh.md)); MCAR H − TabPFN −0.0210 none (E58 [13](13-tabpfn-seed-sets.md)); H − ReMasker −0.2657 (E160 [58](58-remasker-off-mcar.md)) |
  | 40nan | 0.6832 (4545/5656/6767; E90 [34](34-hybrid-confirmation.md), again in 60, 61, 63); 0.6770 (42/7/13; E169 64); 0.6670 (101/202/303; E174 67); 0.6652 (707/808/909; E75 [28](28-remask-ensemble.md)) | 0.6652 to 0.6832 | H − bar −0.0761 "better" (707/808/909; E44 [04](04-confirmation.md)); H − TabPFN −0.0416 better (707/808/909; E57 [12](12-default-output-vs-tabpfn.md)) |
  | 60nan | 0.7795 (101/202/303; token-shape 04, E76 29); 0.7722 (111/222/333; E43 [03](03-deployable-checkpoint.md)); 0.7684 (42/7/13; token-shape 05) | 0.7684 to 0.7795 | H − bar −0.0742 "better" (404/505/606; E47 [imputation-calibration 02](../imputation-calibration/02-deployable-calibration.md)); H − TabPFN −0.0049 none (101/202/303; E57 12); MCAR H − strong +0.0059 none, H − TabPFN −0.0189 better (E58 13); H − ReMasker −0.1423 (E160 58); K − H on E35's list (log L1255) |
  | 80nan | 0.9886 (101/202/303; E174 67); 0.9855 (4545/5656/6767; E90 34, again in 59, 60, 61, 63); 0.9825 (707/808/909; E75 28); 0.9777 (1212/2323/3434; E82 [31](31-deployable-hybrid.md), E89 [33](33-hybrid-selection-rules.md), again in 59); 0.9775 (42/7/13; E167 [62](62-hybrid-fresh-seeds.md)) | 0.9775 to 0.9886 | H − bar −0.0175 "better" (707/808/909; E44 04); H − TabPFN +0.0638 worse (707/808/909; E57 12) |

- **At 80nan a win under E199's rule is very unlikely before any cell.** On committed numbers from other seeds, H
  at 80nan sits above E199's tuned bar on these folds (0.9700) in every study that printed it (0.9775 to 0.9886,
  five seed sets), so a win at 80nan would contradict all of them. That comparison is indirect: those means are on
  other folds. The direct line is E44's own folds (707/808/909): H 0.9825 (ticket 28; ticket 04's H − bar −0.0175
  against a bar of 1.0000 gives the same) against E44's tuned bar 0.9687 (ticket 04), H above it by 0.0138, more
  than the 1% margin. Under E195's rule, 80nan rests on the mean fill alone, with committed H 0.011 to 0.022 below
  it on other seeds; the 1% margin (0.0100) decides "equivalent" only where "better" fails, and E44's line there was
  "better".
- **The tuned bar is tuned with an oracle, H is not.** `baseline_budget_run.py`'s `tuned_bar` takes each family's
  setting chosen on the validation rows' own gaps against the complete table (ADR 0022), the signal K uses. E199's
  rule keeps it, so here it is the harder opponent for a deployable readout. Beside, with no call: H against the
  same weak tier tuned on the fixed validation mask (`<family>_tuned_masked` in E199's files), whose settings a
  deployed model could tune; its best member is still picked by the test folds' mean, as the bar's is.
- **A confirmation table** (ADR 0026): nothing is tuned or chosen on `biodeg` here, and no setting follows from this
  read. It is a table the defaults have seen: a second readout of a confirmation on fresh seeds, not a new table.
- **MCAR only, one seed set, no TabPFN.** GBDT baselines are members of the bar as in every run; the study makes no
  statement about them by name.
- **Never pooled with E195, E199 or E44, and never differenced against them.** Against E195 the only comparison is
  the gate, which prints equalities. H − K and H − KC are read inside each run.
- **Two calls, never merged, and nested:** E195's rule at H and E199's rule at H. A win needs "better" against the
  bar, so a variant that is not "better" under E195's rule cannot be a win under E199's. This much is forced before
  any cell: E199's call can equal E195's or be lower, never higher, and "refuted" under E195's rule forces
  "refuted" under E199's.
- **The rules are E195's and E199's**, kept word for word but for the readout. Applying them at H is mine, written
  before the first cell.
- **Expectation, written before the first cell (from the committed numbers above only):** E195's rule: supported
  about 85, mixed about 15. Every committed H − bar line on other seeds is "better" (E51 at 20nan, E44 at 40nan, E47
  at 60nan, E44 at 80nan), and H's other-seed means sit 0.04 to 0.09 below this study's bar at 20 to 60nan; 80nan,
  against the mean fill alone, is the level that could fall short. E199's rule: mixed about 95, supported under 3,
  refuted under 3. At 80nan I expect a loss or neither, by the line above. At 20 to 60nan H's other-seed means sit
  0.04 to 0.08 below the tuned bar's 0.6373, 0.7459 and 0.8420, so I expect three wins.

## Design and rule (fixed before the first cell)

- **Arm:** `default`, E195's arm `K` renamed because K is a readout here: the imputation defaults of the checkout
  with the recipe `--decode_checkpoint loss --decode_calibration none --score_induced_checkpoint
  --score_calibrated` and no other flag. `biodeg` has no promoted file. MLflow tag
  `experiment = biodeg-h-2026-12-09`, `arm = default`.
- **Variants, seeds, cells:** E195's. `biodeg_20nan`, `_40nan`, `_60nan`, `_80nan` by seeds 1123, 5813, 2917, five
  folds: 12 runs. Splits as E195: `StratifiedKFold` with 5 folds by the run's seed.
- **`DECODE_PATIENCE`:** 0 on every variant (E195's recorded files and today's resolved configuration). The run
  trains 450 decode epochs whatever the checkpoint, so its K and KC beside are expected to be E195's K and KC.
- **Machines by seed:** all three seeds on gorgona8, none on medusa1. ADR 0035 allows a split by seed; it is not
  used, because on medusa1 a cell would be another trajectory (not a second readout, no gate), its baselines would
  miss the cache (the key holds the machine) and E199's tuned-bar files were computed on gorgona8. `train` refuses
  a cell on another machine.
- **Threads:** `QUEUE_THREADS=2`, four queues, eight threads in all. `train` refuses a cell whose
  `OMP_NUM_THREADS` is not 2.
- **Baselines:** read from the cache E195's cells wrote on gorgona8 on 2026-11-30 (after 2026-11-17, same
  machine). Expected to hit: none of the five modules in the key changed since 1d05f6c, the lock file is unchanged,
  and the cache's oldest entry is of 2026-10-06, so no prune removed E195's. Not verified by key. A miss costs time
  only (the fits E195 paid), not a number. No `src/` change is pulled on gorgona8 until the study ends.
- **Tuned bar:** E199's twelve files, reused as they are. They depend on the folds and the mask, not on the
  checkpoint. The report asserts each file is on its run's folds by the mean fill's scores (within 1e-6), as
  `new_tables_report.tuned_bar` does.
- **Readout:** the induced cells; the run's headline `impute/induced/impute_score`, which is H: loss checkpoint,
  uncalibrated at every level.
- **Primary 1, E195's rule at H.** Per variant, the decoder's `impute_score` minus the bar's best baseline's
  (`report_common.opponent(frame, "bar")`: the best of mean/mode, kNN-5, kNN-10, HGB and LightGBM, chosen once per
  run on its cross-validation mean), paired per (seed, fold), 15 replicates, by `report_common.verdict`: **better** (or
  **worse**) when the plain 95% t interval lies below (above) zero and every seed's mean agrees in sign;
  **equivalent** when neither holds and the interval lies within 1% of the opponent's mean; otherwise no difference.
  **Study-level call:** **supported** with "better" on all four variants, **refuted** with "better" on none,
  **mixed** otherwise.
- **Primary 2, E199's rule at H.** Per variant (E44's, as in E197): each difference (decoder minus opponent, 15
  fold pairs) by `report_common.verdict` with a margin of 1% of the opponent's mean. **Win:** "better" against
  both the bar and the tuned bar. **Loss:** "worse" against either. **Neither** otherwise. **Study-level call,
  ticket 84's counts over the four levels:** **supported** with a win on all four, **refuted** with a win on none,
  **mixed** otherwise. E199's sentence "the calls against the untuned bar are E195's, already better on all four"
  does not carry over: at H the call against the untuned bar is open too.
- **In both rules the decoder is the run's headline, here H.** That is the one change to either rule.
- **What each call would mean, written now.**
  - E195's rule. Supported: on `biodeg`, on these seeds, the default is ahead of the bar at the readout a deployed
    model uses; E195's reading did not need the oracle epoch or the oracle calibration. Refuted: at H the default
    is better than the bar on no level, so E195's standing needed the oracle. Mixed: it holds on some levels; the
    Outcome names them and gives no reading for the table.
  - E199's rule. Supported: at H the default is also ahead of a bar tuned with the oracle signal, on every level.
    Refuted: on no level. Mixed: on some; the Outcome names them.
  - Whatever the calls: E195's and E199's outcomes stand as recorded, as oracle-readout results. No default change
    and no ADR follows. The thesis sentence on `biodeg` is the user's.
- **Beside, no study-level call.** The report prints these lines with a difference, an interval and the seeds'
  means, and no label:
  - H against the weak tier tuned on the validation mask;
  - H − K and H − KC on the same trajectory (what deployability costs here); at 20nan KC is not the default's
    output (ADR 0027 calibrates from 30% missing up) and is printed for completeness;
  - E195's own readout (K at 20nan, KC from 40nan) from this study's runs against the bar and the tuned bar, which
    the gate expects to equal E195's and E199's printed lines;
  - the loss and induced checkpoint epochs; the hours per run.

  Also beside, printed by `new_tables_report.block`, which this study does not edit: H against the strong tier the
  runs log (missForest on every level in E195) and every scored imputer's means. That strong-tier line carries the
  per-variant label `new_tables_report` gives it; it enters no call.
- **Gate (no score; run after the study ends, before the read):** `biodeg_h_report.py --gate`. For every finished
  cell against E195's run of the same variant and seed, whether these are equal per fold, printed as counts of
  cells, exactly and within 1e-9: the loss checkpoint's epoch; the induced checkpoint's epoch; K beside (E195's
  headline at 20nan, its `uncalibrated` family from 40nan); K beside on the masked cells; KC beside against E195's
  headline (the nine cells from 40nan); every baseline column.
  - **If the gate passes,** the cells are a second readout of E195's trainings, K and KC beside are E195's, and the
    note says so.
  - **If an epoch or K beside differs on any cell,** the trajectory is not E195's. The study stands on its own runs
    (H, K and KC come from one trajectory inside each run) and is then a rerun of E195's cells, not a second
    readout of them. The note lists what differed. K and KC beside are then this study's own, and the two "gate
    expects" lines need not match tickets 84 and 88. The plan's assumption that a same-machine rerun reproduces a
    recorded run from before 43c1a31 is dropped for its later steps.
  - **If only KC beside differs,** the trajectory is E195's and the study is still a second readout. What differs
    is the calibration scored beside (`--score_calibrated`) from the calibration ADR 0027 puts in a default run's
    headline, a comparison ticket 102 still lists as untested. KC beside is then this study's own and the note
    says so. If E215's gorgona8 40nan cells were gated by then, the note cites that line.
  - **If only the baseline columns differ,** the cache missed or changed; the tuned-bar check still decides whether
    the folds are E195's.
  - The gate changes neither the rules nor the read.
- **Report:** `biodeg_h_report.py`, committed with this ticket. `--checks` prints no score and exits 0 only when the
  read cannot fail on a missing piece: one finished run per cell, five folds, `DECODE_CHECKPOINT = loss` with
  `DECODE_CALIBRATION = none` in every `hyperparameters.json` and every other value E195's; every column the read
  uses present with no null (the headline, K and KC beside on the induced cells, K beside on the masked cells, both
  epochs, `total_seconds`, `finetune_seconds`); `report_common.opponent` for the bar and the strong tier on every
  frame; E199's file read on each run's folds, its `tuned_bar` and masked members finite. It prints
  `finetune_seconds` per cell, a time, not a score. Its `--selftest` passed on 2026-12-09 18:30 GMT-3: the checks,
  the gate and the read on fabricated runs; under `BIODEG_H_SMOKE=1`, the checks and the gate on two fabricated
  cells and the read refused. The current `--checks` (the no-null assert, the finite tuned members, the
  `finetune_seconds` line) has run on fabricated frames only; on 2026-12-09 18:36 GMT-3 a count over E195's twelve
  fold files found no null in the headline, the `uncalibrated` family (from 40nan), the masked cells, both epochs,
  `total_seconds` or `finetune_seconds`, counts only. At design, an earlier `--checks` and `--gate` ran on relabelled
  copies of E195's frames, counts only: the checks passed, and the gate printed every line equal on 12 of 12 (KC on 9 of 9) but the
  baselines, exactly equal on 11 of 12 and within 1e-9 on 12 of 12. The one cell is `biodeg_40nan` seed 1123, one
  column, off by 4.4e-16: the copy was written and parsed a second time, and pandas' default parser does not
  round-trip every float. In the real gate each file is parsed once. The read was never run on a real run.
- **Before the read, in the store:** 12 parents `FINISHED` under `biodeg-h-2026-12-09`, none `RUNNING`, any
  `FAILED` listed and explained, mirrors, `host = gorgona8`, tags `decode_checkpoint = loss`,
  `decode_calibration = none`, `baseline_cache = on`. Cell logs are not printed (a training log carries fold
  scores): count `CELL_DONE` lines. Read once.

## Smoke (before the launch)

- gorgona8, two queues, one cell each: `biodeg_20nan` and `biodeg_40nan` on seed 1123, `BIODEG_H_SMOKE=1`, five
  decode epochs, tag `biodeg-h-smoke-2026-12-09`, state `/scratch2/diogoneiss/e217-smoke`, cell directories
  `<variant>_s1123_default_smoke`, so a smoke cell can never be taken for a study cell. **The smoke uses a study
  seed**, because only there do the cache, E199's file and E195's run exist to check against; its scores are never
  read and `biodeg_h_report.py` refuses to read them.
- **The chain's gate:** `BIODEG_H_SMOKE=1 ... biodeg_h_report.py --checks` on the smoke's state must exit 0 (both
  cells finished with five folds, the columns the read uses with no null, E199's file on the run's folds, E195's
  configuration but for the readout and `EPOCHS_DECODE`, which must be 5). `c15_queue.sh` exits 0 even when a cell
  fails, so only `--checks`' exit code gates the launch. Nobody reads a score at night.
- **Read in the morning, no score:** two parents `FINISHED` with mirrors; the cache signal is `finetune_seconds`
  per fold, which `--checks` prints (a few seconds a fold on a hit at five decode epochs, as ticket 102's 12 to
  13 s); the count of files in `results/baseline_cache` is a second signal only while nothing else trains, because
  E215's and E216's processes write there too. `--gate` on the smoke: the baseline columns equal on 2 of 2. At five
  decode epochs the gate's epoch, K and KC lines are expected to differ and say nothing.
- If the smoke shows the cache missing, the study still runs (cost as E195's) and the note says so.

## Machines and cost

- **gorgona8 only, after E215's two gorgona8 queues end, about 21:15 GMT-3 on 2026-12-09:** E215's cells peak at
  22,099 MiB of the card's 24,564, so nothing shares the card with them. E216's tuned-bar CPU lanes on gorgona8
  (ticket [103](103-new-tables-h.md)) run until about 21:00 GMT-3. medusa1: no cell, 0 h. The chain script starts the
  smoke, runs the checks, then starts the four queues; nobody reads a score at night. Other studies the chain puts
  on gorgona8's card that night set the actual start, which the launch note records.
- **Recorded wall times this rests on (E195, `progress.log` and the fold files, no score):** 12 cells on four queues
  from 22:29:51 to 00:30:28 GMT-3, 2 h 01 min, a cell taking 0.55 to 0.86 h, with the baselines fitted (first run of
  these folds) and up to 14 trainings sharing the card. The folds' `total_seconds` sum to 5.99 h over the 12 cells
  (cell means 276 to 517 s a fold; single folds 130 to 1,218 s; pre-training 16 to 67 s a fold), which over four
  queues is 1.50 h; the other 0.17 h a cell ((4 × 2.01 − 5.99) / 12) is outside the folds.
- **Projection:** four queues, three cells each, **1.5 to 2 h** on gorgona8, plus about 15 minutes of smoke (an
  estimate from E195's pre-training seconds, not measured). Started right after E215 (smoke and checks done by about
  21:35), it ends around 23:05 to 23:35 GMT-3. The recipe adds two scorings at the end of each fold; the cached baselines remove their fits. I put no
  number on that saving: `finetune_seconds` mixes the decode epochs with the baselines. If the cache misses, the
  cost is E195's, about 2 h. The memory of one cell was not measured; E195 ran four at once beside other trainings
  on this card.
- **The stop:** every queue stops at 10:00 GMT-3 on 2026-12-10, by a STOP file in the state directory that
  `c15_queue.sh` checks between cells; a cell already running then finishes. A study cut there stays partial: the
  read refuses it, no call is written, and it resumes later by removing the STOP file and relaunching the same
  queues (finished cells are skipped).
- **Launch (from the checkout root; `BIODEG_H_SMOKE` unset for the study, because any value, "0" included, means
  the smoke):**
  `env -u BIODEG_H_SMOKE QUEUE_STATE=/scratch2/diogoneiss/trident-2026-12-09-biodeg-h QUEUE_RUNNER=scripts/experiments/biodeg_h_run.py QUEUE_THREADS=2 CUDA_VISIBLE_DEVICES=0 setsid nohup bash scripts/experiments/c15_queue.sh <q> 4 > /dev/null 2>&1 &`
  for q in 1 to 4. `--todo <q> 4` deals the cells as E195's queues did (queue 1: `biodeg_20nan` 1123,
  `biodeg_40nan` 5813, `biodeg_60nan` 2917; queue 2: `biodeg_20nan` 5813, `biodeg_40nan` 2917, `biodeg_80nan` 1123;
  queue 3: `biodeg_20nan` 2917, `biodeg_60nan` 1123, `biodeg_80nan` 5813; queue 4: `biodeg_40nan` 1123,
  `biodeg_60nan` 5813, `biodeg_80nan` 2917). gorgona8 leads the store (`sync/role.json`), so `MLFLOW_TRACKING_URI`
  stays unset and the runs log to `sqlite:///mlflow.db`.

## Notes
- **2026-12-09 18:48 GMT-3, before the launch (no score).** Started by `scripts/experiments/h_overnight_chain.sh`, one per machine, on
  the user's go for the night (2026-12-09): "pode ja agendar coisas pra toda a madrugada? deixar rodando ate 10h de
  amanha". The chain waits for E215's queues on each machine, runs the smoke, requires `--checks` exit 0 on it, then
  starts the queues; it writes STOP files at 10:00 GMT-3 on 2026-12-10. Its bare `wait` was checked on a stub not to
  wait for the 10:00 timer.
- **2026-12-09 18:51 GMT-3, chains launched (no score).** At e0f303d on both machines (medusa1 pulled it; `git diff --stat f028729
  HEAD` empty there for `src/`, `train.py`, `main.py`, `opt.py`, `c15_queue.sh` and `wide_huber_run.py`, so E215's
  running cells are untouched). medusa1: `MLFLOW_TRACKING_URI` the leader's tunnel; E218's `--selftest` passed for the
  study and the smoke; `--todo` lists 14, 14, 12 and 12 cells in its four queues; the twelve MAR and MNAR variant files
  equal gorgona8's by md5. Chains started 18:50:55 (gorgona8) and 18:50:57 GMT-3 (medusa1), each waiting for E215's
  queues on its machine; each 10:00 timer process is running.
- **2026-12-09 21:33 GMT-3, smoke passed, queues launched (no score).** E215's two gorgona8 queues completed at 21:26 and
  21:27 (4 cells done, 0 failed). The chain ran the smoke (seed 1123, `biodeg_20nan` and `biodeg_40nan`, state
  `/scratch2/diogoneiss/e217-smoke`) from 21:27:55; `biodeg_h_report.py --checks` on it exited 0 at 21:32:42 with
  stderr empty: "checks passed: 2 cells, one finished run each, five folds, loss checkpoint and no calibration in every
  run, every other recorded hyperparameter E195's (DECODE_PATIENCE 0), a bar and a strong tier in every run, every
  column the read uses with no null, E199's tuned-bar file on each run's folds". The four queues started at 21:32:42
  (first cells `biodeg_20nan` s1123, s5813, s2917 and `biodeg_40nan` s1123). The smoke's scores are never read.
- **2026-12-09 22:10 GMT-3, all 12 cells done, checks and gate (no score).** The four queues ended at 22:06:02, 12 cells
  done, 0 failed (33 minutes, against the 2 h projected). `--checks` exit 0, stderr empty: "checks passed: 12 cells,
  one finished run each, five folds, loss checkpoint and no calibration in every run, every other recorded
  hyperparameter E195's (DECODE_PATIENCE 0), a bar and a strong tier in every run, every column the read uses with no
  null, E199's tuned-bar file on each run's folds". `--gate` against `/scratch2/diogoneiss/trident-2026-11-30-biodeg-confirmation`,
  exit 0, stderr empty: 12 finished cells of 12; loss epoch, induced epoch, K beside, K beside on masked cells and
  baselines equal on 12 of 12 (exactly and within 1e-9); KC beside (40nan and above) equal on 9 of 9. So the H read is
  a second readout of E195's trainings. The read waits for the morning, after the advisor.

## Outcome (read once 2026-12-10 16:42 GMT-3; written 2026-12-10 16:44 GMT-3): E195's rule supported, E199's rule mixed

Read once at 16:42:08 GMT-3 at 3fed83b, `QUEUE_STATE=/scratch2/diogoneiss/trident-2026-12-09-biodeg-h`,
`BIODEG_H_SMOKE` unset; `git diff --stat e0f303d 3fed83b` empty on `biodeg_h_report.py`, `biodeg_h_run.py` and
`report_common.py`, working tree clean on them. Before it: `--checks` exit 0, stderr empty ("checks passed: 12 cells
… E199's tuned-bar file on each run's folds"); 12 `CELL_DONE` lines; in the store, 12 parents `FINISHED` and active,
host `gorgona8`, `loss`/`none`, `baseline_cache = on`, none `RUNNING`, 12 mirrors. The read came after E220's
pre-registration and ticket 106's freeze line (f969a56, 14:24:47), as ticket 106 requires. Exit 0, stderr empty,
89 lines, `/scratch2/diogoneiss/trident-2026-12-09-biodeg-h/read.out`, copied unedited below.

**Two calls, never merged:**

| Level | H − bar | H − tuned bar | Per variant |
|---|---|---|---|
| 20nan | −0.0379 [−0.0600, −0.0159], better | −0.0337 [−0.0551, −0.0123], better | win |
| 40nan | −0.0538 [−0.0745, −0.0331], better | −0.0532 [−0.0742, −0.0321], better | win |
| 60nan | −0.0914 [−0.1044, −0.0784], better | −0.0747 [−0.0864, −0.0631], better | win |
| 80nan | −0.0179 [−0.0277, −0.0081], better | +0.0121 [+0.0029, +0.0214], worse | loss |

- **E195's rule at H: supported** (better 4 of 4). As written before the first cell: on `biodeg`, on these seeds,
  the default is ahead of the bar at the readout a deployed model uses; E195's reading did not need the oracle
  epoch or the oracle calibration.
- **E199's rule at H: mixed** (win 3, loss 1). As written: it holds on some levels, 20, 40 and 60nan; at 80nan it
  does not. No reading for the table.
- **A second readout, not a replication.** The gate found every cell's epochs and K equal to E195's runs (12 of 12);
  by script from this printout, the four "gate expects" lines equal the recorded outcomes in this ticket's table
  (E195: −0.0480, −0.0771, −0.1025, −0.0506; E199: −0.0438, −0.0764, −0.0858, −0.0206). E199's own call, at the
  oracle readout, was supported (win 4 of 4); at H its rule gives mixed. The two outcomes stand as recorded, each at
  its readout; nothing here is a difference between them.
- **At 80nan, beside and with no cause given:** the bar's best there is the mean fill (1.0000), so "better than the
  bar" means 1.8% under filling the mean. The loss is against the bar tuned with the oracle signal (ADR 0022);
  against the weak tier tuned on the validation mask the interval includes zero (+0.0041 [−0.0084, +0.0166]). On the
  same runs KC is under the tuned bar and H is over it.
- **H − K and H − KC carry no label in this printout:** by interval, H − K includes zero at 20, 40 and 80nan and is
  above zero at 60nan (+0.0061 [+0.0011, +0.0110]); H − KC is above zero from 40nan (+0.0233, +0.0111, +0.0327), and
  at 20nan, where KC is not the default's output, includes zero. None of this is set beside E220's band (E219's read).
- **The expectation held:** E195's rule supported (about 85); E199's rule mixed (about 95), with three wins at 20 to
  60nan and a loss at 80nan, as written ("At 80nan I expect a loss or neither … I expect three wins").
- No ADR or default change. The thesis sentence on `biodeg` is the user's.

<details><summary>Printout (unedited)</summary>

```
  biodeg_20nan s1123: finetune_seconds per fold 56 to 58
  biodeg_20nan s5813: finetune_seconds per fold 56 to 58
  biodeg_20nan s2917: finetune_seconds per fold 56 to 58
  biodeg_40nan s1123: finetune_seconds per fold 54 to 58
  biodeg_40nan s5813: finetune_seconds per fold 55 to 58
  biodeg_40nan s2917: finetune_seconds per fold 55 to 57
  biodeg_60nan s1123: finetune_seconds per fold 54 to 58
  biodeg_60nan s5813: finetune_seconds per fold 55 to 56
  biodeg_60nan s2917: finetune_seconds per fold 56 to 62
  biodeg_80nan s1123: finetune_seconds per fold 56 to 58
  biodeg_80nan s5813: finetune_seconds per fold 56 to 58
  biodeg_80nan s2917: finetune_seconds per fold 57 to 58
checks passed: 12 cells, one finished run each, five folds, loss checkpoint and no calibration in every run, every other recorded hyperparameter E195's (DECODE_PATIENCE 0), a bar and a strong tier in every run, every column the read uses with no null, E199's tuned-bar file on each run's folds

H (loss checkpoint, no calibration) is the decoder of this block: biodeg_20nan: decoder 0.6036 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.6416): -0.0379 [-0.0600, -0.0159], by seed -0.0351, -0.0235, -0.0552 -> better
  decoder - tuned bar (0.6373): -0.0337 [-0.0551, -0.0123], by seed -0.0321, -0.0133, -0.0557 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6257): -0.0221 [-0.0450, +0.0008], by seed -0.0190, -0.0155, -0.0318 -> none
  mean impute_score: decoder 0.6036, missforest 0.6257, hgb 0.6418, lgbm 0.6425, ice 0.6486, condexp 0.6975, knn5 0.7200, knn10 0.7429, softimpute 0.7594, mean_mode 1.0000
  mean rmse_num_z: decoder 0.8951, missforest 0.9206, ice 0.9369, hgb 0.9407, lgbm 0.9414, condexp 0.9934, knn5 1.0278, knn10 1.0517, softimpute 1.0604, mean_mode 1.3289
  mean mae_num_z: missforest 0.2433, decoder 0.2557, lgbm 0.2770, hgb 0.2775, ice 0.3042, knn5 0.3079, knn10 0.3351, condexp 0.3432, softimpute 0.3717, mean_mode 0.6316
  -> win
  beside, no study-level call (the strong tier's label above is new_tables_report's and enters no call):
    H − the bar tuned on the validation mask: 0.6036 against 0.6367, -0.0331 [-0.0537, -0.0125], by seed -0.0267, -0.0240, -0.0485
    H − K, same trajectory: 0.6036 against 0.5935, +0.0101 [-0.0158, +0.0360], by seed +0.0230, +0.0044, +0.0029
    H − KC, same trajectory: 0.6036 against 0.5918, +0.0119 [-0.0144, +0.0382], by seed +0.0241, +0.0052, +0.0063
    K − bar (the gate expects E195's line): 0.5935 against 0.6416, -0.0480 [-0.0687, -0.0274], by seed -0.0580, -0.0279, -0.0582
    K − tuned bar (the gate expects E199's line): 0.5935 against 0.6373, -0.0438 [-0.0658, -0.0218], by seed -0.0551, -0.0177, -0.0587
    loss checkpoint epoch per fold 57 to 368 (median 243)
    induced checkpoint epoch per fold 134 to 384 (median 281)
    hours per run (folds' total_seconds): 0.12, 0.12, 0.12

H (loss checkpoint, no calibration) is the decoder of this block: biodeg_40nan: decoder 0.6928 over 15 folds
  decoder - bar, best by run ['hgb'] (0.7466): -0.0538 [-0.0745, -0.0331], by seed -0.0295, -0.0589, -0.0730 -> better
  decoder - tuned bar (0.7459): -0.0532 [-0.0742, -0.0321], by seed -0.0278, -0.0619, -0.0698 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6998): -0.0070 [-0.0261, +0.0121], by seed +0.0196, -0.0153, -0.0254 -> none
  mean impute_score: decoder 0.6928, missforest 0.6998, ice 0.7442, hgb 0.7466, lgbm 0.7485, knn5 0.8165, condexp 0.8191, knn10 0.8214, softimpute 0.8835, mean_mode 1.0000
  mean rmse_num_z: decoder 0.8653, missforest 0.8757, ice 0.9173, hgb 0.9255, lgbm 0.9278, condexp 0.9966, knn5 1.0061, knn10 1.0116, softimpute 1.0716, mean_mode 1.2053
  mean mae_num_z: missforest 0.2922, decoder 0.3081, knn5 0.3689, hgb 0.3691, lgbm 0.3703, knn10 0.3812, ice 0.3888, condexp 0.4443, softimpute 0.4642, mean_mode 0.6129
  -> win
  beside, no study-level call (the strong tier's label above is new_tables_report's and enters no call):
    H − the bar tuned on the validation mask: 0.6928 against 0.7451, -0.0523 [-0.0711, -0.0335], by seed -0.0309, -0.0567, -0.0692
    H − K, same trajectory: 0.6928 against 0.6754, +0.0174 [-0.0038, +0.0385], by seed +0.0426, +0.0073, +0.0022
    H − KC, same trajectory: 0.6928 against 0.6695, +0.0233 [+0.0012, +0.0453], by seed +0.0498, +0.0106, +0.0095
    KC − bar (the gate expects E195's line): 0.6695 against 0.7466, -0.0771 [-0.0984, -0.0557], by seed -0.0792, -0.0695, -0.0825
    KC − tuned bar (the gate expects E199's line): 0.6695 against 0.7459, -0.0764 [-0.0971, -0.0558], by seed -0.0776, -0.0725, -0.0792
    loss checkpoint epoch per fold 45 to 391 (median 219)
    induced checkpoint epoch per fold 115 to 372 (median 244)
    hours per run (folds' total_seconds): 0.12, 0.12, 0.12

H (loss checkpoint, no calibration) is the decoder of this block: biodeg_60nan: decoder 0.7672 over 15 folds
  decoder - bar, best by run ['hgb'] (0.8586): -0.0914 [-0.1044, -0.0784], by seed -0.0877, -0.0933, -0.0932 -> better
  decoder - tuned bar (0.8420): -0.0747 [-0.0864, -0.0631], by seed -0.0709, -0.0770, -0.0763 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.7638): +0.0034 [-0.0073, +0.0142], by seed +0.0093, +0.0021, -0.0010 -> none
  mean impute_score: missforest 0.7638, decoder 0.7672, ice 0.8530, hgb 0.8586, lgbm 0.8610, condexp 0.8652, knn10 0.9300, knn5 0.9769, mean_mode 1.0000, softimpute 1.1392
  mean rmse_num_z: missforest 0.7705, decoder 0.7743, ice 0.8602, hgb 0.8661, lgbm 0.8684, condexp 0.8722, knn10 0.9386, knn5 0.9854, mean_mode 1.0089, softimpute 1.1493
  mean mae_num_z: missforest 0.3578, decoder 0.3770, ice 0.4715, condexp 0.4825, hgb 0.4834, lgbm 0.4862, knn10 0.4970, knn5 0.5280, mean_mode 0.5955, softimpute 0.6385
  -> win
  beside, no study-level call (the strong tier's label above is new_tables_report's and enters no call):
    H − the bar tuned on the validation mask: 0.7672 against 0.8485, -0.0813 [-0.0943, -0.0683], by seed -0.0743, -0.0819, -0.0876
    H − K, same trajectory: 0.7672 against 0.7612, +0.0061 [+0.0011, +0.0110], by seed +0.0052, +0.0120, +0.0010
    H − KC, same trajectory: 0.7672 against 0.7561, +0.0111 [+0.0050, +0.0172], by seed +0.0112, +0.0117, +0.0103
    KC − bar (the gate expects E195's line): 0.7561 against 0.8586, -0.1025 [-0.1163, -0.0887], by seed -0.0989, -0.1051, -0.1036
    KC − tuned bar (the gate expects E199's line): 0.7561 against 0.8420, -0.0858 [-0.0979, -0.0737], by seed -0.0821, -0.0887, -0.0866
    loss checkpoint epoch per fold 151 to 407 (median 250)
    induced checkpoint epoch per fold 166 to 421 (median 349)
    hours per run (folds' total_seconds): 0.12, 0.12, 0.12

H (loss checkpoint, no calibration) is the decoder of this block: biodeg_80nan: decoder 0.9821 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): -0.0179 [-0.0277, -0.0081], by seed -0.0148, -0.0199, -0.0189 -> better
  decoder - tuned bar (0.9700): +0.0121 [+0.0029, +0.0214], by seed +0.0155, +0.0104, +0.0105 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.9264): +0.0557 [+0.0461, +0.0653], by seed +0.0523, +0.0619, +0.0529 -> worse
  mean impute_score: missforest 0.9264, condexp 0.9456, decoder 0.9821, ice 0.9930, mean_mode 1.0000, softimpute 1.0180, hgb 1.0182, lgbm 1.0200, knn10 1.0252, knn5 1.0760
  mean rmse_num_z: missforest 0.9630, condexp 0.9827, decoder 1.0204, ice 1.0321, mean_mode 1.0397, softimpute 1.0572, hgb 1.0578, lgbm 1.0596, knn10 1.0654, knn5 1.1179
  mean mae_num_z: missforest 0.4603, condexp 0.5320, decoder 0.5461, ice 0.5742, mean_mode 0.5837, softimpute 0.5900, knn10 0.5927, hgb 0.6157, lgbm 0.6173, knn5 0.6259
  -> loss
  beside, no study-level call (the strong tier's label above is new_tables_report's and enters no call):
    H − the bar tuned on the validation mask: 0.9821 against 0.9780, +0.0041 [-0.0084, +0.0166], by seed +0.0112, +0.0054, -0.0043
    H − K, same trajectory: 0.9821 against 0.9777, +0.0045 [-0.0019, +0.0108], by seed +0.0088, +0.0025, +0.0021
    H − KC, same trajectory: 0.9821 against 0.9494, +0.0327 [+0.0252, +0.0403], by seed +0.0338, +0.0298, +0.0345
    KC − bar (the gate expects E195's line): 0.9494 against 1.0000, -0.0506 [-0.0579, -0.0433], by seed -0.0487, -0.0498, -0.0534
    KC − tuned bar (the gate expects E199's line): 0.9494 against 0.9700, -0.0206 [-0.0274, -0.0137], by seed -0.0183, -0.0195, -0.0240
    loss checkpoint epoch per fold 54 to 276 (median 124)
    induced checkpoint epoch per fold 62 to 391 (median 171)
    hours per run (folds' total_seconds): 0.12, 0.12, 0.12

E217, E195's rule at H. AGAINST THE BAR over 4 variants: better 4 / no difference 0 / worse 0 (fold-pair t, seed agreement) -> supported
E217, E199's rule at H. AGAINST THE BAR AND THE TUNED BAR over 4 variants: win 3 / neither 0 / loss 1 -> mixed
  (per variant by report_common.verdict, margin 1% of the opponent's mean; a win is better than both bars, a loss is worse than either; each call: supported on all four, refuted on none, mixed otherwise; the two calls are never merged)
```

</details>
