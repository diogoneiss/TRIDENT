# Does the default decoder at H, the deployable readout, beat the bar, tuned or not, on the twelve new OpenML tables, on the K studies' own seeds? (E221; pre-registered 2026-12-10 17:24 GMT-3)

This ticket was written and committed before the study's first cell. It has no smoke run: the queues start on the
runner's `--selftest`, and the lead checks the first finished cells by hand on gorgona8 (below).

- **Why:** the default's standing on the twelve OpenML tables nothing was developed on was read on K or KC, the oracle
  readouts, on three seeds per table: E197 ([86](86-new-tables-confirmation.md)) refuted, E198
  ([87](87-new-tables-second-set.md)) supported at the threshold, E200 ([89](89-new-tables-remaining.md)) mixed.
  E216 ([103](103-new-tables-h.md)) read H, the loss checkpoint with no calibration (ADR 0024), on E201's runs, whose
  seeds are not the K studies'. Step 2 of the plan [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md)
  lists "the new tables on their K seeds (144 cells, about 6 h on both machines, tuned-bar files reused)" as the second
  family to measure. E220 ([107](107-h-estimator.md)) gave no estimated H column anywhere, so Step 2 needs measured H.
  E219 ([106](106-h-sentinels.md)) already ran one K seed per table at H: 48 of the 144 cells.
- **The user's go:** "concordo com tudo, va" (2026-12-09 15:24 GMT-3) to the plan, whose decision 5 amended ADR 0024:
  every new imputation study runs H as headline with calibration none, K and KC beside.
- **The user's decision (2026-12-10, about 16:40 GMT-3), label verbatim: "Tabelas novas, sementes restantes
  (Recomendado)".** Run on medusa1 the twelve new tables at all four levels on the two K seeds per table that E219 did
  not run: 96 new cells at H, completing the 144 (48 variants by 3 K seeds) with E219's 48.
- **Task:** T86 (state the imputation results on H, the deployable readout).
- **How this family was chosen (disclosure):** "the new tables on their K seeds (144 cells)" was fixed in the plan on
  2026-12-09 at 13:27 GMT-3 (commit 674bae0), before E216's read (2026-12-10 11:39 GMT-3). The user picked which of
  Step 2's families runs first after seeing E216's calls and E220's outcome; the cells are the family's, all of them,
  and none was chosen on a read. ADR 0026 (confirmation tables: nothing chosen on them) holds.
- **Code:** no training code changes, flags only. No file under `src/`, `train.py`, `datasets/`, `pyproject.toml` or
  `uv.lock` changes; no frozen script of E219 or E220 changes. The new scripts import them.
  - `scripts/experiments/new_tables_k_seeds_h_run.py` (new): the 96 cells, each with the configuration of its
    recorded K run and `--decode_checkpoint loss --decode_calibration none --score_induced_checkpoint
    --score_calibrated` (E219's `RECIPE`, imported from `h_sentinel_run.py`). `train` refuses any host but medusa1 and
    any thread count but two. `--todo <q> 4` reads an explicit deal of four queues. `--units` lists them. `--selftest`
    restates the seeds and the recording machine of every unit over the store's `host` tags and checks every unit's
    configuration against its recorded run where that run is on the disk.
  - `scripts/experiments/new_tables_k_seeds_h_report.py` (new): `--checks [--partial]`, `--gate`, `--selftest` and the
    read. The checks and the gate are E219's (`h_sentinel_report.py`), pointed at this study's state, tag, units and
    ticket; the read's per-variant lines are E216's (`new_tables_report.block`, `new_tables_h_report.masked_bar`),
    with each K study's own tuned-bar files.
  - `scripts/experiments/new_tables_k_seeds_h_chain.sh` (new): the medusa1 chain, launched by hand after the push.
  - Both Python files pass mypy strict; both `--selftest` pass (Notes).

## What is already seen (no score was read for this ticket)

- **K per variant on these very seeds and folds is published**, with the bar and the tuned bar on the same folds: in
  ticket 86 (E197's tables, seeds 6237/5080/9623), 87 (E198's, 3362/5477/8126) and 89 (E200's, 6391/4586/7025). The
  K studies' counts (win / neither / loss): E197 2 / 4 / 6 of 12, refuted; E198 7 / 5 / 0 of 12, supported; E200
  16 / 3 / 5 of 24, mixed.
- **H on the new tables on other seeds is published.** E216 on E201's seeds (7311/8039/7969), against the bar and the
  tuned bar by the rule below: tables of E197 1 / 3 / 8, refuted; of E198 7 / 4 / 1, supported; of E200 13 / 4 / 7,
  mixed (read 2026-12-10 11:39 GMT-3). Ticket 90 printed H against the untuned bar per variant on those seeds.
- **E219's 48 cells on these seeds hold H, K and KC, and no one has read their H.** Their checks and gate (no score)
  passed: on each, the epochs, K beside, KC beside and the baselines equal the recorded K run's, so each is a second
  readout of its recorded K training. E219's read is pending and prints coverage only: per cell, whether H lies inside
  E220's band around K (or KC). That partly reveals H − K on these 48 cells, as ticket 106 says.
- **E220 (step 0a) is done:** H from K and from KC not refuted, the width criterion not met at any level, so no
  estimated H column follows (ticket 107, Outcome).
- **Read before this ticket's commit, none on a new table:** E215 (Huber on `gas-drift`, 14:35 GMT-3), E217
  (`biodeg`, 16:42), E218 (the bigger encoder off MCAR on `pendigits` and `letter`, 16:46) and E220 (step 0a's
  pool of nine development and confirmation tables, 14:26). None printed H of any new table. The user's decision
  above came at about 16:40, after E215's and E220's reads and before E217's and E218's.
- **Not seen:** H of any of the 144 cells, by any read.

## Order against E219's read

- This study's read prints H per variant over three seeds, one of them E219's cell. K per variant on the same seeds is
  published (tickets 86, 87, 89), so a variant-level H − K follows from it by one subtraction, and it holds E219's
  sentinels' y. **So this read waits for E219's read.** The read refuses unless ticket 106 at HEAD holds a heading
  `## Outcome` (E219's read written down). The 96 cells train before either read: nothing in a cell depends on one.
- `--checks` and `--gate` print no score and may run at any time.

## What this study is and is not (disclosures)

- **A measurement of H on the K seeds, read by E197's rule, per block.** Its outcome is about H against the bar and
  the tuned bar on these seeds. It is never pooled with E216 or E201 (other seeds), and never differenced against
  E197, E198 or E200's K, although those numbers are published.
- **Two kinds of cell in one study.**
  - **Second readouts:** E219's 48 cells (each on its recorded machine, gate equal) and this study's 33 cells whose
    recorded K run trained on medusa1 (`host = medusa` in the store: seed 4586 on every E200 variant but `texture` at
    40, 60 and 80nan; seed 6391 on `diabetes` and `wdbc` at every level, `splice_20nan` and `steel-plates-fault` at
    20, 40 and 60nan). Their gate is expected to pass, as E219's did.
  - **Fresh H measurements:** this study's 63 cells whose recorded K run trained on gorgona8 (all of E197's and E198's
    tables at their two seeds here, and the other 15 cells of E200's). They are not second readouts. gorgona8 and
    medusa1 give different fold scores for the same cell (E86, the cross-machine check; ADR 0034, the `host` tag;
    ADR 0035, a study may split its cells between the servers by seed). Their baselines miss the cache, whose key holds
    the hostname (`src/training/baseline_cache.py`), and are recomputed on medusa1's CPU. Their K and KC beside come
    from their own trajectory, not the recorded one. Their gate is expected to differ in the epochs, K and KC (GPU);
    the recomputed baselines may well be equal (the mean fill is equal across machines by the K studies' asserts,
    tickets 87 and 89), and the gate's baseline counts on these 63 cells show whether the CPU baselines reproduce
    across the machines. It is printed for the record only.
  - Expected per block: E197's tables hold 12 second readouts (6237, gorgona8) and 24 fresh cells (5080 and 9623,
    medusa1); E198's 12 second readouts (8126) and 24 fresh cells (3362 and 5477); E200's 57 second readouts and 15
    fresh cells. In E197's block every variant has its first seed on gorgona8 and the other two on medusa1, so machine
    and seed are confounded there. ADR 0035 accepts a split by seed; ADR 0035's equivalence (E96) holds within ±1% on
    imputation.
- **The tuned bar is tuned with an oracle, H is not** (ADR 0022, the validation-only tuning budget). The rule keeps it,
  because it is E197's rule. Beside, with no call: H against the weak tier tuned on the fixed validation mask, as E216
  printed it.
- **The tuned-bar files are the K studies' own**, one per variant and seed (144: `tuned_bar/csv/<variant>_s<seed>.csv`
  under `/scratch2/diogoneiss/trident-2026-11-30-new-tables`, `trident-2026-12-01-new-tables-2` and
  `trident-2026-12-01-new-tables-3`), all computed on CPU by `baseline_budget_run.py`. Their machines (tickets 86, 87
  and 89, run records): E197's 36 and E198's 36 on gorgona8 (E198's seed 8126 included, whose runs are on medusa1); E200's
  seed 6391 on gorgona8, seeds 4586 and 7025 on medusa1. On 2026-12-10 all 144 are present, five folds each, on
  their recorded K runs' folds by the mean fill's scores, and on the folds of E219's 48 H cells (Notes; equality
  asserted, no value printed), 12 of which (seed 8126) are medusa1 cells against gorgona8 files. For the 96 new cells
  the same match is expected (the folds and the mask are fixed by the seed, the mean fill is deterministic) and is
  checked on each.
- **So the H against tuned bar pair crosses machines on 84 of the 144 read runs** (H on medusa1, tuned bar on
  gorgona8's CPU): E197's seeds 5080 and 9623 (24), E198's three seeds (36), E200's seed 6391 (24). The K studies did
  the same on 27 runs (E198's 12 at 8126, E200's 15). This departs from ADR 0035 decision 2 (both arms of a pair on
  one machine); departure (g) below.
- **K and KC are logged beside in every run and are not read here.** This study prints no K, no KC and no H − K.
- **Confirmation tables** (ADR 0026, the confirmation protocol): nothing is tuned or chosen on them; no setting follows
  from this read.
- **MCAR only, the default configuration as each recorded K run resolved it.** GBDT baselines are members of the bar
  as in every run; the study makes no statement about them by name.

## Hypothesis and expectation (the lead's guess, written before the first cell)

- **Hypothesis:** on the K studies' own seeds, H gives the K studies' calls on two blocks, refuted on E197's tables and
  mixed on E200's; on E198's tables, supported under K at the threshold, H is a little more likely to fall to mixed
  than to stay supported.
- **Expectation (percent):** tables of E197: refuted about 85, mixed about 15. Tables of E198: supported about 40,
  mixed about 45, refuted about 15. Tables of E200: mixed about 60, refuted about 30, supported about 10.
- **Reasons:** H tracks K on most variants and falls behind on a few at 60 and 80nan (E220's pool); E216's counts on
  other seeds match the K studies' calls block by block; E198's K block sits at the threshold, so one more loss there
  makes it mixed.

## Design and rule (fixed before the first cell)

- **Arm:** `default`. Each cell runs the imputation defaults of the checkout with the recipe and no other flag. MLflow
  tag `experiment = new-tables-k-seeds-h-2026-12-10`, `arm = default`. Two threads a cell (`QUEUE_THREADS=2`), as
  E219; `train` refuses any other count.
- **Cells (the user's decision):** every new table at 20, 40, 60 and 80nan, on the two seeds of its K study that E219
  did not run. 96 runs, five folds each, all on medusa1.

  | K study | tables (each at 20/40/60/80nan) | seeds here | E219's seed | recorded on (store `host`) |
  |---|---|---|---|---|
  | E197 | climate-model-simulation-crashes, wall-robot-navigation, tic-tac-toe | 5080, 9623 | 6237 | gorgona8, 24 of 24 |
  | E198 | mfeat-zernike, segment, cmc | 3362, 5477 | 8126 | gorgona8, 24 of 24 |
  | E200 | diabetes, steel-plates-fault, wdbc, texture, splice, churn | 6391, 4586 | 7025 | medusa 33, gorgona8 15 |

  - The seeds are each study's list in its ticket and in `new_tables_run.py`, less E219's (`h_sentinel_run.SEED`,
    which its rule took from the store's host tags). E200's two seeds are split per cell between the machines, not
    per seed: 6391 has 12 cells on `medusa` and 12 on gorgona8, 4586 has 21 and 3. `--selftest` restates the 33 over
    the store.
  - With E219's 48 cells, the 144 cover every (variant, seed) of the three K studies once (asserted by `--selftest`).
- **Configuration:** per cell, today's resolved configuration equals the recorded K run's `hyperparameters.json` on
  every key but `DECODE_CHECKPOINT` and `DECODE_CALIBRATION`, and the keys new since are exactly `{DECODE_HUBER_DELTA:
  0.0}` (E219's `check_configuration`). The recorded run is `induced`/`none` at 20nan and `induced`/`gaps` from 40nan,
  with `DECODE_PATIENCE` 0, so H, K and KC of a cell come from one trajectory. `--selftest` on gorgona8 checked all 96
  recorded files; medusa1 holds 36 of them (Notes). The 144 recorded K files hash to two contents, one at 20nan and
  one from 40nan, so no table-specific key sits in them.
- **Source freeze:** on medusa1, before the first cell, `git rev-parse HEAD` equals the launch commit, and `git diff
  --quiet <launch> -- src train.py datasets pyproject.toml uv.lock scripts/experiments/new_tables_k_seeds_h_run.py
  scripts/experiments/h_sentinel_run.py scripts/experiments/c15_queue.sh` holds (the runner and the E219 runner it
  imports included). The chain checks both, refuses otherwise, and checks the path diff again at its end (logged). On
  a relaunch to rerun a failed cell, the launch commit must be in HEAD's history and the path diff must still hold.
  None of these paths changed since E219's launch commit 9dfa575, where medusa1's checkout stands.

### The read (after E219's read, all 96 cells, the copy and the full checks)

- **Runs:** per variant, its three K seeds in each K ticket's seed order: E219's cell (from E219's state, tag
  `h-sentinels-2026-12-10`) and this study's two. The call does not depend on the order. 144 runs, each checked by E219's checks under its own study's tag,
  state and `LOST` lines before anything is read. The read refuses unless all 144 are there.
- **Tuned bar:** the K study's file of the same variant and seed, checked on the run's folds by the mean fill's scores
  (within 1e-6).
- **Readout:** induced cells, `impute_score`, the run's headline, which is H. Per variant, H minus the bar's best
  baseline by run and H minus the tuned bar, 15 fold pairs each, `report_common.verdict`, margin 1% of the opponent's
  mean.
- **Per variant (the rule of E44, the confirmation of the frozen configuration, as E197 used it):** a **win** is "better" against both; a **loss** is "worse" against either;
  otherwise **neither**.
- **Per block, the thresholds of its K study (`new_tables_report.study`), as ticket 103:**
  - 12 variants (tables of E197; tables of E198): **supported** with at least 7 wins and at most 1 loss; **refuted**
    with at least 4 losses or at most 3 wins; **mixed** otherwise.
  - 24 variants (tables of E200): **supported** with at least 13 wins and at most 3 losses; **refuted** with at least
    8 losses or at most 6 wins; **mixed** otherwise.
- **Three blocks, three calls, never one.** The count over the 48 variants is printed beside with no call.
- **Beside, no call (E216's lines):** H against the strong tier's best by run; H against the weak tier tuned on the
  validation mask; the means of every baseline as `new_tables_report.block` prints them; the count over the 48.
- **What each call means, written now:**
  - **supported:** on those tables, on the K studies' own seeds, the deployable decoder is ahead of the simple
    imputers even when they are tuned with an oracle;
  - **refuted:** it is not (nothing here says why, and no K is set beside it);
  - **mixed:** no reading for the block.
  - **Read with E216's calls, written now.** E216 (ticket 103) called the same three blocks at H on E201's seeds.
    Both calls are quoted side by side, block by block, never pooled and never merged into one call; what the two
    say together is the thesis sentence (T75), which is the user's.
  - Whatever the calls, the thesis sentence on the new tables (T75, whether the default's standing holds on tables
    never run) is the user's, and no ADR or default changes.
- **Read once,** on gorgona8: `new_tables_k_seeds_h_report.py` with no argument, `QUEUE_STATE` set to gorgona8's
  state. It checks the order (E219's Outcome), runs the full checks of both studies' cells (the store included) and of
  the 144 tuned-bar files, then prints the three blocks.
- **Lost cells.** A cell that fails reruns alone and unchanged until it finishes (the chain relaunched). No cell is
  dropped by choice. If one cannot finish, a dated amendment declares it with a line `LOST <variant> seed <seed>` at
  column 0, and the read refuses the incomplete set; what then is the user's.

## Gate (no score, never blocks)

- `new_tables_k_seeds_h_report.py --gate` runs E219's gate on every finished cell against its recorded K run, as
  counts of cells, exactly and within 1e-9: the loss and induced epochs; K beside against the recorded headline at
  20nan and its `uncalibrated` family from 40nan; K beside on the masked cells; KC beside against the recorded headline
  from 40nan; every baseline column. The metrics compared are those the recorded run logs (`impute_score` only on
  `tic-tac-toe` and `splice`).
- **Two groups, printed apart:** the 33 cells recorded on medusa1 (expected equal: second readouts) and the 63
  recorded on gorgona8 (another machine: epochs, K and KC expected to differ; the baselines, recomputed on medusa1's
  CPU, may be equal; informational).
- **The gate changes neither the rule nor the read.** A same-machine cell that differs still counts; the note lists
  what differed. An other-machine cell that is equal is noted.
- On medusa1 the gate covers the cells whose recorded run is on its disk (the 33 and 3 copies of `texture` at seed
  4586); gorgona8 gates all 96 after the copy.

## Checks (no score)

`new_tables_k_seeds_h_report.py --checks` exits 0 only when every expected cell has (`--partial`: every finished
cell), through E219's checks:

- one finished run, five folds;
- `loss`/`none`, `DECODE_PATIENCE` 0, and the recorded configuration but for the readout;
- the H, K and KC keys as `report_common.readout_key` resolves them; the headline, K and KC beside, K beside on the
  masked cells, their cell counts, both epoch columns, `total_seconds` and `finetune_seconds`, all with no null, the
  numerical metrics only where the recorded run has them; equal cell counts across H, K and KC; no
  `decode/epochs_trained` and no `uncalibrated` family;
- on medusa1, only the cells whose recorded run is on its disk (36 of 96), the rest counted as left to gorgona8;
- on gorgona8, all 96 from medusa1's copy, and in the store, for each found cell: one `FINISHED` parent under the
  tag with host `medusa`, `decode_checkpoint = loss`, `decode_calibration = none`, `decode_patience = 0`, no other
  parent of the cell `RUNNING`, and one mirror;
- on gorgona8, the 144 tuned-bar files: present, five folds, on the recorded K runs' folds and on each found cell's.

It prints `finetune_seconds` per cell, which is a time, not a score. `--checks` run while a queue trains can catch a
cell between its parent and its mirror (ticket 106, 13:32 note); rerun it once the mirror exists.

**What blocks what:**

- The chain starts the queues only on the source freeze and the runner's `--selftest`.
- **First-cells smoke, by hand:** when the first cells finish on medusa1 (queue 2 starts with `churn_40nan` at 4586,
  recorded on medusa1, so its gate is expected equal; queues 1, 3 and 4 start with a `wall-robot-navigation` cell
  recorded on gorgona8, so their check covers cells off their recorded machine), the lead creates gorgona8's directories
  (`mkdir -p /scratch2/diogoneiss/trident-2026-12-10-new-tables-k-seeds-h/medusa1/results
  /scratch2/diogoneiss/trident-2026-12-10-new-tables-k-seeds-h/manual-first`), copies medusa1's results to gorgona8
  with `rsync -a medusa1:/scratch/diogoneiss/trident-2026-12-10-new-tables-k-seeds-h/results/
  /scratch2/diogoneiss/trident-2026-12-10-new-tables-k-seeds-h/medusa1/results/` (no `--ignore-existing`, so a later
  copy refreshes a directory copied while its cell trained) and runs `--checks --partial` and `--gate` there into
  `<state>/manual-first/`. A failed check (not a gate difference) stops the queues by a STOP file and an amendment
  names the cause before any relaunch. **One exception, with its remedy fixed now:** if a new cell's mean fill differs
  from its tuned-bar file beyond 1e-6 (the tuned-bar fold match), training goes on, and before any read that variant
  and seed's tuned bar is recomputed by `baseline_budget_run.py`, unchanged, on medusa1's CPU with
  `OMP_NUM_THREADS=4` into `<state>/tuned_bar` on medusa1, copied to the same path on gorgona8, and checked on that
  cell's folds. The read then takes the recomputed file in place of the K study's for that variant and seed's H cell
  only (the recorded K run keeps its own file in the checks); the one report change this needs, that path in the
  report's `tuned` for that cell, is made before the read and dated in a note. No other remedy is open.
- At the end the chain runs `--checks` and `--gate` on medusa1. Then the same copy, and on gorgona8 the full
  `--checks` and `--gate` over all 96.
- The read waits for E219's read, then for the full checks on gorgona8.

`--selftest` (no real run) covers: the guard on E219's Outcome; the tuned-bar directory of each K study; the 144
units; on fabricated `splice_40nan` cells (all-categorical; E219's 7025, this study's 6391 recorded on gorgona8 and
4586 recorded on medusa1): the checks finding this study's two with the other 94 counted, the gate's two groups, a moved
loss epoch counted in the other machine's group without stopping the gate, the three runs assembled in K seed order
across the two states, a block on fabricated values calling a win, and a tuned-bar file on other folds refused.

## Machines, queues and schedule (2026-12-10, GMT-3)

- **medusa1, 96 cells, four queues** (`--todo <q> 4`; queues 1 and 3 on card 0, 2 and 4 on card 1, two cells per
  card; state `/scratch/diogoneiss/trident-2026-12-10-new-tables-k-seeds-h`; gorgona8's copy under
  `/scratch2/diogoneiss/trident-2026-12-10-new-tables-k-seeds-h/medusa1/results`). medusa1's GPUs were at 2 MiB at
  16:59; its checkout is at 9dfa575 with a clean tree on the frozen paths, and gets this commit by `git pull`. It is a
  follower, logging through `MLFLOW_TRACKING_URI`.
- **The deal:** longest first to the least-loaded queue, by expected medusa1 minutes from `progress.log` walls:
  - a cell recorded on medusa1 (cache hit expected): E219's medusa1 wall of its variant (same recipe, two threads,
    four queues): `splice` 13 to 17 minutes, `texture` 14, `churn` 11 to 15, `mfeat-zernike` 9 to 13, `cmc` 8 to 11,
    `segment` 8 to 10, `wdbc` 7 to 10, `steel-plates-fault` 8 to 9, `diabetes` 7 to 9;
  - a cell recorded on gorgona8 (a miss on medusa1), off-machine: medusa1's recorded K wall of its variant at 8126 or
    7025, itself a miss there (`splice` 31 to 35, `texture` 27 to 28, `churn` 21 to 23, `wdbc` and
    `steel-plates-fault` 16 to 19, `mfeat-zernike` 15 to 18, `segment` 11 to 18, `cmc` 10 to 18);
  - E197's tables never ran on medusa1: the cell's own gorgona8 K wall times 0.644, the ratio of medusa1's to
    gorgona8's K walls over E198's twelve variants (`wall-robot-navigation` 32 to 46 minutes, `tic-tac-toe` 14 to 17,
    `climate-model-simulation-crashes` 10 to 17).
  - **Result: 405, 405, 405 and 405 expected minutes, 24 cells a queue** (16, 16, 16 and 15 recorded on gorgona8).
    The deal put a `wall-robot-navigation` cell first in every queue; then `churn_40nan` at 4586 (recorded on
    medusa1, about 11 to 15 minutes) was moved from 13th to first in queue 2, so the smoke gates one cell on its own
    machine early. The move leaves every queue's sum as it was. The deal is pinned in the runner; `--selftest`
    asserts 24 a queue, the 96 units and queue 2's first cell.
  - **A known bias of the estimate:** E198's 24 cells are priced at medusa1's K walls at 8126, which ran two queues
    (about 1.8 cells at once); here four run at once (E219's medusa1 run averaged 3.9), so those cells will probably
    take longer than priced, the queues come out a little uneven and "most likely about 6.75 h" is a little
    optimistic. E200's walls at 7025 (about 3.8 at once) are comparable. The range below likely still holds.
- **Wall time: about 4.5 to 8 h, most likely about 6.75 h.** The low end takes every cell at E219's hit walls
  (267 to 282 minutes a queue); the high end takes E197's tables at their gorgona8 K walls unscaled (473 to 485).
  Memory is no constraint (E219's medusa1 peak 3,507 MiB a card).
- **Schedule, if the ticket commits about 17:24:**

  | time (GMT-3) | medusa1 | gorgona8 |
  |---|---|---|
  | 17:24 | `git pull`; runner `--selftest` by hand; chain starts: freeze, `--selftest`, four queues | E219's `gas-drift` cells go on (untouched) |
  | about 15 minutes later | queue 2's `churn_40nan` 4586 done | copy, `--checks --partial` and `--gate` by hand (one same-machine cell) |
  | about 45 to 60 minutes later | first `wall-robot-navigation` cells done | copy, `--checks --partial` and `--gate` by hand |
  | about 4.5 to 8 h later | all 96 done; `--checks`, `--gate` | copy; full `--checks`, `--gate` |
  | after E219's read | | the read |

- **Every command run by hand** (`--checks`, `--gate`, the read, the runner's `--selftest`) runs with
  `QUEUE_STATE=<state>` exported, as the chain exports it; without it both scripts exit 1.
- **No timer.** A STOP file in the state directory stops the queues between cells.
- Nothing reads a cell log (they carry fold scores). Progress is read from `progress.log` and `chain.log`.

## Cost

GPU: about 4.5 to 8 h on medusa1's two cards, most likely about 6.75 h. CPU: eight threads of medusa1's 64. gorgona8:
the copy, the checks and one read.

## Departures from the plan

The plan's Step 2 item is "the new tables on their K seeds (144 cells, about 6 h on both machines, tuned-bar files
reused)".

- (a) **96 new cells, not 144:** E219's 48 cells are on these seeds, with this recipe, and are reused (ticket 106: its
  cells are measured H for Step 2).
- (b) **medusa1 only, not both machines** (the user's decision). So 63 cells train off their recorded machine: fresh
  measurements, not second readouts, with cache misses; and E197's block mixes machines by seed.
- (c) **Its own rule, E197's per block** (as E216). The plan defines no rule for Step 2.
- (d) **Order:** the read waits for E219's read (above).
- (e) **Cost:** about 4.5 to 8 h on medusa1 for 96 cells, against about 6 h on both machines for 144.
- (f) **Plan order:** Step 2 lists its families "in this order of reliance", `gas-drift` first and the new tables
  second. This study runs the second first, on the user's choice: "Tabelas novas, sementes restantes (Recomendado)"
  (2026-12-10, about 16:40 GMT-3).
- (g) **ADR 0035 decision 2 (both arms of a pair on one machine) is not kept for the tuned bar on 84 of the 144 read
  runs:** H trains on medusa1 and the tuned bar was computed on gorgona8's CPU (E197's seeds 5080 and 9623, E198's
  three seeds, E200's seed 6391). Precedent: the K studies read 27 runs this way (tickets 87 and 89). The guard is
  the mean-fill fold match on every run (within 1e-6), with the remedy fixed above. The bar is within one run, so on
  one machine, as decision 2 asks.
- The tuned-bar files are reused, as the plan says.

## Notes

- **2026-12-10 17:24 GMT-3, before the launch (no score).** On gorgona8 at ad08657 plus this commit's files:
  - `new_tables_k_seeds_h_run.py --selftest` passed: "96 units on medusa1, 24 in each of 4 queues, queue 2 led by
    churn_40nan 4586 (recorded on medusa1); seeds {'E197':
    (5080, 9623), 'E198': (3362, 5477), 'E200': (6391, 4586)}, E219's {'E197': 6237, 'E198': 8126, 'E200': 7025} by
    the store's host tags; with E219's 48 the 144 K cells; recorded on medusa1 33 and on gorgona8 63 by the store's
    host tags; 96 units' recorded configuration equal to today's but for DECODE_CHECKPOINT, DECODE_CALIBRATION (and
    DECODE_HUBER_DELTA 0.0, new since); loss checkpoint and no calibration resolved; DECODE_PATIENCE 0".
  - `new_tables_k_seeds_h_report.py --selftest` passed (the list above).
  - `--checks --partial` on an empty scratch state, exit 0, stderr empty: "checks passed: 0 cells … store: … for each
    of the 0"; "tuned-bar files: 144 of 144 present, five folds, on the recorded K runs' folds and on the 0 found H
    cells' folds by the mean fill's scores". `--gate` there, exit 0: "0 finished cells of 33" and "0 finished cells of
    63", the second group labelled "epochs, K and KC expected to differ, the baselines may be equal; informational".
  - Dry run of the read's first step on E219's 48 cells (no score): E219's checks under its own tag and state, exit
    0, "checks passed: 48 cells ({'gorgona8': 12, 'medusa1': 36}), 40 with numerical metrics; … store: one FINISHED
    parent with its host, none RUNNING, and its mirror, for each of the 48"; the 144 tuned-bar files on the 48 H
    cells' folds as well.
  - Refusals on gorgona8: `--todo 1 4` ("E221 runs on medusa1 in queues 1 to 4, not 1 of 4 on gorgona8") and `train`
    ("E221 trains on medusa1 only (hostname medusa), not on gorgona8"). With the hostname stubbed to `medusa`:
    `--todo <q> 4` lists 24 cells per queue, queue 2 starting with `churn_40nan` 4586 and the others with a
    `wall-robot-navigation` cell; `--todo 1 8`, four
    threads, and a seed of E219's (`splice_40nan` 7025) refused.
  - The chain refuses on gorgona8 ("E221 runs on medusa1 (hostname medusa), not on gorgona8"). A copy with the host
    check, the state, Python and the queues stubbed ran its whole path on a scratch state: freeze, `--selftest`, four
    queues on cards 0, 1, 0, 1 at two threads with this runner, `--checks`, `--gate`, freeze at the end; an empty
    `MLFLOW_TRACKING_URI` refused; a relaunch with the launch commit in HEAD's history ran. `bash -n` passes.
  - Strict mypy on the two Python files passes; `tests/unit/test_typing_gate.py` and
    `tests/unit/test_experimentation_log_index.py` pass.
  - medusa1 (read-only look, 16:59): GPUs at 2 MiB, checkout at 9dfa575, `git status` clean but for the store's
    `-wal` and `-shm`; no state directory of this study yet. `git diff --stat 9dfa575 HEAD` on the frozen paths (and on
    the frozen report modules this study imports) is empty.
- **2026-12-10 17:24 GMT-3, after two reviews, before the launch (no score).** Changed: the tuned bar's machines
  and departure (g), with the remedy for a failed fold match fixed; how this study's calls stand beside E216's; the
  disclosure of how the family was chosen; the gate's expectation on the 63 off-machine cells (the cache key holds the
  hostname; the baselines may be equal); departure (f), the plan's order; the hypothesis restated to match the
  expectation; seed order; glosses; the E198 wall bias. In the runner: `churn_40nan` at 4586 moved to the front of
  queue 2 (sums unchanged), asserted by `--selftest`; on medusa1 `--selftest` now asserts exactly 36 checked units
  (36 counted there read-only by `ls` with the runner's glob). Reruns on gorgona8: both `--selftest` passed (the
  runner's line above, the report's list unchanged); strict mypy "Success: no issues found in 2 source files";
  `bash -n` ok; `tests/unit/test_typing_gate.py` and `tests/unit/test_experimentation_log_index.py` "3 passed";
  `--checks --partial` and `--gate` on an empty scratch state as above, exit 0; refusals on gorgona8 as above. With
  the hostname stubbed to `medusa`: `--todo <q> 4` 24 cells a queue (queue 2 first `churn_40nan` 4586, the others
  `wall-robot-navigation`); `--todo 1 8`, four threads and `splice_40nan` 7025 refused; `--selftest` refuses with
  "AssertionError: 0" (no recorded run under medusa1's root on gorgona8's disk), and with the recorded root also set
  back to gorgona8's, where all 96 recorded runs sit, its count assert refuses with "AssertionError: 96". The chain is unchanged since
  its stubbed run. `git diff --stat 9dfa575 HEAD` over the frozen paths and the imported report modules is empty.

- **2026-12-10 17:41 GMT-3, launched and first cells checked by hand (no score).** Commit b0d8ff0 pushed; medusa1
  pulled to it, working tree clean on the frozen paths, both GPUs at 2 MiB; the runner's `--selftest` by hand with a
  scratch `QUEUE_STATE`: "… 36 units' recorded configuration equal to today's but for DECODE_CHECKPOINT,
  DECODE_CALIBRATION (and DECODE_HUBER_DELTA 0.0, new since) … DECODE_PATIENCE 0". Chain started 17:24:16 from a login
  shell: freeze and `--selftest` passed, four queues (1 and 3 on card 0, 2 and 4 on card 1).
  - `churn_40nan` 4586 (recorded on medusa1) done 17:35:54. On medusa1, into `<state>/manual-first/`: `--checks
    --partial` exit 0, stderr empty ("checks passed: 1 cells … 1 with numerical metrics"; 60 units not checked there,
    their recorded run is not on that disk); `--gate` exit 0: same-machine group "1 finished cells of 33", every line
    equal on 1 of 1, KC beside on 1 of 1.
  - `wall-robot-navigation_80nan` 5080 (recorded on gorgona8) done 17:38:59. Both finished cells, and only they, copied
    to gorgona8's `<state>/medusa1/results/` (`rsync -a` per cell directory). On gorgona8: `--checks --partial` exit
    0, stderr empty: "checks passed: 2 cells ({'gorgona8': 0, 'medusa1': 2}) … store: one FINISHED parent with its
    host, none RUNNING, and its mirror, for each of the 2"; "tuned-bar files: 144 of 144 present, five folds, on the
    recorded K runs' folds and on the 2 found H cells' folds by the mean fill's scores". So the K studies' tuned-bar
    files sit on the folds of an off-machine H cell. `--gate` exit 0: same-machine group equal on 1 of 1; the
    other-machine group "1 finished cells of 63", every line equal on 0 of 1 (loss and induced epochs, K, K on the
    masked cells, KC and the baselines differ), as expected off the recorded machine. The baselines differ too, so on
    these cells the bar is medusa1's own computation; the tuned bar is the K study's file (Departure g).

## Amendment (2026-12-10 18:19 GMT-3): eight queues, four cells a card (no score)

- **Why:** medusa1 ran two small cells a card (about 2 GB used of 32 GB, GPU 0 to 28%, 8 of 64 cores). The user,
  asked at about 18:10 GMT-3, answered "Os dois (Recomendado)": densify this study and run Step 2's first family
  (`gas-drift` on E190's seeds) beside it.
- **What changes:** only the queue deal. Each of the four deals above is split in two on its own card: its even-placed
  cells stay in queue q, its odd-placed cells go to queue q + 4 (`QUEUES` in the runner, from `DEAL`); queues 1, 3, 5
  and 7 on card 0, 2, 4, 6 and 8 on card 1, still two threads a cell. Cells already done are skipped, so none reruns.
  The units, the recipe, the configuration, the rule, the checks, the gate and the read are unchanged.
- **How:** a STOP file at 18:09:54 stopped the four queues between cells; once the chain ended, the new commit is
  pulled on medusa1 and the chain relaunched with it (its relaunch path: the launch commit in HEAD's history, the frozen
  paths equal to the new launch commit). The runner's `--selftest` now asserts 12 cells in each of 8 queues and still
  queue 2 led by `churn_40nan` 4586.
- No score was read: at the STOP, 9 cells were done, checked and gated only as in the note above.

- **2026-12-10 18:59 GMT-3, relaunched with eight queues (no score).** The four old queues stopped between cells
  (STOP at 18:09:54; queue 1 at 18:16:03, 4 at 18:16:24, 3 at 18:18:36, 2 at 18:22:54); the old chain ended 18:22:55
  with "queues ended: 13 done, 0 failed", its `--checks` exit 1 (cells missing, as expected; its output kept as
  `checks-stopped-1822.*`), `--gate` exit 0, "source freeze still holds at the end". medusa1 pulled to d39f518, the
  STOP file renamed `STOP.used-1809`; the chain relaunched 18:23:43: "source freeze at d39f518 … and runner
  --selftest passed", "queues 1 to 8 start, 1, 3, 5 and 7 on card 0, 2, 4, 6 and 8 on card 1". GPU use 99% on both
  cards at 18:25, about 4.2 GB a card.
- **Correction (18:59 GMT-3).** "Reasons" cites E220's pool for "H tracks K on most variants and falls behind on a few
  at 60 and 80nan". E220 printed coverage only; the source is the published K − H lines ticket 107 lists as already
  seen (E34, E35, E43, E44, E51). The expectation is unchanged.

- **2026-12-10 21:28 GMT-3, all 96 done, copied, checked and gated (no score).** medusa1's chain: "queues ended: 96 done,
  0 failed" at 21:22:21, `--checks` exit 0 (its 36), `--gate` exit 0, "source freeze still holds at the end", "chain
  end". medusa1's `results/` copied to gorgona8 with the ticket's `rsync -a --ignore-existing` (exit 0): 96 cell
  directories, the md5 list of every file equal on both sides. On gorgona8, into `<state>/final/`:
  - `--checks` (full) exit 0, stderr empty: "checks passed: 96 cells ({'gorgona8': 0, 'medusa1': 96}), 80 with
    numerical metrics; … store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 96";
    "tuned-bar files: 144 of 144 present, five folds, on the recorded K runs' folds and on the 96 found H cells' folds
    by the mean fill's scores".
  - `--gate` exit 0, stderr empty: recorded on medusa1, "33 finished cells of 33", every line equal on 33 of 33 (KC
    on 23 of 23); recorded on gorgona8, "63 finished cells of 63", loss epoch equal on 3, induced epoch 0, K 0, K on
    the masked cells 0, baselines 4, KC 0 of 49 (informational, as expected off the recorded machine).
  - The store's 96 finished parents under the tag, host `medusa`, each artifact's `raw_fold_metrics.csv` sha256-equal
    to the checked copy (96 equal, 0 differ).
