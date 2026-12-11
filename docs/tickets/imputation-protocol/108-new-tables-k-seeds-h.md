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

## Outcome (read once 2026-12-10 21:30 GMT-3; written 2026-12-10 21:31 GMT-3): E197's tables refuted, E198's supported, E200's mixed

Read once at 21:30:17 GMT-3 at 36a0695, `QUEUE_STATE=/scratch2/diogoneiss/trident-2026-12-10-new-tables-k-seeds-h`;
`git diff --stat b0d8ff0 36a0695` empty on `new_tables_k_seeds_h_report.py` and the modules it imports
(`h_sentinel_report.py`, `h_sentinel_run.py`, `new_tables_report.py`, `new_tables_h_report.py`, `report_common.py`,
`new_tables_run.py`); the runner and the chain differ from b0d8ff0 only by the dated amendment (d39f518, the queue
deal). The guard found E219's Outcome in ticket 106. Exit 0, stderr empty, 606 lines,
`/scratch2/diogoneiss/trident-2026-12-10-new-tables-k-seeds-h/read.out`, copied unedited below. The H of E219's 48
cells is first printed here.

**Calls, by the rule fixed above (three blocks, never one):**

| Block | Variants | Win / neither / loss | Call | Distance to the thresholds | E216's call, same block, E201's seeds (beside, not merged) |
|---|---|---|---|---|---|
| Tables of E197 | 12 | 1 / 3 / 8 | refuted | 4 losses past the refuted line | refuted |
| Tables of E198 | 12 | 7 / 4 / 1 | supported | at both edges: the minimum 7 wins, the maximum 1 loss | supported |
| Tables of E200 | 24 | 11 / 6 / 7 | mixed | one loss short of refuted; 2 wins and 4 losses from supported | mixed |

- **What each call means, as written before the first cell:** on E198's tables, on the K studies' own seeds, the
  deployable decoder is ahead of the simple imputers even when they are tuned with an oracle (ADR 0022); on E197's
  tables it is not (nothing here says why, and no K is set beside it); on E200's tables no reading. What E216's and
  these calls say together is the thesis sentence (T75), which is the user's.
- **Not a replication and not a clean second readout.** The 144 runs mix three kinds (by the units and the store's
  host tags): E197's tables 12 second readouts (E219, seed 6237 on gorgona8) and 24 fresh on medusa1; E198's tables 12
  and 24; E200's tables 57 and 15. On the 63 fresh cells the bar is medusa1's own computation and the tuned bar is
  the K study's file (Departure g); the fold match held on all 144.
- **Seed and machine are confounded inside each block.** The verdict needs every seed to agree in sign, so a machine
  effect could turn a "better" into "none"; no cause is given.
- **Beside, no call:** over the 48 variants win 19 / neither 13 / loss 16. A diagnostic run against E216's printout
  to rule out a mislabelled read: the per-variant decoder means differ on all 48 variants (other seeds), and the
  per-variant labels (win, neither, loss) are the same on 46 of 48. Nothing is pooled or differenced.
- **Against the K studies' calls (call words only, no H − K):** the same word on all three blocks (E197 refuted, E198
  supported, E200 mixed).
- **The expectation:** E197's tables refuted (about 85) held; E200's mixed (about 60) held; E198's tables stayed
  supported, which the lead had put a little below mixed (40 against 45). The hypothesis held on two blocks and
  failed on E198's.
- No ADR or default change.

<details><summary>Printout (unedited)</summary>

```
  wall-robot-navigation_60nan s6237: finetune_seconds per fold 171 to 190
  climate-model-simulation-crashes_60nan s6237: finetune_seconds per fold 20 to 24
  climate-model-simulation-crashes_20nan s6237: finetune_seconds per fold 22 to 23
  wall-robot-navigation_80nan s6237: finetune_seconds per fold 157 to 187
  tic-tac-toe_40nan s6237: finetune_seconds per fold 20 to 22
  climate-model-simulation-crashes_40nan s6237: finetune_seconds per fold 22 to 25
  wall-robot-navigation_40nan s6237: finetune_seconds per fold 174 to 189
  climate-model-simulation-crashes_80nan s6237: finetune_seconds per fold 19 to 25
  tic-tac-toe_60nan s6237: finetune_seconds per fold 18 to 22
  wall-robot-navigation_20nan s6237: finetune_seconds per fold 175 to 189
  tic-tac-toe_20nan s6237: finetune_seconds per fold 20 to 22
  tic-tac-toe_80nan s6237: finetune_seconds per fold 20 to 24
  splice_40nan s7025: finetune_seconds per fold 54 to 56
  texture_80nan s7025: finetune_seconds per fold 53 to 67
  churn_40nan s7025: finetune_seconds per fold 33 to 41
  wdbc_80nan s7025: finetune_seconds per fold 8 to 9
  segment_80nan s8126: finetune_seconds per fold 18 to 21
  steel-plates-fault_20nan s7025: finetune_seconds per fold 20 to 21
  wdbc_20nan s7025: finetune_seconds per fold 7 to 8
  diabetes_80nan s7025: finetune_seconds per fold 7 to 8
  cmc_20nan s8126: finetune_seconds per fold 10 to 12
  splice_20nan s7025: finetune_seconds per fold 56 to 60
  texture_20nan s7025: finetune_seconds per fold 52 to 66
  churn_80nan s7025: finetune_seconds per fold 36 to 48
  cmc_60nan s8126: finetune_seconds per fold 11 to 12
  mfeat-zernike_20nan s8126: finetune_seconds per fold 22 to 23
  wdbc_60nan s7025: finetune_seconds per fold 8 to 9
  diabetes_40nan s7025: finetune_seconds per fold 6 to 9
  segment_40nan s8126: finetune_seconds per fold 16 to 21
  diabetes_20nan s7025: finetune_seconds per fold 7 to 7
  splice_60nan s7025: finetune_seconds per fold 54 to 56
  texture_60nan s7025: finetune_seconds per fold 53 to 75
  churn_20nan s7025: finetune_seconds per fold 33 to 43
  steel-plates-fault_60nan s7025: finetune_seconds per fold 16 to 18
  cmc_80nan s8126: finetune_seconds per fold 11 to 12
  wdbc_40nan s7025: finetune_seconds per fold 8 to 11
  mfeat-zernike_80nan s8126: finetune_seconds per fold 28 to 33
  segment_20nan s8126: finetune_seconds per fold 16 to 17
  cmc_40nan s8126: finetune_seconds per fold 10 to 12
  splice_80nan s7025: finetune_seconds per fold 44 to 66
  texture_40nan s7025: finetune_seconds per fold 55 to 68
  churn_60nan s7025: finetune_seconds per fold 34 to 44
  steel-plates-fault_80nan s7025: finetune_seconds per fold 18 to 21
  mfeat-zernike_40nan s8126: finetune_seconds per fold 22 to 24
  mfeat-zernike_60nan s8126: finetune_seconds per fold 23 to 25
  steel-plates-fault_40nan s7025: finetune_seconds per fold 16 to 18
  diabetes_60nan s7025: finetune_seconds per fold 7 to 9
  segment_60nan s8126: finetune_seconds per fold 18 to 22
checks passed: 48 cells ({'gorgona8': 12, 'medusa1': 36}), 40 with numerical metrics; one finished run each, five folds, loss checkpoint and no calibration, every other recorded hyperparameter the recorded run's (DECODE_PATIENCE 0); every column the read and the gate use with no null; H, K and KC keys as report_common resolves them, with equal cell counts; no epochs_trained, no uncalibrated family; store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 48
  wall-robot-navigation_60nan s9623: finetune_seconds per fold 71 to 78
  splice_80nan s6391: finetune_seconds per fold 137 to 149
  churn_60nan s6391: finetune_seconds per fold 76 to 101
  cmc_60nan s5477: finetune_seconds per fold 21 to 22
  tic-tac-toe_40nan s9623: finetune_seconds per fold 19 to 25
  tic-tac-toe_80nan s5080: finetune_seconds per fold 13 to 14
  churn_80nan s4586: finetune_seconds per fold 40 to 71
  splice_80nan s4586: finetune_seconds per fold 44 to 84
  climate-model-simulation-crashes_20nan s5080: finetune_seconds per fold 33 to 45
  cmc_20nan s3362: finetune_seconds per fold 53 to 70
  steel-plates-fault_60nan s4586: finetune_seconds per fold 50 to 68
  diabetes_60nan s4586: finetune_seconds per fold 23 to 27
  churn_40nan s4586: finetune_seconds per fold 41 to 43
  wall-robot-navigation_40nan s5080: finetune_seconds per fold 70 to 73
  texture_40nan s6391: finetune_seconds per fold 146 to 183
  steel-plates-fault_80nan s6391: finetune_seconds per fold 45 to 54
  segment_80nan s3362: finetune_seconds per fold 30 to 38
  climate-model-simulation-crashes_80nan s5080: finetune_seconds per fold 20 to 23
  tic-tac-toe_40nan s5080: finetune_seconds per fold 14 to 16
  texture_20nan s4586: finetune_seconds per fold 68 to 170
  segment_60nan s5477: finetune_seconds per fold 53 to 105
  cmc_20nan s5477: finetune_seconds per fold 30 to 53
  steel-plates-fault_20nan s4586: finetune_seconds per fold 46 to 64
  diabetes_60nan s6391: finetune_seconds per fold 8 to 10
  wall-robot-navigation_80nan s9623: finetune_seconds per fold 74 to 79
  wall-robot-navigation_40nan s9623: finetune_seconds per fold 66 to 79
  texture_80nan s6391: finetune_seconds per fold 140 to 160
  mfeat-zernike_40nan s5477: finetune_seconds per fold 79 to 95
  climate-model-simulation-crashes_60nan s9623: finetune_seconds per fold 20 to 23
  climate-model-simulation-crashes_60nan s5080: finetune_seconds per fold 21 to 25
  mfeat-zernike_80nan s5477: finetune_seconds per fold 76 to 120
  segment_20nan s3362: finetune_seconds per fold 63 to 88
  climate-model-simulation-crashes_40nan s9623: finetune_seconds per fold 42 to 66
  climate-model-simulation-crashes_20nan s9623: finetune_seconds per fold 37 to 50
  steel-plates-fault_20nan s6391: finetune_seconds per fold 17 to 21
  wdbc_80nan s6391: finetune_seconds per fold 33 to 45
  wall-robot-navigation_80nan s5080: finetune_seconds per fold 72 to 83
  wall-robot-navigation_20nan s9623: finetune_seconds per fold 69 to 78
  churn_80nan s6391: finetune_seconds per fold 77 to 101
  mfeat-zernike_40nan s3362: finetune_seconds per fold 74 to 79
  segment_80nan s5477: finetune_seconds per fold 34 to 41
  tic-tac-toe_80nan s9623: finetune_seconds per fold 14 to 16
  mfeat-zernike_80nan s3362: finetune_seconds per fold 70 to 80
  splice_60nan s4586: finetune_seconds per fold 43 to 58
  climate-model-simulation-crashes_40nan s5080: finetune_seconds per fold 39 to 55
  wdbc_20nan s4586: finetune_seconds per fold 25 to 53
  steel-plates-fault_60nan s6391: finetune_seconds per fold 57 to 88
  wdbc_80nan s4586: finetune_seconds per fold 31 to 38
  wall-robot-navigation_20nan s5080: finetune_seconds per fold 64 to 86
  texture_60nan s6391: finetune_seconds per fold 145 to 168
  churn_20nan s6391: finetune_seconds per fold 67 to 79
  mfeat-zernike_20nan s5477: finetune_seconds per fold 73 to 109
  splice_20nan s6391: finetune_seconds per fold 33 to 79
  mfeat-zernike_60nan s5477: finetune_seconds per fold 119 to 164
  segment_40nan s5477: finetune_seconds per fold 77 to 97
  segment_60nan s3362: finetune_seconds per fold 76 to 87
  cmc_40nan s3362: finetune_seconds per fold 23 to 49
  diabetes_20nan s4586: finetune_seconds per fold 21 to 33
  steel-plates-fault_40nan s4586: finetune_seconds per fold 47 to 62
  diabetes_40nan s4586: finetune_seconds per fold 22 to 27
  wall-robot-navigation_60nan s5080: finetune_seconds per fold 66 to 90
  texture_40nan s4586: finetune_seconds per fold 121 to 134
  texture_80nan s4586: finetune_seconds per fold 131 to 163
  mfeat-zernike_20nan s3362: finetune_seconds per fold 72 to 96
  tic-tac-toe_20nan s5080: finetune_seconds per fold 14 to 17
  climate-model-simulation-crashes_80nan s9623: finetune_seconds per fold 22 to 23
  segment_40nan s3362: finetune_seconds per fold 33 to 38
  churn_20nan s4586: finetune_seconds per fold 43 to 61
  cmc_40nan s5477: finetune_seconds per fold 36 to 62
  diabetes_20nan s6391: finetune_seconds per fold 28 to 40
  steel-plates-fault_40nan s6391: finetune_seconds per fold 50 to 62
  diabetes_40nan s6391: finetune_seconds per fold 21 to 22
  splice_60nan s6391: finetune_seconds per fold 165 to 182
  texture_60nan s4586: finetune_seconds per fold 145 to 170
  cmc_60nan s3362: finetune_seconds per fold 27 to 31
  cmc_80nan s5477: finetune_seconds per fold 19 to 22
  splice_20nan s4586: finetune_seconds per fold 33 to 56
  mfeat-zernike_60nan s3362: finetune_seconds per fold 80 to 121
  tic-tac-toe_60nan s9623: finetune_seconds per fold 35 to 48
  churn_60nan s4586: finetune_seconds per fold 81 to 137
  wdbc_60nan s4586: finetune_seconds per fold 39 to 44
  wdbc_20nan s6391: finetune_seconds per fold 25 to 32
  wdbc_40nan s6391: finetune_seconds per fold 8 to 47
  diabetes_80nan s6391: finetune_seconds per fold 12 to 26
  splice_40nan s6391: finetune_seconds per fold 185 to 203
  texture_20nan s6391: finetune_seconds per fold 148 to 179
  churn_40nan s6391: finetune_seconds per fold 68 to 73
  cmc_80nan s3362: finetune_seconds per fold 20 to 23
  splice_40nan s4586: finetune_seconds per fold 30 to 58
  tic-tac-toe_20nan s9623: finetune_seconds per fold 34 to 47
  tic-tac-toe_60nan s5080: finetune_seconds per fold 35 to 48
  segment_20nan s5477: finetune_seconds per fold 67 to 96
  wdbc_60nan s6391: finetune_seconds per fold 25 to 36
  steel-plates-fault_80nan s4586: finetune_seconds per fold 20 to 24
  wdbc_40nan s4586: finetune_seconds per fold 19 to 40
  diabetes_80nan s4586: finetune_seconds per fold 15 to 31
checks passed: 96 cells ({'gorgona8': 0, 'medusa1': 96}), 80 with numerical metrics; one finished run each, five folds, loss checkpoint and no calibration, every other recorded hyperparameter the recorded run's (DECODE_PATIENCE 0); every column the read and the gate use with no null; H, K and KC keys as report_common resolves them, with equal cell counts; no epochs_trained, no uncalibrated family; store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 96
tuned-bar files: 144 of 144 present, five folds, on the recorded K runs' folds and on the 144 found H cells' folds by the mean fill's scores; under ['/scratch2/diogoneiss/trident-2026-11-30-new-tables/tuned_bar', '/scratch2/diogoneiss/trident-2026-12-01-new-tables-2/tuned_bar', '/scratch2/diogoneiss/trident-2026-12-01-new-tables-3/tuned_bar']

=== the tables of E197 at H, E197's K seeds [6237, 5080, 9623]: 12 variants ===
climate-model-simulation-crashes_20nan: decoder 1.0059 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0059 [+0.0028, +0.0091], by seed +0.0059, +0.0050, +0.0069 -> worse
  decoder - tuned bar (1.0000): +0.0059 [+0.0028, +0.0091], by seed +0.0059, +0.0050, +0.0069 -> worse
  decoder - strong tier (beside), best by run ['ice'] (1.0005): +0.0054 [+0.0023, +0.0085], by seed +0.0053, +0.0046, +0.0063 -> worse
  mean impute_score: mean_mode 1.0000, ice 1.0005, decoder 1.0059, condexp 1.0400, missforest 1.0416, knn10 1.0628, knn5 1.1080, lgbm 1.1124, hgb 1.1147, softimpute 1.5277
  mean rmse_num_z: mean_mode 0.9923, ice 0.9929, decoder 0.9982, condexp 1.0320, missforest 1.0334, knn10 1.0546, knn5 1.0997, lgbm 1.1037, hgb 1.1059, softimpute 1.5160
  mean mae_num_z: mean_mode 0.8547, ice 0.8548, decoder 0.8588, condexp 0.8837, missforest 0.8857, knn10 0.8967, knn5 0.9268, lgbm 0.9330, hgb 0.9385, softimpute 1.2412
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0059 [+0.0028, +0.0091], by seed +0.0059, +0.0050, +0.0069 -> worse
climate-model-simulation-crashes_40nan: decoder 1.0071 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0071 [+0.0038, +0.0103], by seed +0.0113, +0.0041, +0.0059 -> worse
  decoder - tuned bar (1.0000): +0.0071 [+0.0038, +0.0103], by seed +0.0113, +0.0041, +0.0059 -> worse
  decoder - strong tier (beside), best by run ['ice'] (1.0065): +0.0005 [-0.0058, +0.0069], by seed +0.0065, -0.0013, -0.0035 -> equivalent
  mean impute_score: mean_mode 1.0000, ice 1.0065, decoder 1.0071, condexp 1.0476, knn10 1.0552, missforest 1.0730, knn5 1.1069, lgbm 1.1184, hgb 1.1184, softimpute 1.3351
  mean rmse_num_z: mean_mode 0.9858, ice 0.9922, decoder 0.9928, condexp 1.0327, knn10 1.0402, missforest 1.0577, knn5 1.0911, lgbm 1.1024, hgb 1.1025, softimpute 1.3158
  mean mae_num_z: mean_mode 0.8504, ice 0.8550, decoder 0.8553, condexp 0.8844, knn10 0.8868, missforest 0.8992, knn5 0.9175, hgb 0.9282, lgbm 0.9287, softimpute 1.0785
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0071 [+0.0038, +0.0103], by seed +0.0113, +0.0041, +0.0059 -> worse
climate-model-simulation-crashes_60nan: decoder 1.0287 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0287 [+0.0066, +0.0508], by seed +0.0405, +0.0366, +0.0089 -> worse
  decoder - tuned bar (1.0000): +0.0287 [+0.0066, +0.0508], by seed +0.0405, +0.0366, +0.0089 -> worse
  decoder - strong tier (beside), best by run ['ice'] (1.0180): +0.0107 [-0.0121, +0.0335], by seed +0.0215, +0.0216, -0.0110 -> none
  mean impute_score: mean_mode 1.0000, ice 1.0180, decoder 1.0287, knn10 1.0456, condexp 1.0815, knn5 1.0981, missforest 1.1366, hgb 1.1420, lgbm 1.1423, softimpute 1.2354
  mean rmse_num_z: mean_mode 0.9984, ice 1.0163, decoder 1.0270, knn10 1.0439, condexp 1.0797, knn5 1.0963, missforest 1.1347, hgb 1.1401, lgbm 1.1403, softimpute 1.2333
  mean mae_num_z: mean_mode 0.8628, ice 0.8733, decoder 0.8810, knn10 0.8916, condexp 0.9143, knn5 0.9259, missforest 0.9511, hgb 0.9528, lgbm 0.9532, softimpute 1.0151
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0287 [+0.0066, +0.0508], by seed +0.0405, +0.0366, +0.0089 -> worse
climate-model-simulation-crashes_80nan: decoder 1.0274 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0274 [+0.0131, +0.0417], by seed +0.0139, +0.0420, +0.0263 -> worse
  decoder - tuned bar (1.0000): +0.0274 [+0.0131, +0.0417], by seed +0.0139, +0.0420, +0.0263 -> worse
  decoder - strong tier (beside), best by run ['ice'] (1.0756): -0.0482 [-0.0711, -0.0252], by seed -0.0501, -0.0329, -0.0616 -> better
  mean impute_score: mean_mode 1.0000, decoder 1.0274, knn10 1.0437, ice 1.0756, knn5 1.0942, condexp 1.1086, lgbm 1.1148, hgb 1.1180, softimpute 1.1646, missforest 1.1993
  mean rmse_num_z: mean_mode 1.0020, decoder 1.0295, knn10 1.0458, ice 1.0777, knn5 1.0963, condexp 1.1108, lgbm 1.1170, hgb 1.1202, softimpute 1.1669, missforest 1.2016
  mean mae_num_z: mean_mode 0.8642, decoder 0.8815, knn10 0.8923, ice 0.9106, knn5 0.9247, condexp 0.9312, lgbm 0.9362, hgb 0.9392, softimpute 0.9694, missforest 0.9949
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0274 [+0.0131, +0.0417], by seed +0.0139, +0.0420, +0.0263 -> worse
wall-robot-navigation_20nan: decoder 0.6144 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.6072): +0.0072 [+0.0028, +0.0117], by seed +0.0052, +0.0040, +0.0125 -> worse
  decoder - tuned bar (0.5988): +0.0156 [+0.0123, +0.0190], by seed +0.0166, +0.0128, +0.0175 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.5968): +0.0176 [+0.0122, +0.0230], by seed +0.0197, +0.0132, +0.0198 -> worse
  mean impute_score: missforest 0.5968, lgbm 0.6075, hgb 0.6090, decoder 0.6144, knn5 0.6588, knn10 0.6678, condexp 0.8146, ice 0.8192, mean_mode 1.0000, softimpute 1.0402
  mean rmse_num_z: missforest 0.5934, lgbm 0.6040, hgb 0.6055, decoder 0.6109, knn5 0.6550, knn10 0.6640, condexp 0.8100, ice 0.8145, mean_mode 0.9944, softimpute 1.0342
  mean mae_num_z: missforest 0.3189, decoder 0.3248, knn5 0.3324, lgbm 0.3369, hgb 0.3375, knn10 0.3662, condexp 0.5501, ice 0.5515, mean_mode 0.7446, softimpute 0.7526
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.6001): +0.0143 [+0.0110, +0.0177], by seed +0.0134, +0.0122, +0.0175 -> worse
wall-robot-navigation_40nan: decoder 0.6714 over 15 folds
  decoder - bar, best by run ['knn5'] (0.6636): +0.0078 [+0.0033, +0.0122], by seed +0.0052, +0.0095, +0.0086 -> worse
  decoder - tuned bar (0.6652): +0.0062 [+0.0014, +0.0110], by seed +0.0052, +0.0073, +0.0060 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.6851): -0.0137 [-0.0175, -0.0099], by seed -0.0141, -0.0114, -0.0157 -> better
  mean impute_score: knn5 0.6636, decoder 0.6714, knn10 0.6722, hgb 0.6805, lgbm 0.6809, missforest 0.6851, condexp 0.8416, ice 0.9225, mean_mode 1.0000, softimpute 1.1331
  mean rmse_num_z: knn5 0.6618, decoder 0.6695, knn10 0.6703, hgb 0.6786, lgbm 0.6790, missforest 0.6832, condexp 0.8393, ice 0.9199, mean_mode 0.9972, softimpute 1.1299
  mean mae_num_z: knn5 0.3564, decoder 0.3767, knn10 0.3910, missforest 0.3985, lgbm 0.4149, hgb 0.4152, condexp 0.5782, ice 0.6431, mean_mode 0.7473, softimpute 0.8172
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.6689): +0.0025 [-0.0028, +0.0077], by seed +0.0006, +0.0043, +0.0025 -> none
wall-robot-navigation_60nan: decoder 0.7771 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.7808): -0.0037 [-0.0088, +0.0014], by seed -0.0120, -0.0021, +0.0029 -> none
  decoder - tuned bar (0.7763): +0.0007 [-0.0042, +0.0056], by seed -0.0064, +0.0017, +0.0069 -> equivalent
  decoder - strong tier (beside), best by run ['missforest'] (0.8436): -0.0665 [-0.0778, -0.0552], by seed -0.0795, -0.0626, -0.0574 -> better
  mean impute_score: decoder 0.7771, lgbm 0.7808, hgb 0.7819, knn10 0.8195, missforest 0.8436, condexp 0.8783, knn5 0.8800, ice 0.9207, softimpute 0.9973, mean_mode 1.0000
  mean rmse_num_z: decoder 0.7776, lgbm 0.7813, hgb 0.7824, knn10 0.8201, missforest 0.8441, condexp 0.8789, knn5 0.8806, ice 0.9213, softimpute 0.9980, mean_mode 1.0007
  mean mae_num_z: decoder 0.4734, lgbm 0.5142, hgb 0.5151, missforest 0.5260, knn10 0.5559, knn5 0.5924, condexp 0.6158, ice 0.6483, softimpute 0.7188, mean_mode 0.7463
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.7799): -0.0029 [-0.0077, +0.0019], by seed -0.0101, -0.0011, +0.0026 -> equivalent
wall-robot-navigation_80nan: decoder 0.9256 over 15 folds
  decoder - bar, best by run ['hgb'] (0.9278): -0.0023 [-0.0067, +0.0022], by seed +0.0006, -0.0028, -0.0045 -> equivalent
  decoder - tuned bar (0.8981): +0.0275 [+0.0232, +0.0318], by seed +0.0312, +0.0250, +0.0262 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (0.9383): -0.0127 [-0.0172, -0.0082], by seed -0.0091, -0.0154, -0.0136 -> better
  mean impute_score: decoder 0.9256, hgb 0.9278, lgbm 0.9297, condexp 0.9383, knn10 0.9388, knn5 0.9829, ice 0.9901, softimpute 0.9905, mean_mode 1.0000, missforest 1.0127
  mean rmse_num_z: decoder 0.9308, hgb 0.9331, lgbm 0.9349, condexp 0.9436, knn10 0.9441, knn5 0.9885, ice 0.9957, softimpute 0.9961, mean_mode 1.0057, missforest 1.0184
  mean mae_num_z: decoder 0.6449, hgb 0.6577, lgbm 0.6600, knn10 0.6683, missforest 0.6768, condexp 0.6774, knn5 0.6949, softimpute 0.7268, ice 0.7320, mean_mode 0.7482
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.9010): +0.0245 [+0.0196, +0.0295], by seed +0.0296, +0.0201, +0.0240 -> worse
tic-tac-toe_20nan: decoder 0.7309 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.8403): -0.1094 [-0.1328, -0.0861], by seed -0.0946, -0.1181, -0.1157 -> better
  decoder - tuned bar (0.7842): -0.0533 [-0.0773, -0.0293], by seed -0.0738, -0.0524, -0.0337 -> better
  decoder - strong tier (beside), best by run ['ice'] (0.7668): -0.0359 [-0.0612, -0.0106], by seed -0.0373, -0.0414, -0.0291 -> better
  mean impute_score: decoder 0.7309, ice 0.7668, lgbm 0.8513, hgb 0.8573, knn10 0.9556, missforest 0.9578, condexp 1.0000, mean_mode 1.0000, softimpute 1.0000, knn5 1.0543
  mean acc_cat: knn5 0.3773, mean_mode 0.4080, condexp 0.4080, softimpute 0.4080, missforest 0.4340, knn10 0.4354, hgb 0.4934, lgbm 0.4970, ice 0.5463, decoder 0.5682
  mean macro_f1_cat: mean_mode 0.1916, condexp 0.1916, softimpute 0.1916, knn5 0.3543, missforest 0.3724, knn10 0.3851, hgb 0.4406, lgbm 0.4435, decoder 0.4499, ice 0.4689
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.7754): -0.0446 [-0.0637, -0.0254], by seed -0.0395, -0.0524, -0.0419 -> better
tic-tac-toe_40nan: decoder 0.8798 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.9434): -0.0636 [-0.0909, -0.0364], by seed -0.0743, -0.0382, -0.0783 -> better
  decoder - tuned bar (0.8886): -0.0089 [-0.0274, +0.0097], by seed -0.0314, +0.0047, +0.0000 -> none
  decoder - strong tier (beside), best by run ['ice'] (0.9344): -0.0547 [-0.0767, -0.0327], by seed -0.0684, -0.0593, -0.0363 -> better
  mean impute_score: decoder 0.8798, ice 0.9344, lgbm 0.9480, hgb 0.9540, condexp 1.0000, mean_mode 1.0000, softimpute 1.0000, missforest 1.0092, knn10 1.0095, knn5 1.0798
  mean acc_cat: knn5 0.3708, knn10 0.4116, missforest 0.4119, mean_mode 0.4169, condexp 0.4169, softimpute 0.4169, hgb 0.4439, lgbm 0.4474, ice 0.4554, decoder 0.4871
  mean macro_f1_cat: mean_mode 0.1953, condexp 0.1953, softimpute 0.1953, missforest 0.3409, knn5 0.3504, knn10 0.3637, decoder 0.3755, hgb 0.3978, ice 0.3985, lgbm 0.3986
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.8959): -0.0162 [-0.0352, +0.0029], by seed -0.0192, -0.0293, +0.0000 -> none
tic-tac-toe_60nan: decoder 0.9735 over 15 folds
  decoder - bar, best by run ['lgbm', 'mean_mode'] (0.9958): -0.0223 [-0.0488, +0.0042], by seed -0.0264, -0.0123, -0.0283 -> none
  decoder - tuned bar (0.9645): +0.0090 [-0.0121, +0.0301], by seed +0.0118, +0.0182, -0.0030 -> none
  decoder - strong tier (beside), best by run ['condexp'] (1.0000): -0.0265 [-0.0535, +0.0005], by seed -0.0389, -0.0123, -0.0283 -> none
  mean impute_score: decoder 0.9735, mean_mode 1.0000, condexp 1.0000, softimpute 1.0000, lgbm 1.0098, ice 1.0250, hgb 1.0320, missforest 1.0330, knn10 1.0365, knn5 1.0913
  mean acc_cat: knn5 0.3625, knn10 0.3945, missforest 0.3963, hgb 0.3970, ice 0.4012, lgbm 0.4102, condexp 0.4152, mean_mode 0.4152, softimpute 0.4152, decoder 0.4313
  mean macro_f1_cat: mean_mode 0.1946, condexp 0.1946, softimpute 0.1946, missforest 0.3043, decoder 0.3317, ice 0.3422, knn5 0.3431, knn10 0.3498, hgb 0.3551, lgbm 0.3638
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9803): -0.0068 [-0.0319, +0.0183], by seed -0.0083, +0.0071, -0.0192 -> none
tic-tac-toe_80nan: decoder 1.0372 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0372 [+0.0192, +0.0551], by seed +0.0506, +0.0362, +0.0247 -> worse
  decoder - tuned bar (1.0000): +0.0372 [+0.0192, +0.0551], by seed +0.0506, +0.0362, +0.0247 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (1.0000): +0.0372 [+0.0192, +0.0551], by seed +0.0506, +0.0362, +0.0247 -> worse
  mean impute_score: mean_mode 1.0000, condexp 1.0000, softimpute 1.0000, lgbm 1.0183, decoder 1.0372, missforest 1.0388, knn10 1.0398, ice 1.0518, hgb 1.0664, knn5 1.0760
  mean acc_cat: knn5 0.3667, hgb 0.3724, ice 0.3808, knn10 0.3879, missforest 0.3884, decoder 0.3895, lgbm 0.4006, mean_mode 0.4112, condexp 0.4112, softimpute 0.4112
  mean macro_f1_cat: mean_mode 0.1935, condexp 0.1935, softimpute 0.1935, decoder 0.2492, missforest 0.2614, lgbm 0.2824, ice 0.2935, knn10 0.3271, hgb 0.3290, knn5 0.3316
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0372 [+0.0192, +0.0551], by seed +0.0506, +0.0362, +0.0247 -> worse
H ON THE TABLES OF E197: win 1 / neither 3 / loss 8 of 12 -> refuted

=== the tables of E198 at H, E198's K seeds [3362, 5477, 8126]: 12 variants ===
mfeat-zernike_20nan: decoder 0.2852 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.3297): -0.0445 [-0.0487, -0.0404], by seed -0.0480, -0.0429, -0.0427 -> better
  decoder - tuned bar (0.3262): -0.0410 [-0.0452, -0.0369], by seed -0.0449, -0.0393, -0.0389 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.3175): -0.0323 [-0.0366, -0.0281], by seed -0.0332, -0.0304, -0.0334 -> better
  mean impute_score: decoder 0.2852, missforest 0.3175, hgb 0.3300, lgbm 0.3301, ice 0.3473, condexp 0.3492, knn5 0.4600, softimpute 0.4635, knn10 0.4639, mean_mode 1.0000
  mean rmse_num_z: decoder 0.2826, missforest 0.3147, hgb 0.3270, lgbm 0.3271, ice 0.3441, condexp 0.3460, knn5 0.4558, softimpute 0.4594, knn10 0.4598, mean_mode 0.9911
  mean mae_num_z: decoder 0.1836, ice 0.1858, missforest 0.1895, lgbm 0.2005, hgb 0.2007, condexp 0.2298, softimpute 0.3203, knn5 0.3406, knn10 0.3458, mean_mode 0.7938
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.3259): -0.0407 [-0.0445, -0.0369], by seed -0.0442, -0.0390, -0.0389 -> better
mfeat-zernike_40nan: decoder 0.3846 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.4638): -0.0792 [-0.0832, -0.0752], by seed -0.0784, -0.0783, -0.0809 -> better
  decoder - tuned bar (0.4592): -0.0745 [-0.0785, -0.0706], by seed -0.0737, -0.0741, -0.0758 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.4136): -0.0290 [-0.0327, -0.0253], by seed -0.0284, -0.0285, -0.0301 -> better
  mean impute_score: decoder 0.3846, missforest 0.4136, ice 0.4624, lgbm 0.4638, hgb 0.4643, condexp 0.4706, knn10 0.5353, knn5 0.5376, softimpute 0.5426, mean_mode 1.0000
  mean rmse_num_z: decoder 0.3838, missforest 0.4127, ice 0.4613, lgbm 0.4628, hgb 0.4632, condexp 0.4696, knn10 0.5342, knn5 0.5365, softimpute 0.5414, mean_mode 0.9978
  mean mae_num_z: decoder 0.2556, missforest 0.2587, ice 0.2851, lgbm 0.3076, hgb 0.3080, condexp 0.3316, softimpute 0.3632, knn5 0.3974, knn10 0.3990, mean_mode 0.7957
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.4599): -0.0752 [-0.0793, -0.0711], by seed -0.0736, -0.0757, -0.0763 -> better
mfeat-zernike_60nan: decoder 0.5416 over 15 folds
  decoder - bar, best by run ['hgb'] (0.6238): -0.0822 [-0.0864, -0.0779], by seed -0.0836, -0.0814, -0.0816 -> better
  decoder - tuned bar (0.6192): -0.0776 [-0.0819, -0.0734], by seed -0.0789, -0.0767, -0.0774 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.5553): -0.0137 [-0.0194, -0.0079], by seed -0.0134, -0.0129, -0.0147 -> better
  mean impute_score: decoder 0.5416, missforest 0.5553, condexp 0.5921, hgb 0.6238, lgbm 0.6243, ice 0.6588, knn10 0.7412, softimpute 0.7512, knn5 0.7818, mean_mode 1.0000
  mean rmse_num_z: decoder 0.5452, missforest 0.5589, condexp 0.5960, hgb 0.6279, lgbm 0.6285, ice 0.6632, knn10 0.7462, softimpute 0.7562, knn5 0.7870, mean_mode 1.0067
  mean mae_num_z: missforest 0.3723, decoder 0.3809, condexp 0.4369, hgb 0.4491, lgbm 0.4498, ice 0.4816, softimpute 0.4920, knn10 0.5602, knn5 0.5887, mean_mode 0.8036
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.6224): -0.0808 [-0.0862, -0.0754], by seed -0.0831, -0.0796, -0.0798 -> better
mfeat-zernike_80nan: decoder 0.8013 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.8641): -0.0628 [-0.0664, -0.0593], by seed -0.0636, -0.0637, -0.0612 -> better
  decoder - tuned bar (0.8390): -0.0377 [-0.0409, -0.0346], by seed -0.0389, -0.0382, -0.0361 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.7598): +0.0414 [+0.0387, +0.0441], by seed +0.0406, +0.0411, +0.0426 -> worse
  mean impute_score: condexp 0.7598, missforest 0.7833, decoder 0.8013, softimpute 0.8591, hgb 0.8642, lgbm 0.8647, ice 0.9444, knn10 0.9584, mean_mode 1.0000, knn5 1.0120
  mean rmse_num_z: condexp 0.7567, missforest 0.7800, decoder 0.7979, softimpute 0.8555, hgb 0.8606, lgbm 0.8611, ice 0.9405, knn10 0.9544, mean_mode 0.9958, knn5 1.0077
  mean mae_num_z: missforest 0.5646, condexp 0.5788, decoder 0.6018, softimpute 0.6402, hgb 0.6591, lgbm 0.6595, ice 0.7406, knn10 0.7450, knn5 0.7856, mean_mode 0.7962
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.8443): -0.0430 [-0.0476, -0.0384], by seed -0.0413, -0.0441, -0.0435 -> better
segment_20nan: decoder 0.5522 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.5600): -0.0078 [-0.0363, +0.0207], by seed -0.0293, +0.0187, -0.0129 -> none
  decoder - tuned bar (0.5555): -0.0033 [-0.0268, +0.0203], by seed -0.0153, +0.0197, -0.0142 -> none
  decoder - strong tier (beside), best by run ['missforest'] (0.5448): +0.0074 [-0.0205, +0.0353], by seed -0.0156, +0.0331, +0.0047 -> none
  mean impute_score: missforest 0.5448, decoder 0.5522, lgbm 0.5617, hgb 0.5642, knn5 0.6139, knn10 0.6221, ice 0.6407, condexp 0.6549, softimpute 0.8289, mean_mode 1.0000
  mean rmse_num_z: missforest 0.5803, decoder 0.5863, lgbm 0.5978, hgb 0.6010, knn5 0.6575, knn10 0.6666, ice 0.6798, condexp 0.6955, softimpute 0.8759, mean_mode 1.0602
  mean mae_num_z: missforest 0.1783, lgbm 0.2014, hgb 0.2022, knn5 0.2071, decoder 0.2116, knn10 0.2159, ice 0.2657, condexp 0.3028, softimpute 0.4163, mean_mode 0.6532
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.5638): -0.0116 [-0.0444, +0.0212], by seed -0.0375, +0.0153, -0.0126 -> none
segment_40nan: decoder 0.5518 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.5964): -0.0446 [-0.0622, -0.0271], by seed -0.0525, -0.0319, -0.0495 -> better
  decoder - tuned bar (0.5889): -0.0371 [-0.0535, -0.0207], by seed -0.0502, -0.0260, -0.0352 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.5299): +0.0219 [+0.0088, +0.0350], by seed +0.0086, +0.0320, +0.0251 -> worse
  mean impute_score: missforest 0.5299, decoder 0.5518, lgbm 0.5964, hgb 0.6000, condexp 0.6157, knn10 0.6733, ice 0.6792, knn5 0.7188, softimpute 0.8493, mean_mode 1.0000
  mean rmse_num_z: missforest 0.5085, decoder 0.5296, lgbm 0.5731, hgb 0.5765, condexp 0.5903, knn10 0.6475, ice 0.6517, knn5 0.6898, softimpute 0.8132, mean_mode 0.9584
  mean mae_num_z: missforest 0.1908, decoder 0.2199, lgbm 0.2357, hgb 0.2368, knn10 0.3049, ice 0.3074, condexp 0.3102, knn5 0.3383, softimpute 0.4151, mean_mode 0.6250
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.6045): -0.0527 [-0.0769, -0.0285], by seed -0.0600, -0.0428, -0.0554 -> better
segment_60nan: decoder 0.6704 over 15 folds
  decoder - bar, best by run ['hgb'] (0.7085): -0.0381 [-0.0592, -0.0170], by seed -0.0368, -0.0473, -0.0301 -> better
  decoder - tuned bar (0.7048): -0.0344 [-0.0552, -0.0136], by seed -0.0266, -0.0480, -0.0284 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6852): -0.0148 [-0.0443, +0.0148], by seed -0.0074, -0.0286, -0.0083 -> none
  mean impute_score: decoder 0.6704, missforest 0.6852, hgb 0.7085, condexp 0.7095, lgbm 0.7106, ice 0.7543, softimpute 0.8445, knn10 0.9768, mean_mode 1.0000, knn5 1.0385
  mean rmse_num_z: decoder 0.6780, missforest 0.6919, condexp 0.7158, hgb 0.7168, lgbm 0.7189, ice 0.7612, softimpute 0.8511, knn10 0.9838, mean_mode 1.0069, knn5 1.0448
  mean mae_num_z: missforest 0.2856, decoder 0.2916, hgb 0.3350, lgbm 0.3366, condexp 0.3665, ice 0.3999, softimpute 0.4287, knn10 0.5897, knn5 0.6313, mean_mode 0.6346
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.7059): -0.0355 [-0.0588, -0.0122], by seed -0.0352, -0.0399, -0.0313 -> better
segment_80nan: decoder 0.8476 over 15 folds
  decoder - bar, best by run ['hgb'] (0.8791): -0.0315 [-0.0391, -0.0238], by seed -0.0301, -0.0375, -0.0267 -> better
  decoder - tuned bar (0.8639): -0.0162 [-0.0234, -0.0091], by seed -0.0121, -0.0258, -0.0108 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.8403): +0.0073 [-0.0013, +0.0159], by seed +0.0034, +0.0040, +0.0144 -> none
  mean impute_score: condexp 0.8403, decoder 0.8476, missforest 0.8624, hgb 0.8791, lgbm 0.8810, softimpute 0.8876, ice 0.9469, knn10 0.9712, mean_mode 1.0000, knn5 1.0027
  mean rmse_num_z: condexp 0.9242, decoder 0.9330, missforest 0.9465, hgb 0.9662, lgbm 0.9681, softimpute 0.9737, ice 1.0364, knn10 1.0635, mean_mode 1.0941, knn5 1.0966
  mean mae_num_z: missforest 0.4295, decoder 0.4591, condexp 0.4793, hgb 0.5083, lgbm 0.5106, softimpute 0.5304, knn10 0.5909, ice 0.6021, knn5 0.6092, mean_mode 0.6537
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.8707): -0.0231 [-0.0305, -0.0156], by seed -0.0201, -0.0249, -0.0242 -> better
cmc_20nan: decoder 0.8946 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.9575): -0.0630 [-0.0909, -0.0350], by seed -0.0795, -0.0600, -0.0494 -> better
  decoder - tuned bar (0.9080): -0.0135 [-0.0284, +0.0015], by seed -0.0141, -0.0173, -0.0090 -> none
  decoder - strong tier (beside), best by run ['ice'] (0.8954): -0.0009 [-0.0278, +0.0260], by seed -0.0141, -0.0081, +0.0195 -> none
  mean impute_score: decoder 0.8946, ice 0.8954, missforest 0.9482, lgbm 0.9575, condexp 0.9728, hgb 0.9751, softimpute 0.9786, mean_mode 1.0000, knn10 1.0092, knn5 1.0565
  mean rmse_num_z: missforest 0.8687, ice 0.8759, condexp 0.8771, decoder 0.8793, softimpute 0.9023, lgbm 0.9046, hgb 0.9076, knn10 0.9735, mean_mode 0.9997, knn5 1.0384
  mean mae_num_z: ice 0.6752, missforest 0.6781, decoder 0.6799, condexp 0.6936, lgbm 0.6971, hgb 0.7020, softimpute 0.7033, knn10 0.7807, mean_mode 0.8132, knn5 0.8286
  mean acc_cat: knn5 0.5983, knn10 0.6141, mean_mode 0.6204, condexp 0.6204, softimpute 0.6204, hgb 0.6233, lgbm 0.6316, missforest 0.6321, ice 0.6588, decoder 0.6595
  mean macro_f1_cat: mean_mode 0.2851, condexp 0.2851, softimpute 0.2851, knn10 0.4004, decoder 0.4145, knn5 0.4194, hgb 0.4311, lgbm 0.4374, missforest 0.4415, ice 0.4491
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9051): -0.0106 [-0.0305, +0.0094], by seed -0.0121, -0.0137, -0.0058 -> none
cmc_40nan: decoder 0.9395 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): -0.0605 [-0.0773, -0.0437], by seed -0.0625, -0.0604, -0.0586 -> better
  decoder - tuned bar (0.9321): +0.0074 [-0.0146, +0.0293], by seed +0.0070, +0.0057, +0.0095 -> none
  decoder - strong tier (beside), best by run ['condexp', 'ice'] (0.9795): -0.0400 [-0.0556, -0.0244], by seed -0.0433, -0.0373, -0.0393 -> better
  mean impute_score: decoder 0.9395, condexp 0.9807, softimpute 0.9856, ice 0.9858, mean_mode 1.0000, hgb 1.0162, knn10 1.0168, lgbm 1.0192, missforest 1.0248, knn5 1.0788
  mean rmse_num_z: decoder 0.9376, condexp 0.9481, missforest 0.9637, softimpute 0.9711, lgbm 0.9798, hgb 0.9866, ice 1.0078, mean_mode 1.0378, knn10 1.0574, knn5 1.1120
  mean mae_num_z: decoder 0.7256, condexp 0.7339, missforest 0.7471, softimpute 0.7482, lgbm 0.7520, hgb 0.7562, ice 0.7783, knn10 0.8291, mean_mode 0.8327, knn5 0.8759
  mean acc_cat: knn5 0.6002, missforest 0.6107, lgbm 0.6151, hgb 0.6173, knn10 0.6242, mean_mode 0.6299, condexp 0.6299, softimpute 0.6299, ice 0.6339, decoder 0.6487
  mean macro_f1_cat: mean_mode 0.2864, condexp 0.2864, softimpute 0.2864, knn10 0.3759, knn5 0.3830, decoder 0.3914, missforest 0.3978, lgbm 0.4273, hgb 0.4314, ice 0.4341
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9430): -0.0035 [-0.0251, +0.0180], by seed +0.0045, -0.0126, -0.0025 -> none
cmc_60nan: decoder 0.9871 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): -0.0129 [-0.0340, +0.0083], by seed -0.0016, -0.0170, -0.0200 -> none
  decoder - tuned bar (0.9852): +0.0019 [-0.0183, +0.0220], by seed +0.0219, -0.0097, -0.0065 -> none
  decoder - strong tier (beside), best by run ['condexp'] (0.9868): +0.0003 [-0.0208, +0.0214], by seed +0.0117, -0.0039, -0.0070 -> none
  mean impute_score: condexp 0.9868, decoder 0.9871, softimpute 0.9923, mean_mode 1.0000, ice 1.0260, knn10 1.0343, missforest 1.0524, lgbm 1.0660, hgb 1.0746, knn5 1.1040
  mean rmse_num_z: condexp 0.9197, decoder 0.9319, softimpute 0.9436, lgbm 0.9545, missforest 0.9649, hgb 0.9750, mean_mode 0.9777, knn10 0.9961, knn5 1.0399, ice 1.0503
  mean mae_num_z: decoder 0.7320, condexp 0.7400, softimpute 0.7520, lgbm 0.7573, missforest 0.7624, hgb 0.7669, knn10 0.8002, mean_mode 0.8027, ice 0.8250, knn5 0.8279
  mean acc_cat: knn5 0.5872, hgb 0.5941, lgbm 0.5960, missforest 0.6037, knn10 0.6156, ice 0.6252, condexp 0.6297, mean_mode 0.6297, softimpute 0.6297, decoder 0.6310
  mean macro_f1_cat: mean_mode 0.2864, condexp 0.2864, softimpute 0.2864, knn5 0.3659, knn10 0.3687, lgbm 0.3921, decoder 0.3940, missforest 0.3952, hgb 0.3958, ice 0.3993
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9935): -0.0064 [-0.0291, +0.0163], by seed +0.0089, -0.0092, -0.0189 -> none
cmc_80nan: decoder 1.0407 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0407 [+0.0230, +0.0583], by seed +0.0301, +0.0353, +0.0566 -> worse
  decoder - tuned bar (1.0000): +0.0407 [+0.0230, +0.0583], by seed +0.0301, +0.0353, +0.0566 -> worse
  decoder - strong tier (beside), best by run ['condexp', 'softimpute'] (0.9917): +0.0490 [+0.0309, +0.0670], by seed +0.0382, +0.0436, +0.0652 -> worse
  mean impute_score: condexp 0.9917, softimpute 0.9919, mean_mode 1.0000, knn10 1.0361, ice 1.0374, decoder 1.0407, lgbm 1.0446, hgb 1.0544, missforest 1.0699, knn5 1.0814
  mean rmse_num_z: condexp 0.9298, softimpute 0.9305, lgbm 0.9552, mean_mode 0.9662, decoder 0.9801, hgb 0.9818, knn10 0.9878, missforest 1.0071, knn5 1.0234, ice 1.0400
  mean mae_num_z: softimpute 0.7472, condexp 0.7482, lgbm 0.7639, decoder 0.7778, mean_mode 0.7801, hgb 0.7808, missforest 0.7925, knn10 0.7937, knn5 0.8206, ice 0.8226
  mean acc_cat: knn5 0.5907, missforest 0.5945, hgb 0.5992, lgbm 0.6011, decoder 0.6057, knn10 0.6087, ice 0.6137, mean_mode 0.6237, condexp 0.6237, softimpute 0.6237
  mean macro_f1_cat: mean_mode 0.2847, condexp 0.2847, softimpute 0.2847, decoder 0.3163, knn10 0.3338, ice 0.3374, lgbm 0.3409, missforest 0.3415, knn5 0.3464, hgb 0.3547
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0407 [+0.0230, +0.0583], by seed +0.0301, +0.0353, +0.0566 -> worse
H ON THE TABLES OF E198: win 7 / neither 4 / loss 1 of 12 -> supported

=== the tables of E200 at H, E200's K seeds [6391, 4586, 7025]: 24 variants ===
diabetes_20nan: decoder 0.8848 over 15 folds
  decoder - bar, best by run ['hgb', 'knn10'] (0.9298): -0.0450 [-0.0618, -0.0281], by seed -0.0598, -0.0483, -0.0269 -> better
  decoder - tuned bar (0.8749): +0.0099 [-0.0020, +0.0218], by seed -0.0072, +0.0202, +0.0166 -> none
  decoder - strong tier (beside), best by run ['missforest'] (0.8828): +0.0020 [-0.0121, +0.0160], by seed -0.0070, +0.0107, +0.0023 -> none
  mean impute_score: missforest 0.8828, decoder 0.8848, ice 0.8883, condexp 0.8905, knn10 0.9313, hgb 0.9348, lgbm 0.9391, knn5 0.9702, mean_mode 1.0000, softimpute 1.0373
  mean rmse_num_z: missforest 0.8867, decoder 0.8885, ice 0.8919, condexp 0.8943, knn10 0.9354, hgb 0.9387, lgbm 0.9429, knn5 0.9747, mean_mode 1.0050, softimpute 1.0421
  mean mae_num_z: missforest 0.6477, decoder 0.6478, ice 0.6604, condexp 0.6661, knn10 0.6940, lgbm 0.6941, hgb 0.6943, knn5 0.7241, softimpute 0.7738, mean_mode 0.7773
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.8745): +0.0103 [+0.0006, +0.0201], by seed +0.0023, +0.0202, +0.0085 -> worse
diabetes_40nan: decoder 0.9368 over 15 folds
  decoder - bar, best by run ['knn10'] (0.9948): -0.0580 [-0.0691, -0.0468], by seed -0.0582, -0.0578, -0.0579 -> better
  decoder - tuned bar (0.9439): -0.0071 [-0.0158, +0.0016], by seed -0.0111, -0.0014, -0.0087 -> none
  decoder - strong tier (beside), best by run ['condexp'] (0.9376): -0.0008 [-0.0094, +0.0077], by seed -0.0016, +0.0041, -0.0049 -> equivalent
  mean impute_score: decoder 0.9368, condexp 0.9376, missforest 0.9469, knn10 0.9948, mean_mode 1.0000, hgb 1.0123, lgbm 1.0148, knn5 1.0471, ice 1.0835, softimpute 1.1595
  mean rmse_num_z: decoder 0.9512, condexp 0.9519, missforest 0.9611, knn10 1.0100, mean_mode 1.0154, hgb 1.0270, lgbm 1.0295, knn5 1.0627, ice 1.0993, softimpute 1.1765
  mean mae_num_z: decoder 0.6946, missforest 0.6978, condexp 0.7037, knn10 0.7520, hgb 0.7601, lgbm 0.7637, mean_mode 0.7794, knn5 0.7901, ice 0.7973, softimpute 0.8592
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9516): -0.0148 [-0.0284, -0.0012], by seed -0.0262, -0.0053, -0.0129 -> better
diabetes_60nan: decoder 0.9792 over 15 folds
  decoder - bar, best by run ['knn10'] (0.9971): -0.0179 [-0.0214, -0.0143], by seed -0.0171, -0.0204, -0.0162 -> better
  decoder - tuned bar (0.9648): +0.0144 [+0.0076, +0.0212], by seed +0.0141, +0.0129, +0.0162 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (0.9518): +0.0275 [+0.0183, +0.0367], by seed +0.0260, +0.0243, +0.0322 -> worse
  mean impute_score: condexp 0.9518, decoder 0.9792, knn10 0.9971, mean_mode 1.0000, missforest 1.0216, ice 1.0245, hgb 1.0323, lgbm 1.0329, knn5 1.0463, softimpute 1.0643
  mean rmse_num_z: condexp 0.9848, decoder 1.0129, knn10 1.0314, mean_mode 1.0347, missforest 1.0567, ice 1.0603, hgb 1.0677, lgbm 1.0683, knn5 1.0821, softimpute 1.1014
  mean mae_num_z: condexp 0.7353, decoder 0.7569, knn10 0.7760, missforest 0.7832, ice 0.7906, mean_mode 0.7912, hgb 0.7959, lgbm 0.7967, softimpute 0.8097, knn5 0.8165
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.9688): +0.0104 [+0.0034, +0.0174], by seed +0.0082, +0.0127, +0.0104 -> worse
diabetes_80nan: decoder 1.0250 over 15 folds
  decoder - bar, best by run ['knn10', 'mean_mode'] (0.9987): +0.0263 [+0.0124, +0.0403], by seed +0.0358, +0.0205, +0.0227 -> worse
  decoder - tuned bar (0.9917): +0.0333 [+0.0198, +0.0467], by seed +0.0410, +0.0292, +0.0297 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (1.0001): +0.0249 [+0.0111, +0.0388], by seed +0.0413, +0.0174, +0.0161 -> worse
  mean impute_score: knn10 0.9994, mean_mode 1.0000, condexp 1.0001, decoder 1.0250, lgbm 1.0311, hgb 1.0314, knn5 1.0318, ice 1.0455, softimpute 1.0536, missforest 1.0726
  mean rmse_num_z: knn10 1.0259, condexp 1.0266, mean_mode 1.0266, decoder 1.0517, lgbm 1.0584, hgb 1.0587, knn5 1.0590, ice 1.0731, softimpute 1.0814, missforest 1.1011
  mean mae_num_z: condexp 0.7707, knn10 0.7754, mean_mode 0.7842, hgb 0.7962, lgbm 0.7975, knn5 0.7979, decoder 0.7987, ice 0.8044, softimpute 0.8087, missforest 0.8186
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.9965): +0.0285 [+0.0147, +0.0423], by seed +0.0378, +0.0232, +0.0246 -> worse
steel-plates-fault_20nan: decoder 0.4553 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.4684): -0.0131 [-0.0225, -0.0037], by seed -0.0137, -0.0127, -0.0129 -> better
  decoder - tuned bar (0.4683): -0.0130 [-0.0213, -0.0047], by seed -0.0134, -0.0127, -0.0128 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.5010): -0.0457 [-0.0573, -0.0342], by seed -0.0482, -0.0459, -0.0430 -> better
  mean impute_score: decoder 0.4553, lgbm 0.4684, hgb 0.4691, missforest 0.5010, ice 0.5644, knn5 0.5966, knn10 0.6000, condexp 0.6116, softimpute 0.6774, mean_mode 1.0000
  mean rmse_num_z: decoder 0.5398, lgbm 0.5527, hgb 0.5533, missforest 0.5863, ice 0.6484, knn5 0.6877, knn10 0.6914, condexp 0.6953, softimpute 0.7630, mean_mode 1.1039
  mean mae_num_z: hgb 0.1765, lgbm 0.1767, decoder 0.1807, missforest 0.1886, ice 0.2639, knn5 0.2950, knn10 0.3071, condexp 0.3281, softimpute 0.3660, mean_mode 0.7808
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.4678): -0.0125 [-0.0220, -0.0030], by seed -0.0143, -0.0136, -0.0096 -> better
steel-plates-fault_40nan: decoder 0.5550 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.5973): -0.0423 [-0.0529, -0.0317], by seed -0.0433, -0.0425, -0.0410 -> better
  decoder - tuned bar (0.5974): -0.0424 [-0.0531, -0.0316], by seed -0.0417, -0.0459, -0.0395 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6121): -0.0571 [-0.0709, -0.0434], by seed -0.0599, -0.0588, -0.0526 -> better
  mean impute_score: decoder 0.5550, lgbm 0.5973, hgb 0.5989, missforest 0.6121, condexp 0.6622, ice 0.6723, knn10 0.6974, knn5 0.7133, softimpute 0.7921, mean_mode 1.0000
  mean rmse_num_z: decoder 0.8483, lgbm 0.8923, hgb 0.8940, missforest 0.9082, condexp 0.9549, ice 0.9656, knn10 1.0005, knn5 1.0158, softimpute 1.0856, mean_mode 1.3095
  mean mae_num_z: decoder 0.2548, missforest 0.2660, lgbm 0.2813, hgb 0.2822, ice 0.3725, condexp 0.3845, knn10 0.3957, knn5 0.3991, softimpute 0.4374, mean_mode 0.7828
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.6005): -0.0454 [-0.0583, -0.0325], by seed -0.0418, -0.0508, -0.0436 -> better
steel-plates-fault_60nan: decoder 0.6731 over 15 folds
  decoder - bar, best by run ['hgb'] (0.7107): -0.0376 [-0.0477, -0.0275], by seed -0.0350, -0.0393, -0.0385 -> better
  decoder - tuned bar (0.7045): -0.0313 [-0.0400, -0.0227], by seed -0.0292, -0.0353, -0.0294 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.7034): -0.0302 [-0.0395, -0.0210], by seed -0.0274, -0.0319, -0.0313 -> better
  mean impute_score: decoder 0.6731, missforest 0.7034, hgb 0.7107, lgbm 0.7114, condexp 0.7293, ice 0.7736, knn10 0.8543, softimpute 0.8821, knn5 0.9126, mean_mode 1.0000
  mean rmse_num_z: decoder 0.9014, missforest 0.9322, hgb 0.9404, lgbm 0.9411, condexp 0.9533, ice 0.9998, knn10 1.0907, softimpute 1.1079, knn5 1.1497, mean_mode 1.2406
  mean mae_num_z: missforest 0.3615, decoder 0.3693, hgb 0.4129, lgbm 0.4145, condexp 0.4687, ice 0.5069, softimpute 0.5368, knn10 0.5825, knn5 0.6258, mean_mode 0.7862
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.7061): -0.0329 [-0.0424, -0.0235], by seed -0.0325, -0.0355, -0.0308 -> better
steel-plates-fault_80nan: decoder 0.8713 over 15 folds
  decoder - bar, best by run ['hgb'] (0.8903): -0.0190 [-0.0268, -0.0111], by seed -0.0214, -0.0125, -0.0230 -> better
  decoder - tuned bar (0.8590): +0.0124 [+0.0059, +0.0189], by seed +0.0083, +0.0212, +0.0076 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (0.8352): +0.0361 [+0.0272, +0.0450], by seed +0.0322, +0.0447, +0.0315 -> worse
  mean impute_score: condexp 0.8352, decoder 0.8713, missforest 0.8807, hgb 0.8903, lgbm 0.8912, softimpute 0.9191, knn10 0.9316, ice 0.9556, knn5 0.9792, mean_mode 1.0000
  mean rmse_num_z: condexp 0.8129, decoder 0.8487, missforest 0.8577, hgb 0.8668, lgbm 0.8677, softimpute 0.8941, knn10 0.9071, ice 0.9300, knn5 0.9531, mean_mode 0.9732
  mean mae_num_z: missforest 0.5398, decoder 0.5693, condexp 0.5769, hgb 0.5989, lgbm 0.6001, softimpute 0.6201, knn10 0.6473, knn5 0.6707, ice 0.6969, mean_mode 0.7484
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.8660): +0.0053 [-0.0026, +0.0132], by seed +0.0058, +0.0066, +0.0036 -> none
wdbc_20nan: decoder 0.4628 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.5130): -0.0502 [-0.0622, -0.0383], by seed -0.0448, -0.0564, -0.0495 -> better
  decoder - tuned bar (0.5142): -0.0514 [-0.0635, -0.0394], by seed -0.0514, -0.0554, -0.0475 -> better
  decoder - strong tier (beside), best by run ['ice', 'softimpute'] (0.4892): -0.0264 [-0.0463, -0.0065], by seed -0.0142, -0.0277, -0.0373 -> better
  mean impute_score: decoder 0.4628, ice 0.4903, softimpute 0.4961, condexp 0.4999, lgbm 0.5130, missforest 0.5132, hgb 0.5157, knn5 0.6122, knn10 0.6217, mean_mode 1.0000
  mean rmse_num_z: decoder 0.4824, ice 0.5122, softimpute 0.5174, condexp 0.5220, lgbm 0.5359, missforest 0.5371, hgb 0.5385, knn5 0.6386, knn10 0.6488, mean_mode 1.0393
  mean mae_num_z: ice 0.2582, decoder 0.2719, missforest 0.2868, lgbm 0.2988, hgb 0.3000, softimpute 0.3024, condexp 0.3098, knn5 0.3771, knn10 0.3795, mean_mode 0.7548
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.5141): -0.0513 [-0.0634, -0.0391], by seed -0.0527, -0.0548, -0.0464 -> better
wdbc_40nan: decoder 0.5248 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.6093): -0.0845 [-0.0945, -0.0745], by seed -0.0843, -0.0833, -0.0859 -> better
  decoder - tuned bar (0.6029): -0.0781 [-0.0901, -0.0661], by seed -0.0799, -0.0748, -0.0795 -> better
  decoder - strong tier (beside), best by run ['ice'] (0.5073): +0.0175 [+0.0042, +0.0308], by seed +0.0165, +0.0198, +0.0162 -> worse
  mean impute_score: ice 0.5073, decoder 0.5248, missforest 0.5487, softimpute 0.5795, lgbm 0.6095, hgb 0.6100, knn10 0.6726, knn5 0.6786, condexp 0.7298, mean_mode 1.0000
  mean rmse_num_z: ice 0.5116, decoder 0.5285, missforest 0.5530, softimpute 0.5827, lgbm 0.6141, hgb 0.6146, knn10 0.6782, knn5 0.6839, condexp 0.7337, mean_mode 1.0066
  mean mae_num_z: ice 0.3101, decoder 0.3208, missforest 0.3215, softimpute 0.3516, hgb 0.3767, lgbm 0.3770, knn10 0.4142, knn5 0.4189, condexp 0.4801, mean_mode 0.7465
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.6056): -0.0807 [-0.0915, -0.0700], by seed -0.0794, -0.0774, -0.0854 -> better
wdbc_60nan: decoder 0.6578 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.7359): -0.0781 [-0.0969, -0.0593], by seed -0.0649, -0.0750, -0.0944 -> better
  decoder - tuned bar (0.7305): -0.0727 [-0.0917, -0.0537], by seed -0.0589, -0.0681, -0.0910 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6187): +0.0391 [+0.0196, +0.0586], by seed +0.0537, +0.0391, +0.0245 -> worse
  mean impute_score: missforest 0.6187, decoder 0.6578, ice 0.6808, condexp 0.7171, hgb 0.7360, lgbm 0.7376, softimpute 0.7572, knn10 0.7947, knn5 0.8357, mean_mode 1.0000
  mean rmse_num_z: missforest 0.6369, decoder 0.6768, ice 0.7000, condexp 0.7370, hgb 0.7578, lgbm 0.7595, softimpute 0.7789, knn10 0.8186, knn5 0.8606, mean_mode 1.0290
  mean mae_num_z: missforest 0.3928, decoder 0.4367, ice 0.4583, softimpute 0.5005, condexp 0.5036, hgb 0.5073, lgbm 0.5090, knn10 0.5299, knn5 0.5665, mean_mode 0.7599
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.7375): -0.0796 [-0.0971, -0.0621], by seed -0.0683, -0.0722, -0.0984 -> better
wdbc_80nan: decoder 0.8738 over 15 folds
  decoder - bar, best by run ['knn10'] (0.8937): -0.0200 [-0.0401, +0.0002], by seed -0.0371, -0.0165, -0.0063 -> none
  decoder - tuned bar (0.8952): -0.0215 [-0.0422, -0.0007], by seed -0.0415, -0.0150, -0.0079 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.7775): +0.0963 [+0.0770, +0.1156], by seed +0.0804, +0.0987, +0.1098 -> worse
  mean impute_score: missforest 0.7775, condexp 0.7943, decoder 0.8738, knn10 0.8937, ice 0.9132, softimpute 0.9239, knn5 0.9261, hgb 0.9727, lgbm 0.9787, mean_mode 1.0000
  mean rmse_num_z: missforest 0.8032, condexp 0.8208, decoder 0.9024, knn10 0.9240, ice 0.9439, softimpute 0.9541, knn5 0.9573, hgb 1.0048, lgbm 1.0110, mean_mode 1.0336
  mean mae_num_z: missforest 0.5263, condexp 0.5695, decoder 0.6251, knn10 0.6283, knn5 0.6574, softimpute 0.6618, ice 0.6674, hgb 0.7292, lgbm 0.7352, mean_mode 0.7601
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.8993): -0.0256 [-0.0440, -0.0072], by seed -0.0344, -0.0298, -0.0125 -> better
texture_20nan: decoder 0.1090 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.1366): -0.0276 [-0.0289, -0.0264], by seed -0.0275, -0.0275, -0.0278 -> better
  decoder - tuned bar (0.1315): -0.0225 [-0.0239, -0.0212], by seed -0.0224, -0.0223, -0.0229 -> better
  decoder - strong tier (beside), best by run ['ice'] (0.1108): -0.0018 [-0.0047, +0.0010], by seed +0.0000, +0.0005, -0.0060 -> none
  mean impute_score: decoder 0.1090, ice 0.1108, missforest 0.1203, lgbm 0.1366, hgb 0.1384, knn5 0.1526, condexp 0.1595, knn10 0.1601, softimpute 0.2689, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1090, ice 0.1109, missforest 0.1204, lgbm 0.1367, hgb 0.1385, knn5 0.1527, condexp 0.1596, knn10 0.1603, softimpute 0.2689, mean_mode 1.0009
  mean mae_num_z: ice 0.0711, decoder 0.0759, missforest 0.0771, lgbm 0.0895, hgb 0.0898, knn5 0.1083, knn10 0.1129, condexp 0.1160, softimpute 0.1999, mean_mode 0.7918
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.1315): -0.0225 [-0.0242, -0.0209], by seed -0.0228, -0.0221, -0.0227 -> better
texture_40nan: decoder 0.1289 over 15 folds
  decoder - bar, best by run ['knn5'] (0.1808): -0.0518 [-0.0540, -0.0496], by seed -0.0518, -0.0512, -0.0524 -> better
  decoder - tuned bar (0.1808): -0.0518 [-0.0540, -0.0496], by seed -0.0518, -0.0512, -0.0524 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.1482): -0.0193 [-0.0215, -0.0170], by seed -0.0197, -0.0182, -0.0198 -> better
  mean impute_score: decoder 0.1289, missforest 0.1482, ice 0.1768, knn5 0.1808, knn10 0.1859, lgbm 0.1874, hgb 0.1892, condexp 0.2063, softimpute 0.2649, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1294, missforest 0.1488, ice 0.1774, knn5 0.1815, knn10 0.1867, lgbm 0.1882, hgb 0.1900, condexp 0.2071, softimpute 0.2659, mean_mode 1.0039
  mean mae_num_z: decoder 0.0894, missforest 0.0935, ice 0.1115, lgbm 0.1244, hgb 0.1249, knn5 0.1253, knn10 0.1283, condexp 0.1536, softimpute 0.1959, mean_mode 0.7941
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.1808): -0.0518 [-0.0540, -0.0496], by seed -0.0518, -0.0512, -0.0524 -> better
texture_60nan: decoder 0.1715 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.2684): -0.0969 [-0.1005, -0.0933], by seed -0.0974, -0.0956, -0.0976 -> better
  decoder - tuned bar (0.2638): -0.0923 [-0.0957, -0.0889], by seed -0.0930, -0.0913, -0.0927 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.2331): -0.0616 [-0.0649, -0.0584], by seed -0.0616, -0.0607, -0.0626 -> better
  mean impute_score: decoder 0.1715, missforest 0.2331, lgbm 0.2684, hgb 0.2697, ice 0.2802, condexp 0.2822, softimpute 0.2859, knn10 0.3446, knn5 0.3893, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1697, missforest 0.2307, lgbm 0.2656, hgb 0.2669, ice 0.2773, condexp 0.2792, softimpute 0.2828, knn10 0.3410, knn5 0.3853, mean_mode 0.9896
  mean mae_num_z: decoder 0.1180, missforest 0.1400, lgbm 0.1826, hgb 0.1832, ice 0.1863, softimpute 0.2069, condexp 0.2100, knn10 0.2269, knn5 0.2569, mean_mode 0.7860
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.2643): -0.0928 [-0.0966, -0.0891], by seed -0.0945, -0.0913, -0.0927 -> better
texture_80nan: decoder 0.3007 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.4566): -0.1559 [-0.1608, -0.1510], by seed -0.1567, -0.1558, -0.1553 -> better
  decoder - tuned bar (0.4537): -0.1530 [-0.1580, -0.1479], by seed -0.1543, -0.1521, -0.1525 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.4073): -0.1066 [-0.1102, -0.1030], by seed -0.1072, -0.1069, -0.1056 -> better
  mean impute_score: decoder 0.3007, condexp 0.4073, hgb 0.4567, lgbm 0.4570, missforest 0.4611, softimpute 0.4951, knn10 0.5961, knn5 0.6448, ice 0.8201, mean_mode 1.0000
  mean rmse_num_z: decoder 0.2980, condexp 0.4036, hgb 0.4526, lgbm 0.4529, missforest 0.4569, softimpute 0.4906, knn10 0.5908, knn5 0.6390, ice 0.8131, mean_mode 0.9911
  mean mae_num_z: decoder 0.2089, missforest 0.2970, condexp 0.2993, hgb 0.3207, lgbm 0.3208, softimpute 0.3458, knn10 0.4292, knn5 0.4663, ice 0.6093, mean_mode 0.7855
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.4549): -0.1542 [-0.1591, -0.1493], by seed -0.1552, -0.1538, -0.1537 -> better
splice_20nan: decoder 0.8882 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.8508): +0.0373 [+0.0307, +0.0440], by seed +0.0381, +0.0330, +0.0409 -> worse
  decoder - tuned bar (0.8486): +0.0396 [+0.0305, +0.0487], by seed +0.0359, +0.0367, +0.0461 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.8440): +0.0441 [+0.0365, +0.0518], by seed +0.0446, +0.0437, +0.0440 -> worse
  mean impute_score: missforest 0.8440, lgbm 0.8508, hgb 0.8576, decoder 0.8882, knn5 0.9170, knn10 0.9236, ice 0.9266, mean_mode 1.0000, condexp 1.0000, softimpute 1.0000
  mean acc_cat: mean_mode 0.2982, condexp 0.2982, softimpute 0.2982, ice 0.3497, knn10 0.3519, knn5 0.3565, decoder 0.3767, hgb 0.3982, lgbm 0.4029, missforest 0.4077
  mean macro_f1_cat: mean_mode 0.1132, condexp 0.1132, softimpute 0.1132, knn10 0.3199, knn5 0.3298, ice 0.3318, decoder 0.3431, hgb 0.3562, missforest 0.3701, lgbm 0.3769
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.8490): +0.0392 [+0.0315, +0.0469], by seed +0.0345, +0.0373, +0.0458 -> worse
splice_40nan: decoder 0.9354 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.9196): +0.0158 [+0.0105, +0.0211], by seed +0.0214, +0.0121, +0.0139 -> worse
  decoder - tuned bar (0.9189): +0.0165 [+0.0109, +0.0222], by seed +0.0206, +0.0132, +0.0158 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.9005): +0.0349 [+0.0280, +0.0418], by seed +0.0417, +0.0315, +0.0315 -> worse
  mean impute_score: missforest 0.9005, lgbm 0.9199, hgb 0.9207, decoder 0.9354, knn5 0.9373, knn10 0.9398, ice 0.9772, mean_mode 1.0000, condexp 1.0000, softimpute 1.0000
  mean acc_cat: mean_mode 0.2983, condexp 0.2983, softimpute 0.2983, ice 0.3143, knn10 0.3405, knn5 0.3422, decoder 0.3436, hgb 0.3539, lgbm 0.3545, missforest 0.3681
  mean macro_f1_cat: mean_mode 0.1123, condexp 0.1123, softimpute 0.1123, decoder 0.2956, ice 0.2966, knn10 0.3056, knn5 0.3130, hgb 0.3187, lgbm 0.3250, missforest 0.3253
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.9189): +0.0166 [+0.0109, +0.0222], by seed +0.0210, +0.0133, +0.0154 -> worse
splice_60nan: decoder 0.9937 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.9687): +0.0250 [+0.0175, +0.0325], by seed +0.0272, +0.0173, +0.0305 -> worse
  decoder - tuned bar (0.9654): +0.0282 [+0.0217, +0.0348], by seed +0.0302, +0.0226, +0.0319 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.9765): +0.0171 [+0.0098, +0.0244], by seed +0.0167, +0.0140, +0.0206 -> worse
  mean impute_score: lgbm 0.9687, hgb 0.9710, knn5 0.9760, knn10 0.9765, missforest 0.9765, decoder 0.9937, mean_mode 1.0000, condexp 1.0000, softimpute 1.0000, ice 1.0026
  mean acc_cat: ice 0.2941, mean_mode 0.2960, softimpute 0.2960, condexp 0.2960, decoder 0.3005, missforest 0.3125, knn10 0.3126, knn5 0.3129, hgb 0.3164, lgbm 0.3181
  mean macro_f1_cat: mean_mode 0.1112, condexp 0.1112, softimpute 0.1112, decoder 0.1953, missforest 0.2543, ice 0.2752, knn10 0.2764, knn5 0.2832, hgb 0.2833, lgbm 0.2880
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.9697): +0.0240 [+0.0172, +0.0308], by seed +0.0251, +0.0186, +0.0283 -> worse
splice_80nan: decoder 1.0155 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0155 [+0.0122, +0.0187], by seed +0.0115, +0.0186, +0.0164 -> worse
  decoder - tuned bar (0.9989): +0.0166 [+0.0134, +0.0198], by seed +0.0120, +0.0213, +0.0164 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (1.0000): +0.0155 [+0.0122, +0.0187], by seed +0.0115, +0.0186, +0.0164 -> worse
  mean impute_score: mean_mode 1.0000, condexp 1.0000, softimpute 1.0000, missforest 1.0082, lgbm 1.0135, hgb 1.0149, decoder 1.0155, knn10 1.0240, ice 1.0259, knn5 1.0338
  mean acc_cat: knn5 0.2723, ice 0.2779, knn10 0.2792, decoder 0.2852, hgb 0.2856, lgbm 0.2866, missforest 0.2903, mean_mode 0.2961, condexp 0.2961, softimpute 0.2961
  mean macro_f1_cat: mean_mode 0.1100, condexp 0.1100, softimpute 0.1100, decoder 0.1306, missforest 0.2107, lgbm 0.2206, knn10 0.2425, knn5 0.2425, ice 0.2523, hgb 0.2565
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0155 [+0.0122, +0.0187], by seed +0.0115, +0.0186, +0.0164 -> worse
churn_20nan: decoder 0.7678 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.8075): -0.0396 [-0.0439, -0.0354], by seed -0.0386, -0.0381, -0.0422 -> better
  decoder - tuned bar (0.7700): -0.0022 [-0.0041, -0.0003], by seed -0.0042, +0.0003, -0.0027 -> equivalent
  decoder - strong tier (beside), best by run ['ice'] (0.7675): +0.0003 [-0.0012, +0.0018], by seed +0.0004, +0.0014, -0.0008 -> equivalent
  mean impute_score: ice 0.7675, decoder 0.7678, missforest 0.8029, lgbm 0.8077, hgb 0.8091, condexp 0.8206, knn10 0.9280, knn5 0.9701, mean_mode 1.0000, softimpute 1.1056
  mean rmse_num_z: ice 0.7416, decoder 0.7424, hgb 0.7700, lgbm 0.7704, condexp 0.7741, missforest 0.7755, knn10 0.9037, knn5 0.9487, mean_mode 0.9979, softimpute 1.1297
  mean mae_num_z: ice 0.4436, decoder 0.4739, lgbm 0.4817, hgb 0.4818, missforest 0.4947, condexp 0.5175, softimpute 0.6850, knn10 0.6856, knn5 0.7157, mean_mode 0.8013
  mean acc_cat: knn5 0.5984, knn10 0.6099, mean_mode 0.6166, condexp 0.6166, softimpute 0.6166, hgb 0.6323, lgbm 0.6357, missforest 0.6528, ice 0.6684, decoder 0.6690
  mean macro_f1_cat: mean_mode 0.2955, condexp 0.2955, softimpute 0.2955, knn10 0.4160, ice 0.4178, decoder 0.4208, knn5 0.4226, missforest 0.4350, lgbm 0.4460, hgb 0.4472
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.7700): -0.0022 [-0.0041, -0.0003], by seed -0.0042, +0.0003, -0.0027 -> equivalent
churn_40nan: decoder 0.8408 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.8888): -0.0480 [-0.0520, -0.0440], by seed -0.0486, -0.0458, -0.0496 -> better
  decoder - tuned bar (0.8448): -0.0040 [-0.0064, -0.0015], by seed -0.0039, -0.0018, -0.0062 -> better
  decoder - strong tier (beside), best by run ['condexp', 'ice'] (0.8717): -0.0309 [-0.0355, -0.0263], by seed -0.0326, -0.0306, -0.0295 -> better
  mean impute_score: decoder 0.8408, condexp 0.8730, ice 0.8783, lgbm 0.8904, hgb 0.8907, missforest 0.9150, softimpute 0.9959, mean_mode 1.0000, knn10 1.0036, knn5 1.0532
  mean rmse_num_z: decoder 0.8310, condexp 0.8476, hgb 0.8714, lgbm 0.8717, ice 0.8740, missforest 0.9025, knn10 0.9983, softimpute 1.0024, mean_mode 1.0076, knn5 1.0525
  mean mae_num_z: ice 0.5696, decoder 0.5725, hgb 0.5978, lgbm 0.5985, condexp 0.5998, missforest 0.6153, softimpute 0.6604, knn10 0.7778, mean_mode 0.8097, knn5 0.8200
  mean acc_cat: knn5 0.5838, knn10 0.5960, mean_mode 0.6171, condexp 0.6171, softimpute 0.6171, hgb 0.6194, missforest 0.6203, lgbm 0.6205, ice 0.6470, decoder 0.6535
  mean macro_f1_cat: mean_mode 0.2957, condexp 0.2957, softimpute 0.2957, knn10 0.3607, knn5 0.3752, decoder 0.4048, missforest 0.4075, ice 0.4122, lgbm 0.4278, hgb 0.4299
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.8471): -0.0063 [-0.0100, -0.0025], by seed -0.0039, -0.0087, -0.0062 -> better
churn_60nan: decoder 0.9090 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.9720): -0.0630 [-0.0673, -0.0587], by seed -0.0613, -0.0651, -0.0626 -> better
  decoder - tuned bar (0.9108): -0.0017 [-0.0048, +0.0014], by seed -0.0003, -0.0009, -0.0040 -> equivalent
  decoder - strong tier (beside), best by run ['condexp'] (0.9219): -0.0129 [-0.0160, -0.0098], by seed -0.0107, -0.0132, -0.0147 -> better
  mean impute_score: decoder 0.9090, condexp 0.9219, ice 0.9580, softimpute 0.9654, lgbm 0.9722, hgb 0.9735, mean_mode 1.0000, missforest 1.0129, knn10 1.0481, knn5 1.1019
  mean rmse_num_z: decoder 0.8955, condexp 0.9019, ice 0.9501, lgbm 0.9507, hgb 0.9511, softimpute 0.9561, mean_mode 0.9994, missforest 1.0044, knn10 1.0373, knn5 1.0888
  mean mae_num_z: decoder 0.6596, condexp 0.6695, ice 0.6786, softimpute 0.6854, lgbm 0.7006, hgb 0.7014, missforest 0.7223, mean_mode 0.8030, knn10 0.8225, knn5 0.8610
  mean acc_cat: knn5 0.5677, knn10 0.5912, hgb 0.6018, lgbm 0.6038, missforest 0.6081, mean_mode 0.6247, condexp 0.6247, softimpute 0.6247, ice 0.6295, decoder 0.6393
  mean macro_f1_cat: mean_mode 0.2964, condexp 0.2964, softimpute 0.2964, knn10 0.3393, knn5 0.3514, decoder 0.3881, missforest 0.3943, ice 0.3959, lgbm 0.4079, hgb 0.4097
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9126): -0.0036 [-0.0073, +0.0002], by seed -0.0018, -0.0039, -0.0049 -> equivalent
churn_80nan: decoder 0.9820 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): -0.0180 [-0.0238, -0.0122], by seed -0.0168, -0.0202, -0.0171 -> better
  decoder - tuned bar (0.9774): +0.0046 [-0.0020, +0.0111], by seed +0.0040, +0.0040, +0.0057 -> none
  decoder - strong tier (beside), best by run ['condexp'] (0.9682): +0.0138 [+0.0087, +0.0189], by seed +0.0150, +0.0120, +0.0145 -> worse
  mean impute_score: condexp 0.9682, decoder 0.9820, softimpute 0.9929, mean_mode 1.0000, ice 1.0088, knn10 1.0533, lgbm 1.0599, hgb 1.0620, missforest 1.0839, knn5 1.1022
  mean rmse_num_z: condexp 0.9622, decoder 0.9724, softimpute 0.9932, mean_mode 1.0020, ice 1.0065, knn10 1.0425, lgbm 1.0466, hgb 1.0484, knn5 1.0918, missforest 1.0966
  mean mae_num_z: condexp 0.7494, decoder 0.7612, softimpute 0.7638, ice 0.7805, mean_mode 0.8057, lgbm 0.8127, hgb 0.8138, missforest 0.8267, knn10 0.8298, knn5 0.8662
  mean acc_cat: knn5 0.5670, hgb 0.5774, lgbm 0.5786, knn10 0.5850, missforest 0.6085, decoder 0.6138, ice 0.6145, mean_mode 0.6243, condexp 0.6243, softimpute 0.6243
  mean macro_f1_cat: mean_mode 0.2954, condexp 0.2954, softimpute 0.2954, knn10 0.3360, knn5 0.3523, decoder 0.3562, ice 0.3688, missforest 0.3705, lgbm 0.3850, hgb 0.3854
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9864): -0.0044 [-0.0141, +0.0052], by seed +0.0008, -0.0105, -0.0036 -> none
H ON THE TABLES OF E200: win 11 / neither 6 / loss 7 of 24 -> mixed

beside, no call: over the 48 variants win 19 / neither 13 / loss 16
```

</details>
