# Does the H estimator of step 0a hold on tables its pool never saw? (E219; pre-registered 2026-12-10 12:54 GMT-3)

This ticket was written and committed before the study's first cell. It has no smoke run: gorgona8's twelve cells on
E197's tables come first and take the smoke's role (below), and they are study cells.

- **Why:** step 0a of the plan [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md) fits a rule that
  predicts, per run, H − K (and H − KC from 40nan) from the missing level and x, the mean distance between the loss
  and induced checkpoint epochs as a share of the decode epochs. It is fitted and tested on 252 paid runs of nine
  tables, each table left out in turn. Every one of those runs trained on gorgona8, 231 of them on torch 2.5.1, all
  before 2026-11-04. The estimate would serve wider tables, later code and medusa1. Step 1d tests the frozen rule on
  runs of tables the pool holds none of: `gas-drift` and the twelve new OpenML tables. As the plan says, the read
  prints coverage only.
- **The user's go:** "concordo com tudo, va" (2026-12-09 15:24 GMT-3) to the plan, whose order runs GPU steps 1a, 1b,
  1c, then 1d. On 2026-12-10, after 1a, 1b and 1c had finished: "vamos! comece pelo 3 passo 1d, desenhando isso".
- **The user's decisions (2026-12-10, about 10:40 GMT-3),** answering three questions on the draft:
  1. **"48 células".** Every new OpenML table runs at all four levels (20, 40, 60 and 80nan) on one seed per table:
     48 new-table cells. This replaces the plan's "one cell per new table at a level fixed by a written rule", so no
     level is chosen. The seed rule is the draft's, per study (below). `gas-drift` seed 42 at the four levels stays;
     `gas-drift` seed 13 is not added. 52 new cells: gorgona8 16, medusa1 36.
  2. **"Não refutado + largura".** The outcome words are "refuted" and "not refuted", never "passed". Beside each
     call the read prints the rule's nominal power and a one-sided 95% lower bound of the coverage. Step 2's
     "estimated H" column needs 1d not refuted, 0a passing, and 0a's band-width criterion, which 0a's ticket defines.
  3. **"Incluir; leituras esperam".** E215's nine `SQ` runs (`gas-drift` 20, 40 and 60nan, seeds 7346, 3918 and 5207)
     enter the `gas-drift` line. The draft's branch B is dropped. The reads of E215, E217 and E218 wait until both 0a's
     and this ticket's pre-registration commits are pushed. E216 may be read before: E201's runs hold no K and no
     epochs.
- **Task:** T86.
- **Code:** no training code changes, flags only.
  - `scripts/experiments/h_sentinel_run.py` (new): the 52 cells, each a rerun of its recorded K run on the same seed
    and machine, with `--decode_checkpoint loss --decode_calibration none --score_induced_checkpoint
    --score_calibrated`. `train` refuses a cell of the other machine and any thread count but two. `--todo <q> <n>`
    reads an explicit deal per machine (gorgona8 eight queues, the last four one `gas-drift` cell each; medusa1
    four). `--selftest` restates the seed rule over
    the store's `host` tags and checks every unit's configuration against its recorded run.
  - `scripts/experiments/h_sentinel_report.py` (new): `--checks [--partial]`, `--gate`, `--selftest` and the read.
    The read imports 0a's `h_estimator_report` only inside itself (by `importlib`, so mypy and medusa1 need no copy of
    that file), and refuses to run until the freeze amendment below is committed and matches `git`.
  - `scripts/experiments/h_sentinel_chain.sh` (new): one chain per machine, launched by hand after the push.
  - Both Python files pass mypy strict, also in a tree without `h_estimator_report.py`; both `--selftest` pass (Notes).

## What the paid runs hold (established 2026-12-10, store and files, no score)

A survey of all 553 finished, active, non-mirror imputation parents on a table outside 0a's pool covered every date,
every tag and every key. It checked presence only. No score was read, and `h_estimator_report.measure()` and `pool()`
were not called, because both compute H − K.

- **Exactly nine runs hold H and K of one trajectory on today's default:** E215's arm `SQ` (ticket
  [102](102-wide-huber-h.md), tag `wide-huber-h-2026-12-09`), `gas-drift` at 20, 40 and 60nan, seeds 7346, 3918 and
  5207.
  - Recipe and configuration: `loss`/`none`, `DECODE_PATIENCE` 0 (parameter and tag), EPOCHS_DECODE 450,
    `off_default` empty, torch 2.11.0+cu128. H, K and KC sit where `measure()` expects them, with equal cell counts;
    both epoch columns on 5 of 5 folds.
  - Machines: gorgona8 for seed 7346 at 20 and 40nan, medusa1 (store host `medusa`) for the other seven.
  - E215's gate found their epochs, K and KC equal to E212's runs ([99](99-wide-huber.md)): they are a second readout
    of E212's default arm. No run on `gas-drift` holds H at 80nan.
- **Left out, none usable:**
  - E215's arm `HU` (off-default on `DECODE_HUBER_DELTA`) and its smoke (five decode epochs).
  - E201's 144 runs ([90](90-new-tables-hybrid.md)): H only, no K, no KC, no epoch column; its runner never passed
    `--score_induced_checkpoint`, and its seeds (7311/8039/7969) are disjoint from the K studies'.
  - E211's 48 runs (`categorical-hybrid-2026-12-07`, ticket [98](98-categorical-hybrid.md)): H only, no K, no epochs,
    on `tic-tac-toe`, `splice` and `cmc`, seeds 5741/4470/3325.
  - The MIMIC H and K runs, whose two readouts come from two trainings on non-MCAR files.
  - E218's runs: pool tables, off-MCAR files.
  - Everything on `nomao` (ADR 0026; the plan).
- **So no new table has a paid pair, and the 48 new-table cells and `gas-drift` seed 42 must be trained.**
- **E217's twelve `biodeg` runs** (ticket [104](104-biodeg-h.md), seeds 1123/5813/2917) hold H, K and KC with patience
  0. `biodeg` is not a new table: 0a's draft holds it out and counts it, and its fit never trains on it (`TEST_ONLY`;
  still an open decision of 0a's). These runs are printed beside, never in a call. If 0a's committed `TEST_ONLY` does
  not exclude `biodeg`, so that 0a's training side holds `biodeg` runs, the beside line is in-sample: it is labelled
  so at the read and is not read as out of sample.

## Order against the other reads (the user's decision 3)

- E215's read prints, per arm, H − K and H − KC on the same trajectory (ticket 102, "Beside"). After it, the nine `SQ`
  runs' y would be known. So E215's read waits until this ticket and 0a's are both committed and pushed. The nine
  `SQ` runs are then blind when they enter the `gas-drift` line.
- E217's read prints H − K and H − KC on `biodeg`, and E218's on pendigits and letter. Both wait for the same two
  pushes, so neither can inform 0a's open decisions (whether `biodeg` may sit on a training side among them).
  E217's runs are beside here either way. Since E217's read will precede this read, the `biodeg` line is "seen" and
  the note at the read says so.
- E216 ([103](103-new-tables-h.md)) prints H on E201's seeds against the bar and the tuned bar. Those seeds are not
  this study's, E201's runs hold no K, and ticket 90 printed H per variant on them already. E216 may be read before.
  **It was read at 11:39 GMT-3 on 2026-12-10, before this ticket's commit** (Outcome in ticket 103, committed after
  this one): H per variant against the bar and the tuned bar on E201's seeds, on the twelve new tables. No K, no KC,
  no epoch and no x of any run was printed, so no sentinel's y or x is known from it. Its counts were seen while this
  ticket was written, after the three user decisions above were taken (about 10:40 GMT-3).
- **The freeze amendment (below) is committed and pushed before E215's and E217's reads,** right after 0a's
  pre-registration push. Those two reads print the `SQ` and `biodeg` sentinels' y, so the freeze line must name 0a's
  commit while no sentinel's y is known. This tightens the order of the user's decision 3; it does not change which
  reads wait. (The read's code also refuses any commit but the one that added 0a's script, below, so a later commit
  of 0a cannot be named whenever the line is written.)
- The 52 cells train before 0a is frozen or read, because nothing in a cell depends on 0a. Only the read waits.

## What this study is and is not (disclosures)

- **It is a test of an estimator out of sample, not a result about the model.** It prints how many sentinels'
  measured H lie inside 0a's 90% band around K (or KC) plus the predicted gap. It prints no H, no K, no gap, no
  prediction and no width. It states nothing about H against any baseline, and none of its cells enters another
  study's verdict.
- **Never pooled with 0a's read.** 1d does not refit, does not re-band and adds no run to 0a's pool. Its read is its
  own printout, with its own calls.
- **The estimator is 0a's, frozen, and always applied per run.**
  - The read applies the deploy form of 0a's procedure: `procedure(...)` fitted once per target on 0a's whole
    training side, which is the pool less `TEST_ONLY` as 0a's committed script defines it. Every sentinel is one run.
    This holds whatever unit 0a's ticket commits to: if 0a's unit is not a run, 1d's line answers the per-run
    question and the note says which of 0a's calls it maps to. (A three-seed mean in 0a's draft reuses the run's
    half-width, so no amendment is needed for it.)
  - The read uses, from 0a's script: `pool`, `TARGETS`, `TEST_ONLY`, `procedure`, `design`, `measure`,
    `off_default` and `Source`. If 0a's committed script lacks one of these with this meaning, the read stops. An
    amendment before the read adapts 1d's code, never 0a's.
- **The freeze.** Right after 0a's pre-registration push, and before E215's and E217's reads (so before any
  sentinel's y is known), a dated amendment of this ticket, committed and pushed, carries one line, at column 0 and
  outside any list, of the form `FREEZE 0a commit <40-hex commit>, h_estimator_report.py blob <40-hex blob>`: 0a's
  pre-registration commit and the blob of `scripts/experiments/h_estimator_report.py` in it. The read parses that
  line from this ticket as committed at HEAD, and refuses unless:
  - the commit is in HEAD's history, and it is the one commit that added `h_estimator_report.py` (`git log
    --diff-filter=A`); the script stays uncommitted until 0a's pre-registration commit, so no later commit of 0a
    can be named;
  - `git rev-parse <commit>:scripts/experiments/h_estimator_report.py` is that blob, and `git hash-object` of the
    working file is that blob;
  - the files 0a's script imports for y, x and `off_default` (`scripts/experiments/report_common.py`,
    `src/training/config.py`, `src/training/types.py`) do not differ in the working tree from that commit (`git diff
    --quiet <commit> -- …`).
- **If `POOL_SHA` changes, or one of those imports moved.** `pool()` asserts the pool's sha before any sentinel's y
  is computed (the read builds the pool first). If that assertion or the import check fails, the read stops with
  nothing printed and nothing refitted. An amendment names the cause, and the user decides; no worktree or other
  route around the check is pre-registered. A read that stops on an assertion before printing anything is not the
  read: after the amendment it runs again.
- **Which numbers are already seen (corrected after review):**
  - **K of every sentinel is published.** `gas-drift` seed 42 in E190's ticket [79](79-wide-table-standing.md) and
    its log entry. The new tables per variant over three seeds in ticket [86](86-new-tables-confirmation.md) (E197,
    column "Decoder"), and per table and level in [87](87-new-tables-second-set.md) and
    [89](89-new-tables-remaining.md) (E198, E200). E215's `SQ` cells as E212's K arm in ticket 99.
  - **H per variant on the new tables, on E201's seeds, is published** in ticket 90's tables (column "H"), not only
    as H − bar. The MCAR variant files are the same across seeds, so a variant-level H − K on other seeds and folds is
    one subtraction of two published numbers. I did not compute it, and no choice below used it. E211's H on three
    categorical tables (ticket 98) is published the same way.
  - **x is already on disk, and partly published.** All 52 recorded K runs store both
    `decode/loss_checkpoint_epoch` and `decode/induced_checkpoint_epoch` per fold (checked by key, not value). With
    patience 0 and a reproducing cell, a sentinel's x equals its recorded run's. Ticket 99 prints induced-epoch
    ranges for the K arm that `SQ` reads again. No sentinel's x was computed for this ticket. No choice is left for x
    to have steered: every new table runs at all four levels, and the seeds come from a rule over store hosts.
  - **No H of a new cell exists anywhere.** The recorded runs these cells rerun hold K only.
  - **E215's `SQ` H** has been printed by no read as of this ticket (ticket 102's notes print counts only).
  - A scripted search of the committed Markdown at 3d16c20, made while drafting, found seed 6237 only in tickets 86
    and 87, the log and `docs/TASKS.md`; 8126 only in 87, 89, the log and `TASKS.md`; 7025 only in 89, the log and
    `TASKS.md`. The search is line-based and matched whole words, so a value wrapped onto another line would be
    missed.
- **What can confound a miss (not separable here):**
  - The pool is gorgona8-only and 92% torch 2.5.1. Every sentinel is torch 2.11.0, and 43 of the 61 runs in the two
    lines (36 new-table cells and 7 `SQ` runs) are medusa1's.
  - The pool's widest table is `spambase` (57 columns). `gas-drift` has 128 numerical features.
  - **Machine is confounded with table, not with level, on the new-tables line.** Each new table runs its four
    levels on one machine: E197's three tables on gorgona8, the other nine on medusa1. The per-machine counts there
    are counts over two groups of tables and attribute nothing. On the `gas-drift` line, 80nan is seed 42 on gorgona8
    alone, and the line's runs split 6 gorgona8 and 7 medusa1 for H from K (4 and 5 for H from KC). Its per-machine
    counts are partly per-level counts.
  - A miss therefore points at the estimator's transfer, without saying whether the table, the machine or the torch
    version is to blame.
- **Every threshold is nominal.** Runs of one table share rows, columns and the mask's law. All sentinels of a target
  are judged by one fitted band, so hits also share its estimation error. Both make the hit count overdispersed, and
  the false-refutation rate under an exact band is above the stated size. The new-tables line is therefore called by
  table (below), and `gas-drift`, one table, carries a binomial threshold labelled nominal.
- **Reproduction is expected, not shown.** Each cell reruns a recorded K run on the same seed and machine with patience
  0, so it should retrain the recorded trajectory and score it at the loss epoch as well. E215, E217 and E218 each
  passed that gate on 2026-12-09/10. If the gate fails, the sentinel still stands: H, K and KC come from one
  trajectory inside each run.
- **A disclosed default: the cells train before 0a's read.** If 0a fails, they serve as Step 2's measured H
  (`gas-drift` on E190's seed 42; the new tables on their K seeds), the plan's first two measured families. No cell is
  wasted either way. (0a's draft left "whether step 1d's cells still run" to the user; this ticket records the
  default.)
- **Table roles (ADR 0026).** The new tables and `biodeg` are confirmation tables. 1d makes no call about them as
  tables and tunes nothing on them. It only tests a tool, whose consequence falls on development tables: unlike a
  sentinel on `nomao`, no cell of a confirmation table is chosen from the read. **The cells are spent as a test:** no
  refit, revised band or new estimator may be tested on the 48 new-table cells or on E217's twelve runs again. A
  refuted line followed by a fix and a re-read would be development on confirmation tables. The coverage line also
  reveals, per cell, whether H lies within a band of K: a partial reveal of H − K on cells that Step 2 may later read
  as measured H. Step 2's note says so.
- **Expectation, written before the first cell (percent):**
  - H from K: the new-tables line not refuted about 60%, the `gas-drift` line about 55%, the target not refuted
    about 35%.
  - H from KC: about the same.
  - Reasons: the new tables are small, like most of the pool's tables; `gas-drift` is wider than any pooled table, so
    the level intercepts may not carry over; at 80nan, where the pool's band is widest, it is also the most
    forgiving.

## Design and rule (fixed before the first cell)

- **Arm:** `default`. Each cell runs the imputation defaults of the checkout with the recipe and no other flag. MLflow
  tag `experiment = h-sentinels-2026-12-10`, `arm = default`.
- **Cells (the user's decision 1):** every new table at 20, 40, 60 and 80nan, and `gas-drift` at the same four
  levels. 52 runs, five folds each.
- **The seed of each new table (the written rule):** per K study, the seed all of whose cells in that study carry the
  store's host tag `medusa`.
  - E198 (`new-tables-2-2026-12-01`): **8126**, 12 of 12 on `medusa`; 3362 and 5477 ran all 12 on gorgona8.
  - E200 (`new-tables-3-2026-12-01`): **7025**, 24 of 24 on `medusa`; 4586 has 21 of 24 there, 6391 12 of 24.
  - E197 (`new-tables-2026-11-30`): no seed has a cell on `medusa` (36 of 36 on gorgona8). The rule then takes the
    first seed of ticket 86's list (6237/5080/9623), **6237**, on gorgona8, where all of E197's cells ran.
  - The rule uses the store's host tags and the tickets' seed lists only. Read per table it would not be unique
    (several E200 tables have all four levels on `medusa` at more than one seed); read per study it is.
    `h_sentinel_run.py --selftest` restates it over the store.
- **Tables by study:** a table's position in its stratum of `datasets/new_tables.json` (order of seed 20261130, fixed
  in 461fb54; the record of the selection in c44db31): first E197, second E198, the rest E200.

  | machine | study, seed | tables (each at 20/40/60/80nan) | cells |
  |---|---|---|---|
  | gorgona8 | E197, 6237 | climate-model-simulation-crashes, wall-robot-navigation, tic-tac-toe | 12 |
  | gorgona8 | E190, 42 | gas-drift | 4 |
  | medusa1 | E198, 8126 | mfeat-zernike, segment, cmc | 12 |
  | medusa1 | E200, 7025 | diabetes, steel-plates-fault, wdbc, texture, splice, churn | 24 |

  - Each cell runs where its recorded run trained, so its baselines can come from the cache. The plan names no machine
    for `gas-drift` seed 42; E190 ran it on gorgona8.
  - `tic-tac-toe` and `splice` have no numerical column (their recorded runs log no `rmse_num_z` or `mae_num_z`, and
    `n_num_cells` is 0). The checks and the gate take the metrics per cell from the recorded run.
- **Paid sentinels in the call (the user's decision 3):** E215's nine `SQ` runs, selected by tag
  `wide-huber-h-2026-12-09` and `arm = SQ`. **Beside, no call:** E217's twelve runs, tag `biodeg-h-2026-12-09`.
- **Configuration:**
  - Per cell, today's resolved configuration equals the recorded run's `hyperparameters.json` on every key but
    `DECODE_CHECKPOINT` and `DECODE_CALIBRATION`, and the keys new since are exactly `{DECODE_HUBER_DELTA: 0.0}`.
    `--selftest` checked this on all 52 recorded files on gorgona8, which holds medusa1's two K states as copies: the
    72 files of medusa1's 36 units (`hyperparameters.json` and `raw_fold_metrics.csv`) hash the same on both
    machines (sha256, 2026-12-10).
  - The recorded run is `induced`/`none` at 20nan and `induced`/`gaps` from 40nan, with `DECODE_PATIENCE` 0, on all
    52 (asserted per cell, recorded and resolved).
  - `off_default` must be empty on every sentinel; the read asserts it through 0a's function.
- **Threads:** two a cell (`QUEUE_THREADS=2`); `train` refuses any other count. E190's queue capped each process at
  two (ticket 79). The counts of E197, E198 and E200 are recorded nowhere I looked (tickets 86, 87 and 89, the
  runner's docstring, the `progress.log` files and the state directories' file names); the cell logs were not opened,
  because they carry fold scores. If the gate fails on last digits only, the thread count is one candidate cause. The
  cache key does not hold threads.
- **Source freeze:** on both machines, before the first cell, `git rev-parse HEAD` equals the launch commit, and
  `git diff --quiet <launch> -- src train.py datasets pyproject.toml uv.lock scripts/experiments/h_sentinel_run.py
  scripts/experiments/c15_queue.sh` holds (working tree against the launch commit: promoted files, data, the
  locked environment and the runner included; it catches a pull, a Windows `sync_remote.py code` and an uncommitted
  edit alike). The chain script checks both and refuses otherwise. It checks the path diff again before each
  `gas-drift` round on gorgona8 (stopping there if it fails) and at its end (logged). On a relaunch to rerun a
  failed cell (a `progress.log` exists), HEAD may have moved by notes commits: the launch commit must then be in
  HEAD's history, and the path diff must still hold. No change to those paths is pulled on either machine until the
  last cell ends.

### The read (after the freeze amendment is committed, and after all cells and the gate)

- **Lines, never pooled:**

  | target | line | runs by level (20/40/60/80) | n | clusters |
  |---|---|---|---|---|
  | H from K | new tables | 12/12/12/12 | 48 | 12 tables, 4 runs each |
  | H from K | `gas-drift` | 4/4/4/1 (seed 42 at each level, `SQ` 3 a level to 60nan) | 13 | one table |
  | H from KC | new tables | –/12/12/12 | 36 | 12 tables, 3 runs each |
  | H from KC | `gas-drift` | –/4/4/1 | 9 | one table |
  | both | `biodeg` (E217), beside, no call | 3/3/3/3 (K), –/3/3/3 (KC) | 12, 9 | |

- **Sentinels:** the 52 runs of this tag, E215's nine `SQ` runs, and beside E217's twelve. Each passes through 0a's
  `off_default()` (asserted empty) and `measure()` (readout layout, patience 0, five folds, both epochs, equal cell
  counts). Before anything is computed, each one's fold table must exist at the store's artifact path on gorgona8,
  and, for this study's cells, have the same sha256 as the copy `--checks` and `--gate` read (medusa1's: the rsync
  copy). The check compares bytes and reads no value; on E217's 12 runs and E215's 7 medusa1 `SQ` runs the two
  copies were equal (2026-12-10).
- **Frozen procedure:** `pool()` with its sha asserted, then `procedure(training side, levels)` once per target: the
  coefficients and a half-width per level. A sentinel is covered when |y − (b_level + b_x·x)| ≤ w_level, which is the
  same as its H lying inside K (or KC) plus the band. Only these booleans, and whether x lies outside the training
  side's x range, leave the function that touches 0a's script.
- **The new-tables line, called by table:** p_t is table t's share of covered runs (over 4 runs for H from K, 3 for H
  from KC); p̄ is their mean over the m = 12 tables; SE = sd(p_t)/√m. **Refuted** when p̄ + t(0.95, m − 1)·SE < 0.90
  (t(0.95, 11) = 1.796); when SE is 0, refuted iff p̄ < 0.90. Otherwise **not refuted**.
  - Size and nominal power (independent runs, every table at the same true coverage; exact): P(refuted) at true
    coverage 90% / 80% / 70% / 50% is 0.027 / 0.50 / 0.93 / 1.00 for H from K, and 0.023 / 0.38 / 0.83 / 1.00 for H
    from KC.
  - **How lenient it is with concentrated misses (computed by script):** with the other tables fully covered, up to
    four tables missed whole are not refuted (32 of 48, p̄ 0.667, upper bound 0.922); five are (upper bound 0.850).
    So the line cannot refute "the band fails on a third of unseen tables". Misses spread one to a table are refuted
    from eight tables for H from K (40 of 48) and from seven for H from KC (29 of 36). That is the price of counting
    tables, not runs, as the independent units; the nominal binomial beside it shows the run count's view.
  - **The rule is not monotone in hits.** Because SE shrinks as the shares even out, one more covered run can turn
    "not refuted" into "refuted". H from K: shares 0, 0.75 × 7, 1 × 4 (37 of 48) are not refuted; 0.25, 0.75 × 7,
    1 × 4 (38 of 48) are. H from KC: 0, ⅓ × 2, ⅔ × 3, 1 × 6 (26 of 36) not refuted; ⅓ × 3, ⅔ × 3, 1 × 6 (27 of 36)
    refuted. Over all count vectors, "not refuted" occurs from 32 hits up and "refuted" up to 40 (24 and 29 for KC).
    The rule is the one fixed for this study; the selftest pins both pairs.
  - Printed beside the call: the one-sided 95% lower bound p̄ − t·SE (none when SE is 0, which includes every run
    covered; then the only bound beside the call is the nominal Clopper–Pearson one), and, labelled nominal,
    the exact binomial on the pooled count (48 runs: refuted at ≤ 39, size 0.046, power 0.64 / 0.97 / 1.00 at 80 /
    70 / 50%; 36 runs: at ≤ 28, size 0.024, power 0.43 / 0.89 / 1.00) with its Clopper–Pearson one-sided 95% lower
    bound. The nominal binomial does not call.
- **The `gas-drift` line, exact binomial, nominal (one table, correlated runs):** refuted when hits ≤ the largest k
  with P(X ≤ k) ≤ 0.05 under a 90% band. H from K: 13 runs, refuted at ≤ 9 (size 0.034; power 0.25 / 0.58 / 0.95 at
  80 / 70 / 50%). H from KC: 9 runs, refuted at ≤ 5 (size 0.008; power 0.09 / 0.27 / 0.75). Beside: the
  Clopper–Pearson one-sided 95% lower bound.
- **What a best case can show:** all covered gives a Clopper–Pearson lower bound of 0.94 (48 runs), 0.92 (36), 0.79
  (13) and 0.72 (9). So "not refuted" never shows coverage near 90% on `gas-drift`. That is why it is not "passed",
  and why Step 2 also needs 0a's width criterion.
- **Family-wise rate (nominal):** two lines per target. Under an exact band and the nominal assumptions, P(a target
  refuted) is 1 − (1 − 0.027)(1 − 0.034) = 0.060 for H from K, and 1 − (1 − 0.023)(1 − 0.008) = 0.031 for H from KC.
  At most 0.092 that either target is refuted; the targets share runs, so the true figure is lower.
- **Per level and per machine:** printed as counts, with no call, to keep one call per line. A level holds 12 runs
  on the new tables and 1 to 4 on `gas-drift`. 0a's rule (at least 85% at every level) is not inherited: it would
  allow one miss a level on the new tables and none on `gas-drift`.
- **Also printed:** per target, how many sentinels' x lies outside the training side's x range. **A sentinel outside
  the range still counts**; extrapolation is part of what the test is for.
- **The call per target:** **refuted** when any line is refuted; **not refuted** otherwise. `biodeg` is beside and
  has no call. If 0a commits to one call over both targets, 1d's matching call is **refuted** when any of its four
  lines is refuted (nominal family-wise rate at most 0.092), and the note says which of 0a's calls it answers.
- **Lost cells.** A cell of this study that fails reruns alone and unchanged until it finishes, with the same seed,
  machine and configuration (the chain relaunched; its freeze then asks only that the launch commit be in HEAD's
  history and the frozen paths unchanged); no cell is dropped by choice. If a cell cannot finish, or fails an
  assertion of `--checks`, `measure()` or `off_default()`, a dated amendment written before the read declares it
  with a line `LOST <variant> seed <seed>` at column 0, like the freeze line (an indented line is ignored). An `SQ`
  or `biodeg` run that fails `measure()` or `off_default()` is declared the same way and is not rerun (it belongs to
  E215 or E217). `--checks` repeats `measure()`'s non-score assertions on this study's cells, so their failures
  surface before the read. The report skips declared runs in every line, and each line is called on the reduced n
  by the same formulas:
  - new tables: the clustered rule over the m′ tables left, each p_t over its runs left (t with m′ − 1 degrees of
    freedom);
  - `gas-drift`, refuted at ≤ (H from K, n = 13 down to 2) 9, 8, 7, 6, 5, 5, 4, 3, 2, 1, 1, 0; (H from KC, n = 9
    down to 2) 5, 5, 4, 3, 2, 1, 1, 0. A line of one run cannot refute.
- **What each outcome means, written now:**
  - **0a passes a target, 1d does not refute it, and 0a's width criterion holds:** Step 2 may give that target's
    labelled "estimated H" column on development tables, `gas-drift`'s K/KC-only cells (E190, E210) included. Beyond
    that, the plan's decision 3 holds: no estimate on `nomao`, `biodeg` or the new tables.
  - **1d refutes a target:** the estimator does not carry over to an unseen table, or to the newer machine and torch.
    That target gives no estimated column anywhere. Step 2 is planned by priority alone, unless the user decides
    otherwise. The note names the refuted line.
  - **0a fails a target, or defines no width criterion:** 1d's lines are still read once and called, for the record,
    with no consequence.
  - **Whatever the calls:** none of the 52 cells is discarded. Their H is measured, so Step 2 can read them as
    measured H without retraining. No estimator revised after this read is tested on them again (ADR 0026 above).
- **Read once,** on gorgona8: `h_sentinel_report.py` with no argument. It runs the freeze check, the full `--checks`
  (every cell not declared lost, medusa1's from the copy, and the store), then per target the lines and the calls.

## Gate (no score, before the read)

- `h_sentinel_report.py --gate` checks every finished cell against the recorded run of the same variant and seed.
  - Recorded runs, under `/scratch2/diogoneiss` on gorgona8 and `/scratch/diogoneiss` on medusa1:
    `trident-2026-11-25-wide-standing` (E190), `trident-2026-11-30-new-tables` (E197), and
    `trident-2026-12-01-new-tables-2` (E198) and `-3` (E200), which gorgona8 holds as copies. So all 52 cells can be
    gated on gorgona8 after the copy.
  - Equality per fold, printed as counts of cells, exactly and within 1e-9, for: the loss epoch and the induced
    epoch; K beside against the recorded headline at 20nan and its `uncalibrated` family from 40nan; K beside on the
    masked cells; KC beside against the recorded headline, from 40nan; every baseline column. The metrics compared are
    those the recorded run logs (`impute_score` only on `tic-tac-toe` and `splice`).
  - The gate is this report's own, over this study's units; it imports nothing of `biodeg_h_report`.
  - medusa1's cells are gated on medusa1 by its chain. Then their run directories are copied to gorgona8, from
    gorgona8, with the trailing slashes as written: `rsync -a --ignore-existing
    medusa1:/scratch/diogoneiss/trident-2026-12-10-h-sentinels/results/
    /scratch2/diogoneiss/trident-2026-12-10-h-sentinels/medusa1/results/`, and gated again on gorgona8 with the
    rest.
- **The gate changes neither the rule nor the read.**
  - If the gate passes, the cells are second readouts of their recorded runs.
  - If an epoch or K beside differs, the sentinel still counts. The note lists what differed, and the plan's
    same-machine reproduction assumption is dropped for those cells.
  - If only the baselines differ, the cache missed. That costs time only.
- On `gas-drift` 40 to 80nan, KC beside against E190's calibrated headline is the first such check on this table.

## Checks (no score)

`h_sentinel_report.py --checks` imports nothing of 0a. It exits 0 only when every expected cell has (`--partial`:
every finished cell):

- one finished run, with five folds;
- `loss`/`none`, `DECODE_PATIENCE` 0, and the recorded configuration but for the readout;
- the H, K and KC keys as `report_common.readout_key` resolves them; the headline, K and KC beside, K beside on the
  masked cells, their cell counts, both epoch columns, `total_seconds` and `finetune_seconds`, all with no null, the
  numerical metrics only where the recorded run has them;
- `measure()`'s non-score assertions: the cell counts of K and KC beside equal H's fold by fold, no
  `decode/epochs_trained` column and no `uncalibrated` family;
- on gorgona8 only, in the store: for each found cell, one `FINISHED` parent under the tag with the unit's host
  (`gorgona8` or `medusa`), `decode_checkpoint = loss`, `decode_calibration = none`, `decode_patience = 0`, no other
  parent of the cell
  `RUNNING`, and one mirror. The store assertions cover the found cells only, because the other machine may be
  training under the same tag. medusa1's store is a replica up to 10 minutes old, so its checks leave the store to
  gorgona8's. A trainer killed hard leaves its parent `RUNNING`; after the cell's rerun the check refuses it, and an
  amendment names the stray run, and the user decides how the store is put right before the read (nothing is
  written to the store by hand).

It prints `finetune_seconds` per cell, which is a time, not a score. `--gate` prints counts and exits 0 unless an
exception stops it.

**What blocks what:**

- On gorgona8, `gas-drift` (queues 5 to 8) starts only if queues 1 to 4 left no cell to do (a failing `--todo`
  counts as a cell left) and `--checks --partial` exits 0 with 12 to 16 of gorgona8's cells found (12 on the first
  launch; up to 16 on a relaunch to rerun a `gas-drift` cell). These twelve cells take the smoke's role, at full
  decode epochs.
- `--gate` runs then too, and its counts are noted, but a difference does not hold the launch.
- The read's own preconditions: the freeze line, the full `--checks`, 0a's pool sha, each sentinel's fold table at
  its artifact path, `off_default` empty, and `measure()`'s assertions.

`--selftest` (no real run, 0a's script never imported) covers: the thresholds, sizes, powers and bounds of this
ticket; the two non-monotone pairs above; the calls on fabricated covered flags (all covered; misses spread over six
tables; three tables missed whole; `gas-drift` at its threshold; the beside line never calling); which sentinels a
read takes with `LOST` lines on an own cell, an `SQ` run and a `biodeg` run, and a refusal when a cell is missing
undeclared; the arithmetic that turns 0a's fit into covered flags,
with a stand-in for 0a's script (a sentinel inside its band, one outside, one with x beyond the training range, and a
test-only table kept off the training side); the freeze's accepted case and its refusals on a scratch
repository (no line, two lines, a wrong blob, a wrong commit, an import of 0a's moved, an edited and a recommitted
script, and a later commit with its own matching blob, which did not add the script); the `LOST` parser;
and the checks and the gate on four fabricated cells, two of them all-categorical, failing on a moved epoch and on a
null.

## Machines, queues and schedule (2026-12-10, GMT-3)

Both GPUs were idle at about 11:50 (gorgona8's at 1 MiB; medusa1's two at 2 MiB). gorgona8 leads the store. medusa1
is a follower at e0f303d, logging through `MLFLOW_TRACKING_URI`, and gets the runner by `git pull` after the push.
Both run `scripts/experiments/h_sentinel_chain.sh <machine> <launch commit>`, which refuses on the wrong host,
checks the source freeze, runs the runner's `--selftest`, and starts a 20 s `nvidia-smi` memory logger
(`<state>/gpu_mem.log`, stopped by `<state>/STOPMEM`, touched on any exit of the chain).

- **medusa1, 36 cells, four queues** (`--todo <q> 4`; queues 1 and 3 on card 0, 2 and 4 on card 1, two cells per
  card; state `/scratch/diogoneiss/trident-2026-12-10-h-sentinels`).
  - Recorded walls from `progress.log` (cache misses, the K studies' queues sharing the cards): `splice` 31 to 35
    minutes a cell, `texture` 27 to 28, `churn` 21 to 23, `wdbc` 16 to 19, `steel-plates-fault` 16 to 19,
    `mfeat-zernike` 15 to 18, `segment` 11 to 18, `cmc` 10 to 18, `diabetes` 10 to 14: 695 minutes in all. The store's
    run durations are shorter: each cell spent about 8 to 13 minutes outside its MLflow run (cause not established).
  - Dealt longest first to the least-loaded queue: 173, 175, 174 and 173 recorded minutes. **About 1.5 to 3 h of
    wall time,** the lower end if the cache hits (cells first run on 2026-12-01, same machine). Memory is no
    constraint (about 1.4 GB a cell at most, ticket 89).
  - No smoke on medusa1 beyond the runner's `--selftest`. Its chain runs `--checks` only after all four queues, so
    a fault in the runner there costs up to the whole batch (about 1.5 to 3 h); `progress.log` shows a failed cell
    at once, and a STOP file ends the queues between cells.
  - At the end the chain runs `--checks` (the store left to gorgona8) and `--gate`.
- **gorgona8, 16 cells, eight queues on its one card** (state `/scratch2/diogoneiss/trident-2026-12-10-h-sentinels`):
  - **First, queues 1 to 4, E197's twelve cells.** Recorded walls (`progress.log`, 2026-11-30, cache misses, six
    queues at once): `wall-robot-navigation` 52 to 67 minutes a cell, `tic-tac-toe` 25 to 27, `climate-model-
    simulation-crashes` 16 to 26; 425 minutes, dealt 109, 108, 104 and 104. On a hit they shrink (E217's `biodeg`
    cells went from 25 to 43 minutes to 7). **About 0.5 to 2 h.**
  - **These cells are the smoke.** `gas-drift` starts only on their `--checks --partial` passing (above). No
    five-epoch smoke is run: a `gas-drift` smoke pre-trains in full, about 65 minutes, and E215 already ran
    `gas-drift` under the recipe.
  - **Then `gas-drift` seed 42, one cell a queue, in two rounds the chain holds apart:** queues 5 and 6 (20 and
    40nan), `wait`, then queues 7 and 8 (60 and 80nan). Two cells share the card. The source freeze is checked again
    before each round, and once more at the end (logged). E215's 20 and 40nan pair peaked
    at 22,099 MiB of 24,564. A 60 and 80nan pair under the recipe is unmeasured; E190 ran 60+60 and 80+80 pairs on
    this card to completion. The memory logger records it. No small cell shares the card with them.
  - All eight are launched as `c15_queue.sh <q> 8`, so `progress.log` lines never share a queue number. Round 1
    lasts as long as its longer cell (20nan, 313 recorded minutes), so the card idles at half load for its end.
  - Recorded walls for `gas-drift` seed 42 (E190, `progress.log`, cache misses, two or three cells a card, two
    threads): 313, 269, 250 and 262 minutes at 20 to 80nan. E215's hit pair on gorgona8 took 181 minutes of wall
    time (run durations 176 to 177) at 15 threads. A hit at two threads on `gas-drift` was never measured.
  - **So about 3 to 5.2 h a round, 6 to 10.5 h for both, and 7 to 12.5 h for gorgona8 in all.**
- **Schedule, if the ticket commits about 13:15:**

  | time (GMT-3) | gorgona8 | medusa1 |
  |---|---|---|
  | about 13:15 | commit and push; chain starts: freeze, `--selftest`, queues 1 to 4 | `git pull`; chain starts: freeze, `--selftest`, four queues |
  | about 13:45 – 15:15 | E197's cells done; `--checks --partial`, `--gate`; `gas-drift` round 1 | |
  | about 14:45 – 16:15 | | all 36 done; `--checks`, `--gate` |
  | about 16:45 – 20:45 | round 2 (60 and 80nan) | idle |
  | about 20:15 – 01:45 (12-11) | done; copy medusa1's runs; `--checks`, `--gate` | |

- **Every command run by hand** (`--checks`, `--gate`, the read, the runner's `--selftest`) runs with
  `QUEUE_STATE=<state>` exported, as the chain exports it; without it both scripts exit 1.
- **No timer and no 10:00 cut.** A STOP file in a state directory stops its queues between cells.
- **Cost marker, not a stop:** if round 1 runs over 5.5 h, the cache missed. Round 2 still runs, because a miss costs
  time and not a number, and the note says so.
- Nothing reads a cell log (they carry fold scores). Progress is read from `progress.log` and `chain.log`.

## Departures from the plan

The plan's row 1d is "4 + 12 cells … about 6 h + 1 h … the read prints coverage only".

- (a) **48 new-table cells, not 12 at a level fixed by a rule** (the user's decision 1). The level rule, and its
  choice between two orders, are gone.
- (b) **Its own rule, refuted / not refuted** (the user's decision 2). The plan defines no 1d rule. 0a's "at least
  85% at every level" is not inherited: it would allow one miss a level on the new tables and none on `gas-drift`,
  and it would make four calls a line where this study makes one.
- (c) **E215's nine `SQ` runs in the `gas-drift` line** (the user's decision 3).
- (d) **E217's twelve `biodeg` runs beside**, with no call: a seed-level check on a table 0a already counts.
- (e) **Extra prints:** counts per level and per machine, the count of sentinels with x outside the range, the
  rule's nominal power and the lower bounds. All are counts or the rule's own probabilities.
- (f) **Cost:** about 7 to 12.5 h on gorgona8 and 1.5 to 3 h on medusa1, against the plan's 6 h + 1 h, because of (a)
  and because `gas-drift` at two threads on gorgona8 runs about 4 to 5 h a pair on a miss.

## Notes
- **2026-12-10 12:54 GMT-3, before the launch (no score).** On gorgona8 at 3d16c20 plus this commit's files:
  `h_sentinel_run.py --selftest` passed: "52 units (gorgona8 16, medusa1 36), each once in its machine's queues; seeds
  by the store's host tags {'E197': 6237, 'E198': 8126, 'E200': 7025}; 52 units' recorded configuration equal to
  today's but for DECODE_CHECKPOINT, DECODE_CALIBRATION (and DECODE_HUBER_DELTA 0.0, new since); loss checkpoint and no
  calibration resolved; DECODE_PATIENCE 0". `h_sentinel_report.py --selftest` passed, also with
  `scripts.experiments.h_estimator_report` blocked from import, and again with the runner's machine set to medusa1
  (fabricated `splice` and `diabetes` cells). The read with no argument refused: "ticket 106 at HEAD holds no single
  freeze line". `--todo <q> 8` on gorgona8 lists 3, 3, 3, 3, 1, 1, 1 and 1 cells; `--todo 1 4` and `--todo 7 6`
  there refuse ("gorgona8 has queues 1 to 8, not 7 of 6"). `--checks --partial` on an empty state prints "checks
  passed: 0 cells", which the chain refuses (it wants 12 to 16 of gorgona8's cells). The chain's gorgona8 branch ran
  on a scratch state with the queues and Python stubbed (no `c15_queue.sh`, no `uv run` left in the copy): 12
  cells checked, both `gas-drift` rounds in order (5 and 6, then 7 and 8); 0 cells, refused; a failing `--todo`,
  refused; a relaunch with 14 cells, both rounds. Strict mypy on the two scripts passes in the checkout and in a `git archive` tree without
  `h_estimator_report.py`; `tests/unit/test_typing_gate.py` and `tests/unit/test_experimentation_log_index.py` pass.
  Dry runs on finished studies, names, tags and counts only: the store checks pass on E217's 12 cells (tag join,
  host, `loss`/`none`, `decode_patience` 0, one mirror by `source_run_id`), and passed before the `decode_patience`
  assertion was added on six `medusa` cells of E201; `measure()`'s non-score assertions that `--checks` repeats
  (equal cell counts across H, K and KC, no `epochs_trained`, no `uncalibrated` family) pass on E217's 12 fold
  tables; the columns `--checks` needs
  are all in the header of an E215 `SQ` fold table, where `readout_key` resolves H, K and KC to the keys the read
  uses, and the all-categorical set is in the headers of `kr-vs-kp` H-headline runs (no `rmse_num_z` there); the
  read's source lookup finds 9 `SQ` and 12 `biodeg` runs, each with its fold table at the artifact path.
  medusa1's 36 recorded units: 72 files equal by sha256 to gorgona8's copies; `/scratch/diogoneiss/trident-2026-12-01-
  new-tables-2` and `-3` exist there, E190's and E197's states do not (each machine checks its own).
- **2026-12-10 12:57 GMT-3, launched (no score).** Both chains at 9dfa575, this ticket's commit. gorgona8's
  started 12:54:15 GMT-3: source freeze and runner `--selftest` passed, queues 1 to 4 on E197's tables, seed 6237.
  medusa1 pulled to 9dfa575 (working tree clean on the frozen paths; GPUs at 2 MiB); its runner `--selftest`, run by
  hand first with a scratch `QUEUE_STATE`, passed: "52 units (gorgona8 16, medusa1 36) … seeds by the store's host
  tags {'E197': 6237, 'E198': 8126, 'E200': 7025}; 36 units' recorded configuration equal to today's but for
  DECODE_CHECKPOINT, DECODE_CALIBRATION (and DECODE_HUBER_DELTA 0.0, new since) … DECODE_PATIENCE 0" (36: the units
  whose recorded run is on medusa1's disk). Its chain started 12:54:24 GMT-3 from a login shell: freeze and
  `--selftest` passed, four queues, 1 and 3 on card 0, 2 and 4 on card 1, the four `splice` cells first. At the first
  finished cell on each machine, `--checks --partial` and `--gate` are run by hand into files outside the state's
  `checks_small.*`.
- **2026-12-10 13:32 GMT-3, first cells checked by hand (no score).** Output in `<state>/manual-first/` on each
  machine, not in `checks_small.*`. medusa1, 12 cells (`splice`, `texture`, `churn` at four levels): `--checks
  --partial` exit 0, stderr empty, "checks passed: 12 cells … 8 with numerical metrics"; `--gate` "12 finished cells of
  36": loss epoch, induced epoch, K beside, K beside on the masked cells and the baselines equal on 12 of 12, exactly
  and within 1e-9; KC beside equal on 9 of 9. gorgona8, 8 cells (`wall-robot-navigation` at four levels, two
  `climate-model-simulation-crashes`, two `tic-tac-toe`): `--gate` "8 finished cells of 52", all equal on 8 of 8, KC
  on 6 of 6; `--checks --partial` first stopped twice (13:25 and 13:31) on "('climate-model-simulation-crashes_60nan',
  6237, 'mirror')": that cell's parent was `FINISHED` at 13:28:31 but its process had not yet written the mirror run
  (written after the parent closes, with the parent's times). Rerun at 13:32 once it existed: exit 0, stderr empty,
  "checks passed: 8 cells … store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 8".
  So `--checks` run while a queue trains can catch a cell between its parent and its mirror; the chain runs it only
  after queues 1 to 4 end, where this cannot happen. The cache hit on every cell so far: `splice` about 7 minutes a
  cell against 31 to 35 recorded, `wall-robot-navigation` about 24 against 52 to 67.
- **2026-12-10 13:38 GMT-3, gorgona8's queues 1 to 4 ended (no score).** `chain.log`: "queues 1 to 4 ended: 12 done,
  0 failed; cells left (or todo failures): 0"; `--gate` exit 0 (`gate_small.out`: "12 finished cells of 52", every
  line equal on 12 of 12, KC on 9 of 9); "--checks --partial passed on gorgona8's 12 cells; gas-drift starts";
  queues 5 and 6 (`gas-drift` 20 and 40nan) started 13:38:41. medusa1 at 14:24: 32 of 36 cells done, 0 failed.
- **2026-12-10 14:25 GMT-3, this ticket truncated and restored.** Commit 87c7a73 (13:32 note) wrote that note over the
  whole ticket: my edit opened the file for writing before reading it. 5ab2631 put back b03d99f's text unchanged with
  the note appended; `git diff b03d99f 5ab2631` on this file holds only the note. The chains read nothing of this
  ticket, and no read ran in between.

## Freeze amendment (2026-12-10 14:25 GMT-3)

0a is E220, ticket [107](107-h-estimator.md), pre-registered at 7870ebc, the one commit that adds
`scripts/experiments/h_estimator_report.py` (blob from `git rev-parse 7870ebc:scripts/experiments/h_estimator_report.py`).
Pushed before E215's and E217's reads, while no sentinel's y or x is known.

FREEZE 0a commit 7870ebc9731c35d9e1e327213090020bbfe7a7b4, h_estimator_report.py blob ba56183c945856b3b51ce7037664ca5446fd8d10

## Note (2026-12-10 14:29 GMT-3): E220 read, what follows here

- E220 ([107](107-h-estimator.md)) was read once at 14:26 GMT-3: H from K and H from KC **not refuted**, and the
  width criterion **not met at any level** (half-width 2.0 to 2.9 times 1% of the mean). By 107's case written before
  the read, a target whose width fails gives no column. So no estimated H column follows, whatever this study calls.
- This ticket did not name that case ("0a passes, width fails everywhere"); it follows from both tickets. Nothing
  changes here: the cells train on, are gated and checked as written, this study is read once and called for the
  record, and its 52 cells are measured H for Step 2 (the disclosed default). The freeze above stays until this
  study's read.

## Note (2026-12-10 14:40 GMT-3): medusa1 done, copied and gated on gorgona8 (no score)

- medusa1's chain: "queues ended: 36 done, 0 failed" at 14:32:34; `--checks` exit 0 ("checks passed: 36 cells … 32
  with numerical metrics"), `--gate` exit 0 ("36 finished cells of 36", every line equal on 36 of 36, exactly and
  within 1e-9; KC beside on 27 of 27); "source freeze still holds at the end". GPU memory peak 3,507 MiB a card.
- Copied with the command above (`rsync -a --ignore-existing … results/ … medusa1/results/`, exit 0): 36 cells,
  the md5 list of every file equal on both sides.
- On gorgona8, over 48 finished cells (its 12 and medusa1's 36), into `<state>/manual-after-medusa1/`: `--checks
  --partial` exit 0, stderr empty, "checks passed: 48 cells ({'gorgona8': 12, 'medusa1': 36}), 40 with numerical
  metrics; … store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 48"; `--gate`
  exit 0, "48 finished cells of 52", every line equal on 48 of 48, KC beside on 36 of 36.
- The read's byte check, run ahead by hand: for each of the store's 48 finished parents under the tag, the artifact's
  `raw_fold_metrics.csv` has the same sha256 as the copy checked above (48 equal, 0 differ, 0 missing).
- Left: `gas-drift` seed 42 on gorgona8 (round 1, 20 and 40nan, since 13:38; then 60 and 80nan).

## Correction (2026-12-10 14:39 GMT-3)

- The note above is stamped 14:40, a time I wrote without the clock; its commit (2332586) is 14:35:02 GMT-3. The
  stamp should read 14:35; the same holds for that note's log line.
- E215 ([102](102-wide-huber-h.md)) was read at 14:35:31 GMT-3, after this ticket's freeze line (f969a56, 14:24:47):
  the nine `SQ` sentinels' H − K and H − KC are now seen, by variant and by seed. That is the order ticket 106 fixed.

## Correction (2026-12-10 14:40 GMT-3), stamps typed by hand

- "14:25" on the truncation note and on the freeze amendment's heading (this ticket), and on the log's and TASKS'
  freeze lines, is ahead of the clock: the freeze line's commit f969a56 is 14:24:47 GMT-3, so they read 14:24.
- "14:39" on the correction above is ahead too: its commit 9ba32a6 is 14:38:15, so it reads 14:38. "14:29" on the
  E220 note holds (45ce84c, 14:29:12).

## Note (2026-12-10 16:45 GMT-3): E217 read, the `biodeg` beside line seen

- E217 ([104](104-biodeg-h.md)) was read once at 16:42:08 GMT-3, after the freeze line (f969a56): the twelve `biodeg`
  runs' H − K and H − KC are now seen by variant and by seed. At this study's read the `biodeg` beside line is "seen",
  as this ticket said it would be. E215 was read at 14:35:31 (the `SQ` runs, correction above).

## Note (2026-12-10 19:59 GMT-3): all 52 cells done, checked and gated (no score)

- gorgona8's chain: "gas-drift queues 7 8 ended: 16 done, 0 failed" and "source freeze still holds at the end" at
  19:53:52, "chain end". GPU memory peak over the chain 22,103 MiB of 24,564 (round 2, 60 and 80nan).
- Into `<state>/final/`: `--checks` (full) exit 0, stderr empty: "checks passed: 52 cells ({'gorgona8': 16, 'medusa1':
  36}), 44 with numerical metrics; … store: one FINISHED parent with its host, none RUNNING, and its mirror, for each
  of the 52". `--gate` exit 0, stderr empty: "52 finished cells of 52", loss epoch, induced epoch, K beside, K beside
  on the masked cells and the baselines equal on 52 of 52, exactly and within 1e-9; KC beside on 39 of 39.
- The read's byte check, run ahead by hand: the store's 52 finished parents under the tag, each artifact's
  `raw_fold_metrics.csv` sha256-equal to the checked copy (52 equal, 0 differ).
- No cell is declared lost. gorgona8's card went to E222's seed 7 at 19:57 (ticket 109).

## Outcome (read once 2026-12-10 20:01 GMT-3; written 2026-12-10 20:02 GMT-3): not refuted on all four lines, for the record

Read once at 20:01:00 GMT-3 at f588c17, `QUEUE_STATE=/scratch2/diogoneiss/trident-2026-12-10-h-sentinels`;
`frozen()` on ticket 106 at HEAD accepted 7870ebc and blob `ba56183c945856b3b51ce7037664ca5446fd8d10`, no cell
declared lost; the read's own checks passed on 52 cells, 0a's pool sha `c7fa38a045488bc0` held (the read stops
otherwise). Exit 0, stderr empty, 73 lines, `/scratch2/diogoneiss/trident-2026-12-10-h-sentinels/read.out`, copied
unedited below.

**Calls, by the rule fixed above (all thresholds nominal):**

| Target | Line | Covered | Rule's numbers | Call |
|---|---|---|---|---|
| H from K | new tables | 42 of 48 | p̄ 0.875, p̄ − t·SE 0.758 (so p̄ + t·SE 0.992); binomial refuted at ≤ 39; Clopper–Pearson lower bound 0.768 | not refuted |
| H from K | `gas-drift` | 13 of 13 | refuted at ≤ 9; Clopper–Pearson lower bound 0.794 | not refuted |
| H from KC | new tables | 32 of 36 | p̄ 0.889, p̄ − t·SE 0.776 (p̄ + t·SE 1.002); binomial refuted at ≤ 28; lower bound 0.764 | not refuted |
| H from KC | `gas-drift` | 9 of 9 | refuted at ≤ 5; lower bound 0.717 | not refuted |

- **Both targets not refuted** ("refuted when any line is refuted"). Beside, no call: `biodeg` 10 of 12 (H from K)
  and 8 of 9 (H from KC).
- **What follows, as written before the read and in the note of 14:29:** E220 (step 0a) did not refute either target
  but its width criterion was met at no level, so by ticket 107's case "a target not refuted whose width fails at a
  level: no column at that level". **No estimated H column follows, whatever these calls.** This study is read for the
  record, and its 52 cells are measured H for Step 2 (the disclosed default).
- **Do not read coverage as support for the estimator.** The band is E220's, two to three times wider than the 1%
  margin the verdicts use; a wide band covers easily. Every Clopper–Pearson lower bound is under 0.90 (0.717 to
  0.794); 42 of 48 is 87.5%, 32 of 36 is 88.9%.
- **The clustered rule's non-monotone range** (32 to 40 of 48 from K, 24 to 29 of 36 from KC) does not hold either
  count, so the call does not depend on it. On the new tables the 6 misses from K fall 3 at 20nan and 1 at each other
  level; from KC 1, 1 and 2 at 40, 60 and 80nan.
- **Already seen before this read, after the freeze line:** the nine `SQ` runs (E215, read 14:35) and the twelve
  `biodeg` runs (E217, read 16:42). Two of 73 sentinels from K had x outside the training side's range (each counted).
- **Machine and table are confounded** in the by-machine counts (gorgona8 holds E197's tables and `gas-drift`, medusa1
  E198's and E200's), as the ticket said; no cause is given.
- **The expectation:** the new-tables line not refuted (about 60) and the `gas-drift` line not refuted (about 55) both
  held, and the target not refuted (about 35) held for both targets.
- No ADR or default change. The freeze's hold on `report_common.py`, `src/training/config.py`, `src/training/types.py`
  and `h_estimator_report.py`, and on the pool's promoted files and tags, is released with this read.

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
  gas-drift_20nan s42: finetune_seconds per fold 1298 to 1306
  gas-drift_40nan s42: finetune_seconds per fold 1291 to 1308
  gas-drift_60nan s42: finetune_seconds per fold 1247 to 1330
  gas-drift_80nan s42: finetune_seconds per fold 997 to 1704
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
checks passed: 52 cells ({'gorgona8': 16, 'medusa1': 36}), 44 with numerical metrics; one finished run each, five folds, loss checkpoint and no calibration, every other recorded hyperparameter the recorded run's (DECODE_PATIENCE 0); every column the read and the gate use with no null; H, K and KC keys as report_common resolves them, with equal cell counts; no epochs_trained, no uncalibrated family; store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 52

0a frozen at 7870ebc9731c35d9e1e327213090020bbfe7a7b4, scripts/experiments/h_estimator_report.py blob ba56183c945856b3b51ce7037664ca5446fd8d10

H from K, 0a's frozen band, per run (2 of 73 sentinels with x outside the training side's x range, each counted):
  new tables: 42 of 48 covered; by level 20nan 9 of 12; 40nan 11 of 12; 60nan 11 of 12; 80nan 11 of 12; by machine (no call) gorgona8 11 of 12; medusa 31 of 36
    call: not refuted (clustered by table, 12 tables, mean share 0.875; P(refuted) at true coverage 90% 0.03, 80% 0.50, 70% 0.93, 50% 1.00 (nominal, independent runs); lower bound p̄ − t·SE 0.758; nominal binomial on 48: refuted at ≤ 39, not refuted, Clopper-Pearson lower bound 0.768)
  gas-drift: 13 of 13 covered; by level 20nan 4 of 4; 40nan 4 of 4; 60nan 4 of 4; 80nan 1 of 1; by machine (no call) gorgona8 6 of 6; medusa 7 of 7
    call: not refuted (exact binomial, nominal (one table): refuted at ≤ 9 of 13; P(refuted) at true coverage 90% 0.03, 80% 0.25, 70% 0.58, 50% 0.95; Clopper-Pearson lower bound 0.794)
  biodeg (beside): 10 of 12 covered; by level 20nan 2 of 3; 40nan 2 of 3; 60nan 3 of 3; 80nan 3 of 3; by machine (no call) gorgona8 10 of 12
  E219, H from K: not refuted (refuted when any line is refuted)

H from KC, 0a's frozen band, per run (0 of 54 sentinels with x outside the training side's x range, each counted):
  new tables: 32 of 36 covered; by level 40nan 11 of 12; 60nan 11 of 12; 80nan 10 of 12; by machine (no call) gorgona8 8 of 9; medusa 24 of 27
    call: not refuted (clustered by table, 12 tables, mean share 0.889; P(refuted) at true coverage 90% 0.02, 80% 0.38, 70% 0.83, 50% 1.00 (nominal, independent runs); lower bound p̄ − t·SE 0.776; nominal binomial on 36: refuted at ≤ 28, not refuted, Clopper-Pearson lower bound 0.764)
  gas-drift: 9 of 9 covered; by level 40nan 4 of 4; 60nan 4 of 4; 80nan 1 of 1; by machine (no call) gorgona8 4 of 4; medusa 5 of 5
    call: not refuted (exact binomial, nominal (one table): refuted at ≤ 5 of 9; P(refuted) at true coverage 90% 0.01, 80% 0.09, 70% 0.27, 50% 0.75; Clopper-Pearson lower bound 0.717)
  biodeg (beside): 8 of 9 covered; by level 40nan 2 of 3; 60nan 3 of 3; 80nan 3 of 3; by machine (no call) gorgona8 8 of 9
  E219, H from KC: not refuted (refuted when any line is refuted)

(not refuted is not passed: an estimated H column needs this, 0a's pass and 0a's width criterion; per level and per machine carry no call; the thresholds are nominal, see ticket 106)
```

</details>
