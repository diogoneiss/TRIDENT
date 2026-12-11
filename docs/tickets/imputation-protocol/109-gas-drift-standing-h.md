# Does the default decoder at H, the deployable readout, keep E190's standing on `gas-drift` against the bar and E210's against TabPFN v2, on E190's seeds? (E222; pre-registered 2026-12-10 19:38 GMT-3)

This ticket was written and committed before the study's first cell. It has no smoke run: the queues start on the
runner's `--selftest`; the lead checks medusa1's first finished cells by hand on gorgona8, and gorgona8's chain checks
its round 1 before it starts round 2 (below).

- **Why:** on `gas-drift`, the development wide table (ADR 0026, the table roles: development tables may be tuned on,
  confirmation tables may not), the default's standing was read on K or KC, the oracle readouts (ADR 0015, the
  checkpoint chosen on the validation rows' own gaps; ADR 0027, the output calibrated on them from 40nan up): E190
  ([79](79-wide-table-standing.md)) against the bar, E210 ([97](97-wide-table-tabpfn.md)) against TabPFN v2 (ADR 0028,
  the offline member of the strong tier), both on seeds 42, 7 and 13. H, the loss checkpoint with no calibration
  (ADR 0024), is the only deployable readout. Step 2 of the plan
  [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md) lists first "`gas-drift` standing and against
  TabPFN on E190's seeds (12 cells, 9 to 17 h; TabPFN's files reused)". E220 ([107](107-h-estimator.md), step 0a, the
  estimator of H from K and KC) gave no estimated H column anywhere, so Step 2 needs measured H. E219
  ([106](106-h-sentinels.md), step 1d, the estimator's sentinels) already runs seed 42 at the four levels at H on
  gorgona8: 4 of the 12 cells.
- **The user's go:** "concordo com tudo, va" (2026-12-09 15:24 GMT-3) to the plan, whose decision 5 amended ADR 0024:
  every new imputation study runs H as headline with calibration none, K and KC beside.
- **The user's decision (2026-12-10, about 18:10 GMT-3), label verbatim: "Os dois (Recomendado)".** Densify E221
  ([108](108-new-tables-k-seeds-h.md), the new tables at H on their K seeds, running on medusa1) and, in parallel on
  medusa1, run Step 2's first family: `gas-drift` at H on E190's seeds (seed 42 already runs in E219), one `gas-drift`
  cell beside the small cells on each 32 GB card. Asked after the user wrote that medusa1 looked underused.
- **The lead's placement (2026-12-10, about 19:00 GMT-3, before this commit; no cell run):** seed 13 stays on
  medusa1, two queues, one `gas-drift` cell a card beside E221; seed 7 trains on gorgona8 after E219's chain ends.
  The ground is ADR 0035 (the user's standing rule: a study may split its cells between the servers by seed, and both
  arms of a pair stay on one machine): seed 7's recorded K run (E190) and its TabPFN file (E210) were both made on
  gorgona8. So every one of the 12 cells is a second readout on the machine of its recorded run and of its TabPFN fit.
  This moves seed 7 off the decision's "on medusa1" (departure (b)).
- **Task:** T86 (state the imputation results on H, the deployable readout).
- **How this family was chosen (disclosure):** "`gas-drift` standing and against TabPFN on E190's seeds" was fixed in
  the plan on 2026-12-09 at 13:27 GMT-3 (commit 674bae0), before any H read of this plan. The user picked when it runs
  after seeing E215's, E216's, E217's, E218's and E220's outcomes; the cells are the family's, all of them, and none
  was chosen on a read.
- **Code:** no training code changes, flags only. No file under `src/`, `train.py`, `datasets/`, `pyproject.toml` or
  `uv.lock` changes; no frozen script of E190, E210, E219, E220 or E221 changes. The new scripts import them.
  - `scripts/experiments/gas_drift_h_run.py` (new): the 8 cells, each with the configuration of its recorded K run and
    `--decode_checkpoint loss --decode_calibration none --score_induced_checkpoint --score_calibrated` (E219's
    `RECIPE`, imported from `h_sentinel_run.py`). `train` refuses a cell on any host but its seed's (`MACHINE_OF`:
    seed 13 medusa1, seed 7 gorgona8) and any thread count but its machine's (8 on medusa1, 2 on gorgona8).
    `QUEUES` holds an explicit deal per machine: medusa1 `--todo <q> 2`, gorgona8 `--todo <q> 4` (one cell a queue).
    `--units` lists them. `--selftest` restates the recorded runs' hosts over the store's `host` tags and the `host`
    of every TabPFN sidecar (`.env.json`) on the disk, asserts that each seed trains on its recorded run's host and the
    deal (on medusa1 also against E210's `progress.log`, below), and checks every unit's configuration against its recorded run where
    that run is on the disk. It points E219's `recorded_run` at its own lookup (E210's medusa1 run for seed 13, below),
    so E219's configuration check, checks and gate read the right recorded run.
  - `scripts/experiments/gas_drift_h_report.py` (new): `--checks [--partial]`, `--gate`, `--selftest` and the read.
    The checks and the gate are E219's (`h_sentinel_report.py`), pointed at this study's state, tag, units and ticket.
    The read prints E190's per-variant lines (`wide_table_report.block`, unchanged, on runs whose headline is H) and
    E210's lines against TabPFN at H (`wide_tabpfn_report`'s rule and printing, `tabpfn_report._with_tabpfn` for the
    files).
  - `scripts/experiments/gas_drift_h_chain.sh` (new): the medusa1 chain (seed 13), launched by hand after the push.
  - `scripts/experiments/gas_drift_h_chain_gorgona8.sh` (new): the gorgona8 chain (seed 7), launched by hand once
    E219's chain has ended; it refuses before. It starts its round 2 only once round 1's two cells are finished and
    pass `--checks --partial`, as E219's chain gated its `gas-drift` rounds.
  - Both Python files pass mypy strict; both `--selftest` pass (Notes).

## What is already seen (no score was read for this ticket)

- **K and KC on these seeds are published, against the bar and against TabPFN.** E190's Outcome (ticket 79): the
  default's output better than the bar's best on all four variants, supported, with per-variant means, intervals and
  per-seed differences, and the strong tier beside; its seed-13 runs are gorgona8's. E210's Outcome (ticket 97):
  better than TabPFN v2 on all four, "decoder ahead", per variant and per seed, with seed 13 from E210's own medusa1
  runs, the recorded runs of this study's seed-13 cells. So a variant-level H − K or H − KC follows from this read by
  one subtraction. This study prints neither.
- **H on `gas-drift` on other seeds is published.** E215 ([102](102-wide-huber-h.md), the Huber loss term at H on
  E212's seeds 7346, 3918 and 5207, 20 to 60nan; read 14:35 GMT-3): its default arm `SQ` at H against the bar and
  missForest is printed beside in its Outcome. Other seeds, other trainings: never pooled with this study and never
  differenced against it (the lead's rule: E212 and E215 are never set against E190 or E210).
- **E219's four seed-42 cells hold H, K and KC, and no one has read their H.** Two (20 and 40nan) finished at 16:38;
  60 and 80nan run on gorgona8 until about 19:40 to 22:00 GMT-3. E219's read is pending and prints coverage only: per
  cell, whether H lies inside E220's band around K (or KC). That partly reveals H − K on these four cells, as ticket
  106 says.
- **E220 is done:** H from K and from KC not refuted, the width criterion not met at any level, so no estimated H
  column (ticket 107, Outcome).
- **Read before this ticket's commit, none on these seeds at H:** E220 (step 0a's pool of nine development and
  confirmation tables, 14:26 GMT-3), E215 (`gas-drift` on E212's seeds, 14:35), E217 (`biodeg`, a confirmation table,
  16:42), E218 (the bigger encoder off MCAR on `pendigits` and `letter`, 16:46). E216 (the new tables at H on E201's
  seeds, 11:39) printed no `gas-drift` number. The user's decision came at about 18:10, after all of them.
- **Not seen:** H of any of the 12 cells, by any read.

## Order against E219's read

- This study's read prints H per variant over three seeds, one of them E219's seed-42 cell. K and KC per variant on the
  same seeds are published (tickets 79 and 97), so it would give E219's `gas-drift` sentinels' y by subtraction. **So
  this read waits for E219's read.** The read refuses unless ticket 106 at HEAD holds a heading `## Outcome`, as
  E221's does. Nothing in a cell depends on either read; seed 7's cells may still train when E219's read is made.
- `--checks` and `--gate` print no score and may run at any time.

## What this study is and is not (disclosures)

- **A measurement of H on E190's seeds, read by E190's rule and by E210's.** Its outcome is about H against the bar
  and against TabPFN v2 on `gas-drift` (MCAR) on these seeds. Never pooled with E215, never differenced against E190's
  or E210's K or KC, although those numbers are published.
- **Every new cell is a second readout expected, on the machine and thread count of its recorded K run; the gate
  shows it.** The baseline cache key (hostname, library versions, the baselines' source files, the data and the
  cells; `src/training/baseline_cache.py`) holds no thread count, and none of those sources nor `uv.lock` changed
  since 2026-11-20, so each cell should hit its recorded run's entries. A hit is expected, not checked. Both gate
  groups are expected equal, as E219's gate was on its same-machine cells.
  - **Seed 13 on medusa1, at 8 threads.** E190 holds its own seed-13 runs, on gorgona8 at 2 threads; this study does
    not use them. Seed 13's recorded K run is E210's medusa1 run (tag `wide-table-tabpfn-2026-12-06`, `host = medusa`,
    8 threads a cell), because E210 moved seed 13 whole to medusa1 (the user's "use a medusa1 tb", ticket 97): it
    reran the default's four seed-13 cells there and fitted TabPFN for seed 13 there, and E210's Outcome on seed 13
    was read from those runs. Seed 13's TabPFN files exist only from medusa1 (gorgona8's own
    `trident-2026-12-06-wide-tabpfn/tabpfn` holds seeds 42 and 7 only; its `medusa1/tabpfn` is the copy). Reading
    seed 13 from E190's gorgona8 run would put H on gorgona8 and its TabPFN pair on medusa1, against ADR 0035
    decision 2.
  - **Seed 7 on gorgona8, at 2 threads.** Its recorded K run is E190's (tag `wide-table-standing-2026-11-25`,
    `host = gorgona8`) and its TabPFN files were computed on gorgona8 (E210). E190 ran it through `c15_queue.sh`,
    which hard-coded `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 2 from 03bdd3f until 75642aa
    (2026-11-27 00:28 GMT-3), after E190's last cell (2026-11-26 16:27 GMT-3); its `progress.log` lines are that
    script's, and ticket 79 says "caps each process at 2 CPU threads". The store records no thread count (E190's
    seed-7 parents carry the tags `host` and `torch_version` and no parameter about threads) and the recorded
    `hyperparameters.json` holds none, so the count is derived from the script, not read from a record.
  - With E219's seed-42 cells (gorgona8, 2 threads, second readouts of E190's runs expected; no `gas-drift` gate of
    E219 is recorded yet), seeds 42 and 7 sit on gorgona8 at 2 threads and seed 13 on medusa1 at 8. Machine and
    threads are confounded with seed across the three seeds, as they were in E210's read; ADR 0035 accepts a split by
    seed, and its equivalence check (E96) held within ±1% on imputation.
- **TabPFN's files are E210's, reused** (`/scratch2/diogoneiss/trident-2026-12-06-wide-tabpfn/tabpfn` for seeds 42
  and 7, computed on gorgona8; `…/medusa1/tabpfn` for seed 13, computed on medusa1 and copied by hash; medusa1's own
  `/scratch/diogoneiss/trident-2026-12-06-wide-tabpfn/tabpfn` holds seed 13's). TabPFN does not depend on the
  decoder's checkpoint. On 2026-12-10 all 12 are present, five folds each, on their recorded K runs' cells and on the
  cells of E219's two finished seed-42 runs, by the mean fill's `rmse_num_z` on both populations (equality asserted
  within 1e-9, no value printed; Notes).
- **So every H against TabPFN pair sits on one machine,** as ADR 0035 decision 2 asks: seeds 42 and 7 on gorgona8's
  3090 Ti, seed 13 on medusa1's 5090s. The bar is within each run, so on one machine too.
- **K and KC are logged beside in every run and are not read here.** This study prints no K, no KC and no H − K.
- **Development table** (ADR 0026): a reading may inform a choice on `gas-drift`; nothing here touches `nomao`.
- **MCAR only, the default configuration as each recorded K run resolved it.** GBDT baselines are members of the bar
  as in every run; the study makes no statement about them by name.

## Hypothesis and expectation (the lead's guess, written before the first cell)

- **Hypothesis:** at H the default keeps both standings: better than the bar's best on all four variants (E190's call,
  supported) and better than TabPFN v2 on at least three with none worse (E210's call, decoder ahead).
- **Expectation (percent):** against the bar, supported about 85, mixed about 15, refuted under 1. Against TabPFN,
  decoder ahead about 70, mixed about 28, TabPFN ahead about 2.
- **Reasons:** E190's leads over the bar are wide at 40 to 80nan and clear at 20nan. From 40nan up H also loses the
  calibration KC carries (ADR 0027), so 60 and 80nan are where H is likeliest to fall behind. E210's leads over
  TabPFN are narrower than E190's over the bar, so an H − KC loss at 80nan is the likeliest way to a mixed call there.
  The closest evidence is E215's read (14:35): `gas-drift` at H against the bar, on E212's other seeds. This guess was
  written after that read was seen, so it is not independent of it.

## Design and rule (fixed before the first cell)

- **Arm:** `default`. Each cell runs the imputation defaults of the checkout with the recipe and no other flag. MLflow
  tag `experiment = gas-drift-standing-h-2026-12-10`, `arm = default`. Threads a cell as the recorded run's: 8 on
  medusa1 (`QUEUE_THREADS=8`, E210's seed 13), 2 on gorgona8 (`QUEUE_THREADS=2`, E190's seed 7); `train` refuses any
  other count on each machine.
- **Cells (the user's decision; placement by seed, the lead's, above):** `gas-drift_20nan`, `_40nan`, `_60nan` and
  `_80nan` on seeds 7 and 13: 8 runs, five folds each, seed 13's on medusa1 and seed 7's on gorgona8. With E219's four
  seed-42 cells, the 12 of E190's design (asserted by `--selftest`).

  | seed | recorded K run (tag, store `host`, threads) | trains on | kind | TabPFN file computed on |
  |---|---|---|---|---|
  | 42 | E190, `wide-table-standing-2026-11-25`, gorgona8, 2 | gorgona8 (E219, ticket 106) | second readout (expected) | gorgona8 |
  | 7 | E190, `wide-table-standing-2026-11-25`, gorgona8, 2 | gorgona8 (this study), 2 threads | second readout (expected) | gorgona8 |
  | 13 | E210, `wide-table-tabpfn-2026-12-06`, medusa, 8 | medusa1 (this study), 8 threads | second readout (expected) | medusa1 |

- **Configuration:** per cell, today's resolved configuration equals the recorded K run's `hyperparameters.json` on
  every key but `DECODE_CHECKPOINT` and `DECODE_CALIBRATION`, and the keys new since are exactly `{DECODE_HUBER_DELTA:
  0.0}` (E219's `check_configuration`). The recorded run is `induced`/`none` at 20nan and `induced`/`gaps` from 40nan,
  with `DECODE_PATIENCE` 0, so H, K and KC of a cell come from one trajectory. `--selftest` on gorgona8 checked all 12
  recorded files (E210's medusa1 copy included); on medusa1 it checks seed 13's 4, whose 12 files (`hyperparameters.json`,
  `raw_fold_metrics.csv` and the TabPFN CSV of each) hash equal on both machines (Notes).
- **Source freeze:** both machines launch from the same commit. Before its first cell, `git diff --quiet <launch> --
  src train.py datasets pyproject.toml uv.lock scripts/experiments/gas_drift_h_run.py
  scripts/experiments/h_sentinel_run.py scripts/experiments/wide_table_run.py scripts/experiments/c15_queue.sh` holds
  (the runner and the frozen runners it imports included), and on medusa1 `git rev-parse HEAD` equals the launch
  commit; gorgona8's chain starts hours later on the checkout where notes are committed, so there the launch commit
  need only be in HEAD's history. Both chains refuse otherwise and check the path diff again at their end (logged);
  gorgona8's also before each of its two rounds. On a relaunch to rerun a failed cell, the launch commit must be in
  HEAD's history and the path diff must still hold. This commit touches none of E219's or E221's frozen paths. Only the training path is
  frozen, as in E221's chain: the report and the report modules it imports are not, so a report fix before the read
  does not block a relaunch; the chain's final `--checks` and `--gate` print no score. The report's `checks passed`
  line also decides gorgona8's round 2 (below), so a report edit while round 1 runs changes that check: none is made
  before the chain's round-2 decision is logged.

### The read (after E219's read, all 8 cells, the copy and the full checks)

- **Runs:** per variant, E190's three seeds in E190's order, 42, 7, 13: E219's cell (from E219's state, tag
  `h-sentinels-2026-12-10`) and this study's two. 12 runs, each checked by E219's checks under its own study's tag,
  state and `LOST` lines before anything is read. The read refuses unless all 12 are there.
- **Readout:** induced cells, `impute_score`, the run's headline, H by its configuration and store tags (E219's
  checks: `DECODE_CHECKPOINT` loss, `DECODE_CALIBRATION` none and `DECODE_PATIENCE` 0 in `hyperparameters.json` and
  in the store). The code's assertion that the headline equals `report_common.model(…, "H")` holds by construction
  and proves nothing more.
- **E190's rule, as `wide_table_report.block` applies it, with H in place of the default's output:** per variant, H
  minus the bar's best baseline by run (`report_common.opponent(frame, "bar")`: the best of mean/mode, kNN-5, kNN-10,
  HGB and LightGBM, chosen once per run on its cross-validation mean), 15 (seed, fold) pairs, `report_common.verdict`:
  **better** (or **worse**) when the plain 95% t interval of the pooled differences lies below (above) zero and every
  seed's mean difference agrees in sign; **equivalent** when neither holds and the interval lies within 1% of the
  opponent's mean; otherwise no difference. **Study call against the bar:** **supported** with "better" on all four
  variants, **refuted** with "better" on none, **mixed** otherwise.
- **E210's rule, against TabPFN v2:** per variant, H minus TabPFN's `impute_score` on the same 15 pairs, the same
  verdict, margin 1% of TabPFN's mean. **Study call:** **decoder ahead** with "better" on at least 3 of 4 and "worse"
  on none; **TabPFN ahead** with "worse" on at least 3 and "better" on none; **mixed** otherwise. This study-level
  rule is E210's, which E210's agent chose at its pre-registration, not the user (ticket 97, Outcome); E222 inherits it
  unchanged.
- **Two calls, never merged into one.**
- **Beside, no call:** E190's block lines (H against the strong tier the runs log, `strong_live`; every scored
  imputer's mean `impute_score`, `rmse_num_z` and `mae_num_z`; the mean fill's `rmse_num_z` per fold) and E210's (H
  against TabPFN on `rmse_num_z` and `mae_num_z`; H against the strong tier with TabPFN in it, ADR 0028). E210's
  "TabPFN against `strong_live`" and TabPFN's fit seconds hold no H and are not printed.
- **What each call means, written now:**
  - **against the bar, supported:** on `gas-drift` (MCAR), on E190's seeds, the deployable decoder keeps E190's
    standing against the bar at every level; **refuted:** at H it is better than the bar at no level (nothing here
    says why, and no K is set beside it); **mixed:** the per-variant calls are reported as they are, with no
    table-level sentence.
  - **against TabPFN, decoder ahead:** at H the default is better than TabPFN v2 on at least three of the four levels
    and worse on none (no more than that: one level may be "no difference" or "equivalent"); **TabPFN ahead:**
    TabPFN v2 is ahead of the deployable decoder on this table, and any sentence on E210 must say it was read on an
    oracle readout; **mixed:** the per-variant calls as they are, no table-level sentence.
  - Whatever the calls: one development table, MCAR, three seeds on two machines (42 and 7 on gorgona8, 13 on
    medusa1); no default change and no ADR;
    nothing on `nomao`. The thesis sentence is the user's.
- **Read once,** on gorgona8: `gas_drift_h_report.py` with no argument, `QUEUE_STATE` set to gorgona8's state. It
  checks the order (E219's Outcome), runs the full checks of both studies' cells (the store included) and of the 12
  TabPFN files, then prints the four variants and the two calls.
- **Lost cells.** A cell that fails reruns alone and unchanged until it finishes (the chain relaunched). No cell is
  dropped by choice. If one cannot finish, a dated amendment declares it with a line `LOST <variant> seed <seed>` at
  column 0, and the read refuses the incomplete set; what then is the user's.

## Gate (no score, never blocks)

- `gas_drift_h_report.py --gate` runs E219's gate on every finished cell against its recorded K run, as counts of
  cells, exactly and within 1e-9: the loss and induced epochs; K beside against the recorded headline at 20nan and its
  `uncalibrated` family from 40nan; K beside on the masked cells; KC beside against the recorded headline from 40nan;
  every baseline column.
- **Two groups by machine, printed apart, both expected equal:** seed 13 on medusa1 against E210's medusa1 runs (8
  threads) and seed 7 on gorgona8 against E190's gorgona8 runs (2 threads). Same machine and threads in both.
- **The gate changes neither the rule nor the read.** A cell that differs still counts; the note lists what differed
  and whether the cache missed.
- On medusa1 the gate covers seed 13's cells (E190's runs are not on its disk); gorgona8 gates its own seed-7 cells
  at its chain's end and all 8 after the copy.

## Checks (no score)

`gas_drift_h_report.py --checks` exits 0 only when every expected cell has (`--partial`: every finished cell), through
E219's checks:

- one finished run, five folds;
- `loss`/`none`, `DECODE_PATIENCE` 0, and the recorded configuration but for the readout;
- the H, K and KC keys as `report_common.readout_key` resolves them; the headline, K and KC beside, K beside on the
  masked cells, their cell counts, both epoch columns, `total_seconds` and `finetune_seconds`, all with no null; equal
  cell counts across H, K and KC; no `decode/epochs_trained` and no `uncalibrated` family;
- on medusa1, seed 13's cells; on gorgona8, its own seed-7 cells (under `<state>/results`) and seed 13's from
  medusa1's copy (under `<state>/medusa1/results`), and in the store, for each found cell: one `FINISHED` parent under
  the tag with its machine's host (`gorgona8` for seed 7, `medusa` for seed 13), `decode_checkpoint = loss`,
  `decode_calibration = none`, `decode_patience = 0`, no other parent of the cell `RUNNING`, and one mirror;
- **the TabPFN files on the disk** (gorgona8 all 12, medusa1 seed 13's 4): present, five folds, and on the recorded K
  run's cells and each found cell's by the mean fill's `rmse_num_z` on both populations, within 1e-9 (E210's
  tolerance).

It prints `finetune_seconds` per cell, which is a time, not a score. `--checks` run while a queue trains can catch a
cell between its parent and its mirror (ticket 106, 13:32 note); rerun it once the mirror exists.

**What blocks what:**

- Each chain starts its queues only on the source freeze, the runner's `--selftest` and its memory check: medusa1
  each card at most 16,000 MiB used at the start; gorgona8 its one card under 2,000 MiB, and only once the last line of
  E219's `chain.log` is its `chain end` (E219's last `gas-drift` round holds the card until then).
- **First-cells smoke, by hand.** medusa1: each queue starts with a seed-13 cell on the card E210 ran it on (20nan on
  card 0, 40nan on card 1). When they finish, the lead creates gorgona8's directories (`mkdir -p
  /scratch2/diogoneiss/trident-2026-12-10-gas-drift-h/medusa1/results
  /scratch2/diogoneiss/trident-2026-12-10-gas-drift-h/manual-first`), copies them with `rsync -a
  medusa1:/scratch/diogoneiss/trident-2026-12-10-gas-drift-h/results/
  /scratch2/diogoneiss/trident-2026-12-10-gas-drift-h/medusa1/results/` and runs `--checks --partial` and `--gate`
  there into `<state>/manual-first/`. A failed check (not a gate difference) stops what is left on medusa1 by a STOP
  file in its state (cells already running finish, and stand or not by the amendment), and an amendment names the
  cause before any relaunch.
- **gorgona8's round 2 waits on round 1's checks, in the chain.** Each gorgona8 queue holds one cell, so a check by
  hand after round 1 could stop nothing. When round 1 (20 and 40nan) ends, the chain starts queues 3 and 4 (60 and
  80nan) only if the runner's `--todo 1 4` and `--todo 2 4` list nothing (both cells finished) and `--checks
  --partial` exits 0 with 2 to 4 of gorgona8's cells on its `checks passed` line (into `<state>/checks_round1.out`);
  otherwise it logs why, skips round 2 and goes to its end checks. That check covers whatever copy of medusa1's cells
  is under `<state>/medusa1/results` too, so a failed check on a copied cell (one copied mid-mirror, say) also holds
  round 2; the cause is named in an amendment, and a relaunch of the chain resumes (round 1's queues find nothing to
  do, the check runs again, then round 2). The lead's own `--checks --partial` and `--gate` on gorgona8's round-1
  cells, into `<state>/manual-first/`, are then optional.
- A TabPFN file that does not match its cell's cells (the mean fill beyond 1e-9) is a failed check like any other.
- At the end each chain runs `--checks` (medusa1, its own cells) or `--checks --partial` (gorgona8, its own cells and
  whatever copy of medusa1's is there, and the store) and `--gate`. Then the last copy, and on gorgona8 the full
  `--checks` and `--gate` over all 8.
- The read waits for E219's read, then for the full checks on gorgona8.

`--selftest` (no real run) covers: the guard on E219's Outcome; the 12 units; each seed's TabPFN host in
`wide_tabpfn_run.MACHINE`, which `tabpfn_dir` reads, equal to its recorded K run's host; on fabricated cells of all twelve (E219's
4 and this study's 8), first with the machine set to gorgona8: the checks finding this study's 8 in gorgona8's layout
(seed 7's under `<state>/results`, seed 13's under `<state>/medusa1/results` with their recorded runs under E210's
`medusa1` copy) and printing gorgona8's count first on the `checks passed` line, as the gorgona8 chain's round-2 check
reads it, the gate's two groups by machine, both equal, then a moved loss epoch counted in gorgona8's group
without stopping the gate, the twelve runs assembled across the two states, the TabPFN files matched by the mean fill
on both populations, E190's block reading H as the headline beside K and KC, the calls "supported" and "decoder
ahead", then "TabPFN ahead" when TabPFN's scores are lowered, the bar's call "mixed" with H raised above the bar on one
variant and "refuted" on all four, and a TabPFN file on other cells refused; then with the machine set to medusa1: the
checks finding seed 13's 4, the gate holding 4 in medusa1's group and none in gorgona8's, and seed 13's TabPFN files
matched. It does not cover `read()` itself nor the store check. The store check is first exercised by the lead's check of
medusa1's first copied cells and by gorgona8's round-1 check, hours before the read; a store-check failure there holds
gorgona8's round 2 like any failed check.

## Machines, queues and schedule (2026-12-10, GMT-3)

- **medusa1, seed 13's 4 cells, two queues, one a card** (`--todo <q> 2`; queue 1 on card 0: 20nan, then 60nan;
  queue 2 on card 1: 40nan, then 80nan; each on the card E210 ran it on: E210's medusa1 `progress.log` shows queue 1
  start 20nan then 60nan and queue 2 40nan then 80nan, which the runner's `--selftest` asserts on medusa1, and ticket
  97 launched queue q with `CUDA_VISIBLE_DEVICES=q-1`, as this chain does (that mapping is ticket 97's launch line,
  not asserted); state
  `/scratch/diogoneiss/trident-2026-12-10-gas-drift-h`; gorgona8's copy under
  `/scratch2/diogoneiss/trident-2026-12-10-gas-drift-h/medusa1/results`). Its own state, so E221's STOP file cannot
  stop it. medusa1 is a follower, logging through `MLFLOW_TRACKING_URI`; its checkout gets this commit by `git pull`
  (this commit touches none of E221's frozen paths, so E221's relaunch and end checks hold).
- **gorgona8, seed 7's 4 cells, four queues of one cell, in two rounds on its one card** (`--todo <q> 4`; round 1
  queues 1 and 2, 20 and 40nan; round 2 queues 3 and 4, 60 and 80nan; state
  `/scratch2/diogoneiss/trident-2026-12-10-gas-drift-h`, its cells under `results/`). As E219 held its `gas-drift`
  rounds, and as E190 ran seed 7 (two cells at a time: 40 with 20nan, then 80 with 60nan). The leader: it logs to
  `sqlite:///mlflow.db`. It starts after E219's chain ends (E219's last round, 60 and 80nan, began at 16:39; about
  19:40 to 22:00 by ticket 106).
- **Threads: as each recorded run.** medusa1 8 a cell, 16 in all: its CPU is a Threadripper 7970X, 32 physical
  cores, 64 logical; E221's eight queues take 2 threads each, 16; with these, 32 compute threads on 32 physical cores
  (shared with other users; load 11.05, 7.80, 8.25 at 18:52 with E221's eight queues running). gorgona8 2 a cell, 4 in
  all, on a Ryzen 9 5950X (16 physical cores, 32 logical) with nothing else of E219's left. Threads are then no
  candidate cause if a gate differs, and the recorded walls price the cells.
- **Memory.** medusa1: a `gas-drift` cell held 11,040 to 11,042 MiB on gorgona8's 3090 Ti (E190, two cells a card);
  a cell was never measured on a 5090 (E210's medusa1 cells had no logger). E221 peaked at 3,447 MiB on card 0 and
  2,691 on card 1 with two cells a card (its `gpu_mem.log` to the STOP at 18:09); with four a card since its relaunch
  at 18:23, 4,986 MiB on card 0 and 5,304 on card 1 to 18:52. So about 11 + 5 to 7 = 16 to 18 GB of 32,607 MiB a
  card; the chain refuses if either card holds over 16,000 MiB. gorgona8: two cells a card at H peaked at 22,099 MiB
  of 24,564 in E219's round 1 (20+40nan, at 14:48:45) and 22,103 in its round 2 (60+80nan, at 18:03:41, its log read
  to 19:09 while it runs), as E190's pair did (22,097, two cells of 11,040 and 11,042 MiB). So two cells fit with about
  2,460 MiB left and a third does not; the chain refuses unless the card holds under 2,000 MiB. Each chain's logger
  records the peak.
- **Walls.** medusa1, from E210's seed-13 cells there (`progress.log`, 8 threads, a cache miss, one cell a card,
  E208's smoke beside for its first 35 minutes): 20nan 173 min, 40nan 155, 60nan 136, 80nan 118. Queue 1 sums 309 min,
  queue 2 273; at a cache hit (about 0.6 of a miss, from E219's seed-42 pair on gorgona8: 180 minutes against E190's
  313 and 269) 185 and 164; 20% more for sharing the cards and the CPU with E221. **About 3 to 6 h, most likely 3.5 to
  4 h.** gorgona8, from E190's seed-7 cells (`progress.log`, 2 threads, a cache miss, two cells a card): round 1 295
  min (20nan) and 284 (40nan), round 2 222 (60nan) and 209 (80nan); at E219's hit ratio about 180 and 140 min. **About
  5.5 h at a hit, 8.6 h at a miss.**
- **Schedule, if the ticket commits about 19:38:**

  | time (GMT-3) | medusa1 | gorgona8 |
  |---|---|---|
  | 19:38 | `git pull`; runner `--selftest` by hand; chain starts: freeze, `--selftest`, memory check, two queues | E219's `gas-drift` 60 and 80nan go on (untouched); this study's chain refuses until E219's ends |
  | about 1.5 to 3 h later | first seed-13 cells done | copy, `--checks --partial` and `--gate` by hand |
  | once E219's chain logs its end (about 19:40 to 22:00) | | chain starts: E219's end, freeze, `--selftest`, memory check, round 1 |
  | about 3 to 6 h after medusa1's start | all 4 done; `--checks`, `--gate` | copy; `--checks --partial`, `--gate` by hand |
  | about 3 h after gorgona8's start | | round 1 done; the chain's `--checks --partial` on its 2 cells, then round 2 only if it passes; `--gate` by hand, optional |
  | about 5.5 to 8.6 h after gorgona8's start (2026-12-11, about 01:00 to 06:40 if launched as E219 ends; later by the launch's delay) | | round 2 done; chain's `--checks --partial`, `--gate`; full `--checks`, `--gate` over all 8 |
  | after E219's read | | the read |

- **Every command run by hand** (`--checks`, `--gate`, the read, the runner's `--selftest`) runs with
  `QUEUE_STATE=<state>` exported, as the chains export it; without it both scripts exit 1.
- **No timer.** A STOP file in a machine's state directory stops its queues between cells.
- Nothing reads a cell log (they carry fold scores). Progress is read from `progress.log` and `chain.log`.

## Cost

GPU: about 3 to 6 h on medusa1's two cards, one `gas-drift` cell a card beside E221's; about 5.5 to 8.6 h on
gorgona8's one card after E219, two cells at a time. CPU: sixteen compute threads on medusa1, which with E221's sixteen
fill its 32 physical cores (64 logical); four on gorgona8. gorgona8 also: the copies, the checks and one read.

## Departures from the plan

The plan's Step 2 item is "`gas-drift` standing and against TabPFN on E190's seeds (12 cells, 9 to 17 h; TabPFN's files
reused)".

- (a) **8 new cells, not 12:** E219's four seed-42 cells are on this seed, with this recipe, and are reused (ticket
  106: its cells are measured H for Step 2).
- (b) **Seed 7 on gorgona8, not on medusa1 as the user's decision said:** the lead's placement under ADR 0035 (the
  user's standing rule), so that seed 7's H trains where its recorded K run and its TabPFN file were made. Seed 13
  trains on medusa1 beside E221, as decided. All 8 cells are second readouts.
- (c) **Seed 13's recorded run is E210's medusa1 run**, not E190's gorgona8 run, as in E210 (above).
- (d) **Its own rule: E190's and E210's, two calls.** The plan defines no rule for Step 2. E210's study-level rule
  was chosen by E210's agent, not the user (ticket 97). Two of E210's beside lines hold no H and are not printed.
- (e) **Order:** the read waits for E219's read (above).
- (f) **Cost:** about 3 to 6 h on medusa1 and 5.5 to 8.6 h on gorgona8 for 8 cells, in parallel once E219 ends, at
  or under the plan's 9 to 17 h for 12.
- (g) **Plan order:** Step 2 lists `gas-drift` first; E221 (the second family) ran first on the user's choice, and this
  study runs beside it.

## Notes

- **2026-12-10 19:35 GMT-3, the review's fixes, before the commit and the launch (no score, no cell run).** A review of
  the placement found one medium defect and three small ones; fixed on gorgona8 at 8f78441 plus this commit's files:
  - **Round 2 now waits on round 1's checks** (the medium defect: with one cell a queue, the by-hand check after
    round 1 could stop nothing, since the chain had already started round 2). `gas_drift_h_chain_gorgona8.sh` starts
    queues 3 and 4 only if `--todo 1 4` and `--todo 2 4` list nothing and `--checks --partial` exits 0 with
    `'gorgona8': 2` to `4` first on its `checks passed` line (into `<state>/checks_round1.out`); otherwise it logs why,
    skips round 2 and runs its end checks (What blocks what, above).
  - **The medusa1 deal against E210's own log:** the runner's `--selftest` reads E210's `progress.log` where it exists
    (medusa1 only; gorgona8's copy has none) and asserts each queue's seed-13 cells, in order, equal `QUEUES["medusa1"]`;
    on gorgona8 the deal is asserted as ordered tuples. The queue-to-card mapping stays ticket 97's launch line.
  - **TabPFN host tied to the training host:** the runner's `--selftest` reads the `host` of every session in every
    TabPFN sidecar on the disk (gorgona8: 12; medusa1: seed 13's 4) and asserts it is the seed's recorded K run's host;
    the report's `--selftest` asserts `wide_tabpfn_run.MACHINE` (which `tabpfn_dir` reads) equals `RECORDED_HOST`.
  - **End window:** gorgona8 done 2026-12-11 about 01:00 to 06:40 GMT-3 if launched as E219 ends (5 h 20 min at a hit,
    8 h 37 min at a miss after 19:40 to 22:00), later by the launch's delay. E219's `chain.log` still ends at
    "gas-drift queues 7 8 start" at 19:34.
  - Left as is, disclosed above: the freeze covers the training path only, not the chains or the report modules.
  - `gas_drift_h_run.py --selftest` on gorgona8 (real hostname), exit 0: "… recorded hosts by the store's tags: seeds
    42 and 7 gorgona8 (E190), seed 13 medusa (E210), each seed training there; 12 TabPFN sidecars on this disk fitted on
    their seed's recorded host; 12 units' recorded configuration equal to today's …".
  - Real gorgona8, `QUEUE_STATE` the real state path (absent): `--todo 1 4` `default gas-drift_20nan 7`, `2 4`
    `_40nan 7`, `3 4` `_60nan 7`, `4 4` `_80nan 7`, each exit 0; `--todo 1 2`, `5 4`, `0 4` exit 1; `train` exit 1 for
    seed 13 ("E222 trains seed 13 on medusa1 (hostname medusa), not on gorgona8"), seed 42 ("not a cell of E222") and
    seed 7 at `OMP_NUM_THREADS=8` and unset ("E222 runs at 2 threads a cell on gorgona8 …"). The state stayed absent.
    With a scratch state holding only a `cv_summary.json` for `gas-drift_20nan` seed 7, `--todo 1 4` printed nothing
    and `--todo 2 4` printed `default gas-drift_40nan 7`, both exit 0, as the round-2 check reads them.
  - Hostname stubbed to `medusa`, recorded root a scratch folder linking gorgona8's copy of E210's medusa1 `results`
    and `tabpfn`: `--selftest` exit 0 with "4 TabPFN sidecars on this disk …; 4 units' recorded configuration …";
    with a copy of E210's medusa1 `progress.log` (read over ssh) beside them, exit 0 with "medusa1 deal equal to E210
    progress.log"; with that log's 60nan start moved to queue 2, exit 1 (AssertionError). `--todo 1 2` `_20nan 13`,
    `_60nan 13`; `--todo 2 2` `_40nan 13`, `_80nan 13`; `--todo 1 4` and `3 2` exit 1; `train` seed 7 exit 1 ("E222
    trains seed 7 on gorgona8 (hostname gorgona8), not on medusa"), seed 13 at 2 threads exit 1 ("E222 runs at 8
    threads a cell on medusa1 …").
  - `gas_drift_h_report.py --selftest` exit 0: "… 12 units (E219's 4 and this study's 8); each seed's TabPFN host the
    host of its recorded K run; … the checks find this study's 8 (…) and print gorgona8's count first, as its chain's
    round-2 gate reads it, …". `--gate` on an empty scratch state, exit 0: both groups "expected equal", "0 finished
    cells of 4" each.
  - The gorgona8 chain as a scratch copy (state, E219's log path, Python and the queue invocation stubbed, `nvidia-smi`
    on `PATH`, `frozen()` made to fail on a marker file; real hostname and `git`, launch d39f518), E219's log ending in
    its chain end, the card at 1 MiB: round-1 check passes with 2 cells, both rounds run (4 cell starts, card 0, 2
    threads), end checks, gate, freeze, "chain end", logger stopped; the check exiting 1, or passing with 1 gorgona8
    cell, or a round-1 cell left by `--todo`: "queues 3 4 not launched", 2 starts, then the end checks and "chain end";
    a relaunch whose check finds 4 cells: round 2 runs; the freeze failing between the rounds (marker set during
    round 1): "source freeze FAILED before queues 3 4", 2 starts, the end freeze FAILED logged. The real state
    `/scratch2/diogoneiss/trident-2026-12-10-gas-drift-h` stayed absent.
  - Strict mypy on the two Python files: "Success: no issues found in 2 source files"; `bash -n` OK on both chains;
    `tests/unit/test_typing_gate.py` and `tests/unit/test_experimentation_log_index.py`: "3 passed".
- **2026-12-10 19:12 GMT-3, the placement by seed, before the commit and the launch (no score, no cell run).** On
  gorgona8 at 8f78441 plus this commit's files, after the lead's placement (seed 7 to gorgona8, seed 13 on medusa1):
  - Seed 7's thread count: the store holds no thread tag or parameter on E190's four finished seed-7 parents (tag
    keys with "thread", "omp", "cpu", "host", "torch" or "num_": `host` and `torch_version` only; no such parameter),
    and the recorded `hyperparameters.json` (33 keys) holds none. E190's `progress.log` lines are `c15_queue.sh`'s,
    which at 03bdd3f exported `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`; that line first changed at
    75642aa (2026-11-27 00:28 GMT-3, `QUEUE_THREADS`, default 2), after seed 7's last cell (2026-11-26 16:27). So 2.
  - E190's seed-7 walls (`progress.log`, two cells a card): 20nan 07:50:54 to 12:45:57 (295 min), 40nan 07:50:54 to
    12:35:15 (284), 60nan 12:45:57 to 16:27:43 (222), 80nan 12:35:16 to 16:04:09 (209), all on 2026-11-26.
  - E219's `gpu_mem.log` (gorgona8, one card of 24,564 MiB): round 1 (13:38:41 to 16:38:52) peak 22,099 MiB at
    14:48:45; round 2 (since 16:39:07, still running) peak 22,103 at 18:03:41, read to 19:09; at 19:01 two processes of
    11,044 MiB each. E219's `chain.log` last line at 19:09: "gas-drift queues 7 8 start" (no chain end yet).
  - gorgona8's own `trident-2026-12-06-wide-tabpfn/tabpfn` holds seeds 42 and 7 only; seed 13's files are under its
    `medusa1/tabpfn` (the copy). medusa1 has no `trident-2026-12-10-gas-drift-h` state (nothing launched); its checkout
    at d39f518.
  - `gas_drift_h_run.py --selftest` passed on gorgona8 (real hostname): "8 units, seed 13's 4 on medusa1 in 2 queues
    (one a card, each cell on E210's card), seed 7's 4 on gorgona8 one a queue (rounds 20+40nan, 60+80nan); with
    E219's 4 seed-42 cells E190's 12; recorded hosts by the store's tags: seeds 42 and 7 gorgona8 (E190), seed 13
    medusa (E210), each seed training there; 12 units' recorded configuration equal to today's but for
    DECODE_CHECKPOINT, DECODE_CALIBRATION (and DECODE_HUBER_DELTA 0.0, new since); loss checkpoint and no calibration
    resolved; DECODE_PATIENCE 0".
  - On gorgona8 (real hostname), `QUEUE_STATE` the real state path (absent, so nothing finished): `--todo 1 4` lists
    `default gas-drift_20nan 7`, `--todo 2 4` `_40nan 7`, `--todo 3 4` `_60nan 7`, `--todo 4 4` `_80nan 7`, each exit 0.
    Refused, exit 1: `--todo 1 2`, `--todo 5 4`, `--todo 0 4` ("E222 runs on gorgona8 in queues 1 to 4 only if it
    holds cells, not 1 of 2 on gorgona8"); `train` seed 13 ("E222 trains seed 13 on medusa1 (hostname medusa), not on
    gorgona8"); `train` seed 7 with `OMP_NUM_THREADS=8` and with it unset ("E222 runs at 2 threads a cell on gorgona8:
    launch through c15_queue.sh with QUEUE_THREADS=2"); `train` seed 42 ("gas-drift_20nan seed 42 is not a cell of
    E222"). No `train` was run with a count it accepts.
  - With the hostname stubbed to `medusa` (a `runpy` wrapper in the scratchpad): `--todo 1 2` lists `gas-drift_20nan`
    13 and `_60nan` 13, `--todo 2 2` `_40nan` 13 and `_80nan` 13; refused: `--todo 1 4`, `--todo 3 2` ("E222 runs on
    medusa1 in queues 1 to 2 only if it holds cells, not 1 of 4 on medusa"), `train` seed 7 ("E222 trains seed 7 on
    gorgona8 (hostname gorgona8), not on medusa") and seed 13 at two threads ("E222 runs at 8 threads a cell on
    medusa1: launch through c15_queue.sh with QUEUE_THREADS=8").
  - `gas_drift_h_report.py --selftest` passed: "the Outcome guard; 12 units (E219's 4 and this study's 8); on
    fabricated cells, as gorgona8, the checks find this study's 8 (seed 7's under <state>/results, seed 13's under
    <state>/medusa1/results with its recorded run under E210's medusa1 copy), the gate groups medusa1 and gorgona8, both
    equal, and counts a moved epoch in gorgona8's group without stopping, the twelve runs assemble across both states,
    E210's TabPFN files match by the mean fill on both populations, E190's block reads H as the headline beside K and
    KC, the calls come out supported and decoder ahead, then TabPFN ahead, the bar's call mixed with H raised on one
    variant and refuted on all four, and a TabPFN file on other cells is refused; as medusa1, the checks find seed 13's
    4, the gate holds 4 in medusa1's group and none in gorgona8's, and seed 13's TabPFN files match".
  - `--gate` on an empty scratch state, exit 0: "seed 13 on medusa1, recorded by E210 there at 8 threads, the same
    machine and threads: expected equal; 4 units with the recorded run on this disk … 0 finished cells of 4" and the
    same for "seed 7 on gorgona8, recorded by E190 there at 2 threads". `--checks` was not rerun (it opens the recorded
    runs' and TabPFN files' mean-fill columns; the earlier note's run stands for the files).
  - `bash -n` passes on both chains. The gorgona8 chain was never run as is. A copy with the state, E219's log path,
    Python and the queue invocation stubbed (and `nvidia-smi` stubbed on `PATH`; real hostname, real `git`) refused:
    E219's log absent, and its last line not "gorgona8: chain end" ("E219's chain has not ended … nothing launched"); a
    launch commit not in HEAD's history, on a first start and on a relaunch ("source freeze FAILED: … is not in HEAD's
    history"); a failing runner `--selftest`; the card at 2,000 MiB ("not under 2,000"); two readings ("no reading of
    one card"). On a first start with the launch commit an ancestor of HEAD (8f78441 against d39f518) it ran its whole
    path with the card at 1 MiB: freeze, `--selftest`, memory check, queues 1 and 2 (`CUDA_VISIBLE_DEVICES=0`,
    `QUEUE_THREADS=2`, this runner and state, "of 4"), then 3 and 4, `--checks --partial` and `--gate` with no card,
    freeze at the end, "chain end", logger stopped by `STOPMEM`; a relaunch with the launch commit HEAD ran too. Not
    exercised: the freeze failing between the rounds. The medusa1 chain changed in its comments only.
  - Strict mypy on the two Python files: "Success: no issues found in 2 source files"; `tests/unit/test_typing_gate.py`
    and `tests/unit/test_experimentation_log_index.py`: "3 passed".
- **2026-12-10 about 18:52 GMT-3, the first placement, all 8 on medusa1 (superseded by the note above for the runner, the
  report and the chain; never launched; no score).** On gorgona8 at d39f518 plus this commit's files:
  - `gas_drift_h_run.py --selftest` passed: "8 units on medusa1, 4 in each of 2 queues (one a card), each led by a
    seed-13 cell on E210's card; with E219's 4 seed-42 cells E190's 12; recorded hosts by the store's tags: seeds 42
    and 7 gorgona8 (E190), seed 13 medusa (E210); 12 units' recorded configuration equal to today's but for
    DECODE_CHECKPOINT, DECODE_CALIBRATION (and DECODE_HUBER_DELTA 0.0, new since); loss checkpoint and no calibration
    resolved; DECODE_PATIENCE 0".
  - `gas_drift_h_report.py --selftest` passed: "the Outcome guard; 12 units (E219's 4 and this study's 8); on
    fabricated cells the checks find this study's 8 (seed 13's recorded run under E210's state), the gate groups seed
    13 and seed 7 and counts a moved epoch in seed 7's group without stopping, the twelve runs assemble across both
    states, E210's TabPFN files match by the mean fill on both populations, E190's block reads H as the headline beside
    K and KC, the calls come out supported and decoder ahead, then TabPFN ahead, the bar's call mixed with H raised on
    one variant and refuted on all four, and a TabPFN file on other cells is refused".
  - `--checks --partial` on an empty scratch state, exit 0, stderr empty: "checks passed: 0 cells … store: … for each
    of the 0"; "TabPFN files: 12 of 12 (those on this disk) present, five folds, on the recorded K runs' cells and on
    the 0 found H cells' by the mean fill's rmse_num_z on both populations (within 1e-09)". `--gate` there, exit 0: "0
    finished cells of 4" in each group, the seed-7 group labelled informational (another machine and thread count,
    E206).
  - The read's guard alone (not the read): with E219 bound, ticket 106 at HEAD holds no `## Outcome`, so the read
    refuses now.
  - On E219's two finished seed-42 cells (no score): E219's checks under its own tag and state with this study's
    recorded-run lookup, exit 0, "checks passed: 2 cells ({'gorgona8': 2, 'medusa1': 0}) … store: one FINISHED parent
    with its host, none RUNNING, and its mirror, for each of the 2"; E210's TabPFN files of those two match their
    cells by the mean fill (equality asserted, nothing printed).
  - Refusals on gorgona8: `--todo 1 2` ("E222 runs on gorgona8 in queues 1 to 2 only if it holds cells, not 1 of 2 on
    gorgona8") and `train` ("E222 trains seed 13 on medusa1 (hostname medusa), not on gorgona8"). With the hostname
    stubbed to `medusa`: `--todo 1 2` lists `gas-drift_20nan` 13, `_40nan` 7, `_60nan` 13, `_80nan` 7 and `--todo 2 2`
    `_40nan` 13, `_20nan` 7, `_80nan` 13, `_60nan` 7; `--todo 1 4`, `--todo 3 2`, seed 42 (E219's) and two threads
    refused.
  - The chain refuses on gorgona8 ("E222 runs on medusa1 (hostname medusa), not on gorgona8"). A copy with the host
    check, the state, Python, `nvidia-smi` and the queue script stubbed ran its whole path on a scratch state:
    freeze, `--selftest`, memory check, two queues on cards 0 and 1 at 8 threads with this runner, `--checks`,
    `--gate`, freeze at the end. Refused: an empty `MLFLOW_TRACKING_URI`; a card at 17,000 MiB; a first start whose
    HEAD is not the launch commit; a relaunch whose frozen paths differ from the launch commit. A relaunch with the
    launch commit in HEAD's history ran. `bash -n` passes.
  - Strict mypy on the two Python files: "Success: no issues found in 2 source files"; `tests/unit/test_typing_gate.py`
    and `tests/unit/test_experimentation_log_index.py`: "3 passed".
  - medusa1 (read-only looks, 18:21, 18:39 and 18:52): Threadripper 7970X, 32 physical cores, 64 logical; at 18:52
    load 11.05, E221's `gpu_mem.log` peaks since 18:23 4,986 MiB (card 0) and 5,304 (card 1). At 18:21 the checkout was at b0d8ff0 with E221's queues
    stopped by its STOP file but for queue 2's last cell (`texture_40nan` 4586, 1,366 MiB on card 1); at 18:39 at
    d39f518, E221's eight queues running since 18:23, 4,986 MiB on each card, only E221's processes on the GPUs.
    E210's four seed-13 runs and TabPFN files there,
    and the 12 files (`hyperparameters.json`, `raw_fold_metrics.csv`, TabPFN CSV) hash equal to gorgona8's copies.
    `git diff d39f518 -- src train.py datasets pyproject.toml uv.lock scripts/experiments/h_sentinel_run.py
    scripts/experiments/wide_table_run.py scripts/experiments/c15_queue.sh` is empty, and `git diff --stat 9dfa575 HEAD`
    over those and the imported report modules is empty.

- **2026-12-10 20:54 GMT-3, launched; first cells checked by hand (no score).** Commit 4482435 pushed. medusa1 pulled to
  it (E221's frozen paths and chain unchanged from d39f518); the runner's `--selftest` by hand: "… 4 TabPFN sidecars
  on this disk fitted on their seed's recorded host; medusa1 deal equal to E210 progress.log; 4 units' recorded
  configuration equal …". Its chain started 19:39:27 (cards at 5,950 and 5,716 MiB before the queues, E221 beside).
  gorgona8's chain started 19:57:10 once E219's chain had ended (card at 1 MiB), round 1 (20 and 40nan, seed 7).
  - Seed 13's 20nan and 40nan cells done at 20:48:55 and 20:48:40 (about 70 minutes; a cache hit). E222's medusa1
    memory peak so far 15,159 MiB on a card of 32,607, E221's eight cells beside.
  - On medusa1, into `<state>/manual-first/`: `--checks --partial` exit 0, stderr empty (seed 7's units left to
    gorgona8; "TabPFN files: 4 of 12 (those on this disk) present … on the 2 found H cells'"); `--gate` exit 0: seed
    13's group "2 finished cells of 4", every line equal on 2 of 2, KC beside on 1 of 1.
  - The two finished cells, and only they, copied to gorgona8's `<state>/medusa1/results/`. On gorgona8: `--checks
    --partial` exit 0, stderr empty: "checks passed: 2 cells ({'gorgona8': 0, 'medusa1': 2}) … store: one FINISHED
    parent with its host, none RUNNING, and its mirror, for each of the 2"; "TabPFN files: 12 of 12 … on the 2 found H
    cells'".

- **2026-12-10 23:02 GMT-3, seed 13 done; gorgona8's round 2 started (no score).** medusa1's chain: "queues ended: 4
  done, 0 failed" at 22:00:20, `--checks` exit 0, `--gate` exit 0 (seed 13 "4 finished cells of 4", every line equal
  on 4 of 4, KC on 3 of 3), "source freeze still holds at the end", "chain end". gorgona8: "queues 1 2 ended: 2 done,
  0 failed" at 23:00:05; "--checks --partial passed on gorgona8's 2 cells; round 2"; queues 3 and 4 (60 and 80nan,
  seed 7) started 23:02:02. After that decision, medusa1's `results/` copied to gorgona8 with `rsync -a
  --ignore-existing` (exit 0; 4 cells, the md5 list of every file equal on both sides). On gorgona8, into
  `<state>/manual-after-medusa1/`: `--checks --partial` exit 0, stderr empty ("checks passed: 6 cells ({'gorgona8': 2,
  'medusa1': 4}) …"; the TabPFN fold match on the 6); `--gate` exit 0: seed 13 equal on every line on 4 of 4 (KC 3
  of 3), seed 7 on 2 of 2 (KC 1 of 1).
- **2026-12-11 10:41 GMT-3, all 8 cells done, checked and gated (no score).** gorgona8's chain: "queues 3 4 ended: 4
  done, 0 failed" at 02:13:09, `--checks --partial` and `--gate` exit 0, "source freeze still holds at the end",
  "chain end" (02:13:32); GPU peak 22,103 MiB. (The session was away from about 02:17 to 10:39; nothing waited on
  it.) On gorgona8, into `<state>/final/`: `--checks` (full) exit 0, stderr empty: "checks passed: 8 cells
  ({'gorgona8': 4, 'medusa1': 4}) …"; "TabPFN files: 12 of 12 … on the 8 found H cells'". `--gate` exit 0: seed 13
  equal on every line on 4 of 4 (KC 3 of 3), seed 7 on 4 of 4 (KC 3 of 3). The store's 8 finished parents, each
  artifact's `raw_fold_metrics.csv` sha256-equal to the checked copy (8 of 8). Ready to read.

## Outcome (read once 2026-12-11 10:43 GMT-3; written 2026-12-11 10:43 GMT-3): against the bar supported, against TabPFN decoder ahead

Read once at 10:43:12 GMT-3 at 60d39a1, `QUEUE_STATE=/scratch2/diogoneiss/trident-2026-12-10-gas-drift-h`; `git diff
--stat 4482435 60d39a1` empty on `gas_drift_h_report.py`, `gas_drift_h_run.py` and every module it imports
(`h_sentinel_report.py`, `h_sentinel_run.py`, `report_common.py`, `wide_table_report.py`, `wide_table_run.py`,
`wide_tabpfn_report.py`, `wide_tabpfn_run.py`, `tabpfn_report.py`, `backfill_baseline_imputers.py`). The guard found
E219's Outcome in ticket 106; the read's own checks passed on E219's 4 and this study's 8 cells, and the TabPFN fold
match held on all 12 (the first run of it on E219's seed-42 cells at 60 and 80nan). Exit 0, stderr empty, 74 lines,
`/scratch2/diogoneiss/trident-2026-12-10-gas-drift-h/read.out`, copied unedited below. The H of E219's four
`gas-drift` cells is first printed here.

**Two calls, never merged:**

| Variant | H − bar (`impute_score`) | H − TabPFN v2 (`impute_score`) |
|---|---|---|
| `gas-drift_20nan` | −0.0240 [−0.0318, −0.0162], better | −0.0408 [−0.0516, −0.0301], better |
| `gas-drift_40nan` | −0.0523 [−0.0605, −0.0442], better | −0.0412 [−0.0516, −0.0307], better |
| `gas-drift_60nan` | −0.0791 [−0.0878, −0.0703], better | −0.0411 [−0.0482, −0.0341], better |
| `gas-drift_80nan` | −0.1851 [−0.1913, −0.1788], better | −0.0494 [−0.0549, −0.0440], better |

- **E190's rule, H against the bar: supported** (better 4 of 4). As written before the first cell: on `gas-drift`
  (MCAR), on E190's seeds, the deployable decoder keeps E190's standing against the bar at every level. E190's
  recorded call, at its readout: supported.
- **E210's rule, H against TabPFN v2: decoder ahead** (better 4 of 4, worse none). As written: at H the default is
  better than TabPFN v2 on at least three of the four levels and worse on none. E210's recorded call: decoder ahead.
  E210's study rule was chosen by its agent, not the user (ticket 97).
- **A second readout, and of which trainings.** Every cell's epochs, K, KC and baselines equal its recorded run
  (gate, 8 of 8 here, 4 of 4 in E219). Seeds 42 and 7 re-read E190's gorgona8 trainings; seed 13 re-reads E210's
  medusa1 reruns, not E190's own seed-13 runs, so the bar call is not a pure re-read of E190's twelve.
- **Seed is confounded with machine and threads** (42 and 7 on gorgona8 at 2 threads, 13 on medusa1 at 8); no cause
  is given.
- **The thinnest line:** against the bar at 20nan, −0.0240, still far past the 1% margin; against TabPFN every level
  sits near −0.04 to −0.05.
- **Beside, no call:** H against the strong tier is "none" at 20nan and better from 40nan; H − TabPFN by `mae_num_z` is
  worse at 20 to 60nan and better at 80nan. Nothing here is set beside E212 or E215.
- **The expectation:** supported against the bar (about 85) and decoder ahead against TabPFN (about 70) both held; the
  reasons' worry (H losing ground at 60 and 80nan) did not show in either call.
- No ADR or default change. The thesis sentence on `gas-drift` at H is the user's.

<details><summary>Printout (unedited)</summary>

```
  gas-drift_20nan s42: finetune_seconds per fold 1298 to 1306
  gas-drift_40nan s42: finetune_seconds per fold 1291 to 1308
  gas-drift_60nan s42: finetune_seconds per fold 1247 to 1330
  gas-drift_80nan s42: finetune_seconds per fold 997 to 1704
checks passed: 4 cells ({'gorgona8': 4, 'medusa1': 0}), 4 with numerical metrics; one finished run each, five folds, loss checkpoint and no calibration, every other recorded hyperparameter the recorded run's (DECODE_PATIENCE 0); every column the read and the gate use with no null; H, K and KC keys as report_common resolves them, with equal cell counts; no epochs_trained, no uncalibrated family; store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 4
  gas-drift_20nan s7: finetune_seconds per fold 1301 to 1312
  gas-drift_40nan s7: finetune_seconds per fold 1283 to 1316
  gas-drift_60nan s7: finetune_seconds per fold 1243 to 1323
  gas-drift_80nan s7: finetune_seconds per fold 966 to 1689
  gas-drift_20nan s13: finetune_seconds per fold 386 to 512
  gas-drift_60nan s13: finetune_seconds per fold 370 to 412
  gas-drift_40nan s13: finetune_seconds per fold 410 to 494
  gas-drift_80nan s13: finetune_seconds per fold 548 to 573
checks passed: 8 cells ({'gorgona8': 4, 'medusa1': 4}), 8 with numerical metrics; one finished run each, five folds, loss checkpoint and no calibration, every other recorded hyperparameter the recorded run's (DECODE_PATIENCE 0); every column the read and the gate use with no null; H, K and KC keys as report_common resolves them, with equal cell counts; no epochs_trained, no uncalibrated family; store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 8
TabPFN files: 12 of 12 (those on this disk) present, five folds, on the recorded K runs' cells and on the 12 found H cells' by the mean fill's rmse_num_z on both populations (within 1e-09); under ['/scratch2/diogoneiss/trident-2026-12-06-wide-tabpfn/medusa1/tabpfn', '/scratch2/diogoneiss/trident-2026-12-06-wide-tabpfn/tabpfn']

--- gas-drift_20nan, readout H (each run's headline), seeds [42, 7, 13] ---
gas-drift_20nan: decoder 0.1405 over 15 folds
  decoder - bar (0.1645, best by run: ['lgbm']): -0.0240 [-0.0318, -0.0162], by seed -0.0238, -0.0266, -0.0217 -> better
  decoder - strong_live (0.1476, best by run: ['ice', 'missforest']): -0.0071 [-0.0156, +0.0014], by seed -0.0037, -0.0086, -0.0090 -> none
  mean impute_score: decoder 0.1405, missforest 0.1487, ice 0.1500, lgbm 0.1645, hgb 0.1671, knn5 0.1879, condexp 0.1882, knn10 0.2092, softimpute 0.3118, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1410, missforest 0.1494, ice 0.1504, lgbm 0.1651, hgb 0.1677, knn5 0.1886, condexp 0.1887, knn10 0.2100, softimpute 0.3126, mean_mode 1.0022
  mean mae_num_z: missforest 0.0337, ice 0.0493, decoder 0.0505, knn5 0.0521, lgbm 0.0544, hgb 0.0550, knn10 0.0601, condexp 0.0851, softimpute 0.1681, mean_mode 0.7095
  mean fill's rmse_num_z per fold: 0.9444 to 1.0305
  TabPFN v2 0.1813, 15 fold pairs
  PRIMARY (E210's rule) H - TabPFN, impute_score (margin 0.0018): -0.0408 [-0.0516, -0.0301], by seed -0.0387, -0.0448, -0.0390 -> better
  beside, H - TabPFN, rmse_num_z: -0.0410 [-0.0518, -0.0301], by seed -0.0388, -0.0449, -0.0392 -> better
  beside, H - TabPFN, mae_num_z: +0.0144 [+0.0120, +0.0168], by seed +0.0158, +0.0130, +0.0144 -> worse
  beside, H - strong tier with TabPFN (ADR 0028), best by run ['ice', 'missforest']: -0.0071 [-0.0156, +0.0014], by seed -0.0037, -0.0086, -0.0090 -> none

--- gas-drift_40nan, readout H (each run's headline), seeds [42, 7, 13] ---
gas-drift_40nan: decoder 0.1570 over 15 folds
  decoder - bar (0.2094, best by run: ['knn5', 'lgbm']): -0.0523 [-0.0605, -0.0442], by seed -0.0476, -0.0550, -0.0544 -> better
  decoder - strong_live (0.1699, best by run: ['missforest']): -0.0128 [-0.0203, -0.0054], by seed -0.0086, -0.0173, -0.0125 -> better
  mean impute_score: decoder 0.1570, missforest 0.1699, ice 0.1906, lgbm 0.2119, knn5 0.2122, hgb 0.2135, knn10 0.2390, softimpute 0.2705, condexp 0.3042, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1575, missforest 0.1705, ice 0.1912, lgbm 0.2127, knn5 0.2131, hgb 0.2143, knn10 0.2400, softimpute 0.2714, condexp 0.3051, mean_mode 1.0033
  mean mae_num_z: missforest 0.0409, decoder 0.0570, knn5 0.0591, knn10 0.0690, ice 0.0723, lgbm 0.0790, hgb 0.0797, softimpute 0.1423, condexp 0.1616, mean_mode 0.7111
  mean fill's rmse_num_z per fold: 0.9504 to 1.0270
  TabPFN v2 0.1982, 15 fold pairs
  PRIMARY (E210's rule) H - TabPFN, impute_score (margin 0.0020): -0.0412 [-0.0516, -0.0307], by seed -0.0414, -0.0429, -0.0392 -> better
  beside, H - TabPFN, rmse_num_z: -0.0415 [-0.0523, -0.0307], by seed -0.0418, -0.0431, -0.0396 -> better
  beside, H - TabPFN, mae_num_z: +0.0114 [+0.0096, +0.0131], by seed +0.0117, +0.0100, +0.0123 -> worse
  beside, H - strong tier with TabPFN (ADR 0028), best by run ['missforest']: -0.0128 [-0.0203, -0.0054], by seed -0.0086, -0.0173, -0.0125 -> better

--- gas-drift_60nan, readout H (each run's headline), seeds [42, 7, 13] ---
gas-drift_60nan: decoder 0.1660 over 15 folds
  decoder - bar (0.2451, best by run: ['knn5']): -0.0791 [-0.0878, -0.0703], by seed -0.0735, -0.0849, -0.0788 -> better
  decoder - strong_live (0.2001, best by run: ['missforest']): -0.0340 [-0.0397, -0.0284], by seed -0.0303, -0.0382, -0.0336 -> better
  mean impute_score: decoder 0.1660, missforest 0.2001, softimpute 0.2387, knn5 0.2451, ice 0.2665, hgb 0.2715, knn10 0.2721, lgbm 0.2722, condexp 0.3352, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1662, missforest 0.2003, softimpute 0.2389, knn5 0.2454, ice 0.2668, hgb 0.2718, knn10 0.2725, lgbm 0.2726, condexp 0.3355, mean_mode 1.0009
  mean mae_num_z: missforest 0.0664, decoder 0.0725, knn5 0.0741, knn10 0.0872, softimpute 0.1192, hgb 0.1216, lgbm 0.1216, ice 0.1296, condexp 0.1868, mean_mode 0.7106
  mean fill's rmse_num_z per fold: 0.9495 to 1.0246
  TabPFN v2 0.2072, 15 fold pairs
  PRIMARY (E210's rule) H - TabPFN, impute_score (margin 0.0021): -0.0411 [-0.0482, -0.0341], by seed -0.0384, -0.0456, -0.0394 -> better
  beside, H - TabPFN, rmse_num_z: -0.0413 [-0.0486, -0.0340], by seed -0.0386, -0.0457, -0.0397 -> better
  beside, H - TabPFN, mae_num_z: +0.0090 [+0.0068, +0.0112], by seed +0.0103, +0.0078, +0.0088 -> worse
  beside, H - strong tier with TabPFN (ADR 0028), best by run ['missforest']: -0.0340 [-0.0397, -0.0284], by seed -0.0303, -0.0382, -0.0336 -> better

--- gas-drift_80nan, readout H (each run's headline), seeds [42, 7, 13] ---
gas-drift_80nan: decoder 0.2500 over 15 folds
  decoder - bar (0.4351, best by run: ['hgb', 'lgbm']): -0.1851 [-0.1913, -0.1788], by seed -0.1886, -0.1811, -0.1855 -> better
  decoder - strong_live (0.3980, best by run: ['condexp']): -0.1480 [-0.1527, -0.1433], by seed -0.1507, -0.1444, -0.1488 -> better
  mean impute_score: decoder 0.2500, condexp 0.3980, missforest 0.4055, hgb 0.4351, lgbm 0.4353, softimpute 0.5033, knn10 0.5874, knn5 0.6296, ice 0.8016, mean_mode 1.0000
  mean rmse_num_z: decoder 0.2500, condexp 0.3979, missforest 0.4053, hgb 0.4350, lgbm 0.4352, softimpute 0.5031, knn10 0.5872, knn5 0.6294, ice 0.8009, mean_mode 0.9995
  mean mae_num_z: decoder 0.1131, missforest 0.1995, lgbm 0.2225, hgb 0.2227, condexp 0.2253, softimpute 0.2876, knn10 0.3063, knn5 0.3372, ice 0.5107, mean_mode 0.7105
  mean fill's rmse_num_z per fold: 0.9497 to 1.0187
  TabPFN v2 0.2995, 15 fold pairs
  PRIMARY (E210's rule) H - TabPFN, impute_score (margin 0.0030): -0.0494 [-0.0549, -0.0440], by seed -0.0527, -0.0460, -0.0496 -> better
  beside, H - TabPFN, rmse_num_z: -0.0495 [-0.0552, -0.0438], by seed -0.0528, -0.0460, -0.0497 -> better
  beside, H - TabPFN, mae_num_z: -0.0043 [-0.0064, -0.0021], by seed -0.0054, -0.0027, -0.0047 -> better
  beside, H - strong tier with TabPFN (ADR 0028), best by run ['tabpfn']: -0.0494 [-0.0549, -0.0440], by seed -0.0527, -0.0460, -0.0496 -> better

E190's RULE, H AGAINST THE BAR over 4 variants: better 4 / no difference 0 / worse 0 (fold-pair t, seed agreement) -> supported
E210's RULE, H AGAINST TabPFN v2 over 4 variants: better 4 / no difference 0 / worse 0 (fold-pair t, seed agreement) -> decoder ahead (margin 1% of TabPFN's mean)
```

</details>
