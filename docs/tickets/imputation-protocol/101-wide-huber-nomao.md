# Does the Huber loss's absolute-error gain on `gas-drift` hold on `nomao`, the confirmation wide table, at H? (E214; pre-registered 2026-12-10 23:46 GMT-3)

This ticket was written and committed before the study's first cell. It has no smoke run and no gate (below): the
queues start on the runner's `--selftest`, and the lead checks medusa1's first finished cells by hand.

- **Why:** E212 ([99](99-wide-huber.md)) read the Huber numerical loss (`--decode_huber_delta 0.036`, twice the Huber
  loss on the decode stage's numerical cells) better than the default by `mae_num_z` at 20, 40 and 60nan on
  `gas-drift`, on K and KC (ADR 0015, the checkpoint chosen on the validation rows' own gaps; ADR 0027, the output
  calibrated on them from 40nan up). E215 ([102](102-wide-huber-h.md)) read the same at H (ADR 0024: the epoch of the
  lowest validation loss, no calibration), the only readout a deployed model can use. Both are on `gas-drift`, the
  development wide table. ADR 0026 (the table roles: development tables may be tuned on, confirmation tables may not)
  makes `nomao` the confirmation wide table: a reading made on `gas-drift` is tested there, unchanged.
- **The plan:** [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md), section "E214 (Huber on
  `nomao`), held": "Runs after 1a, with H as the headline and primary, K and KC beside, delta 0.036. Open with the
  user: 20 and 40nan only (about 14 h) or with 60nan (about 21 h; degenerate there, E191)." And under Step 2: "The H
  statement on `nomao` comes from E214 (below), whose K arm is the default on H on fresh seeds." 1a is E215, and
  the plan has it gate E214: E215 was read supported on 2026-12-10 at 14:35 GMT-3 (ticket 102), so that gate holds.
- **The user's decision (2026-12-10, about 22:59 GMT-3), label verbatim: "E214 Huber no nomao (Recomendado)".** The
  option said: the default arm at H plus the Huber arm, delta 0.036, levels 20 and 40nan, about 14 h; gorgona8's seed
  enters when E222 ends. Before it, on 2026-12-09, the user had deferred E214 ("deixamos e214 pra depois, registe como
  pendencia") and amended ADR 0024 for every new imputation study: H headline with calibration none, K and KC beside
  ("concordo com tudo, va").
- **Task:** T86 (state the imputation results on H, the deployable readout).
- **Code:** no training code changes, flags only. No file under `src/`, `train.py`, `datasets/`, `pyproject.toml` or
  `uv.lock` changes, and none of the scripts E222's running chains freeze or import.
  - `scripts/experiments/wide_huber_run.py`: its `nomao` mode (`WIDE_HUBER_TABLE=nomao`), committed dormant on
    2026-12-09 at f028729 with `train` refusing, is enabled. `train` now refuses a unit that is not its machine's;
    `--todo` refuses any queue count but the machine's (gorgona8 1, medusa1 2); `--selftest` asserts the six units, the
    deal (one seed a queue, 20nan before 40nan), what `--todo` lists for each queue of each machine and its refusals
    (on an empty scratch state, so a relaunch passes it), `train`'s refusals (now checked before any training import),
    the arms, the tag, the recipe as resolved per variant, and the sha256 of the complete table (the truth of every
    scored gap), the two variants and the split file, which git does not track. The tag gains the date
    (`wide-huber-nomao-2026-12-10`). E212's and E215's paths are unchanged.
  - `scripts/experiments/wide_huber_report.py`: with `WIDE_HUBER_TABLE=nomao`, E215's checks and read on this
    study's cells, plus `--checks --partial` (the cells found), an assertion that both arms of a unit come from one
    machine's directory, each cell's median `finetune_seconds` in the checks (a time), the second call below, the
    rule's wording for two variants, HU − SQ on the categorical error beside, `--gate` refused, and `--selftest` on fabricated cells. E215's `--checks` on its
    own state prints its recorded line unchanged (Notes).
  - `scripts/experiments/wide_huber_nomao_chain.sh` (new): the medusa1 chain, seeds 4817 and 9236.
  - `scripts/experiments/wide_huber_nomao_chain_gorgona8.sh` (new): the gorgona8 chain, seed 2694, which waits for
    E222's gorgona8 chain to end.

## What is already seen (no score was read for this ticket)

- **E212's and E215's Outcomes on `gas-drift`** (tickets 99 and 102): both supported, HU better by `mae_num_z` on 3 of
  3 variants and worse by `impute_score` on none, on E212's seeds 7346, 3918 and 5207; E215 found these to be one
  experiment read twice (its gate). Ticket 102 also says "worse on none" is weak at 20nan there, and prints each arm
  at H against the bar and missForest on `gas-drift`, beside.
- **E191's Outcome on `nomao`** (ticket [80](80-wide-table-nomao.md), the default against the bar, seeds 42, 7 and 13,
  on K and KC): supported by its rule, "better" than the bar's best on all four levels; clean at 20 and 40nan; at 60
  and 80nan a near-constant column's scale collapses and the call rests on the categorical columns. By `mae_num_z`
  missForest was ahead of the decoder at 20nan only. Its post hoc section: in `V81` to `V86` the same eight rows hold
  a 0.0 among values of about 1.0, and at 20 and 40nan a hidden zero sits 54 to 72 standard deviations out and can
  hold a large share of a fold's squared error.
- **E191's cost test** (ticket 80, Prior looks): one `nomao_40nan` cell on seed 3131, off the store.
- **Not seen:** any number on these seeds, any H on `nomao` (E191's runs log the loss checkpoint's epoch and no score
  at it), and HU on `nomao`.
- **Pending reads:** E222's (ticket 109) is on `gas-drift` only. No number of this study enters another pending read,
  and this read needs none of them.

## What this study is and is not (disclosures)

- **A confirmation of E215's reading on the confirmation table, at H.** Nothing is tuned or chosen on `nomao`: delta
  stays 0.036, derived on `gas-drift`'s E190 cells (ticket 99: "A `nomao` confirmation keeps delta 0.036"), and the
  recipe and the rule are E215's. The levels are the user's, informed by E191's finding that 60 and 80nan are
  degenerate on this table; they restrict the scope and tune nothing (ADR 0026, decision 2).
- **Fresh seeds, so no gate and no second readout.** 2694, 4817 and 9236 have no record on any table in the store,
  the state directories of either machine or the tracked files (below); a run with `--disable_mlflow` outside a state
  directory would escape these checks. Every cell is a new training, the first at H on `nomao`, and nothing recorded
  can equal it. The `SQ` arm is the default at H on fresh seeds: the plan's H statement on `nomao` (the second call).
- **The contrast moves two things at once,** as in E215: under HU the validation loss is the Huber loss too, so HU's
  loss checkpoint is the epoch of the lowest Huber validation loss and SQ's the epoch of the lowest squared error.
  HU − SQ at H is the loss and its selector together, what a user of the flag would get.
- **On `nomao` the contrast also moves the balance between the column types.** `--decode_huber_delta` changes only
  the decoder's numerical term (`src/models.py`: twice the summed Huber loss in place of the summed squared error),
  and the decoder's loss is the categorical cross-entropy plus `lambda_num` times that term. `gas-drift` has no
  categorical column, so there E212 and E215 tested a change of numerical loss alone, and `impute_score` was the
  numerical RMSE ratio alone. `nomao` has 89 numerical and 29 categorical columns
  (`datasets/categorical_columns/nomao.txt`), and `impute_score` weighs the numerical RMSE ratio and the categorical
  error ratio by their cells (`src/training/imputation_metrics.py`, `score_cells`). Replacing the squared error by
  twice the Huber loss rescales the numerical term against the cross-entropy, by a factor that depends on the size of
  the residuals, so the shared encoder's gradients are balanced differently, and HU's loss checkpoint is picked on
  that rebalanced total. A change in `impute_score` under HU can therefore come from the categorical columns as well
  as the numerical ones, in either direction. E212 and E215 could not test this. HU − SQ on the categorical error is
  printed beside (below) so a reader can see which side moved; it carries no call.
- **The extreme rows.** At 20 and 40nan the hidden zeros of `V81` to `V86` (E191's post hoc) are among the scored
  cells. A Huber loss weighs large training residuals linearly where the squared error weighs them quadratically, so
  the fills on those cells can move either way, and `impute_score` (through its numerical RMSE ratio) and `rmse_num_z`
  lean on them more than `mae_num_z` does. The clause "worse by `impute_score` on none" is exposed to these rows. No rule removes them:
  any such rule would be chosen on the confirmation table (ticket 80, "Nothing was fixed").
- **20 and 40nan only** (the user's decision; 60 and 80nan are degenerate on this table, E191). Nothing here speaks
  for 60nan, where E212 and E215 read their largest gain on `gas-drift`.
- **Machine and seed are confounded,** as ADR 0035 (the user's standing rule: a study may split its cells between the
  servers by seed, both arms of a pair on one machine) allows: seed 2694 on gorgona8's 3090 Ti, 4817 and 9236 on
  medusa1's 5090s. Every contrast the rule reads is within a pair, so within one machine.
- **Never pooled with E191, E212 or E215, and never differenced against them.**
- **The primary rule is E212's and E215's**, kept word for word but for the table and the count of variants. The
  second call is mine, written before the first cell: ticket 80's rule (E191's) on the default at H, adapted to two
  levels, in the form ticket 109 (E222) gives the same question on `gas-drift` at H.
- **GBDT baselines are members of the bar,** as in every run; no statement is made about them by name.
- **No default change and no ADR follows from any call.** Whether the Huber loss becomes a default is the user's.

## Hypothesis and expectation (the lead's guess, written before the first cell)

- **Hypothesis:** E215's reading repeats on `nomao`: at H, HU is better than SQ by `mae_num_z` at 20 and 40nan, and
  worse by `impute_score` at neither. For the second call: SQ at H is better than the bar's best at both 20 and 40nan,
  as E191 found on K and KC.
- **Expectation (percent):** primary supported about 45, trades about 20, mixed about 20, refuted about 15. Second
  call supported about 85, mixed about 13, refuted about 2.
- **Reasons:** on `gas-drift` the `mae_num_z` gain was the same size at every level and survived at H, since it comes
  from training and not from the epoch. On `nomao` the extreme rows of `V81` to `V86` weigh on the squared error, so
  `impute_score` is where a trade would show, and 20nan was the weak level on `gas-drift`. E191 read the default far
  ahead of the bar at 20 and 40nan on K and KC; at 40nan H also loses the calibration KC carries. This guess was
  written after E215's read was seen, so it is not independent of it.

## Design and rule (fixed before the first cell)

- **Arms:** `SQ` (the default squared-error loss, no loss flag) and `HU` (`--decode_huber_delta 0.036`). Every cell
  passes `--decode_checkpoint loss --decode_calibration none --score_induced_checkpoint --score_calibrated` (E215's
  `RECIPE`), so the run's headline is H and K and KC are logged beside on the same trajectory. MLflow tag
  `experiment = wide-huber-nomao-2026-12-10`, `arm = SQ | HU`.
- **Variants:** `nomao_20nan` and `nomao_40nan` (MCAR), E191's files. Equal on both machines on 2026-12-10 and asserted
  by the runner's `--selftest` (all four are untracked), sha256:
  - `nomao_00nan.csv` (the complete table, read as the truth of every scored gap by `load_complete_sibling`):
    `1928502bea53d77a6410a69074d35f8e9d1bc025ff07377e6be85f7fb3818b05`;
  - `nomao_20nan.csv`: `a7404608d7dc282a8dc7602eea9c7bf4dbfe08f426959e6d9e2697ad89d40fe6`;
  - `nomao_40nan.csv`: `b12321c4861bef79c52e4b0a8c81a9f4f4719dd57fa22e780cec61133bb52d75`;
  - `nomao_split.json`: `7bdbab91ee913c003438ce5eb3da461b181e19f4431a99d966ec9082d16ff107`.

  The categorical column list `datasets/categorical_columns/nomao.txt` is tracked, so the source freeze covers it.
- **Seeds:** 2694, 4817 and 9236, five folds each. Checked on 2026-12-10 at about 23:00 GMT-3: in the leader's store,
  no parameter whose key holds "seed" and no tag has any of these values, while the same query finds seed 42 in 6,918
  parameters; the store's `nomao` runs carry seeds 42, 7 and 13 only (E191; its cost test's 3131 ran off the store);
  no state directory on either machine is named with them; `git grep -w` finds them only in the runner, in TASKS.md's
  pending line for this study and as score digits in tickets 89, 103 and 108.
- **Units and machines (ADR 0035):** a unit is one variant and seed, its SQ cell then its HU cell in one queue, so HU
  reads the fold's baselines from the cache SQ wrote. 12 runs. gorgona8 (one queue, card 0): seed 2694 at 20 then
  40nan. medusa1 (two queues): queue 1 on card 0 seed 4817, queue 2 on card 1 seed 9236, each at 20 then 40nan.
  Within each variant the seeds split by machine: one on gorgona8, two on medusa1.
- **Baselines:** the cache key (`src/training/baseline_cache.py`, `_key`) holds the hostname, the library versions, the
  baselines' source modules, the column lists and settings, the training and test frames and the scored cells, and
  neither the model's flags nor the thread count. A fresh seed cuts new folds and cells, so each SQ cell computes its
  baselines (a miss) and its HU cell reads them (a hit, expected and seen in `finetune_seconds`). The report asserts
  missForest's columns equal across each pair.
- **Readout:** induced cells, the run's headline, which is H at both levels. Per variant, HU − SQ over the 15 fold
  pairs (three seeds, five folds) by `report_common.verdict`: **better** (or **worse**) when the plain 95% t interval
  of the pooled differences lies below (above) zero and every seed's mean difference agrees in sign; **equivalent**
  when neither holds and the interval lies within 1% of SQ's mean; otherwise no difference.
- **Primary:** per variant, HU − SQ on `mae_num_z` and on `impute_score`, at H.
  - **supported:** HU better by `mae_num_z` on both variants, and worse by `impute_score` on none;
  - **trades:** HU better by `mae_num_z` on both, and worse by `impute_score` on at least one;
  - **refuted:** HU better by `mae_num_z` on none;
  - **mixed:** otherwise (better on exactly one).

  E212's and E215's "at least 2 of the 3 variants" becomes "both of the 2"; the code's rule (`call`) is the same
  function.
- **What each call would mean, written now:** supported, E215's reading holds on the confirmation table at the
  readout a deployed model uses, at 20 and 40nan; trades, on `nomao` at H the Huber loss trades absolute error for
  `impute_score`, numerical or categorical (the categorical error beside says which, with no call); refuted, the gain read on `gas-drift` does not carry to the confirmation table at H; mixed, no
  reading (one level only).
- **Second call, a pre-registered call never merged with the primary: the default's standing on `nomao` at H** (the
  plan's H statement on `nomao`; no other study makes it). Ticket 109 (E222) makes the same question on `gas-drift` at
  H a call of this form; ticket 102 (E215) left it beside. Ticket 80's rule (E191's) on the `SQ` arm: per variant, SQ at H minus the bar's best baseline by run
  (`report_common.opponent(frame, "bar")`: the best of mean/mode, kNN-5, kNN-10, HGB and LightGBM, chosen once per
  run on its cross-validation mean), the same 15 pairs and verdict, margin 1% of the bar's mean. **supported** with
  "better" on both variants, **refuted** with "better" on neither, **mixed** otherwise. E191's study call needed "all
  four"; here it is "both", the two levels run. What it means: supported, E191's standing against the bar holds at
  the deployable readout at 20 and 40nan on fresh seeds; refuted, at H the default beats the bar at neither level
  (nothing here says why); mixed, the per-variant calls as they are, with no table-level sentence. Whatever it is, it
  says nothing on 60 or 80nan.
- **Beside, no call:** HU − SQ on the categorical error (`1 − acc_cat`, from `impute/induced/acc_cat`, so lower is
  better, as for every other line); HU − SQ at K and at KC (`mae_num_z`, `impute_score`); per arm, H − K and H − KC on the same
  trajectory; HU at H against the bar, and each arm at H against missForest by `impute_score`; HU − missForest and
  SQ − missForest by `mae_num_z` (E191's secondary, now at H); HU − SQ on `rmse_num_z` and on the masked cells; the loss
  and induced checkpoint epochs; wall time. E191's line against the strong tier the runs log is not printed. The
  numerical RMSE ratio is not printed apart: `rmse_num_z` is beside, and the mean fill it is divided by is the same for
  both arms of a pair.
- **Report:** `wide_huber_report.py` with `WIDE_HUBER_TABLE=nomao`, committed with this ticket. **Read once,** on
  gorgona8, with no argument and `QUEUE_STATE=/scratch2/diogoneiss/trident-2026-12-10-wide-huber-nomao`, after
  medusa1's run directories are copied into `<state>/medusa1/results` and the full `--checks` passes. Before it, in
  the store: 12 parents `FINISHED` under the tag (host `gorgona8` for seed 2694, `medusa` for the others), none
  `RUNNING`, any `FAILED` listed and explained, `decode_checkpoint = loss`, `decode_calibration = none`,
  `decode_huber_delta` 0.0 on SQ and 0.036 on HU, `baseline_cache = on`, one mirror each.
- **Lost cells.** A cell that fails reruns alone and unchanged until it finishes (the chain relaunched). No cell is
  dropped by choice. If one cannot finish, a dated amendment declares it with a line `LOST <variant> seed <seed>` at
  column 0, and the read refuses the incomplete set; what then is the user's.
- **Source freeze:** both chains check `git diff --quiet <launch> -- src train.py datasets pyproject.toml uv.lock
  scripts/experiments/wide_huber_run.py scripts/experiments/c15_queue.sh` before waiting, again when the wait ends,
  and at the end (logged). On medusa1 a first start also needs HEAD to be the launch commit; on gorgona8, where notes
  are committed while it waits, the launch commit need only be in HEAD's history. The data files are untracked, so
  the runner's `--selftest` checks their hashes instead. The report is not frozen: a fix before the read does not
  block a relaunch, and the chains' `--checks --partial` prints no score.

## No gate, no smoke (decided before the first cell)

- **No gate:** the seeds are fresh, so no recorded run of these cells exists to equal; `--gate` refuses.
- **No smoke:** E215's smoke reused E212's cached baselines; here a smoke on fresh seeds pays `nomao`'s baselines,
  hours of a card, and a smoke on old seeds would put scored `nomao` cells on E191's seeds. What a smoke would test is
  mostly E215's: the same runner path, recipe, flags and columns, run on 18 cells and checked. What is new is the
  table: memory, the cache on a fresh `nomao` seed, the columns of an H run on `nomao`.
- **Launch check, in the first minutes (no score).** medusa1's `progress.log` shows two cell starts (`SQ_nomao_20nan`
  of 4817 and of 9236) and no `FAILED`; the store shows two `RUNNING` parents under the tag, arm `SQ`, host `medusa`,
  with `DECODE_CHECKPOINT = loss`, `DECODE_CALIBRATION = none`, `DECODE_HUBER_DELTA` 0.0 and the tag
  `baseline_cache = on`. The same on gorgona8 when its queue starts. This replaces the smoke for the wiring.
- **Memory at about one hour,** after medusa1's first fold has been scored: the card peaks in `<state>/gpu_mem.log`,
  read before gorgona8's chain can start (E222's end, about 01:00 at the earliest), for the contingency below.
- **First cells by hand instead.** When medusa1's first two SQ cells finish (about 3.5 to 4 h after its start), the
  lead runs, on medusa1 with `WIDE_HUBER_TABLE=nomao` and `QUEUE_STATE` its state, `--checks --partial` into
  `<state>/manual-first/`, confirms that every column the read uses is in the fold files by name, and reads the card
  peak from `<state>/gpu_mem.log` again. When the first HU cells have a fold done, their `finetune_seconds` (in
  `--checks --partial`, once they finish) shows whether they read SQ's baselines. A failed check (not a time) stops
  what is left on both machines by a STOP file in each state (a running cell finishes and stands or not by the
  amendment), and an amendment names the cause before any relaunch.
- **Memory contingency for gorgona8:** if medusa1's `gpu_mem.log` reads over 23,500 MiB on a card while one E214 cell
  holds it, a cell may not fit gorgona8's 24,564 MiB: the lead touches STOP in gorgona8's state (its wait ends with
  nothing launched, or its queue stops after the running cell) and returns to the user. A gorgona8 cell that fails for
  memory is recorded here and the lead returns to the user; seed 2694 moving to medusa1 would be a departure from the
  user's decision, which is the user's.

## Checks (no score)

`wide_huber_report.py --checks` exits 0 only when every expected cell has (`--partial`: every finished cell):

- one finished run (a `cv_summary.json`), five folds;
- `DECODE_HUBER_DELTA` 0.0 on SQ and 0.036 on HU, `DECODE_CHECKPOINT = loss` and `DECODE_CALIBRATION = none`, in each
  `hyperparameters.json`;
- both arms of a unit from one machine's directory (`<state>/results` or `<state>/medusa1/results`);
- and prints the cells found by machine and each cell's median `finetune_seconds` per fold, a time. It is read from
  the column of that name in the fold file `raw_fold_metrics.csv`, the file that also holds the scores; no score column
  is read or printed by the checks.

The store is checked by hand (above), as in E215. `--selftest` (no real run) covers, on fabricated cells in a scratch
state laid out as gorgona8's (seed 2694 under `results/`, the others under `medusa1/results/`): the full checks finding
12 and printing each cell's time; the categorical error printed beside, once per variant; the primary "supported", then "trades" with HU's `impute_score` raised on one level,
"mixed" and "refuted" with HU's `mae_num_z` no better on one level, then both; the second call "supported", then "mixed"
and "refuted" with SQ raised above the bar on one level, then both; a missing cell stopping the full checks while
`--partial` finds 11; a pair split between the two directories, a wrong delta and a calibrated run refused. It does
not cover the store.

**What blocks what:**

- medusa1's chain starts its queues only once the last line of E222's medusa1 `chain.log` is its `chain end` (true
  since 22:00:25 GMT-3) and each card holds at most 8,000 MiB, then on the source freeze and the runner's `--selftest`.
- gorgona8's chain starts its queue only once the last line of E222's gorgona8 `chain.log` is its `chain end`, E222's
  `progress.log` holds no `cell FAILED` without a later `cell done` of the same cell, and the card holds under 2,000
  MiB; then on the source freeze, the store role (`sync/role.json` says leader, or `MLFLOW_TRACKING_URI` is set) and
  the runner's `--selftest`. It may be launched before that; it waits, checking every 5 minutes, and logs what it
  waits for whenever that changes. E222's chain logs `chain end` even when a cell failed; a rerun of that cell is the
  lead's and needs the card (two `gas-drift` cells peaked at about 22 GB), so this wait ends only on the rerun's `cell
  done` or on a STOP file in this study's state.
- The read waits for all 12 cells, the copy and the full `--checks` on gorgona8. It depends on no other study's read.

## Machines, queues and schedule (2026-12-10, GMT-3)

- **medusa1, seeds 4817 and 9236, two queues, one cell a card** (`--todo <q> 2`; queue 1 on card 0: seed 4817, SQ and
  HU at 20nan, then at 40nan; queue 2 on card 1: seed 9236, the same). State
  `/scratch/diogoneiss/trident-2026-12-10-wide-huber-nomao`; gorgona8's copy under
  `/scratch2/diogoneiss/trident-2026-12-10-wide-huber-nomao/medusa1/results`. medusa1 is a follower and logs through
  `MLFLOW_TRACKING_URI`, so its chain runs from a login shell; its checkout gets this commit by `git pull`. E222's
  medusa1 chain ended at 22:00:25 with both cards at 2 MiB (read at 23:03), so the chain starts as soon as it is
  launched.
- **gorgona8, seed 2694, one queue** (`--todo 1 1`; SQ and HU at 20nan, then at 40nan; state
  `/scratch2/diogoneiss/trident-2026-12-10-wide-huber-nomao`). The leader: it logs to `sqlite:///mlflow.db`. E222's round
  2 (60 and 80nan, seed 7) started at 23:02; ticket 109 projects its end at 2026-12-11 about 01:00 to 07:00.
- **Threads: 16 a cell on both machines.** E191 ran its ten gorgona8 cells at 16 threads, one at a time (ticket 80),
  and their walls price these cells; the thread count of its two medusa1 cells is not recorded (its `progress.log`
  lines carry none, and `c15_queue.sh` defaults to 2 unless `QUEUE_THREADS` is set). The count is not in the cache key,
  and both arms of a pair run in one queue at one count, so it changes walls only; no gate depends on it here.
  gorgona8: 16 on a Ryzen 9 5950X (16 physical cores, 32 logical) with nothing else of E222's left. medusa1: 32 in all
  on a Threadripper 7970X (32 physical cores, 64 logical), shared with other users (load 0.12 at 23:03).
- **Memory: one cell a card.** E191's cost test saw 20 GB of gorgona8's 24 GB card during scoring, and its medusa1
  cell peaked at 20.7 GB (the card at 25.1 of 32.6 GB with other users' processes); E191's ten gorgona8 cells ran one
  at a time and none failed. The H recipe scores K and KC beside: on `gas-drift` that added nothing measurable (E215's
  two cells peaked at 22,099 MiB, E212's at 22,085). So gorgona8 holds one cell with about 4 GB left, and medusa1 one
  per card with about 12 GB left; the chains require the card under 2,000 MiB (gorgona8) or each card at most 8,000
  MiB (medusa1) before starting, and each chain's logger records the peak.
- **Walls.** From E191's records at 20 and 40nan (cache misses, one cell at a time): on gorgona8 at 16 threads, 4.00 to
  4.21 h by the folds' `total_seconds` (4.12 to 4.35 h by `progress.log`); on medusa1, 3.49 and 3.64 h (3.74 and 3.60
  by its `progress.log`). Each SQ cell here is a miss and costs about that. An HU cell is a hit, and how much a hit
  saves on `nomao` is not recorded: E191's `finetune_seconds` (2.75 to 3.24 h a cell) holds the baselines and the
  decode stage together. On `gas-drift` a hit cell took 0.55 to 0.6 of a miss (E212 on gorgona8, E222), so I take HU
  at 0.4 to 1.0 of SQ. A queue holds two SQ and two HU cells: **gorgona8 about 11 to 17 h; medusa1 about 10 to 15 h
  a queue, up to about 18 h if its two cells slow each other on the CPU.**
- **Schedule, if the ticket commits about 23:46:**

  | time (GMT-3) | medusa1 | gorgona8 |
  |---|---|---|
  | the commit and push | `git pull`; runner `--selftest` by hand; chain launched: freeze, E222's end and cards checked, `--selftest`, logger, two queues | chain launched: freeze, then waits for E222's end |
  | about 3.5 to 4 h later | first SQ cells done; `--checks --partial` and the memory peak by hand | |
  | 2026-12-11 about 01:00 to 07:00 | | E222's chain ends; this chain starts its queue |
  | 2026-12-11 about 10:00 to 18:00 (expected) | both queues done; `--checks --partial`, chain end | |
  | 2026-12-11 about 12:00 to 24:00 (expected) | | queue done; `--checks --partial`, chain end |
  | after both | copy to gorgona8 | full `--checks`, store checks, the read |

- **Every command run by hand** (`--checks`, the read, both `--selftest`s) runs with `WIDE_HUBER_TABLE=nomao` and
  `QUEUE_STATE=<state>` exported, as the chains export them; without `QUEUE_STATE` both scripts exit 1, and without
  the table they run E212's mode.
- **No timer.** A STOP file in a machine's state directory ends its chain's wait, or stops its queues between cells.
- Nothing reads a cell log (they carry fold scores). Progress is read from `progress.log` and `chain.log`.

## Cost

GPU: about 10 to 18 h on each of medusa1's two cards and 11 to 17 h on gorgona8's one card after E222, one cell a
card. CPU: 16 compute threads a cell, 32 on medusa1 and 16 on gorgona8. gorgona8 also: the copy, the checks and one
read.

## Departures from the plan

The plan's section: "Runs after 1a, with H as the headline and primary, K and KC beside, delta 0.036. Open with the
user: 20 and 40nan only (about 14 h) or with 60nan (about 21 h; degenerate there, E191)."

- (a) **20 and 40nan,** the user's choice of the two options.
- (b) **Cost and end:** 10 to 18 h a machine rather than "about 14 h", from E191's walls and an unrecorded share of
  the baselines; gorgona8's seed starts after E222 ends (the user's decision), so the study ends on 2026-12-11 in the
  afternoon or evening, not about 14 h after the commit.
- (c) **A second call** on the default arm at H against the bar (ticket 80's rule), pre-registered as a call: the plan
  names E214 as the source of the H statement on `nomao` and states no rule for it; ticket 109 (E222) makes the same
  question on `gas-drift` a call.
- (d) **No smoke and no gate,** where E215 had both: fresh seeds (above).
- (e) **The tag** gains the date, `wide-huber-nomao-2026-12-10`, as every other tag of this line does.
- (f) **E191's strong-tier line is not printed;** E191's secondary (the decoder against missForest by `mae_num_z`) is,
  beside.
- (g) **HU − SQ on the categorical error, beside:** `nomao` has categorical columns, which `gas-drift` has not
  (disclosures).

## Notes

- **2026-12-10 23:20 GMT-3, the build, before the commit and the launch (no score, no cell run).** On gorgona8 at
  10eae5a plus this commit's files:
  - Seeds: the store query, the state directories on both machines and `git grep -w` as stated under Seeds above.
  - Data: sha256 of `nomao_00nan.csv`, `nomao_20nan.csv`, `nomao_40nan.csv` and `nomao_split.json` equal on gorgona8
    and medusa1 (medusa1 by `sha256sum` over ssh).
  - E191's records read for this ticket: only the `*_seconds` columns of its six 20 and 40nan `raw_fold_metrics.csv`
    files and their `hyperparameters.json` (`DECODE_PATIENCE` 0, `induced`/`none` at 20nan and `induced`/`gaps` at
    40nan), and medusa1's `progress.log` of E191 (two cells, no thread count).
  - `WIDE_HUBER_TABLE=nomao wide_huber_run.py --selftest` (real hostname), exit 0: "selftest passed: {'gorgona8': 2,
    'medusa1': 4} units; queues {'gorgona8': 1, 'medusa1': 2}, one seed each, 20nan then 40nan; SQ then HU; 3 data
    hashes equal, label column class; loss checkpoint and no calibration resolved" (`train`'s arguments are E191's
    `wide_table_run.py` ones key for key, plus the recipe and the delta; `class` is in both variants' header). Without the table, and with `WIDE_HUBER_H=1`: "selftest
    passed: {'gorgona8': 2, 'medusa1': 7}"; with `E212_SMOKE=1 WIDE_HUBER_H=1`: "{'medusa1': 2, 'gorgona8': 0}", as
    before.
  - On gorgona8, `QUEUE_STATE` an absent scratch path: `--todo 1 1` lists SQ, HU at `nomao_20nan` 2694, then SQ, HU at
    `nomao_40nan` 2694, exit 0; `--todo 1 2`, `2 1` and `0 1` exit 1 ("E214 runs on gorgona8 in queues 1 to 1, not 1
    of 2"); `train SQ nomao_20nan 4817` and `train SQ nomao_60nan 2694` exit 1 ("… is not a unit of E214 on gorgona8
    (hostname gorgona8)"). With the hostname stubbed to `medusa` (a `runpy` wrapper): `--todo 1 2` lists seed 4817's
    four cells and `--todo 2 2` seed 9236's, SQ before HU, 20nan before 40nan; `--todo 1 1` and `3 2` exit 1; `train SQ
    nomao_20nan 2694` exit 1. No `train` was run that the runner accepts.
  - `WIDE_HUBER_TABLE=nomao wide_huber_report.py --selftest`, exit 0: "selftest passed: on fabricated cells
    (gorgona8's under <state>/results, medusa1's under <state>/medusa1/results) the checks find 12 and print each
    cell's finetune_seconds; the primary comes out supported, then trades, mixed and refuted; the second call
    supported, then mixed and refuted; a missing cell stops the full checks and --partial finds 11; a pair split
    between machines, a wrong delta and a calibrated run are refused". On the absent state: `--checks --partial` exit 0
    ("checks passed: 0 runs, … found by machine: gorgona8 0, medusa1 0 of 12 cells"); `--checks` exit 1 ("SQ
    nomao_20nan seed 2694: 0 finished runs; the ticket reads only a complete study"); `--gate` exit 1 ("E214 has no
    gate: fresh seeds, no recorded run to equal (ticket 101)"). Without the table, `--selftest` exits 1 ("covers E214
    … only").
  - E212's and E215's paths, no score: `WIDE_HUBER_H=1 --checks` on E215's state, exit 0, "checks passed: 18 runs,
    five folds each, delta per arm SQ 0.0, HU 0.036; loss checkpoint and no calibration in every run; units by machine:
    gorgona8 2, medusa1 7", ticket 102's recorded line; `--checks` on E212's state, exit 0, "… delta per arm K 0.0, HU
    0.036; units by machine: gorgona8 2, medusa1 7"; E215's `--gate` against E212's state, exit 0, "18 finished cells
    of 18", loss epoch equal on 18 of 18. E215's read was not rerun (it prints scores), so the read path is checked by
    the code only: every change in it is behind `WIDE_HUBER_TABLE=nomao` but `block`'s return value, which `main` now
    unpacks through `study`.
  - The chains as scratch copies (state, E222's log path and `sleep 300` replaced, `nvidia-smi`, `hostname` and
    `sleep` stubbed on `PATH`, the queue invocation replaced by a stub that logs its environment and the runner's
    `--todo`; real `git` and Python). gorgona8's: with the runner, uncommitted, in FROZEN, "source freeze FAILED … nothing
    launched"; without it, E222's log ending in its round-2 start: "waiting for E222's chain end on gorgona8 and the
    card under 2,000 MiB", then (the log given its chain end) the freeze, `--selftest`, the card at 1 MiB, queue 1 of
    1 on card 0 at 16 threads with the table `nomao` and `--todo` listing seed 2694's four cells, `--checks --partial`
    exit 0, the freeze at the end, "chain end"; the card at 3,000 MiB with E222 ended, then a STOP file: "STOP file
    while waiting; nothing launched"; a launch commit not in HEAD's history: "source freeze FAILED". medusa1's
    (hostname `medusa`, a tracking URI set): E222 ended and both cards at 2 MiB: no wait, queues 1 and 2 on cards 0 and
    1 at 16 threads, `--todo` listing seed 4817's four cells in queue 1 and seed 9236's in queue 2, `--checks
    --partial` exit 0, "chain end"; card 0 at 9,000 MiB: it waits, then starts once the card reads 2; one card reading
    only: it waits, and a STOP ends the wait; HEAD not the launch commit on a first start: "source freeze FAILED: HEAD
    10eae5a, launch 6638e0c"; an empty tracking URI: refused; hostname `gorgona8`: refused; the runner in FROZEN,
    uncommitted: "source freeze FAILED". Not exercised: a relaunch after cells ran.
  - One command of the build that would have printed the head of an E215 `cv_summary.json` (to see the run
    directory's layout) was refused by the session's permission check and printed nothing; the layout was taken from
    the report's code. `graphify update` was not run (its output directory is not touched by this commit).
  - Strict mypy on the two Python files: "Success: no issues found in 2 source files"; `bash -n` OK on both chains;
    `tests/unit/test_typing_gate.py` and `tests/unit/test_experimentation_log_index.py`: "3 passed".
- **2026-12-10 23:41 GMT-3, after two reviews of the build, before the commit and the launch (no score, no cell
  run).** Fixed: the disclosure that on `nomao` HU − SQ also reweights the numerical loss against the categorical
  cross-entropy, with "trades" reworded and HU − SQ on the categorical error (`1 − acc_cat`) beside; the registered
  hashes, now printed in full, two of which had been abbreviated wrongly; the complete table `nomao_00nan.csv` (every
  gap's truth, untracked) added to the runner's hashes; the second call written as a pre-registered call (ticket 109's
  precedent) with its hypothesis; the wording on ADR 0026, the fresh seeds and the rule's authorship; E215's gate of
  E214 stated as met; gorgona8's chain now also waits while E222's `progress.log` holds a `cell FAILED` not followed
  by that cell's `cell done`, and checks the store role after the wait; the runner's `--selftest` now runs `--todo`
  for each queue of each machine and every refusal (`train`'s unit check moved before its training import). Not
  changed: the report stays out of the chains' freeze (a fix before the read must not block a relaunch, above); the
  `finetune_seconds` medians stay in `--checks` (times, said under Checks). The build note's runner line above ("3
  data hashes") is superseded by the one here. Final outputs, on gorgona8 at 10eae5a plus this commit's files:
  - `WIDE_HUBER_TABLE=nomao wide_huber_run.py --selftest`, exit 0: "selftest passed: {'gorgona8': 2, 'medusa1': 4}
    units; queues {'gorgona8': 1, 'medusa1': 2}, one seed each, 20nan then 40nan; SQ then HU; --todo per queue and its
    refusals, train's refusals; 4 data hashes equal, label column class; loss checkpoint and no calibration resolved".
    Without the table: "selftest passed: {'gorgona8': 2, 'medusa1': 7}"; with `WIDE_HUBER_H=1` the same; with
    `E212_SMOKE=1 WIDE_HUBER_H=1`: "{'medusa1': 2, 'gorgona8': 0}". By hand on gorgona8: `--todo 1 1` lists SQ, HU at
    `nomao_20nan` 2694 then SQ, HU at `nomao_40nan` 2694; `--todo 1 2`, `2 1`, `0 1` exit 1; `train SQ nomao_20nan
    4817` and `train SQ nomao_60nan 2694` exit 1 ("… is not a unit of E214 on gorgona8 (hostname gorgona8)").
  - `WIDE_HUBER_TABLE=nomao wide_huber_report.py --selftest`, exit 0: "selftest passed: on fabricated cells
    (gorgona8's under <state>/results, medusa1's under <state>/medusa1/results) the checks find 12 and print each
    cell's finetune_seconds; the read prints the categorical error beside; the primary comes out supported, then
    trades, mixed and refuted; the second call supported, then mixed and refuted; a missing cell stops the full checks
    and --partial finds 11; a pair split between machines, a wrong delta and a calibrated run are refused". On an
    absent state: `--checks --partial` exit 0 ("… found by machine: gorgona8 0, medusa1 0 of 12 cells"), `--checks`
    exit 1, `--gate` exit 1; without the table `--selftest` exit 1.
  - E212's and E215's paths, no score: `WIDE_HUBER_H=1 --checks` on E215's state, exit 0, ticket 102's recorded line
    ("checks passed: 18 runs, … units by machine: gorgona8 2, medusa1 7"); `--checks` on E212's state, exit 0; E215's
    `--gate` against E212's state, exit 0, "18 finished cells of 18", every check equal on 18 of 18 (KC beside 12 of
    12).
  - gorgona8's chain as a scratch copy (state, E222's logs and `sync/role.json` moved to scratch, `nvidia-smi` and
    `sleep` stubbed, the queue replaced by a stub that logs its environment and the runner's `--todo`, the runner
    dropped from FROZEN since it is uncommitted): E222 running, then ended with one cell FAILED, then that cell's `cell
    done` with the card at 3,000 MiB, then the card at 1 MiB: three "waiting:" lines, one per reason, then
    `--selftest`, queue 1 of 1 on card 0 at 16 threads with seed 2694's four cells, `--checks --partial` exit 0,
    "chain end"; a cell FAILED, done, FAILED again: still waits, and a STOP ends the wait with nothing launched; role
    follower with no tracking URI: refused, nothing launched; follower with a URI: runs; a launch commit not in HEAD's
    history: "source freeze FAILED"; the real chain with the uncommitted runner in FROZEN: "source freeze FAILED".
    medusa1's chain is unchanged since the build note's stubbed runs.
  - Strict mypy on the two Python files: "Success: no issues found in 2 source files"; `bash -n` OK on both chains;
    `tests/unit/test_typing_gate.py` and `tests/unit/test_experimentation_log_index.py`: "3 passed"; `git diff` from
    10eae5a on every path E222's chains freeze or import: empty.
- **2026-12-10 23:46 GMT-3, the lead's checks before the commit (no score).**
  - The user's decision time corrected from "about 21:35" to about 22:59 GMT-3 (the build's script was written at
    22:59:46, right after the answer), in this ticket, the log, TASKS and the plan.
  - Configuration by hand, against E191's recorded K runs on `nomao` (three files per level, all equal): SQ resolved
    under the recipe differs only on `DECODE_CHECKPOINT` (induced → loss), `DECODE_CALIBRATION` at 40nan (gaps → none)
    and `DECODE_HUBER_DELTA` (absent → 0.0); HU differs from SQ only by its arm flag, `--decode_huber_delta 0.036`.
  - E215's read reprinted with the edited `wide_huber_report.py` (`WIDE_HUBER_H=1`, E215's state): exit 0, stderr
    empty, and its output byte-identical to E215's stored `read.out` (`cmp`; neither file opened).
  - The second call stays a pre-registered call (E191's rule on the default at H, adapted to two levels as written
    above); the expectation figures are the lead's guess. The user may move the second call beside by a dated
    amendment before the read.
- **2026-12-10 23:57 GMT-3, launched (no score).** Commit 213da7f pushed; medusa1 pulled to it (cards at 2 MiB); the
  runner's `--selftest` there by hand with `WIDE_HUBER_TABLE=nomao`: "selftest passed: {'gorgona8': 2, 'medusa1': 4}
  units; … 4 data hashes equal, label column class; loss checkpoint and no calibration resolved". medusa1's chain
  started 23:47:04: "E222's chain ended; source freeze at 213da7f … and runner --selftest passed", "queues 1 and 2
  start, 1 on card 0 (seed 4817), 2 on card 1 (seed 9236), 16 threads a cell". gorgona8's chain started 23:47:04 and
  waits ("E222's chain on gorgona8 has not ended"). At about 23:56, in the store: two `RUNNING` parents under
  `wide-huber-nomao-2026-12-10`, arm SQ, host `medusa`, `loss`/`none`, `nomao_20nan` seeds 4817 and 9236; medusa1's
  cards at 8,770 MiB each.
- **2026-12-11 10:41 GMT-3, medusa1 done (no score).** "queues ended: 8 done, 0 failed" at 10:32:10; `--checks --partial`
  exit 0; "source freeze still holds at the end"; "chain end". GPU peak 20,694 MiB a card (under the 23,500 MiB
  contingency). gorgona8's chain started 02:17:04 once E222's had ended ("queue 1 starts on card 0 (seed 2694), 16
  threads a cell"); `nomao_20nan` SQ done 06:26:55 and HU 09:15:56, 0 failed; 40nan running.
- **2026-12-11 10:43 GMT-3:** E222 (ticket 109, `gas-drift` at H) was read at 10:43, before this study's read; it
  prints no `nomao` number.
- **2026-12-11 10:44 GMT-3, medusa1's cells copied and checked (no score).** `rsync -a --ignore-existing` of medusa1's
  `results/` into gorgona8's `<state>/medusa1/results/` (exit 0): 8 cell directories, the md5 list of every file equal
  on both sides. On gorgona8, `WIDE_HUBER_TABLE=nomao`, into `<state>/manual-after-medusa1/`: `--checks --partial`
  exit 0, stderr empty. In the store: 10 finished parents (`medusa` 4 SQ and 4 HU, gorgona8 1 SQ and 1 HU), each with
  its mirror, `loss`/`none`; one gorgona8 SQ parent `RUNNING` (40nan, training).
- **2026-12-11 16:27 GMT-3, all 12 cells done and checked, ready to read (no score).** gorgona8's chain: "queue ended:
  4 done, 0 failed" at 16:24:29 (`nomao_40nan` SQ done 13:36:57, HU 16:24:29), `--checks --partial` exit 0, "source
  freeze still holds at the end", "chain end". On gorgona8, `WIDE_HUBER_TABLE=nomao --checks` (full), exit 0, stderr
  empty: "checks passed: 12 runs, five folds each, delta per arm SQ 0.0, HU 0.036; loss checkpoint and no calibration in
  every run; units by machine: gorgona8 2, medusa1 4; found by machine: gorgona8 4, medusa1 8 of 12 cells", with each
  cell's median `finetune_seconds` (HU 822 to 1,219, SQ 1,787 to 2,327 a fold). In the store (gorgona8 leading): 12
  finished source parents under `wide-huber-nomao-2026-12-10` (`medusa` 4 SQ and 4 HU, `gorgona8` 2 SQ and 2 HU, all
  `loss`/`none`), each with exactly one mirror; each parent's artifact `metrics/raw_fold_metrics.csv` sha256-equal to
  the checked copy, 12 of 12. No amendment to the second call was asked for. Ready for the one read.
- **2026-12-11 16:38 GMT-3, the second call put to the user before the read (no score).** The 16:27 note's "No
  amendment to the second call was asked for" means only that none had been asked; the question was first put now.
  Asked whether the second call (SQ at H against the bar, E191's rule adapted to two levels) stays a pre-registered call
  or moves beside, the user answered at about 16:38 GMT-3: **"Manter como chamada (Recomendado)"**. The read prints both
  calls as written. Before it, no score: `git log 213da7f..HEAD` on `wide_huber_report.py` and `report_common.py`
  empty and `git diff --quiet` on both exit 0, so the report is the one the selftest passed at launch.

## Outcome (read once 2026-12-11 16:38 GMT-3; written 2026-12-11 16:39 GMT-3): primary refuted, second call supported

Read once at 16:38:57 GMT-3 at 04755f4, `WIDE_HUBER_TABLE=nomao`,
`QUEUE_STATE=/scratch2/diogoneiss/trident-2026-12-10-wide-huber-nomao`; `git log 213da7f..HEAD` empty on
`wide_huber_report.py` and `report_common.py`, working tree clean on them. Before it (notes of 16:27 and 16:38): full
`--checks` exit 0; in the store 12 source parents `FINISHED` and active (`gorgona8` 2 SQ and 2 HU, `medusa` 4 and 4),
none `RUNNING` or `FAILED`, `loss`/`none`, `decode_huber_delta` 0.0 on SQ and 0.036 on HU, `baseline_cache` on, one
mirror each; artifacts sha256-equal 12 of 12; the user kept the second call as a call. E222 (ticket 109) was read
before this study, at 10:43. Exit 0, stderr empty, 78 lines, sha256 `b8ddbcc2…c971f9c31e945`, copied unedited below.

**Two calls, never merged:**

| Variant | Primary: HU − SQ `mae_num_z` at H | Primary: HU − SQ `impute_score` at H | Second: SQ at H − bar `impute_score` |
|---|---|---|---|
| `nomao_20nan` | +0.0047 [+0.0036, +0.0058], worse | +0.0443 [+0.0313, +0.0573], worse | −0.0601 [−0.0811, −0.0392], better |
| `nomao_40nan` | +0.0063 [+0.0043, +0.0082], worse | +0.0829 [+0.0618, +0.1040], worse | −0.0926 [−0.1122, −0.0731], better |

- **Primary, E215's rule over two variants: refuted** (HU better by `mae_num_z` on 0 of 2; worse by `impute_score` on
  2). As written before the first cell: the gain read on `gas-drift` does not carry to the confirmation table at H.
  More than no gain: HU is worse than SQ by `mae_num_z` at both levels, every seed agreeing, on both machines.
- **Second call, ticket 80's rule (E191's) on SQ at H: supported** (better than the bar's best on 2 of 2). As written:
  E191's standing against the bar holds at the deployable readout at 20 and 40nan, on fresh seeds. It says nothing on
  60 or 80nan.
- **The expectation:** the primary came out at the outcome guessed least likely (refuted, about 15%); the second call
  as guessed (supported, about 85%). The guess was written after E215's read and is not independent of it.
- **Beside, no call (the printout says which side moved, nothing here says why):** HU − SQ on the categorical error is
  −0.0001 at 20nan (better) and none at 40nan, while `rmse_num_z` is worse by +0.058 and +0.111, so HU's
  `impute_score` loss sits on the numerical side; the extreme rows of `V81` to `V86` weigh on `rmse_num_z` and
  `impute_score`, but `mae_num_z`, which leans on them least, is worse too. HU − SQ is worse at K and at KC as well,
  by both measures at both levels, so the loss is not the loss checkpoint's alone. HU's loss checkpoint falls earlier
  and wider (epochs 163 to 420, medians 361 and 318) than SQ's (307 to 432, medians 386 and 365), and HU's H − K is
  worse by both measures at both levels. HU's shorter wall (2.1 h a run against 3.5 h) is its cache hit on SQ's
  baselines, not a cost of the loss. Each arm against missForest is in the printout.
- **Disclosures carried:** on `nomao` the flag rescales the numerical term against the categorical cross-entropy as
  well as changing the numerical loss, and HU's checkpoint is picked on the Huber validation loss, so the contrast is
  the flag as a user gets it, not the numerical loss alone; the eight extreme rows stay in; seed is confounded with
  machine (2694 on gorgona8, 4817 and 9236 on medusa1), every contrast within one machine. Never pooled with or
  differenced against E191, E212 or E215: E212 and E215 stand as read on `gas-drift`, the development table.
- No ADR or default change. The Huber loss is off by default and stays so; whether anything follows is the user's.

<details><summary>Printout (unedited)</summary>

```
checks passed: 12 runs, five folds each, delta per arm SQ 0.0, HU 0.036; loss checkpoint and no calibration in every run; units by machine: gorgona8 2, medusa1 4; found by machine: gorgona8 4, medusa1 8 of 12 cells
  nomao_20nan s2694 HU (gorgona8): finetune_seconds median 1214 per fold
  nomao_20nan s2694 SQ (gorgona8): finetune_seconds median 2173 per fold
  nomao_20nan s4817 HU (medusa1): finetune_seconds median 822 per fold
  nomao_20nan s4817 SQ (medusa1): finetune_seconds median 1940 per fold
  nomao_20nan s9236 HU (medusa1): finetune_seconds median 827 per fold
  nomao_20nan s9236 SQ (medusa1): finetune_seconds median 1787 per fold
  nomao_40nan s2694 HU (gorgona8): finetune_seconds median 1219 per fold
  nomao_40nan s2694 SQ (gorgona8): finetune_seconds median 2327 per fold
  nomao_40nan s4817 HU (medusa1): finetune_seconds median 831 per fold
  nomao_40nan s4817 SQ (medusa1): finetune_seconds median 1952 per fold
  nomao_40nan s9236 HU (medusa1): finetune_seconds median 831 per fold
  nomao_40nan s9236 SQ (medusa1): finetune_seconds median 1952 per fold

nomao_20nan (seeds [2694, 4817, 9236], 15 fold pairs; H: loss checkpoint, no calibration, induced cells)
  PRIMARY HU − SQ mae_num_z: 0.0514 against 0.0467, +0.0047 [+0.0036, +0.0058], by seed +0.0046, +0.0037, +0.0058 -> worse
  PRIMARY HU − SQ impute_score: 0.1624 against 0.1182, +0.0443 [+0.0313, +0.0573], by seed +0.0337, +0.0391, +0.0600 -> worse
  SECOND CALL SQ at H − bar (hgb, lgbm) impute_score: 0.1182 against 0.1783, -0.0601 [-0.0811, -0.0392], by seed -0.0515, -0.0596, -0.0694 -> better
  beside, no call:
  HU − SQ rmse_num_z: 0.2118 against 0.1534, +0.0584 [+0.0408, +0.0760], by seed +0.0443, +0.0515, +0.0794 -> worse
  HU − SQ categorical error (1 − acc_cat): 0.0010 against 0.0011, -0.0001 [-0.0001, -0.0000], by seed -0.0000, -0.0001, -0.0001 -> better
  HU − SQ at K mae_num_z: 0.0503 against 0.0465, +0.0038 [+0.0030, +0.0046], by seed +0.0030, +0.0037, +0.0047 -> worse
  HU − SQ at K impute_score: 0.1598 against 0.1180, +0.0418 [+0.0290, +0.0545], by seed +0.0295, +0.0388, +0.0570 -> worse
  HU − SQ at KC mae_num_z: 0.0529 against 0.0468, +0.0060 [+0.0052, +0.0068], by seed +0.0053, +0.0060, +0.0068 -> worse
  HU − SQ at KC impute_score: 0.1624 against 0.1184, +0.0440 [+0.0276, +0.0604], by seed +0.0291, +0.0385, +0.0644 -> worse
  SQ: H − K mae_num_z: 0.0467 against 0.0465, +0.0002 [-0.0004, +0.0008], by seed +0.0005, +0.0002, -0.0001 -> none
  SQ: H − K impute_score: 0.1182 against 0.1180, +0.0002 [-0.0001, +0.0004], by seed +0.0003, -0.0000, +0.0002 -> equivalent
  SQ: H − KC mae_num_z: 0.0467 against 0.0468, -0.0001 [-0.0007, +0.0004], by seed +0.0000, -0.0001, -0.0004 -> none
  SQ: H − KC impute_score: 0.1182 against 0.1184, -0.0002 [-0.0007, +0.0003], by seed -0.0002, -0.0002, -0.0003 -> equivalent
  SQ at H − missForest impute_score: 0.1182 against 0.1633, -0.0451 [-0.0568, -0.0334], by seed -0.0540, -0.0387, -0.0426 -> better
  HU: H − K mae_num_z: 0.0514 against 0.0503, +0.0011 [+0.0000, +0.0022], by seed +0.0021, +0.0002, +0.0010 -> worse
  HU: H − K impute_score: 0.1624 against 0.1598, +0.0027 [+0.0003, +0.0051], by seed +0.0045, +0.0003, +0.0032 -> worse
  HU: H − KC mae_num_z: 0.0514 against 0.0529, -0.0015 [-0.0028, -0.0002], by seed -0.0007, -0.0024, -0.0014 -> better
  HU: H − KC impute_score: 0.1624 against 0.1624, +0.0000 [-0.0070, +0.0071], by seed +0.0045, +0.0004, -0.0048 -> none
  HU at H − bar (hgb, lgbm) impute_score: 0.1624 against 0.1783, -0.0159 [-0.0345, +0.0028], by seed -0.0178, -0.0204, -0.0094 -> none
  HU at H − missForest impute_score: 0.1624 against 0.1633, -0.0008 [-0.0158, +0.0141], by seed -0.0202, +0.0004, +0.0174 -> none
  HU − SQ masked cells mae_num_z: 0.0559 against 0.0512, +0.0047 [+0.0035, +0.0059], by seed +0.0044, +0.0037, +0.0060 -> worse
  HU − missForest mae_num_z: 0.0514 against 0.0411, +0.0103 [+0.0090, +0.0115], by seed +0.0109, +0.0091, +0.0109 -> worse
  SQ − missForest mae_num_z: 0.0467 against 0.0411, +0.0056 [+0.0051, +0.0061], by seed +0.0063, +0.0054, +0.0051 -> worse
  SQ: loss checkpoint epoch per fold 351 to 422 (median 386); 3.52 h per run (folds' total_seconds)
  SQ: induced checkpoint epoch per fold 358 to 436 (median 394); 3.52 h per run (folds' total_seconds)
  HU: loss checkpoint epoch per fold 176 to 420 (median 361); 2.08 h per run (folds' total_seconds)
  HU: induced checkpoint epoch per fold 342 to 423 (median 387); 2.08 h per run (folds' total_seconds)

nomao_40nan (seeds [2694, 4817, 9236], 15 fold pairs; H: loss checkpoint, no calibration, induced cells)
  PRIMARY HU − SQ mae_num_z: 0.0661 against 0.0599, +0.0063 [+0.0043, +0.0082], by seed +0.0052, +0.0060, +0.0075 -> worse
  PRIMARY HU − SQ impute_score: 0.2386 against 0.1557, +0.0829 [+0.0618, +0.1040], by seed +0.0801, +0.0704, +0.0982 -> worse
  SECOND CALL SQ at H − bar (hgb) impute_score: 0.1557 against 0.2483, -0.0926 [-0.1122, -0.0731], by seed -0.0930, -0.0939, -0.0910 -> better
  beside, no call:
  HU − SQ rmse_num_z: 0.3105 against 0.2000, +0.1106 [+0.0815, +0.1396], by seed +0.1073, +0.0936, +0.1308 -> worse
  HU − SQ categorical error (1 − acc_cat): 0.0045 against 0.0046, -0.0001 [-0.0003, +0.0001], by seed -0.0001, -0.0002, -0.0000 -> none
  HU − SQ at K mae_num_z: 0.0631 against 0.0590, +0.0040 [+0.0032, +0.0049], by seed +0.0030, +0.0038, +0.0054 -> worse
  HU − SQ at K impute_score: 0.2318 against 0.1553, +0.0765 [+0.0572, +0.0958], by seed +0.0755, +0.0666, +0.0874 -> worse
  HU − SQ at KC mae_num_z: 0.0663 against 0.0594, +0.0069 [+0.0061, +0.0077], by seed +0.0063, +0.0065, +0.0079 -> worse
  HU − SQ at KC impute_score: 0.2346 against 0.1555, +0.0790 [+0.0603, +0.0977], by seed +0.0803, +0.0696, +0.0872 -> worse
  SQ: H − K mae_num_z: 0.0599 against 0.0590, +0.0008 [+0.0003, +0.0013], by seed +0.0004, +0.0007, +0.0014 -> worse
  SQ: H − K impute_score: 0.1557 against 0.1553, +0.0004 [-0.0000, +0.0008], by seed -0.0001, +0.0005, +0.0008 -> equivalent
  SQ: H − KC mae_num_z: 0.0599 against 0.0594, +0.0005 [-0.0001, +0.0010], by seed -0.0001, +0.0004, +0.0010 -> none
  SQ: H − KC impute_score: 0.1557 against 0.1555, +0.0001 [-0.0005, +0.0008], by seed -0.0007, +0.0006, +0.0006 -> equivalent
  SQ at H − missForest impute_score: 0.1557 against 0.2861, -0.1304 [-0.1444, -0.1164], by seed -0.1332, -0.1252, -0.1328 -> better
  HU: H − K mae_num_z: 0.0661 against 0.0631, +0.0030 [+0.0015, +0.0046], by seed +0.0026, +0.0030, +0.0036 -> worse
  HU: H − K impute_score: 0.2386 against 0.2318, +0.0068 [+0.0002, +0.0134], by seed +0.0044, +0.0043, +0.0116 -> worse
  HU: H − KC mae_num_z: 0.0661 against 0.0663, -0.0002 [-0.0017, +0.0013], by seed -0.0011, -0.0001, +0.0006 -> none
  HU: H − KC impute_score: 0.2386 against 0.2346, +0.0040 [-0.0033, +0.0113], by seed -0.0010, +0.0014, +0.0116 -> none
  HU at H − bar (hgb) impute_score: 0.2386 against 0.2483, -0.0098 [-0.0240, +0.0045], by seed -0.0129, -0.0235, +0.0072 -> none
  HU at H − missForest impute_score: 0.2386 against 0.2861, -0.0475 [-0.0610, -0.0340], by seed -0.0531, -0.0548, -0.0345 -> better
  HU − SQ masked cells mae_num_z: 0.0707 against 0.0654, +0.0053 [+0.0033, +0.0073], by seed +0.0037, +0.0055, +0.0068 -> worse
  HU − missForest mae_num_z: 0.0661 against 0.0781, -0.0120 [-0.0137, -0.0103], by seed -0.0121, -0.0128, -0.0111 -> better
  SQ − missForest mae_num_z: 0.0599 against 0.0781, -0.0183 [-0.0194, -0.0171], by seed -0.0174, -0.0188, -0.0187 -> better
  SQ: loss checkpoint epoch per fold 307 to 432 (median 365); 3.63 h per run (folds' total_seconds)
  SQ: induced checkpoint epoch per fold 312 to 448 (median 396); 3.63 h per run (folds' total_seconds)
  HU: loss checkpoint epoch per fold 163 to 403 (median 318); 2.10 h per run (folds' total_seconds)
  HU: induced checkpoint epoch per fold 351 to 449 (median 415); 2.10 h per run (folds' total_seconds)

E214 PRIMARY over 2 variants: HU better by mae_num_z on 0, worse by impute_score on 2 -> refuted
  (supported: better on both and worse on none; trades: better on both and worse on 1 or more; refuted: better on none; mixed: better on 1; fold-pair t, seed agreement; margin 1% of SQ's mean)
E214 SECOND CALL (ticket 80's rule, SQ at H against the bar's best by run, never merged with the primary): better on 2 of 2 -> supported
  (supported: better on both; refuted: better on none; mixed: otherwise; fold-pair t, seed agreement; margin 1% of the bar's mean)
```

</details>
