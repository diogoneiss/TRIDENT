# At H, is MAR's effect on the fill's standing lower on `kr-vs-kp`'s first gap draw than on its later draws? (E224; pre-registered 2026-12-11 17:46 GMT-3)

This ticket was written before the study's first cell. It has no smoke run: the chain starts its queues on the
runner's `--selftest`, and its checks and gate run when the queues end, before any CPU cell (below).

- **Why:** E196 ([85](85-off-mcar-contrast.md), T74) asked whether MAR's effect on the downstream standing of the
  default's fill (a forest's macro-F1 on the fill against the gaps left missing, under MAR minus under the matched
  control) is lower on `kr-vs-kp`'s first gap draw (E192's) than on its three later draws (E193's). It read the fill
  of each run's headline: K (the checkpoint chosen on the validation rows' own gaps, ADR 0015) at 20 and 40nan, KC (K
  calibrated on them, ADR 0027) at 60nan. Its call was **not settled**: C = −0.0097 [−0.0183, −0.0011], by seed
  −0.0137, +0.0024, −0.0178, one seed against the other two. H, the loss checkpoint with no calibration (ADR 0024),
  is the only deployable readout. Step 2 of the plan [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md)
  lists "the off-MCAR utility superset E196 (72 cells, about 8 h; every recorded effect is thin, no sentence rests on
  it)" among its full replications.
- **The user's go:** "concordo com tudo, va" (2026-12-09 15:24 GMT-3) to the plan, whose decision 5 amended ADR 0024:
  every new imputation study runs H as headline with calibration none, K and KC beside.
- **The user's decision (2026-12-11, about 16:38 GMT-3), verbatim: "E196 em H".** Asked, before E214's read, which job
  gorgona8's idle card should run next (the plan, section "E214 read; E196 at H decided"). The option's description
  said E196 "não fechou: um seed"; that was wrong: E196 ran three seeds and was not settled because one of them had the
  other sign (the plan's correction of 16:42 GMT-3).
- **Task:** T86 (state the imputation results on H, the deployable readout).
- **How this family was chosen (disclosure):** E196 was named in the plan's Step 2 on 2026-12-09, before any H read of
  the plan. The user picked when it runs after E214's, E219's, E220's, E221's and E222's outcomes. The cells are E196's,
  all 72; none was chosen on a read.
- **Code:** no training code changes, flags only. No file under `src/`, `train.py`, `datasets/`, `pyproject.toml` or
  `uv.lock` changes; no script of E192, E196, E219 or E223 changes. The new scripts import them.
  - `scripts/experiments/off_mcar_contrast_h_run.py` (new): the 72 cells, each with its recorded K run's configuration
    (a control pinned to its MAR sibling's resolution, as E196 trained it) and `--decode_checkpoint loss
    --decode_calibration none --score_induced_checkpoint --score_calibrated` (E219's `RECIPE`, imported from
    `h_sentinel_run.py`). It imports E196's runner first (which repoints E192's runner at import, as E196 did), then
    `bind` moves E192's runner's state, arm and tag to this study's and points E219's runner at this study's state,
    tag and units, at E196's state for the recorded runs, and at its own `check_configuration` (below). `--todo <q> 4`
    is E192's deal as E196 used it. `train` refuses any host but gorgona8, any thread count but 2, any state but this
    study's and a missing CUDA device. `--units` lists the deal; `--selftest` is below.
  - `scripts/experiments/off_mcar_contrast_h_report.py` (new): `--checks [--partial]`, `--gate`, `--jobs`, `run
    <variant> <seed>`, `--selftest` and the read (`--tally`). The checks and the equality gate are E219's
    (`h_sentinel_report.py`); the pair gate, the CPU cells, the stale check, the downstream report and the imputation
    side are E196's and E192's (`off_mcar_contrast.py`, `off_mcar_utility.py`), imported unchanged and pointed at this
    study's state.
  - `scripts/experiments/off_mcar_contrast_h_chain.sh` (new): the gorgona8 chain, launched by hand after the commit.
  - E196's docstrings say no other study's script may import its modules. This study imports them anyway, by the
    constraint "import, don't edit"; the order and the repointing are asserted (Checks).
  - Both Python files pass mypy strict; both `--selftest` pass (Notes).

## What is already seen (no score of this study's cells exists yet; one recorded K glimpse, below)

- **E196's read is published, whole** (ticket 85, "The read, unedited"): the primary, the secondary lines, the beside
  lines, the forest's means per draw and mechanism, and the imputation side per variant. Its fills are K at 20 and
  40nan and KC at 60nan of the same trajectories this study reruns.
- **E192 to E194** (tickets 81 to 83) are published, on other seeds: never pooled with this study.
- **Not seen:** H of any of the 72 cells, by any read. The store holds no non-mirror run with `decode_checkpoint =
  loss` on any `kr-vs-kp_marf*` file (a count by tags, 0, at 17:18 GMT-3).
- **Seen by a scout of this ticket, by accident, not used:** a `head` of one recorded K run's
  `tracking/diagnostic_manifest.json` (`kr-vs-kp_marf_20nan`, seed 4409) printed its five per-fold `impute_score`
  values (K's, the imputation side, which ticket 85 prints only as a three-seed mean). Its scope: the imputation side
  only, K not H, one variant and one seed, no downstream number; it changed no rule, cell or measure here, all of which
  are E196's. Nothing of this study opens a recorded run's `tracking/` files (a comment in the report says so).
- **Where H's fill equals K's.** At 20 and 40nan, in a fold whose loss epoch equals its induced epoch, H's ledger is
  K's ledger, so the CPU cell sees the fill E196 saw. That is expected, not a fault. At 60nan H drops KC's
  calibration in every fold.

## What this study is and is not (disclosures)

- **A second readout of E196's training at H, read by E196's rule word for word.** Same 24 files, seeds, machine,
  card, four cells at a time, decode patience 0, the recorded configuration but for the readout. Its outcome is about H.
- **Not a replication.** No new data and no new trajectory: these are the 72 trainings whose K read (C = −0.0097,
  seed 8243 against) is published, and the expectation below is reasoned from it. E224's call is about H only; it
  neither confirms, overturns nor revises E196's "not settled". A call that differs from E196's is not a test of H
  against K.
- **Where the differences come from.** Where the gate is equal, every difference between this read's fills and E196's
  comes from the readout: the checkpoint at 20 and 40nan, the checkpoint plus no calibration at 60nan (where E196's
  headline was KC). For a cell the gate finds different, that attribution does not hold; the Outcome names the cell
  and says the read stands unchanged. The read prints the gate's counts and says "the same trajectories" beside E196's
  lines only when the loss epoch, the induced epoch and K beside are equal on 72 of 72 and KC beside on 24 of 24.
- **One machine, no cross-machine term.** All 72 cells on gorgona8, where all 72 recorded runs ran (the store's host
  tags, asserted by the runner's `--selftest`). Seed and machine are not confounded, unlike E221's split (ADR 0035).
- **Never pooled with E192 to E194 or E196, never differenced against E196.** E196's read is printed beside with no
  test; a variant-level H − K follows by one subtraction and this study prints none.
- **Threads: 2 a cell, derived, not recorded.** The store, `progress.log` and ticket 85 hold no thread count for E196's
  training. Both E196 launches (22:34 GMT-3 on 2026-11-30 and 00:39 GMT-3 on 2026-12-01) ran `c15_queue.sh` with no
  `QUEUE_THREADS`, and `c15_queue.sh` reads `T=${QUEUE_THREADS:-2}` at all four of E196's commits and at HEAD; E192 to
  E194 record "2 threads a cell". If the gate differs on last digits only, threads are one candidate cause.
- **Not alone on the card then.** E196 shared gorgona8 with E195's and E197's cells for part of its run; this study
  runs alone. Bit-identity on one GPU is expected all the same.
- **The baseline cache.** Its key (hostname, library versions, the baselines' source files, the data and the cells;
  `src/training/baseline_cache.py`) holds no thread count, and none of those sources nor `uv.lock` changed since E196's
  pre-registration (09ede8c). Each cell should hit E196's entries. A hit is expected, not checked, so "baselines equal"
  is weak evidence of a reproduced trajectory; the epochs and K beside are the real evidence.
- **The data files are gitignored.** The 24 CSVs are outside the chain's freeze. Their sha1 is pinned in the runner
  and asserted by its `--selftest` (draw 1's six equal ticket 83's; draws 2 to 4's, unrecorded before, as on disk
  today, mtime 2026-11-30 00:16 GMT-3, before E196's first cell). `datasets/generate_mar_draws.py` is never rerun.
- **The CSV column named `K`.** E192's cell code names the decoder's fill `K` (the fill's name, `u.ARMS`). Here that
  column holds the H run's headline fill. The read relabels the printed lines (H for K, E224 for E196) and changes
  nothing else.
- **One table, one mechanism family, four fixed draws, three seeds.** Nothing about MAR in general or about a cause in
  draw 1. No default change and no ADR either way.

## Hypothesis and expectation (the lead's guess, written before the first cell)

- **Hypothesis (E196's):** D of draw 1 is lower than D of draws 2 to 4 on the same seeds and test folds, with H's fill.
- **Expectation (percent):** not settled about 60, confirmed about 20, not confirmed (equivalent) about 15, reversed
  about 5.
- **Reasons (guesses):** if the loss and induced epochs often coincide at 20 and 40nan (not measured here), H's fill
  equals K's in those folds and two thirds of the cells change little; at 60nan H loses KC's calibration on both sides of every pair and on every draw, and C is a difference
  of differences, so a shift shared by the draws cancels. E196's estimate was below zero with one seed of three against
  it; a small change in the 60nan third can move that seed either way. The rule needs all three seeds to agree, so "not
  settled" stays likeliest.

## Design and rule (fixed before the first cell)

- **Arm:** `default`. Tag `experiment = off-mcar-contrast-h-2026-12-11`, `arm = default`. Two threads a cell
  (`QUEUE_THREADS=2`).
- **Cells:** E196's: the 24 variants (draw 1: `kr-vs-kp_marf_<pp>nan` and `kr-vs-kp_marfctl_<pp>nan`; draws 2 to 4:
  `kr-vs-kp_marfd<k>_<pp>nan` and `kr-vs-kp_marfctld<k>_<pp>nan`; 20, 40 and 60nan) × seeds 4409/8243/4673: 72 runs,
  five folds each, all on gorgona8, card 0. State `/scratch2/diogoneiss/trident-2026-12-11-off-mcar-contrast-h`.
- **Configuration:** per cell, today's resolution (`hyperparams_override` = the MAR sibling's resolution for a
  control, then the recipe, whose flags win: `src/training/config.py`) equals the recorded run's `hyperparameters.json`
  on every key but `DECODE_CHECKPOINT` and `DECODE_CALIBRATION`, and the only key new since is `DECODE_HUBER_DELTA`
  0.0. The recorded run is `induced`/`none` at 20 and 40nan (measured missing rate 0.139 and 0.278, under `auto`'s 30%)
  and `induced`/`gaps` at 60nan, with `DECODE_PATIENCE` 0: one trajectory per cell, whatever the checkpoint. E219's
  `check_configuration` expects `gaps` from 40nan up, so this study's runner replaces it on E219's module with the
  same check keyed on E196's levels.
- **Source freeze:** every path in the chain's `FROZEN` exists and is tracked at the launch commit (`git cat-file -e
  <launch>:<path>` and `git ls-files --error-unmatch`, since `git diff` alone passes an untracked or new file), and
  `git diff --quiet <launch> -- <FROZEN>` holds. `FROZEN`: `src train.py datasets pyproject.toml uv.lock`,
  `c15_queue.sh`, the runner, the report, the chain itself, `scripts/__init__.py`, `scripts/experiments/__init__.py`, the runners the runner
  imports (`off_mcar_contrast_run.py`, `off_mcar_utility_run.py`, `h_sentinel_run.py`), and every other
  `scripts.experiments` module the report loads, as `sys.modules` lists them: `off_mcar_contrast.py`,
  `off_mcar_utility.py`, `indicator_utility.py`, `sliced_utility.py`, `sliced_run.py`, `h_sentinel_report.py`,
  `report_common.py`, `c15_report.py`, `c15_run.py`, `sliced_select_run.py`, `sliced_loss_run.py`,
  `uncalibrated_utility_read.py`, `decode_metric_report.py`, `decode_metric_run.py`, `classcond_run.py`,
  `blend_weights.py`, `confirmation_report.py`, `deployable_hybrid.py`, `hybrid_confirmation.py`,
  `hybrid_fresh_seeds.py`, `hybrid_selection_rules.py`, `missforest_hybrid.py`, `spread_mechanisms.py`,
  `tabpfn_blend.py`. The report's `--selftest` asserts that `FROZEN` names every `scripts` module loaded, so the list
  cannot drift; a grep of these modules finds no function-level import on this study's path (one in
  `off_mcar_utility_run.py`, of `classcond_run.py`, already frozen; `h_sentinel_report.read`'s, never called here). On a first start HEAD must be the launch commit; on a relaunch (a `progress.log` exists) the launch commit
  must be in HEAD's history, as E219's and E222's medusa1 chains. Checked at the start, before the CPU cells and at the
  end (logged). A commit to any of these about 40 paths after the launch (a report fix, or another session's commit to
  a shared module such as `report_common.py`) therefore skips the chain's CPU cells; they then run by hand under an
  amendment that names the commit.
- **CPU cells after the GPU, in the chain (the lead's choice):** when the four queues end and both `--checks
  --partial` and `--gate` pass, `--jobs` lists the finished runs whose CSV is missing (a failing `--jobs` skips them)
  and `run <variant> <seed>` computes each, one at a time, no GPU, logs unopened: `OMP_NUM_THREADS=4` (E196's, ticket
  85); `UTILITY_THREADS=4` (`sliced_utility`'s default) and `MKL_NUM_THREADS`/`OPENBLAS_NUM_THREADS=4` derived, not
  recorded. The forest primary does not depend on BLAS threads; the logistic beside line may
  (ticket 93: E186's logistic rows reproduced only at one BLAS thread). E196 ran them one at a time as each run finished; here they run after, about an
  hour more. `run` refuses a cell whose one finished run is not H on the recorded configuration, or that has a second
  finished run.

### The read (all 72 runs and 72 CSVs, the full checks, the pair gate)

- **Measure (E196's, word for word but for the readout):** per variant, seed and fold, the macro-F1 of a forest
  fitted on the table's own rows with the H run's fill (`H`) and with the gaps left missing; D = [F1(H) − F1(missing)]
  under MAR minus the same under the matched control, each side the mean over its pairs per (seed, fold).
- **Primary (E196's rule):** C = D(draw 1) − D(draws 2 to 4), 15 replicates (seed, fold), all 24 variants on the
  same test folds per seed (asserted). By `report_common.verdict` with a margin of 0.01 macro-F1:
  - **confirmed** when the plain 95% t interval of C lies below zero and every seed's mean is negative;
  - **reversed** when it lies above zero and every seed's mean is positive;
  - **not confirmed, equivalent** when neither holds and the interval lies within ±0.01;
  - **not settled** otherwise.
  - The corrected interval is printed beside and "fragile" is added when it includes zero; "beyond the margin" when
    the plain interval lies wholly outside ±0.01.
- **Secondary, same rule, no study-level call:** each draw's own D, draws 2 to 4 together and all four together.
- **Beside, no role:** draw 1 against each later draw; the forest's means per draw and mechanism; the primary's
  contrast with logistic regression; the imputation side (H against the bar's best per variant, tallied per mechanism).
- **Beside, no test against the above:** E196's read as printed in ticket 85 (from `## E196:` to its imputation side),
  taken from the committed ticket, labelled as the recorded runs' headline fills (K at 20 and 40nan, KC at 60nan), and
  closed by a line repeating that label. Never recomputed, pooled or differenced. Before it, the read prints the
  equality gate's counts (no score).
- **What each outcome means (E196's words, at H, fixed before the first cell):**
  - **confirmed:** at H, on these four fixed draws, the gap draw changes how MAR moves the deployable fill's standing
    on this table (draw 1 lower);
  - **reversed:** the same with the sign flipped (draw 1 higher);
  - **not confirmed, equivalent:** at H the draws are equivalent within 0.01;
  - **not settled:** at H nothing is said.
  - Each is about H only: not a claim about MAR, and nothing about K. E196's clause "so E192's call belonged to its
    draw" is dropped: E192's call was at K on other seeds, so no H read speaks to it. E194's contrast (printed at K)
    stays a difference seen once, after the fact, whatever this read says; it was never printed at H.
- **Read once,** on gorgona8: `off_mcar_contrast_h_report.py --tally` with `QUEUE_STATE` set to the state. It refuses
  a partial set (any of the 72 CSVs missing), failed checks (exits or raises), a failed pair gate, and a cell computed
  before its run's last fold ledger (stale).

## Gate (no score)

- **Equality counts, never blocking:** `--gate` runs E219's gate on every finished cell against its recorded E196 run,
  exactly and within 1e-9: the loss and induced epochs; K beside against the recorded headline at 20 and 40nan and its
  `uncalibrated` family at 60nan; K beside on the masked cells; every baseline column; KC beside against the recorded
  headline where E196 calibrated. That last line is labelled "KC beside (40nan and above)" in E219's code but fires
  only where the recorded run holds the `uncalibrated` family, here **60nan only: 24 cells, not 48**; 24 of 24 is the
  full count. All expected equal (same machine, card and threads as recorded, derived). A cell that differs still
  counts; a note lists what differed.
- **E196's pair gate, blocking the read:** both variants of each pair logged the same `hyperparameters.json`, and
  every fold ledger is present (`off_mcar_utility_run.gate`, pointed at this study's state). E196's second gate
  (every cell equal to E192's `hyperparameters.json`) cannot hold under H and is replaced by the configuration check
  against E196's own recorded run.
- `--gate` exits 1 when no cell is finished or the pair gate fails, else 0; the equality counts never change its exit.
  A failing `--gate` skips the chain's CPU cells.

## Checks (no score)

`off_mcar_contrast_h_report.py --checks` exits 0 only when every expected cell has (`--partial`: every finished cell),
through E219's checks: one finished run, five folds; `loss`/`none`, `DECODE_PATIENCE` 0, and the recorded
configuration but for the readout; the H, K and KC keys as `report_common.readout_key` resolves them; the headline, K
and KC beside, K beside on the masked cells, their cell counts, both epoch columns, `total_seconds` and
`finetune_seconds`, all with no null; equal cell counts across H, K and KC; no `decode/epochs_trained` and no
`uncalibrated` family; in the store, one `FINISHED` parent under the tag with `host = gorgona8`,
`decode_checkpoint = loss`, `decode_calibration = none`, `decode_patience = 0`, none `RUNNING`, and one mirror. It
prints `finetune_seconds` per cell, a time, not a score.

**What blocks what:** the queues start only on the freeze, the runner's `--selftest` and the card under 2,000 MiB; the
CPU cells only on `--checks --partial` and `--gate` passing, the freeze and no STOP file; the read on the full checks,
the pair gate, 72 CSVs and none stale. The equality counts block nothing; they decide only the read's "same
trajectories" wording.

`--selftest`s (no real run opened, no training):

- **Runner:** the 72 units; `--todo`'s deal, 18 a queue, equal queue by queue and in order to E196's `progress.log`
  `cell start` lines; the 72 recorded K runs' host `gorgona8` by the store's tags (read-only); the 24 data files' sha1;
  for every unit, the configuration `train` resolves (pin, then recipe) checked against its recorded run, and each
  control's configuration equal to its MAR sibling's; `train`'s refusals (seed 42, `OMP_NUM_THREADS` unset and 8, a
  state other than this study's, no CUDA device) and `todo`'s (5 of 4, 0 of 4, 1 of 2), each by its message, with
  `train.main` replaced by a function that raises so no refusal can train. It runs on gorgona8 only (asserted).
- **Report:** E196's rule on fabricated cells, calling confirmed, reversed, equivalent, and not settled (draw 1's MAR
  fill lowered on two seeds and raised on the third); the relabelling, with no "E196" or "F1(K)" left in this study's
  lines; ticket 85's printed read found at HEAD with its primary line as copied; on 72 fabricated runs (recorded ones
  made E196's: `impute_score` only, no calibration at 40nan), the checks finding 72 on gorgona8, the gate all equal with
  KC beside on 24 cells, a moved epoch counted without blocking; the configuration check refusing `gaps` recorded at
  40nan and `none` at 60nan; `run` reaching the cell on a clean H run and refusing a non-H run and a second finished
  run (`off_mcar_utility.cell` replaced by a recorder); `--jobs` listing 72; the read refusing a partial set, a non-H
  run, a missing fold ledger (and `--gate` exiting 1 on it) and a stale cell, then reading 72 cells ("confirmed", "the
  same trajectories"), with a moved epoch printing "trajectories not shown the same", and refusing again with one CSV
  removed; the chain's `FROZEN` naming every `scripts.experiments` module loaded. It does not cover the store check.

## Lost cells

E219's `LOST <variant> seed <seed>` lines cannot apply: its pattern (`^LOST ([a-z0-9-]+_\d+nan) seed (\d+)$`) does not
match these variant names (`kr-vs-kp_marfd2_20nan` holds a second underscore), and E196's report asserts all 72 cells.
A cell that fails reruns alone and unchanged (the chain relaunched; finished cells and written CSVs are skipped). No
cell is dropped by choice. If one cannot finish, a dated amendment says so, the read stays refused, and what then is
the user's.

## Machines, queues and schedule (2026-12-11, GMT-3)

- **gorgona8 only, the leader** (logs to `sqlite:///mlflow.db`), one RTX 3090 Ti, card 0; nothing on medusa1, where
  E223 runs under its own freeze (this commit touches none of its paths).
- **Four queues at once on card 0, two threads a cell** (8 of the Ryzen 9 5950X's 16 physical cores), E196's deal
  (`--todo <q> 4`, 18 cells each), through `c15_queue.sh` with `QUEUE_STATE`, `QUEUE_RUNNER` and `QUEUE_THREADS=2`.
- **Memory:** E196's cells were never logged. At 16:49 GMT-3 the card held 1 MiB, no trainer running. The chain refuses
  unless the card holds under 2,000 MiB; its logger records the peak to `<state>/gpu_mem.log`.
- **Walls, from E196's `progress.log`** (four at a time, a cache miss, the card shared with E195's and E197's cells
  for part of it): per cell 16 to 63 min, median 26 at every level; 2,055 cell-minutes, 510 to 520 a queue, so about
  8.6 h. Possibly less on a baseline-cache hit (about 0.6 of a miss on E219's gas-drift seed-42 pair on gorgona8,
  ticket 109; untested on `kr-vs-kp` at 2 threads) or on a card of its own, more for the two extra evaluation passes
  (`--score_induced_checkpoint`, `--score_calibrated`): **about 5.5 to 9 h of GPU**, then the CPU cells: E196's took
  about 50 s each one at a time beside its GPU cells, so **about 1 h** for 72.
- **Schedule:** GPU done launch + 5.5 to 9 h; CPU cells done about an hour later; the read after the chain's end line
  and the full checks.
- **Launch:** `setsid nohup bash scripts/experiments/off_mcar_contrast_h_chain.sh <launch> > /dev/null 2>&1 < /dev/null &`
  from the checkout root on gorgona8, `<launch>` being HEAD at a first start (this ticket's pre-registration commit or
  a later one, with the three scripts committed). Every command run by hand runs with `QUEUE_STATE=<state>` exported.
- **No timer.** A STOP file in the state stops the queues between cells and skips the CPU cells. Nothing reads a cell
  log or a CPU cell log; progress is read from `progress.log` and `chain.log`.

## Cost

GPU: about 5.5 to 9 h on gorgona8's one card. CPU: eight compute threads during the queues, four during the CPU cells
(about 1 h).

## Departures from the plan

The plan's item is "the off-MCAR utility superset E196 (72 cells, about 8 h; every recorded effect is thin, no
sentence rests on it)".

- (a) **A second readout, not a replication:** the plan files this item under "full replications", but no new data
  and no new trajectory enter: E196's seeds, machine and card, as E221's and E222's same-machine cells. Its call is
  about H only and does not revise E196's (above).
- (b) **Its rule is E196's,** word for word but for the readout; the plan defines no rule for Step 2.
- (c) **Cost:** about 5.5 to 9 h of GPU and 1 h of CPU, against the plan's 8 h.
- (d) **The equality gate's KC line covers 24 cells** (60nan), not the 48 its label suggests; no lost-cell lines
  (above).

## Notes

- **2026-12-11 17:46 GMT-3, the build, before the commit and the launch (no score, no cell run).** On gorgona8 at
  af8229b plus this commit's files, after the review's fixes; `QUEUE_STATE` the real state path (absent) unless said;
  the state stayed absent throughout. Every line below is the final run of each command.
  - Strict mypy on the two Python files, exit 0: "Success: no issues found in 2 source files". `bash -n` on the chain: exit 0.
  - `off_mcar_contrast_h_run.py --selftest`, exit 0: "selftest passed: 72 units (E196's 24 variants x seeds 4409/8243/4673) on gorgona8, 18 in each of 4 queues, the deal equal to E196's progress.log queue by queue in order; the 72 recorded K runs' host gorgona8 by the store's tags; the 24 data files' sha1 as pinned; 72 units' configuration as train resolves it (control pinned to its sibling, then the recipe) equal to the recorded run's but for DECODE_CHECKPOINT, DECODE_CALIBRATION (and DECODE_HUBER_DELTA 0.0, new since), recorded induced/none at 20 and 40nan and induced/gaps at 60nan; loss checkpoint and no calibration resolved; DECODE_PATIENCE 0; each control's configuration equal to its MAR sibling's; train refuses seed 42, OMP_NUM_THREADS unset and 8, a state other than E224's and no CUDA device, and todo refuses 5 of 4, 0 of 4 and 1 of 2 (train.main replaced by a function that raises)".
  - `--todo 1 4` to `4 4`, each exit 0, 18 lines: queue 1 `default kr-vs-kp_marf_20nan 4409` to `default kr-vs-kp_marfd4_40nan 8243`;
    queue 2 `default kr-vs-kp_marf_20nan 4673` to `default kr-vs-kp_marfd4_60nan 4409`; queue 3 `default kr-vs-kp_marf_20nan 8243` to
    `default kr-vs-kp_marfd4_60nan 4673`; queue 4 `default kr-vs-kp_marf_40nan 4409` to `default kr-vs-kp_marfd4_60nan 8243`. `--todo 1 2`,
    `5 4`, `0 4`: exit 1, "E224 runs on gorgona8 in queues 1 to 4, not 1 of 2 on gorgona8" (and 5 of 4, 0 of 4).
    `--units`: exit 0, 72 lines.
  - `off_mcar_contrast_h_report.py --selftest` (`QUEUE_STATE` a scratch path), exit 0: "selftest passed: E196's rule at H on fabricated cells: confirmed, reversed, equivalent, not settled (one seed against the other two); E196's labels relabelled E224 and its fill H, none left; E196's printed read found in ticket 85 at HEAD; on 72 fabricated runs the checks (72 on gorgona8) and the gate all equal, KC beside on the 24 cells at 60nan only, a moved epoch counted without blocking; the configuration check refuses gaps recorded at 40nan and none at 60nan; the read refuses a partial set, a non-H run, a missing fold ledger (pair gate, and --gate exits 1) and a stale cell, then reads 72 cells, prints confirmed and the same trajectories, and with a moved epoch prints them not shown the same; run refuses a non-H run and a second finished run and reaches the cell otherwise; --jobs lists 72; the chain's FROZEN names every scripts module loaded".
  - On the empty real state: `--checks --partial` exit 0, "checks passed: 0 cells ({'gorgona8': 0, 'medusa1': 0}), 0 with numerical metrics; one finished run each, five folds, loss checkpoint and no calibration, every other recorded hyperparameter the recorded run's (DECODE_PATIENCE 0); every column the read and the gate use with no null; H, K and KC keys as report_common resolves them, with equal cell counts; no epochs_trained, no uncalibrated family; store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 0"; `--checks` exit 1, "kr-vs-kp_marf_20nan seed 4409: 0 finished runs; only --partial reads an incomplete study"; `--gate` exit 1,
    "gate against the recorded K runs under /scratch2/diogoneiss/trident-2026-11-30-off-mcar-contrast: 0 finished cells of 72", "gate: 0 finished cells with a finished sibling checked, 0 failures", "refused: no finished cell to gate"; `--jobs` exit 0, nothing; `--tally` exit 1, "incomplete: 72 of 72 cells are not computed"; `run kr-vs-kp_marf_20nan
    4409` exit 1, "AssertionError: ('kr-vs-kp_marf_20nan', 4409, 0)".
  - The chain in a scratch clone at af8229b with the three scripts committed there (the clone's HEAD as the launch),
    the state in the scratchpad, Python and the queue invocation stubbed, `nvidia-smi` on `PATH` reading 1 MiB, real
    hostname and `git`: normal, exit 0, freeze and `--selftest` logged, `--checks --partial` and `--gate` exit 0, "CPU
    cells start: 2 to compute, one at a time, 4 threads", "CPU cells ended: 2 done, 0 failed", "source freeze still
    holds at the end", "chain end"; `--gate` failing: "--gate failed (no finished cell, or E196's pair gate): CPU cells
    skipped"; `--jobs` failing: "--jobs FAILED (see …): CPU cells skipped"; `--checks --partial` failing: "--checks
    --partial failed: CPU cells skipped"; a STOP file: "STOP file: CPU cells skipped"; launch af8229b on a first start:
    "source freeze FAILED: HEAD <clone head>, launch af8229b; nothing launched", exit 1; launch af8229b on a relaunch
    (a `progress.log` there): "source freeze FAILED: scripts/experiments/off_mcar_contrast_h_run.py is not tracked in
    af8229b; nothing launched", exit 1; `report_common.py` edited in the working tree: "source freeze FAILED: … differ
    from …; nothing launched", exit 1. No logger left.
  - Mutations: the report's `--selftest` against a copy of the chain with `$E/report_common.py`, `scripts/__init__.py`
    or `$REPORT` removed from `FROZEN` fails each time ("modules missing from the chain's FROZEN: [...]"). The freeze
    functions alone, in a scratch clone: untracked runner at af8229b, "tracked FAILED"; committed, both pass; an edit
    to `report_common.py`, frozen fails; the report un-tracked again (`git rm --cached`), both fail.
  - `tests/unit/test_typing_gate.py` and `tests/unit/test_experimentation_log_index.py`, after the stamps: "3 passed in
    2.84s".
- **2026-12-11 17:48 GMT-3, launched (no score).** Commit 44a9d91 pushed; card at 1 MiB. Chain started 17:46:42:
  "source freeze at 44a9d91 against 44a9d91… and runner --selftest passed", "queues 1 2 3 4 start (E196's deal, 18
  cells each, all on card 0, 2 threads a cell)"; four `cell start` lines (`kr-vs-kp_marf_20nan` seeds 4409, 4673,
  8243 and `_40nan` 4409). At 17:48 in the store: four `RUNNING` parents under the tag, host `gorgona8`,
  `loss`/`none`; the card at 2,562 MiB, 100%.
- **2026-12-11 18:15 GMT-3, first four cells done and checked by hand (no score).** Done at 18:14:28 (about 28 min
  each, four at a time). Into `<state>/manual-first4/`, `QUEUE_STATE` exported: `--checks --partial` exit 0 ("checks
  passed: 4 cells … store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 4");
  `--gate` exit 0, every equality line "equal on 4 of 4" (loss epoch, induced epoch, K beside, K beside on the masked
  cells, baselines, each exact and within 1e-9), the pair gate 0 failures. Next, by script and printing counts only,
  before any CPU cell: per fold, whether the loss epoch equals the induced epoch (from `metrics/raw_fold_metrics.csv`,
  epochs, no score), and whether this run's `imputation_fold_<k>_cells.csv` is byte-equal to the recorded run's. The
  ledger must equal E196's exactly in the folds whose two epochs agree and differ in the others; at 60nan it must differ
  in every fold. Otherwise the CPU cells would not be reading H's fill, and the read waits.
- **2026-12-11 18:16 GMT-3, the ledger check on the first four cells (no score).** By script (scratch
  `e224_ledger.py` and `e224_ledger2.py`, counts only): in all 20 folds (15 at 20nan, 5 at 40nan) the loss epoch
  differs from the induced epoch, and this run's `imputation_fold_<k>_cells.csv` differs from the recorded run's; in
  each of the 20 the cells, their order and their truths (`row`, `column`, `actual`) are the recorded run's, and the
  `imputed` column differs on some cells (3,666 of 143,363 in all). No fold had equal epochs, so the "equal ledger
  where the epochs agree" branch is not yet exercised. The ledgers the CPU cells will read are H's fill on the same
  gaps. At about 28 min a cell, the GPU part ends about 02:10 GMT-3 on 2026-12-12 and the CPU cells about an hour
  later.

- **2026-12-12 01:28 GMT-3, the chain ended; full checks, gate, ledgers and artifacts (no score).** `chain.log`: "queues 1 2 3
  4 ended: 72 done, 0 failed" (00:56:24), `--checks --partial` and `--gate` exit 0 (00:56:47, 00:56:54), "CPU cells
  ended: 72 done, 0 failed; 72 of 72 CSVs present", "source freeze still holds at the end" and "chain end" (01:26:24).
  Then, with `QUEUE_STATE` set, stdout and stderr apart, both exit 0 with empty stderr:

  ```
  $ off_mcar_contrast_h_report.py --checks
  checks passed: 72 cells ({'gorgona8': 72, 'medusa1': 0}), 0 with numerical metrics; one finished run each, five folds, loss checkpoint and no calibration, every other recorded hyperparameter the recorded run's (DECODE_PATIENCE 0); every column the read and the gate use with no null; H, K and KC keys as report_common resolves them, with equal cell counts; no epochs_trained, no uncalibrated family; store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 72
  $ off_mcar_contrast_h_report.py --gate
  gate against the recorded K runs under /scratch2/diogoneiss/trident-2026-11-30-off-mcar-contrast: 72 finished cells of 72
    loss epoch: equal on 72 of 72
    loss epoch (within 1e-9): equal on 72 of 72
    induced epoch: equal on 72 of 72
    induced epoch (within 1e-9): equal on 72 of 72
    K beside: equal on 72 of 72
    K beside (within 1e-9): equal on 72 of 72
    K beside, masked cells: equal on 72 of 72
    K beside, masked cells (within 1e-9): equal on 72 of 72
    baselines: equal on 72 of 72
    baselines (within 1e-9): equal on 72 of 72
    KC beside (40nan and above): equal on 24 of 24
    KC beside (40nan and above) (within 1e-9): equal on 24 of 24
  gate: 72 finished cells with a finished sibling checked, 0 failures
  ```

  - **Ledgers, all 72 cells (scratch script, no score):** 360 folds, every one with the same cells, populations and
    truths as its recorded K run's. In 358 folds H's loss epoch differs from K's induced epoch and the fills differ
    on some cells (126,450 of 3,184,865 values in all). Two folds have equal epochs: `kr-vs-kp_marfctld2_20nan` seed
    4409 fold 4, fills all equal (recorded calibration `none`); `kr-vs-kp_marfd3_60nan` seed 4409 fold 5, fills differing
    on 245 of 11,142, all induced categorical cells, the recorded run being calibrated (`gaps`, KC in its ledger) and
    H not. So the CPU cells read H's fill, and the one equal-epoch difference is calibration, as the gate's KC line
    (equal on 24 of 24) implies.
  - **Artifacts:** each of the 72 parents' MLflow `raw_fold_metrics.csv` byte-equal to the disk's.
  - Next: `--tally`, the one read.
- **2026-12-12 01:32 GMT-3, two more checks before the read (counts only).** The recorded K runs' `DECODE_CALIBRATION` by
  level: `none` on the 24 cells at 20nan and the 24 at 40nan, `gaps` on the 24 at 60nan. So the recorded ledger is K's
  at 20 and 40nan and KC's at 60nan, and the gate's line "KC beside (40nan and above)" counts the 24 cells at 60nan only
  (a label quirk of the report, left as printed). A scratch script scored each H run's induced ledger as the run does
  (`tabpfn_blend._score` on the fold's mean/mode baseline): 360 of 360 folds reproduce the run's logged H headline
  `impute_score` within 1e-9, so every ledger the CPU cells read is H's fill, the 60nan ones included. That replaces
  the "as the gate's KC line implies" of the note above.


## Outcome (read once 2026-12-12 01:32 GMT-3; written 2026-12-12 01:34 GMT-3): confirmed (fragile)

Read once from 01:32:39 GMT-3 at 28159eb on gorgona8, `--tally`, `QUEUE_STATE` set, stdout and stderr apart; `git log
44a9d91..HEAD` and `git status` empty on the reporter, the runner, `report_common.py`, `h_sentinel_report.py`,
`off_mcar_contrast.py` and `off_mcar_utility.py`, and the chain logged "source freeze still holds at the end" at
01:26:24. Exit 0 by 01:32:42 (`tally.exit`'s mtime; the 72 CPU cells were the chain's, read from their CSVs), stderr
empty, 182 lines, sha256 `59cc293c6cfbb214fb8311ea088d09c72d7185eca7252d55bd44c5147abb4354`, copied whole and unedited below. Lines 1 to 73 are byte-equal to `checks_full.out`,
line 74 to the last line of `gate_full.out` and lines 76 to 88 to its first 13 (notes of 01:28 and 01:30).

**Primary (E196's rule at H):** C = D(draw 1) − D(draws 2 to 4) = −0.0133 [−0.0206, −0.0059] (corrected interval
[−0.0302, +0.0036]), by seed −0.0172, −0.0028, −0.0197 → **confirmed (fragile: the corrected interval includes 0)**. Not
"beyond the margin": that label needs the plain interval wholly outside ±0.01, and its upper end is −0.0059.

- **What it means, as written before the first cell:** "at H, on these four fixed draws, the gap draw changes how MAR
  moves the deployable fill's standing on this table (draw 1 lower)". It is about H only: not a claim about MAR, and
  nothing about K. The ticket wrote nothing further for the fragile case; no question goes to the user from it.
- **Not a replication.** E224 shares every training trajectory and every forest arm with E196 but the fill's: the gate
  is equal on every line (72 of 72; KC 24 of 24), and the fill-independent forest means (missing, naive, truth,
  naive+ind, truth+ind) of the eight draw-and-mechanism rows equal E196's printed ones (a check after the read, by
  script, on the printout). E196's printed call at K/KC is "not settled" (−0.0097, by seed −0.0137, +0.0024, −0.0178);
  here seed 8243's mean is −0.0028, so every seed agrees. Nothing is differenced or pooled, and E196's call stands as
  read.
- **The fills:** H's kept epoch equals K's in 2 of 360 folds: at 20nan (`marfctld2`, seed 4409, fold 4) the ledgers are
  equal; at 60nan (`marfd3`, seed 4409, fold 5) the recorded ledger is KC's, so the ledger cannot show it. Every H ledger
  reproduces its run's H headline (360 of 360, note of 01:30).
- **Secondary and beside, no call (as printed):** draw 1's own D −0.0087, not settled; draws 2 to 4 +0.0046, "MAR raises
  the fill's standing" (fragile); all four +0.0013, equivalent within 0.01. Logistic regression on the primary's
  contrast: −0.0052 [−0.0122, +0.0019], not settled. The imputation side: H better than the bar's best on 11 of 12
  `marf` and 11 of 12 `marfctl` variants, no difference on one each.
- **The expectation:** confirmed was guessed at about 20% (not settled about 60).
- **Printout quirks, left as printed:** the three "draw 1 minus draw k" lines carry the primary's label text (E196's
  printout did the same); "KC beside (40nan and above)" counts the 24 cells at 60nan only (40nan was uncalibrated, note
  of 01:30); "rmse_num_z at most nan" because `kr-vs-kp` has no numerical column.
- **Disclosures carried:** the scout saw five K values of one recorded run (ticket's disclosure); 2 threads a cell
  were derived, not recorded for E196; one machine (gorgona8), one card. Never pooled with E192 to E194 or E196.
- No default change and no ADR. The thesis sentence is the user's.

<details><summary>Printout (unedited)</summary>

```
  kr-vs-kp_marf_20nan s4409: finetune_seconds per fold 163 to 167
  kr-vs-kp_marf_20nan s8243: finetune_seconds per fold 157 to 166
  kr-vs-kp_marf_20nan s4673: finetune_seconds per fold 163 to 168
  kr-vs-kp_marfctl_20nan s4409: finetune_seconds per fold 164 to 170
  kr-vs-kp_marfctl_20nan s8243: finetune_seconds per fold 159 to 163
  kr-vs-kp_marfctl_20nan s4673: finetune_seconds per fold 161 to 165
  kr-vs-kp_marf_40nan s4409: finetune_seconds per fold 159 to 166
  kr-vs-kp_marf_40nan s8243: finetune_seconds per fold 152 to 157
  kr-vs-kp_marf_40nan s4673: finetune_seconds per fold 153 to 155
  kr-vs-kp_marfctl_40nan s4409: finetune_seconds per fold 155 to 158
  kr-vs-kp_marfctl_40nan s8243: finetune_seconds per fold 152 to 157
  kr-vs-kp_marfctl_40nan s4673: finetune_seconds per fold 158 to 163
  kr-vs-kp_marf_60nan s4409: finetune_seconds per fold 151 to 153
  kr-vs-kp_marf_60nan s8243: finetune_seconds per fold 154 to 162
  kr-vs-kp_marf_60nan s4673: finetune_seconds per fold 151 to 156
  kr-vs-kp_marfctl_60nan s4409: finetune_seconds per fold 142 to 158
  kr-vs-kp_marfctl_60nan s8243: finetune_seconds per fold 153 to 160
  kr-vs-kp_marfctl_60nan s4673: finetune_seconds per fold 152 to 156
  kr-vs-kp_marfd2_20nan s4409: finetune_seconds per fold 163 to 166
  kr-vs-kp_marfd2_20nan s8243: finetune_seconds per fold 159 to 160
  kr-vs-kp_marfd2_20nan s4673: finetune_seconds per fold 158 to 161
  kr-vs-kp_marfctld2_20nan s4409: finetune_seconds per fold 156 to 162
  kr-vs-kp_marfctld2_20nan s8243: finetune_seconds per fold 156 to 161
  kr-vs-kp_marfctld2_20nan s4673: finetune_seconds per fold 155 to 161
  kr-vs-kp_marfd2_40nan s4409: finetune_seconds per fold 154 to 161
  kr-vs-kp_marfd2_40nan s8243: finetune_seconds per fold 154 to 162
  kr-vs-kp_marfd2_40nan s4673: finetune_seconds per fold 154 to 161
  kr-vs-kp_marfctld2_40nan s4409: finetune_seconds per fold 154 to 159
  kr-vs-kp_marfctld2_40nan s8243: finetune_seconds per fold 157 to 162
  kr-vs-kp_marfctld2_40nan s4673: finetune_seconds per fold 160 to 164
  kr-vs-kp_marfd2_60nan s4409: finetune_seconds per fold 152 to 159
  kr-vs-kp_marfd2_60nan s8243: finetune_seconds per fold 153 to 155
  kr-vs-kp_marfd2_60nan s4673: finetune_seconds per fold 153 to 157
  kr-vs-kp_marfctld2_60nan s4409: finetune_seconds per fold 150 to 153
  kr-vs-kp_marfctld2_60nan s8243: finetune_seconds per fold 150 to 154
  kr-vs-kp_marfctld2_60nan s4673: finetune_seconds per fold 149 to 153
  kr-vs-kp_marfd3_20nan s4409: finetune_seconds per fold 157 to 161
  kr-vs-kp_marfd3_20nan s8243: finetune_seconds per fold 154 to 165
  kr-vs-kp_marfd3_20nan s4673: finetune_seconds per fold 157 to 159
  kr-vs-kp_marfctld3_20nan s4409: finetune_seconds per fold 155 to 160
  kr-vs-kp_marfctld3_20nan s8243: finetune_seconds per fold 161 to 163
  kr-vs-kp_marfctld3_20nan s4673: finetune_seconds per fold 160 to 164
  kr-vs-kp_marfd3_40nan s4409: finetune_seconds per fold 156 to 162
  kr-vs-kp_marfd3_40nan s8243: finetune_seconds per fold 156 to 161
  kr-vs-kp_marfd3_40nan s4673: finetune_seconds per fold 156 to 159
  kr-vs-kp_marfctld3_40nan s4409: finetune_seconds per fold 160 to 164
  kr-vs-kp_marfctld3_40nan s8243: finetune_seconds per fold 153 to 157
  kr-vs-kp_marfctld3_40nan s4673: finetune_seconds per fold 160 to 164
  kr-vs-kp_marfd3_60nan s4409: finetune_seconds per fold 150 to 151
  kr-vs-kp_marfd3_60nan s8243: finetune_seconds per fold 150 to 151
  kr-vs-kp_marfd3_60nan s4673: finetune_seconds per fold 149 to 151
  kr-vs-kp_marfctld3_60nan s4409: finetune_seconds per fold 148 to 151
  kr-vs-kp_marfctld3_60nan s8243: finetune_seconds per fold 148 to 151
  kr-vs-kp_marfctld3_60nan s4673: finetune_seconds per fold 149 to 152
  kr-vs-kp_marfd4_20nan s4409: finetune_seconds per fold 151 to 154
  kr-vs-kp_marfd4_20nan s8243: finetune_seconds per fold 157 to 163
  kr-vs-kp_marfd4_20nan s4673: finetune_seconds per fold 159 to 161
  kr-vs-kp_marfctld4_20nan s4409: finetune_seconds per fold 162 to 163
  kr-vs-kp_marfctld4_20nan s8243: finetune_seconds per fold 162 to 163
  kr-vs-kp_marfctld4_20nan s4673: finetune_seconds per fold 162 to 165
  kr-vs-kp_marfd4_40nan s4409: finetune_seconds per fold 159 to 166
  kr-vs-kp_marfd4_40nan s8243: finetune_seconds per fold 150 to 158
  kr-vs-kp_marfd4_40nan s4673: finetune_seconds per fold 157 to 161
  kr-vs-kp_marfctld4_40nan s4409: finetune_seconds per fold 162 to 164
  kr-vs-kp_marfctld4_40nan s8243: finetune_seconds per fold 153 to 160
  kr-vs-kp_marfctld4_40nan s4673: finetune_seconds per fold 152 to 156
  kr-vs-kp_marfd4_60nan s4409: finetune_seconds per fold 145 to 151
  kr-vs-kp_marfd4_60nan s8243: finetune_seconds per fold 146 to 151
  kr-vs-kp_marfd4_60nan s4673: finetune_seconds per fold 145 to 151
  kr-vs-kp_marfctld4_60nan s4409: finetune_seconds per fold 146 to 152
  kr-vs-kp_marfctld4_60nan s8243: finetune_seconds per fold 157 to 160
  kr-vs-kp_marfctld4_60nan s4673: finetune_seconds per fold 146 to 152
checks passed: 72 cells ({'gorgona8': 72, 'medusa1': 0}), 0 with numerical metrics; one finished run each, five folds, loss checkpoint and no calibration, every other recorded hyperparameter the recorded run's (DECODE_PATIENCE 0); every column the read and the gate use with no null; H, K and KC keys as report_common resolves them, with equal cell counts; no epochs_trained, no uncalibrated family; store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 72
gate: 72 finished cells with a finished sibling checked, 0 failures
### The equality gate against E196's recorded runs (counts only, never blocking)
gate against the recorded K runs under /scratch2/diogoneiss/trident-2026-11-30-off-mcar-contrast: 72 finished cells of 72
  loss epoch: equal on 72 of 72
  loss epoch (within 1e-9): equal on 72 of 72
  induced epoch: equal on 72 of 72
  induced epoch (within 1e-9): equal on 72 of 72
  K beside: equal on 72 of 72
  K beside (within 1e-9): equal on 72 of 72
  K beside, masked cells: equal on 72 of 72
  K beside, masked cells (within 1e-9): equal on 72 of 72
  baselines: equal on 72 of 72
  baselines (within 1e-9): equal on 72 of 72
  KC beside (40nan and above): equal on 24 of 24
  KC beside (40nan and above) (within 1e-9): equal on 24 of 24

## E224, ticket 85's measure and rule at H: macro-F1 of a forest fitted on each table's own rows; 24 variants of kr-vs-kp (four gap draws of marf and its control marfctl at 20/40/60nan), seeds 4409/8243/4673; 72 cells, all on the same test folds per seed

### Primary: D of draw 1 minus D of draws 2 to 4, where D = [F1(H) − F1(missing)] under MAR minus the same under the control, each side the mean over its pairs per (seed, fold); 15 replicates; plain 95% t interval with every seed agreeing in sign, margin 0.01 (NB: corrected)
- -0.0133 [-0.0206, -0.0059] (NB [-0.0302, +0.0036]), by seed -0.0172, -0.0028, -0.0197 -> confirmed: MAR's effect on the fill's standing is lower on draw 1 than on draws 2 to 4 (fragile: the corrected interval includes 0)
E224: confirmed: MAR's effect on the fill's standing is lower on draw 1 than on draws 2 to 4

### Secondary, no study-level call: each draw's own D by the same rule, and the four draws together (twelve pairs)
- draw 1: -0.0087 [-0.0164, -0.0010] (NB [-0.0264, +0.0090]), by seed -0.0141, +0.0010, -0.0130 -> not settled
- draw 2: +0.0105 [+0.0027, +0.0183] (NB [-0.0074, +0.0285]), by seed +0.0135, +0.0024, +0.0156 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- draw 3: +0.0005 [-0.0049, +0.0060] (NB [-0.0120, +0.0131]), by seed -0.0014, +0.0046, -0.0017 -> equivalent within 0.01
- draw 4: +0.0027 [-0.0029, +0.0084] (NB [-0.0103, +0.0157]), by seed -0.0028, +0.0045, +0.0064 -> equivalent within 0.01
- draws 2 to 4: +0.0046 [+0.0009, +0.0083] (NB [-0.0039, +0.0131]), by seed +0.0031, +0.0039, +0.0068 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- all four draws: +0.0013 [-0.0026, +0.0051] (NB [-0.0076, +0.0102]), by seed -0.0012, +0.0031, +0.0019 -> equivalent within 0.01

### Beside: the contrast of draw 1 against each later draw, the same rule, no study role
- draw 1 minus draw 2: -0.0192 [-0.0302, -0.0082] (NB [-0.0445, +0.0061]), by seed -0.0276, -0.0014, -0.0286 -> confirmed: MAR's effect on the fill's standing is lower on draw 1 than on draws 2 to 4 (fragile: the corrected interval includes 0)
- draw 1 minus draw 3: -0.0092 [-0.0178, -0.0006] (NB [-0.0290, +0.0106]), by seed -0.0127, -0.0036, -0.0113 -> confirmed: MAR's effect on the fill's standing is lower on draw 1 than on draws 2 to 4 (fragile: the corrected interval includes 0)
- draw 1 minus draw 4: -0.0114 [-0.0184, -0.0044] (NB [-0.0274, +0.0046]), by seed -0.0113, -0.0034, -0.0194 -> confirmed: MAR's effect on the fill's standing is lower on draw 1 than on draws 2 to 4 (fragile: the corrected interval includes 0)

### Beside: the forest's mean macro-F1 per draw and mechanism (three levels, three seeds, five folds)
- draw 1 marf: missing 0.8394, naive 0.8214, H 0.8117, truth 0.9905, naive+ind 0.8325, H+ind 0.8349, truth+ind 0.9714
- draw 1 marfctl: missing 0.8336, naive 0.8153, H 0.8146, truth 0.9905, naive+ind 0.8264, H+ind 0.8360, truth+ind 0.9722
- draw 2 marf: missing 0.8265, naive 0.8026, H 0.8100, truth 0.9905, naive+ind 0.8212, H+ind 0.8305, truth+ind 0.9713
- draw 2 marfctl: missing 0.8362, naive 0.8025, H 0.8092, truth 0.9905, naive+ind 0.8275, H+ind 0.8363, truth+ind 0.9736
- draw 3 marf: missing 0.8259, naive 0.7960, H 0.7994, truth 0.9905, naive+ind 0.8172, H+ind 0.8268, truth+ind 0.9731
- draw 3 marfctl: missing 0.8336, naive 0.8038, H 0.8066, truth 0.9905, naive+ind 0.8229, H+ind 0.8316, truth+ind 0.9731
- draw 4 marf: missing 0.9101, naive 0.9074, H 0.9023, truth 0.9905, naive+ind 0.9065, H+ind 0.9079, truth+ind 0.9692
- draw 4 marfctl: missing 0.8997, naive 0.8917, H 0.8892, truth 0.9905, naive+ind 0.8954, H+ind 0.8955, truth+ind 0.9728

### Beside: logistic regression fitted on each table's own rows, the primary's contrast, the same rule
- -0.0052 [-0.0122, +0.0019] (NB [-0.0214, +0.0111]), by seed -0.0046, -0.0035, -0.0074 -> not settled

### Beside, no test against the above: E196's read as printed (ticket 85), the headline of each recorded run as its fill (K at 20 and 40nan, KC at 60nan, the same trajectories as these H runs by the gate); never pooled, never differenced
## E196: macro-F1 of a forest fitted on each table's own rows; 24 variants of kr-vs-kp (four gap draws of marf and its control marfctl at 20/40/60nan), seeds 4409/8243/4673; 72 cells, all on the same test folds per seed

### Primary: D of draw 1 minus D of draws 2 to 4, where D = [F1(K) − F1(missing)] under MAR minus the same under the control, each side the mean over its pairs per (seed, fold); 15 replicates; plain 95% t interval with every seed agreeing in sign, margin 0.01 (NB: corrected)
- -0.0097 [-0.0183, -0.0011] (NB [-0.0295, +0.0101]), by seed -0.0137, +0.0024, -0.0178 -> not settled
E196: not settled

### Secondary, no study-level call: each draw's own D by the same rule, and the four draws together (twelve pairs)
- draw 1: -0.0051 [-0.0138, +0.0035] (NB [-0.0250, +0.0148]), by seed -0.0093, +0.0046, -0.0108 -> not settled
- draw 2: +0.0081 [-0.0000, +0.0163] (NB [-0.0106, +0.0268]), by seed +0.0139, -0.0016, +0.0121 -> not settled
- draw 3: +0.0000 [-0.0055, +0.0056] (NB [-0.0126, +0.0127]), by seed -0.0027, +0.0006, +0.0022 -> equivalent within 0.01
- draw 4: +0.0055 [+0.0004, +0.0106] (NB [-0.0063, +0.0172]), by seed +0.0022, +0.0074, +0.0067 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- draws 2 to 4: +0.0045 [+0.0016, +0.0075] (NB [-0.0023, +0.0114]), by seed +0.0045, +0.0022, +0.0070 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- all four draws: +0.0021 [-0.0013, +0.0055] (NB [-0.0057, +0.0099]), by seed +0.0010, +0.0028, +0.0026 -> equivalent within 0.01

### Beside: the contrast of draw 1 against each later draw, the same rule, no study role
- draw 1 minus draw 2: -0.0133 [-0.0265, -0.0000] (NB [-0.0437, +0.0171]), by seed -0.0231, +0.0062, -0.0229 -> not settled
- draw 1 minus draw 3: -0.0052 [-0.0156, +0.0052] (NB [-0.0291, +0.0187]), by seed -0.0066, +0.0040, -0.0129 -> not settled
- draw 1 minus draw 4: -0.0106 [-0.0165, -0.0046] (NB [-0.0243, +0.0031]), by seed -0.0114, -0.0028, -0.0175 -> confirmed: MAR's effect on the fill's standing is lower on draw 1 than on draws 2 to 4 (fragile: the corrected interval includes 0)

### Beside: the forest's mean macro-F1 per draw and mechanism (three levels, three seeds, five folds)
- draw 1 marf: missing 0.8394, naive 0.8214, K 0.8155, truth 0.9905, naive+ind 0.8325, K+ind 0.8376, truth+ind 0.9714
- draw 1 marfctl: missing 0.8336, naive 0.8153, K 0.8149, truth 0.9905, naive+ind 0.8264, K+ind 0.8354, truth+ind 0.9722
- draw 2 marf: missing 0.8265, naive 0.8026, K 0.8097, truth 0.9905, naive+ind 0.8212, K+ind 0.8291, truth+ind 0.9713
- draw 2 marfctl: missing 0.8362, naive 0.8025, K 0.8113, truth 0.9905, naive+ind 0.8275, K+ind 0.8358, truth+ind 0.9736
- draw 3 marf: missing 0.8259, naive 0.7960, K 0.8026, truth 0.9905, naive+ind 0.8172, K+ind 0.8269, truth+ind 0.9731
- draw 3 marfctl: missing 0.8336, naive 0.8038, K 0.8103, truth 0.9905, naive+ind 0.8229, K+ind 0.8301, truth+ind 0.9731
- draw 4 marf: missing 0.9101, naive 0.9074, K 0.9031, truth 0.9905, naive+ind 0.9065, K+ind 0.9075, truth+ind 0.9692
- draw 4 marfctl: missing 0.8997, naive 0.8917, K 0.8872, truth 0.9905, naive+ind 0.8954, K+ind 0.8954, truth+ind 0.9728

### Beside: logistic regression fitted on each table's own rows, the primary's contrast, the same rule
- -0.0031 [-0.0126, +0.0065] (NB [-0.0249, +0.0188]), by seed -0.0034, -0.0034, -0.0023 -> not settled
(end of E196's lines: its fill was K at 20 and 40nan and KC at 60nan; no test against E224's lines)

### Beside, the imputation side: H's induced impute_score minus the bar's best baseline, 15 fold pairs, margin 1% of the bar
- kr-vs-kp_marf_20nan: decoder 0.5712, bar's best 0.5918 (['hgb', 'lgbm']): -0.0206 [-0.0339, -0.0074], by seed -0.0174, -0.0226, -0.0219 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctl_20nan: decoder 0.5641, bar's best 0.5828 (['hgb', 'lgbm']): -0.0187 [-0.0271, -0.0104], by seed -0.0236, -0.0092, -0.0235 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marf_40nan: decoder 0.6636, bar's best 0.6919 (['lgbm']): -0.0283 [-0.0363, -0.0202], by seed -0.0396, -0.0241, -0.0211 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctl_40nan: decoder 0.6624, bar's best 0.6895 (['lgbm']): -0.0271 [-0.0359, -0.0183], by seed -0.0165, -0.0284, -0.0364 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marf_60nan: decoder 0.7525, bar's best 0.7864 (['hgb', 'lgbm']): -0.0340 [-0.0415, -0.0265], by seed -0.0259, -0.0387, -0.0373 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctl_60nan: decoder 0.7537, bar's best 0.7960 (['hgb', 'lgbm']): -0.0423 [-0.0492, -0.0353], by seed -0.0384, -0.0468, -0.0416 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd2_20nan: decoder 0.6142, bar's best 0.6236 (['hgb', 'lgbm']): -0.0094 [-0.0225, +0.0037], by seed -0.0064, -0.0135, -0.0082 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld2_20nan: decoder 0.5797, bar's best 0.5984 (['lgbm']): -0.0187 [-0.0278, -0.0095], by seed -0.0224, -0.0126, -0.0211 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd2_40nan: decoder 0.6823, bar's best 0.7024 (['hgb', 'lgbm']): -0.0201 [-0.0308, -0.0093], by seed -0.0209, -0.0179, -0.0215 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld2_40nan: decoder 0.6709, bar's best 0.7109 (['lgbm']): -0.0399 [-0.0493, -0.0306], by seed -0.0408, -0.0314, -0.0476 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd2_60nan: decoder 0.7912, bar's best 0.8177 (['hgb', 'lgbm']): -0.0265 [-0.0331, -0.0199], by seed -0.0282, -0.0255, -0.0257 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld2_60nan: decoder 0.7649, bar's best 0.7992 (['lgbm']): -0.0342 [-0.0445, -0.0239], by seed -0.0359, -0.0243, -0.0424 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd3_20nan: decoder 0.5854, bar's best 0.6005 (['hgb']): -0.0151 [-0.0278, -0.0024], by seed -0.0137, -0.0084, -0.0231 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld3_20nan: decoder 0.6165, bar's best 0.6228 (['hgb', 'lgbm']): -0.0062 [-0.0199, +0.0074], by seed +0.0026, -0.0105, -0.0109 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd3_40nan: decoder 0.6917, bar's best 0.7169 (['lgbm']): -0.0252 [-0.0378, -0.0125], by seed -0.0335, -0.0199, -0.0221 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld3_40nan: decoder 0.6885, bar's best 0.7179 (['lgbm']): -0.0294 [-0.0392, -0.0196], by seed -0.0275, -0.0279, -0.0328 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd3_60nan: decoder 0.8007, bar's best 0.8205 (['hgb', 'lgbm']): -0.0198 [-0.0276, -0.0120], by seed -0.0192, -0.0238, -0.0163 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld3_60nan: decoder 0.7926, bar's best 0.8217 (['hgb', 'lgbm']): -0.0291 [-0.0378, -0.0204], by seed -0.0333, -0.0262, -0.0277 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd4_20nan: decoder 0.5467, bar's best 0.5724 (['hgb']): -0.0257 [-0.0373, -0.0141], by seed -0.0120, -0.0380, -0.0272 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld4_20nan: decoder 0.5804, bar's best 0.6025 (['hgb', 'lgbm']): -0.0221 [-0.0346, -0.0096], by seed -0.0176, -0.0203, -0.0284 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd4_40nan: decoder 0.6513, bar's best 0.6855 (['hgb', 'lgbm']): -0.0342 [-0.0465, -0.0219], by seed -0.0359, -0.0365, -0.0301 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld4_40nan: decoder 0.6437, bar's best 0.6851 (['lgbm']): -0.0414 [-0.0532, -0.0297], by seed -0.0325, -0.0411, -0.0506 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd4_60nan: decoder 0.7610, bar's best 0.7828 (['lgbm']): -0.0218 [-0.0343, -0.0094], by seed -0.0215, -0.0112, -0.0328 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld4_60nan: decoder 0.7543, bar's best 0.8013 (['lgbm']): -0.0470 [-0.0562, -0.0379], by seed -0.0484, -0.0442, -0.0485 -> better; mean fill's rmse_num_z at most nan in a fold
marf: better 11 / no difference 1 / worse 0 (fold-pair t, seed agreement)
marfctl: better 11 / no difference 1 / worse 0 (fold-pair t, seed agreement)
```

</details>
