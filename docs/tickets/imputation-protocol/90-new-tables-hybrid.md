# Does ADR 0031's deployable hybrid hold on the twelve tables of the draw? (E201, T79; pre-registered 2026-12-01 21:36 GMT-3)

## Why

The imputation default alone was read on the twelve OpenML tables of E197's draw, tables nothing was developed
on, in three studies: E197 ([ticket 86](86-new-tables-confirmation.md)) refuted, E198
([ticket 87](87-new-tables-second-set.md)) supported at its threshold, E200
([ticket 89](89-new-tables-remaining.md)) mixed. ADR 0031's decision 6, the deployable hybrid of the decoder's H
readout with TabPFN v2 (`table_tabpfn`: one numerical weight and one categorical pick a table, chosen on hidden
observed validation cells, no complete table), has only been read on the tables the method was developed on and on
MIMIC-IV: on the 26 MCAR development variants, worse than H on none and worse than TabPFN on at most one, on each
of three seed sets (E174's log entry).
This study reads that rule on the twelve tables.

The user's go, 2026-12-01: "vamos fazer o 1 e 2" to my proposal, then, after I corrected its cost, the answer
"Doze tabelas, duas máquinas (Recomendado)" to my question of about 21:15 GMT-3.

- **Hypothesis:** on the twelve tables, `table_tabpfn` is worse than H on no variant and worse than TabPFN on at
  most two of 48.
- **Expectation, written before the first cell:** "supported" a little more likely than "mixed" (about 55, 35 and
  10 for refuted). Worse than H on 0 to 2 variants and worse than TabPFN on 1 to 4. The small tables
  (`diabetes`, `wdbc`, `climate-model-simulation-crashes`, `tic-tac-toe`) have few validation cells, so that is
  where I expect a wrong pick. Beside: TabPFN ahead of H on most numerical tables; on
  `climate-model-simulation-crashes` nothing ahead of the mean fill, the hybrid included.

**Correction of 2026-12-01 21:44 GMT-3** (to the paragraph above, after the launch, no score read). "On each of three seed sets" claims more than I checked. E174's log entry gives, for the 26 MCAR development variants: at seeds 101/202/303, worse than H on none and worse than TabPFN on one; at 42/7/13, worse than either on none. It names 4545/5656/6767 as an earlier seed set without giving those counts on the 26, and I did not re-derive them. The rule and its limits are E174's as registered and do not depend on this sentence.

## What this study is and is not (disclosures)

- **The primary is not the question I pitched.** I proposed it to the user as "does the recommendation hold where
  the default alone does not". The registered primary is E174's rule: is the hybrid never worse than either of
  its sides. "Supported" would **not** mean the hybrid beats the mean fill on `climate-model-simulation-crashes`
  or the bar on `splice`. The hybrid against the bar is read beside, without a call and without win or loss
  words, and against the untuned bar only: tuned-bar files exist for other seeds and folds.
- **My first proposal got the cost wrong.** I told the user the 144 runs already existed and the study would
  take 4 to 8 hours. They do not serve: the hybrid needs the H arm (`--decode_checkpoint loss
  --decode_calibration none`) with its selection cells written during training, so 144 new runs are trained. I
  told the user before anything ran (12 to 15 hours on both machines, from E174's measured durations), and the go
  above is to the corrected cost.
- **What is already seen on these 48 variants:** the default's scores (K) on other seeds, with the bar, the tuned
  bar and the strong tier the runs log, missForest among them (tickets 86, 87 and 89). H's score sits in those
  runs' fold files (`loss_checkpoint`) and was never printed or read. TabPFN has never run on these tables.
- **Not pooled** with E197, E198 or E200, which stand as read. **No change to ADR 0031's scope follows** from
  this study by itself; that is the user's decision.
- **One table carries four variants** and can decide the call alone, as `splice` did in E200: two variants worse
  than TabPFN are allowed, and one table worse at three levels reads "mixed".
- **medusa1:** the dialog answer is the permission, both cards, for this study only.

## Design and rule (fixed before the first cell)

- **Tables and variants:** the twelve tables of `datasets/new_tables.json`
  (`climate-model-simulation-crashes`, `mfeat-zernike`, `diabetes`, `steel-plates-fault`, `wdbc`,
  `wall-robot-navigation`, `segment`, `texture`, `tic-tac-toe`, `cmc`, `splice`, `churn`), each at 20, 40, 60 and
  80nan, the variants E197, E198 and E200 built (MCAR): 48 variants. `splice` is E200's table, without
  `Instance_name`. Confirmation tables (ADR 0026): nothing is tuned or chosen on them.
- **Seeds:** 7311, 8039, 7969: the first three of
  `numpy.random.default_rng(202612012130).integers(1000, 10000, 12)` that appear in no file of the repository
  outside `datasets/datasets_raw/` and in no parameter or seed tag of the live store (7878, 5049, 6038, 7797 and
  7319 were passed over; by script on this date). No state directory names them.
- **Runs:** arm `H`, `deployable_hybrid.train` unchanged (`--decode_checkpoint loss --decode_calibration none`,
  otherwise the imputation defaults; five folds; MLflow tag `experiment = new-tables-hybrid-2026-12-01`): 144
  runs. The 48 variants resolve to one configuration from defaults (hash `960d39b627d0`, printout below).
- **Offline, per unit (variant, seed):** `hybrid_selection_rules.cells` (TabPFN v2 refit on each training fold;
  H's ledger asserted equal to the run's score) then `missforest_hybrid.add_missforest` (missForest refit,
  asserted equal to the run's logged score), unchanged.
- **Readout:** induced `impute_score` on the test folds' induced cells, lower is better; each pair's difference
  over 15 fold pairs by `report_common.verdict` with a margin of 1% of the opponent's mean, as E174.
- **Primary (E174's rule, its limits scaled to 48 variants):** `table_tabpfn` minus H and `table_tabpfn` minus
  TabPFN per variant. E174 on 26 variants: supported with none worse than H and at most 1 worse than TabPFN;
  refuted with 2 or more worse than H or 3 or more worse than TabPFN. Scaled by 48/26 and rounded to the nearest
  count, as E200 scaled E44's: 1 → 1.85 → 2; 2 → 3.69 → 4; 3 → 5.54 → 6. "None worse than H" is not scaled.
  - **supported:** worse than H on none and worse than TabPFN on at most 2;
  - **refuted:** worse than H on 4 or more, or worse than TabPFN on 6 or more;
  - **mixed:** otherwise.
- **What each call would mean, written now:**
  - **supported:** decision 6's hybrid is, on tables nothing was developed on, not worse than the better of its
    two sides by this rule. It says nothing about the bar.
  - **refuted:** the rule that held on the development tables does not hold on new ones; decision 6's claim
    would be scoped to the tables it was read on.
  - **mixed:** no call; the per-table counts are the result.
- **Secondary, no call:** `table_missforest` minus H; `crossfit` minus `table_tabpfn`; H minus TabPFN (which side
  leads where).
- **Beside, no call, no win or loss words:** H, TabPFN and `table_tabpfn` each minus the untuned bar's best
  baseline as the same runs score it (best by run, as in tickets 86 to 89). Counts are printed for all 48, per
  earlier study's tables (E197's, E198's, E200's), per table and for the 80nan subset.
- **What it cannot say:** twelve tables; MCAR only; one seed set; the untuned bar only; the hybrid is an offline,
  opt-in output and TabPFN's fills depend on its version (v2, pinned). K's standing on these tables is not
  re-read: these runs are H.
- **A crashed unit** is fixed and rerun from the start, and noted here. The runner moves what a dead run left
  aside before a rerun (in E174 a second run directory made the offline step refuse the unit, and runs that died
  on their last store call were skipped as done: the runner now skips only a run that reached its summary).
- **A table the offline step cannot run** (a crash, not a score) is dropped with a dated note, and the limits
  are recomputed by the same arithmetic on the variants left (44 variants: 2, 3 and 5).
- **What follows:** no default change and no ADR either way without the user. A thesis sentence is the user's.
- **Read once,** with the 144 units done (one finished run, TabPFN and missForest cells each), by
  `uv run --python 3.11 python -B scripts/experiments/new_tables_hybrid.py --tally` on gorgona8, which refuses a
  partial set. Before it, with no score printed: medusa1's units copied into gorgona8's state directory and
  compared by hash; the shape of every unit's files; non-finite counts; the tally's code on fabricated values
  (`--selftest`).
- **No-score hazard:** an H cell's log carries its score on the `CELL_DONE` line, and a failed assert of the
  offline step prints one. These logs are counted with `grep -c`, never printed.

## Machines (fixed before the first cell)

- **The unit is one (variant, seed):** its run and both refits stay on one machine (ADR 0035: pairs on one
  machine). State directory `/scratch/diogoneiss/trident-2026-12-01-new-tables-hybrid` on both machines.
- **gorgona8** (the store's leader): seed 7311, six training queues, two offline lanes.
- **medusa1** (follower; its runs log through the leader): seed 8039 on GPU 0 and seed 7969 on GPU 1, six
  training queues and three offline lanes a card. An offline unit starts 15 minutes after its run is logged done,
  because the follower's store copy lags the leader by up to 10.
- **Before medusa1's first cell:** its checkout is pulled to this commit; the variants of E197's three tables,
  absent there, are copied from gorgona8 and all twelve tables' variant files compared by sha256; `--check` must
  print the same configuration hash.
- **Fallback, registered once, on scheduling grounds only and with a dated note each time:**
  - a unit not started on one card or machine may move to another;
  - if medusa1's GPU 0 drops (it did in November), its seed's unstarted and unfinished units move to GPU 1 or to
    gorgona8 and rerun from the start;
  - if medusa1 becomes unreachable, its unfinished units rerun from the start on gorgona8; its finished units
    are used once it answers and they are copied by hash;
  - the number of queues or lanes on a card may change by STOP and relaunch, to fit memory.
  - No score is read to decide any of this.
- **Cost:** 12 to 15 hours is an estimate from E174's durations, not a promise; TabPFN on `texture` and `splice`
  is unmeasured.

## Before the first cell (by script)

- `new_tables_hybrid.py --selftest`: passed (the limits' arithmetic for 26, 44 and 48 variants, the three
  readings, the summary on fabricated folds). mypy on the new script: no issues.
- A synthetic check that `fit_tabpfn_imputers` fills a zero-variance numerical column (as `segment` has) with its
  constant and finite values: passed.
- No categorical column of the four tables that have any holds more than 10 levels (TabPFN v2's class limit):
  `tic-tac-toe` 3, `cmc` 4, `splice` 6, `churn` 10.
- `new_tables_hybrid.py --check`: the 48 variants print `960d39b627d0 defaults`, and the configuration:

```
{"BATCH": 256, "DECODER_HEADS": "batched", "DECODE_CALIBRATION": "none", "DECODE_CHECKPOINT": "loss", "DECODE_ENCODER_LR_SCALE": 1.0, "DECODE_FREEZE_EPOCHS": 0, "DECODE_GAP_TOKEN": "mask", "DECODE_MASK_WEIGHTING": "uniform", "DECODE_METRIC": "impute_score", "DECODE_PATIENCE": 0, "DECODE_SW_WEIGHT": 0.0, "DIM": 128, "DIM_FEED": 32, "DROPOUT": 0.2, "EMBEDDING_LOOKUP": "per_column", "ENCODER_FINAL_NORM": "none", "EPOCHS_DECODE": 450, "EPOCHS_PRE": 300, "EVAL_MASK_RATE": 0.2, "HEADS": 16, "HIDDEN_DIM": 16, "LAMBDA_NUM": 1.0, "LAYERS": 2, "LR_DECODE": 0.001, "LR_PRE": 0.00034, "LR_SCHEDULER": "cosine", "MIN_STEPS_PER_EPOCH": 0, "PRETRAIN_GAP_TOKEN": "null", "PRETRAIN_OBJECTIVE": "embedding_normalized", "PROB_MASCARA": 0.5, "TRAIN_ROWS": 0, "WEIGHT_DECAY_DECODE": 0.0019, "WEIGHT_DECAY_PRE": 0.005}
```

- The offline lane, as launched (kept in each state directory, never edited while running):

```bash
#!/usr/bin/env bash
# E201 offline cells (ticket imputation-protocol/90): lane L of N over the units of QUEUE_SEEDS (TabPFN refit, then missForest).
# A unit starts 15 minutes after its run is logged done (a follower's store copy lags the leader by up to 10) and only if that
# is the last line about its training. Written before it runs; never edited while running. Stop between units: touch $S/STOP_CELLS.
L=$1; N=$2
S=/scratch/diogoneiss/trident-2026-12-01-new-tables-hybrid; P=$S/progress.log; R=scripts/experiments/new_tables_hybrid.py
export TZ=America/Sao_Paulo OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd /scratch/diogoneiss/TRIDENT || exit 1
mkdir -p $S/logs
mapfile -t all < <(uv run --python 3.11 python -B $R --units)
[ ${#all[@]} -gt 0 ] || { echo "$(date "+%F %T %z") cells lane $L of $N ($QUEUE_SEEDS): no units, lane not started" >> $P; exit 1; }
items=(); k=0
for u in "${all[@]}"; do [ $((k % N)) -eq "$L" ] && items+=("$u"); k=$((k+1)); done
echo "$(date "+%F %T %z") cells lane $L of $N ($QUEUE_SEEDS): ${#items[@]} units" >> $P
while [ ${#items[@]} -gt 0 ]; do
  rest=()
  for item in "${items[@]}"; do read -r v s <<< "$item"
    [ -f $S/STOP_CELLS ] && continue
    [ -f $S/cells-mf/${v}_s$s/selection_fold_5.csv ] && continue
    line=$(grep -E "cell (done|FAILED|start) H_${v}_s$s$" $P 2>/dev/null | tail -1)
    if [[ "$line" == *"cell done"* ]] && [ $(( $(date +%s) - $(date -d "$(echo "$line" | cut -d' ' -f1-3)" +%s) )) -ge 900 ]; then
      echo "$(date "+%F %T %z") cells start $v s$s" >> $P
      uv run --python 3.11 --extra tabpfn python -B $R cells "$v" "$s" >> $S/logs/cells_${v}_s$s.log 2>&1 \
        && echo "$(date "+%F %T %z") cells done $v s$s" >> $P || echo "$(date "+%F %T %z") cells FAILED $v s$s" >> $P
    else rest+=("$item"); fi
  done
  items=("${rest[@]}"); [ ${#items[@]} -gt 0 ] && sleep 120
done
echo "$(date "+%F %T %z") cells lane $L of $N ($QUEUE_SEEDS) complete" >> $P
```

## Note (2026-12-01 21:40 GMT-3): launch

- **Before medusa1's first cell:** its checkout pulled to ae45201; the variants of
  `climate-model-simulation-crashes`, `wall-robot-navigation` and `tic-tac-toe` copied from gorgona8; the 60
  variant files of the twelve tables compared by sha256, identical; `--check` there printed `960d39b627d0 defaults`
  for the 48 variants; `--selftest` passed there; the lane script's hash equal on both machines.
- **Launched at 21:39 GMT-3** by `launch.sh` (below) in each state directory: gorgona8 `0 7311 6 2` (six training
  queues, two offline lanes); medusa1 GPU 0 `8039 6 3` and GPU 1 `7969 6 3`, from a login shell. The first cell of
  each (`texture_20nan`) started at 21:39.
- `scripts/leadership.py status` hung on gorgona8 for two minutes just before and was stopped; the store's server
  answered its health check (HTTP 200) and `sync/role.json` reads leader. Not investigated further.
- No score has been read.

```bash
#!/usr/bin/env bash
# E201 launcher (ticket imputation-protocol/90): launch.sh <CUDA_VISIBLE_DEVICES> <seed> <queues> <lanes>. On medusa1 from a
# login shell (MLFLOW_TRACKING_URI). Training queues start 20 s apart; the offline lanes wait for finished runs by themselves.
G=$1; SEED=$2; Q=$3; L=$4
S=/scratch/diogoneiss/trident-2026-12-01-new-tables-hybrid
cd /scratch/diogoneiss/TRIDENT || exit 1
export CUDA_VISIBLE_DEVICES=$G QUEUE_SEEDS=$SEED QUEUE_STATE=$S QUEUE_RUNNER=scripts/experiments/new_tables_hybrid.py
for n in $(seq 1 "$Q"); do setsid nohup bash scripts/experiments/c15_queue.sh "$n" "$Q" > /dev/null 2>&1 < /dev/null & sleep 20; done
for l in $(seq 0 $((L - 1))); do setsid nohup bash $S/cells_lane.sh "$l" "$L" > "$S/cells_${SEED}_$l.out" 2>&1 < /dev/null & done
```

## Note (2026-12-01 23:37 GMT-3): seed 7311's unstarted units rebalanced, twelve moved to medusa1

- **Why:** the user asked at about 23:30 whether the work could be divided better. gorgona8 runs a cell at about
  half medusa1's pace (H on `texture`: 69 minutes against 35), and at 23:31 it had 6 of its 48 runs finished and no
  offline unit, while medusa1 had 18 of 48 runs on each card and 6 and 7 offline units. This is the first item of
  the fallback registered under Machines (a unit not started may move, on scheduling grounds, with a dated note).
  No score was read to decide it; none has been read at all.
- **What stays where.** `STOP` was placed in gorgona8's state directory at 23:31:49. Twelve units of seed 7311 had
  started there by then and stay on gorgona8: `texture`, `splice` and `wall-robot-navigation` at the four levels
  (6 runs finished, 6 running; the six old queues finish the cell they are on and exit). Of the 36 units never
  started:
  - **12 moved to medusa1:** `churn`, `mfeat-zernike` and `steel-plates-fault` at the four levels (71% of the 36
    by rows × features). GPU 0 has their 20nan and 60nan units, GPU 1 their 40nan and 80nan units; two training
    queues and two offline lanes a card, started at 23:36:02 by `list_launch.sh <card> list_m1_card<card>.txt 2 2`
    from a login shell.
  - **24 stay on gorgona8:** `segment`, `wdbc`, `cmc`, `climate-model-simulation-crashes`, `tic-tac-toe` and
    `diabetes` at the four levels. They start from `list_g8.txt` by the same list-based queue once the six old
    queues have exited and `STOP` is removed: the old queues hold the whole list in memory, so `STOP` stays until
    none of them is alive. Its two offline lanes already cover these units.
- **What it changes and what it does not.** Each unit is still whole on one machine (its run of H and both
  refits), so every pair of the rule is within one machine. Seed 7311 is now on two machines, split by table; the
  Outcome will give the machine of each unit. The split is mine, by rows × features and by which units had not
  started. Queues and lanes on medusa1 for its own seeds are untouched.
- **How:** three scripts in the state directory, below. They are `c15_queue.sh`'s loop and `cells_lane.sh` with
  the units read from a file instead of `--todo` and `--units`: same runner, same progress lines, same stop files.
- **Checked after the launch, by counts only:** the four queues logged 3 units each and the four lanes 3 units
  each (12); no FAILED line; no unit of the three lists is in gorgona8's started set (48 distinct units over the
  three lists and that set).

`list_queue.sh`:

```bash
#!/usr/bin/env bash
# E201, the units rebalanced between gorgona8 and medusa1 (ticket imputation-protocol/90, note of 2026-12-01 about the move): training queue K
# of N over the units listed in FILE ("variant seed" a line). It is c15_queue.sh's loop with the list read from a file instead of
# --todo: same runner, same progress lines, same STOP file. A unit that already has a finished run is skipped.
FILE=$1; K=$2; N=$3
S=/scratch/diogoneiss/trident-2026-12-01-new-tables-hybrid; P=$S/progress.log; Q="list-g${CUDA_VISIBLE_DEVICES}-$K"
export TZ=America/Sao_Paulo OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd /scratch/diogoneiss/TRIDENT || exit 1
mkdir -p $S/logs
mapfile -t items < <(awk -v k="$K" -v n="$N" 'NF == 2 && (NR - 1) % n == k' "$FILE")
echo "$(date '+%F %T %z') queue $Q: ${#items[@]} units from $(basename "$FILE")" >> $P
for item in "${items[@]}"; do read -r v s <<< "$item"
  [ -f "$S/STOP" ] && { echo "$(date '+%F %T %z') queue $Q: STOP file" >> $P; exit 0; }
  compgen -G "$S/results/${v}_s$s/$v/*/metrics/cv_summary.json" > /dev/null && continue
  c=H_${v}_s$s
  echo "$(date '+%F %T %z') queue $Q: cell start $c" >> $P
  if uv run --python 3.11 python -B scripts/experiments/new_tables_hybrid.py train H "$v" "$s" < /dev/null > $S/logs/$c.log 2>&1 && grep -q CELL_DONE $S/logs/$c.log; then
    echo "$(date '+%F %T %z') queue $Q: cell done $c" >> $P
  else
    echo "$(date '+%F %T %z') queue $Q: cell FAILED $c" >> $P
  fi
done
echo "$(date '+%F %T %z') queue $Q: queue complete" >> $P
```

`list_lane.sh`:

```bash
#!/usr/bin/env bash
# E201, the units rebalanced between gorgona8 and medusa1 (ticket imputation-protocol/90): offline lane L of N over the units listed in FILE.
# It is cells_lane.sh with the units read from a file instead of --units; same waiting rule, same lines, same STOP_CELLS file.
FILE=$1; L=$2; N=$3
S=/scratch/diogoneiss/trident-2026-12-01-new-tables-hybrid; P=$S/progress.log; R=scripts/experiments/new_tables_hybrid.py
W="list-g${CUDA_VISIBLE_DEVICES} lane $L of $N ($(basename "$FILE"))"
export TZ=America/Sao_Paulo OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd /scratch/diogoneiss/TRIDENT || exit 1
mkdir -p $S/logs
mapfile -t items < <(awk -v k="$L" -v n="$N" 'NF == 2 && (NR - 1) % n == k' "$FILE")
[ ${#items[@]} -gt 0 ] || { echo "$(date "+%F %T %z") cells $W: no units, lane not started" >> $P; exit 1; }
echo "$(date "+%F %T %z") cells $W: ${#items[@]} units" >> $P
while [ ${#items[@]} -gt 0 ]; do
  rest=()
  for item in "${items[@]}"; do read -r v s <<< "$item"
    [ -f $S/STOP_CELLS ] && continue
    [ -f $S/cells-mf/${v}_s$s/selection_fold_5.csv ] && continue
    line=$(grep -E "cell (done|FAILED|start) H_${v}_s$s$" $P 2>/dev/null | tail -1)
    if [[ "$line" == *"cell done"* ]] && [ $(( $(date +%s) - $(date -d "$(echo "$line" | cut -d' ' -f1-3)" +%s) )) -ge 900 ]; then
      echo "$(date "+%F %T %z") cells start $v s$s" >> $P
      uv run --python 3.11 --extra tabpfn python -B $R cells "$v" "$s" >> $S/logs/cells_${v}_s$s.log 2>&1 \
        && echo "$(date "+%F %T %z") cells done $v s$s" >> $P || echo "$(date "+%F %T %z") cells FAILED $v s$s" >> $P
    else rest+=("$item"); fi
  done
  items=("${rest[@]}"); [ ${#items[@]} -gt 0 ] && sleep 120
done
echo "$(date "+%F %T %z") cells $W complete" >> $P
```

`list_launch.sh`:

```bash
#!/usr/bin/env bash
# E201, the rebalanced units: list_launch.sh <CUDA_VISIBLE_DEVICES> <list file> <queues> <lanes> (on medusa1 from a login shell).
G=$1; FILE=$2; Q=$3; L=$4
S=/scratch/diogoneiss/trident-2026-12-01-new-tables-hybrid
cd /scratch/diogoneiss/TRIDENT || exit 1
export CUDA_VISIBLE_DEVICES=$G QUEUE_SEEDS=7311 QUEUE_STATE=$S QUEUE_RUNNER=scripts/experiments/new_tables_hybrid.py
for k in $(seq 0 $((Q - 1))); do setsid nohup bash $S/list_queue.sh "$FILE" "$k" "$Q" > /dev/null 2>&1 < /dev/null & sleep 20; done
for l in $(seq 0 $((L - 1))); do setsid nohup bash $S/list_lane.sh "$FILE" "$l" "$L" > "$S/cells_list_g${G}_$l.out" 2>&1 < /dev/null & done
```

## Note (2026-12-01 23:55 GMT-3): sixteen more of seed 7311's unstarted units moved to medusa1

- **Why:** twenty minutes after the note above, the counts showed gorgona8's offline step as its bottleneck, which
  that note's split had not weighed. Its first two offline units (`texture` at 20 and 40nan, started 23:03 and
  23:05) were still running at 23:53, after 50 minutes beside six trainings; the same units took 23 minutes on
  medusa1, where an offline unit of `wall-robot-navigation` or `churn` takes 4 to 10 minutes. gorgona8 still
  owes the offline step of its twelve largest units. Same fallback item, scheduling only; no score read.
- **What moved:** of the 24 units the note above left on gorgona8, none of which had started (`STOP` was still in
  place and the six old queues were still on their cell), sixteen moved to medusa1: `segment`, `wdbc`, `cmc` and
  `climate-model-simulation-crashes` at the four levels. GPU 0 has their 20nan and 60nan units, GPU 1 their 40nan
  and 80nan units; two training queues and one offline lane a card, started at 23:54:37 by
  `list_launch.sh <card> list_m1b_card<card>.txt 2 1`.
- **Seed 7311 now:** gorgona8 has 20 units (`texture`, `splice`, `wall-robot-navigation`, started before any move,
  and `tic-tac-toe` and `diabetes`, to start from `list_g8_kept.txt` once the old queues exit; `list_g8.txt` of
  the note above is not used). medusa1 has 28 units, 14 a card. Each unit is still whole on one machine.
- **Two things a reader of the files should know.** The new queues log under the same labels as the first move's
  (`list-g0-0` and so on); their "units from" line names the list. The new lane's own output file has the name of
  the first move's lane 0 on that card (`cells_list_g<card>_0.out`) and truncated it; that file holds only the
  lane's own messages, each unit's output is in `logs/cells_<variant>_s<seed>.log`.
- **Checked after the launch, by counts only:** four queues logged 4 units each and two lanes 8 units each (16);
  no FAILED line; the 48 units of seed 7311 are 48 distinct lines over the lists in use and gorgona8's started set.

## Note (2026-12-02 00:24 GMT-3): gorgona8's eight kept units started

- gorgona8's six old queues logged their last cell done between 00:14 and 00:22 and each exited on `STOP` (six
  "STOP file" lines, no `c15_queue.sh` process left, 12 cells done, no FAILED line). `STOP` was removed after that
  and `tic-tac-toe` and `diabetes` at the four levels started at 00:23 by `list_launch.sh 0 list_g8_kept.txt 4 0`:
  four training queues, no new lane, since gorgona8's two lanes from the launch already hold these units.
- Those two lanes also hold the 28 units now on medusa1 and will wait on them; they are stopped with `STOP_CELLS`
  once gorgona8's 20 units have their offline cells, before medusa1's directories are copied over.
- gorgona8's first offline unit (`texture_40nan`) finished at 00:08 after 62 minutes. The tally's path on real
  files (both sides per fold, H equal to the run's headline, the bar's best) was run without printing a score on
  the units finished so far, 2 on medusa1 at 22:55 and 1 on gorgona8 at 00:09: it passed on both machines.
- No score has been read.

## Note (2026-12-02 04:55 GMT-3): one training failed on the store's server and was rerun from the start

- **State at 04:53:** 143 of the 144 units had their run and their offline cells; the last of them finished at
  02:30 (medusa1) and 02:15 (gorgona8). One training had failed and nothing was running. I saw it only at 04:53:
  the session's hourly checks of 01:53 to 03:53 did not run, so the failure sat for almost four hours.
- **The failure:** `cmc_60nan`, seed 7311, on medusa1's GPU 0 (one of the units moved at 23:54), logged
  `cell FAILED` at 01:02:03, three minutes after its start. Its log ends in
  `mlflow.exceptions.RestException: BAD_REQUEST: QueuePool limit of size 5 overflow 10 reached, connection timed
  out, timeout 30.00`: the store's server on gorgona8 ran out of database connections while some forty trainings
  logged through it at once. It is a failure of the logging service, not of the model, and no score is involved.
  In the store the run is `FAILED`; the readers take only `FINISHED` runs (143 of them, counted by script).
- **The same error, without a failure, in two finished runs:** the logs of `cmc_60nan` seed 7969 (medusa1) and
  `diabetes_60nan` seed 7311 (gorgona8) each carry one line "Run ... was not mirrored (scripts/mirror_runs.py
  repairs it)" with that error. Both runs finished and both have their offline cells. What is missing is their
  mirror copy in the store (ADR 0006), which no reader of this study uses (it reads the runs' files). Repairing
  the mirrors is owed and is not part of this study's numbers.
- **The rerun:** started at 04:54:22 on medusa1's GPU 0, alone, by `list_launch.sh 0 list_m1c_card0.txt 1 0` (a
  list of that one unit). The runner moved what the dead run left (its results directory and three selection
  files) to `aside/` before training, as registered. The lane that held the unit is still alive and picks it up
  15 minutes after its "cell done".
- **Also:** `STOP_CELLS` placed on gorgona8 at 04:54 to end its two lanes, whose 20 units are done and which were
  waiting on the 28 units that are on medusa1.
- No score has been read.

## Outcome

Not read yet.
