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

**Correction of 2026-12-02 05:39 GMT-3** (to the note above; nothing of the study changes). The dead run of `cmc_60nan` seed 7311
left its results directory and five selection files, not three: my listing of `aside/` was cut at eight lines.

## Outcome (read once 2026-12-02 05:37 GMT-3; written 2026-12-02 05:39 GMT-3)

**Mixed: `table_tabpfn` is worse than H on none of the 48 variants and worse than TabPFN on 3**
(`tic-tac-toe_20nan`, `cmc_80nan`, `splice_20nan`). That is one more than the 2 "supported" allows and under the 6
"refuted" needs.

| pair, 48 variants | better | equivalent | none | worse |
|---|---|---|---|---|
| `table_tabpfn` − H | 42 | 2 | 4 | 0 |
| `table_tabpfn` − TabPFN | 15 | 14 | 16 | 3 |

**What it means, as written before the first cell:** no call; the per-table counts are the result. Decision 6 of
ADR 0031 is neither confirmed nor scoped down by this study, and nothing about the bar follows from it. No default
change and no ADR; a thesis sentence is the user's.

**The expectation, against the result:** I gave "supported" about 55%, "mixed" 35% and "refuted" 10%; the call is
the second most likely one. Worse than H on 0 (0 to 2 expected) and worse than TabPFN on 3 (1 to 4 expected): both
inside. Where I was wrong is the place: I expected the wrong picks on the small tables (`diabetes`, `wdbc`,
`climate-model-simulation-crashes`, `tic-tac-toe`), and only one of the three is there (`tic-tac-toe_20nan`); the
other two are on `cmc` (1,473 rows) and `splice` (3,190 rows), which I had not named. Beside, as expected: TabPFN
is ahead of H on most variants (H − TabPFN reads worse on 37 of 48), and on `climate-model-simulation-crashes`
H, TabPFN and the hybrid all read above the mean fill at the four levels.

### The three variants behind the call

Differences are induced `impute_score`, the first minus the second, lower is better; "by seed" is in the order
7311, 8039, 7969.

| variant | H | TabPFN | hybrid | hybrid − TabPFN | by seed |
|---|---|---|---|---|---|
| `tic-tac-toe_20nan` | 0.7277 | 0.7026 | 0.7145 | +0.0119 [+0.0017, +0.0221] | +0.0085, +0.0183, +0.0088 |
| `cmc_80nan` | 1.0318 | 0.9907 | 0.9996 | +0.0089 [+0.0003, +0.0175] | +0.0046, +0.0052, +0.0169 |
| `splice_20nan` | 0.8862 | 0.8647 | 0.8721 | +0.0074 [+0.0016, +0.0133] | +0.0135, +0.0051, +0.0037 |

- On each, TabPFN is the better side, the hybrid lands between the two sides, and the three seeds agree in sign.
  Against H the hybrid is better on `cmc_80nan` and `splice_20nan` and reads "none" on `tic-tac-toe_20nan`
  (−0.0132, the interval reaching +0.0004).
- **Seen after the read, no call:** the three are on the three tables of the draw whose features are all or
  mostly categorical (`tic-tac-toe` 9 of 9, `cmc` 7 of 9, `splice` 60 of 60). By the draw's strata: 0 of 20
  variants on the small numerical tables, 0 of 12 on the medium numerical tables, 3 of 16 on the tables with
  categorical features. This split was not registered and is one seed set; it is a description, not a finding.
- On `splice_20nan` missForest is ahead of both sides (0.8419 against TabPFN's 0.8647); the cross-fit pick took
  it on 15 of 15 folds and reads better than `table_tabpfn` there (−0.0303). Secondary, no call.

### Per table (counts of the four levels; better / equivalent / none / worse)

| table | `table_tabpfn` − H | `table_tabpfn` − TabPFN |
|---|---|---|
| `climate-model-simulation-crashes` | 3 / 1 / 0 / 0 | 1 / 3 / 0 / 0 |
| `mfeat-zernike` | 4 / 0 / 0 / 0 | 3 / 0 / 1 / 0 |
| `diabetes` | 4 / 0 / 0 / 0 | 0 / 2 / 2 / 0 |
| `steel-plates-fault` | 4 / 0 / 0 / 0 | 2 / 0 / 2 / 0 |
| `wdbc` | 4 / 0 / 0 / 0 | 1 / 1 / 2 / 0 |
| `wall-robot-navigation` | 4 / 0 / 0 / 0 | 3 / 1 / 0 / 0 |
| `segment` | 3 / 0 / 1 / 0 | 0 / 1 / 3 / 0 |
| `texture` | 3 / 1 / 0 / 0 | 4 / 0 / 0 / 0 |
| `tic-tac-toe` | 2 / 0 / 2 / 0 | 0 / 0 / 3 / 1 |
| `cmc` | 3 / 0 / 1 / 0 | 0 / 0 / 3 / 1 |
| `splice` | 4 / 0 / 0 / 0 | 0 / 3 / 0 / 1 |
| `churn` | 4 / 0 / 0 / 0 | 1 / 3 / 0 / 0 |
| 80nan, the twelve tables | 12 / 0 / 0 / 0 | 5 / 5 / 1 / 1 |

- By the earlier study that first ran each table (a listing, never pooled with those studies' reads): worse than
  TabPFN on 1 of 12 variants of E197's tables, 1 of 12 of E198's and 1 of 24 of E200's; worse than H on none.
- `texture` is the one table where H is the better side (H − TabPFN better at 40, 60 and 80nan, "none" at 20nan);
  the hybrid is better than TabPFN at its four levels and never worse than H there.

Every variant, parsed by script from the printout below (the last three columns are the difference and the
verdict):

| variant | set | H | TabPFN | hybrid | bar | hybrid − H | hybrid − TabPFN | H − TabPFN |
|---|---|---|---|---|---|---|---|---|
| `climate-model-simulation-crashes_20nan` | E197 | 1.0050 | 1.0065 | 1.0028 | 1.0000 | -0.0022 equivalent | -0.0037 better | -0.0015 equivalent |
| `climate-model-simulation-crashes_40nan` | E197 | 1.0105 | 1.0045 | 1.0037 | 1.0000 | -0.0069 better | -0.0008 equivalent | +0.0061 worse |
| `climate-model-simulation-crashes_60nan` | E197 | 1.0369 | 1.0069 | 1.0068 | 1.0000 | -0.0301 better | -0.0001 equivalent | +0.0300 worse |
| `climate-model-simulation-crashes_80nan` | E197 | 1.0297 | 1.0073 | 1.0091 | 1.0000 | -0.0206 better | +0.0018 equivalent | +0.0224 worse |
| `mfeat-zernike_20nan` | E198 | 0.2875 | 0.2556 | 0.2600 | 0.3283 | -0.0275 better | +0.0045 none | +0.0320 worse |
| `mfeat-zernike_40nan` | E198 | 0.3850 | 0.3820 | 0.3675 | 0.4622 | -0.0175 better | -0.0145 better | +0.0030 none |
| `mfeat-zernike_60nan` | E198 | 0.5411 | 0.5438 | 0.5195 | 0.6251 | -0.0216 better | -0.0243 better | -0.0027 none |
| `mfeat-zernike_80nan` | E198 | 0.7983 | 0.7481 | 0.7370 | 0.8650 | -0.0613 better | -0.0111 better | +0.0502 worse |
| `diabetes_20nan` | E200 | 0.8819 | 0.8636 | 0.8682 | 0.9265 | -0.0137 better | +0.0046 none | +0.0183 worse |
| `diabetes_40nan` | E200 | 0.9330 | 0.9109 | 0.9112 | 0.9954 | -0.0218 better | +0.0003 equivalent | +0.0221 worse |
| `diabetes_60nan` | E200 | 0.9940 | 0.9485 | 0.9535 | 0.9973 | -0.0405 better | +0.0050 none | +0.0455 worse |
| `diabetes_80nan` | E200 | 1.0193 | 0.9905 | 0.9940 | 1.0000 | -0.0254 better | +0.0035 equivalent | +0.0288 worse |
| `steel-plates-fault_20nan` | E200 | 0.4500 | 0.4165 | 0.4231 | 0.4698 | -0.0269 better | +0.0066 none | +0.0335 worse |
| `steel-plates-fault_40nan` | E200 | 0.5522 | 0.5442 | 0.5383 | 0.5913 | -0.0138 better | -0.0058 none | +0.0080 none |
| `steel-plates-fault_60nan` | E200 | 0.6766 | 0.6429 | 0.6381 | 0.7119 | -0.0385 better | -0.0048 better | +0.0336 worse |
| `steel-plates-fault_80nan` | E200 | 0.8716 | 0.7862 | 0.7820 | 0.8893 | -0.0897 better | -0.0043 better | +0.0854 worse |
| `wdbc_20nan` | E200 | 0.4637 | 0.4321 | 0.4291 | 0.5145 | -0.0346 better | -0.0030 none | +0.0315 worse |
| `wdbc_40nan` | E200 | 0.5365 | 0.4764 | 0.4784 | 0.6072 | -0.0581 better | +0.0020 none | +0.0601 worse |
| `wdbc_60nan` | E200 | 0.6506 | 0.5936 | 0.5935 | 0.7422 | -0.0572 better | -0.0001 equivalent | +0.0570 worse |
| `wdbc_80nan` | E200 | 0.8584 | 0.7982 | 0.7853 | 0.8929 | -0.0731 better | -0.0129 better | +0.0602 worse |
| `wall-robot-navigation_20nan` | E197 | 0.6164 | 0.5745 | 0.5745 | 0.6095 | -0.0419 better | -0.0000 equivalent | +0.0418 worse |
| `wall-robot-navigation_40nan` | E197 | 0.6685 | 0.6239 | 0.6215 | 0.6629 | -0.0469 better | -0.0024 better | +0.0446 worse |
| `wall-robot-navigation_60nan` | E197 | 0.7719 | 0.7104 | 0.7077 | 0.7792 | -0.0642 better | -0.0027 better | +0.0615 worse |
| `wall-robot-navigation_80nan` | E197 | 0.9238 | 0.8730 | 0.8716 | 0.9281 | -0.0522 better | -0.0014 better | +0.0508 worse |
| `segment_20nan` | E198 | 0.5476 | 0.5583 | 0.5421 | 0.5588 | -0.0055 none | -0.0161 none | -0.0106 none |
| `segment_40nan` | E198 | 0.5452 | 0.5228 | 0.5181 | 0.5892 | -0.0271 better | -0.0048 none | +0.0224 worse |
| `segment_60nan` | E198 | 0.6839 | 0.6459 | 0.6490 | 0.7112 | -0.0349 better | +0.0031 none | +0.0380 worse |
| `segment_80nan` | E198 | 0.8511 | 0.8085 | 0.8089 | 0.8773 | -0.0422 better | +0.0004 equivalent | +0.0426 worse |
| `texture_20nan` | E200 | 0.1089 | 0.1115 | 0.1027 | 0.1367 | -0.0062 better | -0.0088 better | -0.0026 none |
| `texture_40nan` | E200 | 0.1290 | 0.1477 | 0.1269 | 0.1817 | -0.0021 better | -0.0208 better | -0.0187 better |
| `texture_60nan` | E200 | 0.1710 | 0.2016 | 0.1704 | 0.2687 | -0.0006 equivalent | -0.0312 better | -0.0306 better |
| `texture_80nan` | E200 | 0.3048 | 0.3411 | 0.2990 | 0.4571 | -0.0058 better | -0.0421 better | -0.0363 better |
| `tic-tac-toe_20nan` | E197 | 0.7277 | 0.7026 | 0.7145 | 0.8413 | -0.0132 none | +0.0119 worse | +0.0251 worse |
| `tic-tac-toe_40nan` | E197 | 0.8821 | 0.8656 | 0.8678 | 0.9470 | -0.0143 none | +0.0022 none | +0.0165 none |
| `tic-tac-toe_60nan` | E197 | 0.9888 | 0.9447 | 0.9521 | 1.0000 | -0.0367 better | +0.0074 none | +0.0441 worse |
| `tic-tac-toe_80nan` | E197 | 1.0409 | 0.9955 | 1.0048 | 1.0000 | -0.0361 better | +0.0093 none | +0.0455 worse |
| `cmc_20nan` | E198 | 0.8916 | 0.8924 | 0.8895 | 0.9612 | -0.0021 none | -0.0029 none | -0.0007 none |
| `cmc_40nan` | E198 | 0.9278 | 0.8992 | 0.9050 | 1.0000 | -0.0228 better | +0.0058 none | +0.0286 worse |
| `cmc_60nan` | E198 | 0.9835 | 0.9409 | 0.9452 | 1.0000 | -0.0383 better | +0.0043 none | +0.0426 worse |
| `cmc_80nan` | E198 | 1.0318 | 0.9907 | 0.9996 | 1.0000 | -0.0322 better | +0.0089 worse | +0.0411 worse |
| `splice_20nan` | E200 | 0.8862 | 0.8647 | 0.8721 | 0.8522 | -0.0140 better | +0.0074 worse | +0.0215 worse |
| `splice_40nan` | E200 | 0.9360 | 0.9221 | 0.9221 | 0.9191 | -0.0139 better | -0.0001 equivalent | +0.0139 worse |
| `splice_60nan` | E200 | 0.9946 | 0.9708 | 0.9714 | 0.9669 | -0.0232 better | +0.0006 equivalent | +0.0238 worse |
| `splice_80nan` | E200 | 1.0190 | 0.9978 | 0.9978 | 1.0000 | -0.0212 better | +0.0000 equivalent | +0.0212 worse |
| `churn_20nan` | E200 | 0.7681 | 0.7631 | 0.7635 | 0.8050 | -0.0045 better | +0.0004 equivalent | +0.0049 worse |
| `churn_40nan` | E200 | 0.8419 | 0.8336 | 0.8335 | 0.8897 | -0.0084 better | -0.0001 equivalent | +0.0083 worse |
| `churn_60nan` | E200 | 0.9100 | 0.8970 | 0.8964 | 0.9705 | -0.0135 better | -0.0006 better | +0.0130 worse |
| `churn_80nan` | E200 | 0.9816 | 0.9496 | 0.9495 | 1.0000 | -0.0321 better | -0.0002 equivalent | +0.0320 worse |

### Secondary, no call

- **`table_missforest` − H:** better on 30, equivalent on 13, "none" on 5, worse on none.
- **Cross-fit pick − `table_tabpfn`:** better on 4, equivalent on 27, "none" on 13, worse on 4. As in E169 to E172,
  no case to replace `table_tabpfn`.
- **H − TabPFN (which side leads):** H better on 3 (`texture` at 40 to 80nan), equivalent on 1, "none" on 7, worse
  on 37.

### Beside, the untuned bar as the runs score it, no call

Counts of variants where the first reads lower than, level with, or higher than the bar's best baseline by run
(the printout's labels are the verdict function's):

| pair | lower | equivalent | none | higher |
|---|---|---|---|---|
| H − bar | 31 | 0 | 4 | 13 |
| TabPFN − bar | 39 | 0 | 2 | 7 |
| `table_tabpfn` − bar | 38 | 1 | 2 | 7 |

- The hybrid reads higher than the bar on `climate-model-simulation-crashes` at the four levels (the bar's best
  there is the mean fill) and on `splice` at 20, 40 and 60nan. TabPFN reads higher on the same seven.
- These runs are H, not the default K, and the bar is the untuned one: this table does not re-read E197, E198 or
  E200 and is not pooled with them.

### What this study cannot say

Twelve tables; MCAR only; one seed set; the untuned bar only; TabPFN v2, pinned; the hybrid is an offline, opt-in
output. The observation about categorical tables is post hoc. Diagnosing it on these tables would spend their
confirmation role.

### Deviations from the pre-registration, in one place

All are scheduling notes under the fallback registered before the first cell, each with its dated note above. The
design, the rule, the variants and the seeds are unchanged, all 144 units are in and the read was one: the study
is not partial.

- **Seed 7311 was registered on gorgona8 and ended split by table over two moves:** 20 units on gorgona8
  (`texture`, `splice`, `wall-robot-navigation`, `tic-tac-toe`, `diabetes`), 28 on medusa1 (`churn`,
  `mfeat-zernike`, `steel-plates-fault` moved at 23:36; `segment`, `wdbc`, `cmc`,
  `climate-model-simulation-crashes` at 23:54). The first move followed the user's question; the second was my
  call, made without consulting the reviewer. Each unit ran whole on one machine, so every pair of the rule is
  within one machine.
- **The moved units ran from list-based scripts** (`list_queue.sh`, `list_lane.sh`) instead of `--todo` and
  `--units`; the runner and its arguments are the same.
- **One unit rerun from the start:** `cmc_60nan` seed 7311, whose first run died on the store's server; its rerun
  ran alone on the card, unlike the other trainings.
- **The hourly checks did not run from 01:53 to 03:53,** so that failure sat for almost four hours.
- **The cost:** 12 to 15 hours estimated; the 144th unit finished 7 h 40 min after the launch, and 143 were in
  after 4 h 51 min.

### Run record

- **Runs:** 144 finished parents in the store under the tag, one per (variant, seed), and one `FAILED`
  (`cmc_60nan` seed 7311's first attempt), by script. By host tag: gorgona8 20 (seed 7311); medusa1 124 (48 of
  seed 8039 on GPU 0, 48 of seed 7969 on GPU 1, 28 of seed 7311 over both cards).
- **Code:** medusa1's 124 runs and gorgona8's first 2 carry commit ae45201; gorgona8's other 18 carry 533e8d9 (4),
  be47bb6 (6), 0c7e17a (4) and 4acaa84 (4), commits made on gorgona8 while the study ran. `git diff ae45201 HEAD`
  outside `docs/` is empty: the code is the same.
- **Times (GMT-3):** first run started 2026-12-01 21:39; 143 units done by 2026-12-02 02:30; the rerun unit's
  offline step ended at 05:19.
- **Before the read, no score printed:** medusa1's 124 units copied to gorgona8 (`results`, `selection`, `cells`,
  `cells-mf`; no unit was on both machines; 7,688 files, each identical by sha256); one finished run and one run
  directory a unit, 144 of each kind of file set, one file-name set a kind; no non-finite number and no empty file
  in `cells-mf`; the tally's path on real files unit by unit (144 ok); `--selftest` passed; `--check` printed the
  registered configuration. At 05:28 the tally itself ran once with its output discarded, to find a reader fault
  before the read (returned 0, nothing on stderr); no line of it was seen.
- **The read:** `uv run --python 3.11 python -B scripts/experiments/new_tables_hybrid.py --tally` on gorgona8 at
  commit 2aae251, 05:32:53 to 05:37:23, exit code 0, stderr empty, 585 lines of stdout, below unedited.
- **Owed, outside the study's numbers:** the mirror copies of two finished runs (note of 04:55).

### Corrections and additions after the Outcome (2026-12-02 06:02 GMT-3; the call and every number of the read stand)

- **A phrase withdrawn.** Under "Secondary, no call" I wrote "As in E169 to E172, no case to replace
  `table_tabpfn`". That is a judgement in a section that makes none: the phrase is withdrawn and the counts stay
  (cross-fit pick − `table_tabpfn`: better on 4, equivalent on 27, "none" on 13, worse on 4).
- **Two sentences checked by script after the commit, both hold.** TabPFN and the hybrid read higher than the bar
  on the same seven variants (`climate-model-simulation-crashes` at the four levels, `splice` at 20, 40 and 60nan).
  The "by seed" order is 7311, 8039, 7969: `splice_20nan`'s triple for `table_tabpfn` − TabPFN recomputed from
  `cells-mf` in that order is +0.0135, +0.0051, +0.0037, the printout's.
- **The missing mirror copies are more than two, and the repair was not applied.** The note of 04:55 named two
  finished runs without their mirror, found by one error string in the logs. Counted in the store instead
  (finished source parents that no mirror points to): **ten of this study's 144 runs** lack a mirror
  (`diabetes_60nan`, `diabetes_80nan`, `wdbc_80nan`, `tic-tac-toe_20nan`, `climate-model-simulation-crashes_60nan`,
  `mfeat-zernike_80nan` and `wdbc_60nan` of seed 7311; `cmc_60nan`, `wdbc_80nan` and
  `climate-model-simulation-crashes_20nan` of seed 7969), and ten runs of three November studies do too
  (`classcond-score-2026-11-17` 8, `mimic-wide-steps-2026-11-14` 1, `sliced-checkpoint-2026-11-18` 1). A dry run
  of `scripts/mirror_runs.py` on `TRIDENT/cmc` and `TRIDENT/diabetes` alone would create 3 and 6 mirror runs and
  refresh 69 and 66; a dry run over the whole imputation task did not finish in nine minutes. Since the set is
  not the two runs I had named, I applied nothing: the repair is the user's call. No reader of this study uses
  the mirrors; a query across experiments that does not filter `tags.is_mirror = false` and counts mirrors would
  miss these runs.

### The printout, unedited

```text
- `climate-model-simulation-crashes_20nan` (E197): H 1.0050, tabpfn 1.0065, table_tabpfn 1.0028, missforest 1.0386, table_missforest 1.0056, crossfit 1.0029, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 2 of 15 folds
  - table_tabpfn − H -0.0022 [-0.0055, +0.0010], by seed -0.0011, -0.0015, -0.0042 -> equivalent
  - table_tabpfn − tabpfn -0.0037 [-0.0059, -0.0015], by seed -0.0034, -0.0044, -0.0033 -> better
  - table_missforest − H +0.0006 [-0.0002, +0.0013], by seed +0.0012, +0.0000, +0.0005 -> equivalent
  - crossfit − table_tabpfn +0.0001 [-0.0001, +0.0003], by seed +0.0000, +0.0002, +0.0002 -> equivalent
  - H − tabpfn -0.0015 [-0.0064, +0.0035], by seed -0.0023, -0.0029, +0.0008 -> equivalent
  - H − bar +0.0050 [+0.0010, +0.0091], by seed +0.0024, +0.0069, +0.0057 -> worse
  - tabpfn − bar +0.0065 [+0.0025, +0.0105], by seed +0.0047, +0.0098, +0.0049 -> worse
  - table_tabpfn − bar +0.0028 [+0.0001, +0.0055], by seed +0.0014, +0.0054, +0.0015 -> worse
- `climate-model-simulation-crashes_40nan` (E197): H 1.0105, tabpfn 1.0045, table_tabpfn 1.0037, missforest 1.0773, table_missforest 1.0109, crossfit 1.0040, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 1 of 15 folds
  - table_tabpfn − H -0.0069 [-0.0106, -0.0032], by seed -0.0062, -0.0074, -0.0070 -> better
  - table_tabpfn − tabpfn -0.0008 [-0.0039, +0.0023], by seed -0.0017, -0.0034, +0.0027 -> equivalent
  - table_missforest − H +0.0004 [-0.0004, +0.0011], by seed +0.0000, +0.0000, +0.0011 -> equivalent
  - crossfit − table_tabpfn +0.0004 [-0.0004, +0.0011], by seed +0.0000, +0.0000, +0.0011 -> equivalent
  - H − tabpfn +0.0061 [+0.0007, +0.0115], by seed +0.0046, +0.0040, +0.0097 -> worse
  - H − bar +0.0105 [+0.0070, +0.0141], by seed +0.0102, +0.0083, +0.0131 -> worse
  - tabpfn − bar +0.0045 [+0.0017, +0.0072], by seed +0.0057, +0.0043, +0.0034 -> worse
  - table_tabpfn − bar +0.0037 [+0.0015, +0.0058], by seed +0.0040, +0.0009, +0.0061 -> worse
- `climate-model-simulation-crashes_60nan` (E197): H 1.0369, tabpfn 1.0069, table_tabpfn 1.0068, missforest 1.1402, table_missforest 1.0316, crossfit 1.0070, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 2 of 15 folds
  - table_tabpfn − H -0.0301 [-0.0517, -0.0085], by seed -0.0383, -0.0246, -0.0275 -> better
  - table_tabpfn − tabpfn -0.0001 [-0.0022, +0.0019], by seed +0.0003, -0.0015, +0.0009 -> equivalent
  - table_missforest − H -0.0053 [-0.0156, +0.0050], by seed -0.0133, -0.0002, -0.0023 -> none
  - crossfit − table_tabpfn +0.0002 [-0.0002, +0.0006], by seed +0.0006, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0300 [+0.0080, +0.0520], by seed +0.0385, +0.0231, +0.0284 -> worse
  - H − bar +0.0369 [+0.0148, +0.0591], by seed +0.0465, +0.0309, +0.0334 -> worse
  - tabpfn − bar +0.0069 [+0.0047, +0.0091], by seed +0.0080, +0.0077, +0.0051 -> worse
  - table_tabpfn − bar +0.0068 [+0.0050, +0.0086], by seed +0.0083, +0.0062, +0.0059 -> worse
- `climate-model-simulation-crashes_80nan` (E197): H 1.0297, tabpfn 1.0073, table_tabpfn 1.0091, missforest 1.2067, table_missforest 1.0269, crossfit 1.0143, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 4 of 15 folds
  - table_tabpfn − H -0.0206 [-0.0406, -0.0006], by seed -0.0212, -0.0067, -0.0339 -> better
  - table_tabpfn − tabpfn +0.0018 [-0.0022, +0.0058], by seed +0.0029, +0.0064, -0.0038 -> equivalent
  - table_missforest − H -0.0028 [-0.0091, +0.0036], by seed -0.0036, -0.0001, -0.0046 -> equivalent
  - crossfit − table_tabpfn +0.0052 [-0.0015, +0.0119], by seed +0.0090, +0.0025, +0.0040 -> none
  - H − tabpfn +0.0224 [+0.0021, +0.0427], by seed +0.0240, +0.0131, +0.0301 -> worse
  - H − bar +0.0297 [+0.0091, +0.0503], by seed +0.0350, +0.0172, +0.0369 -> worse
  - tabpfn − bar +0.0073 [+0.0042, +0.0103], by seed +0.0110, +0.0041, +0.0068 -> worse
  - table_tabpfn − bar +0.0091 [+0.0038, +0.0144], by seed +0.0139, +0.0105, +0.0030 -> worse
- `mfeat-zernike_20nan` (E198): H 0.2875, tabpfn 0.2556, table_tabpfn 0.2600, missforest 0.3174, table_missforest 0.2793, crossfit 0.2600, bar 0.3283; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 0 of 15 folds
  - table_tabpfn − H -0.0275 [-0.0316, -0.0235], by seed -0.0266, -0.0279, -0.0280 -> better
  - table_tabpfn − tabpfn +0.0045 [-0.0010, +0.0100], by seed +0.0046, +0.0007, +0.0081 -> none
  - table_missforest − H -0.0082 [-0.0093, -0.0072], by seed -0.0084, -0.0073, -0.0090 -> better
  - crossfit − table_tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0320 [+0.0261, +0.0378], by seed +0.0313, +0.0287, +0.0360 -> worse
  - H − bar -0.0408 [-0.0450, -0.0365], by seed -0.0400, -0.0469, -0.0354 -> better
  - tabpfn − bar -0.0728 [-0.0768, -0.0687], by seed -0.0713, -0.0756, -0.0714 -> better
  - table_tabpfn − bar -0.0683 [-0.0737, -0.0629], by seed -0.0667, -0.0749, -0.0633 -> better
- `mfeat-zernike_40nan` (E198): H 0.3850, tabpfn 0.3820, table_tabpfn 0.3675, missforest 0.4128, table_missforest 0.3727, crossfit 0.3701, bar 0.4622; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 8 of 15 folds
  - table_tabpfn − H -0.0175 [-0.0189, -0.0160], by seed -0.0173, -0.0186, -0.0164 -> better
  - table_tabpfn − tabpfn -0.0145 [-0.0176, -0.0114], by seed -0.0132, -0.0161, -0.0142 -> better
  - table_missforest − H -0.0123 [-0.0130, -0.0115], by seed -0.0128, -0.0121, -0.0119 -> better
  - crossfit − table_tabpfn +0.0026 [+0.0009, +0.0043], by seed +0.0019, +0.0038, +0.0022 -> worse
  - H − tabpfn +0.0030 [-0.0008, +0.0068], by seed +0.0042, +0.0025, +0.0022 -> none
  - H − bar -0.0773 [-0.0800, -0.0746], by seed -0.0773, -0.0780, -0.0766 -> better
  - tabpfn − bar -0.0802 [-0.0838, -0.0766], by seed -0.0814, -0.0805, -0.0788 -> better
  - table_tabpfn − bar -0.0947 [-0.0977, -0.0918], by seed -0.0946, -0.0966, -0.0930 -> better
- `mfeat-zernike_60nan` (E198): H 0.5411, tabpfn 0.5438, table_tabpfn 0.5195, missforest 0.5536, table_missforest 0.5152, crossfit 0.5161, bar 0.6251; bar's best by run ['hgb']; cross-fit picked missForest on 13 of 15 folds
  - table_tabpfn − H -0.0216 [-0.0241, -0.0191], by seed -0.0222, -0.0206, -0.0220 -> better
  - table_tabpfn − tabpfn -0.0243 [-0.0271, -0.0214], by seed -0.0242, -0.0239, -0.0247 -> better
  - table_missforest − H -0.0259 [-0.0289, -0.0228], by seed -0.0265, -0.0273, -0.0239 -> better
  - crossfit − table_tabpfn -0.0034 [-0.0056, -0.0012], by seed -0.0018, -0.0067, -0.0018 -> better
  - H − tabpfn -0.0027 [-0.0075, +0.0022], by seed -0.0021, -0.0032, -0.0027 -> none
  - H − bar -0.0840 [-0.0885, -0.0795], by seed -0.0824, -0.0853, -0.0843 -> better
  - tabpfn − bar -0.0813 [-0.0832, -0.0795], by seed -0.0803, -0.0821, -0.0816 -> better
  - table_tabpfn − bar -0.1056 [-0.1083, -0.1029], by seed -0.1046, -0.1059, -0.1063 -> better
- `mfeat-zernike_80nan` (E198): H 0.7983, tabpfn 0.7481, table_tabpfn 0.7370, missforest 0.7815, table_missforest 0.7396, crossfit 0.7379, bar 0.8650; bar's best by run ['hgb']; cross-fit picked missForest on 8 of 15 folds
  - table_tabpfn − H -0.0613 [-0.0664, -0.0562], by seed -0.0606, -0.0603, -0.0631 -> better
  - table_tabpfn − tabpfn -0.0111 [-0.0131, -0.0091], by seed -0.0102, -0.0111, -0.0121 -> better
  - table_missforest − H -0.0587 [-0.0640, -0.0535], by seed -0.0602, -0.0552, -0.0608 -> better
  - crossfit − table_tabpfn +0.0009 [-0.0003, +0.0022], by seed +0.0005, +0.0012, +0.0010 -> equivalent
  - H − tabpfn +0.0502 [+0.0447, +0.0557], by seed +0.0504, +0.0492, +0.0510 -> worse
  - H − bar -0.0667 [-0.0717, -0.0616], by seed -0.0666, -0.0678, -0.0655 -> better
  - tabpfn − bar -0.1169 [-0.1186, -0.1151], by seed -0.1170, -0.1171, -0.1165 -> better
  - table_tabpfn − bar -0.1280 [-0.1307, -0.1252], by seed -0.1272, -0.1281, -0.1286 -> better
- `diabetes_20nan` (E200): H 0.8819, tabpfn 0.8636, table_tabpfn 0.8682, missforest 0.8792, table_missforest 0.8726, crossfit 0.8695, bar 0.9265; bar's best by run ['hgb', 'knn10']; cross-fit picked missForest on 6 of 15 folds
  - table_tabpfn − H -0.0137 [-0.0197, -0.0077], by seed -0.0113, -0.0131, -0.0167 -> better
  - table_tabpfn − tabpfn +0.0046 [-0.0044, +0.0136], by seed +0.0153, +0.0003, -0.0018 -> none
  - table_missforest − H -0.0093 [-0.0130, -0.0057], by seed -0.0158, -0.0032, -0.0090 -> better
  - crossfit − table_tabpfn +0.0013 [-0.0020, +0.0046], by seed -0.0017, +0.0055, +0.0000 -> equivalent
  - H − tabpfn +0.0183 [+0.0063, +0.0304], by seed +0.0266, +0.0134, +0.0150 -> worse
  - H − bar -0.0446 [-0.0619, -0.0272], by seed -0.0410, -0.0612, -0.0314 -> better
  - tabpfn − bar -0.0629 [-0.0793, -0.0465], by seed -0.0676, -0.0746, -0.0464 -> better
  - table_tabpfn − bar -0.0583 [-0.0727, -0.0438], by seed -0.0523, -0.0743, -0.0482 -> better
- `diabetes_40nan` (E200): H 0.9330, tabpfn 0.9109, table_tabpfn 0.9112, missforest 0.9473, table_missforest 0.9227, crossfit 0.9120, bar 0.9954; bar's best by run ['knn10', 'mean_mode']; cross-fit picked missForest on 2 of 15 folds
  - table_tabpfn − H -0.0218 [-0.0287, -0.0150], by seed -0.0144, -0.0214, -0.0297 -> better
  - table_tabpfn − tabpfn +0.0003 [-0.0038, +0.0043], by seed +0.0036, -0.0025, -0.0004 -> equivalent
  - table_missforest − H -0.0103 [-0.0155, -0.0052], by seed -0.0109, -0.0097, -0.0105 -> better
  - crossfit − table_tabpfn +0.0008 [-0.0010, +0.0026], by seed -0.0001, +0.0026, +0.0000 -> equivalent
  - H − tabpfn +0.0221 [+0.0141, +0.0301], by seed +0.0180, +0.0189, +0.0293 -> worse
  - H − bar -0.0624 [-0.0729, -0.0519], by seed -0.0664, -0.0596, -0.0612 -> better
  - tabpfn − bar -0.0845 [-0.0960, -0.0730], by seed -0.0844, -0.0786, -0.0905 -> better
  - table_tabpfn − bar -0.0842 [-0.0961, -0.0723], by seed -0.0808, -0.0810, -0.0909 -> better
- `diabetes_60nan` (E200): H 0.9940, tabpfn 0.9485, table_tabpfn 0.9535, missforest 1.0170, table_missforest 0.9731, crossfit 0.9543, bar 0.9973; bar's best by run ['knn10', 'mean_mode']; cross-fit picked missForest on 2 of 15 folds
  - table_tabpfn − H -0.0405 [-0.0475, -0.0335], by seed -0.0468, -0.0377, -0.0370 -> better
  - table_tabpfn − tabpfn +0.0050 [-0.0007, +0.0106], by seed +0.0051, +0.0096, +0.0002 -> none
  - table_missforest − H -0.0209 [-0.0314, -0.0103], by seed -0.0246, -0.0211, -0.0169 -> better
  - crossfit − table_tabpfn +0.0008 [-0.0007, +0.0024], by seed +0.0021, +0.0004, +0.0000 -> equivalent
  - H − tabpfn +0.0455 [+0.0358, +0.0552], by seed +0.0520, +0.0473, +0.0372 -> worse
  - H − bar -0.0033 [-0.0144, +0.0078], by seed +0.0013, +0.0036, -0.0146 -> none
  - tabpfn − bar -0.0487 [-0.0574, -0.0401], by seed -0.0507, -0.0437, -0.0519 -> better
  - table_tabpfn − bar -0.0438 [-0.0542, -0.0333], by seed -0.0456, -0.0341, -0.0516 -> better
- `diabetes_80nan` (E200): H 1.0193, tabpfn 0.9905, table_tabpfn 0.9940, missforest 1.0780, table_missforest 1.0019, crossfit 0.9971, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 10 of 15 folds
  - table_tabpfn − H -0.0254 [-0.0334, -0.0174], by seed -0.0205, -0.0283, -0.0273 -> better
  - table_tabpfn − tabpfn +0.0035 [-0.0003, +0.0072], by seed +0.0050, +0.0021, +0.0034 -> equivalent
  - table_missforest − H -0.0174 [-0.0264, -0.0085], by seed -0.0188, -0.0174, -0.0161 -> better
  - crossfit − table_tabpfn +0.0031 [-0.0032, +0.0095], by seed -0.0005, +0.0028, +0.0071 -> equivalent
  - H − tabpfn +0.0288 [+0.0216, +0.0361], by seed +0.0255, +0.0304, +0.0307 -> worse
  - H − bar +0.0193 [+0.0132, +0.0255], by seed +0.0171, +0.0184, +0.0226 -> worse
  - tabpfn − bar -0.0095 [-0.0139, -0.0051], by seed -0.0084, -0.0119, -0.0081 -> better
  - table_tabpfn − bar -0.0060 [-0.0110, -0.0011], by seed -0.0035, -0.0099, -0.0047 -> better
- `steel-plates-fault_20nan` (E200): H 0.4500, tabpfn 0.4165, table_tabpfn 0.4231, missforest 0.4942, table_missforest 0.4478, crossfit 0.4254, bar 0.4698; bar's best by run ['lgbm']; cross-fit picked missForest on 2 of 15 folds
  - table_tabpfn − H -0.0269 [-0.0393, -0.0145], by seed -0.0260, -0.0203, -0.0343 -> better
  - table_tabpfn − tabpfn +0.0066 [-0.0038, +0.0170], by seed +0.0112, +0.0104, -0.0019 -> none
  - table_missforest − H -0.0022 [-0.0040, -0.0003], by seed -0.0028, -0.0025, -0.0012 -> better
  - crossfit − table_tabpfn +0.0023 [-0.0026, +0.0072], by seed +0.0000, +0.0000, +0.0069 -> none
  - H − tabpfn +0.0335 [+0.0176, +0.0493], by seed +0.0373, +0.0308, +0.0323 -> worse
  - H − bar -0.0198 [-0.0304, -0.0092], by seed -0.0168, -0.0196, -0.0231 -> better
  - tabpfn − bar -0.0533 [-0.0734, -0.0332], by seed -0.0541, -0.0503, -0.0554 -> better
  - table_tabpfn − bar -0.0467 [-0.0638, -0.0297], by seed -0.0429, -0.0399, -0.0574 -> better
- `steel-plates-fault_40nan` (E200): H 0.5522, tabpfn 0.5442, table_tabpfn 0.5383, missforest 0.6103, table_missforest 0.5479, crossfit 0.5399, bar 0.5913; bar's best by run ['lgbm']; cross-fit picked missForest on 4 of 15 folds
  - table_tabpfn − H -0.0138 [-0.0222, -0.0055], by seed -0.0124, -0.0103, -0.0188 -> better
  - table_tabpfn − tabpfn -0.0058 [-0.0128, +0.0011], by seed -0.0047, -0.0069, -0.0060 -> none
  - table_missforest − H -0.0042 [-0.0077, -0.0007], by seed -0.0036, -0.0037, -0.0054 -> better
  - crossfit − table_tabpfn +0.0015 [-0.0007, +0.0038], by seed +0.0021, +0.0025, +0.0000 -> equivalent
  - H − tabpfn +0.0080 [-0.0005, +0.0165], by seed +0.0078, +0.0034, +0.0128 -> none
  - H − bar -0.0392 [-0.0492, -0.0291], by seed -0.0331, -0.0433, -0.0410 -> better
  - tabpfn − bar -0.0471 [-0.0604, -0.0339], by seed -0.0409, -0.0467, -0.0538 -> better
  - table_tabpfn − bar -0.0530 [-0.0675, -0.0385], by seed -0.0455, -0.0536, -0.0598 -> better
- `steel-plates-fault_60nan` (E200): H 0.6766, tabpfn 0.6429, table_tabpfn 0.6381, missforest 0.7039, table_missforest 0.6539, crossfit 0.6381, bar 0.7119; bar's best by run ['hgb']; cross-fit picked missForest on 0 of 15 folds
  - table_tabpfn − H -0.0385 [-0.0490, -0.0280], by seed -0.0370, -0.0444, -0.0341 -> better
  - table_tabpfn − tabpfn -0.0048 [-0.0070, -0.0027], by seed -0.0075, -0.0030, -0.0040 -> better
  - table_missforest − H -0.0226 [-0.0291, -0.0162], by seed -0.0211, -0.0247, -0.0221 -> better
  - crossfit − table_tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0336 [+0.0240, +0.0433], by seed +0.0295, +0.0414, +0.0301 -> worse
  - H − bar -0.0353 [-0.0446, -0.0260], by seed -0.0414, -0.0256, -0.0390 -> better
  - tabpfn − bar -0.0690 [-0.0842, -0.0537], by seed -0.0709, -0.0669, -0.0691 -> better
  - table_tabpfn − bar -0.0738 [-0.0905, -0.0571], by seed -0.0784, -0.0700, -0.0731 -> better
- `steel-plates-fault_80nan` (E200): H 0.8716, tabpfn 0.7862, table_tabpfn 0.7820, missforest 0.8795, table_missforest 0.8260, crossfit 0.7820, bar 0.8893; bar's best by run ['hgb']; cross-fit picked missForest on 0 of 15 folds
  - table_tabpfn − H -0.0897 [-0.0996, -0.0798], by seed -0.0939, -0.0871, -0.0880 -> better
  - table_tabpfn − tabpfn -0.0043 [-0.0060, -0.0026], by seed -0.0041, -0.0047, -0.0040 -> better
  - table_missforest − H -0.0456 [-0.0594, -0.0318], by seed -0.0497, -0.0427, -0.0444 -> better
  - crossfit − table_tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0854 [+0.0747, +0.0961], by seed +0.0898, +0.0824, +0.0840 -> worse
  - H − bar -0.0177 [-0.0247, -0.0107], by seed -0.0143, -0.0198, -0.0190 -> better
  - tabpfn − bar -0.1031 [-0.1120, -0.0942], by seed -0.1041, -0.1021, -0.1030 -> better
  - table_tabpfn − bar -0.1074 [-0.1161, -0.0986], by seed -0.1082, -0.1069, -0.1071 -> better
- `wdbc_20nan` (E200): H 0.4637, tabpfn 0.4321, table_tabpfn 0.4291, missforest 0.5112, table_missforest 0.4651, crossfit 0.4308, bar 0.5145; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 1 of 15 folds
  - table_tabpfn − H -0.0346 [-0.0432, -0.0259], by seed -0.0278, -0.0463, -0.0296 -> better
  - table_tabpfn − tabpfn -0.0030 [-0.0127, +0.0066], by seed -0.0041, +0.0019, -0.0069 -> none
  - table_missforest − H +0.0014 [-0.0056, +0.0084], by seed +0.0007, -0.0033, +0.0070 -> none
  - crossfit − table_tabpfn +0.0017 [-0.0020, +0.0055], by seed +0.0052, +0.0000, +0.0000 -> none
  - H − tabpfn +0.0315 [+0.0159, +0.0471], by seed +0.0237, +0.0482, +0.0227 -> worse
  - H − bar -0.0509 [-0.0613, -0.0405], by seed -0.0575, -0.0429, -0.0522 -> better
  - tabpfn − bar -0.0824 [-0.0999, -0.0649], by seed -0.0812, -0.0911, -0.0749 -> better
  - table_tabpfn − bar -0.0855 [-0.0958, -0.0751], by seed -0.0853, -0.0892, -0.0818 -> better
- `wdbc_40nan` (E200): H 0.5365, tabpfn 0.4764, table_tabpfn 0.4784, missforest 0.5480, table_missforest 0.5198, crossfit 0.4929, bar 0.6072; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 5 of 15 folds
  - table_tabpfn − H -0.0581 [-0.0723, -0.0439], by seed -0.0628, -0.0625, -0.0490 -> better
  - table_tabpfn − tabpfn +0.0020 [-0.0035, +0.0075], by seed +0.0006, +0.0061, -0.0007 -> none
  - table_missforest − H -0.0168 [-0.0268, -0.0067], by seed -0.0168, -0.0230, -0.0105 -> better
  - crossfit − table_tabpfn +0.0144 [-0.0008, +0.0297], by seed +0.0000, +0.0337, +0.0097 -> none
  - H − tabpfn +0.0601 [+0.0433, +0.0769], by seed +0.0634, +0.0686, +0.0483 -> worse
  - H − bar -0.0706 [-0.0880, -0.0532], by seed -0.0613, -0.0637, -0.0868 -> better
  - tabpfn − bar -0.1307 [-0.1538, -0.1076], by seed -0.1248, -0.1323, -0.1351 -> better
  - table_tabpfn − bar -0.1287 [-0.1491, -0.1084], by seed -0.1242, -0.1262, -0.1359 -> better
- `wdbc_60nan` (E200): H 0.6506, tabpfn 0.5936, table_tabpfn 0.5935, missforest 0.6124, table_missforest 0.6008, crossfit 0.5979, bar 0.7422; bar's best by run ['hgb']; cross-fit picked missForest on 10 of 15 folds
  - table_tabpfn − H -0.0572 [-0.0651, -0.0492], by seed -0.0594, -0.0560, -0.0561 -> better
  - table_tabpfn − tabpfn -0.0001 [-0.0051, +0.0048], by seed -0.0012, +0.0006, +0.0001 -> equivalent
  - table_missforest − H -0.0498 [-0.0588, -0.0408], by seed -0.0531, -0.0461, -0.0501 -> better
  - crossfit − table_tabpfn +0.0044 [-0.0033, +0.0122], by seed -0.0053, +0.0079, +0.0108 -> none
  - H − tabpfn +0.0570 [+0.0456, +0.0685], by seed +0.0582, +0.0567, +0.0562 -> worse
  - H − bar -0.0916 [-0.1045, -0.0787], by seed -0.0919, -0.0892, -0.0937 -> better
  - tabpfn − bar -0.1486 [-0.1576, -0.1397], by seed -0.1501, -0.1458, -0.1499 -> better
  - table_tabpfn − bar -0.1488 [-0.1589, -0.1386], by seed -0.1513, -0.1452, -0.1498 -> better
- `wdbc_80nan` (E200): H 0.8584, tabpfn 0.7982, table_tabpfn 0.7853, missforest 0.7727, table_missforest 0.7556, crossfit 0.7554, bar 0.8929; bar's best by run ['knn10']; cross-fit picked missForest on 14 of 15 folds
  - table_tabpfn − H -0.0731 [-0.0832, -0.0630], by seed -0.0726, -0.0667, -0.0801 -> better
  - table_tabpfn − tabpfn -0.0129 [-0.0185, -0.0073], by seed -0.0109, -0.0172, -0.0105 -> better
  - table_missforest − H -0.1028 [-0.1150, -0.0906], by seed -0.1076, -0.0987, -0.1021 -> better
  - crossfit − table_tabpfn -0.0299 [-0.0401, -0.0197], by seed -0.0349, -0.0321, -0.0226 -> better
  - H − tabpfn +0.0602 [+0.0460, +0.0745], by seed +0.0617, +0.0495, +0.0696 -> worse
  - H − bar -0.0344 [-0.0494, -0.0195], by seed -0.0348, -0.0408, -0.0277 -> better
  - tabpfn − bar -0.0947 [-0.1017, -0.0877], by seed -0.0965, -0.0903, -0.0973 -> better
  - table_tabpfn − bar -0.1076 [-0.1163, -0.0988], by seed -0.1074, -0.1075, -0.1078 -> better
- `wall-robot-navigation_20nan` (E197): H 0.6164, tabpfn 0.5745, table_tabpfn 0.5745, missforest 0.5971, table_missforest 0.5867, crossfit 0.5745, bar 0.6095; bar's best by run ['lgbm']; cross-fit picked missForest on 0 of 15 folds
  - table_tabpfn − H -0.0419 [-0.0447, -0.0391], by seed -0.0431, -0.0416, -0.0409 -> better
  - table_tabpfn − tabpfn -0.0000 [-0.0018, +0.0017], by seed -0.0005, +0.0006, -0.0002 -> equivalent
  - table_missforest − H -0.0297 [-0.0331, -0.0263], by seed -0.0276, -0.0312, -0.0304 -> better
  - crossfit − table_tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0418 [+0.0392, +0.0444], by seed +0.0426, +0.0422, +0.0407 -> worse
  - H − bar +0.0069 [+0.0012, +0.0126], by seed +0.0067, +0.0071, +0.0069 -> worse
  - tabpfn − bar -0.0349 [-0.0393, -0.0306], by seed -0.0358, -0.0351, -0.0338 -> better
  - table_tabpfn − bar -0.0349 [-0.0394, -0.0305], by seed -0.0364, -0.0344, -0.0340 -> better
- `wall-robot-navigation_40nan` (E197): H 0.6685, tabpfn 0.6239, table_tabpfn 0.6215, missforest 0.6852, table_missforest 0.6471, crossfit 0.6215, bar 0.6629; bar's best by run ['knn5']; cross-fit picked missForest on 0 of 15 folds
  - table_tabpfn − H -0.0469 [-0.0506, -0.0433], by seed -0.0477, -0.0448, -0.0483 -> better
  - table_tabpfn − tabpfn -0.0024 [-0.0039, -0.0008], by seed -0.0009, -0.0038, -0.0025 -> better
  - table_missforest − H -0.0214 [-0.0228, -0.0200], by seed -0.0211, -0.0202, -0.0229 -> better
  - crossfit − table_tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0446 [+0.0413, +0.0478], by seed +0.0468, +0.0410, +0.0459 -> worse
  - H − bar +0.0056 [+0.0015, +0.0096], by seed +0.0080, +0.0027, +0.0060 -> worse
  - tabpfn − bar -0.0390 [-0.0424, -0.0356], by seed -0.0388, -0.0383, -0.0398 -> better
  - table_tabpfn − bar -0.0414 [-0.0453, -0.0375], by seed -0.0397, -0.0420, -0.0423 -> better
- `wall-robot-navigation_60nan` (E197): H 0.7719, tabpfn 0.7104, table_tabpfn 0.7077, missforest 0.8460, table_missforest 0.7505, crossfit 0.7077, bar 0.7792; bar's best by run ['lgbm']; cross-fit picked missForest on 0 of 15 folds
  - table_tabpfn − H -0.0642 [-0.0685, -0.0599], by seed -0.0612, -0.0683, -0.0630 -> better
  - table_tabpfn − tabpfn -0.0027 [-0.0045, -0.0008], by seed -0.0019, -0.0022, -0.0038 -> better
  - table_missforest − H -0.0214 [-0.0230, -0.0199], by seed -0.0198, -0.0227, -0.0217 -> better
  - crossfit − table_tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0615 [+0.0560, +0.0670], by seed +0.0593, +0.0661, +0.0592 -> worse
  - H − bar -0.0073 [-0.0127, -0.0018], by seed -0.0098, -0.0036, -0.0085 -> better
  - tabpfn − bar -0.0688 [-0.0711, -0.0665], by seed -0.0691, -0.0696, -0.0677 -> better
  - table_tabpfn − bar -0.0714 [-0.0741, -0.0688], by seed -0.0709, -0.0719, -0.0715 -> better
- `wall-robot-navigation_80nan` (E197): H 0.9238, tabpfn 0.8730, table_tabpfn 0.8716, missforest 1.0066, table_missforest 0.9071, crossfit 0.8716, bar 0.9281; bar's best by run ['hgb']; cross-fit picked missForest on 0 of 15 folds
  - table_tabpfn − H -0.0522 [-0.0558, -0.0485], by seed -0.0497, -0.0513, -0.0556 -> better
  - table_tabpfn − tabpfn -0.0014 [-0.0023, -0.0005], by seed -0.0009, -0.0012, -0.0021 -> better
  - table_missforest − H -0.0166 [-0.0194, -0.0139], by seed -0.0148, -0.0166, -0.0185 -> better
  - crossfit − table_tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0508 [+0.0471, +0.0544], by seed +0.0488, +0.0501, +0.0535 -> worse
  - H − bar -0.0043 [-0.0080, -0.0006], by seed -0.0048, -0.0045, -0.0035 -> better
  - tabpfn − bar -0.0551 [-0.0567, -0.0534], by seed -0.0536, -0.0546, -0.0570 -> better
  - table_tabpfn − bar -0.0565 [-0.0583, -0.0546], by seed -0.0545, -0.0558, -0.0591 -> better
- `segment_20nan` (E198): H 0.5476, tabpfn 0.5583, table_tabpfn 0.5421, missforest 0.5428, table_missforest 0.5312, crossfit 0.5405, bar 0.5588; bar's best by run ['lgbm']; cross-fit picked missForest on 5 of 15 folds
  - table_tabpfn − H -0.0055 [-0.0192, +0.0082], by seed +0.0062, -0.0101, -0.0127 -> none
  - table_tabpfn − tabpfn -0.0161 [-0.0369, +0.0046], by seed -0.0287, -0.0248, +0.0050 -> none
  - table_missforest − H -0.0165 [-0.0267, -0.0062], by seed -0.0090, -0.0088, -0.0316 -> better
  - crossfit − table_tabpfn -0.0016 [-0.0085, +0.0053], by seed +0.0005, +0.0000, -0.0054 -> none
  - H − tabpfn -0.0106 [-0.0410, +0.0197], by seed -0.0349, -0.0147, +0.0177 -> none
  - H − bar -0.0112 [-0.0314, +0.0090], by seed -0.0171, -0.0261, +0.0096 -> none
  - tabpfn − bar -0.0005 [-0.0380, +0.0369], by seed +0.0178, -0.0114, -0.0080 -> none
  - table_tabpfn − bar -0.0167 [-0.0432, +0.0099], by seed -0.0109, -0.0361, -0.0030 -> none
- `segment_40nan` (E198): H 0.5452, tabpfn 0.5228, table_tabpfn 0.5181, missforest 0.5351, table_missforest 0.5156, crossfit 0.5133, bar 0.5892; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 8 of 15 folds
  - table_tabpfn − H -0.0271 [-0.0372, -0.0171], by seed -0.0301, -0.0247, -0.0266 -> better
  - table_tabpfn − tabpfn -0.0048 [-0.0133, +0.0038], by seed -0.0070, -0.0106, +0.0033 -> none
  - table_missforest − H -0.0296 [-0.0404, -0.0188], by seed -0.0315, -0.0227, -0.0346 -> better
  - crossfit − table_tabpfn -0.0048 [-0.0147, +0.0052], by seed -0.0068, -0.0010, -0.0065 -> none
  - H − tabpfn +0.0224 [+0.0067, +0.0380], by seed +0.0231, +0.0141, +0.0299 -> worse
  - H − bar -0.0440 [-0.0634, -0.0246], by seed -0.0455, -0.0564, -0.0302 -> better
  - tabpfn − bar -0.0664 [-0.0788, -0.0539], by seed -0.0685, -0.0705, -0.0601 -> better
  - table_tabpfn − bar -0.0712 [-0.0866, -0.0557], by seed -0.0755, -0.0812, -0.0568 -> better
- `segment_60nan` (E198): H 0.6839, tabpfn 0.6459, table_tabpfn 0.6490, missforest 0.6850, table_missforest 0.6522, crossfit 0.6456, bar 0.7112; bar's best by run ['hgb']; cross-fit picked missForest on 3 of 15 folds
  - table_tabpfn − H -0.0349 [-0.0575, -0.0124], by seed -0.0202, -0.0408, -0.0437 -> better
  - table_tabpfn − tabpfn +0.0031 [-0.0065, +0.0127], by seed +0.0096, -0.0089, +0.0084 -> none
  - table_missforest − H -0.0317 [-0.0429, -0.0206], by seed -0.0235, -0.0254, -0.0462 -> better
  - crossfit − table_tabpfn -0.0034 [-0.0096, +0.0028], by seed -0.0015, +0.0000, -0.0087 -> none
  - H − tabpfn +0.0380 [+0.0141, +0.0618], by seed +0.0298, +0.0320, +0.0521 -> worse
  - H − bar -0.0273 [-0.0453, -0.0093], by seed -0.0348, -0.0368, -0.0102 -> better
  - tabpfn − bar -0.0653 [-0.0808, -0.0497], by seed -0.0646, -0.0688, -0.0623 -> better
  - table_tabpfn − bar -0.0622 [-0.0792, -0.0452], by seed -0.0550, -0.0777, -0.0539 -> better
- `segment_80nan` (E198): H 0.8511, tabpfn 0.8085, table_tabpfn 0.8089, missforest 0.8675, table_missforest 0.8287, crossfit 0.8086, bar 0.8773; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 1 of 15 folds
  - table_tabpfn − H -0.0422 [-0.0551, -0.0294], by seed -0.0365, -0.0453, -0.0449 -> better
  - table_tabpfn − tabpfn +0.0004 [-0.0025, +0.0032], by seed -0.0007, +0.0023, -0.0004 -> equivalent
  - table_missforest − H -0.0225 [-0.0319, -0.0131], by seed -0.0173, -0.0311, -0.0190 -> better
  - crossfit − table_tabpfn -0.0004 [-0.0011, +0.0004], by seed +0.0000, -0.0011, +0.0000 -> equivalent
  - H − tabpfn +0.0426 [+0.0289, +0.0563], by seed +0.0357, +0.0476, +0.0445 -> worse
  - H − bar -0.0261 [-0.0356, -0.0166], by seed -0.0350, -0.0230, -0.0203 -> better
  - tabpfn − bar -0.0687 [-0.0821, -0.0554], by seed -0.0707, -0.0706, -0.0648 -> better
  - table_tabpfn − bar -0.0683 [-0.0804, -0.0563], by seed -0.0715, -0.0683, -0.0653 -> better
- `texture_20nan` (E200): H 0.1089, tabpfn 0.1115, table_tabpfn 0.1027, missforest 0.1205, table_missforest 0.1071, crossfit 0.1040, bar 0.1367; bar's best by run ['lgbm']; cross-fit picked missForest on 4 of 15 folds
  - table_tabpfn − H -0.0062 [-0.0070, -0.0053], by seed -0.0059, -0.0059, -0.0066 -> better
  - table_tabpfn − tabpfn -0.0088 [-0.0146, -0.0029], by seed -0.0088, -0.0089, -0.0086 -> better
  - table_missforest − H -0.0018 [-0.0021, -0.0014], by seed -0.0016, -0.0017, -0.0019 -> better
  - crossfit − table_tabpfn +0.0013 [+0.0001, +0.0025], by seed +0.0010, +0.0009, +0.0019 -> worse
  - H − tabpfn -0.0026 [-0.0091, +0.0039], by seed -0.0029, -0.0030, -0.0019 -> none
  - H − bar -0.0278 [-0.0306, -0.0251], by seed -0.0282, -0.0272, -0.0281 -> better
  - tabpfn − bar -0.0252 [-0.0294, -0.0211], by seed -0.0253, -0.0242, -0.0261 -> better
  - table_tabpfn − bar -0.0340 [-0.0360, -0.0320], by seed -0.0341, -0.0331, -0.0347 -> better
- `texture_40nan` (E200): H 0.1290, tabpfn 0.1477, table_tabpfn 0.1269, missforest 0.1481, table_missforest 0.1268, crossfit 0.1267, bar 0.1817; bar's best by run ['knn5']; cross-fit picked missForest on 10 of 15 folds
  - table_tabpfn − H -0.0021 [-0.0029, -0.0012], by seed -0.0007, -0.0028, -0.0027 -> better
  - table_tabpfn − tabpfn -0.0208 [-0.0252, -0.0164], by seed -0.0201, -0.0212, -0.0211 -> better
  - table_missforest − H -0.0022 [-0.0027, -0.0016], by seed -0.0019, -0.0025, -0.0022 -> better
  - crossfit − table_tabpfn -0.0002 [-0.0008, +0.0004], by seed -0.0010, +0.0004, +0.0001 -> equivalent
  - H − tabpfn -0.0187 [-0.0233, -0.0142], by seed -0.0194, -0.0183, -0.0184 -> better
  - H − bar -0.0527 [-0.0555, -0.0500], by seed -0.0525, -0.0521, -0.0535 -> better
  - tabpfn − bar -0.0340 [-0.0379, -0.0301], by seed -0.0331, -0.0338, -0.0351 -> better
  - table_tabpfn − bar -0.0548 [-0.0576, -0.0520], by seed -0.0532, -0.0549, -0.0562 -> better
- `texture_60nan` (E200): H 0.1710, tabpfn 0.2016, table_tabpfn 0.1704, missforest 0.2338, table_missforest 0.1710, crossfit 0.1707, bar 0.2687; bar's best by run ['lgbm']; cross-fit picked missForest on 6 of 15 folds
  - table_tabpfn − H -0.0006 [-0.0011, -0.0001], by seed +0.0000, -0.0014, -0.0004 -> equivalent
  - table_tabpfn − tabpfn -0.0312 [-0.0339, -0.0285], by seed -0.0319, -0.0295, -0.0322 -> better
  - table_missforest − H +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - crossfit − table_tabpfn +0.0003 [-0.0002, +0.0007], by seed +0.0000, +0.0006, +0.0003 -> equivalent
  - H − tabpfn -0.0306 [-0.0334, -0.0278], by seed -0.0319, -0.0282, -0.0317 -> better
  - H − bar -0.0976 [-0.1004, -0.0949], by seed -0.0990, -0.0947, -0.0992 -> better
  - tabpfn − bar -0.0671 [-0.0687, -0.0654], by seed -0.0671, -0.0665, -0.0675 -> better
  - table_tabpfn − bar -0.0983 [-0.1009, -0.0956], by seed -0.0990, -0.0961, -0.0997 -> better
- `texture_80nan` (E200): H 0.3048, tabpfn 0.3411, table_tabpfn 0.2990, missforest 0.4598, table_missforest 0.3048, crossfit 0.2990, bar 0.4571; bar's best by run ['hgb']; cross-fit picked missForest on 0 of 15 folds
  - table_tabpfn − H -0.0058 [-0.0070, -0.0045], by seed -0.0072, -0.0053, -0.0048 -> better
  - table_tabpfn − tabpfn -0.0421 [-0.0448, -0.0394], by seed -0.0401, -0.0417, -0.0445 -> better
  - table_missforest − H +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - crossfit − table_tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - H − tabpfn -0.0363 [-0.0402, -0.0325], by seed -0.0328, -0.0364, -0.0397 -> better
  - H − bar -0.1523 [-0.1572, -0.1474], by seed -0.1479, -0.1536, -0.1555 -> better
  - tabpfn − bar -0.1160 [-0.1179, -0.1141], by seed -0.1150, -0.1171, -0.1158 -> better
  - table_tabpfn − bar -0.1581 [-0.1619, -0.1542], by seed -0.1551, -0.1589, -0.1602 -> better
- `tic-tac-toe_20nan` (E197): H 0.7277, tabpfn 0.7026, table_tabpfn 0.7145, missforest 0.9607, table_missforest 0.7277, crossfit 0.7208, bar 0.8413; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 8 of 15 folds
  - table_tabpfn − H -0.0132 [-0.0268, +0.0004], by seed -0.0159, -0.0133, -0.0104 -> none
  - table_tabpfn − tabpfn +0.0119 [+0.0017, +0.0221], by seed +0.0085, +0.0183, +0.0088 -> worse
  - table_missforest − H +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - crossfit − table_tabpfn +0.0063 [-0.0030, +0.0156], by seed +0.0087, +0.0000, +0.0103 -> none
  - H − tabpfn +0.0251 [+0.0114, +0.0387], by seed +0.0244, +0.0315, +0.0192 -> worse
  - H − bar -0.1136 [-0.1400, -0.0872], by seed -0.1157, -0.1058, -0.1193 -> better
  - tabpfn − bar -0.1386 [-0.1662, -0.1111], by seed -0.1401, -0.1373, -0.1385 -> better
  - table_tabpfn − bar -0.1268 [-0.1555, -0.0980], by seed -0.1316, -0.1190, -0.1297 -> better
- `tic-tac-toe_40nan` (E197): H 0.8821, tabpfn 0.8656, table_tabpfn 0.8678, missforest 1.0000, table_missforest 0.8821, crossfit 0.8710, bar 0.9470; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 6 of 15 folds
  - table_tabpfn − H -0.0143 [-0.0296, +0.0010], by seed +0.0024, -0.0264, -0.0190 -> none
  - table_tabpfn − tabpfn +0.0022 [-0.0073, +0.0117], by seed +0.0118, +0.0025, -0.0077 -> none
  - table_missforest − H +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - crossfit − table_tabpfn +0.0032 [-0.0023, +0.0087], by seed +0.0000, +0.0107, -0.0010 -> none
  - H − tabpfn +0.0165 [-0.0009, +0.0339], by seed +0.0093, +0.0289, +0.0113 -> none
  - H − bar -0.0648 [-0.0822, -0.0475], by seed -0.0725, -0.0511, -0.0709 -> better
  - tabpfn − bar -0.0813 [-0.0980, -0.0647], by seed -0.0819, -0.0799, -0.0822 -> better
  - table_tabpfn − bar -0.0791 [-0.0962, -0.0620], by seed -0.0701, -0.0775, -0.0899 -> better
- `tic-tac-toe_60nan` (E197): H 0.9888, tabpfn 0.9447, table_tabpfn 0.9521, missforest 1.0296, table_missforest 0.9904, crossfit 0.9617, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 6 of 15 folds
  - table_tabpfn − H -0.0367 [-0.0592, -0.0141], by seed -0.0144, -0.0320, -0.0637 -> better
  - table_tabpfn − tabpfn +0.0074 [-0.0001, +0.0149], by seed +0.0129, +0.0070, +0.0023 -> none
  - table_missforest − H +0.0016 [-0.0015, +0.0047], by seed +0.0000, +0.0044, +0.0003 -> equivalent
  - crossfit − table_tabpfn +0.0096 [-0.0031, +0.0222], by seed +0.0000, +0.0261, +0.0026 -> none
  - H − tabpfn +0.0441 [+0.0244, +0.0637], by seed +0.0272, +0.0389, +0.0660 -> worse
  - H − bar -0.0112 [-0.0341, +0.0118], by seed -0.0223, -0.0239, +0.0127 -> none
  - tabpfn − bar -0.0553 [-0.0677, -0.0428], by seed -0.0495, -0.0629, -0.0533 -> better
  - table_tabpfn − bar -0.0479 [-0.0606, -0.0351], by seed -0.0367, -0.0559, -0.0510 -> better
- `tic-tac-toe_80nan` (E197): H 1.0409, tabpfn 0.9955, table_tabpfn 1.0048, missforest 1.0428, table_missforest 1.0468, crossfit 1.0301, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 7 of 15 folds
  - table_tabpfn − H -0.0361 [-0.0540, -0.0182], by seed -0.0560, -0.0430, -0.0094 -> better
  - table_tabpfn − tabpfn +0.0093 [-0.0031, +0.0217], by seed -0.0012, +0.0043, +0.0249 -> none
  - table_missforest − H +0.0058 [-0.0072, +0.0189], by seed +0.0070, -0.0074, +0.0179 -> none
  - crossfit − table_tabpfn +0.0254 [+0.0071, +0.0436], by seed +0.0397, +0.0121, +0.0243 -> worse
  - H − tabpfn +0.0455 [+0.0296, +0.0613], by seed +0.0547, +0.0473, +0.0344 -> worse
  - H − bar +0.0409 [+0.0270, +0.0548], by seed +0.0496, +0.0402, +0.0329 -> worse
  - tabpfn − bar -0.0045 [-0.0120, +0.0029], by seed -0.0051, -0.0071, -0.0015 -> none
  - table_tabpfn − bar +0.0048 [-0.0066, +0.0161], by seed -0.0064, -0.0028, +0.0235 -> none
- `cmc_20nan` (E198): H 0.8916, tabpfn 0.8924, table_tabpfn 0.8895, missforest 0.9762, table_missforest 0.8887, crossfit 0.8871, bar 0.9612; bar's best by run ['hgb']; cross-fit picked missForest on 5 of 15 folds
  - table_tabpfn − H -0.0021 [-0.0248, +0.0205], by seed -0.0062, -0.0072, +0.0070 -> none
  - table_tabpfn − tabpfn -0.0029 [-0.0103, +0.0045], by seed -0.0027, -0.0025, -0.0034 -> none
  - table_missforest − H -0.0030 [-0.0056, -0.0003], by seed -0.0038, -0.0027, -0.0024 -> better
  - crossfit − table_tabpfn -0.0025 [-0.0130, +0.0081], by seed -0.0125, +0.0043, +0.0008 -> none
  - H − tabpfn -0.0007 [-0.0247, +0.0232], by seed +0.0035, +0.0046, -0.0104 -> none
  - H − bar -0.0695 [-0.0960, -0.0430], by seed -0.0875, -0.0665, -0.0546 -> better
  - tabpfn − bar -0.0688 [-0.0926, -0.0450], by seed -0.0910, -0.0711, -0.0442 -> better
  - table_tabpfn − bar -0.0716 [-0.0975, -0.0457], by seed -0.0937, -0.0736, -0.0476 -> better
- `cmc_40nan` (E198): H 0.9278, tabpfn 0.8992, table_tabpfn 0.9050, missforest 1.0299, table_missforest 0.9329, crossfit 0.9079, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 6 of 15 folds
  - table_tabpfn − H -0.0228 [-0.0423, -0.0032], by seed -0.0166, -0.0505, -0.0012 -> better
  - table_tabpfn − tabpfn +0.0058 [-0.0065, +0.0181], by seed +0.0033, -0.0002, +0.0143 -> none
  - table_missforest − H +0.0051 [-0.0086, +0.0189], by seed -0.0021, +0.0180, -0.0005 -> none
  - crossfit − table_tabpfn +0.0029 [-0.0011, +0.0068], by seed +0.0003, +0.0000, +0.0083 -> equivalent
  - H − tabpfn +0.0286 [+0.0072, +0.0500], by seed +0.0199, +0.0504, +0.0155 -> worse
  - H − bar -0.0722 [-0.0939, -0.0505], by seed -0.0788, -0.0550, -0.0828 -> better
  - tabpfn − bar -0.1008 [-0.1135, -0.0880], by seed -0.0987, -0.1054, -0.0983 -> better
  - table_tabpfn − bar -0.0950 [-0.1087, -0.0813], by seed -0.0954, -0.1055, -0.0840 -> better
- `cmc_60nan` (E198): H 0.9835, tabpfn 0.9409, table_tabpfn 0.9452, missforest 1.0591, table_missforest 0.9791, crossfit 0.9474, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 2 of 15 folds
  - table_tabpfn − H -0.0383 [-0.0575, -0.0190], by seed -0.0343, -0.0392, -0.0413 -> better
  - table_tabpfn − tabpfn +0.0043 [-0.0010, +0.0096], by seed +0.0081, +0.0030, +0.0018 -> none
  - table_missforest − H -0.0044 [-0.0089, +0.0002], by seed -0.0072, -0.0017, -0.0042 -> equivalent
  - crossfit − table_tabpfn +0.0022 [-0.0011, +0.0056], by seed +0.0040, +0.0027, +0.0000 -> equivalent
  - H − tabpfn +0.0426 [+0.0236, +0.0616], by seed +0.0425, +0.0423, +0.0430 -> worse
  - H − bar -0.0165 [-0.0347, +0.0016], by seed -0.0153, -0.0166, -0.0178 -> none
  - tabpfn − bar -0.0591 [-0.0670, -0.0512], by seed -0.0577, -0.0588, -0.0608 -> better
  - table_tabpfn − bar -0.0548 [-0.0644, -0.0453], by seed -0.0496, -0.0558, -0.0590 -> better
- `cmc_80nan` (E198): H 1.0318, tabpfn 0.9907, table_tabpfn 0.9996, missforest 1.0753, table_missforest 1.0283, crossfit 1.0068, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 6 of 15 folds
  - table_tabpfn − H -0.0322 [-0.0472, -0.0172], by seed -0.0366, -0.0298, -0.0301 -> better
  - table_tabpfn − tabpfn +0.0089 [+0.0003, +0.0175], by seed +0.0046, +0.0052, +0.0169 -> worse
  - table_missforest − H -0.0035 [-0.0131, +0.0061], by seed -0.0092, -0.0098, +0.0084 -> none
  - crossfit − table_tabpfn +0.0072 [-0.0023, +0.0167], by seed +0.0150, +0.0044, +0.0021 -> none
  - H − tabpfn +0.0411 [+0.0285, +0.0537], by seed +0.0412, +0.0351, +0.0470 -> worse
  - H − bar +0.0318 [+0.0198, +0.0438], by seed +0.0336, +0.0283, +0.0336 -> worse
  - tabpfn − bar -0.0093 [-0.0170, -0.0016], by seed -0.0076, -0.0068, -0.0134 -> better
  - table_tabpfn − bar -0.0004 [-0.0089, +0.0081], by seed -0.0031, -0.0015, +0.0034 -> equivalent
- `splice_20nan` (E200): H 0.8862, tabpfn 0.8647, table_tabpfn 0.8721, missforest 0.8419, table_missforest 0.8419, crossfit 0.8419, bar 0.8522; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 15 of 15 folds
  - table_tabpfn − H -0.0140 [-0.0214, -0.0066], by seed -0.0075, -0.0184, -0.0163 -> better
  - table_tabpfn − tabpfn +0.0074 [+0.0016, +0.0133], by seed +0.0135, +0.0051, +0.0037 -> worse
  - table_missforest − H -0.0443 [-0.0511, -0.0375], by seed -0.0485, -0.0407, -0.0438 -> better
  - crossfit − table_tabpfn -0.0303 [-0.0397, -0.0209], by seed -0.0410, -0.0223, -0.0275 -> better
  - H − tabpfn +0.0215 [+0.0170, +0.0260], by seed +0.0210, +0.0235, +0.0200 -> worse
  - H − bar +0.0340 [+0.0294, +0.0385], by seed +0.0379, +0.0329, +0.0311 -> worse
  - tabpfn − bar +0.0125 [+0.0069, +0.0181], by seed +0.0169, +0.0094, +0.0111 -> worse
  - table_tabpfn − bar +0.0199 [+0.0119, +0.0279], by seed +0.0304, +0.0145, +0.0149 -> worse
- `splice_40nan` (E200): H 0.9360, tabpfn 0.9221, table_tabpfn 0.9221, missforest 0.8994, table_missforest 0.8994, crossfit 0.9005, bar 0.9191; bar's best by run ['lgbm']; cross-fit picked missForest on 14 of 15 folds
  - table_tabpfn − H -0.0139 [-0.0201, -0.0077], by seed -0.0052, -0.0194, -0.0171 -> better
  - table_tabpfn − tabpfn -0.0001 [-0.0021, +0.0020], by seed -0.0016, +0.0015, +0.0000 -> equivalent
  - table_missforest − H -0.0366 [-0.0441, -0.0290], by seed -0.0316, -0.0394, -0.0386 -> better
  - crossfit − table_tabpfn -0.0216 [-0.0285, -0.0147], by seed -0.0264, -0.0169, -0.0215 -> better
  - H − tabpfn +0.0139 [+0.0073, +0.0204], by seed +0.0035, +0.0209, +0.0171 -> worse
  - H − bar +0.0169 [+0.0102, +0.0236], by seed +0.0061, +0.0237, +0.0210 -> worse
  - tabpfn − bar +0.0031 [+0.0004, +0.0058], by seed +0.0026, +0.0028, +0.0039 -> worse
  - table_tabpfn − bar +0.0030 [+0.0001, +0.0060], by seed +0.0010, +0.0042, +0.0039 -> worse
- `splice_60nan` (E200): H 0.9946, tabpfn 0.9708, table_tabpfn 0.9714, missforest 0.9771, table_missforest 0.9793, crossfit 0.9726, bar 0.9669; bar's best by run ['lgbm']; cross-fit picked missForest on 4 of 15 folds
  - table_tabpfn − H -0.0232 [-0.0318, -0.0147], by seed -0.0266, -0.0160, -0.0270 -> better
  - table_tabpfn − tabpfn +0.0006 [-0.0006, +0.0018], by seed +0.0000, +0.0017, +0.0000 -> equivalent
  - table_missforest − H -0.0153 [-0.0218, -0.0088], by seed -0.0192, -0.0073, -0.0194 -> better
  - crossfit − table_tabpfn +0.0012 [-0.0005, +0.0028], by seed +0.0018, +0.0000, +0.0017 -> equivalent
  - H − tabpfn +0.0238 [+0.0157, +0.0319], by seed +0.0266, +0.0177, +0.0270 -> worse
  - H − bar +0.0277 [+0.0205, +0.0350], by seed +0.0296, +0.0211, +0.0326 -> worse
  - tabpfn − bar +0.0039 [+0.0016, +0.0062], by seed +0.0029, +0.0033, +0.0055 -> worse
  - table_tabpfn − bar +0.0045 [+0.0019, +0.0071], by seed +0.0029, +0.0050, +0.0055 -> worse
- `splice_80nan` (E200): H 1.0190, tabpfn 0.9978, table_tabpfn 0.9978, missforest 1.0078, table_missforest 1.0119, crossfit 1.0012, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 5 of 15 folds
  - table_tabpfn − H -0.0212 [-0.0242, -0.0181], by seed -0.0231, -0.0214, -0.0190 -> better
  - table_tabpfn − tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - table_missforest − H -0.0071 [-0.0114, -0.0028], by seed -0.0087, -0.0072, -0.0055 -> better
  - crossfit − table_tabpfn +0.0034 [+0.0003, +0.0065], by seed +0.0011, +0.0025, +0.0066 -> worse
  - H − tabpfn +0.0212 [+0.0181, +0.0242], by seed +0.0231, +0.0214, +0.0190 -> worse
  - H − bar +0.0190 [+0.0163, +0.0217], by seed +0.0198, +0.0194, +0.0178 -> worse
  - tabpfn − bar -0.0022 [-0.0032, -0.0011], by seed -0.0033, -0.0020, -0.0011 -> better
  - table_tabpfn − bar -0.0022 [-0.0032, -0.0011], by seed -0.0033, -0.0020, -0.0011 -> better
- `churn_20nan` (E200): H 0.7681, tabpfn 0.7631, table_tabpfn 0.7635, missforest 0.7991, table_missforest 0.7682, crossfit 0.7637, bar 0.8050; bar's best by run ['lgbm']; cross-fit picked missForest on 2 of 15 folds
  - table_tabpfn − H -0.0045 [-0.0065, -0.0026], by seed -0.0056, -0.0043, -0.0037 -> better
  - table_tabpfn − tabpfn +0.0004 [-0.0004, +0.0012], by seed -0.0002, +0.0010, +0.0003 -> equivalent
  - table_missforest − H +0.0001 [-0.0001, +0.0004], by seed +0.0003, +0.0000, +0.0001 -> equivalent
  - crossfit − table_tabpfn +0.0001 [-0.0001, +0.0004], by seed +0.0000, +0.0001, +0.0004 -> equivalent
  - H − tabpfn +0.0049 [+0.0030, +0.0068], by seed +0.0054, +0.0054, +0.0041 -> worse
  - H − bar -0.0370 [-0.0430, -0.0309], by seed -0.0353, -0.0364, -0.0391 -> better
  - tabpfn − bar -0.0419 [-0.0472, -0.0366], by seed -0.0407, -0.0418, -0.0432 -> better
  - table_tabpfn − bar -0.0415 [-0.0468, -0.0361], by seed -0.0409, -0.0407, -0.0428 -> better
- `churn_40nan` (E200): H 0.8419, tabpfn 0.8336, table_tabpfn 0.8335, missforest 0.9189, table_missforest 0.8418, crossfit 0.8335, bar 0.8897; bar's best by run ['lgbm']; cross-fit picked missForest on 0 of 15 folds
  - table_tabpfn − H -0.0084 [-0.0114, -0.0055], by seed -0.0098, -0.0080, -0.0075 -> better
  - table_tabpfn − tabpfn -0.0001 [-0.0004, +0.0002], by seed -0.0004, +0.0002, -0.0002 -> equivalent
  - table_missforest − H -0.0001 [-0.0009, +0.0007], by seed -0.0009, +0.0006, +0.0000 -> equivalent
  - crossfit − table_tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0083 [+0.0053, +0.0113], by seed +0.0095, +0.0082, +0.0073 -> worse
  - H − bar -0.0478 [-0.0517, -0.0438], by seed -0.0501, -0.0453, -0.0478 -> better
  - tabpfn − bar -0.0561 [-0.0612, -0.0509], by seed -0.0596, -0.0535, -0.0551 -> better
  - table_tabpfn − bar -0.0562 [-0.0613, -0.0510], by seed -0.0599, -0.0533, -0.0553 -> better
- `churn_60nan` (E200): H 0.9100, tabpfn 0.8970, table_tabpfn 0.8964, missforest 1.0122, table_missforest 0.9101, crossfit 0.8980, bar 0.9705; bar's best by run ['lgbm']; cross-fit picked missForest on 1 of 15 folds
  - table_tabpfn − H -0.0135 [-0.0172, -0.0099], by seed -0.0169, -0.0110, -0.0127 -> better
  - table_tabpfn − tabpfn -0.0006 [-0.0012, -0.0000], by seed -0.0006, -0.0004, -0.0008 -> better
  - table_missforest − H +0.0001 [-0.0001, +0.0002], by seed +0.0000, +0.0000, +0.0002 -> equivalent
  - crossfit − table_tabpfn +0.0016 [-0.0018, +0.0050], by seed +0.0047, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0130 [+0.0097, +0.0163], by seed +0.0163, +0.0107, +0.0119 -> worse
  - H − bar -0.0605 [-0.0647, -0.0563], by seed -0.0571, -0.0635, -0.0609 -> better
  - tabpfn − bar -0.0735 [-0.0762, -0.0708], by seed -0.0734, -0.0742, -0.0729 -> better
  - table_tabpfn − bar -0.0741 [-0.0766, -0.0716], by seed -0.0740, -0.0745, -0.0737 -> better
- `churn_80nan` (E200): H 0.9816, tabpfn 0.9496, table_tabpfn 0.9495, missforest 1.0825, table_missforest 0.9813, crossfit 0.9495, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 0 of 15 folds
  - table_tabpfn − H -0.0321 [-0.0366, -0.0277], by seed -0.0334, -0.0248, -0.0382 -> better
  - table_tabpfn − tabpfn -0.0002 [-0.0003, +0.0000], by seed +0.0000, -0.0004, -0.0001 -> equivalent
  - table_missforest − H -0.0002 [-0.0025, +0.0020], by seed -0.0036, +0.0028, +0.0000 -> equivalent
  - crossfit − table_tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0320 [+0.0274, +0.0365], by seed +0.0334, +0.0244, +0.0381 -> worse
  - H − bar -0.0184 [-0.0227, -0.0141], by seed -0.0169, -0.0253, -0.0130 -> better
  - tabpfn − bar -0.0504 [-0.0514, -0.0493], by seed -0.0503, -0.0497, -0.0511 -> better
  - table_tabpfn − bar -0.0505 [-0.0515, -0.0495], by seed -0.0503, -0.0501, -0.0511 -> better

E201 PRIMARY `table_tabpfn` on 48 variants: worse than H on none, worse than TabPFN on ['tic-tac-toe_20nan', 'cmc_80nan', 'splice_20nan'] -> mixed
  (supported: none worse than H and at most 2 worse than TabPFN; refuted: 4 or more worse than H, or 6 or more worse than TabPFN; fold-pair t, seed agreement; margin 1% of the opponent's mean)

PRIMARY's pairs (better / equivalent / none / worse for the first of each pair):
  table_tabpfn − H:
    all (48): better 42 / equivalent 2 / none 4 / worse 0
    E197 (12): better 9 / equivalent 1 / none 2 / worse 0
    E198 (12): better 10 / equivalent 0 / none 2 / worse 0
    E200 (24): better 23 / equivalent 1 / none 0 / worse 0
    climate-model-simulation-crashes (4): better 3 / equivalent 1 / none 0 / worse 0
    mfeat-zernike (4): better 4 / equivalent 0 / none 0 / worse 0
    diabetes (4): better 4 / equivalent 0 / none 0 / worse 0
    steel-plates-fault (4): better 4 / equivalent 0 / none 0 / worse 0
    wdbc (4): better 4 / equivalent 0 / none 0 / worse 0
    wall-robot-navigation (4): better 4 / equivalent 0 / none 0 / worse 0
    segment (4): better 3 / equivalent 0 / none 1 / worse 0
    texture (4): better 3 / equivalent 1 / none 0 / worse 0
    tic-tac-toe (4): better 2 / equivalent 0 / none 2 / worse 0
    cmc (4): better 3 / equivalent 0 / none 1 / worse 0
    splice (4): better 4 / equivalent 0 / none 0 / worse 0
    churn (4): better 4 / equivalent 0 / none 0 / worse 0
    80nan (12): better 12 / equivalent 0 / none 0 / worse 0
  table_tabpfn − tabpfn:
    all (48): better 15 / equivalent 14 / none 16 / worse 3
    E197 (12): better 4 / equivalent 4 / none 3 / worse 1
    E198 (12): better 3 / equivalent 1 / none 7 / worse 1
    E200 (24): better 8 / equivalent 9 / none 6 / worse 1
    climate-model-simulation-crashes (4): better 1 / equivalent 3 / none 0 / worse 0
    mfeat-zernike (4): better 3 / equivalent 0 / none 1 / worse 0
    diabetes (4): better 0 / equivalent 2 / none 2 / worse 0
    steel-plates-fault (4): better 2 / equivalent 0 / none 2 / worse 0
    wdbc (4): better 1 / equivalent 1 / none 2 / worse 0
    wall-robot-navigation (4): better 3 / equivalent 1 / none 0 / worse 0
    segment (4): better 0 / equivalent 1 / none 3 / worse 0
    texture (4): better 4 / equivalent 0 / none 0 / worse 0
    tic-tac-toe (4): better 0 / equivalent 0 / none 3 / worse 1
    cmc (4): better 0 / equivalent 0 / none 3 / worse 1
    splice (4): better 0 / equivalent 3 / none 0 / worse 1
    churn (4): better 1 / equivalent 3 / none 0 / worse 0
    80nan (12): better 5 / equivalent 5 / none 1 / worse 1

SECONDARY, no call (better / equivalent / none / worse for the first of each pair):
  table_missforest − H:
    all (48): better 30 / equivalent 13 / none 5 / worse 0
    E197 (12): better 4 / equivalent 6 / none 2 / worse 0
    E198 (12): better 9 / equivalent 1 / none 2 / worse 0
    E200 (24): better 17 / equivalent 6 / none 1 / worse 0
    climate-model-simulation-crashes (4): better 0 / equivalent 3 / none 1 / worse 0
    mfeat-zernike (4): better 4 / equivalent 0 / none 0 / worse 0
    diabetes (4): better 4 / equivalent 0 / none 0 / worse 0
    steel-plates-fault (4): better 4 / equivalent 0 / none 0 / worse 0
    wdbc (4): better 3 / equivalent 0 / none 1 / worse 0
    wall-robot-navigation (4): better 4 / equivalent 0 / none 0 / worse 0
    segment (4): better 4 / equivalent 0 / none 0 / worse 0
    texture (4): better 2 / equivalent 2 / none 0 / worse 0
    tic-tac-toe (4): better 0 / equivalent 3 / none 1 / worse 0
    cmc (4): better 1 / equivalent 1 / none 2 / worse 0
    splice (4): better 4 / equivalent 0 / none 0 / worse 0
    churn (4): better 0 / equivalent 4 / none 0 / worse 0
    80nan (12): better 7 / equivalent 3 / none 2 / worse 0
  crossfit − table_tabpfn:
    all (48): better 4 / equivalent 27 / none 13 / worse 4
    E197 (12): better 0 / equivalent 7 / none 4 / worse 1
    E198 (12): better 1 / equivalent 5 / none 5 / worse 1
    E200 (24): better 3 / equivalent 15 / none 4 / worse 2
    climate-model-simulation-crashes (4): better 0 / equivalent 3 / none 1 / worse 0
    mfeat-zernike (4): better 1 / equivalent 2 / none 0 / worse 1
    diabetes (4): better 0 / equivalent 4 / none 0 / worse 0
    steel-plates-fault (4): better 0 / equivalent 3 / none 1 / worse 0
    wdbc (4): better 1 / equivalent 0 / none 3 / worse 0
    wall-robot-navigation (4): better 0 / equivalent 4 / none 0 / worse 0
    segment (4): better 0 / equivalent 1 / none 3 / worse 0
    texture (4): better 0 / equivalent 3 / none 0 / worse 1
    tic-tac-toe (4): better 0 / equivalent 0 / none 3 / worse 1
    cmc (4): better 0 / equivalent 2 / none 2 / worse 0
    splice (4): better 2 / equivalent 1 / none 0 / worse 1
    churn (4): better 0 / equivalent 4 / none 0 / worse 0
    80nan (12): better 1 / equivalent 7 / none 2 / worse 2
  H − tabpfn:
    all (48): better 3 / equivalent 1 / none 7 / worse 37
    E197 (12): better 0 / equivalent 1 / none 1 / worse 10
    E198 (12): better 0 / equivalent 0 / none 4 / worse 8
    E200 (24): better 3 / equivalent 0 / none 2 / worse 19
    climate-model-simulation-crashes (4): better 0 / equivalent 1 / none 0 / worse 3
    mfeat-zernike (4): better 0 / equivalent 0 / none 2 / worse 2
    diabetes (4): better 0 / equivalent 0 / none 0 / worse 4
    steel-plates-fault (4): better 0 / equivalent 0 / none 1 / worse 3
    wdbc (4): better 0 / equivalent 0 / none 0 / worse 4
    wall-robot-navigation (4): better 0 / equivalent 0 / none 0 / worse 4
    segment (4): better 0 / equivalent 0 / none 1 / worse 3
    texture (4): better 3 / equivalent 0 / none 1 / worse 0
    tic-tac-toe (4): better 0 / equivalent 0 / none 1 / worse 3
    cmc (4): better 0 / equivalent 0 / none 1 / worse 3
    splice (4): better 0 / equivalent 0 / none 0 / worse 4
    churn (4): better 0 / equivalent 0 / none 0 / worse 4
    80nan (12): better 1 / equivalent 0 / none 0 / worse 11

BESIDE, the untuned bar as the runs score it, no call (better / equivalent / none / worse for the first of each pair):
  H − bar:
    all (48): better 31 / equivalent 0 / none 4 / worse 13
    E197 (12): better 4 / equivalent 0 / none 1 / worse 7
    E198 (12): better 9 / equivalent 0 / none 2 / worse 1
    E200 (24): better 18 / equivalent 0 / none 1 / worse 5
    climate-model-simulation-crashes (4): better 0 / equivalent 0 / none 0 / worse 4
    mfeat-zernike (4): better 4 / equivalent 0 / none 0 / worse 0
    diabetes (4): better 2 / equivalent 0 / none 1 / worse 1
    steel-plates-fault (4): better 4 / equivalent 0 / none 0 / worse 0
    wdbc (4): better 4 / equivalent 0 / none 0 / worse 0
    wall-robot-navigation (4): better 2 / equivalent 0 / none 0 / worse 2
    segment (4): better 3 / equivalent 0 / none 1 / worse 0
    texture (4): better 4 / equivalent 0 / none 0 / worse 0
    tic-tac-toe (4): better 2 / equivalent 0 / none 1 / worse 1
    cmc (4): better 2 / equivalent 0 / none 1 / worse 1
    splice (4): better 0 / equivalent 0 / none 0 / worse 4
    churn (4): better 4 / equivalent 0 / none 0 / worse 0
    80nan (12): better 7 / equivalent 0 / none 0 / worse 5
  tabpfn − bar:
    all (48): better 39 / equivalent 0 / none 2 / worse 7
    E197 (12): better 7 / equivalent 0 / none 1 / worse 4
    E198 (12): better 11 / equivalent 0 / none 1 / worse 0
    E200 (24): better 21 / equivalent 0 / none 0 / worse 3
    climate-model-simulation-crashes (4): better 0 / equivalent 0 / none 0 / worse 4
    mfeat-zernike (4): better 4 / equivalent 0 / none 0 / worse 0
    diabetes (4): better 4 / equivalent 0 / none 0 / worse 0
    steel-plates-fault (4): better 4 / equivalent 0 / none 0 / worse 0
    wdbc (4): better 4 / equivalent 0 / none 0 / worse 0
    wall-robot-navigation (4): better 4 / equivalent 0 / none 0 / worse 0
    segment (4): better 3 / equivalent 0 / none 1 / worse 0
    texture (4): better 4 / equivalent 0 / none 0 / worse 0
    tic-tac-toe (4): better 3 / equivalent 0 / none 1 / worse 0
    cmc (4): better 4 / equivalent 0 / none 0 / worse 0
    splice (4): better 1 / equivalent 0 / none 0 / worse 3
    churn (4): better 4 / equivalent 0 / none 0 / worse 0
    80nan (12): better 10 / equivalent 0 / none 1 / worse 1
  table_tabpfn − bar:
    all (48): better 38 / equivalent 1 / none 2 / worse 7
    E197 (12): better 7 / equivalent 0 / none 1 / worse 4
    E198 (12): better 10 / equivalent 1 / none 1 / worse 0
    E200 (24): better 21 / equivalent 0 / none 0 / worse 3
    climate-model-simulation-crashes (4): better 0 / equivalent 0 / none 0 / worse 4
    mfeat-zernike (4): better 4 / equivalent 0 / none 0 / worse 0
    diabetes (4): better 4 / equivalent 0 / none 0 / worse 0
    steel-plates-fault (4): better 4 / equivalent 0 / none 0 / worse 0
    wdbc (4): better 4 / equivalent 0 / none 0 / worse 0
    wall-robot-navigation (4): better 4 / equivalent 0 / none 0 / worse 0
    segment (4): better 3 / equivalent 0 / none 1 / worse 0
    texture (4): better 4 / equivalent 0 / none 0 / worse 0
    tic-tac-toe (4): better 3 / equivalent 0 / none 1 / worse 0
    cmc (4): better 3 / equivalent 1 / none 0 / worse 0
    splice (4): better 1 / equivalent 0 / none 0 / worse 3
    churn (4): better 4 / equivalent 0 / none 0 / worse 0
    80nan (12): better 9 / equivalent 1 / none 1 / worse 1
```

## Store maintenance, 2026-12-05 (the user's words)

- **11:06–11:15 GMT-3, the missing mirrors ("va no 1").** The ten E201 runs that finished without their mirror copy (MLflow
  connection pool exhausted during the run), with their `best_fold`/`worst_fold` children and the other ten unmirrored
  runs of `classcond-score-2026-11-17`, `mimic-wide-steps-2026-11-14` and `sliced-checkpoint-2026-11-18`: 60 mirrors
  created in `TRIDENT/mirror/classification` and `imputation` by `src.training.mirroring.mirror_run_tree`, one call per
  root tree (21 trees), not `mirror_runs.py --apply` (which would also rewrite the 20,160 existing mirrors). A second dry
  run creates 0. One run stays unmirrored by design: an Optuna trial of 2026-09-28 (`pendigits`) whose parent is deleted.
- **11:24 GMT-3, 82 ghost runs closed ("encerre esses runs, estao fantasmas certo?").** Every active run still
  `RUNNING`: all parents, started 2026-10-29 to 2026-11-18 (46 `classcond-score-2026-11-17` on medusa1, 8+3
  `cls-ema-2026-11-02`, 3 `cls-ema-v2-2026-11-02`, 8 `sliced-checkpoint-2026-11-18`, 3 each of `hybrid-mechanisms-2026-10-29`,
  `hybrid-thesis-seeds-2026-11-10`, `mimic-hybrid-natural-2026-11-10`, `mimic-wide-steps-2026-11-14`, 2
  `mimic-wide-hybrid-2026-11-13`), none with a logged metric, no training process on either machine. Set `FAILED` (so
  no mirror, ADR 0006) with tag `closed_as_ghost`. Status counts of those studies' runs change accordingly; no read used them.
