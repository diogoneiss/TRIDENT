#!/usr/bin/env bash
# E222's gorgona8 chain, seed 7's four cells (ticket imputation-protocol/109; plan 2026-12-09-h-replication, step 2,
# item 1; seed 13 runs on medusa1 by gas_drift_h_chain.sh). Detached, from the checkout root, with the launch commit,
# once E219's chain has ended:
#   setsid nohup bash scripts/experiments/gas_drift_h_chain_gorgona8.sh <launch> > /dev/null 2>&1 < /dev/null &
# It refuses unless the host is gorgona8, the last line of E219's chain.log is its "chain end" and the one card holds
# under 2,000 MiB. Then the source freeze (the launch commit is in HEAD's history, on a first start too, since docs
# commits may land on gorgona8 before it starts; always the paths in FROZEN equal it in the working tree), the runner's
# --selftest, a 20 s GPU memory logger to <state>/gpu_mem.log (stopped by <state>/STOPMEM, also when the chain exits
# early), then two rounds on card 0, two cells each as E219's were (queues 1 and 2: 20 and 40nan; then 3 and 4: 60 and
# 80nan), the freeze checked before each, round 2 only once round 1's two cells are finished and the report's
# --checks --partial passes on 2 to 4 of gorgona8's cells (as E219 gated its gas-drift rounds), then the report's
# --checks --partial (gorgona8's own cells and any copy of medusa1's) and --gate. No score is read here; no timer. A STOP file in this study's state stops the queues between
# cells.
set -u
LAUNCH=$1
export TZ=America/Sao_Paulo
S=/scratch2/diogoneiss/trident-2026-12-10-gas-drift-h
E219_LOG=/scratch2/diogoneiss/trident-2026-12-10-h-sentinels/chain.log
[ "$(hostname)" = gorgona8 ] || { echo "E222's seed 7 runs on gorgona8, not on $(hostname)" >&2; exit 1; }
mkdir -p "$S"
L=$S/chain.log
log() { echo "$(date '+%F %T %z') gorgona8: $*" >> "$L"; }
Q=scripts/experiments/c15_queue.sh
RUNNER=scripts/experiments/gas_drift_h_run.py
REPORT=scripts/experiments/gas_drift_h_report.py
PY="uv run --python 3.11 python -B"
export QUEUE_STATE=$S QUEUE_RUNNER=$RUNNER QUEUE_THREADS=2

# E219 shares the card: its chain must have ended (its last line, so a relaunch of it that appended counts as running)
tail -n 1 "$E219_LOG" 2>/dev/null | grep -q 'gorgona8: chain end$' || { log "E219's chain has not ended (last line of $E219_LOG is not its chain end); nothing launched"; exit 1; }
FROZEN="src train.py datasets pyproject.toml uv.lock $RUNNER scripts/experiments/h_sentinel_run.py scripts/experiments/wide_table_run.py $Q"
# working tree against the launch commit: catches a pull, a Windows sync and an uncommitted edit alike
frozen() { git diff --quiet "$LAUNCH" -- $FROZEN; }
# first start or relaunch alike: it starts hours after the launch commit, on the checkout the lead commits notes on
git merge-base --is-ancestor "$LAUNCH" HEAD || { log "source freeze FAILED: $LAUNCH is not in HEAD's history; nothing launched"; exit 1; }
frozen || { log "source freeze FAILED: $FROZEN differ from $LAUNCH; nothing launched"; exit 1; }
if ! $PY $RUNNER --selftest > "$S/selftest.out" 2> "$S/selftest.err"; then log "runner --selftest FAILED, see $S/selftest.err; nothing launched"; exit 1; fi
log "E219's chain ended; source freeze at $(git rev-parse --short HEAD) against $LAUNCH and runner --selftest passed"
MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
log "GPU memory used before the queues (MiB): $(echo $MEM)"
[ "$(echo "$MEM" | grep -Ec '^[0-9]+$')" = 1 ] || { log "nvidia-smi gave no reading of one card; nothing launched"; exit 1; }
# two gas-drift cells peaked at 22,099 and 22,103 MiB of 24,564 in E219's rounds: the card must be near empty
[ "$MEM" -lt 2000 ] || { log "the card holds $MEM MiB, not under 2,000: no room for two gas-drift cells; nothing launched"; exit 1; }

rm -f "$S/STOPMEM"
# in a subshell, so the chain's bare ``wait`` never waits for it
(setsid nohup bash -c "until [ -f $S/STOPMEM ]; do echo \"\$(date '+%F %T %z') \$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')\" >> $S/gpu_mem.log; sleep 20; done" > /dev/null 2>&1 < /dev/null &)
trap 'touch "$S/STOPMEM"' EXIT

counts() { echo "$(grep -c 'cell done' "$S/progress.log" 2>/dev/null) done, $(grep -c 'cell FAILED' "$S/progress.log" 2>/dev/null) failed"; }
for round in "1 2" "3 4"; do
  if [ "$round" = "3 4" ]; then
    # as E219 gated its gas-drift rounds: round 2 only once round 1's two cells are finished and pass the checks
    # (gorgona8's count only; a failed check on a copied medusa1 cell holds round 2 too, and a relaunch resumes)
    left=$(for q in 1 2; do $PY $RUNNER --todo $q 4 || echo "todo $q failed"; done)
    CUDA_VISIBLE_DEVICES= $PY $REPORT --checks --partial > "$S/checks_round1.out" 2> "$S/checks_round1.err"
    checked=$?
    if [ -n "$left" ] || [ $checked -ne 0 ] || ! grep -Eq "^checks passed: [0-9]+ cells \(\{'gorgona8': [2-4]," "$S/checks_round1.out"; then
      log "round 1 cells left ($(echo -n "$left" | grep -c .)), or --checks --partial exit $checked or not on 2 to 4 gorgona8 cells (see $S/checks_round1.out and .err); queues 3 4 not launched"
      break
    fi
    log "--checks --partial passed on gorgona8's $(grep -Eo "'gorgona8': [0-9]+" "$S/checks_round1.out" | cut -d' ' -f2) cells; round 2"
  fi
  frozen || { log "source freeze FAILED before queues $round: $FROZEN differ from $LAUNCH; stopped"; break; }
  log "queues $round start (one seed-7 cell each, both on card 0, $QUEUE_THREADS threads a cell)"
  for q in $round; do CUDA_VISIBLE_DEVICES=0 bash $Q $q 4 > /dev/null 2>&1 & done
  wait
  log "queues $round ended: $(counts)"
done
CUDA_VISIBLE_DEVICES= $PY $REPORT --checks --partial > "$S/checks.out" 2> "$S/checks.err"
log "--checks --partial exit $? ($S/checks.out; gorgona8's cells and any copy of medusa1's, and the store)"
CUDA_VISIBLE_DEVICES= $PY $REPORT --gate > "$S/gate.out" 2> "$S/gate.err"
log "--gate exit $? ($S/gate.out; informational)"
frozen && log "source freeze still holds at the end" || log "source freeze FAILED at the end: $FROZEN differ from $LAUNCH (cells already run stand; the note says so)"
log "chain end"
