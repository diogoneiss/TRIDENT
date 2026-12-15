#!/usr/bin/env bash
# E214's medusa1 chain, seeds 4817 and 9236 (ticket imputation-protocol/101; seed 2694 runs on gorgona8 by
# wide_huber_nomao_chain_gorgona8.sh). Detached, from a login shell (for MLFLOW_TRACKING_URI), with the launch commit:
#   setsid nohup bash -lc 'cd /scratch/diogoneiss/TRIDENT && bash scripts/experiments/wide_huber_nomao_chain.sh <launch>' > /dev/null 2>&1 < /dev/null &
# The host check (hostname medusa), the source freeze (on a first start HEAD is the launch commit; on a relaunch, to
# rerun a failed cell, the launch commit is in HEAD's history; always the paths in FROZEN equal it in the working
# tree), then it waits (a check every 5 minutes) until the last line of E222's medusa1 chain.log is its "chain end"
# and each card holds at most 8,000 MiB (a nomao cell peaked at 20.7 GB of 32.6, ticket 80). Then the freeze again,
# the runner's --selftest (units, deal, the data's hashes), a 20 s GPU memory logger to <state>/gpu_mem.log (stopped
# by <state>/STOPMEM, also when the chain exits early), two queues, 1 on card 0 (seed 4817) and 2 on card 1 (seed
# 9236), one cell a card, each unit SQ then HU, 20nan then 40nan, then the report's --checks --partial (this machine's
# cells). No smoke: the lead checks the first finished cells by hand (ticket 101).
# No score is read here; no timer. A STOP file in this study's state directory stops the wait, and both queues
# between cells.
set -u
LAUNCH=$1
export TZ=America/Sao_Paulo
S=/scratch/diogoneiss/trident-2026-12-10-wide-huber-nomao
E222_LOG=/scratch/diogoneiss/trident-2026-12-10-gas-drift-h/chain.log
[ "$(hostname)" = medusa ] || { echo "E214's seeds 4817 and 9236 run on medusa1 (hostname medusa), not on $(hostname)" >&2; exit 1; }
mkdir -p "$S"
L=$S/chain.log
log() { echo "$(date '+%F %T %z') medusa1: $*" >> "$L"; }
Q=scripts/experiments/c15_queue.sh
RUNNER=scripts/experiments/wide_huber_run.py
REPORT=scripts/experiments/wide_huber_report.py
PY="uv run --python 3.11 python -B"
export WIDE_HUBER_TABLE=nomao QUEUE_STATE=$S QUEUE_RUNNER=$RUNNER QUEUE_THREADS=16

FROZEN="src train.py datasets pyproject.toml uv.lock $RUNNER $Q"
# working tree against the launch commit: catches a pull, a Windows sync and an uncommitted edit alike
frozen() { git diff --quiet "$LAUNCH" -- $FROZEN; }
if [ -f "$S/progress.log" ]; then
  git merge-base --is-ancestor "$LAUNCH" HEAD || { log "relaunch: $LAUNCH is not in HEAD's history; nothing launched"; exit 1; }
elif [ "$(git rev-parse HEAD)" != "$(git rev-parse "$LAUNCH")" ]; then
  log "source freeze FAILED: HEAD $(git rev-parse --short HEAD), launch $LAUNCH; nothing launched"; exit 1
fi
frozen || { log "source freeze FAILED: $FROZEN differ from $LAUNCH; nothing launched"; exit 1; }
[ -n "${MLFLOW_TRACKING_URI:-}" ] || { log "MLFLOW_TRACKING_URI empty: run from a login shell; nothing launched"; exit 1; }

# E222 must have ended (its last line, so a relaunch of it that appended counts as running) and both cards have room
ready() {
  tail -n 1 "$E222_LOG" 2>/dev/null | grep -q 'medusa1: chain end$' || return 1
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$(echo "$MEM" | grep -Ec '^[0-9]+$')" = 2 ] || return 1
  for used in $MEM; do [ "$used" -le 8000 ] || return 1; done
}
waited=0
until ready; do
  [ -f "$S/STOP" ] && { log "STOP file while waiting; nothing launched"; exit 0; }
  [ $waited = 0 ] && log "waiting for E222's chain end on medusa1 and each card at most 8,000 MiB (now: $(tail -n 1 "$E222_LOG" 2>/dev/null | cut -c1-80); $(echo $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)) MiB)"
  waited=1
  sleep 300
done
frozen || { log "source freeze FAILED after the wait: $FROZEN differ from $LAUNCH; nothing launched"; exit 1; }
if ! $PY $RUNNER --selftest > "$S/selftest.out" 2> "$S/selftest.err"; then log "runner --selftest FAILED, see $S/selftest.err; nothing launched"; exit 1; fi
log "E222's chain ended; source freeze at $(git rev-parse --short HEAD) against $LAUNCH and runner --selftest passed"
log "GPU memory used before the queues (MiB, card 0 then card 1): $(echo $MEM)"

rm -f "$S/STOPMEM"
# in a subshell, so the chain's bare ``wait`` never waits for it
(setsid nohup bash -c "until [ -f $S/STOPMEM ]; do echo \"\$(date '+%F %T %z') \$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')\" >> $S/gpu_mem.log; sleep 20; done" > /dev/null 2>&1 < /dev/null &)
trap 'touch "$S/STOPMEM"' EXIT

counts() { echo "$(grep -c 'cell done' "$S/progress.log" 2>/dev/null) done, $(grep -c 'cell FAILED' "$S/progress.log" 2>/dev/null) failed"; }
log "queues 1 and 2 start, 1 on card 0 (seed 4817), 2 on card 1 (seed 9236), $QUEUE_THREADS threads a cell"
for q in 1 2; do CUDA_VISIBLE_DEVICES=$(( q - 1 )) bash $Q $q 2 > /dev/null 2>&1 & done
wait
log "queues ended: $(counts)"
CUDA_VISIBLE_DEVICES= $PY $REPORT --checks --partial > "$S/checks.out" 2> "$S/checks.err"
log "--checks --partial exit $? ($S/checks.out; this machine's cells)"
frozen && log "source freeze still holds at the end" || log "source freeze FAILED at the end: $FROZEN differ from $LAUNCH (cells already run stand; the note says so)"
log "chain end"
