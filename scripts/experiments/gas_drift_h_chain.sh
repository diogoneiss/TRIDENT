#!/usr/bin/env bash
# E222's medusa1 chain, seed 13's four cells (ticket imputation-protocol/109; plan 2026-12-09-h-replication, step 2,
# item 1; seed 7 runs on gorgona8 by gas_drift_h_chain_gorgona8.sh). Detached, from a login shell (for
# MLFLOW_TRACKING_URI), with the launch commit:
#   setsid nohup bash -lc 'cd /scratch/diogoneiss/TRIDENT && bash scripts/experiments/gas_drift_h_chain.sh <launch>' > /dev/null 2>&1 < /dev/null &
# The host check (hostname medusa), the source freeze (on a first start HEAD is the launch commit; on a relaunch, to
# rerun a failed cell, the launch commit is in HEAD's history; always the paths in FROZEN equal it in the working tree,
# the runner and the frozen runners it imports included), the runner's --selftest, the memory check (each card at most
# 16,000 MiB used, so an 11 GB gas-drift cell fits beside E221's cells and other users'), a 20 s GPU memory logger to
# <state>/gpu_mem.log (stopped by <state>/STOPMEM, also when the chain exits early), then two queues, 1 on card 0 and 2
# on card 1, two seed-13 cells each, one gas-drift cell a card at a time, then the report's --checks and --gate (seed
# 13's cells; gorgona8 checks them again after the copy). No smoke beyond --selftest: the lead checks the first
# finished cells by hand (ticket 109).
# No score is read here; no timer. A STOP file in this study's state directory stops both queues between cells.
set -u
LAUNCH=$1
export TZ=America/Sao_Paulo
S=/scratch/diogoneiss/trident-2026-12-10-gas-drift-h
[ "$(hostname)" = medusa ] || { echo "E222 runs on medusa1 (hostname medusa), not on $(hostname)" >&2; exit 1; }
mkdir -p "$S"
L=$S/chain.log
log() { echo "$(date '+%F %T %z') medusa1: $*" >> "$L"; }
Q=scripts/experiments/c15_queue.sh
RUNNER=scripts/experiments/gas_drift_h_run.py
REPORT=scripts/experiments/gas_drift_h_report.py
PY="uv run --python 3.11 python -B"
export QUEUE_STATE=$S QUEUE_RUNNER=$RUNNER QUEUE_THREADS=8

FROZEN="src train.py datasets pyproject.toml uv.lock $RUNNER scripts/experiments/h_sentinel_run.py scripts/experiments/wide_table_run.py $Q"
# working tree against the launch commit: catches a pull, a Windows sync and an uncommitted edit alike
frozen() { git diff --quiet "$LAUNCH" -- $FROZEN; }
if [ -f "$S/progress.log" ]; then
  git merge-base --is-ancestor "$LAUNCH" HEAD || { log "relaunch: $LAUNCH is not in HEAD's history; nothing launched"; exit 1; }
elif [ "$(git rev-parse HEAD)" != "$(git rev-parse "$LAUNCH")" ]; then
  log "source freeze FAILED: HEAD $(git rev-parse --short HEAD), launch $LAUNCH; nothing launched"; exit 1
fi
frozen || { log "source freeze FAILED: $FROZEN differ from $LAUNCH; nothing launched"; exit 1; }
[ -n "${MLFLOW_TRACKING_URI:-}" ] || { log "MLFLOW_TRACKING_URI empty: run from a login shell; nothing launched"; exit 1; }
if ! $PY $RUNNER --selftest > "$S/selftest.out" 2> "$S/selftest.err"; then log "runner --selftest FAILED, see $S/selftest.err; nothing launched"; exit 1; fi
log "source freeze at $(git rev-parse --short HEAD) against $LAUNCH and runner --selftest passed"
MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
log "GPU memory used before the queues (MiB, card 0 then card 1): $(echo $MEM)"
[ "$(echo "$MEM" | grep -Ec '^[0-9]+$')" = 2 ] || { log "nvidia-smi gave no reading of two cards; nothing launched"; exit 1; }
for used in $MEM; do
  [ "$used" -le 16000 ] || { log "a card holds $used MiB, over 16,000: no room for a gas-drift cell; nothing launched"; exit 1; }
done

rm -f "$S/STOPMEM"
# in a subshell, so the chain's bare ``wait`` never waits for it
(setsid nohup bash -c "until [ -f $S/STOPMEM ]; do echo \"\$(date '+%F %T %z') \$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')\" >> $S/gpu_mem.log; sleep 20; done" > /dev/null 2>&1 < /dev/null &)
trap 'touch "$S/STOPMEM"' EXIT

counts() { echo "$(grep -c 'cell done' "$S/progress.log" 2>/dev/null) done, $(grep -c 'cell FAILED' "$S/progress.log" 2>/dev/null) failed"; }
log "queues 1 and 2 start, 1 on card 0, 2 on card 1, $QUEUE_THREADS threads a cell"
for q in 1 2; do CUDA_VISIBLE_DEVICES=$(( q - 1 )) bash $Q $q 2 > /dev/null 2>&1 & done
wait
log "queues ended: $(counts)"
CUDA_VISIBLE_DEVICES= $PY $REPORT --checks > "$S/checks.out" 2> "$S/checks.err"
log "--checks exit $? ($S/checks.out; seed 13's cells, whose recorded run is on this disk)"
CUDA_VISIBLE_DEVICES= $PY $REPORT --gate > "$S/gate.out" 2> "$S/gate.err"
log "--gate exit $? ($S/gate.out; informational)"
frozen && log "source freeze still holds at the end" || log "source freeze FAILED at the end: $FROZEN differ from $LAUNCH (cells already run stand; the note says so)"
log "chain end"
