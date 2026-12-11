#!/usr/bin/env bash
# E214's gorgona8 chain, seed 2694 (ticket imputation-protocol/101; seeds 4817 and 9236 run on medusa1 by
# wide_huber_nomao_chain.sh). Detached, from the checkout root, with the launch commit; it may start while E222 runs:
#   setsid nohup bash scripts/experiments/wide_huber_nomao_chain_gorgona8.sh <launch> > /dev/null 2>&1 < /dev/null &
# The host check (gorgona8) and the source freeze (the launch commit is in HEAD's history, since docs commits land on
# gorgona8 while it waits; always the paths in FROZEN equal it in the working tree), then it waits (a check every 5
# minutes) until the last line of E222's gorgona8 chain.log is its "chain end", E222's progress.log holds no "cell
# FAILED" without a later "cell done" of that cell (a rerun of it is the lead's, and needs the card), and the one card
# holds under 2,000 MiB (a nomao cell saw 20 GB of the 24 GB card, ticket 80). Then the freeze again, the store role
# (leader, so sqlite:///mlflow.db is the store to write; else MLFLOW_TRACKING_URI must be set), the runner's
# --selftest (units, deal, the data's hashes), a 20 s GPU memory logger to <state>/gpu_mem.log (stopped by <state>/STOPMEM, also when the
# chain exits early), one queue on card 0 (seed 2694: SQ then HU at 20nan, then at 40nan), then the report's
# --checks --partial (this machine's cells and any copy of medusa1's). No score is read here; no timer. A STOP file in
# this study's state stops the wait, and the queue between cells.
set -u
LAUNCH=$1
export TZ=America/Sao_Paulo
S=/scratch2/diogoneiss/trident-2026-12-10-wide-huber-nomao
E222_LOG=/scratch2/diogoneiss/trident-2026-12-10-gas-drift-h/chain.log
E222_PROGRESS=/scratch2/diogoneiss/trident-2026-12-10-gas-drift-h/progress.log
[ "$(hostname)" = gorgona8 ] || { echo "E214's seed 2694 runs on gorgona8, not on $(hostname)" >&2; exit 1; }
mkdir -p "$S"
L=$S/chain.log
log() { echo "$(date '+%F %T %z') gorgona8: $*" >> "$L"; }
Q=scripts/experiments/c15_queue.sh
RUNNER=scripts/experiments/wide_huber_run.py
REPORT=scripts/experiments/wide_huber_report.py
PY="uv run --python 3.11 python -B"
export WIDE_HUBER_TABLE=nomao QUEUE_STATE=$S QUEUE_RUNNER=$RUNNER QUEUE_THREADS=16

FROZEN="src train.py datasets pyproject.toml uv.lock $RUNNER $Q"
# working tree against the launch commit: catches a pull, a Windows sync and an uncommitted edit alike
frozen() { git merge-base --is-ancestor "$LAUNCH" HEAD && git diff --quiet "$LAUNCH" -- $FROZEN; }
frozen || { log "source freeze FAILED: $LAUNCH not in HEAD's history or $FROZEN differ from it; nothing launched"; exit 1; }

# E222 shares the card: its chain must have ended (its last line, so a relaunch of it that appended counts as running)
# with no failed cell left unrerun; WHY says what it waits for, logged when it changes
ready() {
  tail -n 1 "$E222_LOG" 2>/dev/null | grep -q 'gorgona8: chain end$' || { WHY="E222's chain on gorgona8 has not ended"; return 1; }
  FAILED=$(awk '/ cell FAILED /{f[$NF]=1} / cell done /{delete f[$NF]} END{for (c in f) print c}' "$E222_PROGRESS" 2>/dev/null | sort | paste -sd ' ')
  [ -z "$FAILED" ] || { WHY="E222's chain ended with cells FAILED and not rerun ($FAILED): the lead reruns them (this wait ends on their cell done) or touches STOP"; return 1; }
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$(echo "$MEM" | grep -Ec '^[0-9]+$')" = 1 ] && [ "$MEM" -lt 2000 ] || { WHY="the card not under 2,000 MiB"; return 1; }
}
WHY= LAST=
until ready; do
  [ -f "$S/STOP" ] && { log "STOP file while waiting; nothing launched"; exit 0; }
  [ "$WHY" != "$LAST" ] && log "waiting: $WHY (E222's last line: $(tail -n 1 "$E222_LOG" 2>/dev/null | cut -c1-80); card $(echo $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)) MiB)"
  LAST=$WHY
  sleep 300
done
frozen || { log "source freeze FAILED after the wait: $LAUNCH not in HEAD's history or $FROZEN differ from it; nothing launched"; exit 1; }
# the store this chain writes: the leader's own (sync/role.json, as ~/.bashrc reads it), or the leader's server
grep -q '"role": "leader"' sync/role.json || [ -n "${MLFLOW_TRACKING_URI:-}" ] || { log "gorgona8 is not the leader (sync/role.json) and MLFLOW_TRACKING_URI is empty; nothing launched"; exit 1; }
if ! $PY $RUNNER --selftest > "$S/selftest.out" 2> "$S/selftest.err"; then log "runner --selftest FAILED, see $S/selftest.err; nothing launched"; exit 1; fi
log "E222's chain ended; source freeze at $(git rev-parse --short HEAD) against $LAUNCH and runner --selftest passed"
log "GPU memory used before the queue (MiB): $MEM"

rm -f "$S/STOPMEM"
# in a subshell, so the chain's bare ``wait`` never waits for it
(setsid nohup bash -c "until [ -f $S/STOPMEM ]; do echo \"\$(date '+%F %T %z') \$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')\" >> $S/gpu_mem.log; sleep 20; done" > /dev/null 2>&1 < /dev/null &)
trap 'touch "$S/STOPMEM"' EXIT

counts() { echo "$(grep -c 'cell done' "$S/progress.log" 2>/dev/null) done, $(grep -c 'cell FAILED' "$S/progress.log" 2>/dev/null) failed"; }
log "queue 1 starts on card 0 (seed 2694), $QUEUE_THREADS threads a cell"
CUDA_VISIBLE_DEVICES=0 bash $Q 1 1 > /dev/null 2>&1 &
wait
log "queue ended: $(counts)"
CUDA_VISIBLE_DEVICES= $PY $REPORT --checks --partial > "$S/checks.out" 2> "$S/checks.err"
log "--checks --partial exit $? ($S/checks.out; gorgona8's cells and any copy of medusa1's)"
frozen && log "source freeze still holds at the end" || log "source freeze FAILED at the end: $FROZEN differ from $LAUNCH (cells already run stand; the note says so)"
log "chain end"
