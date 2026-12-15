#!/usr/bin/env bash
# E219's chain (ticket imputation-protocol/106; plan 2026-12-09-h-replication, step 1d). One per machine, detached, from
# the checkout root, with the launch commit (medusa1 from a login shell, for MLFLOW_TRACKING_URI):
#   gorgona8: setsid nohup bash scripts/experiments/h_sentinel_chain.sh gorgona8 <launch> > /dev/null 2>&1 < /dev/null &
#   medusa1:  setsid nohup bash -lc 'cd /scratch/diogoneiss/TRIDENT && bash scripts/experiments/h_sentinel_chain.sh medusa1 <launch>' > /dev/null 2>&1 < /dev/null &
# Both: the source freeze (on a first start HEAD is the launch commit; on a relaunch, to rerun a failed cell, the launch
# commit is in HEAD's history; always the paths in FROZEN equal it in the working tree), the runner's --selftest, a 20 s
# GPU memory logger to <state>/gpu_mem.log (stopped by <state>/STOPMEM, also when the chain exits early).
# gorgona8: queues 1 to 4 (E197's tables, the smoke role), then gas-drift only if queues 1 to 4 left nothing to do and
# `h_sentinel_report.py --checks --partial` passed with 12 to 16 of gorgona8's cells (12 on a first launch; more on a
# relaunch once gas-drift cells exist); --gate is run there too and does not block. gas-drift
# runs in two rounds, queues 5 and 6 (20 and 40nan) then 7 and 8 (60 and 80nan), the freeze checked before each.
# medusa1: queues 1 to 4, two per card, then --checks and --gate (the store left to gorgona8's checks).
# No score is read here; no timer. A STOP file in the state directory stops every queue between cells (c15_queue.sh).
set -u
M=$1; LAUNCH=$2
export TZ=America/Sao_Paulo
if [ "$(hostname)" = gorgona8 ]; then H=gorgona8; else H=medusa1; fi  # the runner's MACHINE
[ "$M" = "$H" ] || { echo "this is $H, not $M" >&2; exit 1; }
if [ "$M" = gorgona8 ]; then R=/scratch2/diogoneiss; else R=/scratch/diogoneiss; fi
S=$R/trident-2026-12-10-h-sentinels
mkdir -p "$S"
L=$S/chain.log
log() { echo "$(date '+%F %T %z') $M: $*" >> "$L"; }
Q=scripts/experiments/c15_queue.sh
RUNNER=scripts/experiments/h_sentinel_run.py
REPORT=scripts/experiments/h_sentinel_report.py
PY="uv run --python 3.11 python -B"
export QUEUE_STATE=$S QUEUE_RUNNER=$RUNNER QUEUE_THREADS=2

FROZEN="src train.py datasets pyproject.toml uv.lock $RUNNER $Q"
# working tree against the launch commit: catches a pull, a Windows sync and an uncommitted edit alike
frozen() { git diff --quiet "$LAUNCH" -- $FROZEN; }
if [ -f "$S/progress.log" ]; then
  git merge-base --is-ancestor "$LAUNCH" HEAD || { log "relaunch: $LAUNCH is not in HEAD's history; nothing launched"; exit 1; }
elif [ "$(git rev-parse HEAD)" != "$(git rev-parse "$LAUNCH")" ]; then
  log "source freeze FAILED: HEAD $(git rev-parse --short HEAD), launch $LAUNCH; nothing launched"; exit 1
fi
frozen || { log "source freeze FAILED: $FROZEN differ from $LAUNCH; nothing launched"; exit 1; }
if [ "$M" = medusa1 ] && [ -z "${MLFLOW_TRACKING_URI:-}" ]; then log "MLFLOW_TRACKING_URI empty: run from a login shell; nothing launched"; exit 1; fi
if ! $PY $RUNNER --selftest > "$S/selftest.out" 2> "$S/selftest.err"; then log "runner --selftest FAILED, see $S/selftest.err; nothing launched"; exit 1; fi
log "source freeze at $(git rev-parse --short HEAD) against $LAUNCH and runner --selftest passed"

rm -f "$S/STOPMEM"
# in a subshell, so the chain's bare ``wait`` never waits for it
(setsid nohup bash -c "until [ -f $S/STOPMEM ]; do echo \"\$(date '+%F %T %z') \$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')\" >> $S/gpu_mem.log; sleep 20; done" > /dev/null 2>&1 < /dev/null &)
trap 'touch "$S/STOPMEM"' EXIT

counts() { echo "$(grep -c 'cell done' "$S/progress.log" 2>/dev/null) done, $(grep -c 'cell FAILED' "$S/progress.log" 2>/dev/null) failed"; }
if [ "$M" = gorgona8 ]; then
  log "queues 1 to 4 start (E197's tables, seed 6237)"
  for q in 1 2 3 4; do CUDA_VISIBLE_DEVICES=0 bash $Q $q 8 > /dev/null 2>&1 & done
  wait
  left=$(for q in 1 2 3 4; do $PY $RUNNER --todo $q 8 || echo "todo $q FAILED"; done)
  log "queues 1 to 4 ended: $(counts); cells left (or todo failures): $(echo -n "$left" | grep -c .)"
  CUDA_VISIBLE_DEVICES= $PY $REPORT --gate > "$S/gate_small.out" 2> "$S/gate_small.err"
  log "--gate on the finished cells exit $? (noted, not blocking; $S/gate_small.out)"
  CUDA_VISIBLE_DEVICES= $PY $REPORT --checks --partial > "$S/checks_small.out" 2> "$S/checks_small.err"
  checked=$?
  if [ -n "$left" ]; then
    log "cells left in queues 1 to 4: $(echo $left); gas-drift not launched"
  elif [ $checked -ne 0 ] || ! grep -Eq "^checks passed: [0-9]+ cells \(\{'gorgona8': 1[2-6]," "$S/checks_small.out"; then
    log "--checks --partial exit $checked or not on 12 to 16 gorgona8 cells (see $S/checks_small.out and .err); gas-drift not launched"
  else
    log "--checks --partial passed on gorgona8's $(grep -Eo "'gorgona8': [0-9]+" "$S/checks_small.out" | cut -d' ' -f2) cells; gas-drift starts"
    for round in "5 6" "7 8"; do
      frozen || { log "source freeze FAILED before gas-drift queues $round: $FROZEN differ from $LAUNCH; stopped"; break; }
      log "gas-drift queues $round start (one cell each, both on card 0)"
      for q in $round; do CUDA_VISIBLE_DEVICES=0 bash $Q $q 8 > /dev/null 2>&1 & done
      wait
      log "gas-drift queues $round ended: $(counts)"
    done
  fi
else
  log "queues 1 to 4 start, 1 and 3 on card 0, 2 and 4 on card 1"
  for q in 1 2 3 4; do CUDA_VISIBLE_DEVICES=$(( (q + 1) % 2 )) bash $Q $q 4 > /dev/null 2>&1 & done
  wait
  log "queues ended: $(counts)"
  CUDA_VISIBLE_DEVICES= $PY $REPORT --checks > "$S/checks.out" 2> "$S/checks.err"
  log "--checks exit $? ($S/checks.out)"
  CUDA_VISIBLE_DEVICES= $PY $REPORT --gate > "$S/gate.out" 2> "$S/gate.err"
  log "--gate exit $? ($S/gate.out)"
fi
frozen && log "source freeze still holds at the end" || log "source freeze FAILED at the end: $FROZEN differ from $LAUNCH (cells already run stand; the note says so)"
log "chain end"
