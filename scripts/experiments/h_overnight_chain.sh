#!/usr/bin/env bash
# The overnight chain of 2026-12-09 to 10 (plan 2026-12-09-h-replication; tickets imputation-protocol/104 and 105).
# One per machine, detached, from the checkout root (medusa1 from a login shell, for MLFLOW_TRACKING_URI):
#   gorgona8: setsid nohup bash scripts/experiments/h_overnight_chain.sh gorgona8 > /dev/null 2>&1 < /dev/null &
#   medusa1:  setsid nohup bash -lc 'cd /scratch/diogoneiss/TRIDENT && bash scripts/experiments/h_overnight_chain.sh medusa1' > /dev/null 2>&1 < /dev/null &
# gorgona8: waits for E215's two queues, then E217 (smoke, --checks exit 0, four queues), then E218's two queues.
# medusa1: waits for E215's four queues, then E218 (smoke, --checks exit 0, four queues).
# No score is read here. At 10:00 GMT-3 on 2026-12-10 a STOP file goes into every state directory: no cell starts
# after it, a running cell finishes. Log: <root>/h-overnight-2026-12-09.log.
set -u
M=$1
export TZ=America/Sao_Paulo
if [ "$M" = gorgona8 ]; then R=/scratch2/diogoneiss; else R=/scratch/diogoneiss; fi
L=$R/h-overnight-2026-12-09.log
log() { echo "$(date '+%F %T %z') $M: $*" >> "$L"; }
Q=scripts/experiments/c15_queue.sh
E215=$R/trident-2026-12-09-wide-huber-h
E217=$R/trident-2026-12-09-biodeg-h; S217=$R/e217-smoke
E218=$R/trident-2026-12-09-encoder-off-mcar-h; S218=$R/e218-smoke
STOP_AT=$(date -d '2026-12-10 10:00' +%s)
late() { [ "$(date +%s)" -ge "$STOP_AT" ]; }

# the 10:00 stop, detached from the chain so it fires even if the chain dies
mkdir -p "$E217" "$S217" "$E218" "$S218"
# in a subshell, so the chain's bare ``wait`` never waits for it
(setsid nohup bash -c "sleep \$(( $STOP_AT - \$(date +%s) )); touch $E217/STOP $S217/STOP $E218/STOP $S218/STOP; echo \"\$(date '+%F %T %z') $M: STOP files written\" >> $L" > /dev/null 2>&1 < /dev/null &)

if [ "$M" = medusa1 ] && [ -z "${MLFLOW_TRACKING_URI:-}" ]; then log "MLFLOW_TRACKING_URI empty: run from a login shell; chain not started"; exit 1; fi
want=$([ "$M" = gorgona8 ] && echo 2 || echo 4)
log "chain start; waiting for E215's $want queues"
until [ "$(grep -c 'queue complete' "$E215/progress.log" 2>/dev/null)" -ge "$want" ]; do sleep 60; done
while [ "$(ps -eo cmd | grep -c '[w]ide_huber_run.py train')" -gt 0 ]; do sleep 30; done
log "E215 done here: $(grep -c 'cell done' "$E215/progress.log") cells done, $(grep -c 'cell FAILED' "$E215/progress.log") failed"

if [ "$M" = gorgona8 ]; then
  if late; then log "past 10:00, nothing launched"; exit 0; fi
  log "E217 smoke start"
  (export BIODEG_H_SMOKE=1 QUEUE_STATE=$S217 QUEUE_RUNNER=scripts/experiments/biodeg_h_run.py QUEUE_THREADS=2 CUDA_VISIBLE_DEVICES=0
   bash $Q 1 2 > /dev/null 2>&1 & bash $Q 2 2 > /dev/null 2>&1 & wait)
  if BIODEG_H_SMOKE=1 QUEUE_STATE=$S217 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 uv run --python 3.11 python -B scripts/experiments/biodeg_h_report.py --checks > "$S217/checks.out" 2> "$S217/checks.err"; then
    log "E217 smoke checks exit 0; four queues start"
    for q in 1 2 3 4; do env -u BIODEG_H_SMOKE QUEUE_STATE=$E217 QUEUE_RUNNER=scripts/experiments/biodeg_h_run.py QUEUE_THREADS=2 CUDA_VISIBLE_DEVICES=0 bash $Q $q 4 > /dev/null 2>&1 & done
    wait
    log "E217 queues ended: $(grep -c 'cell done' "$E217/progress.log") done, $(grep -c 'cell FAILED' "$E217/progress.log") failed"
  else
    log "E217 smoke checks FAILED (exit $?); E217 not launched, see $S217/checks.err"
  fi
  if late; then log "past 10:00, E218 not launched"; exit 0; fi
  log "E218 gorgona8 two queues start (no smoke here, ticket 105)"
  for q in 1 2; do env -u ENCODER_H_SMOKE QUEUE_RUNNER=scripts/experiments/encoder_off_mcar_h_run.py QUEUE_STATE=$E218 QUEUE_THREADS=4 CUDA_VISIBLE_DEVICES=0 bash $Q $q 2 > /dev/null 2>&1 & done
  wait
  log "E218 gorgona8 queues ended: $(grep -c 'cell done' "$E218/progress.log") done, $(grep -c 'cell FAILED' "$E218/progress.log") failed"
else
  if late; then log "past 10:00, nothing launched"; exit 0; fi
  log "E218 smoke start"
  for c in 0 1; do ENCODER_H_SMOKE=1 QUEUE_RUNNER=scripts/experiments/encoder_off_mcar_h_run.py QUEUE_STATE=$S218 QUEUE_THREADS=4 CUDA_VISIBLE_DEVICES=$c bash $Q $((c + 1)) 2 > /dev/null 2>&1 & done
  wait
  if ENCODER_H_SMOKE=1 QUEUE_STATE=$S218 uv run --python 3.11 python -B scripts/experiments/encoder_off_mcar_h_report.py --checks > "$S218/checks.out" 2> "$S218/checks.err"; then
    log "E218 smoke checks exit 0; four queues start"
    for q in 1 2 3 4; do env -u ENCODER_H_SMOKE QUEUE_RUNNER=scripts/experiments/encoder_off_mcar_h_run.py QUEUE_STATE=$E218 QUEUE_THREADS=4 CUDA_VISIBLE_DEVICES=$(( (q + 1) % 2 )) bash $Q $q 4 > /dev/null 2>&1 & done
    wait
    log "E218 medusa1 queues ended: $(grep -c 'cell done' "$E218/progress.log") done, $(grep -c 'cell FAILED' "$E218/progress.log") failed"
  else
    log "E218 smoke checks FAILED; E218 not launched on medusa1, see $S218/checks.err"
  fi
fi
log "chain end"
