#!/usr/bin/env bash
# E233 (docs/tickets/imputation-interpretability/08-occlusion-map-grid-h.md): wait until both of medusa1's cards hold no
# compute process for QUIET consecutive minutes (another user's queue may take them between its own items), then start
# the eight queues, four a card. Checks every POLL seconds (60); a STOP in the state ends the wait. From the checkout root:
#   setsid nohup bash scripts/experiments/e233_wait_and_launch.sh > /dev/null 2>&1 &
set -u
export TZ=America/Sao_Paulo
S=/scratch/diogoneiss/trident-2026-12-14-occlusion-h-grid
QUIET=${QUIET:-10}  # in checks, not minutes, when POLL is set
mkdir -p $S
W=$S/watch.log
echo "$(date '+%F %T %z') watch: waiting for both cards free for $QUIET checks of ${POLL:-60} s" >> $W
free=0
while :; do
  [ -f "$S/STOP" ] && { echo "$(date '+%F %T %z') watch: STOP file, nothing launched" >> $W; exit 0; }
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then free=$((free + 1)); else free=0; fi
  if [ $free -ge $QUIET ]; then break; fi
  sleep ${POLL:-60}
done
echo "$(date '+%F %T %z') watch: both cards free for $QUIET checks of ${POLL:-60} s, launching" >> $W
for n in 1 2 3 4 5 6 7 8; do
  CUDA_VISIBLE_DEVICES=$(( (n - 1) / 4 )) setsid nohup bash scripts/experiments/run_occlusion_h_grid_queue.sh $n > /dev/null 2>&1 &
done
echo "$(date '+%F %T %z') watch: eight queues started" >> $W
