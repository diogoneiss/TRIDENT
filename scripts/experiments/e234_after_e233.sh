#!/usr/bin/env bash
# E234 (docs/tickets/imputation-interpretability/09-occlusion-map-60nan-h.md): wait until E233's eight queues have all
# logged "queue complete" (or stopped) and none is running, then start E234's eight queues, four a card, at once (no
# wait for free cards: the cards are this study's chain), or only those in QUEUES. Checks every 30 s; a STOP in E234's state ends the wait.
# From the checkout root:
#   setsid nohup bash scripts/experiments/e234_after_e233.sh > /dev/null 2>&1 &
set -u
export TZ=America/Sao_Paulo
A=/scratch/diogoneiss/trident-2026-12-14-occlusion-h-grid
S=/scratch/diogoneiss/trident-2026-12-15-occlusion-h-60
mkdir -p $S
W=$S/watch.log
echo "$(date '+%F %T %z') chain: waiting for E233's eight queues to end" >> $W
while :; do
  [ -f "$S/STOP" ] && { echo "$(date '+%F %T %z') chain: STOP file, nothing launched" >> $W; exit 0; }
  ended=$(grep -cE "queue complete|STOP file" $A/progress.log 2>/dev/null)
  if [ "${ended:-0}" -ge 8 ] && ! pgrep -f run_occlusion_h_grid_queue.sh > /dev/null; then break; fi
  sleep 30
done
echo "$(date '+%F %T %z') chain: E233's queues ended, launching" >> $W
for n in ${QUEUES:-1 2 3 4 5 6 7 8}; do
  CUDA_VISIBLE_DEVICES=$(( (n - 1) / 4 )) setsid nohup bash scripts/experiments/run_occlusion_h_sixty_queue.sh $n > /dev/null 2>&1 &
done
echo "$(date '+%F %T %z') chain: queues ${QUEUES:-1 2 3 4 5 6 7 8} started" >> $W
