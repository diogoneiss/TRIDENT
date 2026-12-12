#!/usr/bin/env bash
# E228 (docs/tickets/imputation-interpretability/07-occlusion-map-h.md): block a (E78's cells at H) on four queues,
# then block b (E88's cells at H) on four queues, gorgona8, from the checkout root:
#   setsid nohup bash scripts/experiments/occlusion_h_chain.sh > /dev/null 2>&1 < /dev/null &
# Relaunching resumes (finished cells are skipped). Stop between cells: touch the a state's STOP (block a's queues
# stop, and block b never starts); during block b touch the b state's STOP.
set -u
L=/scratch2/diogoneiss/trident-2026-12-12-occlusion-h-chain.log
A=/scratch2/diogoneiss/trident-2026-12-12-occlusion-h-a
mkdir -p $A /scratch2/diogoneiss/trident-2026-12-12-occlusion-h-b
for block in e228a e228b; do
  [ -f $A/STOP ] && { echo "$(date '+%F %T %z') STOP before block $block" >> $L; break; }
  echo "$(date '+%F %T %z') block $block: queues 1 to 4 start" >> $L
  for q in 1 2 3 4; do STUDY=$block bash scripts/experiments/run_occlusion_queue.sh $q & sleep 20; done
  wait
  echo "$(date '+%F %T %z') block $block: queues ended" >> $L
done
echo "$(date '+%F %T %z') chain end" >> $L
