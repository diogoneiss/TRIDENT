#!/usr/bin/env bash
# E235 (docs/tickets/imputation-interpretability/10-gap-reliance-h.md): queues 1-4 start by hand on card 0; this waits
# until card 1 holds no compute process for two consecutive checks of 30 s (another user's job held it at
# pre-registration) and starts queues 5-8 there, or, if queues 1-4 all end first (none running), starts 5-8 on card 0.
# A STOP in the state ends the wait. From the checkout root:
#   setsid nohup bash scripts/experiments/e235_card1_when_free.sh > /dev/null 2>&1 &
set -u
export TZ=America/Sao_Paulo
S=/scratch/diogoneiss/trident-2026-12-15-gap-reliance-h
mkdir -p $S
W=$S/watch.log
echo "$(date '+%F %T %z') watch: waiting for card 1 free for two checks of 30 s" >> $W
start=$(wc -l < $S/progress.log 2>/dev/null || echo 0)  # only lines written after this watcher starts count
free=0
while :; do
  [ -f "$S/STOP" ] && { echo "$(date '+%F %T %z') watch: STOP file, nothing launched" >> $W; exit 0; }
  # a failing nvidia-smi (empty stdout) never counts as free
  if apps=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader) && [ -z "$apps" ]; then free=$((free + 1)); else free=0; fi
  if [ $free -ge 2 ]; then card=1; break; fi
  ended=$(tail -n +$((start + 1)) $S/progress.log 2>/dev/null | grep -cE "queue [1-4]: (queue complete|STOP file|queue read FAILED)")
  if [ "${ended:-0}" -ge 4 ] && ! pgrep -f '^bash scripts/experiments/run_gap_reliance_h_queue\.sh [1-4]$' > /dev/null; then card=0; break; fi
  sleep 30
done
echo "$(date '+%F %T %z') watch: launching queues 5-8 on card $card" >> $W
for n in 5 6 7 8; do
  CUDA_VISIBLE_DEVICES=$card setsid nohup bash scripts/experiments/run_gap_reliance_h_queue.sh $n > /dev/null 2>&1 &
done
echo "$(date '+%F %T %z') watch: queues 5 6 7 8 started on card $card" >> $W
