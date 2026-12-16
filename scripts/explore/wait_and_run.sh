#!/usr/bin/env bash
# Wait for the first of medusa1's two cards to hold no compute process for more than 5 s (checks every second; a
# failing nvidia-smi never counts as free), then run an exploration batch there. From the checkout root:
#   setsid nohup bash scripts/explore/wait_and_run.sh <experiment> <list> <P> > /dev/null 2>&1 &
# A STOP in /scratch/diogoneiss/explore/<experiment>/ ends the wait.
set -u
E=$1; LIST=$2; P=${3:-4}
export TZ=America/Sao_Paulo
S=/scratch/diogoneiss/explore/$E; mkdir -p $S
# One watcher per experiment: a second one exits (the lock is held through the batch, which exec keeps fd 9 for).
exec 9> "$S/watch.lock"
flock -n 9 || { echo "$(date '+%F %T %z') watch: another watcher holds $E, exiting" >> $S/progress.log; exit 0; }
echo "$(date '+%F %T %z') watch: waiting for a card free for more than 5 s" >> $S/progress.log
free0=0; free1=0
while :; do
  [ -f "$S/STOP" ] && { echo "$(date '+%F %T %z') watch: STOP file, nothing launched" >> $S/progress.log; exit 0; }
  for c in 0 1; do
    if apps=$(nvidia-smi -i $c --query-compute-apps=pid --format=csv,noheader 2>/dev/null) && [ -z "$apps" ]; then
      eval "free$c=\$((free$c + 1))"
    else
      eval "free$c=0"
    fi
    if [ "$(eval echo \$free$c)" -ge 6 ]; then
      echo "$(date '+%F %T %z') watch: card $c free for 6 checks, launching" >> $S/progress.log
      CUDA_VISIBLE_DEVICES=$c exec bash scripts/explore/run_batch.sh "$E" "$LIST" "$P"
    fi
  done
  sleep 1
done
