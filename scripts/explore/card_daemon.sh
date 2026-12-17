#!/usr/bin/env bash
# One card, P workers, one shared cell queue: each worker takes the next line of
# /scratch/diogoneiss/explore/queue/cells.txt ("<experiment> <variant> <seed> [key=value ...]") and runs it as
# scripts/explore/cell.py, so a card never waits for a batch's tail and starts the moment it frees. A worker starts
# a cell only while no other user's process holds more than FOREIGN_MB on the card (a small job may share it).
# From the checkout root, once per card:
#   setsid nohup bash scripts/explore/card_daemon.sh <card> <P> > /dev/null 2>&1 < /dev/null &
# Append cells to the queue at any time; touch .../queue/STOP to stop taking cells (running cells finish).
# Each cell logs start/done/FAILED to /scratch/diogoneiss/explore/<experiment>/progress.log as run_batch.sh does.
set -u
C=$1; P=${2:-4}; FOREIGN_MB=${FOREIGN_MB:-8000}
export TZ=America/Sao_Paulo OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TRIDENT_DATASETS_ROOT=/scratch/diogoneiss/trident-data CUDA_VISIBLE_DEVICES=$C
unset MLFLOW_TRACKING_URI  # medusa1 leads
Q=/scratch/diogoneiss/explore/queue; mkdir -p $Q; touch $Q/cells.txt
exec 9> "$Q/card$C.lock"
flock -n 9 || { echo "$(date '+%F %T %z') card $C: another daemon holds it, exiting" >> $Q/daemon.log; exit 0; }

foreign_mb() {  # MiB held on card $C by processes of other users; a failing nvidia-smi counts as busy
  local rows; rows=$(nvidia-smi -i "$C" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null) || { echo 999999; return; }
  echo "$rows" | awk -F', ' -v me="$(id -un)" 'NF==2 { cmd="ps -o user= -p " $1; cmd | getline u; close(cmd); if (u != me) s += $2 } END { print s+0 }'
}
pop() {  # the queue's first non-blank line, removed under a lock
  ( flock 8; sed -i '/^\s*$/d' $Q/cells.txt; head -n1 $Q/cells.txt; sed -i 1d $Q/cells.txt ) 8> $Q/queue.lock
}
worker() {
  local line E v s S
  while [ ! -f $Q/STOP ]; do
    if [ "$(foreign_mb)" -gt "$FOREIGN_MB" ]; then sleep 1; continue; fi
    line=$(pop)
    if [ -z "$line" ]; then sleep 2; continue; fi
    set -- $line; E=$1; v=$2; s=$3; shift 3
    S=/scratch/diogoneiss/explore/$E; mkdir -p $S/logs
    echo "$(date '+%F %T %z') start ${v}_s$s $* (card $C)" >> $S/progress.log
    if uv run --python 3.11 python -B scripts/explore/cell.py $E $v $s "$@" < /dev/null > $S/logs/${v}_s$s.log 2>&1; then
      echo "$(date '+%F %T %z') done ${v}_s$s" >> $S/progress.log
    else
      echo "$(date '+%F %T %z') FAILED ${v}_s$s" >> $S/progress.log
    fi
  done
}
echo "$(date '+%F %T %z') card $C: daemon up, $P workers" >> $Q/daemon.log
for i in $(seq 1 $P); do worker & sleep 0.2; done
wait
echo "$(date '+%F %T %z') card $C: STOP, daemon down" >> $Q/daemon.log
