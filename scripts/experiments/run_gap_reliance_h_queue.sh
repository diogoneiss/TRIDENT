#!/usr/bin/env bash
# E235 (docs/tickets/imputation-interpretability/10-gap-reliance-h.md): one of eight queues, E234's queue with
# gap_reliance_h.py, its state and the arm, from the checkout root (queues 1-4 on card 0, 5-8 on card 1):
#   CUDA_VISIBLE_DEVICES=<card> setsid nohup bash scripts/experiments/run_gap_reliance_h_queue.sh <n> > /dev/null 2>&1 &
# Finished cells (a FINISHED parent under the tag and arm) are skipped, so relaunching resumes. Stop between cells: touch $S/STOP.
set -u
N=$1
export TZ=America/Sao_Paulo OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# medusa1 leads (sync/role.json): log to its own store, as ~/.bashrc does for a leader.
unset MLFLOW_TRACKING_URI E235_SMOKE  # never the smoke's state
S=/scratch/diogoneiss/trident-2026-12-15-gap-reliance-h
PY="uv run --python 3.11 python -B scripts/experiments/gap_reliance_h.py"
P=$S/progress.log
mkdir -p $S/logs
if ! ITEMS=$($PY --todo $N); then
  echo "$(date '+%F %T %z') queue $N: queue read FAILED" >> $P; exit 1
fi
while read -r v s a; do
  [ -z "$v" ] && continue
  [ -f "$S/STOP" ] && { echo "$(date '+%F %T %z') queue $N: STOP file" >> $P; exit 0; }
  echo "$(date '+%F %T %z') queue $N: cell start ${v}_s${s}_$a" >> $P
  if $PY train $v $s $a < /dev/null > $S/logs/${v}_s${s}_$a.log 2>&1 && grep -q CELL_DONE $S/logs/${v}_s${s}_$a.log; then
    # the CELL_DONE line carries scores: left in the cell's log, not copied here, until the read
    echo "$(date '+%F %T %z') queue $N: cell done ${v}_s${s}_$a" >> $P
  else
    echo "$(date '+%F %T %z') queue $N: cell FAILED ${v}_s${s}_$a" >> $P
  fi
done <<< "$ITEMS"
echo "$(date '+%F %T %z') queue $N: queue complete" >> $P
