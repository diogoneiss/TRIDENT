#!/usr/bin/env bash
# E228 on medusa1 (docs/tickets/imputation-interpretability/07-occlusion-map-h.md, amendment of 2026-12-14): one of
# four queues of block <a|b>, run_occlusion_queue.sh with occlusion_h_medusa.py and medusa1's state, from the checkout
# root (block a on card 0, block b on card 1):
#   CUDA_VISIBLE_DEVICES=<card> setsid nohup bash scripts/experiments/run_occlusion_h_medusa_queue.sh <a|b> <n> > /dev/null 2>&1 &
# Finished cells (a FINISHED parent under the tag) are skipped, so relaunching resumes. Stop between cells: touch $S/STOP.
set -u
B=$1; N=$2
export TZ=America/Sao_Paulo OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# medusa1 leads (sync/role.json): log to its own store, as ~/.bashrc does for a leader.
unset MLFLOW_TRACKING_URI
S=/scratch/diogoneiss/trident-2026-12-14-occlusion-h-$B
PY="uv run --python 3.11 python -B scripts/experiments/occlusion_h_medusa.py $B"
P=$S/progress.log
mkdir -p $S/logs
if ! ITEMS=$($PY --todo $N); then
  echo "$(date '+%F %T %z') queue $N: queue read FAILED" >> $P; exit 1
fi
while read -r v s; do
  [ -z "$v" ] && continue
  [ -f "$S/STOP" ] && { echo "$(date '+%F %T %z') queue $N: STOP file" >> $P; exit 0; }
  echo "$(date '+%F %T %z') queue $N: cell start ${v}_s$s" >> $P
  if $PY train $v $s < /dev/null > $S/logs/${v}_s$s.log 2>&1 && grep -q CELL_DONE $S/logs/${v}_s$s.log; then
    # the CELL_DONE line carries scores: left in the cell's log, not copied here, until the read
    echo "$(date '+%F %T %z') queue $N: cell done ${v}_s$s" >> $P
  else
    echo "$(date '+%F %T %z') queue $N: cell FAILED ${v}_s$s" >> $P
  fi
done <<< "$ITEMS"
echo "$(date '+%F %T %z') queue $N: queue complete" >> $P
