#!/usr/bin/env bash
# One offline lane on card $1: runs each line of $2 (a full command, from the checkout root) in turn, logging
# start/done/FAILED to $2.progress and each command's output to $2.<n>.log. Detach with setsid nohup.
C=$1; LIST=$2
export TZ=America/Sao_Paulo TRIDENT_DATASETS_ROOT=/scratch/diogoneiss/trident-data CUDA_VISIBLE_DEVICES=$C
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
n=0
while IFS= read -r cmd; do
  n=$((n+1)); [ -z "$cmd" ] && continue
  echo "$(date '+%F %T %z') start $n $cmd (card $C)" >> "$LIST.progress"
  if bash -c "$cmd" < /dev/null > "$LIST.$n.log" 2>&1; then
    echo "$(date '+%F %T %z') done $n" >> "$LIST.progress"
  else
    echo "$(date '+%F %T %z') FAILED $n" >> "$LIST.progress"
  fi
done < "$LIST"
