#!/usr/bin/env bash
# Exploration batch: every line "<variant> <seed> [key=value ...]" of LIST runs as scripts/explore/cell.py, P at a time
# on one card. From the checkout root:
#   CUDA_VISIBLE_DEVICES=<card> setsid nohup bash scripts/explore/run_batch.sh <experiment> <list> <P> > /dev/null 2>&1 &
# Log: /scratch/diogoneiss/explore/<experiment>/progress.log (no scores). touch .../STOP to stop between cells.
set -u
E=$1; LIST=$2; P=${3:-4}
export TZ=America/Sao_Paulo OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TRIDENT_DATASETS_ROOT=/scratch/diogoneiss/trident-data
unset MLFLOW_TRACKING_URI  # medusa1 leads
S=/scratch/diogoneiss/explore/$E; mkdir -p $S/logs
one() {
  line="$1"; set -- $line; v=$1; s=$2; shift 2
  [ -f "$S/STOP" ] && exit 0
  echo "$(date '+%F %T %z') start ${v}_s$s $*" >> $S/progress.log
  if uv run --python 3.11 python -B scripts/explore/cell.py $E $v $s "$@" < /dev/null > $S/logs/${v}_s$s.log 2>&1; then
    echo "$(date '+%F %T %z') done ${v}_s$s" >> $S/progress.log
  else
    echo "$(date '+%F %T %z') FAILED ${v}_s$s" >> $S/progress.log
  fi
}
export -f one; export E S
grep -v '^\s*$' "$LIST" | xargs -P "$P" -I{} bash -c 'one "$@"' _ {}
echo "$(date '+%F %T %z') batch complete" >> $S/progress.log
