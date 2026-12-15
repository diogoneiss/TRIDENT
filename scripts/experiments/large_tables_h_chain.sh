#!/usr/bin/env bash
# E229's chain (large_tables_h_run.py: E104's, E116's and E109's trainings read again at H), one per machine, detached,
# from the checkout root, with the launch commit (medusa1 from a login shell, for MLFLOW_TRACKING_URI):
#   medusa1:  setsid nohup bash -lc 'cd /scratch/diogoneiss/TRIDENT && bash scripts/experiments/large_tables_h_chain.sh medusa1 <launch>' > /dev/null 2>&1 < /dev/null &
#   gorgona8: setsid nohup bash scripts/experiments/large_tables_h_chain.sh gorgona8 <launch> > /dev/null 2>&1 < /dev/null &
# Both: the source freeze (on a first start HEAD is the launch commit; on a relaunch the launch commit is in HEAD's
# history (on gorgona8 always); always every path in FROZEN is tracked at the launch commit and equals it in the working tree), the md5 of
# the six MCAR CSVs the cells train on (untracked, so outside the freeze; recorded on gorgona8 2026-12-12, equal on
# medusa1 by md5sum over ssh the same day), the runner's and the report's --selftest. medusa1: the smoke (one unit a
# card, seed 9904, five decode epochs, its own tag and state), the report's --checks on it must exit 0, then four
# queues, 1 and 3 on card 0, 2 and 4 on card 1. gorgona8: refuses while E228's trainers run or the card holds 2,000 MiB
# or more, then two queues on card 0. Four threads a cell. When the queues end: --checks --partial and --gate (counts,
# no score), the freeze again, "chain end". No score is read here; no timer. A STOP file in the state stops the queues
# between cells; a relaunch resumes (finished cells are skipped). The cost stop rule (a queue's first M450 or SMALL
# cell past twice its recorded time) is applied by whoever reads progress.log. Log: <state>/chain.log.
set -u
M=$1; LAUNCH=$2
export TZ=America/Sao_Paulo
case "$(hostname)" in gorgona8) H=gorgona8; R=/scratch2/diogoneiss ;; medusa) H=medusa1; R=/scratch/diogoneiss ;; *) H=$(hostname) ;; esac
[ "$H" = "$M" ] || { echo "this is $(hostname), not $M" >&2; exit 1; }
S=$R/trident-2026-12-12-large-tables-h; SM=$S-smoke
mkdir -p "$S"
L=$S/chain.log
log() { echo "$(date '+%F %T %z') $M: $*" >> "$L"; }
want=$(git rev-parse "$LAUNCH") || { log "launch $LAUNCH is not a commit; nothing launched"; exit 1; }
if [ "$M" = gorgona8 ]; then
  first=$(timeout 60 ssh medusa1 cat /scratch/diogoneiss/trident-2026-12-12-large-tables-h/launch) || { log "medusa1's launch commit unreadable; nothing launched"; exit 1; }
  [ "$first" = "$want" ] || { log "launch $want is not medusa1's $first; nothing launched"; exit 1; }
fi
if [ -f "$S/launch" ]; then
  [ "$(cat "$S/launch")" = "$want" ] || { log "launch $want differs from the recorded $(cat "$S/launch"); nothing launched"; exit 1; }
else
  echo "$want" > "$S/launch"
fi
E=scripts/experiments
Q=$E/c15_queue.sh
RUNNER=$E/large_tables_h_run.py
REPORT=$E/large_tables_h_report.py
PY="uv run --python 3.11 python -B"
# the training path, this chain, and every scripts module the runner and the report load (the report's --selftest
# asserts its set; the runner's selftest loads large_batch.py)
FROZEN="src train.py datasets pyproject.toml uv.lock $Q $RUNNER $REPORT $E/large_tables_h_chain.sh scripts/__init__.py $E/__init__.py
 $E/report_common.py $E/large_batch.py"
# git diff alone passes an untracked or new file: every frozen path must exist at the launch commit and be tracked
tracked() { for p in $FROZEN; do git cat-file -e "$LAUNCH:$p" 2>/dev/null || { echo "$p"; return 1; }; done; git ls-files --error-unmatch $FROZEN > /dev/null 2>&1; }
frozen() { tracked > /dev/null && git diff --quiet "$LAUNCH" -- $FROZEN; }
data() {
  (cd datasets/processed_datasets && md5sum --check --quiet --strict) > /dev/null 2>&1 <<'SUMS'
d618c0c5ef7143976056c762fae83424  pendigits/pendigits_20nan.csv
f338e812950add8bdf716b835e1a5d6b  pendigits/pendigits_40nan.csv
b5e76f26a0b89924f56f0a05514e7520  pendigits/pendigits_60nan.csv
410b22e948bfcd6108d2f871532f7ec3  letter/letter_20nan.csv
d64ad6ea84f527397500ed207a479625  letter/letter_40nan.csv
0ef8bef052909f505ab624b7b1361762  letter/letter_60nan.csv
303aac45682515187c810e47ff4b2c83  pendigits/pendigits_00nan.csv
4b4c2957ec949f0ea15f0680dc221be2  letter/letter_00nan.csv
SUMS
}
counts() { echo "$(grep -c 'cell done' "$1/progress.log" 2>/dev/null) done, $(grep -c 'cell FAILED' "$1/progress.log" 2>/dev/null) failed"; }

# gorgona8 starts after E228, past later commits: there, as on a relaunch, the launch commit (medusa1's) need only be
# in HEAD's history; the frozen paths must still equal it
if [ -f "$S/progress.log" ] || [ "$M" = gorgona8 ]; then
  git merge-base --is-ancestor "$LAUNCH" HEAD || { log "$LAUNCH is not in HEAD's history; nothing launched"; exit 1; }
elif [ "$(git rev-parse HEAD)" != "$(git rev-parse "$LAUNCH")" ]; then
  log "source freeze FAILED: HEAD $(git rev-parse --short HEAD), launch $LAUNCH; nothing launched"; exit 1
fi
missing=$(tracked) || { log "source freeze FAILED: ${missing:-a frozen path} is not tracked in $LAUNCH; nothing launched"; exit 1; }
frozen || { log "source freeze FAILED: $FROZEN differ from $LAUNCH; nothing launched"; exit 1; }
data || { log "md5 of the eight CSVs (six variants, two complete siblings) FAILED; nothing launched"; exit 1; }
if [ "$M" = medusa1 ] && [ -z "${MLFLOW_TRACKING_URI:-}" ]; then log "MLFLOW_TRACKING_URI empty: run from a login shell; nothing launched"; exit 1; fi
for smoke in "" 1; do
  for script in $RUNNER $REPORT; do
    if ! LARGE_TABLES_H_SMOKE=$smoke CUDA_VISIBLE_DEVICES= $PY $script --selftest >> "$S/selftest.out" 2>> "$S/selftest.err"; then
      log "$script --selftest${smoke:+ (smoke)} FAILED, see $S/selftest.err; nothing launched"; exit 1
    fi
  done
done
log "source freeze at $(git rev-parse --short HEAD) against $LAUNCH, the eight CSVs' md5 and the runner's and report's --selftest passed"
log "GPU memory used (MiB): $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')"

if [ "$M" = medusa1 ]; then
  mkdir -p "$SM"
  if [ -f "$SM/launch" ] && [ "$(cat "$SM/launch")" != "$want" ]; then
    log "smoke state $SM holds cells from launch $(cat "$SM/launch"), not $want: move it aside before relaunching; nothing launched"; exit 1
  fi
  [ -f "$SM/launch" ] || echo "$want" > "$SM/launch"
  log "smoke start: one unit a card"
  for c in 0 1; do LARGE_TABLES_H_SMOKE=1 QUEUE_RUNNER=$RUNNER QUEUE_STATE=$SM QUEUE_THREADS=4 CUDA_VISIBLE_DEVICES=$c bash $Q $((c + 1)) 2 > /dev/null 2>&1 & done
  wait
  log "smoke queues ended: $(counts "$SM")"
  if ! LARGE_TABLES_H_SMOKE=1 CUDA_VISIBLE_DEVICES= $PY $REPORT --checks > "$SM/checks.out" 2> "$SM/checks.err"; then
    log "smoke --checks FAILED, see $SM/checks.err; the study not launched"; log "chain end"; exit 1
  fi
  log "smoke --checks exit 0; four queues start (1 and 3 on card 0, 2 and 4 on card 1)"
  for q in 1 2 3 4; do env -u LARGE_TABLES_H_SMOKE QUEUE_RUNNER=$RUNNER QUEUE_STATE=$S QUEUE_THREADS=4 CUDA_VISIBLE_DEVICES=$(( (q + 1) % 2 )) bash $Q $q 4 > /dev/null 2>&1 & done
else
  if pgrep -f 'occlusion_h_chain|run_occlusion_queue|occlusion_map.py|e228_' > /dev/null; then log "E228's trainers still run; nothing launched"; exit 1; fi
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$(echo "$MEM" | grep -Ec '^[0-9]+$')" = 1 ] || { log "nvidia-smi gave no reading of one card; nothing launched"; exit 1; }
  [ "$MEM" -lt 2000 ] || { log "the card holds $MEM MiB, not under 2,000; nothing launched"; exit 1; }
  log "two queues start on card 0"
  for q in 1 2; do env -u LARGE_TABLES_H_SMOKE QUEUE_RUNNER=$RUNNER QUEUE_STATE=$S QUEUE_THREADS=4 CUDA_VISIBLE_DEVICES=0 bash $Q $q 2 > /dev/null 2>&1 & done
fi
wait
log "queues ended: $(counts "$S")"
CUDA_VISIBLE_DEVICES= $PY $REPORT --checks --partial > "$S/checks.out" 2> "$S/checks.err"
log "--checks --partial exit $? ($S/checks.out)"
CUDA_VISIBLE_DEVICES= $PY $REPORT --gate > "$S/gate.out" 2> "$S/gate.err"
log "--gate exit $? ($S/gate.out; counts of cells equal to the record)"
frozen && log "source freeze still holds at the end" || log "source freeze FAILED at the end: $FROZEN differ from $LAUNCH (cells already run stand; the note says so)"
log "chain end"
