#!/usr/bin/env bash
# E224's gorgona8 chain (ticket imputation-protocol/111; plan 2026-12-09-h-replication, step 2): E196's 72 cells at H,
# then their CPU cells. Detached, from the checkout root, with the launch commit:
#   setsid nohup bash scripts/experiments/off_mcar_contrast_h_chain.sh <launch> > /dev/null 2>&1 < /dev/null &
# It refuses unless the host is gorgona8 and the one card holds under 2,000 MiB. Then the source freeze (on a first
# start HEAD is the launch commit; on a relaunch, to rerun a failed cell, the launch commit is in HEAD's history; always
# every path in FROZEN is tracked at the launch commit and equals it in the working tree, the training path, this chain
# and the CPU cells' path alike), the runner's --selftest, a 20 s GPU memory logger to <state>/gpu_mem.log (stopped by
# <state>/STOPMEM, also when the chain exits early), then four queues at once on card 0, two threads a cell, as E196
# ran (c15_queue.sh, E196's deal). When they end: the report's --checks --partial and --gate; then, only if both
# passed, the freeze still holds and no STOP file is there, the CPU cells one at a time (--jobs, then run, four threads,
# OMP_NUM_THREADS=4 as ticket 85 records, UTILITY_THREADS and MKL/OPENBLAS 4 derived, not recorded; no GPU), their
# logs under <state>/utility/logs, never opened. Then the freeze again and "chain end". No score is read here; no timer. A STOP file in this study's state stops the queues between cells
# and skips the CPU cells; a relaunch resumes both (finished runs and written CSVs are skipped).
set -u
LAUNCH=$1
export TZ=America/Sao_Paulo
S=/scratch2/diogoneiss/trident-2026-12-11-off-mcar-contrast-h
[ "$(hostname)" = gorgona8 ] || { echo "E224 runs on gorgona8, not on $(hostname)" >&2; exit 1; }
mkdir -p "$S"
L=$S/chain.log
log() { echo "$(date '+%F %T %z') gorgona8: $*" >> "$L"; }
Q=scripts/experiments/c15_queue.sh
RUNNER=scripts/experiments/off_mcar_contrast_h_run.py
REPORT=scripts/experiments/off_mcar_contrast_h_report.py
PY="uv run --python 3.11 python -B"
export QUEUE_STATE=$S QUEUE_RUNNER=$RUNNER QUEUE_THREADS=2

E=scripts/experiments
# the training path (the runner and the runners it imports), this chain, and the CPU cells' path: every scripts module
# the report loads (E196's, E192's, E189's, E186's, E182's and the modules they import), as sys.modules lists them
# (the report's --selftest asserts this list names each one)
FROZEN="src train.py datasets pyproject.toml uv.lock $Q $RUNNER $REPORT $E/off_mcar_contrast_h_chain.sh scripts/__init__.py $E/__init__.py
 $E/off_mcar_contrast_run.py $E/off_mcar_utility_run.py $E/h_sentinel_run.py
 $E/off_mcar_contrast.py $E/off_mcar_utility.py $E/indicator_utility.py $E/sliced_utility.py $E/sliced_run.py $E/h_sentinel_report.py
 $E/report_common.py $E/c15_report.py $E/c15_run.py $E/sliced_select_run.py $E/sliced_loss_run.py $E/uncalibrated_utility_read.py
 $E/decode_metric_report.py $E/decode_metric_run.py $E/classcond_run.py $E/blend_weights.py $E/confirmation_report.py
 $E/deployable_hybrid.py $E/hybrid_confirmation.py $E/hybrid_fresh_seeds.py $E/hybrid_selection_rules.py
 $E/missforest_hybrid.py $E/spread_mechanisms.py $E/tabpfn_blend.py"
# every frozen path exists and is tracked at the launch commit (git diff alone passes an untracked or new file), and
# the working tree equals it: catches a pull, a Windows sync and an uncommitted edit alike
tracked() { for p in $FROZEN; do git cat-file -e "$LAUNCH:$p" 2>/dev/null || { echo "$p"; return 1; }; done; git ls-files --error-unmatch $FROZEN > /dev/null 2>&1; }
frozen() { tracked > /dev/null && git diff --quiet "$LAUNCH" -- $FROZEN; }
if [ -f "$S/progress.log" ]; then
  git merge-base --is-ancestor "$LAUNCH" HEAD || { log "relaunch: $LAUNCH is not in HEAD's history; nothing launched"; exit 1; }
elif [ "$(git rev-parse HEAD)" != "$(git rev-parse "$LAUNCH")" ]; then
  log "source freeze FAILED: HEAD $(git rev-parse --short HEAD), launch $LAUNCH; nothing launched"; exit 1
fi
missing=$(tracked) || { log "source freeze FAILED: ${missing:-a frozen path} is not tracked in $LAUNCH; nothing launched"; exit 1; }
frozen || { log "source freeze FAILED: $FROZEN differ from $LAUNCH; nothing launched"; exit 1; }
if ! $PY $RUNNER --selftest > "$S/selftest.out" 2> "$S/selftest.err"; then log "runner --selftest FAILED, see $S/selftest.err; nothing launched"; exit 1; fi
log "source freeze at $(git rev-parse --short HEAD) against $LAUNCH and runner --selftest passed"
MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
log "GPU memory used before the queues (MiB): $(echo $MEM)"
[ "$(echo "$MEM" | grep -Ec '^[0-9]+$')" = 1 ] || { log "nvidia-smi gave no reading of one card; nothing launched"; exit 1; }
# E196's four kr-vs-kp cells shared the card with E195's and E197's; their memory was never logged: the card must be near empty
[ "$MEM" -lt 2000 ] || { log "the card holds $MEM MiB, not under 2,000; nothing launched"; exit 1; }

rm -f "$S/STOPMEM"
# in a subshell, so the chain's bare ``wait`` never waits for it
(setsid nohup bash -c "until [ -f $S/STOPMEM ]; do echo \"\$(date '+%F %T %z') \$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr '\n' ' ')\" >> $S/gpu_mem.log; sleep 20; done" > /dev/null 2>&1 < /dev/null &)
trap 'touch "$S/STOPMEM"' EXIT

counts() { echo "$(grep -c 'cell done' "$S/progress.log" 2>/dev/null) done, $(grep -c 'cell FAILED' "$S/progress.log" 2>/dev/null) failed"; }
log "queues 1 2 3 4 start (E196's deal, 18 cells each, all on card 0, $QUEUE_THREADS threads a cell)"
for q in 1 2 3 4; do CUDA_VISIBLE_DEVICES=0 bash $Q $q 4 > /dev/null 2>&1 & done
wait
log "queues 1 2 3 4 ended: $(counts)"
touch "$S/STOPMEM"
CUDA_VISIBLE_DEVICES= $PY $REPORT --checks --partial > "$S/checks.out" 2> "$S/checks.err"
checked=$?
log "--checks --partial exit $checked ($S/checks.out; the found cells and the store)"
CUDA_VISIBLE_DEVICES= $PY $REPORT --gate > "$S/gate.out" 2> "$S/gate.err"
gated=$?
log "--gate exit $gated ($S/gate.out; the equality counts are informational, E196's pair gate is the read's)"

if [ -f "$S/STOP" ]; then
  log "STOP file: CPU cells skipped"
elif [ $checked -ne 0 ]; then
  log "--checks --partial failed: CPU cells skipped (an amendment names the cause before a relaunch)"
elif [ $gated -ne 0 ]; then
  log "--gate failed (no finished cell, or E196's pair gate): CPU cells skipped (an amendment names the cause before a relaunch)"
elif ! frozen; then
  log "source freeze FAILED before the CPU cells: $FROZEN differ from $LAUNCH; CPU cells skipped"
elif mkdir -p "$S/utility/logs" && ! CUDA_VISIBLE_DEVICES= $PY $REPORT --jobs > "$S/utility/jobs.txt" 2> "$S/utility/jobs.err"; then
  log "--jobs FAILED (see $S/utility/jobs.err): CPU cells skipped"
else
  log "CPU cells start: $(grep -c . "$S/utility/jobs.txt") to compute, one at a time, 4 threads"
  done_n=0; failed_n=0
  while read -r v s; do
    [ -z "$v" ] && continue
    [ -f "$S/STOP" ] && { log "STOP file: CPU cells stopped"; break; }
    if CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 UTILITY_THREADS=4 \
        $PY $REPORT run "$v" "$s" < /dev/null > "$S/utility/logs/${v}_s$s.log" 2>&1; then done_n=$((done_n + 1)); else failed_n=$((failed_n + 1)); log "CPU cell FAILED: $v $s"; fi
  done < "$S/utility/jobs.txt"
  log "CPU cells ended: $done_n done, $failed_n failed; $(ls "$S/utility/csv" 2>/dev/null | grep -c '\.csv$') of 72 CSVs present"
fi
frozen && log "source freeze still holds at the end" || log "source freeze FAILED at the end: $FROZEN differ from $LAUNCH (cells already run stand; the note says so)"
log "chain end"
