#!/usr/bin/env bash
# Runs a sequence of policies, one full run_matrix_benchmark.py invocation
# per policy (each via the existing watched_run.sh guard), starting from a
# freshly-cleared lmcache_disk every time -- run_matrix_benchmark.py never
# clears its disk cache directory between cells itself, so chaining
# multiple policies into one invocation risks disk accumulation across a
# long multi-hour run. Also sets TIERBENCH_REQLATENCY_LOG per policy for
# queue-time/prefill-time instrumentation (run_matrix_benchmark.py does not
# set this itself -- must be explicit, absolute path, or it silently
# defaults to an unsafe /tmp path).
set -u
cd ~/tiering/bench
source ~/.venv/bin/activate

SEQ_NAME="$1"; shift
POLICIES=("$@")

SEQ_LOG="results/${SEQ_NAME}_sequence.log"
: > "$SEQ_LOG"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$SEQ_LOG"; }

log "Sequence starting: policies=${POLICIES[*]}"

for POLICY in "${POLICIES[@]}"; do
  log "=== starting policy $POLICY ==="
  rm -rf ~/tiering/lmcache_disk
  mkdir -p ~/tiering/lmcache_disk
  RUN_NAME="${SEQ_NAME}_${POLICY}"
  mkdir -p "results/${RUN_NAME}"
  export TIERBENCH_REQLATENCY_LOG="/home/hasan/tiering/bench/results/${RUN_NAME}/reqlatency_all.log"
  bash watched_run.sh "$RUN_NAME" \
    --workloads mixed --cache-mode global --policies "$POLICY" \
    --trace-window-s 600 \
    --mix-conversation 0.3334 --mix-rag 0.3333 --mix-toolagent 0.3333
  status=$?
  log "=== finished policy $POLICY (watched_run.sh exit=$status) ==="
done

log "SEQUENCE COMPLETE"
