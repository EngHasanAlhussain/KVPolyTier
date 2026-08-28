#!/usr/bin/env bash
# Generalized version of the guard script used for matrix_v7: launches
# run_matrix_benchmark.py under supervision and logs load/disk/success-rate
# heartbeats and per-cell results as they land, for visibility. Only aborts
# on things that are genuine crash-prevention (the process dying, or disk
# actually about to run out and repeat the earlier OSError crash) -- NOT on
# CPU load or per-cell success rate, since those turned out to not reliably
# predict data quality anyway (a cell already failed once under confirmed-
# idle CPU) and the user wants to see real results rather than have runs
# auto-killed on a judgment call. Data-quality assessment now happens after
# the fact, from the logged numbers, not by killing the run mid-flight.
#
# Usage: watched_run.sh <run_name> [extra run_matrix_benchmark.py args...]
#   run_name determines results/<run_name>/, results/<run_name>_orchestrator.log,
#   results/<run_name>_monitor.log.
set -u
cd ~/tiering/bench
source ~/.venv/bin/activate

RUN_NAME="$1"
shift
OUTDIR="results/$RUN_NAME"
ORCH_LOG="results/${RUN_NAME}_orchestrator.log"
MONITOR_LOG="results/${RUN_NAME}_monitor.log"

: > "$MONITOR_LOG"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MONITOR_LOG"; }

log "Launching $RUN_NAME (args: $*)"
nohup python3 run_matrix_benchmark.py \
  --outdir "$OUTDIR" \
  "$@" \
  > "$ORCH_LOG" 2>&1 &
RUN_PID=$!
log "launched pid=$RUN_PID"

declare -A seen_cells
high_load_streak=0

while true; do
  if grep -q "MATRIX SWEEP COMPLETE" "$ORCH_LOG" 2>/dev/null; then
    log "DONE: MATRIX SWEEP COMPLETE"
    break
  fi

  if ! kill -0 "$RUN_PID" 2>/dev/null; then
    log "ABORT: run process (pid=$RUN_PID) died unexpectedly"
    tail -40 "$ORCH_LOG" >> "$MONITOR_LOG"
    exit 1
  fi

  load1=$(awk '{print $1}' /proc/loadavg)
  avail_kb=$(df --output=avail / | tail -1 | tr -d ' ')
  avail_gb=$((avail_kb / 1024 / 1024))

  is_high=$(awk -v l="$load1" 'BEGIN{print (l+0 > 50) ? 1 : 0}')
  if [ "$is_high" = "1" ]; then
    high_load_streak=$((high_load_streak + 1))
  else
    high_load_streak=0
  fi

  log "heartbeat: load1=$load1 disk_avail_gb=$avail_gb high_load_streak=$high_load_streak"

  if [ "$avail_gb" -lt 20 ]; then
    log "ABORT: disk_avail_gb=$avail_gb < 20GB -- disk pressure detected"
    kill -9 "$RUN_PID" 2>/dev/null
    pkill -9 -f "serve_with_cxl" 2>/dev/null
    pkill -9 -f "VLLM::EngineCore" 2>/dev/null
    exit 3
  fi

  for f in "$OUTDIR"/result_*.json; do
    [ -f "$f" ] || continue
    if [ -z "${seen_cells[$f]:-}" ]; then
      read -r nsucc nreq < <(python3 -c "
import json
d = json.load(open('$f'))
print(d['latency']['n_success'], d['latency']['n_requests'])
" 2>/dev/null)
      if [ -n "${nreq:-}" ] && [ "$nreq" -gt 0 ]; then
        seen_cells[$f]=1
        rate=$(awk -v s="$nsucc" -v r="$nreq" 'BEGIN{printf "%.1f", 100*s/r}')
        log "cell complete: $f n_success=$nsucc/$nreq (${rate}%) -- not aborting on this, logged for visibility only"
      fi
    fi
  done

  sleep 30
done
