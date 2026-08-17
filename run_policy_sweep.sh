#!/usr/bin/env bash
set -uo pipefail
cd ~/tiering
source ~/.venv/bin/activate

SUMMARY=~/tiering/policy_sweep_summary.txt
> "$SUMMARY"

for POLICY in FIFO LFU MRU; do
  echo "=== POLICY: $POLICY ===" | tee -a "$SUMMARY"

  # Update config
  python3 - "$POLICY" <<'EOF'
import sys, re
policy = sys.argv[1]
path = "/home/hasan/tiering/lmcache_config.yaml"
text = open(path).read()
text = re.sub(r'cache_policy: ".*"', f'cache_policy: "{policy}"', text)
open(path, "w").write(text)
EOF

  # Kill any existing server
  pkill -9 -f "serve_with_cxl|VLLM::EngineCore" 2>/dev/null
  sleep 3
  rm -rf ~/tiering/lmcache_disk && mkdir -p ~/tiering/lmcache_disk

  LOGFILE=~/tiering/server_policy_${POLICY}.log
  export LMCACHE_CONFIG_FILE=/home/hasan/tiering/lmcache_config.yaml
  export VLLM_USE_FLASHINFER_SAMPLER=0
  nohup python3 ~/tiering/serve_with_cxl.py serve Qwen/Qwen2.5-1.5B-Instruct \
    --port 8000 \
    --gpu-memory-utilization 0.6 \
    --enforce-eager \
    --max-model-len 8192 \
    --no-enable-prefix-caching \
    --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
    > "$LOGFILE" 2>&1 &
  SERVER_PID=$!

  # Wait for readiness (up to 90s)
  READY=0
  for i in $(seq 1 45); do
    if curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/v1/models 2>/dev/null | grep -q 200; then
      READY=1
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      break
    fi
    sleep 2
  done

  if [ "$READY" != "1" ]; then
    echo "  SERVER FAILED TO START" | tee -a "$SUMMARY"
    continue
  fi

  # Run test with timeout
  if timeout 60 python3 ~/tiering/tiering_test_client.py > ~/tiering/client_policy_${POLICY}.log 2>&1; then
    CLIENT_OK="PASS"
  else
    CLIENT_OK="FAIL(timeout_or_error)"
  fi

  HIT_COUNT=$(grep -c "cxl-tiering: HIT" "$LOGFILE" || true)
  STORE_COUNT=$(grep -c "cxl-tiering: STORE" "$LOGFILE" || true)
  EVICT_WARN=$(grep -c "No eviction candidates" "$LOGFILE" || true)
  LAST_LINE=$(tail -1 ~/tiering/client_policy_${POLICY}.log)

  echo "  client=$CLIENT_OK stores=$STORE_COUNT hits=$HIT_COUNT evict_warnings=$EVICT_WARN last_client_line=\"$LAST_LINE\"" | tee -a "$SUMMARY"

  kill -9 "$SERVER_PID" 2>/dev/null
  pkill -9 -f "VLLM::EngineCore" 2>/dev/null
  sleep 3
done

echo "=== SWEEP COMPLETE ===" | tee -a "$SUMMARY"
cat "$SUMMARY"
