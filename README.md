# PolyTier

Workload-aware soft-quota partitioning for tiered LLM KV-caches, built as a
set of non-invasive runtime patches on top of an unmodified **vLLM 0.26.0 +
LMCache 0.5.2** serving stack. Evaluated across a DRAM → CXL → NVMe
hierarchy, with a CXL tier backed by a NUMA-bound memory arena.

## What PolyTier actually partitions

Each of LMCache's storage backends (DRAM, CXL, NVMe) owns exactly one
shared physical pool per tier — PolyTier does not carve up virtual address
space or give each workload its own memory arena. What it partitions is
the **eviction decision**: incoming KV-cache chunks are classified by
workload (RAG / ToolAgent / Conversation, via an in-band request marker),
and each workload gets its own independent LRU/FIFO/LFU eviction ordering
and a target soft-quota share. Whichever workload is furthest over its
target share is asked to give something up first, using its own
configured policy to choose the victim. See
[`bench/RQ3_REPRODUCIBILITY.md`](bench/RQ3_REPRODUCIBILITY.md) for the
full mechanism writeup with file/line citations.

## Repository structure

```
cxl_plugin/                  Core partitioning + CXL backend implementation
  partitioned_policy_router.py   Duck-typed cache_policy replacement; routes
                                  eviction decisions by workload
  base_eviction_policy.py        Per-workload shadow-tracked wrapper around
                                  LMCache's own LRU/FIFO/LFU implementations
  partition_config.py            Per-(workload, tier) policy + soft-quota config
  workload_tag_patch.py          Per-chunk workload classification
  cxl_backend.py / cxl_core.py   CXL-tier storage backend (NUMA-bound mmap arena)
  metrics_patch.py               Tiering/hit-rate telemetry (tierbench: log lines)
  queue_time_patch.py            vLLM-internal queue-wait vs. prefill-time telemetry
  fix_batched_allocate_patch.py, fix_lfu_patch.py, reorder_patch.py
                                  Correctness patches to the baseline stack

bench/                       Experiment harness and results
  rerun_rq3_experiment.py        Main RQ3/RQ4 orchestrator (phased aggressor load)
  capacity_probe.py              Throughput-knee probe used to calibrate load
  micro_benchmark_rq5.py         Isolated eviction/lookup overhead micro-benchmark
  aggressor_workloads.py         Phased multi-workload arrival-schedule builder
  load_driver.py                 Streaming TTFT/TBT request driver
  metrics.py, tier_stats.py, phase_metrics.py, queue_time_stats.py
                                  Metrics aggregation and log parsing
  plot_rq3_results.py            Publication-style figure generator
  run_matrix_benchmark.py        Server lifecycle + single-cell benchmark runner
  hardware_bandwidth.py          Standalone VRAM/DRAM/CXL/NVMe transfer-path
                                  bandwidth benchmark (independent of vLLM/LMCache)
  RQ3_REPRODUCIBILITY.md         Full hardware/software/methodology record
  RQ4_QUOTA_SENSITIVITY.md       Hand-tuned vs. equal-split quota comparison

serve_with_cxl.py            vllm serve entrypoint wrapper; installs patches
                              before the engine starts
lmcache_config.yaml          LMCache tiering config (mutated per-run by the
                              harness for DRAM/CXL budget and policy sweeps)
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

See `requirements.txt` for exact pinned versions and
`bench/RQ3_REPRODUCIBILITY.md` for the full testbed spec (CPU/GPU/DRAM,
CUDA/kernel versions) results in this repo were produced on.

## Running the server

```bash
export LMCACHE_CONFIG_FILE=$(pwd)/lmcache_config.yaml
export TIERBENCH_MIXED_WORKLOAD=1        # enables per-chunk workload classification
export TIERBENCH_CACHE_MODE=partitioned  # or "global" for the LRU/FIFO/LFU baseline
export TIERBENCH_QUOTA_OVERRIDE='{"rag":0.4,"toolagent":0.4,"conversation":0.2}'  # optional

python3 serve_with_cxl.py serve Qwen/Qwen2.5-1.5B-Instruct \
  --port 8000 --gpu-memory-utilization 0.75 --enforce-eager \
  --max-model-len 16384 --no-enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'
```

`--cache-mode global` executes zero PolyTier-specific code paths — the
patch that installs the partition router is only imported when
`TIERBENCH_CACHE_MODE=partitioned`.

## Running experiments

```bash
cd bench

# Find this hardware's throughput ceiling before calibrating load
python3 capacity_probe.py --rates 0.25,0.5,1,1.5,2,3,4,4.5,5,5.5,6,7,8 --phase-duration-s 40

# Full aggressor-load comparison across systems
python3 rerun_rq3_experiment.py \
  --systems global-LRU,global-FIFO,global-LFU,partitioned \
  --phase-duration-s 180 --warmup-s 30 --multipliers 1,2,4,8 \
  --rag-rps 0.5 --toolagent-rps 0.5 --aggressor-base-rps 0.25 \
  --outdir results/rq3_rerun

python3 plot_rq3_results.py results/rq3_rerun

# Isolated micro-benchmark of eviction/lookup overhead
python3 micro_benchmark_rq5.py

# Raw hardware transfer-path bandwidth (VRAM/DRAM/CXL/NVMe) -- independent
# of vLLM/LMCache, characterizes the physical hierarchy itself
python3 hardware_bandwidth.py --size-gib 2 --iters 10
```

Full step-by-step methodology, exact commands used for every published
result, and telemetry-parsing details: `bench/RQ3_REPRODUCIBILITY.md`.

## Status

Research code for an MSc thesis, not production-hardened. Several real
concurrency/correctness bugs were found and fixed during development
(disk-tier eviction races, eviction-target deadlocks under high
concurrency, candidate-count bookkeeping desync) — documented in
`bench/RQ3_REPRODUCIBILITY.md` as part of the implementation record, not
hidden. `bench/results/`, `lmcache_disk/`, and `bench/data_cache/` are
gitignored (generated/regenerable, not source).
