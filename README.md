# PolyTier

Workload-aware soft-quota partitioning for tiered LLM KV-caches, built as a
set of non-invasive runtime patches on top of an unmodified **vLLM 0.26.0 +
LMCache 0.5.2** serving stack. Evaluated across a DRAM → CXL → NVMe
hierarchy, with a CXL tier backed by a NUMA-bound memory arena.

## Do I need to modify vLLM or LMCache?

**No.** vLLM and LMCache are installed as ordinary, unmodified pip packages
(pinned in `requirements.txt`; nothing here is vendored into their source
trees, and no fork of either project exists). Every behaviour change is a
runtime monkey-patch applied by [`serve_with_cxl.py`](serve_with_cxl.py) —
a thin wrapper you run instead of `vllm serve` — which does `sys.path.insert`
onto `cxl_plugin/`, imports the patch modules (which mutate vLLM/LMCache
classes and registries at import time, before the engine is constructed),
and then calls vLLM's own CLI entrypoint. `--cache-mode global` executes
none of PolyTier's code paths at all, so the same install can reproduce
both the baseline and the partitioned system. See that file for the exact
import order (order matters: `reorder_patch` must land before any LMCache
`StorageManager` is constructed).

## What PolyTier actually partitions

Each of LMCache's storage backends (DRAM, CXL, NVMe) owns exactly one
shared physical pool per tier — PolyTier does not carve up virtual address
space or give each workload its own memory arena. What it partitions is
the **eviction decision**: incoming KV-cache chunks are classified by
workload (RAG / ToolAgent / Conversation, via an in-band request marker),
and each workload gets its own independent LRU/FIFO/LFU/ARC/PGDSF/S3FIFO/MRU
eviction ordering and a target soft-quota share. Whichever workload is
furthest over its target share is asked to give something up first, using
its own configured policy to choose the victim. The full routing logic
lives in
[`cxl_plugin/partitioned_policy_router.py`](cxl_plugin/partitioned_policy_router.py),
[`cxl_plugin/base_eviction_policy.py`](cxl_plugin/base_eviction_policy.py),
and [`cxl_plugin/partitioned_tier_patch.py`](cxl_plugin/partitioned_tier_patch.py)
(the installer that wires the router into all three backends).

The quota share is fixed by default (`partition_config.py`); a dynamic,
sliding-window alternative that recomputes it live from observed traffic
also exists (`cxl_plugin/dynamic_quota.py`, gated behind
`TIERBENCH_DYNAMIC_QUOTA=1`) — evaluated in the thesis and found to
underperform the fixed scheme (Discussion chapter, "Why a Fixed Quota, Not
a Dynamic One").

## Repository structure

```
cxl_plugin/                        Core partitioning + CXL backend + extra policies
  partitioned_policy_router.py         Duck-typed cache_policy replacement; routes
                                        eviction decisions by workload
  base_eviction_policy.py              Per-workload shadow-tracked wrapper around
                                        LMCache's own LRU/FIFO/LFU implementations
  partitioned_tier_patch.py            Installs the router across DRAM/CXL/NVMe backends
                                        (--cache-mode partitioned)
  partition_config.py                  Per-(workload, tier) policy + soft-quota config
  dynamic_quota.py                     Sliding-window live quota alternative (opt-in;
                                        underperforms the fixed scheme, see thesis)
  workload_tag_patch.py                Per-chunk workload classification
  cxl_backend.py / cxl_core.py         CXL-tier storage backend (NUMA-bound mmap arena)
  arc_policy.py / arc_patch.py         ARC eviction policy + its cache_policy registration
  pgdsf_policy.py / pgdsf_patch.py     PGDSF (RAGCache-derived) policy + registration
  s3fifo_policy.py / s3fifo_patch.py   S3FIFO eviction policy + its registration
  metrics_patch.py                     Tiering/hit-rate telemetry (tierbench: log lines)
  queue_time_patch.py                  vLLM-internal queue-wait vs. prefill-time telemetry
  fix_batched_allocate_patch.py, fix_lfu_patch.py, reorder_patch.py
                                        Correctness patches to the baseline stack

bench/                              Experiment harness, workload builders, results
  datasets_prep.py                     Downloads/caches the 3 raw datasets (ShareGPT,
                                        HotpotQA, HumanEval) workloads.py/trace_workloads.py build on
  trace_workloads.py                   Real-trace Conversation/ToolAgent request builders
                                        (Mooncake replay)
  workloads.py                         Synthetic Zipfian RAG request builder
  mixed_workloads.py                   Interleaves the three into one unified-timeline mix
                                        at a target traffic split
  aggressor_workloads.py               Phased victim/aggressor arrival-schedule builder
                                        (used by the RQ2/RQ3 load-multiplier sweep)
  load_driver.py                       Streaming TTFT/TBT request driver against a live server
  run_matrix_benchmark.py              Server lifecycle + single-cell benchmark runner
                                        (single-workload sweep and mixed-mix runs)
  watched_run.sh, watched_run_sequence.sh
                                        Supervision wrappers around run_matrix_benchmark.py:
                                        heartbeat logging, crash guards, disk-cache reset
                                        between policies in a multi-policy sequence
  rerun_rq3_experiment.py              Aggressor-load orchestrator (RQ2/RQ3): steps a
                                        synthetic aggressor across load multipliers while
                                        holding two workloads at a fixed victim rate
  capacity_probe.py                    Throughput-knee probe used to calibrate aggressor
                                        load rates before a full run
  micro_benchmark_rq5.py               Isolated eviction/lookup overhead micro-benchmark
                                        (RQ4), all 7 policies + PolyTier, in-process
  run_one_rq5.py, run_rq5_isolated.py  Same RQ4 benchmark, one policy per subprocess
                                        (rules out cross-run state contamination)
  hardware_bandwidth.py                Standalone VRAM/DRAM/CXL/NVMe transfer-path
                                        bandwidth benchmark (independent of vLLM/LMCache)
  metrics.py, tier_stats.py, phase_metrics.py, queue_time_stats.py
                                        Metrics aggregation and server-log parsing
  merge_4systems.py                    Merges independent per-system result JSONs into
                                        one comparison table/CSV
  plot_rq3_results.py                  Publication-style figure generator for the RQ2/RQ3
                                        aggressor-load curves
  show_result.py                       Dumps one result JSON's latency/tiering sections
                                        (quick manual inspection)
  stall_report.py                      Parses disk-hit log lines for I/O stall diagnosis

serve_with_cxl.py                  vllm serve entrypoint wrapper; installs patches
                                    before the engine starts
lmcache_config.yaml                LMCache tiering config (mutated per-run by the
                                    harness for DRAM/CXL budget and policy sweeps)
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

See `requirements.txt` for exact pinned versions.

## Running the server

```bash
export LMCACHE_CONFIG_FILE=$(pwd)/lmcache_config.yaml
export TIERBENCH_MIXED_WORKLOAD=1        # enables per-chunk workload classification
export TIERBENCH_CACHE_MODE=partitioned  # or "global" for the LRU/FIFO/LFU/.../MRU baseline
export TIERBENCH_QUOTA_OVERRIDE='{"rag":0.4,"toolagent":0.4,"conversation":0.2}'  # optional

python3 serve_with_cxl.py serve Qwen/Qwen2.5-1.5B-Instruct \
  --port 8000 --gpu-memory-utilization 0.75 --enforce-eager \
  --max-model-len 16384 --no-enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'
```

`--cache-mode global` executes zero PolyTier-specific code paths — the
patch that installs the partition router is only imported when
`TIERBENCH_CACHE_MODE=partitioned`. Set `lmcache_config.yaml`'s
`cache_policy` field (e.g. `LRU`, `FIFO`, `LFU`, `MRU`, `ARC`, `PGDSF`,
`S3FIFO`) to choose the global baseline under `--cache-mode global`.

## Reproducing the thesis results

Each thesis chapter's evidence maps to one script and one output directory
under `bench/results/` (gitignored — regenerate, don't expect it checked in).

| Thesis result | Script | Notes |
|---|---|---|
| Ch.3 single-workload policy sweep (Table `tab:tier-behaviour`, Fig. `fig:policy-crossover`) | `watched_run_sequence.sh` over `run_matrix_benchmark.py`, one policy at a time | 7 policies × 3 workloads, unmixed |
| Ch.3 mixed-workload 33/33/33 and 70/30 (Table `tab:mixed-equal-all`, §`subsec:mixed_skewed`) | `run_matrix_benchmark.py` with `mixed_workloads.py` | vary the target split passed to `mixed_workloads.py` |
| Ch.3 hardware bandwidth (Table `tab:hw-bandwidth`) | `hardware_bandwidth.py` | standalone, no server needed |
| Ch.7 RQ1 — best config vs. full 7-policy pool (§`sec:rq1`) | `run_matrix_benchmark.py`, `--cache-mode partitioned` vs. each `global` baseline | both 33/33/33 and 70/30 |
| Ch.7 RQ1 quota-robustness check (Table `tab:rq7-quota-robustness`) | same, with `TIERBENCH_QUOTA_OVERRIDE` set to the alternative split | |
| Ch.7 RQ2 — aggressor-load isolation (§`sec:rq2`, Fig. `fig:rq3-fullcurve-allpolicies`) | `rerun_rq3_experiment.py` | run once per baseline system; `capacity_probe.py` first to sanity-check load rates |
| Ch.7 RQ3 — quota-split sensitivity (§`sec:rq3-quota-sensitivity`) | `rerun_rq3_experiment.py` with `TIERBENCH_QUOTA_OVERRIDE` swapped between the aggressor-favoring and equal splits | |
| Ch.7 RQ4 — mechanism overhead (Table `tab:rq5-overhead`) | `run_rq5_isolated.py` (preferred: one subprocess per policy) or `micro_benchmark_rq5.py` (single-process, faster but can cross-contaminate) | |
| Discussion — dynamic vs. fixed quota | `TIERBENCH_DYNAMIC_QUOTA=1` on top of the RQ1 33/33/33 and 70/30 runs | |
| Figures throughout | `plot_rq3_results.py` (RQ2/RQ3 curves); other figures are generated by one-off scripts under `Scripts/` in the thesis repo, not this repo |

`show_result.py <path/to/result_*.json>` and `stall_report.py` are for
ad-hoc inspection while a run is in progress or after it finishes, not
part of the pipeline above.

## Status

Research code for an MSc thesis, not production-hardened. Several real
concurrency/correctness bugs were found and fixed during development
(disk-tier eviction races, eviction-target deadlocks under high
concurrency, candidate-count bookkeeping desync). `bench/results/`,
`lmcache_disk/`, and `bench/data_cache/` are gitignored (generated/
regenerable, not source).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
