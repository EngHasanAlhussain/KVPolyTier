#!/usr/bin/env python3
"""RQ3 aggressor experiment: two steady "victim" workloads (RAG, ToolAgent)
at a fixed request rate, one "aggressor" workload (Conversation) whose
request rate steps up across a sequence of phases (e.g. a 1x/2x/4x/8x
multiplier schedule) -- run once per "system under test" (Global LRU,
Global FIFO, PolyTier/partitioned) against the *same* arrival schedule and
content (fixed seed), to test whether PolyTier holds victim TTFT/hit-rate
steady as aggressor intensity scales, versus a global eviction policy that
has no notion of "workload" at all.

This deliberately reuses, rather than reimplements, every already-validated
piece of the existing benchmark harness:
  - real Mooncake trace content + Zipfian RAG content, chunk-aligned
    (trace_workloads.py, workloads.py)
  - the marker-based workload classification LMCache-side
    (mixed_workloads._tag + workload_tag_patch.py)
  - real streaming TTFT/TBT capture (load_driver.run_trace_replay)
  - per-workload DRAM/CXL/disk hit-rate and eviction-share telemetry
    (tier_stats.py)
  - server lifecycle management and --cache-mode wiring
    (run_matrix_benchmark.py's start_server/stop_server/wait_ready/
    set_cache_policy/set_dram_budget_gb/set_cxl_budget_gb)
What's new is purely: the phased arrival-rate schedule
(aggressor_workloads.py) and phase-windowed metrics aggregation
(phase_metrics.py).

Usage:
  python3 run_aggressor_experiment.py \\
      --systems global-LRU,global-FIFO,partitioned \\
      --phase-duration-s 180 --multipliers 1,2,4,8 \\
      --rag-rps 2.0 --toolagent-rps 2.0 --aggressor-base-rps 2.0 \\
      --dram-gb 2.0 --cxl-gb 6.0 --max-concurrency 64 \\
      --outdir results/rq3_aggressor
"""
import argparse
import asyncio
import json
import os
import time

from aggressor_workloads import build_aggressor_experiment
from load_driver import run_trace_replay
from metrics import aggregate
from phase_metrics import compute_phase_metrics
from run_matrix_benchmark import (
    MODEL,
    URL,
    set_cache_policy,
    set_cxl_budget_gb,
    set_dram_budget_gb,
    start_server,
    stop_server,
    wait_ready,
)

DEFAULT_QUOTA_OVERRIDE = {"conversation": 0.2, "rag": 0.4, "toolagent": 0.4}

# token -> (cache_mode, policy_label). policy_label is only meaningful (used
# to set the single global cache_policy) when cache_mode == "global"; for
# "partitioned" it's purely an output-file/report label.
SYSTEM_MAP = {
    "global-LRU": ("global", "LRU"),
    "global-FIFO": ("global", "FIFO"),
    "global-LFU": ("global", "LFU"),
    "global-ARC": ("global", "ARC"),
    "global-PGDSF": ("global", "PGDSF"),
    "global-S3FIFO": ("global", "S3FIFO"),
    "global-MRU": ("global", "MRU"),
    "partitioned": ("partitioned", "partitioned"),
}


def run_one_system(
    system_token: str, units: list, arrival_times_s: list[float], phases: list[dict],
    args: argparse.Namespace, outdir: str,
) -> dict:
    cache_mode, policy_label = SYSTEM_MAP[system_token]
    print(f"\n=== SYSTEM: {system_token} (cache_mode={cache_mode}, policy={policy_label}) ===", flush=True)

    set_dram_budget_gb(args.dram_gb)
    set_cxl_budget_gb(args.cxl_gb)
    if cache_mode == "global":
        set_cache_policy(policy_label)
    # Harmless when cache_mode == "global" -- partitioned_tier_patch (the
    # only reader of this env var) is never installed unless
    # TIERBENCH_CACHE_MODE=partitioned, see serve_with_cxl.py.
    os.environ["TIERBENCH_QUOTA_OVERRIDE"] = json.dumps(args.quota_override)

    log_path = os.path.join(outdir, f"server_{system_token}.log")
    proc = start_server(log_path, mixed_workload=True, cache_mode=cache_mode)

    try:
        if not wait_ready(timeout_s=180.0):
            raise RuntimeError(f"server failed to start for {system_token}, see {log_path}")

        experiment_start_ts = time.time()
        results = asyncio.run(
            run_trace_replay(units, arrival_times_s, url=URL, model=MODEL, max_concurrency=args.max_concurrency)
        )
        wall_clock_s = time.time() - experiment_start_ts

        global_summary = aggregate(results, wall_clock_s)
        phase_summary = compute_phase_metrics(results, log_path, experiment_start_ts, phases)

        run_result = {
            "system": system_token,
            "cache_mode": cache_mode,
            "policy_label": policy_label,
            "quota_override": args.quota_override if cache_mode == "partitioned" else None,
            "wall_clock_s": wall_clock_s,
            "global": global_summary,
            "phases": phase_summary,
        }

        out_path = os.path.join(outdir, f"result_{system_token}.json")
        json.dump(run_result, open(out_path, "w"), indent=2)

        print(
            f"  overall: n_success={global_summary['n_success']}/{global_summary['n_requests']} "
            f"ttft_p50={global_summary['ttft_s']['p50']:.3f}s",
            flush=True,
        )
        for ph in phase_summary:
            rag = ph["latency_by_workload"].get("rag", {})
            tool = ph["latency_by_workload"].get("toolagent", {})
            conv = ph["latency_by_workload"].get("conversation", {})
            print(
                f"  phase {ph['index']} (x{ph['multiplier']}, aggressor={ph['aggressor_rps']:.1f}rps): "
                f"rag_ttft_p99={rag.get('ttft_s', {}).get('p99', 0):.3f}s "
                f"(n={rag.get('n_success', 0)}/{rag.get('n_requests', 0)}) | "
                f"tool_ttft_p99={tool.get('ttft_s', {}).get('p99', 0):.3f}s "
                f"(n={tool.get('n_success', 0)}/{tool.get('n_requests', 0)}) | "
                f"conv n={conv.get('n_success', 0)}/{conv.get('n_requests', 0)}",
                flush=True,
            )
        return run_result
    finally:
        stop_server(proc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="global-LRU,global-FIFO,partitioned")
    ap.add_argument("--phase-duration-s", type=float, default=180.0)
    ap.add_argument("--multipliers", default="1,2,4,8")
    ap.add_argument("--rag-rps", type=float, default=2.0)
    ap.add_argument("--toolagent-rps", type=float, default=2.0)
    ap.add_argument("--aggressor-base-rps", type=float, default=2.0)
    ap.add_argument("--rag-docs", type=int, default=40)
    ap.add_argument("--rag-zipf-s", type=float, default=0.99)
    ap.add_argument("--dram-gb", type=float, default=2.0)
    ap.add_argument("--cxl-gb", type=float, default=6.0)
    ap.add_argument("--max-concurrency", type=int, default=64)
    ap.add_argument(
        "--quota-override", type=json.loads, default=DEFAULT_QUOTA_OVERRIDE,
        help='JSON object, e.g. \'{"conversation":0.2,"rag":0.4,"toolagent":0.4}\' -- '
             "only affects --cache-mode partitioned systems; see partition_config.py.",
    )
    ap.add_argument("--seed", type=int, default=0, help="same seed used for every system, for a fair comparison")
    ap.add_argument("--outdir", default=os.path.expanduser("~/tiering/bench/results/rq3_aggressor"))
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    systems = args.systems.split(",")
    for s in systems:
        if s not in SYSTEM_MAP:
            raise ValueError(f"unknown system {s!r}, expected one of {list(SYSTEM_MAP)}")
    multipliers = [float(x) for x in args.multipliers.split(",")]

    print("Building aggressor-experiment traffic (shared across every system)...", flush=True)
    units, arrival_times_s, phases = build_aggressor_experiment(
        phase_duration_s=args.phase_duration_s,
        multipliers=multipliers,
        rag_rps=args.rag_rps,
        toolagent_rps=args.toolagent_rps,
        aggressor_base_rps=args.aggressor_base_rps,
        rag_docs=args.rag_docs,
        rag_zipf_s=args.rag_zipf_s,
        seed=args.seed,
    )
    json.dump(
        {"phases": phases, "n_units": len(units), "total_duration_s": phases[-1]["end_s"]},
        open(os.path.join(args.outdir, "experiment_schedule.json"), "w"), indent=2,
    )

    all_results = []
    for system_token in systems:
        all_results.append(run_one_system(system_token, units, arrival_times_s, phases, args, args.outdir))

    json.dump(all_results, open(os.path.join(args.outdir, "all_systems_summary.json"), "w"), indent=2)
    print(f"\n=== RQ3 AGGRESSOR EXPERIMENT COMPLETE -> {args.outdir} ===")


if __name__ == "__main__":
    main()
