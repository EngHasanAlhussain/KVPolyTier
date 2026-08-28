#!/usr/bin/env python3
"""RQ3 aggressor experiment, RECALIBRATED against capacity_probe.py's
measured throughput knee (a sharp cliff between 4.0 and 4.5 combined
req/s for RAG+ToolAgent content on this Qwen2.5-1.5B/eager/16k-context/
DRAM=2GB config on this testbed -- TTFT P99 jumps 5x, 2.2s -> 11.0s, right at
that boundary, and never recovers above it).

The first aggressor-experiment run (run_aggressor_experiment.py, rag_rps=
2.0/toolagent_rps=2.0/aggressor_base_rps=2.0) put even its *1x* phase at
6 req/s combined -- already past the knee -- so TTFT was dominated by
compute-queue saturation at every phase, for every system, masking
whatever the cache-tiering mechanism itself was doing to latency (DRAM
hit share still diverged sharply between systems in that run, so the
*mechanism* was working; the *load level* just wasn't a fair TTFT test).

This run keeps the peak (8x) phase at 3.0 req/s combined, comfortably
under the ~4.0-4.3 req/s knee, so a TTFT difference between systems can
be attributed to cache placement rather than queueing:
  rag_rps=0.5, toolagent_rps=0.5 (steady, combined victims = 1.0 rps)
  aggressor_base_rps=0.25, multipliers 1/2/4/8 -> 0.25/0.5/1.0/2.0 rps
  combined per phase: 1.25 / 1.5 / 2.0 / 3.0 rps

Reuses every already-validated piece unchanged:
  - aggressor_workloads.build_aggressor_experiment (phased arrival
    schedule + real trace/RAG content -- same function, just called with
    different rate arguments)
  - run_matrix_benchmark's server lifecycle + budget/policy helpers
  - load_driver.run_trace_replay (real streaming TTFT/TBT capture)
  - metrics.aggregate
  - phase_metrics.compute_phase_metrics -- extended (additively, see that
    module) with warmup_s exclusion and a per-workload finish_ratio, but
    unchanged in every other respect and still the default (warmup_s=0.0)
    for any caller that doesn't pass it.

New in this script specifically: a per-phase warmup_s (traffic keeps
flowing at the phase's target rate for the whole phase; only the
*metrics* window is delayed by warmup_s, so cache state reaches
steady-state at that phase's rate before anything gets counted), and a
flat per-(system, phase, workload) CSV export alongside the existing
JSON, for direct spreadsheet/plotting use.

Usage:
  python3 rerun_rq3_experiment.py \\
      --systems global-LRU,global-FIFO,partitioned \\
      --phase-duration-s 180 --multipliers 1,2,4,8 --warmup-s 30 \\
      --rag-rps 0.5 --toolagent-rps 0.5 --aggressor-base-rps 0.25 \\
      --dram-gb 2.0 --cxl-gb 6.0 --max-concurrency 64 \\
      --outdir results/rq3_rerun
"""
import argparse
import asyncio
import csv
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

CSV_FIELDS = [
    "system", "phase_index", "multiplier", "aggressor_rps", "workload",
    "n_requests", "n_success", "drop_pct",
    "ttft_p50", "ttft_p90", "ttft_p99",
    "tbt_p50", "tbt_p90", "tbt_p99",
    "finish_ratio",
    "dram_hit_rate", "cxl_hit_rate", "disk_hit_rate",
    "n_dram_evictions_suffered",
]


def _csv_rows_for_system(system_token: str, run_result: dict) -> list[dict]:
    rows = []
    for ph in run_result["phases"]:
        tiering = ph["tiering_by_workload"]
        for workload, lat in ph["latency_by_workload"].items():
            tier = tiering.get(workload, {})
            n_req = lat["n_requests"]
            n_ok = lat["n_success"]
            rows.append({
                "system": system_token,
                "phase_index": ph["index"],
                "multiplier": ph["multiplier"],
                "aggressor_rps": ph["aggressor_rps"],
                "workload": workload,
                "n_requests": n_req,
                "n_success": n_ok,
                "drop_pct": round(100.0 * (1 - n_ok / n_req), 2) if n_req else 0.0,
                "ttft_p50": round(lat["ttft_s"]["p50"], 4),
                "ttft_p90": round(lat["ttft_s"]["p90"], 4),
                "ttft_p99": round(lat["ttft_s"]["p99"], 4),
                "tbt_p50": round(lat["tbt_s"]["p50"], 4),
                "tbt_p90": round(lat["tbt_s"]["p90"], 4),
                "tbt_p99": round(lat["tbt_s"]["p99"], 4),
                "finish_ratio": round(lat.get("finish_ratio", 0.0), 3),
                "dram_hit_rate": round(tier.get("dram_hit_rate", 0.0), 4),
                "cxl_hit_rate": round(tier.get("cxl_hit_rate", 0.0), 4),
                "disk_hit_rate": round(tier.get("disk_hit_rate", 0.0), 4),
                "n_dram_evictions_suffered": tier.get("n_dram_evictions_suffered", 0),
            })
    return rows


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
    os.environ["TIERBENCH_QUOTA_OVERRIDE"] = json.dumps(args.quota_override)

    log_path = os.path.join(outdir, f"server_{system_token}.log")
    # Picked up by queue_time_patch.py, opt-in per-request queue-wait vs
    # prefill+KV-fetch timing breakdown (real vllm engine timestamps, not
    # inferred) -- harmless if unset, defaults to /tmp/reqlatency.log.
    os.environ["TIERBENCH_REQLATENCY_LOG"] = os.path.abspath(os.path.join(outdir, f"reqlatency_{system_token}.log"))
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
        phase_summary = compute_phase_metrics(
            results, log_path, experiment_start_ts, phases, warmup_s=args.warmup_s
        )

        run_result = {
            "system": system_token,
            "cache_mode": cache_mode,
            "policy_label": policy_label,
            "experiment_start_ts": experiment_start_ts,
            "quota_override": args.quota_override if cache_mode == "partitioned" else None,
            "warmup_s": args.warmup_s,
            "wall_clock_s": wall_clock_s,
            "global": global_summary,
            "phases": phase_summary,
        }

        out_path = os.path.join(outdir, f"result_{system_token}.json")
        json.dump(run_result, open(out_path, "w"), indent=2)

        print(
            f"  overall: n_success={global_summary['n_success']}/{global_summary['n_requests']} "
            f"ttft_p50={global_summary['ttft_s']['p50']:.3f}s wall_clock={wall_clock_s:.0f}s "
            f"(nominal={phases[-1]['end_s']:.0f}s)",
            flush=True,
        )
        for ph in phase_summary:
            rag = ph["latency_by_workload"].get("rag", {})
            tool = ph["latency_by_workload"].get("toolagent", {})
            conv = ph["latency_by_workload"].get("conversation", {})
            print(
                f"  phase {ph['index']} (x{ph['multiplier']}, aggressor={ph['aggressor_rps']:.2f}rps, "
                f"warmup={ph['warmup_s']:.0f}s): "
                f"rag_ttft_p99={rag.get('ttft_s', {}).get('p99', 0):.3f}s "
                f"finish_ratio={rag.get('finish_ratio', 0):.2f} "
                f"(n={rag.get('n_success', 0)}/{rag.get('n_requests', 0)}) | "
                f"tool_ttft_p99={tool.get('ttft_s', {}).get('p99', 0):.3f}s "
                f"finish_ratio={tool.get('finish_ratio', 0):.2f} "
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
    ap.add_argument("--warmup-s", type=float, default=30.0,
                     help="seconds excluded from the start of each phase's metrics window "
                          "(traffic still flows at the phase's rate throughout -- only "
                          "measurement is delayed, so cache state reaches steady-state first)")
    ap.add_argument("--rag-rps", type=float, default=0.5)
    ap.add_argument("--toolagent-rps", type=float, default=0.5)
    ap.add_argument("--aggressor-base-rps", type=float, default=0.25)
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
    ap.add_argument("--outdir", default=os.path.expanduser("~/tiering/bench/results/rq3_rerun"))
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    systems = args.systems.split(",")
    for s in systems:
        if s not in SYSTEM_MAP:
            raise ValueError(f"unknown system {s!r}, expected one of {list(SYSTEM_MAP)}")
    multipliers = [float(x) for x in args.multipliers.split(",")]

    if args.warmup_s * 2 >= args.phase_duration_s:
        raise ValueError(
            f"--warmup-s {args.warmup_s} leaves too little of --phase-duration-s "
            f"{args.phase_duration_s} to measure anything meaningful"
        )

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
        {"phases": phases, "n_units": len(units), "total_duration_s": phases[-1]["end_s"],
         "warmup_s": args.warmup_s, "calibration_note":
         "rates calibrated against capacity_probe.py's measured knee (4.0-4.5 rps combined "
         "RAG+ToolAgent on this config); peak 8x phase totals 3.0 rps combined, ~1.3 rps "
         "under the knee"},
        open(os.path.join(args.outdir, "experiment_schedule.json"), "w"), indent=2,
    )

    all_results = []
    csv_rows = []
    for system_token in systems:
        run_result = run_one_system(system_token, units, arrival_times_s, phases, args, args.outdir)
        all_results.append(run_result)
        csv_rows.extend(_csv_rows_for_system(system_token, run_result))

    json.dump(all_results, open(os.path.join(args.outdir, "all_systems_summary.json"), "w"), indent=2)

    csv_path = os.path.join(args.outdir, "all_systems_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\n=== RQ3 RERUN COMPLETE -> {args.outdir} (JSON + {csv_path}) ===")


if __name__ == "__main__":
    main()
