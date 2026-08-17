"""Capacity probe for the RQ3 rerun: finds the real sustainable combined
throughput of RAG+ToolAgent (the two victim workloads) on this exact
config (Qwen2.5-1.5B-Instruct, eager mode, up to 16k context, DRAM 2GB /
CXL 6GB / NVMe, on this testbed) -- so the rerun's aggressor rate range can be
calibrated against the server's actual compute ceiling instead of a
guessed base rate.

Why this matters: the previous aggressor experiment used 2 req/s per
victim + a 1x-8x aggressor multiplier (peaking at ~20 req/s combined) and
saw TTFT P99 track almost identically across Global LRU, Global FIFO, and
PolyTier at every phase -- a sign the shared GPU compute/request queue was
already saturated well before the cache-tiering effect could show up in
TTFT (DRAM hit share still diverged sharply between systems, so the
tiering mechanism itself was working -- the *load level* just wasn't a
fair test of whether tiering affects latency).

Method: single continuous server session (cache_mode=global/LRU -- policy
choice doesn't matter for a raw compute-ceiling probe), replaying a ramp
of short fixed-rate phases (RAG + ToolAgent only, 50/50, no aggressor).
For each phase, reports:
  - ttft P50/P90/P99 for that phase's own arrivals
  - finish_ratio: (last request's completion time - phase's nominal end)
    relative to the phase's own duration. ~1.0 means the phase's own
    requests finished right around when the phase itself ended (keeping
    up); growing well past 1.0 means a backlog is forming (the phase
    could not be served in real time at that rate).
The "knee" is the last rate where finish_ratio stays close to 1.0 and
TTFT P99 hasn't diverged sharply from the lower rates.
"""
import argparse
import asyncio
import json
import os
import time

from aggressor_workloads import _poisson_arrivals
from load_driver import run_trace_replay
from metrics import _aggregate_one_group
from mixed_workloads import _tag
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
from trace_workloads import build_trace_content_pool
from workloads import build_rag_requests


def build_ramp(rates_rps: list[float], phase_duration_s: float, seed: int = 0):
    import random

    rng = random.Random(seed)
    phases = []
    t0 = 0.0
    for i, rate in enumerate(rates_rps):
        t1 = t0 + phase_duration_s
        phases.append({"index": i, "rate_rps": rate, "start_s": t0, "end_s": t1})
        t0 = t1
    total_duration_s = t0

    rag_arrivals, tool_arrivals = [], []
    for ph in phases:
        half = ph["rate_rps"] / 2.0
        rag_arrivals.extend(_poisson_arrivals(rng, half, ph["start_s"], ph["end_s"]))
        tool_arrivals.extend(_poisson_arrivals(rng, half, ph["start_s"], ph["end_s"]))

    rag_units = build_rag_requests(n_docs=40, n_requests=len(rag_arrivals), seed=seed, zipf_s=0.99)
    tool_units = build_trace_content_pool("toolagent", len(tool_arrivals), seed=seed)
    for u in rag_units:
        _tag(u)
    for u in tool_units:
        _tag(u)

    merged = list(zip(rag_units, rag_arrivals)) + list(zip(tool_units, tool_arrivals))
    merged.sort(key=lambda pair: pair[1])
    units = [u for u, _ in merged]
    arrival_times_s = [a for _, a in merged]
    print(
        f"capacity_probe: built {len(units)} requests over {total_duration_s:.0f}s, "
        f"rates={rates_rps}"
    )
    return units, arrival_times_s, phases, total_duration_s


def summarize_phases(results, phases, experiment_start_ts):
    rows = []
    for ph in phases:
        abs_start = experiment_start_ts + ph["start_s"]
        abs_end = experiment_start_ts + ph["end_s"]
        phase_dur = ph["end_s"] - ph["start_s"]
        group = [r for r in results if abs_start <= r.start_ts < abs_end]
        stats = _aggregate_one_group(group, phase_dur)
        if group:
            last_finish = max(r.start_ts + r.e2e_s for r in group)
            finish_ratio = (last_finish - abs_end) / phase_dur + 1.0
        else:
            finish_ratio = 0.0
        rows.append({
            "rate_rps": ph["rate_rps"],
            "n_requests": stats["n_requests"],
            "n_success": stats["n_success"],
            "drop_pct": 100.0 * (1 - stats["n_success"] / stats["n_requests"]) if stats["n_requests"] else 0.0,
            "ttft_p50": stats["ttft_s"]["p50"],
            "ttft_p90": stats["ttft_s"]["p90"],
            "ttft_p99": stats["ttft_s"]["p99"],
            "finish_ratio": finish_ratio,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", default="0.25,0.5,1.0,1.5,2.0,3.0,4.0")
    ap.add_argument("--phase-duration-s", type=float, default=40.0)
    ap.add_argument("--dram-gb", type=float, default=2.0)
    ap.add_argument("--cxl-gb", type=float, default=6.0)
    ap.add_argument("--max-concurrency", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=os.path.expanduser("~/tiering/bench/results/rq3_capacity_probe"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    rates_rps = [float(x) for x in args.rates.split(",")]
    units, arrival_times_s, phases, total_duration_s = build_ramp(
        rates_rps, args.phase_duration_s, seed=args.seed
    )

    set_dram_budget_gb(args.dram_gb)
    set_cxl_budget_gb(args.cxl_gb)
    set_cache_policy("LRU")

    log_path = os.path.join(args.outdir, "server_probe.log")
    proc = start_server(log_path, mixed_workload=True, cache_mode="global")
    try:
        if not wait_ready(timeout_s=180.0):
            raise RuntimeError(f"server failed to start, see {log_path}")

        experiment_start_ts = time.time()
        results = asyncio.run(
            run_trace_replay(units, arrival_times_s, url=URL, model=MODEL, max_concurrency=args.max_concurrency)
        )
        wall_clock_s = time.time() - experiment_start_ts

        rows = summarize_phases(results, phases, experiment_start_ts)
        json.dump(
            {"rates_rps": rates_rps, "phase_duration_s": args.phase_duration_s,
             "wall_clock_s": wall_clock_s, "rows": rows},
            open(os.path.join(args.outdir, "probe_result.json"), "w"), indent=2,
        )

        print(f"\n{'rate(rps)':>10} {'n':>5} {'success':>8} {'drop%':>7} "
              f"{'ttft_p50':>9} {'ttft_p90':>9} {'ttft_p99':>9} {'finish_ratio':>13}")
        for r in rows:
            print(f"{r['rate_rps']:>10.2f} {r['n_requests']:>5} {r['n_success']:>8} "
                  f"{r['drop_pct']:>6.1f}% {r['ttft_p50']:>9.2f} {r['ttft_p90']:>9.2f} "
                  f"{r['ttft_p99']:>9.2f} {r['finish_ratio']:>13.2f}")
        print(f"\ncapacity_probe: total wall_clock_s={wall_clock_s:.1f} "
              f"(nominal={total_duration_s:.0f}s) -> results/{args.outdir}")
    finally:
        stop_server(proc)


if __name__ == "__main__":
    main()
