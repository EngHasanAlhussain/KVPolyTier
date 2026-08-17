#!/usr/bin/env python3
"""Sweeps a (workload x cache_policy) matrix, driving each cell against
vLLM+LMCache (CXL tiering enabled), and writes structured per-cell JSON
results plus a combined summary.

Three workload classes:
- "conversation" and "toolagent": real Mooncake (FAST'25) production trace
  replay -- real arrival timestamps, real KV-cache block reuse patterns
  (see trace_workloads.py). No synthetic arrival process; this literally
  replays the actual recorded traffic.
- "rag": no matching public trace exists, so this stays a synthetic
  Poisson-arrival generator, but with Zipfian-skewed document popularity
  (see workloads.py) instead of uniform round-robin cycling.
- "mixed": the three above interleaved onto one unified arrival timeline at
  a target 40% Conversation / 40% RAG / 20% ToolAgent request-count split
  (see mixed_workloads.py) -- tests whether one static global cache policy
  suffers cross-workload "policy interference" (e.g. one workload's content
  crowding another's out of DRAM) versus each workload's own dedicated,
  isolated single-workload run.

Usage:
  python3 run_matrix_benchmark.py \
      --workloads conversation,toolagent,rag --policies LRU,FIFO,LFU \
      --outdir results/run1

  python3 run_matrix_benchmark.py \
      --workloads mixed --policies LRU,FIFO,LFU \
      --trace-window-s 600 --outdir results/mixed_run1
"""
import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import time

import httpx

from load_driver import run_poisson_trace, run_trace_replay
from metrics import aggregate
from mixed_workloads import build_mixed_stream
from tier_stats import compute_per_workload_tier_stats, compute_tier_stats, parse_log
from trace_workloads import build_trace_units, estimate_trace_unique_chunks
from working_set import estimate_unique_chunks
from workloads import build_rag_requests

TIERING_DIR = os.path.expanduser("~/tiering")
CONFIG_PATH = os.path.join(TIERING_DIR, "lmcache_config.yaml")
DISK_CACHE_DIR = os.path.join(TIERING_DIR, "lmcache_disk")
LAUNCHER = os.path.join(TIERING_DIR, "serve_with_cxl.py")
VENV_PYTHON = os.path.expanduser("~/.venv/bin/python3")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PORT = 8000
URL = f"http://localhost:{PORT}/v1/completions"
MODELS_URL = f"http://localhost:{PORT}/v1/models"

TRACE_WORKLOADS = {"conversation", "toolagent"}
MIXED_WORKLOAD = "mixed"

# Populated by build_workload_units() for "mixed" so main() can print/persist
# the realized per-workload split (post ToolAgent-subsampling -- see
# mixed_workloads.py) alongside the matrix summary.
MIXED_BREAKDOWN: dict = {}

# 28 layers * 2 (k/v) * 256 tokens/chunk * 2 kv_heads * 128 head_dim * 2 bytes
# (bf16), for Qwen2.5-1.5B-Instruct with chunk_size=256 -- confirmed against
# the live CxlBackend init log ("slot=7340032") during earlier runs.
CHUNK_BYTES = 7340032


def set_cache_policy(policy: str) -> None:
    text = open(CONFIG_PATH).read()
    text = re.sub(r'cache_policy: ".*"', f'cache_policy: "{policy}"', text)
    open(CONFIG_PATH, "w").write(text)


def set_dram_budget_gb(gb: float) -> None:
    text = open(CONFIG_PATH).read()
    text = re.sub(r"max_local_cpu_size: .*", f"max_local_cpu_size: {gb:.3f}", text)
    open(CONFIG_PATH, "w").write(text)


def set_cxl_budget_gb(gb: float) -> None:
    text = open(CONFIG_PATH).read()
    text = re.sub(r"cxl.max_cxl_size: .*", f"cxl.max_cxl_size: {gb:.3f}", text)
    open(CONFIG_PATH, "w").write(text)


def start_server(log_path: str, mixed_workload: bool = False, cache_mode: str = "global") -> subprocess.Popen:
    env = dict(os.environ)
    env["LMCACHE_CONFIG_FILE"] = CONFIG_PATH
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    if mixed_workload:
        # Activates workload_tag_patch.py's LMCacheEngine.store/retrieve
        # classification -- see that module's install() docstring for why
        # this is opt-in via env var rather than always-on.
        env["TIERBENCH_MIXED_WORKLOAD"] = "1"
    env["TIERBENCH_CACHE_MODE"] = cache_mode
    if os.path.isdir(DISK_CACHE_DIR):
        subprocess.run(["rm", "-rf", DISK_CACHE_DIR])
    os.makedirs(DISK_CACHE_DIR, exist_ok=True)

    cmd = [
        VENV_PYTHON, LAUNCHER, "serve", MODEL,
        "--port", str(PORT),
        "--gpu-memory-utilization", "0.75",
        "--enforce-eager",
        "--max-model-len", "16384",
        "--no-enable-prefix-caching",
        "--kv-transfer-config",
        '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}',
    ]
    logf = open(log_path, "w")
    proc = subprocess.Popen(
        cmd, cwd=TIERING_DIR, env=env, stdout=logf, stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=15)
    except Exception:
        pass
    subprocess.run(["pkill", "-9", "-f", "VLLM::EngineCore"])
    time.sleep(3)


def wait_ready(timeout_s: float = 180.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(MODELS_URL, timeout=3.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(3.0)
    return False


def build_workload_units(name: str, args: argparse.Namespace):
    """Returns (units, arrival_times_s). arrival_times_s is a real,
    per-unit relative-arrival-time list for trace-replay and mixed
    workloads, or None for rag (which uses a synthetic Poisson process
    instead)."""
    if name in TRACE_WORKLOADS:
        units, arrival_times_s = build_trace_units(
            name, window_s=args.trace_window_s, max_output_tokens=args.trace_max_output_tokens,
        )
        return units, arrival_times_s
    if name == "rag":
        n_requests = int(args.lambda_rps * args.duration_s * 1.2)  # headroom over expected draw count
        units = build_rag_requests(
            n_docs=args.rag_docs, n_requests=n_requests, seed=0, zipf_s=args.rag_zipf_s,
        )
        return units, None
    if name == MIXED_WORKLOAD:
        weights = {
            "conversation": args.mix_conversation,
            "rag": args.mix_rag,
            "toolagent": args.mix_toolagent,
        }
        units, arrival_times_s, breakdown = build_mixed_stream(
            window_s=args.trace_window_s, weights=weights, seed=0,
            rag_docs=args.rag_docs, rag_zipf_s=args.rag_zipf_s,
            trace_max_output_tokens=args.trace_max_output_tokens,
        )
        MIXED_BREAKDOWN.update(breakdown)
        print(
            f"  mixed breakdown: n_conversation={breakdown['n_conversation']} "
            f"({breakdown['pct_conversation']:.1%}), n_rag={breakdown['n_rag']} "
            f"({breakdown['pct_rag']:.1%}), n_toolagent={breakdown['n_toolagent']} "
            f"({breakdown['pct_toolagent']:.1%})"
        )
        return units, arrival_times_s
    raise ValueError(f"unknown workload {name}")


def run_cell(
    workload: str, policy: str, units: list, arrival_times_s,
    dram_gb: float, cxl_gb: float, args: argparse.Namespace, outdir: str,
) -> dict:
    label = f"{workload}_{policy}"
    print(
        f"\n=== CELL: workload={workload} policy={policy} cache_mode={args.cache_mode} "
        f"dram_gb={dram_gb:.3f} cxl_gb={cxl_gb:.3f} ===", flush=True,
    )

    if args.cache_mode == "global":
        set_cache_policy(policy)
    # In partitioned mode, per-(workload,tier) policies come from
    # partition_config.POLICY_CONFIG on the server side, not this file --
    # the single global cache_policy YAML key is unused by
    # PartitionedPolicyRouter, so it's left untouched rather than written
    # with a misleading value. `policy`/`--policies` is just this cell's
    # output-file label in partitioned mode (pass e.g. --policies
    # partitioned for one cell, since sweeping LRU/FIFO/LFU here wouldn't
    # change anything -- see partition_config.py for what to edit instead).
    set_dram_budget_gb(dram_gb)
    set_cxl_budget_gb(cxl_gb)
    log_path = os.path.join(outdir, f"server_{label}.log")
    proc = start_server(
        log_path, mixed_workload=(workload == MIXED_WORKLOAD), cache_mode=args.cache_mode,
    )

    try:
        if not wait_ready(timeout_s=180.0):
            raise RuntimeError(f"server failed to start for {label}, see {log_path}")

        start_ts = time.time()
        if arrival_times_s is not None:
            results = asyncio.run(
                run_trace_replay(
                    units, arrival_times_s, url=URL, model=MODEL,
                    max_concurrency=args.max_concurrency,
                )
            )
        else:
            results = asyncio.run(
                run_poisson_trace(
                    units, lambda_rps=args.lambda_rps, duration_s=args.duration_s,
                    url=URL, model=MODEL, seed=0, max_concurrency=args.max_concurrency,
                )
            )
        end_ts = time.time()
        wall_clock_s = end_ts - start_ts

        latency_summary = aggregate(results, wall_clock_s)
        events = parse_log(log_path, start_ts=start_ts, end_ts=end_ts)
        tier_summary = compute_tier_stats(events)

        cell_result = {
            "workload": workload,
            "policy": policy,
            "cache_mode": args.cache_mode,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "dram_budget_gb": dram_gb,
            "cxl_budget_gb": cxl_gb,
            "latency": latency_summary,
            "tiering": {k: v for k, v in tier_summary.items() if "curve" not in k},
            "occupancy_curves": {
                "dram": tier_summary["dram_occupancy_curve"],
                "cxl": tier_summary["cxl_occupancy_curve"],
                "disk": tier_summary["disk_occupancy_curve"],
            },
        }

        if workload == MIXED_WORKLOAD:
            per_workload_tiering = compute_per_workload_tier_stats(events)
            cell_result["tiering_by_workload"] = per_workload_tiering
            cell_result["mixed_breakdown"] = dict(MIXED_BREAKDOWN)

        out_path = os.path.join(outdir, f"result_{label}.json")
        json.dump(cell_result, open(out_path, "w"), indent=2)
        print(
            f"  n_success={latency_summary['n_success']}/{latency_summary['n_requests']} "
            f"ttft_p50={latency_summary['ttft_s']['p50']:.3f}s "
            f"tbt_p50={latency_summary['tbt_s']['p50']:.4f}s "
            f"dram_hit_rate={tier_summary['dram_hit_rate']:.2%} "
            f"cxl_hit_rate={tier_summary['cxl_hit_rate']:.2%} "
            f"disk_hit_rate={tier_summary['disk_hit_rate']:.2%} "
            f"disk_io_mb={tier_summary['disk_io_total_mb']:.1f}",
            flush=True,
        )
        if workload == MIXED_WORKLOAD:
            for w, wstats in cell_result["tiering_by_workload"].items():
                if w == "_eviction_share_of_total":
                    print(f"  eviction victim share: {wstats}", flush=True)
                    continue
                w_lat = latency_summary["by_workload"].get(w, {})
                print(
                    f"    [{w}] n={w_lat.get('n_success', 0)}/{w_lat.get('n_requests', 0)} "
                    f"ttft_p50={w_lat.get('ttft_s', {}).get('p50', 0.0):.3f}s "
                    f"dram={wstats['dram_hit_rate']:.2%} cxl={wstats['cxl_hit_rate']:.2%} "
                    f"disk={wstats['disk_hit_rate']:.2%} "
                    f"dram_evictions_suffered={wstats['n_dram_evictions_suffered']}",
                    flush=True,
                )
        return cell_result
    finally:
        stop_server(proc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", default="conversation,toolagent,rag")
    ap.add_argument("--policies", default="LRU,FIFO,LFU")
    ap.add_argument("--max-concurrency", type=int, default=64)
    # Trace-replay (conversation, toolagent) params.
    ap.add_argument(
        "--trace-window-s", type=float, default=60.0,
        help="Real Mooncake trace replay window in seconds -- how much of "
             "the real recorded traffic to replay. Real production traffic "
             "is far denser than any synthetic pool we built: even a short "
             "window produces a large unique working set (~13GB at 10s, "
             "~56GB at 60s), so this trades request volume against keeping "
             "the working set tractable on this box's hardware.",
    )
    ap.add_argument("--trace-max-output-tokens", type=int, default=256)
    # RAG (synthetic, Zipfian) params.
    ap.add_argument("--lambda-rps", type=float, default=8.0)
    ap.add_argument("--duration-s", type=float, default=150.0)
    ap.add_argument("--rag-docs", type=int, default=40)
    ap.add_argument(
        "--rag-zipf-s", type=float, default=0.99,
        help="Zipfian exponent for document popularity skew (0.99 is the "
             "standard YCSB default for cache/storage benchmarks).",
    )
    ap.add_argument(
        "--dram-fraction", type=float, default=0.25,
        help="max_local_cpu_size is set to this fraction of each workload's "
             "own estimated unique working set (not one global value), so "
             "every workload gets comparable *relative* memory pressure "
             "regardless of its absolute content size.",
    )
    ap.add_argument(
        "--cxl-fraction", type=float, default=0.5,
        help="cxl.max_cxl_size is set to this fraction of each workload's "
             "own estimated unique working set. Must be > dram-fraction and "
             "< 1.0 for genuine 3-tier spillover: content beyond what fits "
             "in DRAM+CXL combined can only be served by disk, exercising "
             "real disk reads/writes rather than CXL always absorbing "
             "every DRAM miss.",
    )
    ap.add_argument("--outdir", default=os.path.join(TIERING_DIR, "bench", "results", "run"))
    ap.add_argument(
        "--trace-dram-gb", type=float, default=2.0,
        help="Fixed absolute max_local_cpu_size for conversation/toolagent, "
             "independent of window length (unlike --dram-fraction, which "
             "is used for rag). Real trace working set grows ~linearly "
             "with window (most content is touched once per session, "
             "never revisited later), so sizing DRAM as a fraction of a "
             "cell's own total working set just makes DRAM grow in "
             "lockstep with window length and never creates real pressure "
             "-- confirmed empirically (4.77GB DRAM, 25% of a 57s window's "
             "18.7GB working set, still absorbed 95%+ of hits with almost "
             "no evictions). A small fixed cap forces genuine overflow to "
             "CXL/disk as accumulated content grows past it.",
    )
    ap.add_argument(
        "--trace-cxl-gb", type=float, default=6.0,
        help="Fixed absolute cxl.max_cxl_size for conversation/toolagent. See --trace-dram-gb.",
    )
    # Mixed-workload ("mixed") params.
    ap.add_argument(
        "--mix-conversation", type=float, default=0.4,
        help="Target share of the mixed stream's total request count that is real "
             "Conversation trace replay. Conversation's full real window volume is "
             "the anchor (never subsampled) that the other two shares are computed "
             "from -- see mixed_workloads.py.",
    )
    ap.add_argument("--mix-rag", type=float, default=0.4)
    ap.add_argument(
        "--mix-toolagent", type=float, default=0.2,
        help="Target share for ToolAgent. Real 600s ToolAgent volume is denser than "
             "this share implies relative to Conversation's anchor, so ToolAgent rows "
             "are randomly subsampled (each surviving row keeps its own real "
             "timestamp) down to the target count.",
    )
    ap.add_argument(
        "--cache-mode", choices=["global", "partitioned"], default="global",
        help="'global' (default): unchanged single-policy-per-tier baseline, "
             "identical to every prior run in this project. 'partitioned': "
             "activates PartitionedPolicyRouter (partitioned_tier_patch.py) "
             "-- each workload gets its own independent LRU/FIFO/LFU instance "
             "per tier per partition_config.POLICY_CONFIG, with quota-overage-"
             "based eviction-target selection, on the *same* shared DRAM/CXL/"
             "disk pools (capacity config is unchanged; only which workload's "
             "content gets evicted becomes workload-aware). Requires "
             "--workloads mixed (or any run where multiple workloads are "
             "actually present) to be a meaningful comparison against a prior "
             "global-mode run at the same window/mix.",
    )
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    workloads = args.workloads.split(",")
    policies = args.policies.split(",")

    print("Building workload request lists...", flush=True)
    unit_cache = {}
    arrival_cache = {}
    for w in workloads:
        units, arrivals = build_workload_units(w, args)
        unit_cache[w] = units
        arrival_cache[w] = arrivals
        span = f"{arrivals[-1]:.1f}s real replay" if arrivals is not None else "Poisson"
        print(f"  {w}: {len(units)} request units ({span})")

    print("Estimating per-workload unique working set...", flush=True)
    tokenizer = None
    dram_budget_gb = {}
    cxl_budget_gb = {}
    for w, units in unit_cache.items():
        if w == MIXED_WORKLOAD:
            # Fixed budget regardless of working set (same reasoning as the
            # trace workloads, and per the experiment's explicit requirement
            # to hold capacity identical to the single-workload runs) --
            # estimating a combined working set isn't needed to size it, so
            # skip the (comparatively expensive, tokenizer-based) estimate.
            d_budget, c_budget = args.trace_dram_gb, args.trace_cxl_gb
            dram_budget_gb[w], cxl_budget_gb[w] = d_budget, c_budget
            print(
                f"  {w}: DRAM budget {d_budget:.3f} GB (fixed), "
                f"CXL budget {c_budget:.3f} GB (fixed) -- same as single-workload "
                f"trace runs, per experiment design"
            )
            continue

        if w in TRACE_WORKLOADS:
            n_chunks = estimate_trace_unique_chunks(w, window_s=args.trace_window_s)
        else:
            if tokenizer is None:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(MODEL)
            n_chunks = estimate_unique_chunks(units, tokenizer)
        working_set_gb = n_chunks * CHUNK_BYTES / (1024**3)

        if w in TRACE_WORKLOADS:
            d_budget = args.trace_dram_gb
            c_budget = args.trace_cxl_gb
            print(
                f"  {w}: {n_chunks} unique chunks (~{working_set_gb:.2f} GB) "
                f"-> DRAM budget {d_budget:.3f} GB (fixed), "
                f"CXL budget {c_budget:.3f} GB (fixed) "
                f"[combined = {(d_budget + c_budget) / working_set_gb:.1%} of working set]"
            )
        else:
            d_budget = max(0.05, working_set_gb * args.dram_fraction)
            c_budget = max(d_budget + 0.05, working_set_gb * args.cxl_fraction)
            print(
                f"  {w}: {n_chunks} unique chunks (~{working_set_gb:.2f} GB) "
                f"-> DRAM budget {d_budget:.3f} GB ({args.dram_fraction:.0%}), "
                f"CXL budget {c_budget:.3f} GB ({args.cxl_fraction:.0%})"
            )
        dram_budget_gb[w] = d_budget
        cxl_budget_gb[w] = c_budget

    all_results = []
    for workload in workloads:
        for policy in policies:
            cell = run_cell(
                workload, policy, unit_cache[workload], arrival_cache[workload],
                dram_budget_gb[workload], cxl_budget_gb[workload],
                args, args.outdir,
            )
            all_results.append(cell)

    summary_path = os.path.join(args.outdir, "matrix_summary.json")
    json.dump(all_results, open(summary_path, "w"), indent=2)
    print(f"\n=== MATRIX SWEEP COMPLETE -> {summary_path} ===")


if __name__ == "__main__":
    main()
