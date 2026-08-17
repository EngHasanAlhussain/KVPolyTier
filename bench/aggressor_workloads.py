"""Builds the RQ3 aggressor-experiment traffic: two steady "victim"
workloads (RAG, ToolAgent) at a fixed Poisson rate for the whole
experiment, plus one "aggressor" workload (Conversation) whose Poisson
rate steps up across a sequence of fixed-duration phases (e.g. a
1x/2x/4x/8x multiplier schedule) -- to test whether PolyTier's soft-quota
partitioning holds victim QoS steady as aggressor load intensity scales,
versus a global eviction policy that has no notion of "workload" at all.

Real content for all three workloads reuses already-validated generators
(real Mooncake trace rows for Conversation/ToolAgent via
trace_workloads.build_trace_content_pool, Zipfian HotpotQA for RAG via
workloads.build_rag_requests) and the already-validated marker-tagging
mechanism (mixed_workloads._tag, which workload_tag_patch.py decodes
server-side to classify each stored/retrieved chunk). What's new here is
purely the *arrival-time schedule*: one constant-rate Poisson process for
each victim spanning the whole run, and one piecewise-constant-rate
Poisson process (one segment per phase) for the aggressor.
"""
import random

from trace_workloads import build_trace_content_pool
from workloads import RequestUnit, build_rag_requests

from mixed_workloads import _tag


def _poisson_arrivals(rng: random.Random, rate_rps: float, start_s: float, end_s: float) -> list[float]:
    """Exponential inter-arrival draws confined to [start_s, end_s)."""
    times = []
    t = start_s
    while True:
        t += rng.expovariate(rate_rps)
        if t >= end_s:
            break
        times.append(t)
    return times


def build_aggressor_experiment(
    phase_duration_s: float,
    multipliers: list[float],
    rag_rps: float,
    toolagent_rps: float,
    aggressor_base_rps: float,
    rag_docs: int = 40,
    rag_zipf_s: float = 0.99,
    seed: int = 0,
    max_output_tokens: int = 256,
    max_input_tokens: int = 16000,
) -> tuple[list[RequestUnit], list[float], list[dict]]:
    """Returns (units, arrival_times_s, phases) -- units/arrival_times_s
    already merged and sorted into one unified timeline (ready for
    load_driver.run_trace_replay, unmodified); phases is
    [{"index", "multiplier", "start_s", "end_s", "aggressor_rps"}, ...]
    for later phase-windowed metrics aggregation (see phase_metrics.py).
    """
    rng = random.Random(seed)
    total_duration_s = phase_duration_s * len(multipliers)

    phases = []
    t0 = 0.0
    for i, m in enumerate(multipliers):
        t1 = t0 + phase_duration_s
        phases.append({
            "index": i,
            "multiplier": m,
            "start_s": t0,
            "end_s": t1,
            "aggressor_rps": aggressor_base_rps * m,
        })
        t0 = t1

    # --- victims: one constant-rate Poisson process across the whole run ---
    rag_arrivals = _poisson_arrivals(rng, rag_rps, 0.0, total_duration_s)
    tool_arrivals = _poisson_arrivals(rng, toolagent_rps, 0.0, total_duration_s)

    # --- aggressor: independent Poisson segment per phase, rate steps at boundaries ---
    conv_arrivals: list[float] = []
    for ph in phases:
        conv_arrivals.extend(_poisson_arrivals(rng, ph["aggressor_rps"], ph["start_s"], ph["end_s"]))

    # --- real content, decoupled from the traces' own timestamps ---
    rag_units = build_rag_requests(
        n_docs=rag_docs, n_requests=len(rag_arrivals), seed=seed, zipf_s=rag_zipf_s
    )
    tool_units = build_trace_content_pool(
        "toolagent", len(tool_arrivals), seed=seed,
        max_output_tokens=max_output_tokens, max_input_tokens=max_input_tokens,
    )
    conv_units = build_trace_content_pool(
        "conversation", len(conv_arrivals), seed=seed,
        max_output_tokens=max_output_tokens, max_input_tokens=max_input_tokens,
    )

    for u in rag_units:
        _tag(u)
    for u in tool_units:
        _tag(u)
    for u in conv_units:
        _tag(u)

    merged = (
        list(zip(rag_units, rag_arrivals))
        + list(zip(tool_units, tool_arrivals))
        + list(zip(conv_units, conv_arrivals))
    )
    merged.sort(key=lambda pair: pair[1])
    units = [u for u, _ in merged]
    arrival_times_s = [a for _, a in merged]

    print(
        f"aggressor_workloads: rag={len(rag_arrivals)} (steady {rag_rps} rps), "
        f"toolagent={len(tool_arrivals)} (steady {toolagent_rps} rps), "
        f"conversation={len(conv_arrivals)} (phased {aggressor_base_rps}x"
        f"{multipliers} rps), total={len(units)} over {total_duration_s:.0f}s"
    )
    return units, arrival_times_s, phases


if __name__ == "__main__":
    units, arrivals, phases = build_aggressor_experiment(
        phase_duration_s=30.0, multipliers=[1, 2, 4, 8],
        rag_rps=2.0, toolagent_rps=2.0, aggressor_base_rps=2.0,
    )
    for ph in phases:
        n_in_phase = sum(1 for a in arrivals if ph["start_s"] <= a < ph["end_s"])
        print(f"phase {ph['index']} (x{ph['multiplier']}): {n_in_phase} requests, "
              f"aggressor_rps={ph['aggressor_rps']}")
