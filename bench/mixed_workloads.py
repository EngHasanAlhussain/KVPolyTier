"""Builds the "Balanced Production Mix" workload: real Mooncake Conversation
and ToolAgent trace replay interleaved, on one unified arrival timeline,
with synthetic Zipfian RAG requests -- at a target 40% Conversation / 40%
RAG / 20% ToolAgent split by request count over a single window.

Why this needs its own module rather than just concatenating the existing
per-workload builders: real trace request *volume* is a property of the
trace, not something the target ratio can dictate directly (a 600s window
naturally contains 1,261 real Conversation rows and 3,046 real ToolAgent
rows -- roughly a 29:71 split, the *opposite* of the requested 40:20 lean
toward Conversation). Hitting an exact 40/40/20 split by request count while
never touching a Conversation timestamp/row and never fabricating a
ToolAgent row therefore requires *subsampling* ToolAgent's real rows down
to its target share -- there is no way to hit the stated ratio otherwise
without inventing request volume that was never in the trace. Conversation
itself is never subsampled: its full 600s real volume is used as-is and is
the anchor the other two shares are computed from.

  n_conv  = ALL of the real Conversation window (unsampled; the anchor)
  total_N = n_conv / weights["conversation"]
  n_rag   = round(total_N * weights["rag"])          # freshly generated
  n_tool  = round(total_N * weights["toolagent"])     # subsampled from real rows

Subsampling ToolAgent keeps a uniformly-random subset of its real rows
(seeded, so reproducible), sorted back into their own true recorded
timestamp order -- every row that survives still fires at its own exact
real arrival time; only which rows are included is thinned to hit the
target share. If a requested split makes n_tool exceed the trace's actual
real row count at this window (e.g. an extreme weighting), all real rows
are kept and a warning is printed rather than silently fabricating rows.

Each unit's prompt gets a short literal marker PREPENDED to its start:
"[[WL:<workload>]]\n". This is what workload_tag_patch.py (on the server)
decodes to classify which workload each stored/retrieved KV-cache chunk
belongs to, since the storage-backend layer where hit/evict/promote
telemetry already lives has no other way to know.

An appended (trailing) marker was tried first and does not work: vLLM's
LMCache integration (vllm_v1_adapter.py) truncates the *tail* of the token
sequence passed into LMCacheEngine.store() on every non-final chunked-
prefill step (`token_ids = token_ids[:aligned_token_len]`), so a marker
placed after the real content was silently dropped before ever reaching
classification -- confirmed empirically (100% "unknown" across an entire
smoke-test run). A prepended marker survives both that tail-truncation and
the separate leading-tokens "already cached, skip" masking (which zeroes a
boolean mask over the already-cached prefix but never slices `token_ids`
itself), so it is present in every store()/retrieve() call regardless of
which chunked-prefill step it is.

Prepending does shift every chunk boundary for that workload's content by
a constant number of tokens versus the un-mixed single-workload baseline
runs (matrix_v6) -- expected and harmless here: this experiment compares
LRU/FIFO/LFU *against each other* under the same mixed methodology, not
chunk-for-chunk against the baseline, and the shift is applied identically
to every unit of a given workload, so that workload's own internal reuse
pattern (which chunk boundaries repeat across its own requests) is
unaffected, just uniformly offset.
"""
import random

from trace_workloads import build_trace_units
from workloads import RequestUnit, Turn, build_rag_requests

DEFAULT_WEIGHTS = {"conversation": 0.4, "rag": 0.4, "toolagent": 0.2}


def _tag(unit: RequestUnit) -> RequestUnit:
    turn = unit.turns[0]
    unit.turns[0] = Turn(
        text=f"[[WL:{unit.workload}]]\n{turn.text}", max_tokens=turn.max_tokens
    )
    return unit


def build_mixed_stream(
    window_s: float = 600.0,
    weights: dict = None,
    seed: int = 0,
    rag_docs: int = 40,
    rag_zipf_s: float = 0.99,
    trace_max_output_tokens: int = 256,
    max_input_tokens: int = 16000,
) -> tuple[list[RequestUnit], list[float], dict]:
    """Returns (units, arrival_times_s, breakdown) where units/arrival_times_s
    are already merged and sorted into one unified arrival timeline, and
    breakdown reports the actual (post-subsampling) per-workload counts and
    the resulting realized mix percentages.
    """
    weights = weights or DEFAULT_WEIGHTS
    rng = random.Random(seed)

    conv_units, conv_arrivals = build_trace_units(
        "conversation", window_s, trace_max_output_tokens, max_input_tokens
    )

    n_conv = len(conv_units)  # anchor: full real Conversation volume, unsampled
    total_n = n_conv / weights["conversation"]
    n_rag_target = round(total_n * weights["rag"])
    n_tool_target = round(total_n * weights.get("toolagent", 0.0))

    # Skip loading/synthesizing the real ToolAgent trace entirely when it's
    # not part of this mix (e.g. the two-workload 70/30 Conversation/RAG
    # scenario) -- building it is the expensive step (tokenizer-based text
    # synthesis for tens of thousands of unique blocks at a 600s window),
    # and at weight 0 every row would be immediately subsampled away below.
    if weights.get("toolagent", 0.0) <= 0.0:
        tool_units, tool_arrivals = [], []
    else:
        tool_units, tool_arrivals = build_trace_units(
            "toolagent", window_s, trace_max_output_tokens, max_input_tokens
        )

    if tool_units and n_tool_target < len(tool_units):
        keep_idx = sorted(rng.sample(range(len(tool_units)), n_tool_target))
        tool_units = [tool_units[i] for i in keep_idx]
        tool_arrivals = [tool_arrivals[i] for i in keep_idx]
    elif tool_units:
        print(
            f"mixed_workloads: WARNING requested n_tool={n_tool_target} exceeds "
            f"real ToolAgent volume at this window ({len(tool_units)}); "
            f"keeping all real rows instead of fabricating more."
        )

    rag_units = build_rag_requests(
        n_docs=rag_docs, n_requests=n_rag_target, seed=seed, zipf_s=rag_zipf_s
    )
    # RAG has no real arrival trace to replay (see workloads.py), so its
    # arrival process is synthetic Poisson, spread across the same window as
    # the two real traces so all three genuinely overlap in time rather than
    # RAG being front- or back-loaded.
    rag_lambda = len(rag_units) / window_s
    rag_arrivals = []
    t = 0.0
    for _ in rag_units:
        t += rng.expovariate(rag_lambda)
        rag_arrivals.append(t)

    for u in conv_units:
        _tag(u)
    for u in tool_units:
        _tag(u)
    for u in rag_units:
        _tag(u)

    merged = (
        list(zip(conv_units, conv_arrivals))
        + list(zip(tool_units, tool_arrivals))
        + list(zip(rag_units, rag_arrivals))
    )
    merged.sort(key=lambda pair: pair[1])
    units = [u for u, _ in merged]
    arrival_times_s = [a for _, a in merged]

    total = len(units)
    breakdown = {
        "n_conversation": len(conv_units),
        "n_rag": len(rag_units),
        "n_toolagent": len(tool_units),
        "n_total": total,
        "pct_conversation": len(conv_units) / total,
        "pct_rag": len(rag_units) / total,
        "pct_toolagent": len(tool_units) / total,
        "target_weights": weights,
    }
    return units, arrival_times_s, breakdown


if __name__ == "__main__":
    units, arrivals, breakdown = build_mixed_stream(window_s=600.0)
    print(breakdown)
    print(f"span={arrivals[-1]:.1f}s n_units={len(units)}")
    print("first 5 by arrival order:", [(u.workload, round(a, 2)) for u, a in list(zip(units, arrivals))[:5]])
