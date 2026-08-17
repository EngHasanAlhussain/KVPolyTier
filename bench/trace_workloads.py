"""Builds request streams from real Mooncake production traces (FAST'25,
kvcache-ai/Mooncake) instead of synthetic construction.

Each trace row is {"timestamp": ms, "input_length": tokens,
"output_length": tokens, "hash_ids": [block_id, ...]} -- one real,
already-fully-formed request (any prior conversation/tool-call history is
already baked into its hash_ids list; there's no separate "session" layer
to model). hash_ids are real per-request KV-cache block IDs from actual
production traffic: identical hash_id across different requests means
"this block's content is identical" in the real trace (a genuine reuse
signal), and consecutive hash_ids within one row's list is that request's
real block sequence -- so replaying it preserves the *actual* prefix/reuse
topology, not a synthetic approximation.

We don't have the real prompt text (Mooncake anonymizes it away), so each
unique hash_id is mapped to synthesized-but-consistent filler text,
generated once per hash_id with a hash_id-seeded RNG (so it's the same
text every run, for reproducibility and for fair LRU/FIFO/LFU comparison
against the same underlying content) and reused verbatim every time that
hash_id reappears -- reproducing the trace's real reuse pattern exactly,
just with synthetic bytes.
"""
import json
import os
import random
import string

from workloads import RequestUnit, Turn

TRACE_DIR = os.path.expanduser("~/tiering/bench/data_cache/mooncake")
TRACE_URLS = {
    "conversation": "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl",
    "toolagent": "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/toolagent_trace.jsonl",
}


def ensure_trace_downloaded(name: str) -> str:
    path = os.path.join(TRACE_DIR, f"{name}_trace.jsonl")
    if not os.path.exists(path):
        import urllib.request

        os.makedirs(TRACE_DIR, exist_ok=True)
        urllib.request.urlretrieve(TRACE_URLS[name], path)
    return path


def load_trace_window(name: str, window_s: float) -> list[dict]:
    """Returns all trace rows with timestamp < window_s (seconds), sorted
    by timestamp. Mooncake timestamps are milliseconds from trace start."""
    path = ensure_trace_downloaded(name)
    rows = []
    window_ms = window_s * 1000
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row["timestamp"] < window_ms:
                rows.append(row)
    rows.sort(key=lambda r: r["timestamp"])
    return rows


def estimate_block_tokens(rows: list[dict], chunk_size: int = 256) -> int:
    """Real Mooncake block granularity, rounded up to the nearest multiple
    of our own chunk_size so synthesized block boundaries stay chunk-
    aligned (same reasoning as the code workload's padded preamble: a
    misaligned shared block would hash differently per request and destroy
    the very reuse signal we're trying to replay). Empirically ~512 for
    both released traces (median input_length/len(hash_ids) ~488-496,
    capped at 512) -- computed from the data rather than hardcoded in case
    a different trace or slice has different granularity.
    """
    ratios = [r["input_length"] / len(r["hash_ids"]) for r in rows if r["hash_ids"]]
    ratios.sort()
    median = ratios[len(ratios) // 2]
    n_chunks = max(1, round(median / chunk_size))
    return n_chunks * chunk_size


_tokenizer = None


def _get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    return _tokenizer


def _hash_id_to_text(hash_id: int, n_tokens: int) -> str:
    """Deterministic (same hash_id -> same text, every run) synthetic
    filler that tokenizes to *exactly* n_tokens for the real tokenizer --
    built the same way as the code workload's padded preamble (generate
    generously, then trim token-exact) rather than an approximate
    words-per-token ratio, since getting this wrong risks silently
    exceeding max_model_len at request time (which happened: an earlier
    0.75-words/token heuristic under-counted real subword tokenization for
    random letter strings and produced prompts longer than intended)."""
    tok = _get_tokenizer()
    rng = random.Random(hash_id)
    text = ""
    ids = []
    while len(ids) < n_tokens:
        text += " " + "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 9)))
        ids = tok(text)["input_ids"]
    return tok.decode(ids[:n_tokens])


def build_trace_units(
    trace_name: str, window_s: float, max_output_tokens: int = 256,
    max_input_tokens: int = 16000,
) -> tuple[list[RequestUnit], list[float]]:
    """Returns (units, arrival_times_s) -- arrival_times_s[i] is unit[i]'s
    real relative arrival time in seconds, taken directly from the trace
    (no synthetic Poisson process; this *is* the real arrival process).

    Rows whose *reconstructed* prompt length (len(hash_ids) * block_tokens
    -- what we actually send, not the trace's real input_length, since our
    block-aligned reconstruction can run longer than the original for rows
    with a smaller real trailing partial block) exceeds max_input_tokens
    are dropped. Real production traffic includes some very long-context
    requests -- e.g. 52.5% of a 60s conversation-trace slice exceeds 8192
    tokens -- that our max_model_len can't serve; skipping them cleanly is
    more honest than letting vLLM 400-reject them and counting that as a
    benchmark failure. The *relative* real-time gaps among the surviving
    requests are preserved unchanged.
    """
    rows = load_trace_window(trace_name, window_s)
    block_tokens = estimate_block_tokens(rows)
    rows = [r for r in rows if len(r["hash_ids"]) * block_tokens <= max_input_tokens]

    chunk_cache: dict[int, str] = {}

    def block_text(hash_id: int) -> str:
        if hash_id not in chunk_cache:
            chunk_cache[hash_id] = _hash_id_to_text(hash_id, block_tokens)
        return chunk_cache[hash_id]

    units = []
    arrival_times_s = []
    for i, row in enumerate(rows):
        prompt = " ".join(block_text(h) for h in row["hash_ids"])
        max_tokens = max(1, min(row["output_length"], max_output_tokens))
        units.append(
            RequestUnit(
                turns=[Turn(text=prompt, max_tokens=max_tokens)],
                think_time_s=0.0,
                unit_id=f"{trace_name}-{i}",
                workload=trace_name,
            )
        )
        arrival_times_s.append(row["timestamp"] / 1000.0)

    return units, arrival_times_s


def build_trace_content_pool(
    trace_name: str, n_units: int, seed: int = 0,
    max_output_tokens: int = 256, max_input_tokens: int = 16000,
) -> list[RequestUnit]:
    """Same real-content construction as build_trace_units (real hash_id
    block sequences -> deterministic synthetic text, same chunk-aligned
    block granularity, same max_input_tokens filter) but decoupled from the
    trace's own arrival timestamps -- for experiments that control arrival
    timing themselves (e.g. a synthetic Poisson process at a specified
    rate, possibly stepped across phases) while still replaying real
    content and the real block-reuse topology.

    Samples n_units rows from the *entire* released trace (window_s=inf,
    not a time slice), seeded for reproducibility. Sampling is without
    replacement up to the trace's real filtered row count; beyond that,
    rows repeat (logged when it happens, not silent) -- both released
    traces (12,031 conversation / 23,608 toolagent rows) comfortably cover
    the request volumes used in this project's experiments so far, so
    replacement is a defensive fallback, not the expected path.
    """
    rows = load_trace_window(trace_name, window_s=float("inf"))
    block_tokens = estimate_block_tokens(rows)
    rows = [r for r in rows if len(r["hash_ids"]) * block_tokens <= max_input_tokens]
    if not rows:
        raise ValueError(f"no rows survive the max_input_tokens filter for {trace_name}")

    rng = random.Random(seed)
    if n_units <= len(rows):
        chosen = rng.sample(rows, n_units)
    else:
        print(
            f"trace_workloads: WARNING {trace_name} pool has only {len(rows)} rows after "
            f"filtering, need {n_units} -- sampling {n_units - len(rows)} with replacement"
        )
        chosen = rows[:]
        rng.shuffle(chosen)
        chosen += [rng.choice(rows) for _ in range(n_units - len(rows))]

    chunk_cache: dict[int, str] = {}

    def block_text(hash_id: int) -> str:
        if hash_id not in chunk_cache:
            chunk_cache[hash_id] = _hash_id_to_text(hash_id, block_tokens)
        return chunk_cache[hash_id]

    units = []
    for i, row in enumerate(chosen):
        prompt = " ".join(block_text(h) for h in row["hash_ids"])
        max_tokens = max(1, min(row["output_length"], max_output_tokens))
        units.append(
            RequestUnit(
                turns=[Turn(text=prompt, max_tokens=max_tokens)], think_time_s=0.0,
                unit_id=f"{trace_name}-pool-{i}", workload=trace_name,
            )
        )
    return units


def estimate_trace_unique_chunks(
    trace_name: str, window_s: float, chunk_size: int = 256, max_input_tokens: int = 16000,
) -> int:
    """Exact (not approximated) unique working-set size for a trace slice:
    real unique hash_ids x real block granularity in chunk_size units --
    ground truth from the trace data itself, unlike the token-based
    estimator used for synthetic workloads (which has to guess at
    not-yet-generated assistant completion text). Applies the same
    max_input_tokens filter as build_trace_units so the estimate matches
    what's actually replayed."""
    rows = load_trace_window(trace_name, window_s)
    block_tokens = estimate_block_tokens(rows, chunk_size)
    rows = [r for r in rows if len(r["hash_ids"]) * block_tokens <= max_input_tokens]
    chunks_per_block = block_tokens // chunk_size
    unique_hash_ids = {h for r in rows for h in r["hash_ids"]}
    return len(unique_hash_ids) * chunks_per_block


if __name__ == "__main__":
    for name in ["conversation", "toolagent"]:
        units, arrivals = build_trace_units(name, window_s=400.0)
        n_chunks = estimate_trace_unique_chunks(name, window_s=400.0)
        print(
            f"{name}: {len(units)} requests over {arrivals[-1]:.1f}s, "
            f"{n_chunks} unique chunks (~{n_chunks * 7340032 / 1024**3:.2f} GB)"
        )
