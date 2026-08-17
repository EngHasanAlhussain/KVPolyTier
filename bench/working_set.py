"""Estimates the total *unique* cacheable working set (in chunks) for a
built list of RequestUnits, by directly simulating LMCache's own chunking:
tokenize the full realized text, slice into floor(len/chunk_size) complete
256-token chunks (save_unfull_chunk=False means the trailing partial chunk
is never cached, so it's dropped here too), and dedupe by exact token
content across all units in the workload. This works uniformly for all
three workloads without needing workload-specific reasoning about which
prefixes are "shared" -- identical chunks naturally collide in the set.

For chat, the real assistant completion text isn't known ahead of time (it
depends on what the model actually generates), so each turn's contribution
is approximated as human_text + max_tokens placeholder characters. This is
an estimate, not exact, and is documented as such wherever it's used.
"""
from workloads import RequestUnit

CHUNK_SIZE = 256


def _chat_unit_full_text(unit: RequestUnit) -> str:
    prompt = ""
    for turn in unit.turns:
        prompt = (
            f"{prompt}\n\nUser: {turn.text}\nAssistant:"
            if prompt
            else f"User: {turn.text}\nAssistant:"
        )
        # Approximate the real (unknown ahead of time) completion with
        # filler text sized to roughly match max_tokens worth of output.
        prompt += " word" * turn.max_tokens
    return prompt


def estimate_unique_chunks(units: list[RequestUnit], tokenizer) -> tuple[int, int]:
    """Returns (n_unique_chunks, n_unique_chunk_bytes_worth -- using the
    real per-chunk byte size the harness already computes, imported by the
    caller since it depends on model kv_shape, not tokenization)."""
    seen: set[tuple[int, ...]] = set()
    for unit in units:
        if unit.workload == "chat":
            text = _chat_unit_full_text(unit)
        else:
            text = unit.turns[0].text
        ids = tokenizer(text)["input_ids"]
        n_full_chunks = len(ids) // CHUNK_SIZE
        for c in range(n_full_chunks):
            chunk_ids = tuple(ids[c * CHUNK_SIZE : (c + 1) * CHUNK_SIZE])
            seen.add(chunk_ids)
    return len(seen)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from workloads import build_chat_requests, build_code_requests, build_rag_requests

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    CHUNK_BYTES = 7340032

    for name, units in [
        ("chat", build_chat_requests(n_sessions=150, think_time_s=0.5, seed=0)),
        ("rag", build_rag_requests(n_docs=80, queries_per_doc=15, seed=0)),
        ("code", build_code_requests(n_bundles=150, problems_per_bundle=4, seed=0)),
    ]:
        n_chunks = estimate_unique_chunks(units, tok)
        gb = n_chunks * CHUNK_BYTES / (1024**3)
        print(f"{name}: {len(units)} units, {n_chunks} unique chunks, ~{gb:.2f} GB working set")
