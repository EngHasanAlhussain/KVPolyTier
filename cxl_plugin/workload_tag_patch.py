"""Classifies which workload (conversation/toolagent/rag) each stored/
retrieved KV-cache chunk belongs to, and publishes a chunk_hash ->
workload_type registry that the tier-hit/evict/store instrumentation
(metrics_patch.py, cxl_backend.py, fix_batched_allocate_patch.py) consults
to tag its "tierbench:" log lines with an extra `workload=<str>` field.

Why this is needed: the storage-backend layer (LocalCPUBackend, CxlBackend,
LocalDiskBackend -- where all existing tierbench instrumentation lives) only
ever sees a content-addressed CacheEngineKey. It has no idea which HTTP
request, let alone which benchmark workload, produced a given chunk. The
only place in the LMCache call stack that has BOTH the full token sequence
AND is upstream of every storage-backend get/put is LMCacheEngine.store()
and .retrieve() (called once per request from the vLLM integration layer
with that request's real token ids) -- so classification happens there.

Classification mechanism: mixed_workloads.py prepends a short, literal
marker ("[[WL:<type>]]\\n") to the START of every request's prompt text
before sending it. An appended (trailing) marker was tried first and does
not work: vLLM's LMCache integration truncates the *tail* of the token
sequence on every non-final chunked-prefill call to
LMCacheEngine.store() (`token_ids = token_ids[:aligned_token_len]`), so a
trailing marker was silently dropped before ever reaching classification
-- confirmed empirically (100% "unknown" across an entire smoke-test run).
A prepended marker survives that (which only trims the tail) and the
separate leading-tokens "already cached, skip" masking (which zeroes a
boolean mask over the cached prefix but never slices `token_ids` itself).
See mixed_workloads.py's module docstring for why the resulting per-
workload chunk-boundary shift is harmless for this experiment.

Classification decodes the *entire* call's tokens back to text and
regex-searches for the literal marker string, rather than assuming it sits
at a fixed position. A token-id-subsequence search (matching the marker's
own standalone tokenization against a slice of the real sequence) was
considered and rejected: BPE tokenization is context-sensitive at chunk
boundaries, so the marker's token ids in isolation are not guaranteed to
match its token ids once embedded after arbitrary preceding content --
decoding back to text and matching the literal string sidesteps that
entirely. The decode is a
single linear-time pass over the sequence (a few ms even at our longest,
~16k-token prompts), negligible next to the actual LLM inference it's
running alongside.
"""
import re

from lmcache.logging import init_logger
from lmcache.v1.cache_engine import LMCacheEngine

logger = init_logger(__name__)

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# chunk_hash -> workload_type ("conversation" | "toolagent" | "rag" | "unknown")
CHUNK_WORKLOAD_REGISTRY: dict[int, str] = {}

_MARKER_RE = re.compile(r"\[\[WL:(\w+)\]\]")
_tokenizer = None


def _get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _tokenizer


def _classify(tokens) -> str:
    try:
        ids = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
        text = _get_tokenizer().decode(ids)
        m = _MARKER_RE.search(text)
        return m.group(1) if m else "unknown"
    except Exception:
        logger.exception("workload_tag_patch: classification failed")
        return "unknown"


def _register_keys(engine: LMCacheEngine, tokens, mask, workload: str) -> None:
    if tokens is None or workload == "unknown":
        return
    try:
        for _start, _end, key in engine.token_database.process_tokens(
            tokens=tokens, mask=mask,
        ):
            CHUNK_WORKLOAD_REGISTRY[key.chunk_hash] = workload
    except Exception:
        logger.exception("workload_tag_patch: failed to register chunk keys")


_orig_store = LMCacheEngine.store
_orig_retrieve = LMCacheEngine.retrieve
_installed = False


def _patched_store(self, tokens=None, hashes=None, offsets=None, mask=None, **kwargs):
    if tokens is not None:
        workload = _classify(tokens)
        _register_keys(self, tokens, mask, workload)
    return _orig_store(self, tokens=tokens, hashes=hashes, offsets=offsets, mask=mask, **kwargs)


def _patched_retrieve(self, tokens, mask=None, **kwargs):
    workload = _classify(tokens)
    _register_keys(self, tokens, mask, workload)
    return _orig_retrieve(self, tokens, mask=mask, **kwargs)


def install() -> None:
    """Activates the store/retrieve classification monkeypatch.

    Deliberately NOT a module-level side effect: cxl_backend.py,
    metrics_patch.py, and fix_batched_allocate_patch.py all do
    `from workload_tag_patch import CHUNK_WORKLOAD_REGISTRY`
    *unconditionally* (so they work in both single-workload and
    mixed-workload runs without a second code path), which would otherwise
    transitively activate this patch -- adding a tokenizer-decode +
    process_tokens() call to every store/retrieve -- on every run, including
    single-workload baseline reruns that have no use for it. serve_with_cxl.py
    calls this explicitly, only for mixed-workload cells (gated on the
    TIERBENCH_MIXED_WORKLOAD env var set by run_matrix_benchmark.py).
    """
    global _installed
    if _installed:
        return
    LMCacheEngine.store = _patched_store
    LMCacheEngine.retrieve = _patched_retrieve
    _installed = True
    logger.info("workload_tag_patch: installed store/retrieve workload classification")
