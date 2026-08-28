"""Prefix-aware Greedy-Dual-Size-Frequency (PGDSF) cache_policy, adapted from
RAGCache: Efficient Knowledge Caching for Retrieval-Augmented Generation
(arXiv:2404.12457, ACM TOCS 2024/2026).

Implements LMCache's own BaseCachePolicy duck-typed interface (see
lmcache/v1/storage_backend/cache_policy/base_policy.py and lfu.py for the
reference this mirrors), so it drops in exactly like the built-in LRU/FIFO/
LFU/MRU policies -- selected via `cache_policy: "PGDSF"` in
lmcache_config.yaml, registered by pgdsf_patch.py.

Priority(key) = Clock + Frequency(key) * Cost(key) / Size(key)
Lowest-priority key(s) are evicted first. `Clock` is bumped to the priority
of whatever was just evicted (the classic Greedy-Dual-Size "aging" term --
Cao & Irani 1997 -- carried into RAGCache's PGDSF), which keeps older-but-
still-valuable entries from being permanently outranked by freshly-inserted
low-value ones.

Two adaptations from the original paper, both driven by what this project's
fixed-chunk-size setup actually makes available:

- Size: RAGCache's documents vary hugely in token count, so Size does real
  work there. This project's chunk_size is fixed (256 tokens, see
  lmcache_config.yaml) -- Size is therefore a constant here, included only
  for fidelity to the formula, not because it differentiates chunks.
- Cost: RAGCache measures each document's actual KV-computation latency.
  LMCache's cache_policy interface never passes per-chunk timing to
  update_on_put/update_on_hit, so there is no exact equivalent available.
  We use `cached_positions.max()` (the chunk's deepest token position) as
  a proxy instead: RAGCache itself justifies Cost varying with "preceding
  tokens in the attention mechanism", i.e. later chunks in a sequence are
  more expensive to recompute than earlier ones -- exactly what this
  proxy captures, just via position instead of a measured wall-clock cost.
  DRAM/CXL objects (MemoryObj) and disk objects (DiskCacheMetadata) expose
  cached_positions at different nesting depths (.metadata.cached_positions
  vs. cached_positions directly) -- _estimate_cost handles both shapes and
  never raises, since this runs synchronously inside LMCache's store path
  and an uncaught exception here takes down the whole EngineCore, not just
  one request (confirmed the hard way during smoke-testing).
"""
from sortedcontainers import SortedList

from lmcache.logging import init_logger
from lmcache.v1.storage_backend.cache_policy.base_policy import BaseCachePolicy, KeyType

logger = init_logger(__name__)

# Matches lmcache_config.yaml's `chunk_size: 256`. Constant across every
# chunk in this project's setup (see module docstring) -- included for
# fidelity to the original PGDSF formula, not because it varies here.
_CHUNK_SIZE_TOKENS = 256


class PGDSFCachePolicy(BaseCachePolicy[KeyType, dict]):
    def __init__(self):
        # Same mapping object init_mutable_mapping() hands back to the
        # backend (LocalCPUBackend.hot_cache / LocalDiskBackend.dict) --
        # kept so update_on_put can look up cached_positions for a key that
        # isn't passed as an argument by LMCache's own interface.
        self._cache_dict_ref: dict = None
        self._freq: dict = {}
        self._cost: dict = {}
        self._priority: dict = {}          # key -> priority (float)
        self._sorted = SortedList(key=lambda item: item[0])  # (priority, key), ascending
        self._clock: float = 0.0
        logger.info("Initializing PGDSFCachePolicy")

    def init_mutable_mapping(self) -> dict:
        self._cache_dict_ref = {}
        return self._cache_dict_ref

    def _estimate_cost(self, key: KeyType) -> float:
        try:
            obj = self._cache_dict_ref.get(key) if self._cache_dict_ref is not None else None
            if obj is None:
                # Disk backend timing quirk: LocalDiskBackend.submit_put_task()
                # calls update_on_put(key) before self.dict[key] exists (same
                # quirk documented in base_eviction_policy.py's note_put()).
                # Fall back to a neutral cost rather than guess.
                return 1.0
            # MemoryObj (DRAM/CXL) nests this under .metadata.cached_positions;
            # DiskCacheMetadata (NVMe) has cached_positions directly on itself
            # (confirmed by reading both dataclasses -- they are NOT the same
            # shape). Try both rather than assume one.
            positions = getattr(getattr(obj, "metadata", obj), "cached_positions", None)
            if positions is None or positions.numel() == 0:
                return 1.0
            return float(positions.max().item()) + 1.0  # +1: avoid a zero cost at position 0
        except Exception:
            # This runs synchronously inside LMCache's store path (see
            # LocalDiskBackend.submit_put_task -> cache_policy.update_on_put
            # in the traceback that first caught the shape mismatch above) --
            # an uncaught exception here previously took down the entire
            # EngineCore, not just one request. A cost-estimation failure
            # must never be worse than falling back to a neutral cost.
            return 1.0

    def _set_priority(self, key: KeyType, freq: int, cost: float) -> None:
        priority = self._clock + (freq * cost) / _CHUNK_SIZE_TOKENS
        old = self._priority.get(key)
        if old is not None:
            self._sorted.remove((old, key))
        self._priority[key] = priority
        self._sorted.add((priority, key))

    def update_on_put(self, key: KeyType) -> None:
        cost = self._estimate_cost(key)
        self._freq[key] = 1
        self._cost[key] = cost
        self._set_priority(key, 1, cost)

    def update_on_hit(self, key: KeyType, cache_dict: dict) -> None:
        freq = self._freq.get(key, 0) + 1
        cost = self._cost.get(key, 1.0)
        self._freq[key] = freq
        self._set_priority(key, freq, cost)

    def update_on_force_evict(self, key: KeyType) -> None:
        priority = self._priority.pop(key, None)
        if priority is None:
            return
        self._sorted.discard((priority, key))
        if priority > self._clock:
            self._clock = priority
        self._freq.pop(key, None)
        self._cost.pop(key, None)

    # Pure read -- no mutation here. Mirrors this project's fix_lfu_patch.py
    # convention: cleanup only happens in update_on_force_evict(), which the
    # caller reliably invokes for every key it actually evicts (as opposed
    # to every candidate merely *returned* here, which the caller may
    # discard -- see fix_lfu_patch.py's docstring for the bug class this
    # avoids reintroducing).
    def get_evict_candidates(self, cache_dict: dict, num_candidates: int = 1) -> list:
        candidates = []
        for _priority, key in self._sorted:
            obj = cache_dict.get(key)
            if obj is None or not obj.can_evict:
                continue
            candidates.append(key)
            if len(candidates) == num_candidates:
                break
        return candidates
