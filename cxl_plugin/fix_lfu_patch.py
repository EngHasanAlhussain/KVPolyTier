"""Fixes a second, separate upstream LMCache bug found while testing
cache_policy swapping for CXL tiering, in LFUCachePolicy.get_evict_candidates.

Root cause: get_evict_candidates() eagerly removes *every* candidate it
returns from `key_to_freq` and `freq_to_keys` (up to `num_candidates`, e.g.
64 at a time). But the caller (LocalCPUBackend.batched_allocate) only
actually evicts the *first* candidate that validates (hot_cache.get(key) is
present and can_evict), then `break`s -- the remaining ~63 returned
candidates are never evicted from hot_cache, yet have already been stripped
from LFU's own tracking structures. Over repeated eviction-retry calls, this
bleeds off LFU's candidate pool until it's empty, even though hot_cache
still holds plenty of genuinely evictable entries -- reproducing the same
"no eviction candidates" permanent-stall symptom as the batched_allocate
bug (see fix_batched_allocate_patch.py), but from an unrelated cause.

Cleanup for an *actually evicted* key is already handled correctly and
separately by LFUCachePolicy.update_on_force_evict(), which the caller
already invokes for every key it actually evicts. So get_evict_candidates
should be a pure read: scan and return matching keys without mutating any
state -- exactly mirroring LRUCachePolicy's (correct, stateless) behavior.
"""
from lmcache.logging import init_logger
from lmcache.v1.storage_backend.cache_policy.lfu import LFUCachePolicy

logger = init_logger(__name__)


def _patched_get_evict_candidates(self, cache_dict, num_candidates=1):
    evict_keys = []
    for _curr_min_freq, fifo_keys in self.freq_to_keys.items():
        for key in fifo_keys:
            # Defensive: freq_to_keys can in principle reference a key that
            # was removed from cache_dict through some path that doesn't
            # call update_on_force_evict. The original code used cache_dict[key]
            # directly here, which raises KeyError and crashes the engine in
            # that case; skip such stale entries instead.
            obj = cache_dict.get(key)
            if obj is None or not obj.can_evict:
                continue
            evict_keys.append(key)
            if len(evict_keys) == num_candidates:
                break
        if len(evict_keys) == num_candidates:
            break
    return evict_keys


LFUCachePolicy.get_evict_candidates = _patched_get_evict_candidates
logger.info(
    "fix_lfu_patch: patched LFUCachePolicy.get_evict_candidates "
    "(made it read-only; cleanup is update_on_force_evict's job)"
)
