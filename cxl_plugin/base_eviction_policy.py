"""BaseEvictionPolicy: wraps one of LMCache's own LRU/FIFO/LFU cache_policy
implementations (via the real get_cache_policy() factory -- lmcache's own
algorithms, unmodified, not reimplemented) behind a private, single-
partition-only view.

Why a wrapper is needed at all: LMCache's cache_policy classes are stateless
with respect to *which* dict they operate on -- update_on_hit(key,
cache_dict) and get_evict_candidates(cache_dict, ...) take the resident-key
dict as a parameter every time, and (for LRU/FIFO) the algorithm's ordering
*is* that dict's own iteration order. There is exactly one such dict per
backend today (LocalCPUBackend.hot_cache, LocalDiskBackend.dict). To give
each workload its own independent LRU/FIFO/LFU ordering over only its own
keys, each BaseEvictionPolicy instance owns a private "shadow" dict -- never
exposed outside this class -- that a PartitionedPolicyRouter (see
partitioned_policy_router.py) keeps in sync with which keys actually belong
to that workload in the real, shared backend dict.

Shadow dict values are the *same object references* the real backend dict
holds (not copies) -- e.g. the real MemoryObj for DRAM, real
DiskCacheMetadata for disk -- so `.can_evict` (which lmcache's own
get_evict_candidates() checks) reflects live pin/ref-count state
automatically, with no manual sync step required.
"""
from lmcache.v1.storage_backend.cache_policy import get_cache_policy


class BaseEvictionPolicy:
    def __init__(self, policy_name: str):
        self.policy_name = policy_name
        self._impl = get_cache_policy(policy_name)
        self._shadow = self._impl.init_mutable_mapping()

    def note_put(self, key, resident_obj) -> None:
        """Called when `key` becomes resident under this partition.
        `resident_obj` is the real MemoryObj/DiskCacheMetadata reference
        already stored in the backend's own dict -- see the call sites in
        partitioned_tier_patch.py for exactly why it's already available
        at this point for DRAM/CXL. NOT true for disk: LocalDiskBackend.
        submit_put_task() calls update_on_put(key) (no object) before
        self.dict[key] exists -- insert_key() only sets it later, from the
        async write's completion callback -- so the router's fallback
        lookup is still None at that point. Silently skip rather than
        shadow a None: get_evict_candidates() blows up the first time an
        eviction scan reaches a None entry (`cache.can_evict` on None) --
        this crashed a real run under sustained high load once disk
        eviction was actually being exercised heavily. The real
        registration happens later via partitioned_tier_patch.py's
        insert_key patch, once the object genuinely exists."""
        if resident_obj is None:
            return
        self._shadow[key] = resident_obj
        self._impl.update_on_put(key)

    def note_hit(self, key) -> None:
        if key in self._shadow:
            self._impl.update_on_hit(key, self._shadow)

    def note_evicted(self, key) -> None:
        self._shadow.pop(key, None)
        self._impl.update_on_force_evict(key)

    def get_evict_candidates(self, num_candidates: int = 1) -> list:
        return self._impl.get_evict_candidates(self._shadow, num_candidates=num_candidates)

    def resident_count(self) -> int:
        return len(self._shadow)
