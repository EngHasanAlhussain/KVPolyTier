"""ARC: Adaptive Replacement Cache (Megiddo & Modha, "ARC: A Self-Tuning,
Low Overhead Replacement Cache", USENIX FAST 2003).

Implements LMCache's own BaseCachePolicy duck-typed interface (see
lmcache/v1/storage_backend/cache_policy/base_policy.py and lfu.py for the
reference this mirrors), selected via `cache_policy: "ARC"` in
lmcache_config.yaml, registered by arc_patch.py.

Classic ARC keeps two resident lists and two ghost (metadata-only, no
data) lists:
  T1: recency list -- resident keys seen exactly once recently
  T2: frequency list -- resident keys seen more than once recently
  B1: ghost list of keys recently evicted from T1
  B2: ghost list of keys recently evicted from T2
and a single adaptive number `p`, the target size for T1. A ghost hit in
B1 (an evicted "recency" key wanted again) grows p, favoring recency; a
ghost hit in B2 shrinks p, favoring frequency. This is the entire
self-tuning mechanism -- no manual knob, unlike GDSF-style policies.

One structural adaptation from the textbook algorithm: ARC's REPLACE(x, p)
routine is normally *fused* with the request for the specific incoming key
x (its tie-break rule at the |T1| == p boundary depends on whether x is in
B2). LMCache's get_evict_candidates(cache_dict, num_candidates) does not
receive the key that triggered the eviction -- eviction and insertion are
separate, decoupled calls. get_evict_candidates here therefore uses the
x-independent form of the REPLACE rule (evict from T1 if it's currently
over its target size p, else from T2), which preserves the core adaptive
mechanism (p still adapts correctly, from ghost hits observed in
update_on_put) while dropping only the exact tie-break at that one
boundary case.

Cache capacity `c` (needed to bound p and the ghost lists, per the
invariants |T1|+|B1| <= c and |T2|+|B2| <= 2c) is not passed to
cache_policy classes at construction time (see PGDSFCachePolicy's own note
on the same constraint) -- it is inferred as the observed peak resident
count, which converges to the backend's real capacity since that's what
actually bounds T1+T2 growth.
"""
from collections import OrderedDict

from lmcache.logging import init_logger
from lmcache.v1.storage_backend.cache_policy.base_policy import BaseCachePolicy, KeyType

logger = init_logger(__name__)


class ARCCachePolicy(BaseCachePolicy[KeyType, dict]):
    def __init__(self):
        self._t1: OrderedDict = OrderedDict()  # resident, recency list (LRU order)
        self._t2: OrderedDict = OrderedDict()  # resident, frequency list (LRU order)
        self._b1: OrderedDict = OrderedDict()  # ghost, recently evicted from T1
        self._b2: OrderedDict = OrderedDict()  # ghost, recently evicted from T2
        self._p: float = 0.0                   # adaptive target size for T1
        self._c: int = 1                       # observed capacity estimate (grows as needed)
        logger.info("Initializing ARCCachePolicy")

    def init_mutable_mapping(self) -> dict:
        return {}

    def _prune_ghosts(self) -> None:
        while len(self._t1) + len(self._b1) > self._c and self._b1:
            self._b1.popitem(last=False)
        while len(self._t2) + len(self._b2) > 2 * self._c and self._b2:
            self._b2.popitem(last=False)

    def update_on_put(self, key: KeyType) -> None:
        # Backends only call update_on_put for genuinely new keys (they
        # check residency first -- e.g. cxl_backend.py's `if
        # self.contains(key): continue`), so this always corresponds to
        # ARC's ghost-hit or genuine-miss cases, never a resident hit.
        self._c = max(self._c, len(self._t1) + len(self._t2) + 1)
        if key in self._b1:
            # Recency ghost hit: grow T1's target -- evictions from T1
            # have been happening too eagerly relative to what's reused.
            delta = max(1, len(self._b2) // max(1, len(self._b1)))
            self._p = min(self._p + delta, self._c)
            self._b1.pop(key)
            self._t2[key] = None
        elif key in self._b2:
            # Frequency ghost hit: the opposite adjustment.
            delta = max(1, len(self._b1) // max(1, len(self._b2)))
            self._p = max(self._p - delta, 0)
            self._b2.pop(key)
            self._t2[key] = None
        else:
            self._t1[key] = None
        self._prune_ghosts()

    def update_on_hit(self, key: KeyType, cache_dict: dict) -> None:
        # ARC Case I: any hit on a resident key promotes/refreshes it into
        # T2's MRU position, whether it came from T1 or was already in T2.
        self._t1.pop(key, None)
        self._t2.pop(key, None)
        self._t2[key] = None

    def update_on_force_evict(self, key: KeyType) -> None:
        # Runs only for keys the caller actually evicted (see
        # get_evict_candidates's docstring below for why this project
        # keeps eviction selection and eviction bookkeeping separate).
        # Moves the evicted key into whichever ghost list matches where it
        # was resident -- REPLACE's bookkeeping half.
        if key in self._t1:
            self._t1.pop(key)
            self._b1[key] = None
        elif key in self._t2:
            self._t2.pop(key)
            self._b2[key] = None
        self._prune_ghosts()

    # Pure read -- no mutation here. Mirrors this project's fix_lfu_patch.py
    # convention: cleanup only happens in update_on_force_evict(), which the
    # caller reliably invokes for every key it actually evicts (as opposed
    # to every candidate merely *returned* here, which the caller may
    # discard -- see fix_lfu_patch.py's docstring for the bug class this
    # avoids reintroducing).
    def get_evict_candidates(self, cache_dict: dict, num_candidates: int = 1) -> list:
        # REPLACE(x, p) rule, x-independent form (see module docstring):
        # prefer evicting from T1 if it's over its adaptive target p.
        prefer_t1 = len(self._t1) > self._p
        search_order = (self._t1, self._t2) if prefer_t1 else (self._t2, self._t1)
        candidates = []
        for lst in search_order:
            for key in lst:
                obj = cache_dict.get(key)
                if obj is None or not obj.can_evict:
                    continue
                candidates.append(key)
                if len(candidates) == num_candidates:
                    return candidates
        return candidates
