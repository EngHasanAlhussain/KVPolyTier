"""S3-FIFO (Juncheng Yang, Ziyue Qiu, Yazhuo Zhang, Yao Yue, Rashmi
Vinayak, "FIFO Queues Are All You Need for Cache Eviction", SOSP 2023).

Implements LMCache's own BaseCachePolicy duck-typed interface (see
lmcache/v1/storage_backend/cache_policy/base_policy.py and lfu.py for the
reference this mirrors), selected via `cache_policy: "S3FIFO"` in
lmcache_config.yaml, registered by s3fifo_patch.py.

Three FIFO queues: a small queue S (new arrivals), a main queue M
(promoted survivors), and a ghost queue G (evicted-from-S keys only, no
data -- used to detect a key that deserved a second chance shortly after
being evicted). Every resident key carries a small, capped access counter
(0-3), bumped on each hit; no queue reordering happens on a hit -- that
absence of reordering is what keeps S3-FIFO's per-operation cost O(1),
unlike LRU.

S is scanned for eviction whenever it exceeds its target size (10% of
observed capacity, the paper's own default ratio); a head-of-S key with a
nonzero counter is promoted to M's tail instead of evicted (its "second
chance"); a zero-counter head is a genuine one-hit-wonder and becomes an
eviction candidate. Once S is not over target, M is scanned with the same
CLOCK-style rule: nonzero counter decrements and requeues at the tail,
zero counter is a genuine candidate.

Structural note on get_evict_candidates: the promotions and second-chance
requeues performed during this scan look like they break this project's
fix_lfu_patch.py convention (get_evict_candidates must not mutate, so a
candidate the caller doesn't act on isn't silently lost from tracking --
see that patch's docstring for the real bug this avoids reintroducing).
They don't, and the distinction matters: every mutation made here (S->M
promotion, M second-chance requeue) only *reclassifies* a key that
remains fully tracked either way, and is unconditionally correct
regardless of what the caller ends up doing with the returned candidate.
What must NOT happen here -- and doesn't -- is removing a genuine
candidate from S/M, or recording it into the ghost list, before
update_on_force_evict confirms the caller actually evicted it; both of
those are deferred there, exactly as fix_lfu_patch.py's fix requires.

Performance note: the scan pops from the real front of S/M
(OrderedDict.popitem(last=False), O(1)) and restores anything not
promoted away (pinned keys, or a genuine candidate awaiting confirmation)
to the front at the end, in original order. An earlier version instead
re-scanned with `next(k for k in d if k not in considered)` on every
step, which is O(n) per step and O(n^2) overall once S/M occupancy
reaches the hundreds or thousands -- confirmed the hard way in testing:
it produced a single Conversation cell with a 2691s wall-clock time and
only 5 DRAM eviction events completing in the entire run (every other
policy's Conversation runs show dozens), versus a clean run after this
fix.
"""
from collections import OrderedDict

from lmcache.logging import init_logger
from lmcache.v1.storage_backend.cache_policy.base_policy import BaseCachePolicy, KeyType

logger = init_logger(__name__)

_MAX_FREQ = 3
_S_RATIO = 0.10  # S3-FIFO paper's default small-queue target: 10% of capacity


class S3FIFOCachePolicy(BaseCachePolicy[KeyType, dict]):
    def __init__(self):
        self._s: OrderedDict = OrderedDict()      # small queue, resident, FIFO order
        self._m: OrderedDict = OrderedDict()      # main queue, resident, FIFO order
        self._ghost: OrderedDict = OrderedDict()  # evicted-from-S keys only, no data
        self._freq: dict = {}                     # key -> int, 0..3
        self._c: int = 1                          # observed capacity estimate
        logger.info("Initializing S3FIFOCachePolicy")

    def init_mutable_mapping(self) -> dict:
        return {}

    def _s_target(self) -> int:
        return max(1, int(_S_RATIO * self._c))

    def _prune_ghost(self) -> None:
        while len(self._ghost) > self._c and self._ghost:
            self._ghost.popitem(last=False)

    def update_on_put(self, key: KeyType) -> None:
        self._c = max(self._c, len(self._s) + len(self._m) + 1)
        if key in self._ghost:
            # Ghost hit: this key earned a second chance before it was
            # even re-requested -- admit straight into M, skipping S.
            self._ghost.pop(key)
            self._m[key] = None
        else:
            self._s[key] = None
        self._freq[key] = 0

    def update_on_hit(self, key: KeyType, cache_dict: dict) -> None:
        # No queue reordering on a hit -- only the access counter moves.
        self._freq[key] = min(self._freq.get(key, 0) + 1, _MAX_FREQ)

    def update_on_force_evict(self, key: KeyType) -> None:
        # Runs only for a key the caller actually evicted -- the safe
        # point to remove it from tracking and, if it came from S, record
        # it in the ghost list (an M eviction is not ghosted; only S's
        # quick-demotion path needs the ghost signal).
        if key in self._s:
            self._s.pop(key)
            self._ghost[key] = None
            self._prune_ghost()
        elif key in self._m:
            self._m.pop(key)
        self._freq.pop(key, None)

    def get_evict_candidates(self, cache_dict: dict, num_candidates: int = 1) -> list:
        # O(1)-per-step scan: pop from the real front of S/M (cheap dict
        # pop) instead of re-scanning with `next(k for k in d if k not in
        # considered)` on every step -- the earlier version did exactly
        # that and it is O(n) per step, O(n^2) overall once occupancy
        # reaches the hundreds/thousands (confirmed the hard way: it
        # produced a 2691s wall-clock Conversation cell with only 5 DRAM
        # eviction events completing in the whole run, versus dozens in
        # every other policy's runs on the same workload).
        #
        # Popped keys that aren't promoted or returned as a genuine
        # candidate (pinned, or a genuine candidate not yet confirmed
        # evicted -- see fix_lfu_patch.py's convention on why removal is
        # deferred to update_on_force_evict) are restored to the front of
        # S/M, in original order, once the scan ends.
        candidates: list = []
        held_s: list = []
        held_m: list = []
        max_steps = 4 * (len(self._s) + len(self._m) + 1) + 8
        steps = 0
        while len(candidates) < num_candidates and steps < max_steps:
            steps += 1
            if self._s and (len(self._s) + len(held_s)) > self._s_target():
                key, _ = self._s.popitem(last=False)
                obj = cache_dict.get(key)
                if obj is None or not obj.can_evict:
                    held_s.append(key)
                    continue
                if self._freq.get(key, 0) > 0:
                    self._m[key] = None  # promotion: leaves S for good
                    continue
                candidates.append(key)
                held_s.append(key)  # still logically head-of-S until confirmed
                continue

            if not self._m:
                break
            key, _ = self._m.popitem(last=False)
            obj = cache_dict.get(key)
            if obj is None or not obj.can_evict:
                held_m.append(key)
                continue
            if self._freq.get(key, 0) > 0:
                self._freq[key] = self._freq.get(key, 0) - 1
                self._m[key] = None  # requeue at tail -- CLOCK second chance
                continue
            candidates.append(key)
            held_m.append(key)

        for key in reversed(held_s):
            self._s[key] = None
            self._s.move_to_end(key, last=False)
        for key in reversed(held_m):
            self._m[key] = None
            self._m.move_to_end(key, last=False)
        return candidates
