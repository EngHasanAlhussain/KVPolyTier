"""PartitionedPolicyRouter: a drop-in replacement for a backend's single
`self.cache_policy` object that internally holds one independent
BaseEvictionPolicy per workload (per partition_config.POLICY_CONFIG) and
routes every call to the right one by looking up the calling key's workload
in CHUNK_WORKLOAD_REGISTRY (populated by workload_tag_patch.py -- partitioned
mode requires that patch active for the same reason mixed-workload mode
does: it's the only place in the LMCache call stack with both the full
token sequence and the marker to classify it).

Implements the exact same 5-method surface LMCache's own cache_policy
classes do (init_mutable_mapping / update_on_hit / update_on_put /
update_on_force_evict / get_evict_candidates), so LocalCPUBackend and
LocalDiskBackend need zero code changes -- only `self.cache_policy` gets
replaced, post-construction, by partitioned_tier_patch.py.

Eviction-target selection (the actual "which workload gives something up"
decision) is a simple quota-overage rule: whichever workload currently
holds the largest positive (resident_share - quota_share) is asked for a
victim, using *its own* configured policy to pick which of its own keys.
Workloads under quota are never touched while any workload is over. This is
what makes partitioning "soft": the underlying pool is still one shared
arena (see partition_config.py's module docstring) -- what's genuinely
independent is which algorithm decides a workload's own eviction order, and
that a workload under its target share is preferentially protected.

Self-cleaning note (see partitioned_tier_patch.py's discovery of the
LocalDiskBackend `force=False` eviction quirk): get_evict_candidates()
eagerly pops returned candidates out of the winning workload's own shadow
bookkeeping *before* returning them, rather than waiting for a possible
update_on_force_evict() call that disk's capacity-eviction path doesn't
reliably make. Both real call sites (LocalCPUBackend.batched_allocate via
fix_batched_allocate_patch.py, and LocalDiskBackend's put-time eviction
loop) act on whatever candidates are returned unconditionally, so this is
safe, and idempotent if update_on_force_evict *does* also fire afterward.
"""
import os as _os

from lmcache.logging import init_logger

from base_eviction_policy import BaseEvictionPolicy
from partition_config import QUOTA_FRACTIONS, WORKLOADS, policy_for, quota_for
from workload_tag_patch import CHUNK_WORKLOAD_REGISTRY

logger = init_logger(__name__)

# Mirrors partition_config._DYNAMIC_QUOTA's gating; read once here too so
# the DRAM-only arrival-recording hook below is a no-op (not even an
# import) unless dynamic quota mode is actually on.
_DYNAMIC_QUOTA = _os.environ.get("TIERBENCH_DYNAMIC_QUOTA", "0") == "1"

_ALL_BUCKETS = (*WORKLOADS, "unknown")


class PartitionedPolicyRouter:
    def __init__(self, tier: str, backend_dict=None):
        """`backend_dict`: a live reference to the real backend's own
        resident-key dict (LocalCPUBackend.hot_cache / LocalDiskBackend.dict),
        or None for CXL (which has no such dict -- see cxl_backend.py's
        explicit 2-arg update_on_put(key, obj) call instead).

        Why this reference is needed: LMCache's own internal call sites
        (LocalCPUBackend.allocate(), LocalDiskBackend.submit_put_task())
        call `self.cache_policy.update_on_put(key)` with the standard
        *single-argument* interface -- no object is passed. But by the time
        that call fires, the backend has *already* inserted the real
        resident object into its own dict (verified directly against both
        backends' source before writing this), so update_on_put() falls
        back to looking it up there when no explicit object is given. The
        first version of this router assumed an explicit object would
        always be passed and crashed the engine (AttributeError on a
        shadow value of None) the first time LocalCPUBackend.allocate()'s
        internal eviction-retry path exercised it.
        """
        self.tier = tier
        self._backend_dict = backend_dict
        self._policies: dict[str, BaseEvictionPolicy] = {
            w: BaseEvictionPolicy(policy_for(w, tier)) for w in _ALL_BUCKETS
        }
        logger.info(
            "partitioned_policy_router: installed for tier=%s, policies=%s",
            tier, {w: p.policy_name for w, p in self._policies.items()},
        )

    # -- interface LMCache's storage backends call directly -----------------

    def init_mutable_mapping(self):
        # Only ever invoked by LMCache at backend-construction time, which
        # has already happened by the time this router is installed (see
        # partitioned_tier_patch.py) -- present for interface completeness,
        # not expected to be called again.
        return {}

    def update_on_put(self, key, resident_obj=None) -> None:
        if resident_obj is None and self._backend_dict is not None:
            resident_obj = self._backend_dict.get(key)
        workload = CHUNK_WORKLOAD_REGISTRY.get(key.chunk_hash, "unknown")
        self._policies[workload].note_put(key, resident_obj)
        if _DYNAMIC_QUOTA and self.tier == "DRAM":
            # DRAM-only put counting catches genuinely fresh (cache-miss-
            # driven) compute -- DRAM is the universal first-write tier
            # (lookups go DRAM -> CXL -> NVMe; those lower tiers only ever
            # receive already-known chunks via later promotion/demotion --
            # see thesis "Write and Insertion Path"), so recording puts
            # only here (not also in CXL/NVMe) avoids counting one logical
            # chunk's later tier movements as independent new arrivals.
            #
            # Puts alone are NOT enough, though: a smoke test showed this
            # badly undercounts high-reuse workloads like RAG, whose
            # Zipfian structure means most of its requests are cache HITS,
            # not fresh puts, even though its real request volume is equal
            # to the other classes'. See update_on_hit below for the other
            # half of the signal.
            from dynamic_quota import record_arrival

            record_arrival(workload)

    def update_on_hit(self, key, cache_dict) -> None:
        del cache_dict  # each sub-policy tracks its own shadow independently
        workload = CHUNK_WORKLOAD_REGISTRY.get(key.chunk_hash, "unknown")
        self._policies[workload].note_hit(key)
        if _DYNAMIC_QUOTA:
            # Hits are counted on every tier (not DRAM-only, unlike puts
            # above): a real access is a real access regardless of which
            # tier serves it, and restricting this to DRAM would reproduce
            # the same undercounting bias for any workload currently
            # living mostly in CXL/NVMe. No double-counting risk here the
            # way puts have across tiers -- a single lookup generates
            # exactly one hit, at exactly the one tier that served it.
            from dynamic_quota import record_arrival

            record_arrival(workload)

    def update_on_force_evict(self, key) -> None:
        workload = CHUNK_WORKLOAD_REGISTRY.get(key.chunk_hash, "unknown")
        self._policies[workload].note_evicted(key)

    def get_evict_candidates(self, cache_dict, num_candidates: int = 1) -> list:
        del cache_dict
        # Always ask each sub-policy for exactly ONE candidate, regardless
        # of what num_candidates the caller requested (LocalCPUBackend.
        # batched_allocate can ask for up to 64 at once). This was a real,
        # serious bug found in testing: the eager self-clean below marks
        # every *returned* candidate as evicted in this router's own
        # bookkeeping immediately, but both real callers (LocalCPUBackend's
        # eviction-retry loop and LocalDiskBackend's put-time eviction loop)
        # only ever actually pop/free the *first* candidate that validates,
        # then stop -- they never touch the rest of a >1-length list. Asking
        # for up to 64 and eagerly marking all 64 as gone, when only 1 was
        # really evicted, drained this router's shadow tracking to "nothing
        # resident" for entire workloads within seconds while the real DRAM
        # pool stayed completely full of their (real, still-there) content
        # -- a total bookkeeping/reality desync that manifested as a
        # permanent "no eviction candidates" deadlock, confirmed via
        # _log_stuck_diagnostic() showing resident=0 for workloads that very
        # much still had gigabytes resident in the real pool.
        #
        # Try the most-over-quota workload first, but fall through to the
        # next-most-over-quota one (and so on) if it has nothing evictable
        # *right now* -- e.g. every one of its resident chunks happens to be
        # pinned by an in-flight request at this exact instant. Stopping at
        # the single top pick was a separate real bug found earlier in
        # testing: under 64-way concurrency, whichever workload is furthest
        # over quota can have 100% of its own residents transiently pinned
        # while a *different* workload has perfectly evictable content
        # sitting idle -- and since relative quota shares don't change
        # between the caller's 0.1s retries (see
        # fix_batched_allocate_patch.py), picking only the top target every
        # time deadlocked forever instead of ever trying anyone else. The
        # original single global cache_policy never had this failure mode
        # because it scans the *whole* pool for the first evictable entry,
        # workload-blind; trying the full priority order here restores that
        # same robustness while still preferring the over-quota workload
        # whenever it can actually give something up.
        for workload in self._eviction_priority_order():
            candidates = self._policies[workload].get_evict_candidates(1)
            if not candidates:
                continue
            for key in candidates:
                self._policies[workload].note_evicted(key)  # eager self-clean, see module docstring
            logger.info(
                "tierbench: event=partition_evict_target tier=%s workload=%s n=%d",
                self.tier, workload, len(candidates),
            )
            return candidates
        self._log_stuck_diagnostic()
        return []

    # -- internal ------------------------------------------------------------

    def _log_stuck_diagnostic(self) -> None:
        """Rate-limited (>=2s apart) diagnostic snapshot for the "found zero
        candidates across every workload" case -- temporary instrumentation
        added while root-causing a live deadlock that shouldn't be possible
        if shadow tracking is accurate (either everything really is pinned
        right now, matching the pre-existing global-mode failure mode under
        high concurrency, or a workload's shadow has silently drifted out of
        sync with what's actually resident/evictable, which would be a real
        bug in this router)."""
        import time as _time

        now = _time.time()
        last = getattr(self, "_last_stuck_log", 0.0)
        if now - last < 2.0:
            return
        self._last_stuck_log = now
        detail = {}
        for w, p in self._policies.items():
            n_total = p.resident_count()
            if n_total == 0:
                continue
            n_evictable = sum(1 for obj in p._shadow.values() if getattr(obj, "can_evict", None))
            n_none = sum(1 for obj in p._shadow.values() if obj is None)
            detail[w] = f"resident={n_total} evictable={n_evictable} shadow_none={n_none}"
        logger.warning(
            "tierbench: event=partition_stuck_diagnostic tier=%s detail=%s",
            self.tier, detail,
        )

    def _eviction_priority_order(self) -> list[str]:
        """Workloads with residents, ordered by (resident_share - quota_share)
        descending -- most-over-quota first. "unknown" has quota 0.0, so it
        always sorts first if it holds anything at all."""
        counts = {w: p.resident_count() for w, p in self._policies.items()}
        overages = [
            (n / sum(counts.values()) - quota_for(w), w)
            for w, n in counts.items() if n > 0
        ]
        overages.sort(key=lambda t: -t[0])
        return [w for _, w in overages]

    def occupancy_snapshot(self) -> dict[str, int]:
        return {w: p.resident_count() for w, p in self._policies.items()}
