"""Installs Workload-Aware Memory Partitioning ("soft" quota-based
partitioning) across the DRAM, CXL, and NVMe tiers.

What "soft" means here, concretely, and why: LMCache's storage backends
(LocalCPUBackend, LocalDiskBackend, and our own CxlBackend) each own exactly
one physical pool with one capacity counter -- there is no per-workload byte
accounting inside those allocators, and giving them one would mean rewriting
code the --cache-mode global baseline also depends on. So the pool stays
single and shared, exactly as in global mode (same --trace-dram-gb/
--trace-cxl-gb/max_local_disk_size config, untouched). What becomes
workload-aware is only the *eviction decision*: which workload's content
gets evicted when the shared pool is full, and by which algorithm. Each
workload gets its own independent LRU/FIFO/LFU instance (BaseEvictionPolicy,
wrapping LMCache's real, unmodified algorithms) and a target resident share
(partition_config.QUOTA_FRACTIONS); whichever workload is furthest over its
target share is asked to give something up, using its own configured
policy to choose what.

Backward compatibility: install() is the only entry point, called from
serve_with_cxl.py only when --cache-mode partitioned is passed (mirrors
workload_tag_patch.install()'s gating pattern exactly). It:
  - swaps LocalCPUBackend/LocalDiskBackend's `self.cache_policy` attribute
    for a PartitionedPolicyRouter, *after* the original __init__ has already
    built self.hot_cache/self.dict -- no LMCache code is modified, only an
    attribute assignment happens post-construction.
  - sets CxlBackend's `self._partition_router` attribute (added to
    cxl_backend.py as an always-present, defaults-to-None field -- every use
    of it in that file is `if self._partition_router is not None:`, so with
    install() never called, CXL's behavior is provably identical to before
    this feature existed).

Nothing here runs, and no attribute on any object changes, unless install()
is called -- so --cache-mode global takes zero code paths this module adds.
"""
from lmcache.logging import init_logger
from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.v1.storage_backend.local_disk_backend import LocalDiskBackend

from partitioned_policy_router import PartitionedPolicyRouter

try:
    from cxl_backend import CxlBackend
except ImportError:
    CxlBackend = None  # CXL plugin not loaded in this configuration

logger = init_logger(__name__)

_installed = False

_orig_cpu_init = LocalCPUBackend.__init__
_orig_disk_init = LocalDiskBackend.__init__
_orig_disk_insert_key = LocalDiskBackend.insert_key
_orig_cxl_init = CxlBackend.__init__ if CxlBackend is not None else None


def _patched_cpu_init(self, *args, **kwargs):
    _orig_cpu_init(self, *args, **kwargs)
    # self.hot_cache already exists at this point (built by the original
    # __init__ above) -- passed through so update_on_put() can look up the
    # real MemoryObj for call sites that only pass `key` (see
    # PartitionedPolicyRouter.__init__'s docstring for why that's needed).
    self.cache_policy = PartitionedPolicyRouter("DRAM", self.hot_cache)


def _patched_disk_init(self, *args, **kwargs):
    _orig_disk_init(self, *args, **kwargs)
    self.cache_policy = PartitionedPolicyRouter("NVMe", self.dict)


def _patched_disk_insert_key(self, key, *args, **kwargs):
    # Real bug found under sustained high-load full-scale testing: unlike
    # DRAM/CXL, disk's self.dict[key] does NOT exist yet at the point
    # submit_put_task() calls self.cache_policy.update_on_put(key) -- it's
    # only set here, in insert_key(), called later from the async write's
    # completion callback. The router's fallback dict lookup was therefore
    # still None at that earlier call, and (before base_eviction_policy.py's
    # note_put() was fixed to skip None) that poisoned this workload's
    # shadow, crashing get_evict_candidates() on `cache.can_evict` the first
    # time an eviction scan reached that entry. Fix: tell the router about
    # the real object here instead, once it genuinely exists -- mirrors
    # CxlBackend's existing explicit-object call pattern. Only for a
    # genuinely new key: if it was already resident, the original
    # insert_key() above already routed this through update_on_hit itself.
    was_resident = key in self.dict
    _orig_disk_insert_key(self, key, *args, **kwargs)
    if not was_resident:
        self.cache_policy.update_on_put(key, self.dict[key])


def _patched_cxl_init(self, *args, **kwargs):
    _orig_cxl_init(self, *args, **kwargs)
    # No backend_dict for CXL -- cxl_backend.py always calls
    # update_on_put(key, obj) with the object explicit (CxlCore has no
    # externally-visible resident-key dict to fall back to).
    self._partition_router = PartitionedPolicyRouter("CXL")


def install() -> None:
    global _installed
    if _installed:
        return
    LocalCPUBackend.__init__ = _patched_cpu_init
    LocalDiskBackend.__init__ = _patched_disk_init
    LocalDiskBackend.insert_key = _patched_disk_insert_key
    if CxlBackend is not None:
        CxlBackend.__init__ = _patched_cxl_init
    _installed = True
    logger.info(
        "partitioned_tier_patch: installed workload-aware partitioning "
        "(DRAM, NVMe%s)", ", CXL" if CxlBackend is not None else " -- CXL plugin not present",
    )
