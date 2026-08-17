"""Instrumentation for the tiering benchmark harness: logs local_cpu (DRAM)
hits, CXL hits (with size/duration), and local_cpu evictions, all with
wall-clock timestamps, so the benchmark's tier_stats.py can reconstruct
hit-rate breakdowns and occupancy-over-time curves purely by parsing the
server log after each run -- no live stats API needed.

All lines are tagged "tierbench:" for easy grep/parse. Format (space
separated key=value after the tag, stable for regex parsing):

  tierbench: event=local_cpu_hit ts=<float> nbytes=<int> workload=<str>
  tierbench: event=cxl_hit ts=<float> n_keys=<int> nbytes=<int> dur_s=<float> workload=<str>
  tierbench: event=cxl_store ts=<float> nbytes=<int> workload=<str>
  tierbench: event=local_cpu_evict ts=<float> n_chunks=<int>
  tierbench: event=local_disk_hit ts=<float> n_keys=<int> nbytes=<int> dur_s=<float> workload=<str>
  tierbench: event=disk_write ts=<float> nbytes=<int> dur_s=<float> workload=<str>

The `workload=<str>` field is only meaningful for mixed-workload runs (see
workload_tag_patch.py); for single-workload baseline runs it's always
"unknown" (harmless -- tier_stats.py's existing numeric-only regex never
extracted it anyway, so its absence/presence doesn't affect the original
global hit-rate metrics at all).
"""
import time

from lmcache.logging import init_logger
from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.v1.storage_backend.local_disk_backend import LocalDiskBackend

try:
    from workload_tag_patch import CHUNK_WORKLOAD_REGISTRY
except ImportError:
    CHUNK_WORKLOAD_REGISTRY: dict = {}

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# local_cpu (DRAM) hits
# ---------------------------------------------------------------------------
_orig_get_blocking = LocalCPUBackend.get_blocking


def _patched_get_blocking(self, key):
    obj = _orig_get_blocking(self, key)
    if obj is not None:
        try:
            nbytes = int(obj.get_size())
        except Exception:
            nbytes = 0
        logger.info(
            "tierbench: event=local_cpu_hit ts=%f nbytes=%d workload=%s",
            time.time(), nbytes,
            CHUNK_WORKLOAD_REGISTRY.get(key.chunk_hash, "unknown"),
        )
    return obj


LocalCPUBackend.get_blocking = _patched_get_blocking

# ---------------------------------------------------------------------------
# local_cpu (DRAM) evictions -- wrap batched_allocate (already monkeypatched
# by fix_batched_allocate_patch, which must be imported before this module)
# to log every chunk actually evicted. Per-evicted-key workload attribution
# (needed to see e.g. "LFU evicting Conversation while protecting RAG") is
# logged separately, per key, directly inside fix_batched_allocate_patch.py's
# eviction loop (as event=local_cpu_evict_key) -- this aggregate count-only
# line is kept exactly as in the single-workload baseline for backward
# compatibility with existing tier_stats.py global-metric parsing.
# ---------------------------------------------------------------------------
_orig_batched_allocate = LocalCPUBackend.batched_allocate


def _patched_batched_allocate(self, shapes, dtypes, batch_size, fmt=None, eviction=True, busy_loop=True):
    before_size = len(self.hot_cache)
    result = _orig_batched_allocate(
        self, shapes, dtypes, batch_size, fmt=fmt, eviction=eviction, busy_loop=busy_loop
    )
    after_size = len(self.hot_cache)
    # Net size change from *this* call's own inserts hasn't happened yet at
    # this point (allocate() only reserves memory; hot_cache insertion
    # happens later via submit_put_task), so any decrease here reflects
    # real evictions this call performed.
    evicted = before_size - after_size
    if evicted > 0:
        logger.info(
            "tierbench: event=local_cpu_evict ts=%f n_chunks=%d",
            time.time(), evicted,
        )
    return result


LocalCPUBackend.batched_allocate = _patched_batched_allocate

# ---------------------------------------------------------------------------
# local_disk (NVMe) hits -- completes the DRAM/CXL/disk hit-rate breakdown.
# ---------------------------------------------------------------------------
_orig_disk_get_blocking = LocalDiskBackend.get_blocking
_orig_disk_batched_get_blocking = LocalDiskBackend.batched_get_blocking


def _log_disk_hits(keys, objs, dur_s):
    hit_workloads = []
    nbytes = 0
    for k, o in zip(keys, objs):
        if o is None:
            continue
        try:
            nbytes += int(o.get_size())
        except Exception:
            pass
        hit_workloads.append(CHUNK_WORKLOAD_REGISTRY.get(k.chunk_hash, "unknown"))
    if not hit_workloads:
        return
    # A batched disk lookup is driven by one request's own missing-chunk
    # list, so every hit here belongs to the same workload in practice; the
    # first hit's classification is representative for the batch.
    logger.info(
        "tierbench: event=local_disk_hit ts=%f n_keys=%d nbytes=%d dur_s=%f workload=%s",
        time.time(), len(hit_workloads), nbytes, dur_s, hit_workloads[0],
    )


def _patched_disk_get_blocking(self, key):
    t0 = time.time()
    obj = _orig_disk_get_blocking(self, key)
    _log_disk_hits([key], [obj], time.time() - t0)
    return obj


def _patched_disk_batched_get_blocking(self, keys):
    t0 = time.time()
    objs = _orig_disk_batched_get_blocking(self, keys)
    _log_disk_hits(keys, objs, time.time() - t0)
    return objs


LocalDiskBackend.get_blocking = _patched_disk_get_blocking
LocalDiskBackend.batched_get_blocking = _patched_disk_batched_get_blocking

# ---------------------------------------------------------------------------
# local_disk (NVMe) writes -- the actual synchronous file I/O happens inside
# async_save_bytes_to_disk (dispatched onto LocalDiskBackend's own asyncio
# worker loop by submit_put_task/batched_submit_put_task), so that's the
# right place to time real write latency and volume, not the dispatch call.
# ---------------------------------------------------------------------------
_orig_async_save_bytes_to_disk = LocalDiskBackend.async_save_bytes_to_disk


def _patched_async_save_bytes_to_disk(self, key, memory_obj, on_complete_callback=None):
    t0 = time.time()
    try:
        nbytes = int(memory_obj.get_size())
    except Exception:
        nbytes = 0
    result = _orig_async_save_bytes_to_disk(
        self, key, memory_obj, on_complete_callback=on_complete_callback
    )
    logger.info(
        "tierbench: event=disk_write ts=%f nbytes=%d dur_s=%f workload=%s",
        t0, nbytes, time.time() - t0,
        CHUNK_WORKLOAD_REGISTRY.get(key.chunk_hash, "unknown"),
    )
    return result


LocalDiskBackend.async_save_bytes_to_disk = _patched_async_save_bytes_to_disk

logger.info("metrics_patch: DRAM/CXL/disk hit/evict/write instrumentation installed")
