"""Fixes a real upstream LMCache bug in LocalCPUBackend.batched_allocate()'s
eviction-retry path, discovered while wiring up CXL-tier promotion.

Root cause: the eviction retry loop calls `evict_key.split_layers(batch_size)`
(local_cpu_backend.py, under a "HACK: We assume batch_size=num_layers here"
comment) where `batch_size` is actually the *caller's requested allocation
count* (e.g. 26 chunks for one multi-chunk restore), not the model's number
of layers. `split_layers(n)` builds `LayerCacheEngineKey` objects (a subclass
adding a `layer_id` field to identity/hash), meant for layerwise caching. In
non-layerwise mode (`config.use_layerwise=False`, the default -- and ours),
`hot_cache` is keyed by plain `CacheEngineKey` objects, so every generated
`LayerCacheEngineKey` fails to match via `hot_cache.get(key)`. Every eviction
candidate is therefore rejected, forever, even when hot_cache is full of
individually-evictable entries (ref_count=1, unpinned) -- confirmed via live
instrumentation (debug_refcount_patch.py / debug_evict_patch.py) before
writing this fix.

Fix: in the non-layerwise case, `evict_key` returned by the cache policy is
already the correct, complete lookup key for `hot_cache` -- no per-layer
splitting is needed or correct. This patch is an exact copy of the original
method with that one branch corrected; everything else (including true
layerwise behavior, left untouched) is unchanged.

Also emits a per-evicted-key `tierbench: event=local_cpu_evict_key` line
(workload=<str>, "unknown" outside mixed-workload runs) alongside the
existing aggregate eviction count logged by metrics_patch.py -- this is the
only place in the codebase where the *actual* evicted key is available, so
it's the only place that can attribute *which workload's* content a given
eviction removed (needed to show e.g. one policy protecting RAG hits while
another pushes Conversation sessions out).
"""
import time
from typing import List, Optional, Union

import torch

from lmcache.logging import init_logger
from lmcache.v1.memory_allocators.mixed_memory_allocator import MixedMemoryAllocator
from lmcache.v1.memory_management import MemoryFormat, MemoryObj
from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend

try:
    # Only present for mixed-workload runs -- see workload_tag_patch.py.
    from workload_tag_patch import CHUNK_WORKLOAD_REGISTRY
except ImportError:
    CHUNK_WORKLOAD_REGISTRY: dict = {}

logger = init_logger(__name__)


def _patched_batched_allocate(
    self,
    shapes: Union[torch.Size, list[torch.Size]],
    dtypes: Union[torch.dtype, list[torch.dtype]],
    batch_size: int,
    fmt: Optional[MemoryFormat] = None,
    eviction: bool = True,
    busy_loop: bool = True,
) -> Optional[List[MemoryObj]]:
    logger.debug(
        "Batched allocating memory in local cpu backend with busy loop: %s",
        busy_loop,
    )
    if fmt is None:
        if self.layerwise:
            if self.enable_blending:
                fmt = MemoryFormat.KV_2TD
            else:
                fmt = MemoryFormat.KV_T2D
        else:
            fmt = MemoryFormat.KV_2LTD

    memory_objs = self.memory_allocator.batched_allocate(shapes, dtypes, batch_size, fmt)

    if memory_objs is not None or not eviction:
        return memory_objs

    assert isinstance(self.memory_allocator, MixedMemoryAllocator)

    evict_keys_count = 0
    num_attempts = 0
    while True:
        wait_other_requests = True
        if self.use_hot:
            num_candidates = min(64, max(1, len(self.hot_cache)))
            evict_keys = None
            with self.cpu_lock:
                evict_keys = self.cache_policy.get_evict_candidates(
                    self.hot_cache, num_candidates=num_candidates
                )

                if evict_keys:
                    for evict_key in evict_keys:
                        # FIX: only split into per-layer keys in layerwise
                        # mode, where hot_cache is genuinely keyed by
                        # LayerCacheEngineKey. In non-layerwise mode,
                        # evict_key IS the correct hot_cache key already --
                        # splitting it (with the wrong "num_layers"=batch_size
                        # to begin with) produces keys that can never match.
                        if self.layerwise:
                            evict_key_all_layer = evict_key.split_layers(batch_size)
                        else:
                            evict_key_all_layer = [evict_key]

                        old_mem_objs: list[MemoryObj] = []
                        for key in evict_key_all_layer:
                            old_mem_obj = self.hot_cache.get(key)
                            if old_mem_obj is None or not old_mem_obj.can_evict:
                                old_mem_objs = []
                                break
                            old_mem_objs.append(old_mem_obj)

                        if not old_mem_objs:
                            continue

                        wait_other_requests = False
                        evict_keys_count += len(old_mem_objs)
                        _evict_ts = time.time()
                        for key in evict_key_all_layer:
                            self.cache_policy.update_on_force_evict(key)
                            self.hot_cache.pop(key, None)
                            # Per-evicted-key workload attribution (mixed-
                            # workload runs only) -- lets tier_stats.py show
                            # e.g. "LFU evicted 80% Conversation, 5% RAG",
                            # not just an aggregate DRAM eviction count.
                            logger.info(
                                "tierbench: event=local_cpu_evict_key ts=%f workload=%s",
                                _evict_ts,
                                CHUNK_WORKLOAD_REGISTRY.get(key.chunk_hash, "unknown"),
                            )

                        self.memory_allocator.batched_free(old_mem_objs)

                        logger.debug(
                            "Evicting %d chunks from cpu memory", len(old_mem_objs)
                        )
                        break
                if wait_other_requests:
                    self.stats_monitor.update_local_cpu_evict_failed_count(
                        num_candidates
                    )

        if wait_other_requests:
            if not busy_loop:
                logger.debug(
                    "Not busy looping because we are not immediately able to evict"
                )
                break

            time_to_wait = 0.1
            logger.warning(
                "No eviction candidates found in local cpu backend. "
                "Local cpu memory is under pressure. "
                "Waiting for %s seconds before retrying.",
                time_to_wait,
            )
            time.sleep(time_to_wait)

        memory_objs = self.memory_allocator.batched_allocate(shapes, dtypes, batch_size, fmt)
        if memory_objs is not None:
            break

        num_attempts += 1
        logger.debug(
            "Unable to allocate memory object after %d"
            " attempts of local cpu backend batched_allocate()",
            num_attempts,
        )
    self.stats_monitor.update_local_cpu_evict_metrics(evict_keys_count)
    return memory_objs


LocalCPUBackend.batched_allocate = _patched_batched_allocate
logger.info(
    "fix_batched_allocate_patch: patched LocalCPUBackend.batched_allocate "
    "(non-layerwise eviction-retry key-mismatch fix)"
)
