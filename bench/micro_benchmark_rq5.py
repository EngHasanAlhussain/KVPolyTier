#!/usr/bin/env python3
"""RQ5 runtime-overhead & scalability micro-benchmark.

Measures, in isolation from any GPU/network/scheduling noise, the real
Python-level cost of PolyTier's per-workload shadow-tracking + eviction
routing against LMCache's own stock LRU/LFU cache_policy classes -- using
the actual production code for both (base_eviction_policy.py /
partitioned_policy_router.py / partition_config.py from the real
partitioning implementation, and lmcache.v1.storage_backend.cache_policy's
real LRUCachePolicy/LFUCachePolicy via the same get_cache_policy() factory
PolyTier itself calls), not reimplementations. "Global LRU"/"Global LFU"
and "PolyTier" in this benchmark's output are the literal code paths
exercised by the real RQ3 server runs, driven directly instead of through
a live vLLM/GPU request -- so this isolates the mechanism RQ3's TBT-tail
finding pointed at (see RQ3 Panel C: PolyTier's TBT P99 ran ~15-17% higher
than Global LRU/FIFO at high load).

Real per-chunk KV-cache size used for the memory-overhead-% comparison:
chunk_size=256 tokens (from lmcache_config.yaml), Qwen2.5-1.5B-Instruct's
real architecture (28 layers, 2 KV heads, head_dim=128, bf16) ->
2(K+V) * 2(kv_heads) * 128(head_dim) * 2(bf16 bytes) * 256(chunk_size) * 28(layers)
= 7,340,032 bytes/chunk -- cross-checked against the real `nbytes=7340032`
value LMCache itself reports in every RQ3 server log's tierbench: lines
(via MemoryObj.get_size()), not just computed from the formula.

Scale note: the real RQ3 testbed's 2GB DRAM budget holds only ~292 chunks
of this size. The 10k/100k/1M scales tested here (~70GB/~700GB/~7TB of
notional KV-cache) deliberately go far beyond that -- this is a
*scalability* study (how does PolyTier's overhead grow as tracked-block
count grows for a larger-memory deployment), not a claim about what the
current testbed configuration actually holds.
"""
import gc
import os
import random
import statistics
import sys
import time
import tracemalloc

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # bench/ -> repo root
sys.path.insert(0, os.path.join(_REPO_ROOT, "cxl_plugin"))

from lmcache.utils import CacheEngineKey  # noqa: E402
from lmcache.v1.storage_backend.cache_policy import get_cache_policy  # noqa: E402

from base_eviction_policy import BaseEvictionPolicy  # noqa: E402
from partition_config import policy_for  # noqa: E402
from partitioned_policy_router import PartitionedPolicyRouter  # noqa: E402
import workload_tag_patch  # noqa: E402
import arc_patch  # noqa: E402,F401
import pgdsf_patch  # noqa: E402,F401
import s3fifo_patch  # noqa: E402,F401
import partition_config  # noqa: E402

# Pin the ORIGINAL, simple per-tier policy assignment (rag=LFU,
# toolagent=LRU, conversation=LRU) that RQ2/RQ3's real aggressor-load
# server runs used and this benchmark's own bench_polytier() docstring
# claims -- partition_config.POLICY_CONFIG's module-level default has
# since been mutated (for the unrelated dynamic-quota-tracker work) to
# the seven-policy-*derived* assignment (rag=PGDSF, toolagent=LFU,
# conversation=FIFO). Without this override, bench_polytier() silently
# measures PGDSF's own (much slower) note_hit cost for the RAG-tagged
# 40% of lookups instead of the original assignment's LFU.
partition_config.POLICY_CONFIG["rag"] = {"DRAM": "LFU", "CXL": "LFU", "NVMe": "LFU"}
partition_config.POLICY_CONFIG["toolagent"] = {"DRAM": "LRU", "CXL": "LRU", "NVMe": "LRU"}
partition_config.POLICY_CONFIG["conversation"] = {"DRAM": "LRU", "CXL": "LRU", "NVMe": "LRU"}

REAL_CHUNK_BYTES = 7_340_032  # cross-checked against real tierbench: nbytes= values
DRAM_BUDGET_GB = 2.0  # the actual RQ3 config
DRAM_BUDGET_BYTES = DRAM_BUDGET_GB * (1024**3)

SCALES = [10_000, 100_000, 1_000_000]
N_TRIALS = 2000  # per-op timing trials at each scale
QUOTA_SPLIT = {"rag": 0.4, "toolagent": 0.4, "conversation": 0.2}  # matches RQ3's TIERBENCH_QUOTA_OVERRIDE


class FakeResident:
    """Stand-in for a real MemoryObj/DiskCacheMetadata. `.can_evict` is
    the only attribute stock LRU/FIFO/LFU/MRU or PolyTier's eviction
    code touches (see fifo.py/lru.py/lfu.py's get_evict_candidates, all
    checked directly before writing this). 98% evictable, 2% pinned,
    matching a realistic small in-flight-request fraction (RQ3 ran at
    max_concurrency=64 against tens of thousands of resident chunks).

    `.cached_positions` additionally stands in for the real per-chunk
    max-token-position tensor PGDSFCachePolicy._estimate_cost() reads
    (metadata.cached_positions on a real MemoryObj/DiskCacheMetadata) --
    without it, _estimate_cost() falls back to a constant cost=1.0 for
    every key, which collapses PGDSF's whole resident set onto one
    identical priority value and forces sortedcontainers.SortedList's
    remove() into an O(n) same-key linear scan (verified via cProfile:
    ~9,600 CacheEngineKey.__eq__ calls per remove() at n=20,000) -- a
    pathology specific to this uniform-cost artifact, not representative
    of PGDSF against real KV chunks with genuinely varying positions."""

    __slots__ = ("can_evict", "cached_positions")

    def __init__(self, can_evict: bool, cached_positions=None):
        self.can_evict = can_evict
        self.cached_positions = cached_positions


def make_keys(n: int, seed: int) -> list[CacheEngineKey]:
    rng = random.Random(seed)
    return [
        CacheEngineKey(
            model_name="Qwen/Qwen2.5-1.5B-Instruct", world_size=1, worker_id=0,
            chunk_hash=rng.getrandbits(63), dtype=torch.bfloat16,
        )
        for _ in range(n)
    ]


def make_cached_positions(rng: random.Random):
    # A real chunk's max cached token position -- context lengths up to
    # ~32k tokens across this project's traces (Section on workload
    # classes), so a wide, high-cardinality range that avoids collapsing
    # many keys onto the same PGDSF priority value (see FakeResident).
    return torch.tensor([rng.randint(0, 32_768)])


def time_ops(fn, n_trials: int) -> dict:
    """Runs fn() n_trials times, returns wall-clock (perf_counter_ns) and
    CPU-time (process_time) stats in microseconds per call."""
    wall_us, cpu_us = [], []
    for _ in range(n_trials):
        t0_wall, t0_cpu = time.perf_counter_ns(), time.process_time()
        fn()
        t1_wall, t1_cpu = time.perf_counter_ns(), time.process_time()
        wall_us.append((t1_wall - t0_wall) / 1000.0)
        cpu_us.append((t1_cpu - t0_cpu) * 1e6)
    return {
        "wall_us_mean": statistics.fmean(wall_us),
        "wall_us_p50": statistics.median(wall_us),
        "wall_us_p99": statistics.quantiles(wall_us, n=100)[98] if len(wall_us) >= 100 else max(wall_us),
        "cpu_us_mean": statistics.fmean(cpu_us),
    }


def bench_global(policy_name: str, n: int) -> dict:
    """Stock LMCache cache_policy (get_cache_policy factory), exactly as
    used by --cache-mode global -- no partitioning wrapper at all."""
    gc.collect()
    tracemalloc.start()
    impl = get_cache_policy(policy_name)
    shadow = impl.init_mutable_mapping()
    keys = make_keys(n, seed=1)
    pos_rng = random.Random(4)
    for k in keys:
        shadow[k] = FakeResident(can_evict=True, cached_positions=make_cached_positions(pos_rng))
        impl.update_on_put(k)
    # 2% pinned, scattered
    rng = random.Random(2)
    for k in rng.sample(keys, max(1, n // 50)):
        shadow[k].can_evict = False
    _, mem_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    lookup_keys = random.Random(3).sample(keys, min(N_TRIALS, n))
    it = iter(lookup_keys)
    lookup_stats = time_ops(lambda: impl.update_on_hit(next(it), shadow), min(N_TRIALS, len(lookup_keys)))

    def evict_and_replace():
        cand = impl.get_evict_candidates(shadow, num_candidates=1)
        if cand:
            k = cand[0]
            del shadow[k]
            impl.update_on_force_evict(k)
            newk = CacheEngineKey(model_name="x", world_size=1, worker_id=0,
                                   chunk_hash=random.getrandbits(63), dtype=torch.bfloat16)
            shadow[newk] = FakeResident(can_evict=True, cached_positions=make_cached_positions(pos_rng))
            impl.update_on_put(newk)

    evict_stats = time_ops(evict_and_replace, N_TRIALS)
    return {"policy": policy_name, "n": n, "memory_bytes": mem_peak,
            "lookup": lookup_stats, "evict": evict_stats}


def bench_polytier(n: int) -> dict:
    """Real PartitionedPolicyRouter (used by --cache-mode partitioned),
    for the DRAM tier -- same policy_for() mapping RQ3 actually ran with
    (rag=LFU, toolagent=LRU, conversation=LRU on DRAM)."""
    workload_tag_patch.CHUNK_WORKLOAD_REGISTRY.clear()
    gc.collect()
    tracemalloc.start()
    router = PartitionedPolicyRouter("DRAM")

    rng = random.Random(1)
    keys = make_keys(n, seed=1)
    workloads = list(QUOTA_SPLIT.keys())
    weights = list(QUOTA_SPLIT.values())
    resident: dict = {}
    for k in keys:
        w = rng.choices(workloads, weights=weights, k=1)[0]
        workload_tag_patch.CHUNK_WORKLOAD_REGISTRY[k.chunk_hash] = w
        obj = FakeResident(can_evict=True)
        resident[k] = obj
        router.update_on_put(k, obj)
    rng2 = random.Random(2)
    for k in rng2.sample(keys, max(1, n // 50)):
        resident[k].can_evict = False

    _, mem_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    lookup_keys = random.Random(3).sample(keys, min(N_TRIALS, n))
    it = iter(lookup_keys)
    lookup_stats = time_ops(lambda: router.update_on_hit(next(it), None), min(N_TRIALS, len(lookup_keys)))

    def evict_and_replace():
        cand = router.get_evict_candidates(None, num_candidates=1)
        if cand:
            k = cand[0]
            router.update_on_force_evict(k)
            neww = rng.choices(workloads, weights=weights, k=1)[0]
            newk = CacheEngineKey(model_name="x", world_size=1, worker_id=0,
                                   chunk_hash=random.getrandbits(63), dtype=torch.bfloat16)
            workload_tag_patch.CHUNK_WORKLOAD_REGISTRY[newk.chunk_hash] = neww
            obj = FakeResident(can_evict=True)
            router.update_on_put(newk, obj)

    evict_stats = time_ops(evict_and_replace, N_TRIALS)
    return {"policy": "PolyTier", "n": n, "memory_bytes": mem_peak,
            "lookup": lookup_stats, "evict": evict_stats}


def main():
    rows = []
    for n in SCALES:
        for policy in ("LRU", "LFU", "FIFO", "MRU", "ARC", "PGDSF", "S3FIFO"):
            rows.append(bench_global(policy, n))
        rows.append(bench_polytier(n))

    print(f"\n{'system':<10} {'n':>9} {'lookup_p50_us':>14} {'lookup_p99_us':>14} "
          f"{'evict_p50_us':>13} {'evict_p99_us':>13} {'evict_cpu_us':>13} "
          f"{'mem_MB':>9} {'mem_%_of_equiv_KV':>18}")
    for r in rows:
        equiv_kv_bytes = r["n"] * REAL_CHUNK_BYTES
        mem_pct = 100.0 * r["memory_bytes"] / equiv_kv_bytes
        print(f"{r['policy']:<10} {r['n']:>9} {r['lookup']['wall_us_p50']:>14.3f} "
              f"{r['lookup']['wall_us_p99']:>14.3f} {r['evict']['wall_us_p50']:>13.3f} "
              f"{r['evict']['wall_us_p99']:>13.3f} {r['evict']['cpu_us_mean']:>13.3f} "
              f"{r['memory_bytes'] / 1e6:>9.3f} {mem_pct:>18.5f}")

    print(f"\nreal_per_chunk_kv_bytes={REAL_CHUNK_BYTES} "
          f"dram_budget_gb={DRAM_BUDGET_GB} "
          f"chunks_fitting_in_real_dram_budget={int(DRAM_BUDGET_BYTES / REAL_CHUNK_BYTES)}")

    import json
    _out_dir = os.path.join(_REPO_ROOT, "bench", "results")
    os.makedirs(_out_dir, exist_ok=True)  # bench/results/ is gitignored, won't exist on a fresh clone
    json.dump(rows, open(os.path.join(_out_dir, "rq5_microbenchmark.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
