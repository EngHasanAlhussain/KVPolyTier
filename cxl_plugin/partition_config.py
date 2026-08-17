"""Configuration for Workload-Aware Memory Partitioning ("soft" quota-based
partitioning -- see partitioned_tier_patch.py's module docstring for what
that means and why it's the buildable option, as opposed to true separate
per-workload memory arenas, which LMCache's allocators don't support without
a much larger rewrite).

Naming note: the workload key here is "toolagent" (no underscore), not
"tool_agent" as in the original request -- this must exactly match the
string every RequestUnit.workload / CHUNK_WORKLOAD_REGISTRY value already
uses everywhere else in this project (trace_workloads.py, workloads.py,
mixed_workloads.py). A mismatch here wouldn't error -- it would just make
that workload's partition silently never match any real chunk and fall
back to the "unknown" bucket, which is worse than an error because it fails
quietly. Double-checked against trace_workloads.py/workloads.py before
writing this.
"""

# policy_name per (workload, tier). Values are anything lmcache's
# get_cache_policy() accepts: "LRU", "LFU", "FIFO" (also "MRU", unused here).
POLICY_CONFIG: dict[str, dict[str, str]] = {
    "conversation": {"DRAM": "LRU", "CXL": "LRU", "NVMe": "FIFO"},
    "rag":          {"DRAM": "LFU", "CXL": "LFU", "NVMe": "LRU"},
    "toolagent":    {"DRAM": "LRU", "CXL": "FIFO", "NVMe": "FIFO"},
    # Fallback bucket for any chunk that arrives before workload_tag_patch
    # has classified it, or that isn't part of the configured mix at all.
    # LRU is a reasonable default with no special justification beyond
    # "least surprising" -- this bucket should see ~0 traffic in practice.
    "unknown":      {"DRAM": "LRU", "CXL": "LRU", "NVMe": "LRU"},
}

# Target resident-share per workload, used only for eviction *preference*
# (which workload's own policy gets asked to pick a victim when the shared
# pool is full) -- NOT a hard capacity reservation; the underlying pool is
# still one shared arena per tier (see module docstring in
# partitioned_tier_patch.py for why).
#
# Overridable via TIERBENCH_QUOTA_OVERRIDE (a JSON object string, e.g.
# '{"conversation":0.2,"rag":0.4,"toolagent":0.4}'), read once at import
# time -- added for the RQ3 aggressor experiment (run_aggressor_experiment.py),
# which deliberately gives the two *victim* workloads (RAG, ToolAgent) the
# larger 40% shares and the *aggressor* (Conversation) only 20%, the
# opposite emphasis from the default below. The default is left unchanged
# so every prior experiment's already-documented config (and results)
# stays reproducible without this env var set.
QUOTA_FRACTIONS: dict[str, float] = {
    "conversation": 0.4,
    "rag": 0.4,
    "toolagent": 0.2,
}
import json as _json
import os as _os

_override = _os.environ.get("TIERBENCH_QUOTA_OVERRIDE")
if _override:
    QUOTA_FRACTIONS = _json.loads(_override)

TIERS = ("DRAM", "CXL", "NVMe")
WORKLOADS = ("conversation", "rag", "toolagent")


def policy_for(workload: str, tier: str) -> str:
    cfg = POLICY_CONFIG.get(workload, POLICY_CONFIG["unknown"])
    return cfg.get(tier, "LRU")


def quota_for(workload: str) -> float:
    return QUOTA_FRACTIONS.get(workload, 0.0)
