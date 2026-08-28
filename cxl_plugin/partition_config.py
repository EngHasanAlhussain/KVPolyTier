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
# get_cache_policy() accepts: "LRU", "LFU", "FIFO", "MRU", "PGDSF", "ARC",
# "S3FIFO".
#
# Derived from the single-workload 7-policy sweep (thesis Table 3.1 /
# tab:tier-behaviour), using run time and NVMe P99 as the primary criterion
# (DRAM hit rate alone is a known-deceptive proxy -- see the ToolAgent/LRU
# finding in that table's discussion). One policy per workload, applied
# uniformly across all three tiers: there is real single-workload evidence
# to justify *which policy* per workload, but no real evidence to justify
# *tier-specific* variation within a workload, so the earlier hand-varied
# per-tier table (LRU/LRU/FIFO for Conversation, etc.) has been replaced
# rather than kept.
#
#   conversation -> FIFO: best DRAM hit (54.9%), fastest run time (956.4s),
#     and by far the best NVMe P99 (6.02ms vs LRU's 5906.22ms).
#   rag          -> PGDSF: best DRAM hit (60.4%), low NVMe P99 (9.10ms);
#     also the one domain-specific policy, built for exactly this
#     Zipfian-popularity access pattern.
#   toolagent    -> LFU: near-best run time (1216.4s, vs MRU's 1178.7s),
#     far higher DRAM retention (83.4% vs MRU's 40.2%) at a comparable
#     NVMe P99 (9.33ms vs 5.89ms). MRU is marginally faster in isolation
#     but picking the deliberate worst-case control as the production
#     policy for a workload with real reuse structure (branching tool-call
#     prefixes) was judged the less defensible choice; MRU is the single
#     pre-registered fallback (TIERBENCH_TOOLAGENT_POLICY_OVERRIDE=MRU) if
#     LFU does not show a TTFT/makespan improvement over the global
#     baseline.
POLICY_CONFIG: dict[str, dict[str, str]] = {
    "conversation": {"DRAM": "FIFO", "CXL": "FIFO", "NVMe": "FIFO"},
    "rag":          {"DRAM": "PGDSF", "CXL": "PGDSF", "NVMe": "PGDSF"},
    "toolagent":    {"DRAM": "LFU", "CXL": "LFU", "NVMe": "LFU"},
    # Fallback bucket for any chunk that arrives before workload_tag_patch
    # has classified it, or that isn't part of the configured mix at all.
    # LRU is a reasonable default with no special justification beyond
    # "least surprising" -- this bucket should see ~0 traffic in practice.
    "unknown":      {"DRAM": "LRU", "CXL": "LRU", "NVMe": "LRU"},
}

import os as _os

_toolagent_override = _os.environ.get("TIERBENCH_TOOLAGENT_POLICY_OVERRIDE")
if _toolagent_override:
    POLICY_CONFIG["toolagent"] = {
        "DRAM": _toolagent_override, "CXL": _toolagent_override, "NVMe": _toolagent_override,
    }

# Mirrors the ToolAgent override above, added to test a data-motivated
# alternative for Conversation: MRU consistently shows the best or
# second-best P99 tail latency across every mixed-workload sweep run this
# project (33/33/33 and 70/30 global baselines), while Conversation's
# current FIFO assignment was chosen from single-workload run time alone
# (Table tab:tier-behaviour) and never tested against this specific
# mixed-workload pattern.
_conversation_override = _os.environ.get("TIERBENCH_CONVERSATION_POLICY_OVERRIDE")
if _conversation_override:
    POLICY_CONFIG["conversation"] = {
        "DRAM": _conversation_override, "CXL": _conversation_override, "NVMe": _conversation_override,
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

_override = _os.environ.get("TIERBENCH_QUOTA_OVERRIDE")
if _override:
    QUOTA_FRACTIONS = _json.loads(_override)

TIERS = ("DRAM", "CXL", "NVMe")
WORKLOADS = ("conversation", "rag", "toolagent")

# When set, quota_for() delegates to dynamic_quota.py's live sliding-window
# estimate instead of the static QUOTA_FRACTIONS constant above. Off by
# default so every prior static-quota experiment (RQ1-RQ6, all thesis
# results to date) stays reproducible unchanged.
_DYNAMIC_QUOTA = _os.environ.get("TIERBENCH_DYNAMIC_QUOTA", "0") == "1"


def policy_for(workload: str, tier: str) -> str:
    cfg = POLICY_CONFIG.get(workload, POLICY_CONFIG["unknown"])
    return cfg.get(tier, "LRU")


def quota_for(workload: str) -> float:
    if _DYNAMIC_QUOTA:
        from dynamic_quota import dynamic_quota_for

        return dynamic_quota_for(workload)
    return QUOTA_FRACTIONS.get(workload, 0.0)
