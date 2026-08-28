"""Registers PGDSFCachePolicy (Prefix-aware Greedy-Dual-Size-Frequency,
adapted from RAGCache, arXiv:2404.12457) as a new cache_policy option,
selectable the same way as the built-in LRU/FIFO/LFU/MRU policies via
`cache_policy: "PGDSF"` in lmcache_config.yaml -- no LMCache source changes.

LMCache's own get_cache_policy() factory (cache_policy/__init__.py) looks up
POLICY_MAPPING, a hardcoded dict with no plugin/module_path mechanism
(unlike storage_plugins, which does support one) -- so the only non-invasive
way to add a new named policy is to add an entry to that dict at import
time, exactly like every other *_patch.py file in this project patches
LMCache behavior without touching its installed source.
"""
from lmcache.logging import init_logger
from lmcache.v1.storage_backend.cache_policy import POLICY_MAPPING

from pgdsf_policy import PGDSFCachePolicy

logger = init_logger(__name__)

POLICY_MAPPING["PGDSF"] = PGDSFCachePolicy
logger.info("pgdsf_patch: registered PGDSFCachePolicy as cache_policy 'PGDSF'")
