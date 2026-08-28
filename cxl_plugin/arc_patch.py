"""Registers ARCCachePolicy (Adaptive Replacement Cache, Megiddo & Modha,
FAST 2003) as a new cache_policy option, selectable the same way as the
built-in LRU/FIFO/LFU/MRU policies via `cache_policy: "ARC"` in
lmcache_config.yaml -- no LMCache source changes.

Same registration mechanism as pgdsf_patch.py: LMCache's own
get_cache_policy() factory looks up a hardcoded POLICY_MAPPING dict with no
plugin/module_path mechanism, so adding a named policy means adding an
entry to that dict at import time.
"""
from lmcache.logging import init_logger
from lmcache.v1.storage_backend.cache_policy import POLICY_MAPPING

from arc_policy import ARCCachePolicy

logger = init_logger(__name__)

POLICY_MAPPING["ARC"] = ARCCachePolicy
logger.info("arc_patch: registered ARCCachePolicy as cache_policy 'ARC'")
