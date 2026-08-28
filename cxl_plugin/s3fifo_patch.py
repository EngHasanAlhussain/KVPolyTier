"""Registers S3FIFOCachePolicy (Yang et al., SOSP 2023) as a new
cache_policy option, selectable the same way as the built-in LRU/FIFO/LFU/
MRU policies via `cache_policy: "S3FIFO"` in lmcache_config.yaml -- no
LMCache source changes.

Same registration mechanism as pgdsf_patch.py/arc_patch.py: LMCache's own
get_cache_policy() factory looks up a hardcoded POLICY_MAPPING dict with no
plugin/module_path mechanism, so adding a named policy means adding an
entry to that dict at import time.
"""
from lmcache.logging import init_logger
from lmcache.v1.storage_backend.cache_policy import POLICY_MAPPING

from s3fifo_policy import S3FIFOCachePolicy

logger = init_logger(__name__)

POLICY_MAPPING["S3FIFO"] = S3FIFOCachePolicy
logger.info("s3fifo_patch: registered S3FIFOCachePolicy as cache_policy 'S3FIFO'")
