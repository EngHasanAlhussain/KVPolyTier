#!/usr/bin/env python3
"""Launches `vllm serve` with the CXL tiering backend patch applied first.

Usage: identical to `vllm serve ...` -- just run this instead of the CLI.
The reorder_patch import must happen before vLLM constructs any LMCache
StorageManager, so it's applied here before vllm's own entrypoint runs.
"""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_REPO_ROOT, "cxl_plugin"))
import reorder_patch  # noqa: E402,F401
import fix_batched_allocate_patch  # noqa: E402,F401
import fix_lfu_patch  # noqa: E402,F401
import pgdsf_patch  # noqa: E402,F401
import arc_patch  # noqa: E402,F401
import s3fifo_patch  # noqa: E402,F401
import metrics_patch  # noqa: E402,F401
import queue_time_patch  # noqa: E402,F401

_mixed_workload = os.environ.get("TIERBENCH_MIXED_WORKLOAD") == "1"
_cache_mode = os.environ.get("TIERBENCH_CACHE_MODE", "global")

if _mixed_workload or _cache_mode == "partitioned":
    # Needed by mixed-workload cells AND by --cache-mode partitioned (even
    # against a single-workload trace -- the partition router still needs
    # every chunk's workload tag to route correctly, it just degenerates to
    # one active partition). See workload_tag_patch.py's install() docstring
    # for why this isn't an unconditional import-time side effect.
    import workload_tag_patch  # noqa: E402

    workload_tag_patch.install()

if _cache_mode == "partitioned":
    import partitioned_tier_patch  # noqa: E402

    partitioned_tier_patch.install()
elif _cache_mode != "global":
    raise ValueError(f"unknown TIERBENCH_CACHE_MODE={_cache_mode!r}, expected 'global' or 'partitioned'")

from vllm.entrypoints.cli.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
