"""Sliding-window dynamic quota tracker for PartitionedPolicyRouter.

Replaces partition_config.QUOTA_FRACTIONS's fixed, run-long-constant
per-workload target share with a live estimate recomputed from the last
N observed DRAM chunk-put events, tagged by workload. DRAM puts (not raw
HTTP request arrivals) are used as the signal because DRAM is the
universal first-write tier for every fresh chunk (Section "Write and
Insertion Path": lookups go DRAM -> CXL -> NVMe, and CXL/NVMe only ever
receive already-known chunks via later promotion/demotion) -- so counting
DRAM puts only, and not CXL/NVMe puts too, avoids counting the same
logical chunk's later tier movements as if they were independent new
arrivals. This is a proxy for true per-request arrival rate, not an exact
measure of it, but scales consistently across workloads so the *relative*
live share it produces is meaningful.

Shared as one process-wide singleton across all three tier routers
(DRAM/CXL/NVMe) -- quota is already a cross-tier concept in the static
design too (partition_config.quota_for() takes no tier argument), so the
dynamic replacement keeps that same invariant: one live share per
workload, reused by every tier's eviction-priority ordering.

Only active when TIERBENCH_DYNAMIC_QUOTA=1 is set (see partition_config.py);
importing/instantiating this module has zero effect otherwise.
"""
import collections
import os

from lmcache.logging import init_logger

from partition_config import WORKLOADS

logger = init_logger(__name__)

WINDOW_N = int(os.environ.get("TIERBENCH_DYNAMIC_QUOTA_WINDOW", "200"))
EMA_ALPHA = float(os.environ.get("TIERBENCH_DYNAMIC_QUOTA_ALPHA", "0.15"))
FLOOR = float(os.environ.get("TIERBENCH_DYNAMIC_QUOTA_FLOOR", "0.05"))
_LOG_EVERY = 50


class DynamicQuotaTracker:
    def __init__(self):
        self._window = collections.deque(maxlen=WINDOW_N)
        # Neutral start: equal share across tracked workloads, not the
        # static config's hand-tuned split -- the whole point is to let
        # the live window discover the real ratio itself.
        self._ema = {w: 1.0 / len(WORKLOADS) for w in WORKLOADS}
        self._n_recorded = 0

    def record(self, workload: str) -> None:
        if workload not in self._ema:
            return  # "unknown" bucket: not part of the tracked/quota'd set
        self._window.append(workload)
        self._recompute()
        self._n_recorded += 1
        if self._n_recorded % _LOG_EVERY == 0:
            logger.info(
                "tierbench: event=dynamic_quota_snapshot n=%d window=%d quotas=%s",
                self._n_recorded, len(self._window),
                {w: round(v, 3) for w, v in self._ema.items()},
            )

    def _recompute(self) -> None:
        counts = collections.Counter(self._window)
        total = len(self._window)
        raw_share = {w: counts.get(w, 0) / total for w in WORKLOADS}
        for w in WORKLOADS:
            self._ema[w] = EMA_ALPHA * raw_share[w] + (1 - EMA_ALPHA) * self._ema[w]
        # Floor + renormalize so shares still sum to 1.0 -- prevents a
        # workload mid-lull from being quota-starved to ~0% and having its
        # still-resident (and likely still-needed) content evicted first
        # the moment any other workload is even slightly over its own share.
        floored = {w: max(v, FLOOR) for w, v in self._ema.items()}
        s = sum(floored.values())
        self._ema = {w: v / s for w, v in floored.items()}

    def quota_for(self, workload: str) -> float:
        return self._ema.get(workload, 0.0)

    def snapshot(self) -> dict:
        return dict(self._ema)


_tracker = DynamicQuotaTracker()


def record_arrival(workload: str) -> None:
    _tracker.record(workload)


def dynamic_quota_for(workload: str) -> float:
    return _tracker.quota_for(workload)


def snapshot() -> dict:
    return _tracker.snapshot()
