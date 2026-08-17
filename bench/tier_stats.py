"""Parses the "tierbench:" log lines emitted by metrics_patch.py /
cxl_backend.py (see that module's docstring for the exact line format) into
tiering/cache-efficiency metrics for one benchmark run: DRAM vs CXL vs disk
hit-rate breakdown, promotion count/volume/latency, and an approximate
DRAM/CXL occupancy-over-time curve reconstructed from store/evict/promote
events.

Log-based rather than a live stats API because LMCache's internal API
server doesn't expose occupancy/hit-rate stats (checked: /hot_cache/status
is just an enabled/disabled flag), and this is simpler and more robust than
adding a custom live endpoint.
"""
import re

_LINE_RE = re.compile(r"tierbench: event=(\w+) (.*)")
_KV_RE = re.compile(r"(\w+)=([\-0-9.]+)")
_WORKLOAD_RE = re.compile(r"workload=(\w+)")


def _parse_kv(rest: str) -> dict:
    fields = {k: float(v) for k, v in _KV_RE.findall(rest)}
    # workload=<str> is not numeric, so _KV_RE never captures it -- parsed
    # separately. Only present on mixed-workload runs (see
    # workload_tag_patch.py); absent on single-workload baseline logs, which
    # is fine, every consumer treats a missing workload field as "unknown".
    m = _WORKLOAD_RE.search(rest)
    if m:
        fields["workload"] = m.group(1)
    return fields


def parse_log(log_path: str, start_ts: float = 0.0, end_ts: float = float("inf")) -> list[dict]:
    events = []
    with open(log_path, errors="replace") as f:
        for line in f:
            m = _LINE_RE.search(line)
            if not m:
                continue
            event_type, rest = m.group(1), m.group(2)
            fields = _parse_kv(rest)
            ts = fields.get("ts")
            if ts is None or not (start_ts <= ts <= end_ts):
                continue
            fields["event"] = event_type
            events.append(fields)
    events.sort(key=lambda e: e["ts"])
    return events


def compute_tier_stats(events: list[dict], chunk_bytes_hint: float = 7340032.0) -> dict:
    local_cpu_hits = [e for e in events if e["event"] == "local_cpu_hit"]
    cxl_hits = [e for e in events if e["event"] == "cxl_hit"]
    disk_hits = [e for e in events if e["event"] == "local_disk_hit"]
    cxl_stores = [e for e in events if e["event"] == "cxl_store"]
    disk_writes = [e for e in events if e["event"] == "disk_write"]
    evicts = [e for e in events if e["event"] == "local_cpu_evict"]

    n_dram_hits = len(local_cpu_hits)
    n_cxl_hits = sum(int(e.get("n_keys", 1)) for e in cxl_hits)
    n_disk_hits = sum(int(e.get("n_keys", 1)) for e in disk_hits)
    n_total_hits = n_dram_hits + n_cxl_hits + n_disk_hits

    dram_hit_rate = n_dram_hits / n_total_hits if n_total_hits else 0.0
    cxl_hit_rate = n_cxl_hits / n_total_hits if n_total_hits else 0.0
    disk_hit_rate = n_disk_hits / n_total_hits if n_total_hits else 0.0

    promo_count = len(cxl_hits)
    promo_bytes = sum(e.get("nbytes", 0.0) for e in cxl_hits)
    promo_latency_s = sum(e.get("dur_s", 0.0) for e in cxl_hits)

    disk_read_bytes = sum(e.get("nbytes", 0.0) for e in disk_hits)
    disk_read_latency_s = sum(e.get("dur_s", 0.0) for e in disk_hits)
    disk_write_count = len(disk_writes)
    disk_write_bytes = sum(e.get("nbytes", 0.0) for e in disk_writes)
    disk_write_latency_s = sum(e.get("dur_s", 0.0) for e in disk_writes)
    disk_io_total_mb = (disk_read_bytes + disk_write_bytes) / (1024 * 1024)

    n_fresh_chunks = len(cxl_stores)

    # --- Occupancy-over-time (DRAM), reconstructed chronologically ---
    # local_cpu grows by 1 chunk per fresh store or promotion-insert, and
    # shrinks by n_chunks per eviction event. (Promotions also count as a
    # local_cpu insert since CxlBackend restores promoted chunks straight
    # into local_cpu -- see StorageManager.batched_get.)
    occ = 0
    dram_occupancy_curve = []  # list of (ts, occupancy_chunks)
    timeline = sorted(
        [(e["ts"], "store", 1) for e in cxl_stores]
        + [(e["ts"], "promote", int(e.get("n_keys", 1))) for e in cxl_hits]
        + [(e["ts"], "evict", -int(e.get("n_chunks", 1))) for e in evicts],
        key=lambda t: t[0],
    )
    for ts, _kind, delta in timeline:
        occ += delta
        dram_occupancy_curve.append((ts, occ))

    # CXL occupancy only grows (no eviction implemented there yet).
    cxl_occ = 0
    cxl_occupancy_curve = []
    for e in sorted(cxl_stores, key=lambda e: e["ts"]):
        cxl_occ += 1
        cxl_occupancy_curve.append((e["ts"], cxl_occ))

    # Disk occupancy: grows on write, shrinks on disk's own internal
    # eviction (LocalDiskBackend has its own cache_policy/eviction, unlike
    # CXL -- but we don't currently instrument that removal path, so this
    # curve is monotonic non-decreasing, i.e. an upper bound rather than
    # exact once disk itself starts evicting).
    disk_occ = 0
    disk_occupancy_curve = []
    for e in sorted(disk_writes, key=lambda e: e["ts"]):
        disk_occ += 1
        disk_occupancy_curve.append((e["ts"], disk_occ))

    return {
        "n_dram_hits": n_dram_hits,
        "n_cxl_hits": n_cxl_hits,
        "n_disk_hits": n_disk_hits,
        "n_fresh_chunks_stored": n_fresh_chunks,
        "dram_hit_rate": dram_hit_rate,
        "cxl_hit_rate": cxl_hit_rate,
        "disk_hit_rate": disk_hit_rate,
        "promotion_count": promo_count,
        "promotion_bytes": promo_bytes,
        "promotion_mb": promo_bytes / (1024 * 1024),
        "promotion_cumulative_latency_s": promo_latency_s,
        "disk_write_count": disk_write_count,
        "disk_write_mb": disk_write_bytes / (1024 * 1024),
        "disk_write_cumulative_latency_s": disk_write_latency_s,
        "disk_read_count": n_disk_hits,
        "disk_read_mb": disk_read_bytes / (1024 * 1024),
        "disk_read_cumulative_latency_s": disk_read_latency_s,
        "disk_io_total_mb": disk_io_total_mb,
        "n_local_cpu_evictions_events": len(evicts),
        "dram_occupancy_curve": dram_occupancy_curve,
        "cxl_occupancy_curve": cxl_occupancy_curve,
        "disk_occupancy_curve": disk_occupancy_curve,
        "dram_peak_occupancy_chunks": max((c for _, c in dram_occupancy_curve), default=0),
        "cxl_peak_occupancy_chunks": max((c for _, c in cxl_occupancy_curve), default=0),
        "disk_peak_occupancy_chunks": max((c for _, c in disk_occupancy_curve), default=0),
    }


def compute_per_workload_tier_stats(events: list[dict]) -> dict:
    """Groups events by their `workload` field (see workload_tag_patch.py /
    _parse_kv above; "unknown" if absent) and computes the same DRAM/CXL/disk
    hit-rate breakdown compute_tier_stats() computes globally, per workload
    -- plus an eviction *victim* breakdown reconstructed from
    `local_cpu_evict_key` events (fix_batched_allocate_patch.py), the only
    event type that carries both a real evicted key and a workload tag. This
    is the direct, per-eviction measurement of "policy interference": which
    workload's content a policy actually chose to evict from DRAM, not just
    an aggregate eviction count.

    Returns {workload: {...per-workload metrics...}, "_eviction_share_of_total": {...}}.
    "_eviction_share_of_total" answers "of every chunk evicted from DRAM
    this run, what fraction belonged to each workload" -- e.g. LFU showing
    ~80% Conversation / ~5% RAG here, versus LRU showing a more even split,
    is exactly the interference effect this experiment is designed to reveal.
    """
    by_workload: dict[str, list[dict]] = {}
    for e in events:
        by_workload.setdefault(e.get("workload", "unknown"), []).append(e)

    result: dict = {}
    for workload, wevents in by_workload.items():
        dram_hits = [e for e in wevents if e["event"] == "local_cpu_hit"]
        cxl_hits = [e for e in wevents if e["event"] == "cxl_hit"]
        disk_hits = [e for e in wevents if e["event"] == "local_disk_hit"]
        disk_writes = [e for e in wevents if e["event"] == "disk_write"]
        evict_keys = [e for e in wevents if e["event"] == "local_cpu_evict_key"]

        n_dram = len(dram_hits)
        n_cxl = sum(int(e.get("n_keys", 1)) for e in cxl_hits)
        n_disk = sum(int(e.get("n_keys", 1)) for e in disk_hits)
        n_total = n_dram + n_cxl + n_disk

        # Real O_DIRECT NVMe read duration per hit (dur_s on local_disk_hit,
        # timed around the actual blocking read call -- see
        # metrics_patch.py). Used as this project's measured proxy for
        # "secondary-tier queue stall": we don't have OS/device queue-depth
        # instrumentation, so this reports real, measured time-to-service
        # for a disk read, which is the externally-visible consequence of
        # queueing/contention even though it isn't a literal queue-depth
        # metric -- stated explicitly rather than implied.
        disk_read_latency_s = sum(e.get("dur_s", 0.0) for e in disk_hits)

        result[workload] = {
            "n_dram_hits": n_dram,
            "n_cxl_hits": n_cxl,
            "n_disk_hits": n_disk,
            "dram_hit_rate": n_dram / n_total if n_total else 0.0,
            "cxl_hit_rate": n_cxl / n_total if n_total else 0.0,
            "disk_hit_rate": n_disk / n_total if n_total else 0.0,
            "disk_write_count": len(disk_writes),
            "disk_write_mb": sum(e.get("nbytes", 0.0) for e in disk_writes) / (1024 * 1024),
            "disk_read_count": n_disk,
            "disk_read_mb": sum(e.get("nbytes", 0.0) for e in disk_hits) / (1024 * 1024),
            "disk_read_cumulative_latency_s": disk_read_latency_s,
            "disk_read_mean_latency_ms": (disk_read_latency_s / n_disk * 1000) if n_disk else 0.0,
            "n_dram_evictions_suffered": len(evict_keys),
        }

    total_evictions = sum(
        v["n_dram_evictions_suffered"] for k, v in result.items()
    )
    result["_eviction_share_of_total"] = {
        workload: (v["n_dram_evictions_suffered"] / total_evictions if total_evictions else 0.0)
        for workload, v in result.items()
    }
    return result


if __name__ == "__main__":
    import sys

    path = sys.argv[1]
    events = parse_log(path)
    stats = compute_tier_stats(events)
    for k, v in stats.items():
        if "curve" in k:
            print(f"{k}: {len(v)} points")
        else:
            print(f"{k}: {v}")

    if any("workload" in e for e in events):
        print("\n--- per-workload breakdown ---")
        for workload, wstats in compute_per_workload_tier_stats(events).items():
            print(f"{workload}: {wstats}")
