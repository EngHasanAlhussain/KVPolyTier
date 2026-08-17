"""Parses "reqlatency:" log lines (queue_time_patch.py) into a per-phase
queue-wait vs prefill+KV-fetch breakdown, using the same phase-windowing
approach as phase_metrics.py (absolute wall-clock ts, bucketed by each
phase's [experiment_start_ts + start_s, experiment_start_ts + end_s)).
"""
import re
import sys

from metrics import _latency_stats

_LINE_RE = re.compile(
    r"reqlatency: ts=([\-0-9.]+) request_id=(\S+) queued_time_s=([\-0-9.]+) "
    r"prefill_time_s=([\-0-9.]+) e2e_latency_s=([\-0-9.]+) "
    r"num_prompt_tokens=(\d+) num_cached_tokens=(\d+)"
)


def parse_reqlatency_log(log_path: str, start_ts: float = 0.0, end_ts: float = float("inf")) -> list[dict]:
    rows = []
    with open(log_path, errors="replace") as f:
        for line in f:
            m = _LINE_RE.search(line)
            if not m:
                continue
            ts = float(m.group(1))
            if not (start_ts <= ts <= end_ts):
                continue
            rows.append({
                "ts": ts,
                "request_id": m.group(2),
                "queued_time_s": float(m.group(3)),
                "prefill_time_s": float(m.group(4)),
                "e2e_latency_s": float(m.group(5)),
                "num_prompt_tokens": int(m.group(6)),
                "num_cached_tokens": int(m.group(7)),
            })
    rows.sort(key=lambda r: r["ts"])
    return rows


def compute_phase_breakdown(log_path: str, experiment_start_ts: float, phases: list[dict]) -> list[dict]:
    out = []
    for ph in phases:
        abs_start = experiment_start_ts + ph["start_s"]
        abs_end = experiment_start_ts + ph["end_s"]
        rows = parse_reqlatency_log(log_path, start_ts=abs_start, end_ts=abs_end)
        queued = [r["queued_time_s"] for r in rows]
        prefill = [r["prefill_time_s"] for r in rows]
        ttft_approx = [q + p for q, p in zip(queued, prefill)]
        queued_stats = _latency_stats(queued)
        prefill_stats = _latency_stats(prefill)
        ttft_stats = _latency_stats(ttft_approx)
        out.append({
            "index": ph["index"],
            "multiplier": ph["multiplier"],
            "n": len(rows),
            "queued_time_s": queued_stats,
            "prefill_time_s": prefill_stats,
            "ttft_approx_s": ttft_stats,
            "queue_share_of_ttft_p50": (queued_stats["p50"] / ttft_stats["p50"]) if ttft_stats["p50"] else 0.0,
            "queue_share_of_ttft_p99": (queued_stats["p99"] / ttft_stats["p99"]) if ttft_stats["p99"] else 0.0,
        })
    return out


if __name__ == "__main__":
    path = sys.argv[1]
    rows = parse_reqlatency_log(path)
    queued = [r["queued_time_s"] for r in rows]
    prefill = [r["prefill_time_s"] for r in rows]
    print(f"n={len(rows)}")
    print("queued_time_s:", _latency_stats(queued))
    print("prefill_time_s:", _latency_stats(prefill))
