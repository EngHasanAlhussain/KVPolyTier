"""Phase-windowed metrics for the RQ3 aggressor experiment: buckets both
per-request latency (RequestResult) and per-chunk tiering events (the
"tierbench:" server log) by which load-phase they fall into, in addition
to the existing per-workload breakdown -- so TTFT/hit-rate/eviction/
disk-latency can each be read as a function of aggressor load intensity
(the phase multiplier), not just averaged over the whole run.

Both RequestResult.start_ts (load_driver.py) and the tierbench: log's `ts`
field (metrics_patch.py / cxl_backend.py) are absolute wall-clock
time.time() values. Phases (see aggressor_workloads.build_aggressor_experiment)
are relative offsets from the experiment's own start. `experiment_start_ts`
-- captured by the orchestrator immediately before calling
load_driver.run_trace_replay() -- is what converts between the two.
"""
from metrics import _aggregate_one_group
from tier_stats import compute_per_workload_tier_stats, parse_log


def compute_phase_metrics(
    results: list,
    server_log_path: str,
    experiment_start_ts: float,
    phases: list[dict],
    warmup_s: float = 0.0,
) -> list[dict]:
    """Returns one dict per phase:
    {"index", "multiplier", "aggressor_rps", "start_s", "end_s", "warmup_s",
     "n_requests_in_phase", "latency_by_workload": {...}, "tiering_by_workload": {...}}
    latency_by_workload / tiering_by_workload have the same shape as
    metrics.aggregate()'s "by_workload" / tier_stats.compute_per_workload_tier_stats()'s
    return value, respectively -- just computed over this phase's window only.

    `warmup_s`: excludes the first `warmup_s` seconds of *each phase's own
    window* from the metrics window (traffic still arrives at the target
    rate throughout the whole phase -- only the metrics window shrinks),
    so cache state has time to reach steady-state at that phase's rate
    before anything gets counted. Backward compatible: defaults to 0.0
    (identical behavior to before this parameter existed) for the
    already-completed RQ3 aggressor-experiment results, which must stay
    reproducible from unchanged code.

    Each per-workload stats dict also gets a `finish_ratio` key: (this
    workload's last completion timestamp within the phase, relative to
    the phase's own nominal end) expressed as a multiple of the phase's
    measured duration, offset so 1.0 means "finished right on time" and
    values noticeably above 1.0 mean a backlog was still draining past
    the phase boundary -- the same queue-health signal capacity_probe.py
    uses to find the throughput knee, now available per phase/workload in
    the real experiment too.
    """
    out = []
    for ph in phases:
        raw_start = experiment_start_ts + ph["start_s"]
        abs_start = raw_start + warmup_s
        abs_end = experiment_start_ts + ph["end_s"]
        phase_dur = ph["end_s"] - ph["start_s"] - warmup_s

        phase_results = [r for r in results if abs_start <= r.start_ts < abs_end]
        latency_by_workload = {}
        for w in sorted({r.workload for r in phase_results}):
            group = [r for r in phase_results if r.workload == w]
            stats = _aggregate_one_group(group, phase_dur)
            if group and phase_dur > 0:
                last_finish = max(r.start_ts + r.e2e_s for r in group)
                stats["finish_ratio"] = (last_finish - abs_end) / phase_dur + 1.0
            else:
                stats["finish_ratio"] = 0.0
            latency_by_workload[w] = stats

        events = parse_log(server_log_path, start_ts=abs_start, end_ts=abs_end)
        tiering_by_workload = compute_per_workload_tier_stats(events)

        out.append({
            "index": ph["index"],
            "multiplier": ph["multiplier"],
            "aggressor_rps": ph["aggressor_rps"],
            "start_s": ph["start_s"],
            "end_s": ph["end_s"],
            "warmup_s": warmup_s,
            "n_requests_in_phase": len(phase_results),
            "latency_by_workload": latency_by_workload,
            "tiering_by_workload": tiering_by_workload,
        })
    return out
