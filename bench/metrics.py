"""Aggregates RequestResult lists (from load_driver) into the latency and
throughput metrics required for the benchmark matrix.
"""
import statistics

from load_driver import RequestResult


def _pctile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    k = (len(values) - 1) * p
    f = int(k)
    c = min(f + 1, len(values) - 1)
    if f == c:
        return values[f]
    return values[f] + (values[c] - values[f]) * (k - f)


def _latency_stats(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0}
    return {
        "mean": statistics.fmean(values),
        "p50": _pctile(values, 0.50),
        "p90": _pctile(values, 0.90),
        "p99": _pctile(values, 0.99),
    }


def _aggregate_one_group(results: list[RequestResult], wall_clock_s: float) -> dict:
    ok = [r for r in results if r.success]
    failed = [r for r in results if not r.success]

    ttfts = [r.ttft_s for r in ok]
    e2es = [r.e2e_s for r in ok]
    all_gaps = [g for r in ok for g in r.inter_token_gaps_s]
    total_tokens = sum(r.n_output_tokens for r in ok)

    return {
        "n_requests": len(results),
        "n_success": len(ok),
        "n_failed": len(failed),
        "ttft_s": _latency_stats(ttfts),
        "tbt_s": _latency_stats(all_gaps),
        "e2e_s": _latency_stats(e2es),
        "request_throughput_rps": len(ok) / wall_clock_s if wall_clock_s > 0 else 0.0,
        "token_throughput_tps": total_tokens / wall_clock_s if wall_clock_s > 0 else 0.0,
        "total_output_tokens": total_tokens,
        "errors": [r.error for r in failed][:10],
    }


def aggregate(results: list[RequestResult], wall_clock_s: float) -> dict:
    """Global aggregate, plus a `by_workload` breakdown (grouped by each
    RequestResult's own .workload field, populated by the load driver for
    every request regardless of run type) -- for a single-workload run this
    is just one key repeating the global numbers; for a mixed-workload run
    it's the per-workload P50/P99 TTFT/TBT/throughput split the experiment
    needs (see run_matrix_benchmark.py's "mixed" workload handling).
    Per-group request_throughput_rps/token_throughput_tps are computed
    against the *same* overall wall_clock_s as the global figures (the
    whole cell's real duration), not each group's own span, so per-workload
    throughput numbers are directly comparable to one another and to the
    global figure.
    """
    global_stats = _aggregate_one_group(results, wall_clock_s)
    global_stats["wall_clock_s"] = wall_clock_s

    by_workload: dict[str, dict] = {}
    workloads = sorted({r.workload for r in results})
    for w in workloads:
        group = [r for r in results if r.workload == w]
        by_workload[w] = _aggregate_one_group(group, wall_clock_s)
    global_stats["by_workload"] = by_workload
    return global_stats


if __name__ == "__main__":
    fake = [
        RequestResult(
            unit_id="x", workload="code", turn_index=0, success=True,
            start_ts=0.0, ttft_s=0.05, e2e_s=1.2, n_output_tokens=100,
            inter_token_gaps_s=[0.01] * 99,
        )
        for _ in range(5)
    ]
    print(aggregate(fake, wall_clock_s=10.0))
