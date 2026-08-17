"""Logs vLLM's own internal per-request latency breakdown -- queue wait
time (request arrival -> scheduled onto the GPU) and prefill+KV-fetch time
(scheduled -> first output token) -- so TTFT can be decomposed from real
measured engine timestamps instead of inferred indirectly from backlog
signals like finish_ratio.

vLLM v1's engine already tracks exactly these timestamps per request
(RequestStateStats.queued_ts/scheduled_ts/first_token_ts, see
vllm/v1/metrics/stats.py) and computes queued_time/prefill_time from them
in IterationStats.update_from_finished_request() -- this patch only wraps
that method to also log the result as a parseable line; it changes no
scheduling, timing, or computation behavior (verified against the exact
source before writing this, same as every other patch in this project).

Log format (space-separated key=value, one line per finished request):
  reqlatency: ts=<float> request_id=<str> queued_time_s=<float>
    prefill_time_s=<float> e2e_latency_s=<float> num_prompt_tokens=<int>
    num_cached_tokens=<int>

`queued_time_s` = pure queue wait (arrival to scheduled).
`prefill_time_s` = time from being scheduled to the first output token,
i.e. prefill compute + any KV-cache fetch/retrieval that happens
synchronously on that path (LMCache's blocking retrieve, if any tier
other than an already-resident DRAM hit is involved).
queued_time_s + prefill_time_s should be very close to the client-observed
TTFT (the only extra is network/HTTP framing overhead, negligible on
localhost).
"""
import os
import time

from vllm.v1.metrics.stats import IterationStats

# Writes directly to a file rather than through vllm's own logger: this
# patched method runs inside AsyncLLM's output-processing path, and empirically
# (checked directly -- a debug file write from inside this same method fired
# for every one of a test batch's requests, while a logger.info() call from
# the same spot never appeared in the redirected server log) vllm's logger
# handlers are not yet attached to this code path's logging call at the point
# these events fire, so INFO-level log calls here are silently dropped.
# A direct file write sidesteps that entirely.
_OUT_PATH = os.environ.get("TIERBENCH_REQLATENCY_LOG", "/tmp/reqlatency.log")

_orig_update_from_finished_request = IterationStats.update_from_finished_request


def _patched_update_from_finished_request(
    self, finish_reason, request_id, num_prompt_tokens, max_tokens_param, req_stats, num_cached_tokens=0,
):
    queued_time = req_stats.scheduled_ts - req_stats.queued_ts
    prefill_time = req_stats.first_token_ts - req_stats.scheduled_ts
    e2e_latency = time.time() - req_stats.arrival_time
    line = (
        f"reqlatency: ts={time.time():f} request_id={request_id} queued_time_s={queued_time:f} "
        f"prefill_time_s={prefill_time:f} e2e_latency_s={e2e_latency:f} "
        f"num_prompt_tokens={num_prompt_tokens:d} num_cached_tokens={num_cached_tokens:d}"
    )
    try:
        with open(_OUT_PATH, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass
    return _orig_update_from_finished_request(
        self,
        finish_reason=finish_reason,
        request_id=request_id,
        num_prompt_tokens=num_prompt_tokens,
        max_tokens_param=max_tokens_param,
        req_stats=req_stats,
        num_cached_tokens=num_cached_tokens,
    )


IterationStats.update_from_finished_request = _patched_update_from_finished_request
