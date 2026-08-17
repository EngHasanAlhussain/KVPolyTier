"""Poisson-arrival streaming load driver.

Drives the vLLM OpenAI-compatible /v1/completions endpoint with stream=True
so we can capture true per-token timing (TTFT, inter-token gaps for
TBT/TPOT) rather than only end-to-end latency. New RequestUnits arrive
according to a Poisson process (exponential inter-arrival times) at a
target rate; chat sessions play out their turns sequentially (with a fixed
think-time between turns) once started, since later turns causally depend
on the real generated text of earlier turns.
"""
import asyncio
import json
import random
import time
from dataclasses import dataclass, field

import httpx

from workloads import RequestUnit


@dataclass
class RequestResult:
    unit_id: str
    workload: str
    turn_index: int
    success: bool
    start_ts: float
    ttft_s: float = 0.0
    e2e_s: float = 0.0
    n_output_tokens: int = 0
    inter_token_gaps_s: list[float] = field(default_factory=list)
    error: str = ""


async def _stream_completion(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> tuple[bool, float, float, int, list[float], str, str]:
    """Returns (success, ttft_s, e2e_s, n_tokens, inter_token_gaps_s, text, error)."""
    t0 = time.time()
    t_first = None
    t_last = t0
    gaps: list[float] = []
    n_tokens = 0
    text_parts: list[str] = []

    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    try:
        async with client.stream("POST", url, json=payload, timeout=120.0) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                choices = chunk.get("choices") or []
                now = time.time()
                if choices:
                    piece = choices[0].get("text", "")
                    if piece:
                        if t_first is None:
                            t_first = now
                        else:
                            gaps.append(now - t_last)
                        t_last = now
                        n_tokens += 1
                        text_parts.append(piece)
                usage = chunk.get("usage")
                if usage and usage.get("completion_tokens"):
                    n_tokens = usage["completion_tokens"]
    except Exception as exc:  # noqa: BLE001
        e2e = time.time() - t0
        return False, 0.0, e2e, n_tokens, gaps, "".join(text_parts), str(exc)

    e2e = time.time() - t0
    ttft = (t_first - t0) if t_first is not None else e2e
    return True, ttft, e2e, n_tokens, gaps, "".join(text_parts), ""


async def _run_chat_session(
    client: httpx.AsyncClient,
    unit: RequestUnit,
    url: str,
    model: str,
    results: list[RequestResult],
) -> None:
    prompt = ""
    for i, turn in enumerate(unit.turns):
        prompt = (
            f"{prompt}\n\nUser: {turn.text}\nAssistant:"
            if prompt
            else f"User: {turn.text}\nAssistant:"
        )
        start_ts = time.time()
        success, ttft, e2e, n_tok, gaps, text, err = await _stream_completion(
            client, url, model, prompt, turn.max_tokens
        )
        results.append(
            RequestResult(
                unit_id=unit.unit_id,
                workload=unit.workload,
                turn_index=i,
                success=success,
                start_ts=start_ts,
                ttft_s=ttft,
                e2e_s=e2e,
                n_output_tokens=n_tok,
                inter_token_gaps_s=gaps,
                error=err,
            )
        )
        if not success:
            return
        prompt = prompt + text
        if i < len(unit.turns) - 1 and unit.think_time_s > 0:
            await asyncio.sleep(unit.think_time_s)


async def _run_single_shot(
    client: httpx.AsyncClient,
    unit: RequestUnit,
    url: str,
    model: str,
    results: list[RequestResult],
) -> None:
    turn = unit.turns[0]
    start_ts = time.time()
    success, ttft, e2e, n_tok, gaps, _text, err = await _stream_completion(
        client, url, model, turn.text, turn.max_tokens
    )
    results.append(
        RequestResult(
            unit_id=unit.unit_id,
            workload=unit.workload,
            turn_index=0,
            success=success,
            start_ts=start_ts,
            ttft_s=ttft,
            e2e_s=e2e,
            n_output_tokens=n_tok,
            inter_token_gaps_s=gaps,
            error=err,
        )
    )


async def run_poisson_trace(
    units: list[RequestUnit],
    lambda_rps: float,
    duration_s: float,
    url: str,
    model: str,
    seed: int = 0,
    max_concurrency: int = 64,
) -> list[RequestResult]:
    """Issues `units` (cycling through the list if it's shorter than the
    trace needs) at Poisson-process arrival times for `duration_s` seconds,
    then waits for all in-flight sessions/requests to finish.
    """
    rng = random.Random(seed)
    results: list[RequestResult] = []
    sem = asyncio.Semaphore(max_concurrency)
    tasks: list[asyncio.Task] = []

    limits = httpx.Limits(max_connections=max_concurrency + 8)
    async with httpx.AsyncClient(limits=limits) as client:

        async def _guarded(unit: RequestUnit):
            async with sem:
                if unit.workload == "chat":
                    await _run_chat_session(client, unit, url, model, results)
                else:
                    await _run_single_shot(client, unit, url, model, results)

        start = time.time()
        i = 0
        while time.time() - start < duration_s:
            unit = units[i % len(units)]
            i += 1
            tasks.append(asyncio.create_task(_guarded(unit)))
            inter_arrival = rng.expovariate(lambda_rps)
            await asyncio.sleep(inter_arrival)

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    return results


async def run_trace_replay(
    units: list[RequestUnit],
    arrival_times_s: list[float],
    url: str,
    model: str,
    max_concurrency: int = 64,
) -> list[RequestResult]:
    """Replays `units` at their *real* relative arrival times (taken
    directly from a production trace, e.g. Mooncake) rather than a
    synthetic Poisson process -- this literally is the real arrival
    process, not an approximation of one. Every unit here is single-shot
    (a trace row is already one complete, fully-formed request; there's no
    session/turn structure to play out) -- see trace_workloads.py.
    """
    assert len(units) == len(arrival_times_s)
    results: list[RequestResult] = []
    sem = asyncio.Semaphore(max_concurrency)
    tasks: list[asyncio.Task] = []

    limits = httpx.Limits(max_connections=max_concurrency + 8)
    async with httpx.AsyncClient(limits=limits) as client:

        async def _guarded(unit: RequestUnit):
            async with sem:
                await _run_single_shot(client, unit, url, model, results)

        start = time.time()
        for unit, arrival_s in zip(units, arrival_times_s, strict=True):
            now_elapsed = time.time() - start
            wait_s = arrival_s - now_elapsed
            if wait_s > 0:
                await asyncio.sleep(wait_s)
            tasks.append(asyncio.create_task(_guarded(unit)))

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    return results


if __name__ == "__main__":
    import sys

    from workloads import build_code_requests

    async def _smoke():
        units = build_code_requests(n_requests=10, seed=0)
        results = await run_poisson_trace(
            units,
            lambda_rps=2.0,
            duration_s=8.0,
            url=sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000/v1/completions",
            model="Qwen/Qwen2.5-1.5B-Instruct",
        )
        ok = [r for r in results if r.success]
        print(f"total={len(results)} success={len(ok)}")
        for r in ok[:3]:
            print(f"  ttft={r.ttft_s:.3f}s e2e={r.e2e_s:.3f}s n_tok={r.n_output_tokens} gaps_n={len(r.inter_token_gaps_s)}")

    asyncio.run(_smoke())
