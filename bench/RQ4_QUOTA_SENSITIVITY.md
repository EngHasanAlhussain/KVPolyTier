# RQ4 — Sensitivity to Quota Splitting: Hand-Tuned vs. Equal Split

Record of the RQ4 comparison run for thesis Section 8.4. Both runs use the identical seed (`--seed 0`) and calibrated schedule as the published RQ3 results (`rag_rps=0.5, toolagent_rps=0.5, aggressor_base_rps=0.25, phase-duration-s=180, warmup-s=30, multipliers 1,2,4,8, dram-gb=2.0, cxl-gb=6.0`), so the only variable between them is the quota split — same arrival schedule, same content, same hardware, same server config.

## Configurations compared

| Config | `TIERBENCH_QUOTA_OVERRIDE` | Source run |
|---|---|---|
| Hand-tuned | `{"conversation": 0.2, "rag": 0.4, "toolagent": 0.4}` | `results/rq3_queuetime/result_partitioned.json` (queue-time diagnostic run — same config as the originally published PolyTier RQ3 results) |
| Equal split | `{"conversation": 0.334, "rag": 0.333, "toolagent": 0.333}` | `results/rq4_equal_split/result_partitioned.json` (new run, launched specifically for RQ4) |

Command used for the new equal-split run:
```bash
python3 rerun_rq3_experiment.py \
  --systems partitioned \
  --phase-duration-s 180 --warmup-s 30 --multipliers 1,2,4,8 \
  --rag-rps 0.5 --toolagent-rps 0.5 --aggressor-base-rps 0.25 \
  --dram-gb 2.0 --cxl-gb 6.0 --max-concurrency 64 --seed 0 \
  --quota-override '{"conversation":0.334,"rag":0.333,"toolagent":0.333}' \
  --outdir results/rq4_equal_split
```
0% dropped requests, no crashes, 1,378/1,378 succeeded in both runs.

## Results

### DRAM residency (%)

| Phase | RAG (equal) | RAG (hand-tuned) | ToolAgent (equal) | ToolAgent (hand-tuned) | Conversation (equal) | Conversation (hand-tuned) |
|---|---:|---:|---:|---:|---:|---:|
| 1x | 95.1 | 100.0 | 86.5 | 89.3 | 100.0 | 100.0 |
| 2x | 79.1 | 87.7 | 97.6 | 98.6 | 91.2 | 60.5 |
| 4x | 73.4 | 78.3 | 90.1 | 90.6 | 74.8 | 52.9 |
| 8x | 71.6 | 74.9 | 95.0 | 94.8 | 47.2 | 41.8 |

### TTFT P99 (s)

| Phase | RAG (equal) | RAG (hand-tuned) | ToolAgent (equal) | ToolAgent (hand-tuned) |
|---|---:|---:|---:|---:|
| 1x | 1.79 | 2.00 | 2.67 | 2.94 |
| 2x | 1.59 | 2.05 | 1.89 | 2.28 |
| 4x | 20.43 | 26.58 | 17.74 | 24.56 |
| 8x | 37.63 | 39.14 | 38.77 | 40.98 |

### Queue wait / prefill+KV-fetch time (ms) — combined across all workloads

Instrumentation limit: `queue_time_patch.py` logs at the vLLM engine level and is not workload-tagged (unlike the DRAM-hit telemetry), so this breakdown cannot currently be split per workload — only per phase, across the whole request mix.

| Phase | Queue wait P50 (equal) | Queue wait P50 (hand-tuned) | Prefill+fetch P50 (equal) | Prefill+fetch P50 (hand-tuned) |
|---|---:|---:|---:|---:|
| 1x | 0.0 | 0.0 | 237.9 | 262.7 |
| 2x | 0.0 | 0.0 | 248.1 | 280.2 |
| 4x | 9628.8 | 13570.0 | 393.6 | 455.3 |
| 8x | 24585.0 | 29210.6 | 496.5 | 495.3 |

## Findings (honest, not adjusted to the originally-hypothesized narrative)

1. **RAG DRAM residency: hand-tuning gives a real, consistent, but modest edge.** Higher at every single phase under hand-tuned (73–100% vs. 72–95%), by roughly 3–9 percentage points. This is the most defensible result in this comparison — consistent direction across all 4 phases.

2. **ToolAgent DRAM residency: no consistent benefit from hand-tuning.** Within 1–3 percentage points at every phase, no consistent direction (equal split is actually very slightly ahead at 2x and 8x). The extra quota share isn't showing up as a residency win for ToolAgent the way it does for RAG.

3. **Conversation IS measurably degraded under hand-tuning — this contradicts the original "without causing conversation degradation" framing.** Lower residency under hand-tuned at every phase, sometimes drastically (60.5% vs. 91.2% at 2x; 52.9% vs. 74.8% at 4x). This is the direct, expected mechanical consequence of a 20% vs. 33% quota share — a real trade-off, not a free win on both sides.

4. **TTFT does not show a hand-tuned advantage at this load level — if anything it trends the other way.** RAG and ToolAgent TTFT are both consistently *higher* under hand-tuned at every phase in this run (e.g. RAG 26.58s vs. 20.43s at 4x). Consistent with the RQ3 queue-time finding that 93–98% of TTFT at 4x/8x is queue-wait, not prefill time — a few percentage points of DRAM-residency advantage isn't large enough to move end-to-end latency once the shared compute queue dominates.

5. **Caveat**: single run per configuration, no repeated trials — smaller gaps (e.g., the 3pp RAG-residency difference at 8x) could partly reflect run-to-run noise rather than a true effect. The RAG-residency direction being consistent across all 4 phases is the strongest signal here; the TTFT comparison, given how close some values are, should be presented more cautiously.

## Revised takeaway for the thesis

Hand-tuned quota allocation trades Conversation's DRAM residency for a modest, consistent RAG residency improvement — it is a real trade-off, not a strictly dominant configuration. ToolAgent shows no clear benefit from the extra quota share. At the aggressor loads tested (4x/8x), the residency advantage is too small to overcome compute-queue saturation and translate into a measurable TTFT win. The case for hand-tuning over equal split rests on the DRAM-residency result specifically (and would need to be tested under a compute-headroom regime, e.g. the 1x/2x phases here or a recalibrated lower-saturation setup, to see whether it produces a TTFT benefit when queueing isn't the dominant cost).
