import json
import subprocess

SCALES = [10_000, 100_000, 1_000_000]
POLICIES = ["LRU", "LFU", "FIFO", "MRU", "ARC", "PGDSF", "S3FIFO", "PolyTier"]

rows = []
for n in SCALES:
    for policy in POLICIES:
        out = subprocess.run(
            ["python3", "/home/hasan/tiering/bench/run_one_rq5.py", policy, str(n)],
            cwd="/home/hasan/tiering/bench",
            capture_output=True, text=True, timeout=600,
        )
        marker_lines = [ln for ln in out.stdout.splitlines() if ln.startswith("RQ5_ROW_JSON:")]
        if out.returncode != 0 or not marker_lines:
            print(f"FAILED {policy} n={n} rc={out.returncode}\nSTDOUT_TAIL:\n{out.stdout[-1500:]}\nSTDERR_TAIL:\n{out.stderr[-1500:]}")
            continue
        row = json.loads(marker_lines[-1][len("RQ5_ROW_JSON:"):])
        rows.append(row)
        print(f"{policy:<10} n={n:>8} lookup_p50={row['lookup']['wall_us_p50']:.3f} "
              f"lookup_p99={row['lookup']['wall_us_p99']:.3f} "
              f"evict_p50={row['evict']['wall_us_p50']:.3f} "
              f"evict_p99={row['evict']['wall_us_p99']:.3f} "
              f"mem_MB={row['memory_bytes']/1e6:.3f}")

json.dump(rows, open("/home/hasan/tiering/bench/results/rq5_microbenchmark_isolated.json", "w"), indent=2)
print(f"\nwrote {len(rows)} rows to rq5_microbenchmark_isolated.json")
