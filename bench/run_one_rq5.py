import argparse
import json
import sys

sys.path.insert(0, "/home/hasan/tiering/bench")
import micro_benchmark_rq5 as m  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("policy")
ap.add_argument("n", type=int)
args = ap.parse_args()

if args.policy == "PolyTier":
    r = m.bench_polytier(args.n)
else:
    r = m.bench_global(args.policy, args.n)

print("RQ5_ROW_JSON:" + json.dumps(r))
