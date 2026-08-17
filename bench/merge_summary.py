import json

d = [json.load(open(f"results/rq3_aggressor/result_{s}.json")) for s in ("global-LRU", "global-FIFO", "partitioned")]
json.dump(d, open("results/rq3_aggressor/all_systems_summary.json", "w"), indent=2)
print("merged", [x["system"] for x in d])
