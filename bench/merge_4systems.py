import csv
import json

from rerun_rq3_experiment import CSV_FIELDS, _csv_rows_for_system

systems = ["global-LRU", "global-FIFO", "global-LFU", "partitioned"]

all_results = [json.load(open(f"results/rq3_rerun/result_{s}.json")) for s in systems]
json.dump(all_results, open("results/rq3_rerun/all_systems_summary.json", "w"), indent=2)

csv_rows = []
for s, run_result in zip(systems, all_results):
    csv_rows.extend(_csv_rows_for_system(s, run_result))

with open("results/rq3_rerun/all_systems_summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(csv_rows)

print("merged", systems)
