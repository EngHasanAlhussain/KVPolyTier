import re

LINE_RE = re.compile(r"event=local_disk_hit ts=([\-0-9.]+) n_keys=(\d+) nbytes=(\d+) dur_s=([\-0-9.]+)")

runs = [
    ("matrix_v6", "LRU"), ("matrix_v6", "FIFO"), ("matrix_v6", "LFU"),
    ("matrix_v7_pgdsf", "PGDSF"), ("matrix_v7_arc", "ARC"),
]
workloads = ["conversation", "toolagent", "rag"]

header = "%-13s %-6s %9s %8s %6s %6s" % ("workload", "policy", "n_batches", "max_s", ">100s", ">250s")
print(header)
for wl in workloads:
    for outdir, policy in runs:
        path = f"results/{outdir}/server_{wl}_{policy}.log"
        durs = []
        try:
            with open(path, errors="replace") as f:
                for line in f:
                    m = LINE_RE.search(line)
                    if not m:
                        continue
                    durs.append(float(m.group(4)))
        except FileNotFoundError:
            continue
        if not durs:
            continue
        n_over_100 = sum(1 for d in durs if d > 100)
        n_over_250 = sum(1 for d in durs if d > 250)
        print("%-13s %-6s %9d %8.2f %6d %6d" % (wl, policy, len(durs), max(durs), n_over_100, n_over_250))
