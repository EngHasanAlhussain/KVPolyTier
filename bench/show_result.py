import json
import sys

path = sys.argv[1]
d = json.load(open(path))
print(json.dumps(d["latency"], indent=2))
print()
print(json.dumps(d["tiering"], indent=2))
