#!/usr/bin/env python3
import json, os
os.nice(10)
d = json.load(open("/mnt/nvme-stage/auth-work/phase2/results/"
                   "AUTO__blk_int8el_b16.json"))
for k, v in d["runs"].items():
    if k != "bench_fitted": continue
    print(f"== {k} rc={v['rc']}")
    print(v["tail"][-900:])
print("=== done ===")
