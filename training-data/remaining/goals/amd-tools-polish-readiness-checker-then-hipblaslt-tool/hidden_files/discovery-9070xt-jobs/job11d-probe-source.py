#!/usr/bin/env python3
"""Print gemm_probe.cpp lines 100-340 (mode dispatch + grid branch).
Read-only; does NOT touch activity.json."""
lines = open("~/discovery-9070xt/gemm_probe.cpp").read().splitlines()
for i in range(99, min(345, len(lines))):
    print(f"{i+1}: {lines[i]}", flush=True)
print("PRINT DONE", flush=True)
