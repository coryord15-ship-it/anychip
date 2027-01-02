import sys
data=open("~/vulkan-compare/probe.txt").read()
a=int(sys.argv[1]) if len(sys.argv)>1 else 0
# job scripts get no argv in this agent; use fixed slice via env-free approach: print lines 0..60
lines=data.splitlines()
for i,l in enumerate(lines[:70]): print(f"{i}: {l[:800]}")
print("TOTAL_LINES", len(lines))
import time; print("HOLD",flush=True); time.sleep(10)
