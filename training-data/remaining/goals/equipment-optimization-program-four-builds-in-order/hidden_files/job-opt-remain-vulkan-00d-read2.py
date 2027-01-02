lines=open("~/vulkan-compare/probe.txt").read().splitlines()
for i,l in enumerate(lines):
    if i>=70: print(f"{i}: {l[:700]}")
import time; print("HOLD",flush=True); time.sleep(10)
