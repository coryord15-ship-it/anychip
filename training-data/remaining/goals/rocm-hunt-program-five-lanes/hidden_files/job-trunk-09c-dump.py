#!/usr/bin/env python3
"""Lane 4 job09c: dump the structure of the saved long-task outputs so the
scoring parser can be written against the real format: total chars, the
region around '[Start thinking]' / '[End thinking]', and the region
before 'ALL PARTS COMPLETE'."""
import os
os.nice(10)
RES = "/mnt/nvme-stage/auth-work/phase2/results"
for tag in ["trunkmix", "stock-champion"]:
    o = open(f"{RES}/longtask__{tag}.txt").read()
    print(f"=== {tag}: total chars {len(o)}")
    for marker in ["[Start thinking]", "[End thinking]", "ALL PARTS COMPLETE", "Exiting"]:
        print(f"  marker {marker!r}: idx {o.find(marker)} (last {o.rfind(marker)})")
    i = o.rfind("[End thinking]")
    if i >= 0:
        print("  AFTER END THINKING (first 700):", repr(o[i:i+700]))
    j = o.rfind("ALL PARTS COMPLETE")
    print("  BEFORE COMPLETE (last 500):", repr(o[max(0, j-500):j]))
print("JOB09C DONE")
