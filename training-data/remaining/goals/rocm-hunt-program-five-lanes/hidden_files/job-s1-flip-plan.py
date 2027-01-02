#!/usr/bin/env python3
"""Hunt rollup flip: Lane 3 (plan item index 1) -> done with verdict note;
Lane 1 FUZZ (index 2) -> running."""
import json, os, time
os.nice(10)
P = "~/joe-link/hunt-plan-phases.json"
d = json.load(open(P))
d["items"][1]["state"] = "done"
d["items"][1]["note"] = ("VERDICT: picks HEALTHY at all 4 shapes - no challenger beat the default beyond "
                         "noise in interleaved A/B. Structural finding: rocBLAS ships fallback-only Tensile "
                         "for gfx1201 and delegates GEMM to hipBLASLt on this card, so the survey's audit "
                         "already covered the live picks. Nothing to install. Record: record-lane3-rocblas-picks.md.")
d["items"][2]["state"] = "running"
d["items"][2]["note"] = "Lane 1 coordinator launched Dec 14, 2026, ~2:12 AM EST."
d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d, open(P, "w"), indent=1)
print("plan flips written:", [(i["name"][:38], i["state"]) for i in d["items"][1:3]], flush=True)
print("FLIP DONE")
