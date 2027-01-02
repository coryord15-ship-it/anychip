#!/usr/bin/env python3
"""Lane 3 closeout: flip step 7 note (batch-approval wording) + step 8 done."""
import json, time
PH = "~/joe-link/hunt-picks-phases.json"
d = json.load(open(PH))
d["items"][6]["state"] = "done"
d["items"][6]["note"] = ("NOTHING TO INSTALL - no A/B winners at any shape, so no override package exists "
  "and nothing awaits approval (Cory's Dec 14 batch-approvals rule noted; lane logged 'nothing waiting' in hunt-state.md). "
  "Mechanism evidence (job hunt-picks-13): ROCBLAS_TENSILE_LIBPATH=<empty> changes nothing (same kernel, 97.9 TF); "
  "HIPBLASLT_TENSILE_LIBPATH=<empty> changes the pick to a generic fallback kernel, 97.9 -> 9.47 TF - the delegated "
  "hipBLASLt table is the steering surface for rocBLAS callers, via the survey's ~/hipblaslt-override route.")
d["items"][7]["state"] = "done"
d["items"][7]["note"] = ("DONE: record-lane3-rocblas-picks.md stands alone. VERDICT: picks HEALTHY at all 4 shapes "
  "(no challenger beats default beyond noise in interleaved A/B) + structural finding: rocBLAS ships fallback-only "
  "Tensile for gfx1201 and delegates GEMM to hipBLASLt on this card.")
d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d, open(PH, "w"), indent=1)
print("closeout flips done:", [(i["name"][:30], i["state"]) for i in d["items"]])
