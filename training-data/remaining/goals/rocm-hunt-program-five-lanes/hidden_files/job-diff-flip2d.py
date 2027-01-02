#!/usr/bin/env python3
import json, os, time
os.nice(10)
PH="~/joe-link/hunt-diff-phases.json"
d=json.load(open(PH))
d["items"][1]["state"]='done'
d["items"][1]["note"]='hipBLASLt 1.2.2->1.5.0: ~35 resolved issues in official 10.2.0 changelog. GSU entry #1: Zinc documents bug + fix empirically (12/400 bad on 7.2.4, 0/400 on 1.5.0); AMD changelog does NOT name that exact bug - closest official items: new HIPBLASLT_CHECK_SYNCHRONIZER for GSU MultipleBufferSingleKernel dirty flags + stale Stream-K flag binding fix that could send a later GSU reduction into the smaller Stream-K region. gfx1201-specific: fp32 NN large-lda StaggerU overflow (fault/silent wrong).'
d["items"][2]["state"]='running'
d["items"][2]["note"]='rocBLAS + hipBLAS diff in progress.'
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d,open(PH,"w"),indent=1)
for i,it in enumerate(d["items"]): print(i, it["state"], "-", it["name"], flush=True)
print("updated:", d["updated"], flush=True)
print("FLIP DONE", flush=True)
