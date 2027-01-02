#!/usr/bin/env python3
import json, os, time
os.nice(10)
PH="~/joe-link/hunt-diff-phases.json"
d=json.load(open(PH))
d["items"][2]["state"]='done'
d["items"][2]["note"]='rocBLAS 5.2.0->5.8.0 (10.2.0 notes): gfx1201 delegation to hipBLASLt CONFIRMED permanent design (latest design notes: gfx1200/gfx1201 ALL data types default to hipBLASLt; 5.8.0 expands delegation to gfx1170/71, gfx950, gfx942 - no tuned gfx1201 Tensile added). Resolved: ILP64 dot/dotc/axpy/rot wrong-results/OOB at extreme sizes (not his shapes); trsm/trmm/gemmt silent success on internal failure; get_commit_hash buffer overflow.'
d["items"][3]["state"]='running'
d["items"][3]["note"]='Compiler/runtime diff in progress: sudot4 surface + LLVM 22->24.'
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d,open(PH,"w"),indent=1)
for i,it in enumerate(d["items"]): print(i, it["state"], "-", it["name"], flush=True)
print("updated:", d["updated"], flush=True)
print("FLIP DONE", flush=True)
