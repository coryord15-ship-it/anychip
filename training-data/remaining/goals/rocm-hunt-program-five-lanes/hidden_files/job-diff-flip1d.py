#!/usr/bin/env python3
import json, os, time
os.nice(10)
PH="~/joe-link/hunt-diff-phases.json"
d=json.load(open(PH))
d["items"][0]["state"]='done'
d["items"][0]["note"]='Pinned: his ROCm 7.2.4 (hipBLASLt 1.2.2, rocBLAS 5.2.0, hipBLAS 3.2.0, clang 22.0.0git) vs ROCm 10.2.0 (hipBLASLt 1.5.0, rocBLAS 5.8.0, hipBLAS 3.8.0, LLVM 24.0.0, HIP 7.17.0). Sources: ROCm 7.2.4 + 10.2.0 official release notes (component tables + per-library changelogs embedded), rocBLAS design notes, ROCm compatibility matrix, Zinc posts, LLVM D158468, ROCm handbook dot-builtin docs.'
d["items"][1]["state"]='running'
d["items"][1]["note"]='hipBLASLt diff in progress: mining 1.5.0 resolved-issues list in the 10.2.0 notes; verifying GSU entry against Zinc + AMD sources.'
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d,open(PH,"w"),indent=1)
for i,it in enumerate(d["items"]): print(i, it["state"], "-", it["name"], flush=True)
print("updated:", d["updated"], flush=True)
print("FLIP DONE", flush=True)
