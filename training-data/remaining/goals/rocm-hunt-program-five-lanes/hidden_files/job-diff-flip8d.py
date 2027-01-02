#!/usr/bin/env python3
import json, os, time
os.nice(10)
PH="~/joe-link/hunt-diff-phases.json"
d=json.load(open(PH))
d["items"][7]["state"]="done"
d["items"][7]["note"]="Lane 5 CLOSED. Record: record-lane5-upstream-diff.md (standalone live-bug map, 8 entries). Headlines: GSU corruption SEV-1 live on gfx1201, guard TENSILE_AUTO_GSU_ALGO=1 stays (probe: not reproduced in 1,600 calls at 3 guessed shapes); StaggerU large-lda not reproduced at lda<=2^25; sudot4 RESOLVED - handbook 6-arg signature works on his clang today; rocBLAS gfx1201 delegation = permanent upstream design; gfx1010 NOT fixed upstream (absent from 10.2.0 support table). Nothing installed or upgraded."
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d,open(PH,"w"),indent=1)
for i,it in enumerate(d["items"]): print(i, it["state"], "-", it["name"], flush=True)
print("updated:", d["updated"], flush=True)
print("FLIP DONE", flush=True)
