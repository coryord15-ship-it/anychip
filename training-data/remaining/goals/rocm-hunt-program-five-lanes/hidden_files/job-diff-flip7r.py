#!/usr/bin/env python3
import json, os, time
os.nice(10)
PH="~/joe-link/hunt-diff-phases.json"
d=json.load(open(PH))
d["items"][6]["state"]="done"
d["items"][6]["note"]="Probe 2: (a) StaggerU large-lda fp32 NN on gfx1201 NOT REPRODUCED - lda swept 64..2^25 at K=16 and K=64 (element offsets past 2^31), all 4,096 entries exact at every point; caveat: default pick for this small shape may not be a StaggerU kernel, threshold/shape not published. (b) sudot4: the handbook's exact 6-arg signature COMPILES AND RUNS CORRECTLY on his 7.2.4 clang/gfx1201 (all 4 sign combos graded OK; src0 sign discriminated 227 vs 3299, src1 bytes were all <128 so its sign select was not discriminated). Lane 1's gap was a signature-form miss, not a missing upstream fix."
d["items"][7]["state"]="running"
d["items"][7]["note"]="Writing record-lane5-upstream-diff.md - the standalone live-bug map."
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d,open(PH,"w"),indent=1)
print("FLIP DONE", flush=True)
