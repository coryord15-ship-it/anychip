#!/usr/bin/env python3
import json, os, time
os.nice(10)
PH="~/joe-link/hunt-diff-phases.json"
d=json.load(open(PH))
d["items"][5]["state"]="done"
d["items"][5]["note"]="Probe 1 (GSU): NOT REPRODUCED in 1,600 unguarded target calls across 3 short-prompt F16->F32 shapes (400 guarded control also clean; worst rel err 5.9e-06 vs FP64). Caveats: shapes are informed guesses at Zinc's shared-expert shape and the default pick's GSU-solution identity was not logged, so a path-miss cannot be excluded. First runs were a harness bug (numpy tofile always writes C order; diag jobs 01e-01m isolated it; caller proven correct by sampled-entry check) - final numbers are from the fixed harness."
d["items"][6]["state"]="running"
d["items"][6]["note"]="Probe 2 running: (a) gfx1201 fp32 NN large-leading-dimension StaggerU overflow (sourced by name in hipBLASLt 1.5.0 changelog); (b) sudot4 documented 6-arg signature from the current ROCm handbook, verbatim, on his clang 22."
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d,open(PH,"w"),indent=1)
print("FLIP DONE", flush=True)
