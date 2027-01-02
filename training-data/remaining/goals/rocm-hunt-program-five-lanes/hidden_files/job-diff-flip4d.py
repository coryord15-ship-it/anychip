#!/usr/bin/env python3
import json, os, time
os.nice(10)
PH="~/joe-link/hunt-diff-phases.json"
d=json.load(open(PH))
d["items"][3]["state"]='done'
d["items"][3]["note"]='Compiler diff: NO newer-LLVM fix found for sudot4 surface (UNVERIFIED as fixed). D158468 (2023) = sudot4 is the gfx11+ signed route via NEG bits. NEW: current ROCm handbook documents exact 6-arg signature __builtin_amdgcn_sudot4(bool,int,bool,int,int,bool), RDNA4=Yes - the documented form Lane 1 may not have hit; Probe 2 tests it verbatim on his clang 22. LLVM 24 in 10.2.0; no sourced dot/SDWA/conversion correctness fix touching his cards.'
d["items"][4]["state"]='running'
d["items"][4]["note"]='Triage in progress: mapping every sourced fix to gfx1010/gfx1201/gfx1036, severity ranking.'
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d,open(PH,"w"),indent=1)
for i,it in enumerate(d["items"]): print(i, it["state"], "-", it["name"], flush=True)
print("updated:", d["updated"], flush=True)
print("FLIP DONE", flush=True)
