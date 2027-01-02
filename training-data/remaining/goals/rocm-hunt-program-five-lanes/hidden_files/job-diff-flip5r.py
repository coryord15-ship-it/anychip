#!/usr/bin/env python3
import json, os, time
os.nice(10)
PH="~/joe-link/hunt-diff-phases.json"
d=json.load(open(PH))
d["items"][4]["state"]="done"
d["items"][4]["note"]="Triage ranked: (1) GSU MultipleBuffer silent corruption gfx1201 - SEV1, his Qwen4 prefill path, guard TENSILE_AUTO_GSU_ALGO=1 standing; (2) gfx1201 fp32 NN large-lda StaggerU overflow - SEV1/2, sourced by name in 1.5.0 changelog; (3) gfx1010 hollow libraries - NOT fixed upstream: gfx1010 absent from 10.2.0 hardware table (zero mentions in 10.2 notes), no gfx1010 code added, crash behavior UNVERIFIED on new stack; (4) sudot4 toolchain gap - no sourced upstream fix; (5) extreme-size ILP64/32-bit-overflow GEMM wrong-results (rocBLAS+hipBLASLt) - real but outside his shapes; (6) assorted hipBLASLt silent-ignore/crash fixes (aux-scale pointer, no-algo success, grouped>16 Stream-K flags)."
d["items"][5]["state"]="running"
d["items"][5]["note"]="Probe 1 running: GSU corruption attempt on gfx1201, guard OFF inside this probe only (measurement), FP64 anchor, disturber GEMM between target calls."
d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
json.dump(d,open(PH,"w"),indent=1)
print("FLIP DONE", flush=True)
