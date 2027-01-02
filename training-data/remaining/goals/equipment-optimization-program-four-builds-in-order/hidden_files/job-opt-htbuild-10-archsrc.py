#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
F="~/src/rocm-libraries/projects/hiptensor/library/src/contraction/hiptensor_contraction.cpp"
for a,b in [(245,285),(1050,1090)]:
    hb(f"hiptensor_contraction.cpp {a}-{b}")
    rc,o=run(f"sed -n '{a},{b}p' {F}")
    out(o)
hb("registry.cpp 330-400 (arch check?)")
rc,o=run("sed -n '330,400p' ~/src/rocm-libraries/projects/hiptensor/library/src/backends/common/registry.cpp")
out(o)
out("[done] htbuild-archsrc")
