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
F="~/src/rocm-libraries/projects/hiptensor/library/src/backends/ck/ck_backend.cpp"
hb("EXECUTION_FAILED sites in ck_backend.cpp")
rc,o=run(f"grep -n 'EXECUTION_FAILED' {F} | head -20")
out(o[-2000:])
hb("contractionInitPlan body")
rc,o=run(f"n=$(grep -n 'contractionInitPlan' {F} | head -2 | tail -1 | cut -d: -f1); echo START=$n; sed -n \"$((n)),$((n+110))p\" {F}")
out(o[-6000:])
out("[done] htbuild-initsrc")
