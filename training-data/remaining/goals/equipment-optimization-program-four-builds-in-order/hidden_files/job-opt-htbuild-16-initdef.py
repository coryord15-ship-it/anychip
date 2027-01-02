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
T="~/src/rocm-libraries/projects/hiptensor/library/src"
hb("where is contractionInitPlan defined")
rc,o=run(f"grep -rn 'contractionInitPlan' {T} --include=*.cpp --include=*.hpp | grep -v ck_backend.cpp | head -6")
out(o[-1200:])
hb("EXECUTION_FAILED returns in contraction sources")
rc,o=run(f"grep -rn 'EXECUTION_FAILED' {T}/contraction {T}/backends/ck 2>/dev/null | head -20")
out(o[-2200:])
out("[done] htbuild-initdef")
