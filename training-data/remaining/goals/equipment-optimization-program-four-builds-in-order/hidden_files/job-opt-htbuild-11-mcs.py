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
hb("matrixCoreSupport definition sites")
rc,o=run(f"grep -rn 'matrixCoreSupport' {T} | head -10")
out(o[-1500:])
hb("implementation")
rc,o=run(f"f=$(grep -rln 'matrixCoreSupport' {T} | grep -v hiptensor_contraction | head -1); echo FILE=$f; n=$(grep -n 'matrixCoreSupport' $f | head -1 | cut -d: -f1); sed -n \"$((n-5)),$((n+60))p\" $f")
out(o[-4500:])
out("[done] htbuild-mcs")
