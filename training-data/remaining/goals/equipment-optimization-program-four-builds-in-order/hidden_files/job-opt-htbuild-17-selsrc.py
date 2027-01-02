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
F="~/src/rocm-libraries/projects/hiptensor/library/src/contraction/contraction_selection.cpp"
hb("selection site context 1150-1210")
rc,o=run(f"sed -n '1150,1210p' {F}")
out(o[-4500:])
hb("contractionInitPlan head (hiptensor_contraction.cpp 698-790)")
rc,o=run("sed -n '698,790p' ~/src/rocm-libraries/projects/hiptensor/library/src/contraction/hiptensor_contraction.cpp")
out(o[-5500:])
out("[done] htbuild-selsrc")
