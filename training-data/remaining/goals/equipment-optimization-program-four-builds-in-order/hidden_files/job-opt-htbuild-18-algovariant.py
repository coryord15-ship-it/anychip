#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=600, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash", env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
T="~/src/rocm-libraries/projects/hiptensor"
hb("algo enum values")
rc,o=run(f"grep -n 'HIPTENSOR_ALGO' {T}/library/include/hiptensor/hiptensor_types.h | head -12")
out(o[-1200:])
hb("selection dispatch: what runs per algo (contractionInitPlan tail)")
rc,o=run("sed -n '790,880p' ~/src/rocm-libraries/projects/hiptensor/library/src/contraction/hiptensor_contraction.cpp")
out(o[-5000:])
hb("registered kernel names embedded in the built lib (sample)")
rc,o=run("strings -a ~/hiptensor-gfx1201-1036-install/lib/libhiptensor.so.0.1 | grep -o 'DeviceContractionMultipleD_[A-Za-z]*' | sort | uniq -c | head; echo ---; strings -a ~/hiptensor-gfx1201-1036-install/lib/libhiptensor.so.0.1 | grep -c 'DeviceContractionMultipleD_Xdl_CShuffle<6, 6, 6, 256, 128, 128, 32, 32, 32, 4, 4, 2, 2, 4, 4, 1, 1>'")
out(o[-1500:])
out("[done] htbuild-algovariant")
