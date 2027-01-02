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
T="~/src/rocm-libraries/projects/hiptensor"
hb("public logger API")
rc,o=run(f"grep -n 'Logger\\|LogLevel\\|logLevel' {T}/library/include/hiptensor/hiptensor.h {T}/library/include/hiptensor/hiptensor_types.h | head -15")
out(o[-2000:])
hb("CreatePlan implementation (status mapping)")
rc,o=run(f"n=$(grep -n 'hiptensorCreatePlan(' {T}/library/src/hiptensor.cpp {T}/library/src/*.cpp 2>/dev/null | grep -v Preference | head -1); echo $n; f=$(echo $n | cut -d: -f1); l=$(echo $n | cut -d: -f2); sed -n \"${{l}},$((l+70))p\" $f")
out(o[-4500:])
hb("CK backend supportsArch")
rc,o=run(f"grep -rn 'supportsArch' {T}/library/src/backends | head -8")
out(o[-1500:])
out("[done] htbuild-plansrc")
