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
H="~/hiptensor-gfx1201-1036-install/include/hiptensor/hiptensor.h"
T="~/hiptensor-gfx1201-1036-install/include/hiptensor/hiptensor_types.h"
for fn in ["hiptensorCreateTensorDescriptor","hiptensorCreateContraction(","hiptensorCreatePlanPreference","hiptensorEstimateWorkspaceSize"]:
    hb(fn)
    rc,o=run(f"awk '/{fn}/{{f=1}} f{{print}} f&&/\\);/{{exit}}' {H} | head -25")
    out(o)
hb("workspace pref enum + log level enum")
rc,o=run(f"grep -n 'HIPTENSOR_WORKSPACE_\\|hiptensorWorkspaceSizePreference_t\\|HIPTENSOR_LOG_' {T} | head -15")
out(o[-1500:])
out("[done] htbuild-apisig2")
