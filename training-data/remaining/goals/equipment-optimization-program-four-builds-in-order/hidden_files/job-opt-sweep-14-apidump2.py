#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return (r.stdout or "")+(r.stderr or "")
    except Exception as e: return f"ERR {e}"
out("HT1 "+run("sed -n '90,175p' /opt/rocm/include/hiptensor/hiptensor.h | grep -v '^\\s*//' | grep -v '^\\s*\\*' | grep -v '^\\s*$'"))
out("HT2 "+run("sed -n '175,300p' /opt/rocm/include/hiptensor/hiptensor.h | grep -v '^\\s*//' | grep -v '^\\s*\\*' | grep -v '^\\s*$'; grep -n 'Execute\\|WORKSPACE' /opt/rocm/include/hiptensor/hiptensor.h /opt/rocm/include/hiptensor/hiptensor_types.h | head"))
out("RPPF "+run("sed -n '530,546p' /opt/rocm/include/rpp/rppdefs.h; grep -rn 'define GPU_SUPPORT\\|GPU_SUPPORT' /opt/rocm/include/rpp/rpp.h /opt/rocm/include/rpp/rppdefs.h /opt/rocm/include/rpp/rpp_backend.h 2>/dev/null | head -5; grep -n 'GPU_SUPPORT' /opt/rocm/include/rpp/rppt_tensor_color_augmentations.h | head -3"))
out("[done] apidump2")
