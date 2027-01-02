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
out("HTAPI "+run("grep -n 'hiptensorStatus_t hiptensor' /opt/rocm/include/hiptensor/hiptensor.h | head -40"))
out("HTDESC "+run("sed -n '150,200p' /opt/rocm/include/hiptensor/hiptensor.h"))
out("RPPDESC "+run("sed -n '555,600p' /opt/rocm/include/rpp/rppdefs.h; grep -n 'rppCreate' /opt/rocm/include/rpp/rpp.h | head; grep -n 'RppStatus rppCreate' -A6 /opt/rocm/include/rpp/rpp_backend.h 2>/dev/null | head -20; grep -rn 'rppCreate(' /opt/rocm/include/rpp/*.h | head -5"))
out("[done] apidump")
