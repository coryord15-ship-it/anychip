#!/usr/bin/env python3
"""Lane2 job05b: full MIOpen caller build errors."""
import os, subprocess
os.nice(10)
def out(s=""): print(s,flush=True)
def run(cmd,timeout=600):
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
D="~/hunt-libs"
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o miopen_c miopen.cpp -L/opt/rocm/lib -lMIOpen 2>&1 | grep -E 'error:' -A3 | head -50")
out(f"BUILD rc={rc}\n{o}")
out("JOB05B DONE")
