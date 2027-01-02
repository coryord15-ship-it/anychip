#!/usr/bin/env python3
"""Lane2 job04b: full rocSPARSE caller build error (job04 tail truncated it)."""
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
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o sparse sparse.cpp -L/opt/rocm/lib -lrocsparse 2>&1 | head -60")
out(f"BUILD rc={rc}\n{o}")
out("JOB04B DONE")
