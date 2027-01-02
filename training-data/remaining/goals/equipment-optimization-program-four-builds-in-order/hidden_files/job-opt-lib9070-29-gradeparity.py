#!/usr/bin/env python3
import os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def run(cmd, timeout=1200, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -1, str(ex)
GSU={"TENSILE_AUTO_GSU_ALGO":"1"}
for s in ["1024 2048 2048 N","256 4096 4096 N","1024 4096 4096 N","1024 2048 2048 T","512 4096 4096 T","2048 4096 4096 N"]:
    rc,o=run(f"~/ltbench1201 grade {s} 2>/dev/null | grep -E 'PICK|GRADE|ERR'", env=GSU)
    out("STOCK "+s+" -> "+o.replace("\n"," | ")[:320])
out("[done] opt-lib9070-29-gradeparity")
