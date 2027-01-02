#!/usr/bin/env python3
import os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=2400, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -1, str(ex)
OURS={"LD_LIBRARY_PATH":"~/hipblaslt-gfx1201-install/lib","TENSILE_AUTO_GSU_ALGO":"1"}
SHAPES=["128 2048 2048 N","512 2048 2048 N","640 2048 2048 N","768 2048 2048 N","896 2048 2048 N","3712 2048 2048 N",
        "128 4096 4096 N","640 4096 4096 N","768 4096 4096 N","896 4096 4096 N",
        "1024 2048 2048 T","512 4096 4096 T"]
for s in SHAPES:
    hb("sweep "+s)
    rc,o=run(f"~/ltbench2 sweep {s} 2>/dev/null | grep -E 'SWEEP|TOP' | head -6", env=OURS)
    out(o[:1100])
out("[done] opt-lib9070-24-sweep2")
