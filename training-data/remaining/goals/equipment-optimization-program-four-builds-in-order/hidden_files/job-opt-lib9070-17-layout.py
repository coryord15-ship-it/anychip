#!/usr/bin/env python3
import os, subprocess, time
os.nice(10)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -1, str(ex)
out("=== OUR LIBRARY LAYOUT")
rc,o=run("find ~/hipblaslt-gfx1201-install/lib/hipblaslt -maxdepth 3 | head -30; echo ---; find ~/hipblaslt-gfx1201-install -name '*Ailk_Bljk*HH*' | head; find ~/hipblaslt-gfx1201-install -name 'TensileLibrary_lazy*' -o -name 'TensileLibrary_*gfx1201.dat' | head -8")
out(o[:2200])
OURS={"LD_LIBRARY_PATH":"~/hipblaslt-gfx1201-install/lib","TENSILE_AUTO_GSU_ALGO":"1"}
out("=== SMOKE OURS FILTERED")
for args in ["bench 1024 2048 2048 N 5","bench 2048 4096 4096 N 5"]:
    rc,o=run(f"~/ltbench1201 {args} 2>/dev/null | grep -E 'DEVICE|PICK|BENCH|ERR'", timeout=300, env=OURS)
    out(args+" -> "+o.replace("\n"," | ")[:500])
out("[done] opt-lib9070-17-layout")
