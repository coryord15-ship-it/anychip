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
for a,b in [(108,130),(145,168),(218,262),(330,408)]:
    hb(f"lines {a}-{b}")
    rc,o=run(f"sed -n '{a},{b}p' {H}")
    out(o)
hb("workspace estimate fn")
rc,o=run(f"grep -n 'Workspace' {H} | head -10")
out(o[-1200:])
out("[done] htbuild-apisig")
