#!/usr/bin/env python3
import json, os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=1800, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -1, str(ex)
def flip(idx, state, note):
    p="~/joe-link/opt-lib9070-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1); out(f"FLIP OK [{idx}] {state}")
    except Exception as ex: out(f"FLIP FAIL {ex}")
flip(4,"running","FP64-anchor grading of the baked build running (16 winner shapes + control + spot non-winners).")
OURS={"LD_LIBRARY_PATH":"~/hipblaslt-gfx1201-install/lib","TENSILE_AUTO_GSU_ALGO":"1"}
SHAPES=["128 2048 2048 N","256 2048 2048 N","512 2048 2048 N","640 2048 2048 N","768 2048 2048 N","896 2048 2048 N",
        "1024 2048 2048 N","3712 2048 2048 N","128 4096 4096 N","256 4096 4096 N","640 4096 4096 N","768 4096 4096 N",
        "896 4096 4096 N","1024 4096 4096 N","1024 2048 2048 T","512 4096 4096 T",
        "2048 4096 4096 N","1000 1000 1000 N","512 1024 1024 N","2048 2048 2048 N"]
for s in SHAPES:
    hb("grade "+s)
    rc,o=run(f"~/ltbench1201 grade {s} 2>/dev/null | grep -E 'PICK|GRADE|ERR'", env=OURS)
    out(s+" -> "+o.replace("\n"," | ")[:320])
out("[done] opt-lib9070-28-grade")
