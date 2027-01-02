#!/usr/bin/env python3
import subprocess, json, time
def run(c,t=300):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return f"ERR {e}"
print("G2", run("python3 ~/hunt-libs/grade_solver2.py ~/hollow-libs/grade-hipsolver/run1 2>&1; head -20 ~/hunt-libs/grade_solver2.py"))
# flip phases: sparse grade done, solver grade done, rocrand grade failed
def flip(fname, idx, state, note):
    p=f"~/joe-link/{fname}"
    d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1)
flip("opt-hollow-phases.json",2,"failed","rocRAND grade: built lib (gfx1010 code objects verified) still segfaults in generate for ALL generator types - gdb: crash in libamdhip64 from rocrand device_system::launch<init_xorwow_engines>; multi-arch rebuild same. built+broken (see record)")
flip("opt-hollow-phases.json",4,"done","rocSPARSE grade PASS: CREATE st=0 CSRMV st=0, SpMV rel err 7.008e-08 vs FP64 CPU anchor (matches stock-on-9070 grade 7.01e-08)")
flip("opt-hollow-phases.json",6,"done","hipSOLVER grade: CREATE/BUFSIZE/SPOTRF st=0 DEVINFO=0; Cholesky factor rel err 2.014e-07 vs numpy (masked recon in record)")
print("FLIPS OK")
print("[done] solver-regrade")
