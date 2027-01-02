#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def flip(idx, state, note):
    p="~/joe-link/opt-hollow-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1)
    except Exception as e: out(f"FLIP_ERR {e}")
def run(cmd, timeout=600):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e: return -9, f"TIMEOUT/ERR {e}"
out("[hb] rocsparse grade start"); flip(4,"running","rocSPARSE grade running")
rc,o=run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done", timeout=60)
out("PWR "+o.replace("\n"," | "))
# Reuse Lane2's proven caller if present (14-arg API), else write our own
rc,o=run("ls ~/hunt-libs/sparse.cpp ~/hunt-libs/spprobe.cpp 2>/dev/null; head -50 ~/hunt-libs/sparse.cpp 2>/dev/null", timeout=60)
out("LANE2_SRC "+o[:2500])
run("mkdir -p ~/hollow-libs/grade-rocsparse", timeout=60)
if os.path.exists("~/hunt-libs/sparse.cpp"):
    run("cp ~/hunt-libs/sparse.cpp ~/hollow-libs/grade-rocsparse/sparse.cpp", timeout=60)
    SRCNOTE="lane2 sparse.cpp reused"
else:
    SRCNOTE="lane2 sparse.cpp MISSING"
out("SRCNOTE "+SRCNOTE)
PRE="~/rocsparse-gfx1010-install"
# Lane2 caller links stock; rebuild against side prefix: includes from side, lib from side, rocblas side for deps
rc,o=run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -I{PRE}/include -o ~/hollow-libs/grade-rocsparse/sparse ~/hollow-libs/grade-rocsparse/sparse.cpp -L{PRE}/lib -lrocsparse -L~/rocblas-gfx1010-install/lib -lrocblas -Wl,-rpath,{PRE}/lib:~/rocblas-gfx1010-install/lib:/opt/rocm/lib 2>&1; echo COMPILE_RC=$?", timeout=300)
out("COMPILE "+o[:2500])
rc,o=run("cd ~/hollow-libs/grade-rocsparse && mkdir -p run1 && cp ~/hunt-libs/spdata/*.bin ~/hunt-libs/spdata/meta.txt run1/ && timeout 180 ./sparse 1 5700 run1; echo RUN_RC=$?; ls -la run1 2>/dev/null", timeout=300)
out("RUN "+o[:2500])
rc,o=run("ls ~/hunt-libs/grade_sparse.py ~/hunt-libs/grade_*.py 2>/dev/null; python3 ~/hunt-libs/grade_sparse.py ~/hollow-libs/grade-rocsparse/run1 2>&1 || python3 -c \"import numpy as np,sys,glob; print(glob.glob('~/hollow-libs/grade-rocsparse/run1/*'))\"", timeout=300)
out("GRADE_TRY "+o[:2500])
out("[done] rocsparse-grade-raw")
