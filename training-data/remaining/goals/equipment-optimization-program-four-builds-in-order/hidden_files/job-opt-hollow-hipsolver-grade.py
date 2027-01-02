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
out("[hb] hipsolver grade start"); flip(6,"running","hipSOLVER grade running")
rc,o=run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done; ls ~/hunt-libs/solver.cpp ~/hunt-libs/grade_solver.py 2>/dev/null", timeout=60)
out("PRE "+o.replace("\n"," | ")[:1200])
run("mkdir -p ~/hollow-libs/grade-hipsolver; cp ~/hunt-libs/solver.cpp ~/hollow-libs/grade-hipsolver/ 2>/dev/null; cp ~/hunt-libs/grade_solver.py ~/hollow-libs/grade-hipsolver/ 2>/dev/null; ls ~/hollow-libs/grade-hipsolver/", timeout=60)
HS="~/hipsolver-gfx1010-install"; RS="~/rocsolver-gfx1010-install"; RB="~/rocblas-gfx1010-install"
rc,o=run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -I{HS}/include -I{RS}/include -o ~/hollow-libs/grade-hipsolver/solver ~/hollow-libs/grade-hipsolver/solver.cpp -L{HS}/lib -lhipsolver -L{RS}/lib -lrocsolver -L/opt/rocm/lib -lhipblas -L{RB}/lib -lrocblas -Wl,-rpath,{HS}/lib:{RS}/lib:{RB}/lib:/opt/rocm/lib 2>&1; echo COMPILE_RC=$?", timeout=300)
out("COMPILE "+o[:2000])
rc,o=run("cd ~/hollow-libs/grade-hipsolver && mkdir -p run1 && timeout 180 ./solver 1 5700 run1; echo RUN_RC=$?; ls -la run1 2>/dev/null", timeout=300)
out("RUN "+o[:2000])
rc,o=run("python3 ~/hollow-libs/grade-hipsolver/grade_solver.py ~/hollow-libs/grade-hipsolver/run1 2>&1; ls ~/hunt-libs/*.py | head", timeout=300)
out("GRADE "+o[:2000])
out("[done] hipsolver-grade-raw")
