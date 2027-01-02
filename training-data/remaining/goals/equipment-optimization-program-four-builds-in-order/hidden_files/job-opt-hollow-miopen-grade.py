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
def run(cmd, timeout=900, env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired: return -9, "TIMEOUT"
out("[hb] miopen grade start"); flip(8,"running","MIOpen grade running")
rc,o=run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done; ls ~/miopen-gfx1010-install/lib/libMIOpen* ~/miopen-gfx1010-install/include/miopen/miopen.h 2>/dev/null; ls ~/miopen-gfx1010-install/share/miopen/db/ 2>/dev/null | grep -i gfx1010 | head", timeout=120)
out("PRE "+o.replace("\n"," | ")[:1500])
run("mkdir -p ~/hollow-libs/grade-miopen/run1; cp ~/hunt-libs/miopen.cpp ~/hollow-libs/grade-miopen/; cp ~/hunt-libs/grade_miopen.py ~/hollow-libs/grade-miopen/", timeout=60)
MI="~/miopen-gfx1010-install"; RB="~/rocblas-gfx1010-install"
rc,o=run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -I{MI}/include -o ~/hollow-libs/grade-miopen/miopen_c ~/hollow-libs/grade-miopen/miopen.cpp -L{MI}/lib -lMIOpen -L{RB}/lib -lrocblas -Wl,-rpath,{MI}/lib:{RB}/lib:/opt/rocm/lib 2>&1; echo COMPILE_RC=$?", timeout=600)
out("COMPILE "+o[:1500])
env={"MIOPEN_FIND_MODE":"1"}
rc,o=run("cd ~/hollow-libs/grade-miopen && timeout 600 ./miopen_c 1 5700 run1; echo RUN_RC=$?", timeout=700, env=env)
out("RUN "+o[:2500])
rc,o=run("python3 ~/hollow-libs/grade-miopen/grade_miopen.py ~/hollow-libs/grade-miopen/run1", timeout=300)
out("GRADE "+o[:1500])
ok = "CONV_REL" in o
flip(8, "done" if ok else "failed", ("MIOpen grade: "+o.strip().replace("\n"," ")[:350]) if ok else "MIOpen grade not passed - see record")
out("[done] miopen-grade")
