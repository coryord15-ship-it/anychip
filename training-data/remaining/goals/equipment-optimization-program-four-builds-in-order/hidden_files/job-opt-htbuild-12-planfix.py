#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=600, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash", env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
T="~/src/rocm-libraries/projects/hiptensor"
hb("how is logging enabled? (env / setter)")
rc,o=run(f"grep -rn 'getenv' {T}/library/src --include=*.cpp --include=*.hpp | grep -i 'log\\|HIPTENSOR' | head -8; grep -rn 'hiptensorSetLogLevel\\|SetLogLevel' {T}/library/include {T}/library/src/include 2>/dev/null | head -5; grep -rn 'HIPTENSOR_PLAN_REQUIRED_WORKSPACE' {T}/library/include/hiptensor/hiptensor_types.h | head -3")
out(o[-2200:])
hb("patch grade: workspace limit 0 -> 256MB, rerun")
rc,o=run("sed -i 's/CKT(hiptensorCreatePlan(handle,&plan,op,pref,wsEst));/CKT(hiptensorCreatePlan(handle,\\&plan,op,pref,268435456ULL));/' ~/htprobe/grade.cpp && grep -n 'hiptensorCreatePlan(handle' ~/htprobe/grade.cpp")
out(o[-500:])
SIDE="~/hiptensor-gfx1201-1036-install"
rc,o=run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -I{SIDE}/include -o ~/htprobe/grade2 ~/htprobe/grade.cpp -L{SIDE}/lib -lhiptensor -Wl,-rpath,{SIDE}/lib 2>&1 | head -5; ls -la ~/htprobe/grade2 && echo OK", timeout=600)
out(o[-500:])
hb("run grade2 (big workspace limit)")
rc,o=run("~/htprobe/grade2", timeout=900, env={"HIP_VISIBLE_DEVICES":"0"})
out(f"RC={rc}\n"+o[-3000:])
out("[done] htbuild-planfix")
