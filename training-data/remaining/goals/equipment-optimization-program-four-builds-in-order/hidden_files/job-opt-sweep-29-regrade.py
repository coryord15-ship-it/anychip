#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=900, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
def flip(idx, state, note):
    p="~/joe-link/opt-sweep-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1)
    except Exception as e: out(f"FLIP_ERR {e}")
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
rc,o=run("grep -B2 -A12 'CMake Error at CMakeLists.txt:193' ~/sweep/rocalution-build.log | head -25")
out("RACFGERR_FULL "+o[:1800])
flip(12,"running","Re-grade running: hipSPARSE / rocSOLVER / RPP side builds")
ARCH="--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036"
C1="~/sweep/c1"; C2="~/sweep/c2"
# hipSPARSE re-grade: 1010 with side rocsparse, 1036 with stock rocsparse
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I~/hipsparse-sweep-install/include -I/opt/rocm/include -o {C1}/hs-side {C1}/hs.cpp -L~/hipsparse-sweep-install/lib -lhipsparse -L~/rocsparse-gfx1010-install/lib -lrocsparse -Wl,-rpath,~/hipsparse-sweep-install/lib:~/rocsparse-gfx1010-install/lib:/opt/rocm/lib > {C1}/hs-side.log 2>&1; echo RC=$?; grep error: {C1}/hs-side.log | head -3; ls -la {C1}/hs-side 2>&1|head -1", timeout=900)
out("COMPILE hs-side: "+o[-600:])
rc,o=run(f"timeout 120 {C1}/hs-side '5700' 'gfx1010' 2>&1; echo RUN_RC=$?", timeout=180)
out(f"REGRADE hs gfx1010: {o.strip()[-700:]}")
rc,o=run(f"timeout 120 {C1}/hs-side 'Graphics' 'gfx1036' 2>&1; echo RUN_RC=$?", timeout=180, env={"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})
out(f"REGRADE hs gfx1036 (side hipsparse + side rocsparse1010 rpath): {o.strip()[-700:]}")
# rocSOLVER re-grades
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I~/rocsolver-gfx1010-install/include -I/opt/rocm/include -o {C1}/rs-side1010 {C1}/rs.cpp -L~/rocsolver-gfx1010-install/lib -lrocsolver -L~/rocblas-gfx1010-install/lib -lrocblas -Wl,-rpath,~/rocsolver-gfx1010-install/lib:~/rocblas-gfx1010-install/lib:/opt/rocm/lib > {C1}/rs-side.log 2>&1; echo RC=$?; grep error: {C1}/rs-side.log|head -3; ls -la {C1}/rs-side1010 2>&1|head -1", timeout=900)
out("COMPILE rs-side1010: "+o[-600:])
rc,o=run(f"cd {C1} && timeout 120 ./rs-side1010 '5700' 'gfx1010' 2>&1; echo RUN_RC=$?", timeout=180)
out(f"REGRADE rs gfx1010: {o.strip()[-700:]}")
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I~/rocsolver-gfx1036-install/include -I/opt/rocm/include -o {C1}/rs-side1036 {C1}/rs.cpp -L~/rocsolver-gfx1036-install/lib -lrocsolver -L~/rocblas-gfx1036-install/lib -lrocblas -Wl,-rpath,~/rocsolver-gfx1036-install/lib:~/rocblas-gfx1036-install/lib:/opt/rocm/lib > {C1}/rs-side36.log 2>&1; echo RC=$?; grep error: {C1}/rs-side36.log|head -3; ls -la {C1}/rs-side1036 2>&1|head -1", timeout=900)
out("COMPILE rs-side1036: "+o[-600:])
rc,o=run(f"cd {C1} && timeout 120 ./rs-side1036 'Graphics' 'gfx1036' 2>&1; echo RUN_RC=$?", timeout=180, env={"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})
out(f"REGRADE rs gfx1036: {o.strip()[-700:]}")
# RPP re-grade against side build
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 -DGPU_SUPPORT=1 {ARCH} -I~/rpp-sweep-install/include -I/opt/rocm/include -o {C2}/rpp-side {C2}/rpp.cpp -L~/rpp-sweep-install/lib -lrpp -Wl,-rpath,~/rpp-sweep-install/lib:/opt/rocm/lib > {C2}/rpp-side.log 2>&1; echo RC=$?; grep error: {C2}/rpp-side.log|head -3; ls -la {C2}/rpp-side 2>&1|head -1; ls ~/rpp-sweep-install/include 2>/dev/null | head -3", timeout=900)
out("COMPILE rpp-side: "+o[-700:])
for sub,arch,env in [("5700","gfx1010",{}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]:
    rc,o=run(f"timeout 120 {C2}/rpp-side '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=180, env=env)
    out(f"REGRADE rpp {arch}: {o.strip()[-700:]}")
out("[done] regrade")
