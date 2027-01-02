#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=3000, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
ARCH="--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036"
C2="~/sweep/c2"
# RPP re-grade: stock headers, side library
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 -DGPU_SUPPORT=1 {ARCH} -I/opt/rocm/include -o {C2}/rpp-side {C2}/rpp.cpp -L~/rpp-sweep-install/lib -lrpp -Wl,-rpath,~/rpp-sweep-install/lib:/opt/rocm/lib > {C2}/rpp-side2.log 2>&1; echo RC=$?; grep error: {C2}/rpp-side2.log|head -3; ls -la {C2}/rpp-side 2>&1|head -1; ldd {C2}/rpp-side 2>/dev/null | grep rpp", timeout=900)
out("COMPILE rpp-side2: "+o[-700:])
for sub,arch,env in [("5700","gfx1010",{}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]:
    rc,o=run(f"timeout 120 {C2}/rpp-side '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=180, env=env)
    out(f"REGRADE rpp {arch}: {o.strip()[-700:]}")
# rocALUTION retry with CMAKE_PREFIX_PATH
LOG="~/sweep/rocalution-build2.log"; run(f"rm -rf ~/rocalution-sweep-build; : > {LOG}")
hb("rocalution configure retry")
rc,o=run(f"cmake -S ~/src/rocm-libraries/projects/rocalution -B ~/rocalution-sweep-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/rocalution-sweep-install -DCMAKE_PREFIX_PATH='~/rocsparse-gfx1010-install;~/rocblas-gfx1010-install;/opt/rocm' -DGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DAMDGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF -DSUPPORT_HIP=ON -DSUPPORT_OMP=ON -DSUPPORT_MPI=OFF > {LOG} 2>&1; echo CFG_RC=$?; tail -3 {LOG}", timeout=1200)
out("RACFG2 "+o[-700:])
if "CFG_RC=0" in o:
    hb("rocalution build retry")
    rc,o=run(f"nice -n 10 cmake --build ~/rocalution-sweep-build -j8 >> {LOG} 2>&1; echo BUILD_RC=$?", timeout=3300)
    out("RABUILD2 "+o.strip()[-200:])
    rc,o=run(f"cmake --install ~/rocalution-sweep-build >> {LOG} 2>&1; echo INST_RC=$?; ls ~/rocalution-sweep-install/lib 2>/dev/null | head -4; du -sh ~/rocalution-sweep-install 2>/dev/null; grep -E 'error:' {LOG} | head -4", timeout=1200)
    out("RAINSTALL2 "+o[-1000:])
    # re-grade spmv against side rocalution
    W="~/sweep/rem2"
    rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I~/rocalution-sweep-install/include -I/opt/rocm/include -o {W}/spmv-side ~/src/rocm-libraries/projects/rocalution/clients/samples/simple-spmv.cpp -L~/rocalution-sweep-install/lib -lrocalution -lrocalution_hip -Wl,-rpath,~/rocalution-sweep-install/lib:~/rocsparse-gfx1010-install/lib:~/rocblas-gfx1010-install/lib:/opt/rocm/lib > {W}/spmv-side.log 2>&1; echo RC=$?; grep error: {W}/spmv-side.log|head -3; ls -la {W}/spmv-side 2>&1|head -1; ls ~/rocalution-sweep-install/include 2>/dev/null|head -3", timeout=1500)
    out("COMPILE spmv-side: "+o[-700:])
    for vis,arch,extra in [("1","gfx1010",{}),("2","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]:
        env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
        rc,o=run(f"{W}/probe", timeout=60, env=env); out(f"PROBE spmv-side {arch}: {o.strip()[-140:]}")
        rc,o=run(f"timeout 240 {W}/spmv-side {W}/tri64.mtx 2>&1 | tail -6; echo RUN_RC=${{PIPESTATUS[0]}}", timeout=300, env=env)
        out(f"REGRADE spmv {arch}: {o.strip()[-1100:]}")
else:
    rc,o=run(f"grep -E 'CMake Error|error:' {LOG} | head -6"); out("RACFGERR2 "+o[:1200])
out("[done] regrade2")
