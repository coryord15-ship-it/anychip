#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=3000):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
# rocSOLVER for gfx1036;gfx1201 (fmt dep path from Build 2)
LOG="~/sweep/rocsolver1036-build.log"; run(f"rm -rf ~/rocsolver-gfx1036-build; : > {LOG}")
hb("rocsolver1036 configure")
rc,o=run(f"cmake -S ~/src/rocm-libraries/projects/rocsolver -B ~/rocsolver-gfx1036-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/rocsolver-gfx1036-install -DCMAKE_PREFIX_PATH='~/rocblas-gfx1036-install;/opt/rocm' -Dfmt_DIR=~/hipblaslt-1010-build/_deps/fmt-build -DGPU_TARGETS='gfx1036;gfx1201' -DAMDGPU_TARGETS='gfx1036;gfx1201' -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF > {LOG} 2>&1; echo CFG_RC=$?; tail -3 {LOG}", timeout=1200)
out("RSCFG "+o[-800:])
if "CFG_RC=0" in o:
    hb("rocsolver1036 build")
    rc,o=run(f"nice -n 10 cmake --build ~/rocsolver-gfx1036-build -j8 >> {LOG} 2>&1; echo BUILD_RC=$?", timeout=3300)
    out("RSBUILD "+o.strip()[-200:])
    rc,o=run(f"cmake --install ~/rocsolver-gfx1036-build >> {LOG} 2>&1; echo INST_RC=$?; ls ~/rocsolver-gfx1036-install/lib 2>/dev/null | head -3; du -sh ~/rocsolver-gfx1036-install 2>/dev/null; grep -E 'error:' {LOG} | head -4", timeout=1200)
    out("RSINSTALL "+o[-1000:])
else:
    rc,o=run(f"grep -E 'CMake Error|error:' {LOG} | head -6"); out("RSCFGERR "+o[:1200])
# RPP build attempt gfx1010;gfx1201;gfx1036
LOG2="~/sweep/rpp-build.log"; run(f"rm -rf ~/rpp-sweep-build; : > {LOG2}")
hb("rpp configure")
rc,o=run(f"cmake -S ~/src/rocm-libraries/projects/rpp -B ~/rpp-sweep-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/rpp-sweep-install -DGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DAMDGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DBACKEND=HIP -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang > {LOG2} 2>&1; echo CFG_RC=$?; tail -4 {LOG2}", timeout=1200)
out("RPPCFG "+o[-900:])
if "CFG_RC=0" in o:
    hb("rpp build")
    rc,o=run(f"nice -n 10 cmake --build ~/rpp-sweep-build -j8 >> {LOG2} 2>&1; echo BUILD_RC=$?", timeout=3300)
    out("RPPBUILD "+o.strip()[-200:])
    rc,o=run(f"cmake --install ~/rpp-sweep-build >> {LOG2} 2>&1; echo INST_RC=$?; ls ~/rpp-sweep-install/lib 2>/dev/null | head -3; du -sh ~/rpp-sweep-install 2>/dev/null; grep -E 'error:' {LOG2} | head -4", timeout=1200)
    out("RPPINSTALL "+o[-1000:])
else:
    rc,o=run(f"grep -E 'CMake Error|error:' {LOG2} | head -6"); out("RPPCFGERR "+o[:1200])
out("[done] builds2")
