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
# rocALUTION attempt
LOG="~/sweep/rocalution-build.log"; run(f"rm -rf ~/rocalution-sweep-build; : > {LOG}")
hb("rocalution configure")
rc,o=run(f"cmake -S ~/src/rocm-libraries/projects/rocalution -B ~/rocalution-sweep-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/rocalution-sweep-install -DGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DAMDGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF -DSUPPORT_HIP=ON -DSUPPORT_OMP=ON -DSUPPORT_MPI=OFF > {LOG} 2>&1; echo CFG_RC=$?; tail -3 {LOG}", timeout=1200)
out("RACFG "+o[-700:])
if "CFG_RC=0" in o:
    hb("rocalution build")
    rc,o=run(f"nice -n 10 cmake --build ~/rocalution-sweep-build -j8 >> {LOG} 2>&1; echo BUILD_RC=$?", timeout=3300)
    out("RABUILD "+o.strip()[-200:])
    rc,o=run(f"cmake --install ~/rocalution-sweep-build >> {LOG} 2>&1; echo INST_RC=$?; ls ~/rocalution-sweep-install/lib 2>/dev/null | head -4; du -sh ~/rocalution-sweep-install 2>/dev/null; grep -E 'error:' {LOG} | head -4", timeout=1200)
    out("RAINSTALL "+o[-1000:])
else:
    rc,o=run(f"grep -E 'CMake Error|error:' {LOG} | head -6"); out("RACFGERR "+o[:1200])
# hipTensor attempt (needs composablekernel from monorepo)
LOG2="~/sweep/hiptensor-build.log"; run(f"rm -rf ~/hiptensor-sweep-build; : > {LOG2}")
hb("hiptensor configure")
rc,o=run(f"cmake -S ~/src/rocm-libraries/projects/hiptensor -B ~/hiptensor-sweep-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/hiptensor-sweep-install -DGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DAMDGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang -DBUILD_TESTING=OFF -DHIPTENSOR_BUILD_TESTS=OFF -DHIPTENSOR_BUILD_SAMPLES=OFF > {LOG2} 2>&1; echo CFG_RC=$?; tail -3 {LOG2}", timeout=1200)
out("HTCFG "+o[-700:])
if "CFG_RC=0" in o:
    hb("hiptensor build")
    rc,o=run(f"nice -n 10 cmake --build ~/hiptensor-sweep-build -j8 >> {LOG2} 2>&1; echo BUILD_RC=$?", timeout=3300)
    out("HTBUILD "+o.strip()[-200:])
    rc,o=run(f"cmake --install ~/hiptensor-sweep-build >> {LOG2} 2>&1; echo INST_RC=$?; ls ~/hiptensor-sweep-install/lib 2>/dev/null | head -4; du -sh ~/hiptensor-sweep-install 2>/dev/null; grep -E 'error:' {LOG2} | head -4", timeout=1200)
    out("HTINSTALL "+o[-1000:])
else:
    rc,o=run(f"grep -E 'CMake Error|error:' {LOG2} | head -8"); out("HTCFGERR "+o[:1500])
out("[done] builds3")
