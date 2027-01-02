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
def flip(idx, state, note):
    p="~/joe-link/opt-sweep-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1)
    except Exception as e: out(f"FLIP_ERR {e}")
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
flip(11,"running","Builds running: hipSPARSE from-source (gfx1010;gfx1201;gfx1036) into side prefix")
LOG="~/sweep/hipsparse-build.log"; run(f"mkdir -p ~/sweep; rm -rf ~/hipsparse-sweep-build ~/hipsparse-sweep-install; : > {LOG}")
hb("hipsparse configure")
rc,o=run(f"cmake -S ~/src/rocm-libraries/projects/hipsparse -B ~/hipsparse-sweep-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/hipsparse-sweep-install -DCMAKE_PREFIX_PATH='~/rocsparse-gfx1010-install;/opt/rocm' -DGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DAMDGPU_TARGETS='gfx1010;gfx1201;gfx1036' -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF > {LOG} 2>&1; echo CFG_RC=$?; tail -5 {LOG}", timeout=1200)
out("CFG "+o[-1200:])
if "CFG_RC=0" in o:
    hb("hipsparse build")
    rc,o=run(f"nice -n 10 cmake --build ~/hipsparse-sweep-build -j8 >> {LOG} 2>&1; echo BUILD_RC=$?", timeout=3000)
    out("BUILD "+o.strip()[-300:])
    rc,o=run(f"cmake --install ~/hipsparse-sweep-build >> {LOG} 2>&1; echo INST_RC=$?; ls ~/hipsparse-sweep-install/lib/ 2>/dev/null; du -sh ~/hipsparse-sweep-install 2>/dev/null; grep -E 'error:' {LOG} | head -5", timeout=1200)
    out("INSTALL "+o[-1200:])
else:
    rc,o=run(f"grep -E 'CMake Error|error:' {LOG} | head -8")
    out("CFGERR "+o[:1500])
out("[done] build-hipsparse")
