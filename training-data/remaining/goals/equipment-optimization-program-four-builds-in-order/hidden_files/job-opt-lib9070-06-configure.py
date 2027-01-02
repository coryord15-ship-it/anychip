#!/usr/bin/env python3
import json, os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=900):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e: return -1, str(e)
out("=== 1010 CACHE FULL RELEVANT")
rc,o=run("grep -E '^[A-Za-z_0-9]+:(BOOL|STRING|PATH|FILEPATH)=' ~/hipblaslt-1010-build/CMakeCache.txt | grep -viE '^(CMAKE_(CACHE|HOME|GENERATOR|EDIT|COLOR|VERBOSE|REPORT|TOOLCHAIN)|FETCHCONTENT|CPACK|_Python|Python3_|Boost|MPI|HDF5)' | head -80"); out(o[:4500])
out("=== PROOF SOURCE HUNT")
rc,o=run("ls ~/joe-link/gap-probe/*.cpp ~/joe-link/gap-probe/*.hpp 2>/dev/null; grep -rl 'defaultId' ~/joe-link/ ~/tools/ ~/hunt-picks/ 2>/dev/null | head; ls ~/tools/hipblaslt-kernel-pick/ 2>/dev/null"); out(o[:2000])
hb("configure 1201")
LOG="~/hipblaslt-gfx1201-configure.log"
run("rm -rf ~/hipblaslt-1201-build "+LOG, timeout=120)
CFG=("cmake -S ~/src/rocm-libraries-1201lt/projects/hipblaslt -B ~/hipblaslt-1201-build "
 "-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/hipblaslt-gfx1201-install "
 "-DCMAKE_CXX_COMPILER=/opt/rocm-7.2.4/bin/amdclang++ -DCMAKE_C_COMPILER=/opt/rocm-7.2.4/bin/amdclang "
 "-DGPU_TARGETS=gfx1201 -DAMDGPU_TARGETS=gfx1201 "
 "> "+LOG+" 2>&1; echo CFG_RC=$?")
rc,o=run(CFG, timeout=1500); out("CFG "+o.strip()); out("CFG_TAIL "+(open(LOG).read()[-2800:] if os.path.exists(LOG) else ""))
out("[done] opt-lib9070-06-configure")
