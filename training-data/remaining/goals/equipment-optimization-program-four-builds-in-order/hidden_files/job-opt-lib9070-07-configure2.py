#!/usr/bin/env python3
import os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=900):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e: return -1, str(e)
out("=== 1010 PREFIX/HIP/TENSILE VARS")
rc,o=run("grep -E 'PREFIX_PATH|hip_DIR|Tensile|LAZY|CLIENTS|BUILD_TESTING|LINKER' ~/hipblaslt-1010-build/CMakeCache.txt | head -30"); out(o[:2200])
out("=== PROOF.CPP")
rc,o=run("cat ~/joe-link/gap-probe/proof.cpp"); out(o[:4200])
hb("reconfigure with prefix path")
LOG="~/hipblaslt-gfx1201-configure.log"
run("rm -rf ~/hipblaslt-1201-build", timeout=120)
CFG=("cmake -S ~/src/rocm-libraries-1201lt/projects/hipblaslt -B ~/hipblaslt-1201-build "
 "-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/hipblaslt-gfx1201-install "
 "-DCMAKE_PREFIX_PATH=/opt/rocm-7.2.4 "
 "-DCMAKE_CXX_COMPILER=/opt/rocm-7.2.4/bin/amdclang++ -DCMAKE_C_COMPILER=/opt/rocm-7.2.4/bin/amdclang "
 "-DGPU_TARGETS=gfx1201 -DAMDGPU_TARGETS=gfx1201 "
 "> "+LOG+" 2>&1; echo CFG_RC=$?")
rc,o=run(CFG, timeout=1500); out("CFG "+o.strip()); out("CFG_TAIL "+(open(LOG).read()[-2600:] if os.path.exists(LOG) else ""))
out("[done] opt-lib9070-07-configure2")
