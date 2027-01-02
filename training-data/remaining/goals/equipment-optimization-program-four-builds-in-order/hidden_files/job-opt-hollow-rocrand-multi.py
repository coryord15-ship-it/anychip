#!/usr/bin/env python3
import os, subprocess, time
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def run(cmd, timeout=3000):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e: return -9, f"TIMEOUT/ERR {e}"
out("[hb] rocrand multi-arch rebuild")
LOG="~/hollow-libs/rocrand-multi-build.log"
run("rm -rf ~/rocrand-multi-build ~/rocrand-gfx1010multi-install; rm -f "+LOG, timeout=120)
CFG=("cmake -S ~/src/rocm-libraries/projects/rocrand -B ~/rocrand-multi-build "
 "-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/rocrand-gfx1010multi-install "
 "-DCMAKE_PREFIX_PATH='/opt/rocm' '-DGPU_TARGETS=gfx1010;gfx1030' '-DAMDGPU_TARGETS=gfx1010;gfx1030' "
 "-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang -DCMAKE_ASM_COMPILER=/opt/rocm/lib/llvm/bin/clang "
 "-DBUILD_TEST=OFF -DBUILD_BENCHMARK=OFF -DBUILD_FILE_REORG_BACKWARD_COMPATIBILITY=OFF > "+LOG+" 2>&1; echo CFG_RC=$?")
rc,o=run(CFG, timeout=900); out("CFG "+o.strip()); out("CFG_TAIL "+open(LOG).read()[-1200:])
if "CFG_RC=0" not in o: out("[done] multi-config-failed"); raise SystemExit
rc,o=run("nice -n 10 cmake --build ~/rocrand-multi-build -j8 >> "+LOG+" 2>&1; echo BUILD_RC=$?; cmake --install ~/rocrand-multi-build >> "+LOG+" 2>&1; echo INST_RC=$?; ls -la ~/rocrand-gfx1010multi-install/lib/librocrand.so.1.1 2>/dev/null", timeout=3600)
out("BUILD "+o.strip())
rc,o=run("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1030 -I~/rocrand-gfx1010multi-install/include -o ~/hollow-libs/grade-rocrand/randm ~/hollow-libs/grade-rocrand/rand.cpp -L~/rocrand-gfx1010multi-install/lib -lrocrand -Wl,-rpath,~/rocrand-gfx1010multi-install/lib 2>&1 | tail -1; timeout 120 ~/hollow-libs/grade-rocrand/randm 1 5700 ~/hollow-libs/grade-rocrand; echo RUN_RC=$?", timeout=600)
out("RUN "+o[:2000])
rc,o=run("python3 ~/hollow-libs/grade-rocrand/grade.py ~/hollow-libs/grade-rocrand", timeout=300)
out("GRADE_OUT "+o[:1500])
out("[done] rocrand-multi")
