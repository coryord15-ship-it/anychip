#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=600):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return -9, f"TIMEOUT/ERR {e}"
hb("opt-upstream-evidence2 start: single-arch rocsparse rebuild for gdb frames")
rc, o = run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done", timeout=60)
out("PWR " + o.replace("\n", " | "))
rc, o = run("/opt/rocm/bin/rocminfo 2>/dev/null | grep -B2 -A1 'RX 5700 XT' | head -8", timeout=120)
out("NAME_ASSERT " + o.replace("\n", " | "))
LOG = "~/hollow-libs/rocsparse-single-build.log"
run("rm -rf ~/rocsparse-gfx1010single-build ~/rocsparse-gfx1010single-install; mkdir -p ~/hollow-libs; rm -f " + LOG, timeout=300)
CFG = ("cmake -S ~/src/rocm-libraries-1010lt/projects/rocsparse -B ~/rocsparse-gfx1010single-build "
 "-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/rocsparse-gfx1010single-install "
 "-DCMAKE_PREFIX_PATH='~/rocblas-gfx1010-install;/opt/rocm' -DGPU_TARGETS='gfx1010' -DAMDGPU_TARGETS='gfx1010' "
 "-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang "
 "-DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF -DBUILD_TESTING=OFF -DBUILD_FILE_REORG_BACKWARD_COMPATIBILITY=OFF "
 "> " + LOG + " 2>&1; echo CFG_RC=$?")
rc, o = run(CFG, timeout=1200); out("CFG " + o.strip())
if "CFG_RC=0" not in o:
    out("CFG_TAIL " + (open(LOG).read()[-1500:] if os.path.exists(LOG) else "")); out("[done] cfg-failed"); raise SystemExit
hb("configure ok, building single-arch rocsparse")
rc, o = run("nice -n 10 cmake --build ~/rocsparse-gfx1010single-build -j8 >> " + LOG + " 2>&1; echo BUILD_RC=$?", timeout=5400)
out("BUILD " + o.strip())
if "BUILD_RC=0" not in o:
    out("BUILDLOG_TAIL " + open(LOG).read()[-1500:]); out("[done] build-failed"); raise SystemExit
rc, o = run("cmake --install ~/rocsparse-gfx1010single-build >> " + LOG + " 2>&1; echo INST_RC=$?; ls -l ~/rocsparse-gfx1010single-install/lib/librocsparse.so.1; /opt/rocm/bin/roc-obj-ls ~/rocsparse-gfx1010single-install/lib/librocsparse.so.1 2>/dev/null | grep -o 'gfx[0-9]*' | sort | uniq -c", timeout=1200)
out("INSTALL " + o[:1200])
hb("build done, compiling grade harness against single-arch prefix")
PRE = "~/rocsparse-gfx1010single-install"
run("mkdir -p ~/hollow-libs/grade-rocsparse-single && cp ~/hunt-libs/sparse.cpp ~/hollow-libs/grade-rocsparse-single/sparse.cpp && cp ~/hunt-libs/spdata/*.bin ~/hunt-libs/spdata/meta.txt ~/hollow-libs/grade-rocsparse-single/ 2>/dev/null; mkdir -p ~/hollow-libs/grade-rocsparse-single/run1 && cp ~/hunt-libs/spdata/*.bin ~/hunt-libs/spdata/meta.txt ~/hollow-libs/grade-rocsparse-single/run1/", timeout=120)
rc, o = run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -I{PRE}/include -o ~/hollow-libs/grade-rocsparse-single/sparse ~/hollow-libs/grade-rocsparse-single/sparse.cpp -L{PRE}/lib -lrocsparse -L~/rocblas-gfx1010-install/lib -lrocblas -Wl,-rpath,{PRE}/lib:~/rocblas-gfx1010-install/lib:/opt/rocm/lib 2>&1; echo COMPILE_RC=$?", timeout=300)
out("COMPILE " + o[:800])
rc, o = run("ldd ~/hollow-libs/grade-rocsparse-single/sparse | grep -i -E 'sparse|amdhip'", timeout=60)
out("LDD " + o.replace("\n", " | "))
hb("running gdb on single-arch rocsparse create_handle path")
rc, o = run("cd ~/hollow-libs/grade-rocsparse-single && timeout 300 gdb -batch -ex run -ex bt --args ./sparse 1 5700 run1 2>&1 | tail -50", timeout=400)
out("SPARSE_SINGLE_GDB_BEGIN")
out(o)
out("SPARSE_SINGLE_GDB_END")
out("[done] opt-upstream-evidence2")
