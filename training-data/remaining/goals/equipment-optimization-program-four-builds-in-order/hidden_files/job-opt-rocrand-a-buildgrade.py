#!/usr/bin/env python3
import os, subprocess, time, json, threading
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=600):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e: return -9, f"TIMEOUT/ERR {e}"
def run_hb(cmd, log, timeout=6600):
    # run with periodic heartbeats to avoid stall watchdog
    out("CMD "+cmd[:250])
    p=subprocess.Popen(cmd, shell=True, stdout=open(log,"ab"), stderr=subprocess.STDOUT)
    t0=time.time()
    while p.poll() is None:
        if time.time()-t0>timeout:
            p.kill(); return -9
        time.sleep(45); hb(f"still running ({int(time.time()-t0)}s) log={log}")
    return p.returncode

hb("opt-rocrand attempt (a) start: rebuild gfx1010;gfx1201")
rc,o=run("cat ~/joe-link/opt-hollow-phases.json")
out("HOLLOW_JSON "+o[:4000])
rc,o=run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done; git -C ~/src/rocm-libraries rev-parse HEAD; ls -d ~/src/rocm-libraries/projects/rocrand; df -h /home | tail -1")
out("PRE "+o[:2000])
if "control=on" not in o:
    out("POWER_NOT_ON_ABORT"); out("[done] opt-rocrand-a-powerfail"); raise SystemExit
LOG="~/hollow-libs/rocrand-1201-build.log"
run("mkdir -p ~/hollow-libs; rm -rf ~/rocrand-1201-build ~/rocrand-gfx1010-1201-install; rm -f "+LOG, timeout=120)
CFG=("cmake -S ~/src/rocm-libraries/projects/rocrand -B ~/rocrand-1201-build "
 "-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/rocrand-gfx1010-1201-install "
 "-DCMAKE_PREFIX_PATH='/opt/rocm' '-DGPU_TARGETS=gfx1010;gfx1201' '-DAMDGPU_TARGETS=gfx1010;gfx1201' "
 "-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang -DCMAKE_ASM_COMPILER=/opt/rocm/lib/llvm/bin/clang "
 "-DBUILD_TEST=OFF -DBUILD_TESTS=OFF -DBUILD_BENCHMARK=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_FILE_REORG_BACKWARD_COMPATIBILITY=OFF "
 "> "+LOG+" 2>&1; echo CFG_RC=$?")
rc,o=run(CFG, timeout=900); out("CFG "+o.strip()); out("CFG_TAIL "+(open(LOG).read()[-1800:] if os.path.exists(LOG) else ""))
if "CFG_RC=0" not in o:
    out("[done] opt-rocrand-a-config-failed"); raise SystemExit
hb("configure ok, building gfx1010;gfx1201")
brc=run_hb("nice -n 10 cmake --build ~/rocrand-1201-build -j8 >> "+LOG+" 2>&1", LOG, timeout=6000)
out(f"BUILD_RC={brc}")
out("BUILDLOG_TAIL "+open(LOG).read()[-2500:])
if brc!=0:
    out("[done] opt-rocrand-a-build-failed"); raise SystemExit
rc,o=run("cmake --install ~/rocrand-1201-build >> "+LOG+" 2>&1; echo INST_RC=$?; ls -la ~/rocrand-gfx1010-1201-install/lib/librocrand.so.1.1; du -sh ~/rocrand-gfx1010-1201-install; /opt/rocm/bin/roc-obj-ls ~/rocrand-gfx1010-1201-install/lib/librocrand.so.1.1 2>/dev/null | grep -o 'gfx[0-9]*' | sort | uniq -c; strings ~/rocrand-gfx1010-1201-install/lib/librocrand.so.1.1 | grep -c gfx1010; strings ~/rocrand-gfx1010-1201-install/lib/librocrand.so.1.1 | grep -c gfx1201", timeout=900)
out("INSTALL "+o[:2500])
hb("install done, grading on 5700 XT")
# reuse grade harness sources already on box from Build 2 grade job
rc,o=run("ls -la ~/hollow-libs/grade-rocrand/; head -5 ~/hollow-libs/grade-rocrand/rand.cpp", timeout=60)
out("HARNESS "+o[:1200])
PRE="~/rocrand-gfx1010-1201-install"
OUTD="~/hollow-libs/grade-rocrand-1201"
run(f"mkdir -p {OUTD}; rm -f {OUTD}/uniform.bin {OUTD}/normal.bin", timeout=60)
rc,o=run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -I{PRE}/include -o {OUTD}/rand ~/hollow-libs/grade-rocrand/rand.cpp -L{PRE}/lib -lrocrand -Wl,-rpath,{PRE}/lib 2>&1; echo COMPILE_RC=$?", timeout=600)
out("COMPILE "+o[:2000])
rc,o=run(f"timeout 180 {OUTD}/rand 1 5700 {OUTD}; echo RUN_RC=$?", timeout=300)
out("RUN "+o[:3000])
rc,o=run(f"python3 ~/hollow-libs/grade-rocrand/grade.py {OUTD}", timeout=300)
out("GRADE_OUT "+o[:2500])
out("GRADE_PASS=" + ("yes" if "GRADE PASS" in o else "no"))
hb("attempt (a) grade complete")
out("[done] opt-rocrand-a")
