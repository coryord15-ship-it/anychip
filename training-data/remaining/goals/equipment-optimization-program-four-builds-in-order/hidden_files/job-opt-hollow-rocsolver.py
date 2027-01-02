#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(idx, state, note):
    p="~/joe-link/opt-hollow-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1)
    except Exception as e: out(f"FLIP_ERR {e}")
def run(cmd, timeout=6600, log=None):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        o=(r.stdout or "")+(r.stderr or "")
        if log: open(log,"a").write(o+"\n")
        return r.returncode, o
    except subprocess.TimeoutExpired: return -9, "TIMEOUT"
hb("rocsolver build start (hipSOLVER dep)"); flip(5,"running","hipSOLVER: building rocSOLVER dep first, then hipSOLVER shim")
rc,o=run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done; ls /usr/lib/x86_64-linux-gnu/liblapack* /usr/lib/x86_64-linux-gnu/cmake/lapack* 2>/dev/null; ldconfig -p | grep -i -E 'lapack|openblas' | head", timeout=60)
out("PWR_LAPACK "+o.replace("\n"," | ")[:1500])
LOG="~/hollow-libs/rocsolver-build.log"
run("mkdir -p ~/hollow-libs; rm -rf ~/rocsolver-gfx1010-build; rm -f "+LOG, timeout=120)
CFG=("cmake -S ~/src/rocm-libraries/projects/rocsolver -B ~/rocsolver-gfx1010-build "
 "-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/rocsolver-gfx1010-install "
 "-DCMAKE_PREFIX_PATH='~/rocblas-gfx1010-install;/opt/rocm' -DGPU_TARGETS='gfx1010;gfx1201' -DAMDGPU_TARGETS='gfx1010;gfx1201' "
 "-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang "
 "-Dfmt_DIR=~/hipblaslt-1010-build/_deps/fmt-build -DBUILD_TESTING=OFF -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF -DBUILD_FORTRAN_BINDINGS=OFF -DBUILD_FILE_REORG_BACKWARD_COMPATIBILITY=OFF "
 "> "+LOG+" 2>&1; echo CFG_RC=$?")
rc,o=run(CFG, timeout=1200); out("CFG "+o.strip()); out("CFG_TAIL "+(open(LOG).read()[-2500:] if os.path.exists(LOG) else ""))
if "CFG_RC=0" not in o:
    flip(5,"failed","rocSOLVER (hipSOLVER dep) configure FAILED - verbatim in record; log ~/hollow-libs/rocsolver-build.log"); out("[done] rocsolver-config-failed"); raise SystemExit
hb("rocsolver configure ok building")
rc,o=run("nice -n 10 cmake --build ~/rocsolver-gfx1010-build -j8 >> "+LOG+" 2>&1; echo BUILD_RC=$?", timeout=6000)
out("BUILD "+o.strip()); out("BUILDLOG_TAIL "+open(LOG).read()[-2500:])
if "BUILD_RC=0" not in o:
    flip(5,"failed","rocSOLVER build FAILED - verbatim in record; log ~/hollow-libs/rocsolver-build.log"); out("[done] rocsolver-build-failed"); raise SystemExit
rc,o=run("cmake --install ~/rocsolver-gfx1010-build >> "+LOG+" 2>&1; echo INST_RC=$?; ls ~/rocsolver-gfx1010-install/lib/ | head; du -sh ~/rocsolver-gfx1010-install", timeout=1200)
out("INSTALL "+o[:1500])
out("[done] opt-hollow-rocsolver")
