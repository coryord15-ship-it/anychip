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
hb("hipsolver build start")
LOG="~/hollow-libs/hipsolver-build.log"
run("mkdir -p ~/hollow-libs; rm -rf ~/hipsolver-gfx1010-build; rm -f "+LOG, timeout=120)
CFG=("cmake -S ~/src/rocm-libraries/projects/hipsolver -B ~/hipsolver-gfx1010-build "
 "-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/hipsolver-gfx1010-install "
 "-DCMAKE_PREFIX_PATH='~/rocsolver-gfx1010-install;~/rocblas-gfx1010-install;~/rocsparse-gfx1010-install;/opt/rocm' -DGPU_TARGETS='gfx1010;gfx1201' -DAMDGPU_TARGETS='gfx1010;gfx1201' "
 "-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang "
 "-DBUILD_TESTING=OFF -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF -DBUILD_FORTRAN_BINDINGS=OFF -DBUILD_WITH_SPARSE=OFF -DBUILD_HIPSPARSE_TESTS=OFF -DBUILD_FILE_REORG_BACKWARD_COMPATIBILITY=OFF "
 "> "+LOG+" 2>&1; echo CFG_RC=$?")
rc,o=run(CFG, timeout=1200); out("CFG "+o.strip()); out("CFG_TAIL "+(open(LOG).read()[-2500:] if os.path.exists(LOG) else ""))
if "CFG_RC=0" not in o:
    flip(5,"failed","hipSOLVER configure FAILED - verbatim in record; log ~/hollow-libs/hipsolver-build.log"); out("[done] hipsolver-config-failed"); raise SystemExit
rc,o=run("nice -n 10 cmake --build ~/hipsolver-gfx1010-build -j8 >> "+LOG+" 2>&1; echo BUILD_RC=$?", timeout=3600)
out("BUILD "+o.strip()); out("BUILDLOG_TAIL "+open(LOG).read()[-2500:])
if "BUILD_RC=0" not in o:
    flip(5,"failed","hipSOLVER build FAILED - verbatim in record; log ~/hollow-libs/hipsolver-build.log"); out("[done] hipsolver-build-failed"); raise SystemExit
rc,o=run("cmake --install ~/hipsolver-gfx1010-build >> "+LOG+" 2>&1; echo INST_RC=$?; ls ~/hipsolver-gfx1010-install/lib/ | head; du -sh ~/hipsolver-gfx1010-install", timeout=1200)
out("INSTALL "+o[:1500])
flip(5,"done","hipSOLVER built+installed to ~/hipsolver-gfx1010-install (+rocSOLVER dep at ~/rocsolver-gfx1010-install)")
out("[done] opt-hollow-hipsolver")
