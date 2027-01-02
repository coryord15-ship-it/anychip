#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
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
out("[hb] miopen configure start"); flip(7,"running","MIOpen configure running (deps via its Dependencies.cmake)")
LOG="~/hollow-libs/miopen-build.log"
run("mkdir -p ~/hollow-libs; rm -rf ~/miopen-gfx1010-build; rm -f "+LOG, timeout=120)
CFG=("cmake -S ~/src/rocm-libraries/projects/miopen -B ~/miopen-gfx1010-build "
 "-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/miopen-gfx1010-install "
 "-DCMAKE_PREFIX_PATH='~/rocblas-gfx1010-install;~/hipblaslt-gfx1010-install;~/rocrand-gfx1010-install;/opt/rocm' "
 "'-DGPU_TARGETS=gfx1010;gfx1201;gfx950;gfx942' '-DAMDGPU_TARGETS=gfx1010;gfx1201;gfx950;gfx942' "
 "-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang "
 "-DMIOPEN_BACKEND=HIP -DBUILD_TESTS=OFF -DBUILD_TESTING=OFF -DMIOPEN_BUILD_TESTS=OFF -DMIOPEN_USE_MLIR=OFF -DMIOPEN_USE_COMPOSABLEKERNEL=OFF -DMIOPEN_USE_HIPCONV=OFF "
 "> "+LOG+" 2>&1; echo CFG_RC=$?")
rc,o=run(CFG, timeout=3600); out("CFG "+o.strip()); out("CFG_TAIL "+(open(LOG).read()[-3000:] if os.path.exists(LOG) else ""))
if "CFG_RC=0" not in o:
    flip(7,"failed","MIOpen configure FAILED - verbatim in record; log ~/hollow-libs/miopen-build.log"); out("[done] miopen-config-failed"); raise SystemExit
out("[done] miopen-config-ok")
