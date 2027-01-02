#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(fname, idx, state, note):
    p=f"~/joe-link/{fname}"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S")
        json.dump(d, open(p,"w"), indent=1)
    except Exception as e: out(f"FLIP_ERR {fname} {idx} {e}")
def run(cmd, timeout=6600, log=None):
    out("CMD "+cmd[:300])
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        o=(r.stdout or "")+(r.stderr or "")
        if log:
            open(log,"a").write(o+"\n")
        return r.returncode, o
    except subprocess.TimeoutExpired as e:
        o=((e.stdout or b"").decode() if isinstance(e.stdout,bytes) else (e.stdout or ""))+((e.stderr or b"").decode() if isinstance(e.stderr,bytes) else (e.stderr or ""))
        if log: open(log,"a").write(o+"\nTIMEOUT\n")
        return -9, o+" TIMEOUT"
hb("rocrand build start")
flip("opt-plan-phases.json",2,"running","Build 2 running Dec 14: rocRAND first")
flip("opt-hollow-phases.json",0,"done","Recon DONE: Lane2 record re-read; source ~/src/rocm-libraries @ a834f96043ac2870fb4a1037cf968b60b1546725 (ROCm 7.2.4 tree); side prefixes ~/rocrand-gfx1010-install, ~/rocsparse-gfx1010-install, ~/hipsolver-gfx1010-install (+rocsolver dep), ~/miopen-gfx1010-install; stock /opt/rocm untouched; disk 79G free")
flip("opt-hollow-phases.json",1,"running","rocRAND build running")
rc,o=run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
out("PWR "+o.replace("\n"," | "))
LOG="~/hollow-libs/rocrand-build.log"
run("mkdir -p ~/hollow-libs; rm -rf ~/rocrand-gfx1010-build; mkdir -p ~/rocrand-gfx1010-build; rm -f "+LOG)
rc,o=run("grep -n 'option(' ~/src/rocm-libraries/projects/rocrand/CMakeLists.txt | head -25", timeout=60)
out("OPTS "+o.replace("\n"," | ")[:1500])
CFG=("cmake -S ~/src/rocm-libraries/projects/rocrand -B ~/rocrand-gfx1010-build "
 "-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/rocrand-gfx1010-install "
 "-DCMAKE_PREFIX_PATH='~/rocblas-gfx1010-install;/opt/rocm' -DGPU_TARGETS=gfx1010 -DAMDGPU_TARGETS=gfx1010 "
 "-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang -DCMAKE_ASM_COMPILER=/opt/rocm/lib/llvm/bin/clang "
 "-DBUILD_TESTS=OFF -DBUILD_TEST=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_BENCHMARK=OFF -DBUILD_EXAMPLES=OFF -DBUILD_FILE_REORG_BACKWARD_COMPATIBILITY=OFF "
 "> "+LOG+" 2>&1; echo CFG_RC=$?")
rc,o=run(CFG, timeout=900)
out("CFG "+o.strip()+" tail: "+open(LOG).read()[-2500:] if os.path.exists(LOG) else o)
if "CFG_RC=0" not in o:
    flip("opt-hollow-phases.json",1,"failed","rocRAND configure FAILED - see record; log ~/hollow-libs/rocrand-build.log")
    out("[done] rocrand-config-failed"); raise SystemExit
hb("configure ok, building")
rc,o=run("nice -n 10 cmake --build ~/rocrand-gfx1010-build -j8 >> "+LOG+" 2>&1; echo BUILD_RC=$?", timeout=6000)
out("BUILD "+o.strip())
tail=open(LOG).read()
out("BUILDLOG_TAIL "+tail[-3000:])
if "BUILD_RC=0" not in o:
    flip("opt-hollow-phases.json",1,"failed","rocRAND build FAILED - verbatim error in record; log ~/hollow-libs/rocrand-build.log")
    out("[done] rocrand-build-failed"); raise SystemExit
rc,o=run("cmake --install ~/rocrand-gfx1010-build >> "+LOG+" 2>&1; echo INST_RC=$?; ls -la ~/rocrand-gfx1010-install/lib/ 2>/dev/null; du -sh ~/rocrand-gfx1010-install", timeout=900)
out("INSTALL "+o[:2500])
flip("opt-hollow-phases.json",1,"done","rocRAND built+installed to ~/rocrand-gfx1010-install (log ~/hollow-libs/rocrand-build.log)")
hb("rocrand build done")
out("[done] opt-hollow-rocrand")
