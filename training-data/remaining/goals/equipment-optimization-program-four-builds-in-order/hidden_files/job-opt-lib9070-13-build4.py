#!/usr/bin/env python3
import os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=120):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e: return -1, str(e)
out("=== ORPHANS + LOG TAILS")
rc,o=run("pgrep -af 'cmake --build|gmake|amdclang' | head -8; echo ---BUILDLOG---; tail -4 ~/hipblaslt-gfx1201-build.log; echo ---CFGLOG---; tail -15 ~/hipblaslt-gfx1201-configure.log")
out(o[:2600])
hb("fresh configure")
rc,o=run("rm -rf ~/hipblaslt-1201-build; cmake -S ~/src/rocm-libraries-1201lt/projects/hipblaslt -B ~/hipblaslt-1201-build "
 "-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=~/hipblaslt-gfx1201-install -DCMAKE_PREFIX_PATH=/opt/rocm-7.2.4 "
 "-DCMAKE_CXX_COMPILER=/opt/rocm-7.2.4/bin/amdclang++ -DCMAKE_C_COMPILER=/opt/rocm-7.2.4/bin/amdclang "
 "-DGPU_TARGETS=gfx1201 -DHIPBLASLT_BUILD_TESTING=OFF -DBUILD_TESTING=OFF -DPython3_EXECUTABLE=/usr/bin/python3 "
 "> ~/hipblaslt-gfx1201-configure.log 2>&1; echo CFG_RC=$?; grep '_Python3_EXECUTABLE' ~/hipblaslt-1201-build/CMakeCache.txt", timeout=1200)
out(o.strip()[-600:])
if "CFG_RC=0" not in o:
    out("CFG_TAIL "+open("~/hipblaslt-gfx1201-configure.log").read()[-1500:]); out("[done] cfg-failed"); raise SystemExit
hb("launch detached build")
rc,o=run("rm -f ~/hipblaslt-gfx1201-build.log ~/hipblaslt-gfx1201-build.done; setsid nohup bash -c 'nice -n 10 cmake --build ~/hipblaslt-1201-build -j8 > ~/hipblaslt-gfx1201-build.log 2>&1; echo RC=$? > ~/hipblaslt-gfx1201-build.done' >/dev/null 2>&1 & echo LAUNCHED pid=$!")
out(o.strip()[-200:])
t0=time.time()
while time.time()-t0 < 5800:
    time.sleep(45)
    if os.path.exists("~/hipblaslt-gfx1201-build.done"):
        out("BUILD_DONE_FILE "+open("~/hipblaslt-gfx1201-build.done").read().strip()); break
    try:
        lines=open("~/hipblaslt-gfx1201-build.log").read().strip().split("\n")
        pct=[l for l in lines if "%]" in l]
        hb("build "+(pct[-1].strip()[:80] if pct else "no pct yet")+" lines="+str(len(lines)))
    except Exception as e:
        hb(f"build logread {e}")
else:
    out("JOB_WINDOW_END build still running detached; finisher job will collect")
try:
    lines=open("~/hipblaslt-gfx1201-build.log").read().strip().split("\n")
    out("LOG_TAIL "+"\n".join(lines[-6:])[-1500:])
except Exception as e: out(str(e))
out("[done] opt-lib9070-13-build4")
