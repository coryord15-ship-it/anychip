#!/usr/bin/env python3
# Build slice v2: pidfile-based. Launches the detached build wrapper if not
# already running, heartbeats progress from the run log, exits on BUILD_DONE_RC
# or after ~6200s (agent cap 7200s) leaving the build running for the next slice.
import os, subprocess, time, re
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=120):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
RUNLOG="~/htbuild-run.log"
PIDF="~/htbuild.pid"
def alive():
    rc,o=run(f"if [ -f {PIDF} ]; then p=$(cat {PIDF}); if kill -0 $p 2>/dev/null; then echo ALIVE $p; else echo DEAD $p; fi; else echo NOPID; fi")
    return o.strip()
def done_rc():
    rc,o=run(f"grep 'BUILD_DONE_RC=' {RUNLOG} 2>/dev/null | tail -1")
    m=re.search(r"BUILD_DONE_RC=(-?\d+)", o)
    return m.group(1) if m else None
def progress():
    rc,o=run(f"grep -oE '\\[ *[0-9]+%\\]' {RUNLOG} 2>/dev/null | tail -1; grep -c 'error:' {RUNLOG} 2>/dev/null; tail -c 300 {RUNLOG} 2>/dev/null | tr '\\n' ' '")
    return o.strip().replace("\n"," | ")
hb("build slice v2 start")
rc,o=run("ps aux | grep '[h]tbuild' | grep -v 'job-opt' | head -5; ls -la ~/htbuild-run.log 2>/dev/null || echo NO_RUNLOG")
out("stray-check: "+o[-600:])
a=alive(); out("pidfile state: "+a)
if done_rc() is None and not a.startswith("ALIVE"):
    hb("launching detached build wrapper")
    run(f"rm -f {PIDF}; nohup bash -c 'echo $$ > {PIDF}; nice -n 10 cmake --build ~/htbuild -j8 >> {RUNLOG} 2>&1; echo BUILD_DONE_RC=$? >> {RUNLOG}; rm -f {PIDF}' >/dev/null 2>&1 &")
    time.sleep(15)
    out("pidfile state after launch: "+alive())
t0=time.time(); last=""
while time.time()-t0 < 6200:
    d=done_rc()
    if d is not None:
        out(f"BUILD_DONE_RC={d}")
        if d != "0":
            rc,o=run(f"grep -n -m1 'error:' {RUNLOG}; n=$(grep -n -m1 'error:' {RUNLOG} | cut -d: -f1); if [ -n \"$n\" ]; then sed -n \"$((n>30?n-30:1)),$((n+4))p\" {RUNLOG}; fi; echo ===FAILED===; grep -E 'Error [0-9]|FAILED:' {RUNLOG} | head -8")
            out(o[-5000:])
        else:
            rc,o=run(f"tail -4 {RUNLOG}")
            out(o[-700:])
        break
    p=progress()
    if p != last:
        hb("progress: "+p); last=p
    time.sleep(60)
else:
    out(f"SLICE_END still building; progress: {progress()}")
out("[done] htbuild-buildslice-v2")
