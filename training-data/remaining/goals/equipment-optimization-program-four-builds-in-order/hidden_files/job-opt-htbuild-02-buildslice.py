#!/usr/bin/env python3
# Resume-friendly build slice: starts (or keeps monitoring) the detached
# htbuild compile, heartbeats progress, exits when the build finishes or
# after ~6200s (agent cap 7200s) leaving the build running for the next slice.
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
def build_running():
    rc,o=run("pgrep -f 'cmake --build ~/htbuild' | head -3")
    return o.strip()
def progress():
    rc,o=run(f"grep -oE '\\[ *[0-9]+%\\]|\\[[0-9]+/[0-9]+\\]' {RUNLOG} 2>/dev/null | tail -1; grep -c 'error:' {RUNLOG} 2>/dev/null; tail -c 400 {RUNLOG} 2>/dev/null | tr '\\n' ' ' | tail -c 300")
    return o.strip().replace("\n"," | ")
def done_rc():
    rc,o=run(f"grep 'BUILD_DONE_RC=' {RUNLOG} 2>/dev/null | tail -1")
    m=re.search(r"BUILD_DONE_RC=(-?\d+)", o)
    return m.group(1) if m else None
hb("build slice start")
if done_rc() is None and not build_running():
    hb("no build running and no done-marker: launching detached build")
    run(f"nohup bash -c 'nice -n 10 cmake --build ~/htbuild -j8 >> {RUNLOG} 2>&1; echo BUILD_DONE_RC=$? >> {RUNLOG}' >/dev/null 2>&1 &")
    time.sleep(10)
elif done_rc() is None:
    hb(f"build already running (pids: {build_running()}); monitoring")
t0=time.time()
last=""
while time.time()-t0 < 6200:
    d=done_rc()
    if d is not None:
        out(f"BUILD_DONE_RC={d}")
        if d != "0":
            rc,o=run(f"grep -n -m1 'error:' {RUNLOG}; n=$(grep -n -m1 'error:' {RUNLOG} | cut -d: -f1); if [ -n \"$n\" ]; then sed -n \"$((n>30?n-30:1)),$((n+4))p\" {RUNLOG}; fi; echo ===FAILED-TARGETS===; grep -E 'Error [0-9]|FAILED' {RUNLOG} | head -8")
            out(o[-5000:])
        else:
            rc,o=run(f"tail -5 {RUNLOG}")
            out(o[-800:])
        break
    p=progress()
    if p != last:
        hb(f"progress: {p}")
        last=p
    time.sleep(60)
else:
    out(f"SLICE_END still building; progress: {progress()}")
out("[done] htbuild-buildslice")
