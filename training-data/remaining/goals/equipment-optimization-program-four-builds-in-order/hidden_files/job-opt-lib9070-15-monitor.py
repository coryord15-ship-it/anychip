#!/usr/bin/env python3
import os, subprocess, time
os.nice(10)
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=60):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "")+(r.stderr or "")
    except Exception as e: return str(e)
t0=time.time()
while time.time()-t0 < 5700:
    if os.path.exists("~/hipblaslt-gfx1201-build.done"):
        out("BUILD_DONE_FILE "+open("~/hipblaslt-gfx1201-build.done").read().strip()); break
    o=run("du -sh ~/hipblaslt-1201-build/Tensile 2>/dev/null | cut -f1; find ~/hipblaslt-1201-build/Tensile/build_tmp -name '*.o' 2>/dev/null | wc -l; pgrep -c amdclang++ 2>/dev/null || echo 0")
    parts=o.strip().split("\n")
    hb(f"tensile_size={parts[0] if parts else '?'} objects={parts[1] if len(parts)>1 else '?'} clang_procs={parts[2] if len(parts)>2 else '?'}")
    time.sleep(50)
else:
    out("MONITOR_WINDOW_END build still running")
out(run("tail -3 ~/hipblaslt-gfx1201-build.log")[:600])
out("[done] opt-lib9070-15-monitor")
