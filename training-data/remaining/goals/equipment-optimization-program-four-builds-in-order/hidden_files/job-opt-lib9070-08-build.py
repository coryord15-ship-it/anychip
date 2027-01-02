#!/usr/bin/env python3
import json, os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(path, idx, state, note):
    try:
        d=json.load(open(path)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(path,"w"), indent=1); out(f"FLIP OK [{idx}] {state}")
    except Exception as e: out(f"FLIP FAIL {e}")
flip("~/joe-link/opt-lib9070-phases.json", 1, "done", "Source pinned: worktree ~/src/rocm-libraries-1201lt @ a834f960 (pristine pin), configured gfx1201-only, prefix ~/hipblaslt-gfx1201-install, CFG_RC=0.")
flip("~/joe-link/opt-lib9070-phases.json", 2, "running", "From-source hipBLASLt gfx1201 build running (~/hipblaslt-1201-build).")
LOG="~/hipblaslt-gfx1201-build.log"
hb("build start (resumable)")
t0=time.time()
try:
    r=subprocess.run(f"nice -n 10 cmake --build ~/hipblaslt-1201-build -j8 >> {LOG} 2>&1; echo BUILD_RC=$?",
                     shell=True, capture_output=True, text=True, timeout=6400)
    o=(r.stdout or "")+(r.stderr or "")
except subprocess.TimeoutExpired:
    o="BUILD_TIMEOUT_STILL_RUNNING_OR_KILLED"
out("BUILD "+o.strip()[-300:])
try:
    txt=open(LOG).read(); lines=txt.strip().split("\n")
    pct=[l for l in lines if "%]" in l]
    out("LOG_LAST_PCT "+(pct[-1] if pct else "none")); out("LOG_TAIL "+"\n".join(lines[-6:])[-1800:])
    out(f"ELAPSED_MIN={round((time.time()-t0)/60,1)}")
except Exception as e: out(f"LOGREAD {e}")
out("[done] opt-lib9070-08-build")
