#!/usr/bin/env python3
import os, subprocess, time, json, re
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def flip(idx, state, note):
    p="~/joe-link/opt-hollow-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1)
    except Exception as e: out(f"FLIP_ERR {e}")
LOG="~/hollow-libs/miopen-build.log"
out("[hb] miopen build chunk start (streaming)")
logf=open(LOG,"a")
p=subprocess.Popen("nice -n 10 cmake --build ~/miopen-gfx1010-build -j8 ", shell=True, stdout=logf, stderr=subprocess.STDOUT)
t0=time.time(); rc=None
while True:
    rc=p.poll()
    if rc is not None: break
    if time.time()-t0>6400:
        p.terminate(); rc="TIMEOUT6400"; break
    time.sleep(55)
    try:
        tail=open(LOG).read()[-3000:]
        pcts=re.findall(r"\[\s*(\d+)%\]", tail)
        out(f"[hb] {time.strftime('%H:%M:%S')} miopen build pct={pcts[-1] if pcts else '?'} elapsed={int(time.time()-t0)}s")
    except Exception as e:
        out(f"[hb] {time.strftime('%H:%M:%S')} miopen build running elapsed={int(time.time()-t0)}s ({e})")
logf.close()
out(f"BUILD_RC={rc}")
tail=open(LOG).read()[-2000:] if os.path.exists(LOG) else ""
out("LOG_TAIL "+tail)
if rc==0:
    r=subprocess.run("cmake --install ~/miopen-gfx1010-build >> "+LOG+" 2>&1; echo INST_RC=$?; ls ~/miopen-gfx1010-install/lib/ | head; du -sh ~/miopen-gfx1010-install", shell=True, capture_output=True, text=True, timeout=1200)
    out("INSTALL "+((r.stdout or "")+(r.stderr or ""))[:1500])
    flip(7,"done","MIOpen built+installed to ~/miopen-gfx1010-install (HIPCONV=OFF; log ~/hollow-libs/miopen-build.log)")
    out("[done] miopen-build-complete")
else:
    flip(7,"running","MIOpen build in progress (incremental; resubmit continues) - log ~/hollow-libs/miopen-build.log")
    out("[done] miopen-build-chunk-incomplete")
