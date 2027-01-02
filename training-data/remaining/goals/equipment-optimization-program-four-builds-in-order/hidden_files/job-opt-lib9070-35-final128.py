#!/usr/bin/env python3
import os, re, statistics, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def run(cmd, timeout=900, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -1, str(ex)
rc,o=run("/usr/bin/python3 ~/bake32.py 128 4096 4096 46237 2>&1"); out("RESTORE "+o[:200])
ARMS={"stock":{"TENSILE_AUTO_GSU_ALGO":"1"},
      "override":{"TENSILE_AUTO_GSU_ALGO":"1","HIPBLASLT_TENSILE_LIBPATH":"~/hipblaslt-override/library"},
      "ours":{"TENSILE_AUTO_GSU_ALGO":"1","LD_LIBRARY_PATH":"~/hipblaslt-gfx1201-install/lib"}}
def once(arm):
    rc,o=run("~/joe-link/gap-probe/proof1201 128 4096 4096 2>/dev/null | grep PROOF", env=ARMS[arm])
    mid=re.search(r"defaultId=([0-9a-f]+)", o); mtf=re.search(r"defaultTF=([0-9.]+)", o)
    return (mid.group(1)[:8] if mid else None, float(mtf.group(1)) if mtf else None)
data={a:{"ids":[],"tf":[]} for a in ARMS}
for r in range(6):
    order=["stock","override","ours"] if r%2==0 else ["ours","override","stock"]
    for arm in order:
        i,t=once(arm); data[arm]["ids"].append(i); data[arm]["tf"].append(t)
for a in ARMS:
    tf=[x for x in data[a]["tf"] if x]
    out(f"PROOF-AB128 {a}: median={statistics.median(tf) if tf else None} ids={sorted(set(x for x in data[a]['ids'] if x))} raw={[round(x,1) for x in tf]}")
out("[done] opt-lib9070-35-final128")
