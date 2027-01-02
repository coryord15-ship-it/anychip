#!/usr/bin/env python3
import json, os, re, statistics, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=900, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -1, str(ex)
rc,o=run("/usr/bin/python3 ~/bake32.py 128 4096 4096 46193 2>&1"); out(o[:400])
OURS={"LD_LIBRARY_PATH":"~/hipblaslt-gfx1201-install/lib","TENSILE_AUTO_GSU_ALGO":"1"}
rc,o=run("~/ltbench1201 bench 128 4096 4096 N 20 2>/dev/null | grep -E 'PICK|BENCH'", env=OURS); out("PICKVERIFY "+o.replace("\n"," | ")[:250])
rc,o=run("~/ltbench1201 grade 128 4096 4096 N 2>/dev/null | grep -E 'PICK|GRADE'", env=OURS); out("GRADE "+o.replace("\n"," | ")[:250])
ARMS={"stock":{"TENSILE_AUTO_GSU_ALGO":"1"},
      "override":{"TENSILE_AUTO_GSU_ALGO":"1","HIPBLASLT_TENSILE_LIBPATH":"~/hipblaslt-override/library"},
      "ours":OURS}
def once(arm):
    rc,o=run("~/ltbench1201 bench 128 4096 4096 N 20 2>/dev/null | grep -E 'PICK|BENCH'", env=ARMS[arm])
    mid=re.search(r"PICK id=([0-9a-f]+)", o); mtf=re.search(r"TF=([0-9.]+)", o)
    return (mid.group(1)[:8] if mid else None, float(mtf.group(1)) if mtf else None)
data={a:{"ids":[],"tf":[]} for a in ARMS}
for r in range(8):
    order=["stock","override","ours"] if r%2==0 else ["ours","override","stock"]
    for arm in order:
        i,t=once(arm); data[arm]["ids"].append(i); data[arm]["tf"].append(t)
for a in ARMS:
    tf=[x for x in data[a]["tf"] if x]
    out(f"AB128 {a}: median={statistics.median(tf)} ids={sorted(set(x for x in data[a]['ids'] if x))} raw={[round(x,1) for x in tf]}")
out("[done] opt-lib9070-34-fix128")
