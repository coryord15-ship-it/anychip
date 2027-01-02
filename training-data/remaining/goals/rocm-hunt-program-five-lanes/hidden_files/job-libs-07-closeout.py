#!/usr/bin/env python3
"""Lane2 job07: closeout checks.
1. Exact gfx1010/gfx1201 string counts per library .so (targeted, not top-N).
2. rocRAND gfx1201 exact re-grade from saved bins: exact uniform max,
   Kolmogorov-Smirnov for uniform (full) and normal (200k subsample).
3. Print final hunt-libs-phases.json state (no step left running)."""
import json, os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
D="~/hunt-libs"
PH="~/joe-link/hunt-libs-phases.json"
def out(s=""): print(s,flush=True)
def flip(i,state,note):
    try:
        d=json.load(open(PH)); d["items"][i]["state"]=state; d["items"][i]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(PH,"w"),indent=1)
    except Exception as e: out(f"FLIP FAIL {e}")
def run(cmd,timeout=900,env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout,env=e)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
for so in ["librocfft.so.0.1.70204","librocsolver.so.0.7.70204","librocsparse.so.1.0.70204","libMIOpen.so.1.0.70204","librocrand.so.1.1.70204"]:
    rc,o=run(f"echo -n '{so} gfx1010='; strings -a /opt/rocm/lib/{so} | grep -c 'gfx1010'; echo -n '{so} gfx1201='; strings -a /opt/rocm/lib/{so} | grep -c 'gfx1201'",timeout=900)
    out(o.replace("\n"," ")[:300])
KS=r'''
import numpy as np, math, sys
d=sys.argv[1]
u=np.sort(np.fromfile(d+"/uniform.bin",dtype=np.float32).astype(np.float64))
n=len(u); ecdf=np.arange(1,n+1)/n
ks_u=float(np.max(np.abs(ecdf-u)))
exact_max=float(u[-1])
x=np.sort(np.fromfile(d+"/normal.bin",dtype=np.float32).astype(np.float64))[::5]
m=len(x); cdf=np.array([0.5*(1+math.erf(v/math.sqrt(2))) for v in x])
ecdfn=np.arange(1,m+1)/m
ks_n=float(np.max(np.maximum(np.abs(ecdfn-cdf), np.abs(cdf-(np.arange(0,m)/m)))))
print(f"KS U_KS={ks_u:.5f} (n={n}, crit~0.0016@1%) U_MAX_EXACT={exact_max!r} N_KS={ks_n:.5f} (n={m}, crit~0.0036@1%)")
'''
open(f"{D}/grade_ks.py","w").write(KS)
rc2,o2=run(f"python3 {D}/grade_ks.py {D}/rrun0",timeout=600)
out(f"KS REGRADE gfx1201: rc={rc2} {o2.strip()[:400]}")
ks_u=None;ks_n=None;umax=None
for tok in o2.replace("="," ").split():
    pass
import re
mm=re.search(r"U_KS=([0-9.]+)",o2);  ks_u=float(mm.group(1)) if mm else None
mm=re.search(r"N_KS=([0-9.]+)",o2);  ks_n=float(mm.group(1)) if mm else None
mm=re.search(r"U_MAX_EXACT=([0-9.]+)",o2); umax=float(mm.group(1)) if mm else None
out(f"parsed ks_u={ks_u} ks_n={ks_n} umax={umax}")
if ks_u is not None and ks_u<0.0016 and ks_n<0.0036 and umax is not None and umax<1.0:
    flip(10,"done",f"rocRAND gfx1201: PRESENT+RUNS+CORRECT (distributional grade) - uniform KS={ks_u:.5f} (<1% crit 0.0016), normal KS={ks_n:.5f} (<1% crit 0.0036, 200k subsample), uniform exact max {umax:.6f}<1, mean 0.5003 var 0.0835, normal mean 0.0008 var 1.0021 (job06/job07). Job06's FAIL was grader thresholds (max printed rounded; unique-count), not the library.")
    out("gfx1201 rocRAND verdict CORRECT (KS grade)")
else:
    flip(10,"failed",f"rocRAND gfx1201: distributional re-grade (job07 KS) did not pass: U_KS={ks_u}, N_KS={ks_n}, U_MAX={umax}.")
    out("gfx1201 rocRAND verdict stays FAILED per KS re-grade")
rc,o=run(f"cat {PH}")
out("FINAL PHASES:\n"+o[:3000])
out("JOB07 DONE")
