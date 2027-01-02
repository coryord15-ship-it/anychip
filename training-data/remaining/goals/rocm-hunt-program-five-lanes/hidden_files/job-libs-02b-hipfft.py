#!/usr/bin/env python3
"""Lane2 job02b: hipFFT cells (steps idx1, idx2) - rerun of job02 with grading
via system python3 subprocess (the agent's own python has no numpy).
Caller binary already built by job02 at ~/hunt-libs/fft.
Also inventories /opt/rocm/lib/rocfft/1.0.36 (kernel cache dir)."""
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
def run(cmd,timeout=600,env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout,env=e)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
for fn in ["0000:07:00.0","0000:07:00.1"]:
    p=f"/sys/bus/pci/devices/{fn}/power/control"
    rc,o=run(f"cat {p}"); out(f"POWER {fn} control={o.strip()}")
    if o.strip()!="on": run(f"echo on | sudo tee {p}")
rc,o=run("find /opt/rocm/lib/rocfft -type f | head -40; echo ---; find /opt/rocm/lib/rocfft -type f | wc -l; find /opt/rocm/lib/rocfft -iname '*gfx1010*' -o -iname '*gfx1201*' | head")
out("ROCFFT CACHE DIR:\n"+o[:2500])
out(f"caller exists={os.path.exists(D+'/fft')}")
GRADE=r'''
import numpy as np, sys
d=sys.argv[1]
xin=np.fromfile(d+"/in_c2c.bin",dtype=np.float32).view(np.complex64)
xout=np.fromfile(d+"/out_c2c.bin",dtype=np.float32).view(np.complex64)
ref=np.fft.fft(xin); err=float(np.max(np.abs(xout-ref))); scale=float(np.max(np.abs(ref)))
rin=np.fromfile(d+"/in_r2c.bin",dtype=np.float32)
rout=np.fromfile(d+"/out_r2c.bin",dtype=np.float32).view(np.complex64)
rref=np.fft.rfft(rin); rerr=float(np.max(np.abs(rout-rref))); rscale=float(np.max(np.abs(rref)))
print(f"GRADE C2C_REL={err/scale:.3e} R2C_REL={rerr/rscale:.3e}")
'''
open(f"{D}/grade_fft.py","w").write(GRADE)
flip(1,"running","Job hunt-libs-02b: hipFFT caller on gfx1010 (binary built in job02; grading via system python3/numpy).")
results={}
for dev,want,idx,arch in [(1,"5700",1,"gfx1010"),(0,"9070",2,"gfx1201")]:
    if dev==0:
        flip(1, "done" if results.get(1,{}).get("ok") else "failed", results.get(1,{}).get("note","see job02b"))
        flip(2,"running","Job hunt-libs-02b: hipFFT caller on gfx1201.")
    os.makedirs(f"{D}/run{dev}",exist_ok=True)
    env={"TENSILE_AUTO_GSU_ALGO":"1"} if dev==0 else None
    rc,o=run(f"cd {D} && timeout 240 ./fft {dev} '{want}' {D}/run{dev}",timeout=300,env=env)
    out(f"FFT dev{dev} ({arch}) rc={rc}\n{o}")
    if rc==-9:
        results[idx]={"ok":False,"note":f"hipFFT {arch}: HANG - caller subprocess timed out at 240s."}
        continue
    if rc!=0 or "CALLER DONE" not in o:
        last=o.strip().splitlines()[-1][:140] if o.strip() else ""
        results[idx]={"ok":False,"note":f"hipFFT {arch}: RUNS-BUT-FAILS rc={rc} ({last}) - verbatim in record."}
        continue
    rc2,o2=run(f"python3 {D}/grade_fft.py {D}/run{dev}",timeout=120)
    out(f"GRADE {arch}: rc={rc2} {o2.strip()}")
    rel=None
    try:
        for tok in o2.split():
            if tok.startswith("C2C_REL="): rel=float(tok.split("=")[1])
            if tok.startswith("R2C_REL="): rrel=float(tok.split("=")[1])
    except Exception as e: out(f"parse exc {e}")
    ok = rel is not None and rel<1e-4 and rrel<1e-4
    results[idx]={"ok":ok,"note":f"hipFFT {arch}: {'PRESENT+RUNS+CORRECT' if ok else 'PRESENT+RUNS+WRONG'} vs numpy - C2C rel err {rel:.2e}, R2C rel err {rrel:.2e} (N=1024). librocfft code objects: gfx1201 present, gfx1010 absent from roc-obj-ls list (job02)."}
flip(2, "done" if results.get(2,{}).get("ok") else "failed", results.get(2,{}).get("note","see job02b"))
out(f"FFT-RESULTS {results}")
out("JOB02B DONE")
