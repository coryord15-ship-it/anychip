#!/usr/bin/env python3
"""Lane2 job04c: rocSPARSE cells (idx5, idx6) with API fix from job04b:
ROCm 7.2.4 rocsparse_scsrmv takes 14 args incl. rocsparse_mat_info.
Patches sparse.cpp in place, rebuilds, runs both archs, grades."""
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
flip(5,"running","Job hunt-libs-04c: rocSPARSE SpMV with 7.2.4 mat_info signature, gfx1010.")
src=open(f"{D}/sparse.cpp").read()
src=src.replace("rocsparse_mat_descr descr; st=rocsparse_create_mat_descr(&descr);",
 "rocsparse_mat_descr descr; st=rocsparse_create_mat_descr(&descr); rocsparse_mat_info info; rocsparse_create_mat_info(&info);")
src=src.replace("descr,dval,drow,dcol,dx,&BETA,dy","descr,dval,drow,dcol,info,dx,&BETA,dy")
open(f"{D}/sparse.cpp","w").write(src)
out("patched: "+str("rocsparse_create_mat_info" in src and ",info,dx," in src))
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o sparse sparse.cpp -L/opt/rocm/lib -lrocsparse 2>&1 | tail -4")
out(o[-600:]); out(f"build rc={rc} exists={os.path.exists(D+'/sparse')}")
results={}
for dev,want,idx,arch in [(1,"5700",5,"gfx1010"),(0,"9070",6,"gfx1201")]:
    if dev==0:
        flip(5,"done" if results.get(5,{}).get("ok") else "failed",results.get(5,{}).get("note","see job04c"))
        flip(6,"running","Job hunt-libs-04c: rocSPARSE SpMV on gfx1201.")
    if not os.path.exists(f"{D}/sparse"):
        results[idx]={"ok":False,"note":f"rocSPARSE {arch}: caller BUILD FAILED (after mat_info fix) - see job04c."}; continue
    dd=f"{D}/sprun{dev}"; run(f"mkdir -p {dd} && cp {D}/spdata/*.bin {D}/spdata/meta.txt {dd}/")
    env={"TENSILE_AUTO_GSU_ALGO":"1"} if dev==0 else None
    rc,o=run(f"cd {D} && timeout 240 ./sparse {dev} '{want}' {dd}",timeout=300,env=env)
    out(f"SPARSE dev{dev} ({arch}) rc={rc}\n{o}")
    if rc==-9:
        results[idx]={"ok":False,"note":f"rocSPARSE {arch}: HANG - caller subprocess timed out at 240s."}; continue
    if rc!=0 or "CALLER DONE" not in o:
        last=o.strip().splitlines()[-1][:140] if o.strip() else ""
        results[idx]={"ok":False,"note":f"rocSPARSE {arch}: RUNS-BUT-FAILS rc={rc} ({last}) - verbatim in record."}; continue
    rc2,o2=run(f"python3 {D}/grade_sparse.py {dd}",timeout=120)
    out(f"GRADE {arch}: {o2.strip()[:300]}")
    rel=None
    for tok in o2.split():
        if tok.startswith("SPMV_REL="): rel=float(tok.split("=")[1])
    ok = rel is not None and rel<1e-4
    results[idx]={"ok":ok,"note":f"rocSPARSE {arch}: {'PRESENT+RUNS+CORRECT' if ok else 'PRESENT+RUNS+WRONG'} - CSR SpMV 256x256 nnz=2048 vs numpy dense matvec (FP64) rel err {rel}."}
flip(6,"done" if results.get(6,{}).get("ok") else "failed",results.get(6,{}).get("note","see job04c"))
out(f"SPARSE-RESULTS {results}")
out("JOB04C DONE")
