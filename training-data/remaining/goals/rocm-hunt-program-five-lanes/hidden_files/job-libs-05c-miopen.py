#!/usr/bin/env python3
"""Lane2 job05c: MIOpen cells (idx7, idx8) with header-true API (job05b):
miopenInitConvolutionDescriptor 8-arg, miopenGetConvolutionForwardOutputDim,
miopenFindConvolutionForwardAlgorithm (non-Ex)."""
import json, os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
D="~/hunt-libs"
PH="~/joe-link/hunt-libs-phases.json"
def out(s=""): print(s,flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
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
for fn in ["0000:07:00.0","0000:07:00.1"]:
    p=f"/sys/bus/pci/devices/{fn}/power/control"
    rc,o=run(f"cat {p}"); out(f"POWER {fn} control={o.strip()}")
    if o.strip()!="on": run(f"echo on | sudo tee {p}")
flip(7,"running","Job hunt-libs-05c: MIOpen tiny conv with 7.2.4 header-true API, gfx1010.")
src=open(f"{D}/miopen.cpp").read()
src=src.replace("MS(miopenInitConvolutionDescriptor(convDesc,miopenConvolution,miopenPaddingDefault,1,1,1,1,1,1,miopenFloat));",
                "MS(miopenInitConvolutionDescriptor(convDesc,miopenConvolution,1,1,1,1,1,1));")
src=src.replace("miopenGetConvolutionForwardOutputTensor","miopenGetConvolutionForwardOutputDim")
src=src.replace("miopenFindConvolutionForwardAlgorithmEx","miopenFindConvolutionForwardAlgorithm")
open(f"{D}/miopen.cpp","w").write(src)
out("patched: "+str("OutputDim" in src and "Algorithm(handle" in src))
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o miopen_c miopen.cpp -L/opt/rocm/lib -lMIOpen 2>&1 | grep -E 'error:' -A2 | head -20; ls -la {D}/miopen_c 2>/dev/null")
out(o[-900:]); out(f"exists={os.path.exists(D+'/miopen_c')}")
results={}
for dev,want,idx,arch in [(1,"5700",7,"gfx1010"),(0,"9070",8,"gfx1201")]:
    if dev==0:
        flip(7,"done" if results.get(7,{}).get("ok") else "failed",results.get(7,{}).get("note","see job05c"))
        flip(8,"running","Job hunt-libs-05c: MIOpen tiny conv on gfx1201.")
    if not os.path.exists(f"{D}/miopen_c"):
        results[idx]={"ok":False,"note":f"MIOpen {arch}: caller BUILD FAILED (after API fix) - see job05c."}; continue
    dd=f"{D}/mrun{dev}"; os.makedirs(dd,exist_ok=True)
    env={"TENSILE_AUTO_GSU_ALGO":"1"} if dev==0 else None
    hb(f"miopen caller dev{dev} start (timeout 600s)")
    rc,o=run(f"cd {D} && timeout 600 ./miopen_c {dev} '{want}' {dd}",timeout=700,env=env)
    out(f"MIOPEN dev{dev} ({arch}) rc={rc}\n{o[-2200:]}")
    if rc==-9:
        results[idx]={"ok":False,"note":f"MIOpen {arch}: HANG - caller subprocess timed out at 600s during find/forward."}; continue
    if rc!=0 or "CALLER DONE" not in o:
        last=o.strip().splitlines()[-1][:140] if o.strip() else ""
        results[idx]={"ok":False,"note":f"MIOpen {arch}: RUNS-BUT-FAILS rc={rc} ({last}) - verbatim in record."}; continue
    rc2,o2=run(f"python3 {D}/grade_miopen.py {dd}",timeout=300)
    out(f"GRADE {arch}: {o2.strip()[:300]}")
    rel=None
    for tok in o2.split():
        if tok.startswith("CONV_REL="): rel=float(tok.split("=")[1])
    ok = rel is not None and rel<1e-4
    results[idx]={"ok":ok,"note":f"MIOpen {arch}: {'PRESENT+RUNS+CORRECT' if ok else 'PRESENT+RUNS+WRONG'} - conv fwd 1x3x16x16 * 8x3x3x3 pad1 vs naive numpy (FP64) rel err {rel}."}
flip(8,"done" if results.get(8,{}).get("ok") else "failed",results.get(8,{}).get("note","see job05c"))
out(f"MIOPEN-RESULTS {results}")
out("JOB05C DONE")
