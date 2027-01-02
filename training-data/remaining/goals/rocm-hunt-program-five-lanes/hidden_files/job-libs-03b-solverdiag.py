#!/usr/bin/env python3
"""Lane2 job03b: hipSOLVER diagnostics.
1. GPU canary on gfx1010 (post-crash discipline).
2. Re-grade gfx1201 Cholesky bins with fixed grader (tril-masked recon).
3. Raw inventory for librocsolver (objdump raw head + section list).
4. Staged hipsolver probe (flushed prints per stage) on gfx1010 + gfx1201 control:
   locates the gfx1010 segfault stage."""
import json, os, subprocess, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS","8")
D="~/hunt-libs"; os.makedirs(D,exist_ok=True)
PH="~/joe-link/hunt-libs-phases.json"
def out(s=""): print(s,flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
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
flip(3,"running","Job hunt-libs-03b: canary + staged hipSOLVER probe to locate gfx1010 segfault; gfx1201 re-grade with fixed grader.")
# canary
CAN=r'''
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(float* x){int i=threadIdx.x; x[i]=x[i]*2.0f+1.0f;}
int main(int argc,char**argv){int dev=atoi(argv[1]); hipSetDevice(dev); hipDeviceProp_t p; hipGetDeviceProperties(&p,dev);
 printf("CANARY DEVICE %s arch=%s\n",p.name,p.gcnArchName); fflush(stdout);
 float h[256]; for(int i=0;i<256;i++) h[i]=i; float* d; hipMalloc(&d,256*4); hipMemcpy(d,h,256*4,hipMemcpyHostToDevice);
 k<<<1,256>>>(d); auto e=hipDeviceSynchronize(); printf("canary sync err=%s\n",hipGetErrorString(e)); fflush(stdout);
 hipMemcpy(h,d,256*4,hipMemcpyDeviceToHost); int bad=0; for(int i=0;i<256;i++) if(h[i]!=2.0f*i+1.0f) bad++;
 printf("CANARY BAD=%d %s\n",bad,bad==0?"PASS":"FAIL"); fflush(stdout); return bad?4:0;}
'''
open(f"{D}/canary.cpp","w").write(CAN)
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o canary canary.cpp 2>&1 | tail -3")
out(f"canary build rc={rc} {o[-300:]}")
rc,o=run(f"cd {D} && timeout 120 ./canary 1",timeout=180)
out(f"CANARY gfx1010 rc={rc}\n{o}")
# fixed re-grade of gfx1201 bins
GRADE=r'''
import numpy as np, sys
d=sys.argv[1]
A=np.fromfile(d+"/in_spd.bin",dtype=np.float32).reshape(64,64).T
L=np.linalg.cholesky(A)
outm=np.fromfile(d+"/out_chol.bin",dtype=np.float32).reshape(64,64)
Ld=np.tril(outm.T)
err=float(np.max(np.abs(Ld-L))); scale=float(np.max(np.abs(L)))
recon=float(np.max(np.abs(Ld@Ld.T-A)))/float(np.max(np.abs(A)))
print(f"GRADE2 CHOL_REL={err/scale:.3e} RECON_REL={recon:.3e}")
'''
open(f"{D}/grade_solver2.py","w").write(GRADE)
rc2,o2=run(f"python3 {D}/grade_solver2.py {D}/srun0",timeout=120)
out(f"REGRADE gfx1201: {o2.strip()[:300]}")
rel=None;rrel=None
for tok in o2.split():
    if tok.startswith("CHOL_REL="): rel=float(tok.split("=")[1])
    if tok.startswith("RECON_REL="): rrel=float(tok.split("=")[1])
if rel is not None and rel<1e-4 and rrel<1e-4:
    flip(4,"done",f"hipSOLVER gfx1201: PRESENT+RUNS+CORRECT - Cholesky 64x64 SPD vs numpy factor rel err {rel:.2e}, tril-masked L*L^T recon rel err {rrel:.2e} (job03b fixed grader; job03 recon used unmasked upper triangle).")
    out("gfx1201 verdict CORRECT (fixed grader)")
# raw inventory librocsolver
rc,o=run("/opt/rocm/llvm/bin/llvm-objdump --offloading /opt/rocm/lib/librocsolver.so.0.7.70204 2>&1 | head -15; echo ===SECTIONS; /opt/rocm/llvm/bin/llvm-objdump -h /opt/rocm/lib/librocsolver.so.0.7.70204 2>&1 | grep -iE 'fatbin|hip|text' | head; echo ===FIND; find /opt/rocm -iname '*rocsolver*' 2>/dev/null | head; ls /opt/rocm/lib/ | grep -iE 'solver|sparse'",timeout=600)
out("ROCSOLVER RAW INVENTORY:\n"+o[:2500])
# staged probe
PROBE=r'''
#include <hip/hip_runtime.h>
#include <hipsolver/hipsolver.h>
#include <cstdio>
#include <cstring>
#include <string>
#define STAGE(x) do{printf("STAGE %s\n",x); fflush(stdout);}while(0)
int main(int argc,char**argv){
 int dev=atoi(argv[1]); const char* want=argv[2];
 STAGE("setdevice"); auto e=hipSetDevice(dev); printf("setdevice err=%s\n",hipGetErrorString(e)); fflush(stdout);
 hipDeviceProp_t p; hipGetDeviceProperties(&p,dev);
 printf("DEVICE %s arch=%s\n",p.name,p.gcnArchName); fflush(stdout);
 if(std::string(p.name).find(want)==std::string::npos){printf("ABORT name mismatch\n");return 3;}
 const int N=64;
 float* A=new float[N*N]; for(int i=0;i<N*N;i++) A[i]=0.0f; for(int i=0;i<N;i++) A[i*N+i]=2.0f;
 float* dA; e=hipMalloc(&dA,N*N*4); printf("malloc err=%s\n",hipGetErrorString(e)); fflush(stdout);
 hipMemcpy(dA,A,N*N*4,hipMemcpyHostToDevice);
 STAGE("create"); hipsolverHandle_t h; auto st=hipsolverDnCreate(&h); printf("CREATE st=%d\n",(int)st); fflush(stdout); if(st!=HIPSOLVER_STATUS_SUCCESS) return 6;
 STAGE("bufsize"); int lwork=0; st=hipsolverDnSpotrf_bufferSize(h,HIPBLAS_FILL_MODE_LOWER,N,dA,N,&lwork); printf("BUFSIZE st=%d lwork=%d\n",(int)st,lwork); fflush(stdout); if(st!=HIPSOLVER_STATUS_SUCCESS) return 7;
 float* dwork; hipMalloc(&dwork,(lwork>0?lwork:1)*4); int* dinfo; hipMalloc(&dinfo,4);
 STAGE("spotrf"); st=hipsolverDnSpotrf(h,HIPBLAS_FILL_MODE_LOWER,N,dA,N,dwork,lwork,dinfo);
 e=hipDeviceSynchronize(); printf("SPOTRF st=%d sync=%s\n",(int)st,hipGetErrorString(e)); fflush(stdout); if(st!=HIPSOLVER_STATUS_SUCCESS) return 8;
 int info=999; hipMemcpy(&info,dinfo,4,hipMemcpyDeviceToHost); printf("DEVINFO=%d\n",info); fflush(stdout);
 STAGE("done"); printf("PROBE DONE\n"); fflush(stdout); return 0;
}
'''
open(f"{D}/sprobe.cpp","w").write(PROBE)
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o sprobe sprobe.cpp -L/opt/rocm/lib -lhipsolver -lrocsolver -lhipblas -lrocblas 2>&1 | tail -3")
out(f"sprobe build rc={rc} exists={os.path.exists(D+'/sprobe')} {o[-300:]}")
probe={}
for dev,want,arch in [(1,"5700","gfx1010"),(0,"9070","gfx1201")]:
    env={"TENSILE_AUTO_GSU_ALGO":"1"} if dev==0 else None
    rc,o=run(f"cd {D} && timeout 240 ./sprobe {dev} '{want}'",timeout=300,env=env)
    out(f"SPROBE dev{dev} ({arch}) rc={rc}\n{o}")
    probe[arch]=(rc,o)
rc1,o1=probe.get("gfx1010",(None,""))
if rc1==0 and "PROBE DONE" in o1:
    flip(3,"done","hipSOLVER gfx1010: staged probe (job03b) PASSED all stages (create/bufsize/Spotrf DEVINFO in job output) - but job03 full caller segfaulted; discrepancy under investigation in record (probe used diagonal SPD, job03 random SPD).")
else:
    # find last stage printed
    stages=[l for l in o1.splitlines() if l.startswith("STAGE") or "DEVICE" in l or "CREATE" in l or "BUFSIZE" in l or "SPOTRF" in l]
    last=stages[-1][:120] if stages else "no stage output"
    flip(3,"failed",f"hipSOLVER gfx1010: RUNS-BUT-FAILS - segfault rc={rc1}; staged probe last marker: {last}. Verbatim output in record.")
out("JOB03B DONE")
