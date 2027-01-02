#!/usr/bin/env python3
"""Lane2 job03: hipSOLVER on gfx1010 (idx3) + gfx1201 (idx4).
Deep inventory librocsolver/libhipsolver + Cholesky (hipsolverDnSpotrf) caller,
64x64 SPD, graded vs numpy.linalg.cholesky (system python3 subprocess)."""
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
flip(3,"running","Job hunt-libs-03: hipSOLVER deep inventory + Cholesky caller on gfx1010.")
for so in ["librocsolver.so.0.7.70204","libhipsolver.so.1.0.70204"]:
    p=f"/opt/rocm/lib/{so}"
    rc,o=run(f"/opt/rocm/llvm/bin/llvm-objdump --offloading '{p}' 2>&1 | grep -oE 'gfx[0-9a-z]+' | sort | uniq -c",timeout=900)
    out(f"OBJDUMP-OFFLOADING {so} rc={rc}:\n{o[:1200]}")
    rc,o=run(f"/opt/rocm/bin/roc-obj-ls '{p}' 2>/dev/null | grep -oE 'gfx[0-9a-z]+' | sort | uniq -c; echo roc-obj-ls-rc-done",timeout=900)
    out(f"ROC-OBJ-LS {so}:\n{o[:1200]}")
SRC=r'''
#include <hip/hip_runtime.h>
#include <hipsolver/hipsolver.h>
#include <cstdio>
#include <cstring>
#include <string>
#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("HIPERR %s\n",hipGetErrorString(e)); return 5;}}while(0)
int main(int argc,char**argv){
 int dev=atoi(argv[1]); const char* want=argv[2]; const char* dir=argv[3];
 CK(hipSetDevice(dev)); hipDeviceProp_t p; CK(hipGetDeviceProperties(&p,dev));
 printf("DEVICE %s arch=%s\n",p.name,p.gcnArchName);
 if(std::string(p.name).find(want)==std::string::npos){printf("ABORT name mismatch want=%s\n",want);return 3;}
 const int N=64;
 // SPD: A = M*M^T + N*I, column-major storage filled from row-major math (symmetric anyway)
 float* M=new float[N*N]; unsigned s=424242u; auto rnd=[&](){s^=s<<13;s^=s>>17;s^=s<<5;return (float)(s%2000)/1000.0f-1.0f;};
 for(int i=0;i<N*N;i++) M[i]=rnd();
 float* A=new float[N*N];
 for(int i=0;i<N;i++) for(int j=0;j<N;j++){ double acc=(i==j)?(double)N:0.0; for(int k=0;k<N;k++) acc+=(double)M[i*N+k]*M[j*N+k]; A[j*N+i]=(float)acc; }
 char path[512]; snprintf(path,512,"%s/in_spd.bin",dir); FILE* f=fopen(path,"wb"); fwrite(A,4,N*N,f); fclose(f);
 float* dA; CK(hipMalloc(&dA,N*N*4)); CK(hipMemcpy(dA,A,N*N*4,hipMemcpyHostToDevice));
 hipsolverHandle_t h; auto st=hipsolverDnCreate(&h); printf("CREATE st=%d\n",(int)st); if(st!=HIPSOLVER_STATUS_SUCCESS) return 6;
 int lwork=0; st=hipsolverDnSpotrf_bufferSize(h,HIPBLAS_FILL_MODE_LOWER,N,dA,N,&lwork);
 printf("BUFSIZE st=%d lwork=%d\n",(int)st,lwork); if(st!=HIPSOLVER_STATUS_SUCCESS) return 7;
 float* dwork; CK(hipMalloc(&dwork,(lwork>0?lwork:1)*4));
 int* dinfo; CK(hipMalloc(&dinfo,4));
 st=hipsolverDnSpotrf(h,HIPBLAS_FILL_MODE_LOWER,N,dA,N,dwork,lwork,dinfo);
 CK(hipDeviceSynchronize()); printf("SPOTRF st=%d\n",(int)st); if(st!=HIPSOLVER_STATUS_SUCCESS) return 8;
 int info=999; CK(hipMemcpy(&info,dinfo,4,hipMemcpyDeviceToHost)); printf("DEVINFO=%d\n",info);
 float* outA=new float[N*N]; CK(hipMemcpy(outA,dA,N*N*4,hipMemcpyDeviceToHost));
 snprintf(path,512,"%s/out_chol.bin",dir); f=fopen(path,"wb"); fwrite(outA,4,N*N,f); fclose(f);
 printf("CALLER DONE\n"); return 0;
}
'''
open(f"{D}/solver.cpp","w").write(SRC)
hb("building hipsolver caller multi-arch")
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o solver solver.cpp -L/opt/rocm/lib -lhipsolver -lrocsolver -lhipblas -lrocblas 2>&1 | tail -5")
out(o[-800:]); out(f"build rc={rc} exists={os.path.exists(D+'/solver')}")
GRADE=r'''
import numpy as np, sys
d=sys.argv[1]
A=np.fromfile(d+"/in_spd.bin",dtype=np.float32).reshape(64,64).T  # undo col-major fill: A[i,j] stored at j*64+i; fromfile reshape gives stored[j,i]; transpose -> A
# caller wrote A[j*N+i] = Amath[i,j]; reading flat as (j,i) then .T yields Amath
L=np.linalg.cholesky(A)
out=np.fromfile(d+"/out_chol.bin",dtype=np.float32).reshape(64,64)  # flat index j*64+i = Lmath? device returns col-major L: element (i,j) at j*64+i
Ld=out.T
mask=np.tril(np.ones((64,64),bool))
err=float(np.max(np.abs(Ld[mask]-L[mask]))); scale=float(np.max(np.abs(L)))
recon=float(np.max(np.abs(Ld@Ld.T-A)))
print(f"GRADE CHOL_REL={err/scale:.3e} RECON_REL={recon/float(np.max(np.abs(A))):.3e}")
'''
open(f"{D}/grade_solver.py","w").write(GRADE)
results={}
for dev,want,idx,arch in [(1,"5700",3,"gfx1010"),(0,"9070",4,"gfx1201")]:
    if dev==0:
        flip(3,"done" if results.get(3,{}).get("ok") else "failed",results.get(3,{}).get("note","see job03"))
        flip(4,"running","Job hunt-libs-03: hipSOLVER Cholesky caller on gfx1201.")
    if not os.path.exists(f"{D}/solver"):
        results[idx]={"ok":False,"note":f"hipSOLVER {arch}: caller BUILD FAILED - see job03 output."}; continue
    os.makedirs(f"{D}/srun{dev}",exist_ok=True)
    env={"TENSILE_AUTO_GSU_ALGO":"1"} if dev==0 else None
    rc,o=run(f"cd {D} && timeout 240 ./solver {dev} '{want}' {D}/srun{dev}",timeout=300,env=env)
    out(f"SOLVER dev{dev} ({arch}) rc={rc}\n{o}")
    if rc==-9:
        results[idx]={"ok":False,"note":f"hipSOLVER {arch}: HANG - caller subprocess timed out at 240s."}; continue
    if rc!=0 or "CALLER DONE" not in o:
        last=o.strip().splitlines()[-1][:140] if o.strip() else ""
        results[idx]={"ok":False,"note":f"hipSOLVER {arch}: RUNS-BUT-FAILS rc={rc} ({last}) - verbatim in record."}; continue
    rc2,o2=run(f"python3 {D}/grade_solver.py {D}/srun{dev}",timeout=120)
    out(f"GRADE {arch}: rc={rc2} {o2.strip()[:400]}")
    rel=None; rrel=None
    for tok in o2.split():
        if tok.startswith("CHOL_REL="): rel=float(tok.split("=")[1])
        if tok.startswith("RECON_REL="): rrel=float(tok.split("=")[1])
    ok = rel is not None and rel<1e-4 and rrel<1e-4
    results[idx]={"ok":ok,"note":f"hipSOLVER {arch}: {'PRESENT+RUNS+CORRECT' if ok else 'PRESENT+RUNS+WRONG'} - Cholesky 64x64 SPD vs numpy: factor rel err {rel}, L*L^T recon rel err {rrel}."}
flip(4,"done" if results.get(4,{}).get("ok") else "failed",results.get(4,{}).get("note","see job03"))
out(f"SOLVER-RESULTS {results}")
out("JOB03 DONE")
