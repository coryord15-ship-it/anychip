#!/usr/bin/env python3
"""Lane2 job04: rocSPARSE on gfx1010 (idx5) + gfx1201 (idx6).
Inventory: librocsparse sections + offload-bundler target list attempt
(also retried for librocsolver from job03b). Caller: rocsparse_scsrmv CSR
256x256 ~8 nnz/row, alpha=1.25 beta=-0.5, graded vs numpy dense matvec."""
import json, os, subprocess, time, struct, random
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
flip(5,"running","Job hunt-libs-04: rocSPARSE inventory + CSR SpMV caller on gfx1010.")
for so in ["librocsparse.so.1.0.70204","librocsolver.so.0.7.70204"]:
    p=f"/opt/rocm/lib/{so}"
    rc,o=run(f"/opt/rocm/llvm/bin/llvm-objdump -h '{p}' 2>&1 | grep -iE 'fatbin|hip' ; echo ===BUNDLER; /opt/rocm/llvm/bin/clang-offload-bundler --list --type=o --inputs='{p}' 2>&1 | head -40; echo ===OBJDUMP; /opt/rocm/llvm/bin/llvm-objdump --offloading '{p}' 2>&1 | head -6",timeout=900)
    out(f"INVENTORY {so}:\n{o[:2500]}")
# generate CSR (pure python, job interpreter)
random.seed(20261214)
M=N=256
rowptr=[0]; colind=[]; vals=[]
for i in range(M):
    cols=sorted(random.sample(range(N),8))
    for c in cols:
        colind.append(c); vals.append(random.uniform(-1,1))
    rowptr.append(len(colind))
NNZ=len(vals)
x=[random.uniform(-1,1) for _ in range(N)]
y0=[random.uniform(-1,1) for _ in range(M)]
ALPHA=1.25; BETA=-0.5
os.makedirs(f"{D}/spdata",exist_ok=True)
def wf(name,fmt,data):
    with open(f"{D}/spdata/{name}","wb") as f: f.write(struct.pack(fmt*len(data),*data))
wf("rowptr.bin","i",rowptr); wf("colind.bin","i",colind); wf("vals.bin","f",vals)
wf("x.bin","f",x); wf("y0.bin","f",y0)
with open(f"{D}/spdata/meta.txt","w") as f: f.write(f"{M} {N} {NNZ} {ALPHA} {BETA}\n")
out(f"CSR generated M={M} N={N} NNZ={NNZ}")
SRC=r'''
#include <hip/hip_runtime.h>
#include <rocsparse/rocsparse.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("HIPERR %s\n",hipGetErrorString(e)); return 5;}}while(0)
template<typename T> std::vector<T> rd(const char* dir,const char* name,int n){ std::vector<T> v(n); char p[512]; snprintf(p,512,"%s/%s",dir,name); FILE* f=fopen(p,"rb"); if(!f){printf("NOFILE %s\n",p);} else { size_t r=fread(v.data(),sizeof(T),n,f); (void)r; fclose(f);} return v; }
int main(int argc,char**argv){
 int dev=atoi(argv[1]); const char* want=argv[2]; const char* dir=argv[3];
 CK(hipSetDevice(dev)); hipDeviceProp_t p; CK(hipGetDeviceProperties(&p,dev));
 printf("DEVICE %s arch=%s\n",p.name,p.gcnArchName); fflush(stdout);
 if(std::string(p.name).find(want)==std::string::npos){printf("ABORT name mismatch want=%s\n",want);return 3;}
 char mp[512]; snprintf(mp,512,"%s/meta.txt",dir); FILE* mf=fopen(mp,"r"); int M,N,NNZ; float ALPHA,BETA;
 if(fscanf(mf,"%d %d %d %f %f",&M,&N,&NNZ,&ALPHA,&BETA)!=5){printf("METAFAIL\n");return 4;} fclose(mf);
 auto rowptr=rd<int>(dir,"rowptr.bin",M+1); auto colind=rd<int>(dir,"colind.bin",NNZ);
 auto vals=rd<float>(dir,"vals.bin",NNZ); auto x=rd<float>(dir,"x.bin",N); auto y=rd<float>(dir,"y0.bin",M);
 int *drow,*dcol; float *dval,*dx,*dy;
 CK(hipMalloc(&drow,(M+1)*4)); CK(hipMalloc(&dcol,NNZ*4)); CK(hipMalloc(&dval,NNZ*4)); CK(hipMalloc(&dx,N*4)); CK(hipMalloc(&dy,M*4));
 CK(hipMemcpy(drow,rowptr.data(),(M+1)*4,hipMemcpyHostToDevice)); CK(hipMemcpy(dcol,colind.data(),NNZ*4,hipMemcpyHostToDevice));
 CK(hipMemcpy(dval,vals.data(),NNZ*4,hipMemcpyHostToDevice)); CK(hipMemcpy(dx,x.data(),N*4,hipMemcpyHostToDevice)); CK(hipMemcpy(dy,y.data(),M*4,hipMemcpyHostToDevice));
 rocsparse_handle h; auto st=rocsparse_create_handle(&h); printf("CREATE st=%d\n",(int)st); fflush(stdout); if(st!=rocsparse_status_success) return 6;
 rocsparse_mat_descr descr; st=rocsparse_create_mat_descr(&descr); printf("DESCR st=%d\n",(int)st); fflush(stdout); if(st!=rocsparse_status_success) return 7;
 st=rocsparse_scsrmv(h,rocsparse_operation_none,M,N,NNZ,&ALPHA,descr,dval,drow,dcol,dx,&BETA,dy);
 auto e=hipDeviceSynchronize(); printf("CSRMV st=%d sync=%s\n",(int)st,hipGetErrorString(e)); fflush(stdout); if(st!=rocsparse_status_success) return 8;
 CK(hipMemcpy(y.data(),dy,M*4,hipMemcpyDeviceToHost));
 char op[512]; snprintf(op,512,"%s/y.bin",dir); FILE* f=fopen(op,"wb"); fwrite(y.data(),4,M,f); fclose(f);
 printf("CALLER DONE\n"); fflush(stdout); return 0;
}
'''
open(f"{D}/sparse.cpp","w").write(SRC)
hb("building rocsparse caller multi-arch")
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o sparse sparse.cpp -L/opt/rocm/lib -lrocsparse 2>&1 | tail -5")
out(o[-800:]); out(f"build rc={rc} exists={os.path.exists(D+'/sparse')}")
GRADE=r'''
import numpy as np, sys, struct
d=sys.argv[1]
M,N,NNZ,ALPHA,BETA=open(d+"/meta.txt").read().split(); M=int(M);N=int(N);NNZ=int(NNZ);ALPHA=float(ALPHA);BETA=float(BETA)
rowptr=np.fromfile(d+"/rowptr.bin",dtype=np.int32); colind=np.fromfile(d+"/colind.bin",dtype=np.int32)
vals=np.fromfile(d+"/vals.bin",dtype=np.float32); x=np.fromfile(d+"/x.bin",dtype=np.float32); y0=np.fromfile(d+"/y0.bin",dtype=np.float32)
A=np.zeros((M,N),dtype=np.float64)
for i in range(M):
    for k in range(rowptr[i],rowptr[i+1]): A[i,colind[k]]+=vals[k]
ref=ALPHA*(A@x.astype(np.float64))+BETA*y0
y=np.fromfile(d+"/y.bin",dtype=np.float32)
err=float(np.max(np.abs(y-ref))); scale=float(np.max(np.abs(ref)))
print(f"GRADE SPMV_REL={err/scale:.3e}")
'''
open(f"{D}/grade_sparse.py","w").write(GRADE)
results={}
for dev,want,idx,arch in [(1,"5700",5,"gfx1010"),(0,"9070",6,"gfx1201")]:
    if dev==0:
        flip(5,"done" if results.get(5,{}).get("ok") else "failed",results.get(5,{}).get("note","see job04"))
        flip(6,"running","Job hunt-libs-04: rocSPARSE CSR SpMV caller on gfx1201.")
    if not os.path.exists(f"{D}/sparse"):
        results[idx]={"ok":False,"note":f"rocSPARSE {arch}: caller BUILD FAILED - see job04."}; continue
    # per-device data dir copy (shared inputs, own y.bin)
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
    results[idx]={"ok":ok,"note":f"rocSPARSE {arch}: {'PRESENT+RUNS+CORRECT' if ok else 'PRESENT+RUNS+WRONG'} - CSR SpMV 256x256 nnz={NNZ} vs numpy dense matvec rel err {rel}."}
flip(6,"done" if results.get(6,{}).get("ok") else "failed",results.get(6,{}).get("note","see job04"))
out(f"SPARSE-RESULTS {results}")
out("JOB04 DONE")
