#!/usr/bin/env python3
"""Lane2 job04d: rocSPARSE gfx1010 segfault localization + strings-based
target inventory for the big libs (objdump bundle extraction is blocked by
'Permission denied'). Staged probe: print after every step."""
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
for fn in ["0000:07:00.0","0000:07:00.1"]:
    p=f"/sys/bus/pci/devices/{fn}/power/control"
    rc,o=run(f"cat {p}"); out(f"POWER {fn} control={o.strip()}")
    if o.strip()!="on": run(f"echo on | sudo tee {p}")
flip(5,"running","Job hunt-libs-04d: staged rocSPARSE probe on gfx1010 + strings target inventory for solver/sparse/miopen/rocrand libs.")
rc,o=run(f"cd {D} && timeout 120 ./canary 1",timeout=180)
out(f"CANARY gfx1010 rc={rc}\n{o}")
for so in ["librocsparse.so.1.0.70204","librocsolver.so.0.7.70204","libMIOpen.so.1.0.70204","librocrand.so.1.1.70204","librocfft.so.0.1.70204"]:
    rc,o=run(f"strings -a /opt/rocm/lib/{so} | grep -oE 'gfx[0-9]{{3,4}}[a-z]?' | sort | uniq -c | sort -rn | head -25",timeout=900)
    out(f"STRINGS-TARGETS {so}:\n{o}")
PROBE=r'''
#include <hip/hip_runtime.h>
#include <rocsparse/rocsparse.h>
#include <cstdio>
#include <cstring>
#include <string>
#define STAGE(x) do{printf("STAGE %s\n",x); fflush(stdout);}while(0)
int main(int argc,char**argv){
 int dev=atoi(argv[1]); const char* want=argv[2];
 STAGE("setdevice"); hipSetDevice(dev); hipDeviceProp_t p; hipGetDeviceProperties(&p,dev);
 printf("DEVICE %s arch=%s\n",p.name,p.gcnArchName); fflush(stdout);
 if(std::string(p.name).find(want)==std::string::npos){printf("ABORT name mismatch\n");return 3;}
 const int M=4,N=4,NNZ=4;
 int rowptr[5]={0,1,2,3,4}; int colind[4]={0,1,2,3}; float vals[4]={1,2,3,4}; float x[4]={1,1,1,1}; float y[4]={0,0,0,0};
 int *drow,*dcol; float *dval,*dx,*dy;
 STAGE("malloc"); hipMalloc(&drow,20); hipMalloc(&dcol,16); hipMalloc(&dval,16); hipMalloc(&dx,16); hipMalloc(&dy,16);
 STAGE("memcpy"); hipMemcpy(drow,rowptr,20,hipMemcpyHostToDevice); hipMemcpy(dcol,colind,16,hipMemcpyHostToDevice);
 hipMemcpy(dval,vals,16,hipMemcpyHostToDevice); hipMemcpy(dx,x,16,hipMemcpyHostToDevice); hipMemcpy(dy,y,16,hipMemcpyHostToDevice);
 auto e=hipDeviceSynchronize(); printf("precreate sync=%s\n",hipGetErrorString(e)); fflush(stdout);
 STAGE("create_handle"); rocsparse_handle h; auto st=rocsparse_create_handle(&h); printf("CREATE st=%d\n",(int)st); fflush(stdout); if(st!=rocsparse_status_success) return 6;
 STAGE("create_descr"); rocsparse_mat_descr descr; st=rocsparse_create_mat_descr(&descr); rocsparse_mat_info info; rocsparse_create_mat_info(&info); printf("DESCR st=%d\n",(int)st); fflush(stdout);
 float alpha=1.0f,beta=0.0f;
 STAGE("csrmv"); st=rocsparse_scsrmv(h,rocsparse_operation_none,M,N,NNZ,&alpha,descr,dval,drow,dcol,info,dx,&beta,dy);
 e=hipDeviceSynchronize(); printf("CSRMV st=%d sync=%s\n",(int)st,hipGetErrorString(e)); fflush(stdout); if(st!=rocsparse_status_success) return 8;
 hipMemcpy(y,dy,16,hipMemcpyDeviceToHost); printf("Y=%g %g %g %g (want 1 2 3 4)\n",y[0],y[1],y[2],y[3]); fflush(stdout);
 STAGE("done"); printf("PROBE DONE\n"); fflush(stdout); return 0;
}
'''
open(f"{D}/spprobe.cpp","w").write(PROBE)
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o spprobe spprobe.cpp -L/opt/rocm/lib -lrocsparse 2>&1 | tail -3")
out(f"spprobe build rc={rc} exists={os.path.exists(D+'/spprobe')} {o[-200:]}")
rc,o=run(f"cd {D} && timeout 240 ./spprobe 1 '5700'",timeout=300)
out(f"SPPROBE gfx1010 rc={rc}\n{o}")
if rc==0 and "PROBE DONE" in o:
    flip(5,"failed","rocSPARSE gfx1010: tiny 4x4 staged probe PASSED (job04d) but the 256x256 caller segfaulted (job04c) - size/path-dependent failure; both outputs verbatim in record. Verdict stays RUNS-BUT-FAILS for the representative call.")
else:
    stages=[l for l in o.splitlines() if l.startswith("STAGE") or "CREATE" in l or "CSRMV" in l or "DEVICE" in l]
    last=stages[-1][:120] if stages else "no stage output"
    flip(5,"failed",f"rocSPARSE gfx1010: RUNS-BUT-FAILS - segfault rc={rc} in staged probe; last marker: {last}. Verbatim in record.")
out("JOB04D DONE")
