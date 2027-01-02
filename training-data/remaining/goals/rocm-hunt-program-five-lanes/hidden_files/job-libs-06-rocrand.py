#!/usr/bin/env python3
"""Lane2 job06: rocRAND on gfx1010 (idx9) + gfx1201 (idx10).
Host API: ROCRAND_RNG_PSEUDO_DEFAULT, seed 12345; 2^20 uniform floats +
2^20 normal(0,1) floats. Grade is DISTRIBUTIONAL (no exact CPU twin):
mean/var within tolerance, range sane, no degenerate repeats, lag-1
correlation ~0 - computed by system python3/numpy."""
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
flip(9,"running","Job hunt-libs-06: rocRAND uniform+normal generation on gfx1010; distributional grade.")
SRC=r'''
#include <hip/hip_runtime.h>
#include <rocrand/rocrand.h>
#include <cstdio>
#include <cstring>
#include <string>
#define CK(x) do{auto e=(x); if(e!=hipSuccess){printf("HIPERR %s\n",hipGetErrorString(e)); fflush(stdout); return 5;}}while(0)
int main(int argc,char**argv){
 int dev=atoi(argv[1]); const char* want=argv[2]; const char* dir=argv[3];
 CK(hipSetDevice(dev)); hipDeviceProp_t p; CK(hipGetDeviceProperties(&p,dev));
 printf("DEVICE %s arch=%s\n",p.name,p.gcnArchName); fflush(stdout);
 if(std::string(p.name).find(want)==std::string::npos){printf("ABORT name mismatch want=%s\n",want);return 3;}
 const size_t N=(size_t)1<<20;
 float* d; CK(hipMalloc(&d,N*4));
 rocrand_generator gen; auto st=rocrand_create_generator(&gen,ROCRAND_RNG_PSEUDO_DEFAULT);
 printf("CREATE st=%d\n",(int)st); fflush(stdout); if(st!=ROCRAND_STATUS_SUCCESS) return 6;
 st=rocrand_set_seed(gen,12345ULL); printf("SEED st=%d\n",(int)st); fflush(stdout);
 st=rocrand_generate_uniform(gen,d,N); auto e=hipDeviceSynchronize();
 printf("UNIFORM st=%d sync=%s\n",(int)st,hipGetErrorString(e)); fflush(stdout); if(st!=ROCRAND_STATUS_SUCCESS) return 7;
 float* h=new float[N]; CK(hipMemcpy(h,d,N*4,hipMemcpyDeviceToHost));
 char path[512]; snprintf(path,512,"%s/uniform.bin",dir); FILE* f=fopen(path,"wb"); fwrite(h,4,N,f); fclose(f);
 st=rocrand_generate_normal(gen,d,N,0.0f,1.0f); e=hipDeviceSynchronize();
 printf("NORMAL st=%d sync=%s\n",(int)st,hipGetErrorString(e)); fflush(stdout); if(st!=ROCRAND_STATUS_SUCCESS) return 8;
 CK(hipMemcpy(h,d,N*4,hipMemcpyDeviceToHost));
 snprintf(path,512,"%s/normal.bin",dir); f=fopen(path,"wb"); fwrite(h,4,N,f); fclose(f);
 printf("CALLER DONE\n"); fflush(stdout); return 0;
}
'''
open(f"{D}/rand.cpp","w").write(SRC)
hb("building rocrand caller multi-arch")
rc,o=run(f"cd {D} && hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 -o rand rand.cpp -L/opt/rocm/lib -lrocrand 2>&1 | grep -E 'error:' -A2 | head; ls {D}/rand 2>/dev/null")
out(o[-500:]); out(f"exists={os.path.exists(D+'/rand')}")
GRADE=r'''
import numpy as np, sys
d=sys.argv[1]
u=np.fromfile(d+"/uniform.bin",dtype=np.float32)
n=np.fromfile(d+"/normal.bin",dtype=np.float32)
um,uv=float(u.mean()),float(u.var()); nm,nv=float(n.mean()),float(n.var())
uu=len(np.unique(u)); nu=len(np.unique(n))
lag1u=float(np.corrcoef(u[:-1],u[1:])[0,1]); lag1n=float(np.corrcoef(n[:-1],n[1:])[0,1])
ok = abs(um-0.5)<0.002 and abs(uv-1/12)<0.001 and u.min()>=0.0 and u.max()<1.0 and uu>0.99*len(u) \
     and abs(nm)<0.005 and abs(nv-1.0)<0.01 and nu>0.99*len(n) and abs(lag1u)<0.01 and abs(lag1n)<0.01
print(f"GRADE RAND {'PASS' if ok else 'FAIL'} U mean={um:.4f} var={uv:.4f} min={u.min():.4f} max={u.max():.4f} uniq={uu} lag1={lag1u:.4f} | N mean={nm:.4f} var={nv:.4f} uniq={nu} lag1={lag1n:.4f}")
'''
open(f"{D}/grade_rand.py","w").write(GRADE)
results={}
for dev,want,idx,arch in [(1,"5700",9,"gfx1010"),(0,"9070",10,"gfx1201")]:
    if dev==0:
        flip(9,"done" if results.get(9,{}).get("ok") else "failed",results.get(9,{}).get("note","see job06"))
        flip(10,"running","Job hunt-libs-06: rocRAND generation on gfx1201.")
    if not os.path.exists(f"{D}/rand"):
        results[idx]={"ok":False,"note":f"rocRAND {arch}: caller BUILD FAILED - see job06."}; continue
    dd=f"{D}/rrun{dev}"; os.makedirs(dd,exist_ok=True)
    env={"TENSILE_AUTO_GSU_ALGO":"1"} if dev==0 else None
    rc,o=run(f"cd {D} && timeout 240 ./rand {dev} '{want}' {dd}",timeout=300,env=env)
    out(f"RAND dev{dev} ({arch}) rc={rc}\n{o}")
    if rc==-9:
        results[idx]={"ok":False,"note":f"rocRAND {arch}: HANG - caller subprocess timed out at 240s."}; continue
    if rc!=0 or "CALLER DONE" not in o:
        last=o.strip().splitlines()[-1][:140] if o.strip() else ""
        results[idx]={"ok":False,"note":f"rocRAND {arch}: RUNS-BUT-FAILS rc={rc} ({last}) - verbatim in record."}; continue
    rc2,o2=run(f"python3 {D}/grade_rand.py {dd}",timeout=300)
    out(f"GRADE {arch}: {o2.strip()[:500]}")
    ok="RAND PASS" in o2
    stats=o2.strip().replace("GRADE RAND PASS ","").replace("GRADE RAND FAIL ","")[:220]
    results[idx]={"ok":ok,"note":f"rocRAND {arch}: {'PRESENT+RUNS+CORRECT (distributional)' if ok else 'PRESENT+RUNS+WRONG (distributional)'} - {stats}"}
flip(10,"done" if results.get(10,{}).get("ok") else "failed",results.get(10,{}).get("note","see job06"))
out(f"RAND-RESULTS {results}")
out("JOB06 DONE")
