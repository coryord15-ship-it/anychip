#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(idx, state, note):
    p="~/joe-link/opt-hollow-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1)
    except Exception as e: out(f"FLIP_ERR {e}")
def run(cmd, timeout=600):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e: return -9, f"TIMEOUT/ERR {e}"
hb("rocrand grade start")
flip(2,"running","rocRAND grade running")
rc,o=run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
out("PWR "+o.replace("\n"," | "))
SRC=r'''
#include <hip/hip_runtime.h>
#include <rocrand/rocrand.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
int main(int argc,char**argv){
  int ord=atoi(argv[1]); const char* sub=argv[2]; const char* outdir=argv[3];
  hipError_t he=hipSetDevice(ord); if(he!=hipSuccess){printf("SETDEV_FAIL %s\n",hipGetErrorString(he));return 2;}
  hipDeviceProp_t p; hipGetDeviceProperties(&p,ord);
  printf("DEVICE %s arch=%s\n",p.name,p.gcnArchName); fflush(stdout);
  if(!strstr(p.name,sub)){printf("NAME_ASSERT_FAIL want %s\n",sub);return 3;}
  const size_t N=1<<20; float* d=nullptr; hipMalloc(&d,N*sizeof(float));
  rocrand_generator g; rocrand_status st;
  st=rocrand_create_generator(&g,ROCRAND_RNG_PSEUDO_DEFAULT); printf("CREATE st=%d\n",(int)st); fflush(stdout);
  st=rocrand_set_seed(g,12345ULL); printf("SEED st=%d\n",(int)st); fflush(stdout);
  st=rocrand_generate_uniform(g,d,N); printf("UNIFORM st=%d\n",(int)st); fflush(stdout);
  if(hipDeviceSynchronize()!=hipSuccess){printf("SYNC_FAIL\n");return 4;}
  float* h=(float*)malloc(N*sizeof(float)); hipMemcpy(h,d,N*sizeof(float),hipMemcpyDeviceToHost);
  char path[512]; snprintf(path,sizeof path,"%s/uniform.bin",outdir); FILE* f=fopen(path,"wb"); fwrite(h,sizeof(float),N,f); fclose(f);
  st=rocrand_generate_normal(g,d,N,0.0f,1.0f); printf("NORMAL st=%d\n",(int)st); fflush(stdout);
  if(hipDeviceSynchronize()!=hipSuccess){printf("SYNC_FAIL2\n");return 4;}
  hipMemcpy(h,d,N*sizeof(float),hipMemcpyDeviceToHost);
  snprintf(path,sizeof path,"%s/normal.bin",outdir); f=fopen(path,"wb"); fwrite(h,sizeof(float),N,f); fclose(f);
  printf("WROTE %s\n",outdir); return 0;
}
'''
GRADER=r'''
import numpy as np, sys, math
d=sys.argv[1]
u=np.fromfile(d+"/uniform.bin",dtype=np.float32); n=np.fromfile(d+"/normal.bin",dtype=np.float32)
def ks(x, cdf):
    xs=np.sort(x); N=len(xs); c=cdf(xs); i=np.arange(1,N+1)
    return max(np.max(i/N-c), np.max(c-(i-1)/N))
from math import erf, sqrt
ucdf=lambda x: np.clip(x,0,1)
ncdf=lambda x: 0.5*(1+np.vectorize(erf)(x/sqrt(2)))
print(f"UNIFORM n={len(u)} mean={u.mean():.5f} var={u.var():.5f} target_var={1/12:.5f} min={u.min():.6f} max={u.max():.6f} KS={ks(u,ucdf):.5f} lag1={np.corrcoef(u[:-1],u[1:])[0,1]:.5f}")
sub=n[::5]
print(f"NORMAL n={len(n)} mean={n.mean():.5f} var={n.var():.5f} KS_sub={ks(sub,ncdf):.5f} lag1={np.corrcoef(n[:-1],n[1:])[0,1]:.5f}")
ok = abs(u.mean()-0.5)<0.002 and abs(u.var()-1/12)<0.001 and u.min()>=0 and u.max()<1.0 and ks(u,ucdf)<0.0016 and abs(n.mean())<0.005 and abs(n.var()-1)<0.01 and ks(sub,ncdf)<0.0036
print("GRADE", "PASS" if ok else "FAIL")
'''
run("mkdir -p ~/hollow-libs/grade-rocrand")
open("~/hollow-libs/grade-rocrand/rand.cpp","w").write(SRC)
open("~/hollow-libs/grade-rocrand/grade.py","w").write(GRADER)
PRE="~/rocrand-gfx1010-install"
rc,o=run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 -I{PRE}/include -o ~/hollow-libs/grade-rocrand/rand ~/hollow-libs/grade-rocrand/rand.cpp -L{PRE}/lib -lrocrand -Wl,-rpath,{PRE}/lib 2>&1; echo COMPILE_RC=$?", timeout=300)
out("COMPILE "+o[:2000])
rc,o=run("ls -la ~/hollow-libs/grade-rocrand/; timeout 120 ~/hollow-libs/grade-rocrand/rand 1 5700 ~/hollow-libs/grade-rocrand; echo RUN_RC=$?", timeout=200)
out("RUN "+o[:2000])
rc,o=run("python3 ~/hollow-libs/grade-rocrand/grade.py ~/hollow-libs/grade-rocrand", timeout=300)
out("GRADE_OUT "+o[:2000])
passed = "GRADE PASS" in o
flip(2, "done" if passed else "failed", ("rocRAND grade PASS: "+o.strip().replace("\n"," ")[:400]) if passed else "rocRAND grade not passed - see record")
out("[done] rocrand-grade "+("PASS" if passed else "FAIL"))
