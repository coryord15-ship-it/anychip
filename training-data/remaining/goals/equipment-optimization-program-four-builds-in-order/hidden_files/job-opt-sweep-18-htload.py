#!/usr/bin/env python3
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
W="~/sweep/c2"
src=r'''
#include <cstdio>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
int main(){ printf("MAIN_START\n"); fflush(stdout);
  hipDeviceProp_t p; hipGetDeviceProperties(&p,0); printf("DEV0 %s arch=%s\n",p.name,p.gcnArchName); fflush(stdout);
  void* h=dlopen("/opt/rocm/lib/libhiptensor.so", RTLD_NOW); printf("DLOPEN %p err=%s\n",h,dlerror()); fflush(stdout);
  if(h){ auto sym=dlsym(h,"hiptensorCreate"); printf("SYM %p\n",sym); fflush(stdout);
    typedef int (*createFn)(void**); auto fn=(createFn)sym; void* handle=nullptr; int st=fn(&handle); printf("CREATE st=%d handle=%p\n",st,handle); fflush(stdout); }
  printf("MAIN_END\n"); return 0; }
'''
open(f"{W}/htload.cpp","w").write(src)
rc,o=run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -o {W}/htload {W}/htload.cpp -ldl 2>&1 | tail -2; echo RC=$?; ls -la {W}/htload 2>&1|head -1")
out("BUILD "+o[-500:])
for vis,arch,extra in [("0","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("1","gfx1010",{}),("2","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]:
    env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
    rc,o=run(f"timeout 120 {W}/htload; echo RUN_RC=$?", timeout=180, env=env)
    out(f"RUN htload {arch}: {o.strip()[-900:]}")
out("[done] htload")
