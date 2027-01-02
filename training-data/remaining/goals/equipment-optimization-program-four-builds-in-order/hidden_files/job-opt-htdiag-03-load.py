#!/usr/bin/env python3
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=600, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
W="~/htdiag"
run(f"mkdir -p {W}")
src=r'''
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
int main(int argc,char**argv){ printf("MAIN_START\n"); fflush(stdout);
  hipDeviceProp_t p; auto e=hipGetDeviceProperties(&p,0); printf("DEV0 %s arch=%s getdev=%d\n",p.name,p.gcnArchName,(int)e); fflush(stdout);
  const char* path = argc>1? argv[1] : "/opt/rocm/lib/libhiptensor.so";
  printf("DLOPEN_PATH %s\n", path); fflush(stdout);
  void* h=dlopen(path, RTLD_NOW); printf("DLOPEN_RET %p err=%s\n",h,dlerror()); fflush(stdout);
  if(h){ auto sym=dlsym(h,"hiptensorCreate"); printf("SYM %p\n",sym); fflush(stdout);
    if(sym){ typedef int (*createFn)(void**); auto fn=(createFn)sym; void* handle=nullptr; int st=fn(&handle); printf("CREATE st=%d handle=%p\n",st,handle); fflush(stdout);} }
  printf("MAIN_END\n"); return 0; }
'''
open(f"{W}/htload2.cpp","w").write(src)
rc,o=run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036 -o {W}/htload2 {W}/htload2.cpp -ldl 2>&1 | tail -2; ls -la {W}/htload2 2>&1|head -1")
out("BUILD "+o[-400:])
DEVS=[("0","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("1","gfx1010",{}),("2","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for vis,arch,extra in DEVS:
    env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
    rc,o=run(f"timeout 120 {W}/htload2; echo RUN_RC=$?", timeout=180, env=env)
    out(f"=== RUN {arch} ===\n"+o.strip()[-800:])
hb("LD_DEBUG attribution on gfx1201: which lib init runs last before exit")
env={"HIP_VISIBLE_DEVICES":"0","TENSILE_AUTO_GSU_ALGO":"1","LD_DEBUG":"libs,files","LD_DEBUG_OUTPUT":f"{W}/lddbg"}
rc,o=run(f"timeout 120 {W}/htload2 >/dev/null 2>&1; echo RUN_RC=$?; ls {W}/lddbg.* 2>/dev/null | head -2; grep -h 'calling init' {W}/lddbg.* 2>/dev/null | tail -6; echo ===LASTLIBS===; grep -h 'calling init' {W}/lddbg.* 2>/dev/null | wc -l", timeout=180, env=env)
out(o[-1800:])
hb("dependency-alone probes: dlopen each NEEDED lib of libhiptensor on gfx1201")
rc,o=run(f"objdump -p /opt/rocm/lib/libhiptensor.so | grep NEEDED")
out("NEEDED:\n"+o[-1200:])
rc,o=run(f"for l in $(objdump -p /opt/rocm/lib/libhiptensor.so | awk '/NEEDED/{{print $2}}'); do p=$(find /opt/rocm/lib -maxdepth 1 -name \"$l\" | head -1); if [ -n \"$p\" ]; then echo \"DEP $p\"; fi; done")
deps=[l.split("DEP ",1)[1].strip() for l in o.splitlines() if l.startswith("DEP ")]
out("DEP PATHS: "+" | ".join(deps))
for p in deps:
    env={"HIP_VISIBLE_DEVICES":"0","TENSILE_AUTO_GSU_ALGO":"1"}
    rc,o=run(f"timeout 60 {W}/htload2 {p}; echo RUN_RC=$?", timeout=120, env=env)
    tail=o.strip().replace("\n"," / ")[-300:]
    out(f"DEP-RUN {p}: {tail}")
out("[done] htdiag-load")
