#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=900, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, executable="/bin/bash")
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
W="~/sweep/rem2"
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
rc,o=run(f"timeout 30 {W}/spmm --help 2>&1 | head -20; timeout 30 {W}/spmm -h 2>&1 | head -20")
out("SPMMUSAGE "+o[:1800])
CHIPS=[("1","gfx1010",{}),("0","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("2","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for vis,arch,extra in CHIPS:
    env={"HIP_VISIBLE_DEVICES":vis}; env.update(extra)
    rc,o=run(f"{W}/probe", timeout=60, env=env); out(f"PROBE spmm {arch}: {o.strip()[-140:]}")
    hb(f"run spmm {arch}")
    rc,o=run(f"timeout 240 {W}/spmm -m 128 -n 128 -k 128 2>&1 | tail -8; echo RUN_RC=${{PIPESTATUS[0]}}", timeout=300, env=env)
    out(f"RUN spmm {arch}: {o.strip()[-1200:]}")
# hiprand shim quick grade: reuse Lane2-style caller via hiprand generate
DEVSEL=r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
static int pick(const char* sub, const char* archsub){
  int n=0; hipGetDeviceCount(&n);
  for(int i=0;i<n;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i);
    if(strstr(p.name,sub) && strstr(p.gcnArchName,archsub)){ printf("DEVICE %s arch=%s ordinal=%d\n",p.name,p.gcnArchName,i); fflush(stdout); hipSetDevice(i); return i; } }
  printf("DEVICE_NOT_FOUND sub=%s arch=%s count=%d\n",sub,archsub,n); return -1; }
'''
hr = DEVSEL + r'''
#include <hiprand/hiprand.h>
#include <vector>
#include <cmath>
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  hiprandGenerator_t g; auto st=hiprandCreateGenerator(&g,HIPRAND_RNG_PSEUDO_DEFAULT); printf("CREATE st=%d\n",(int)st); fflush(stdout);
  st=hiprandSetPseudoRandomGeneratorSeed(g,12345ULL); printf("SEED st=%d\n",(int)st); fflush(stdout);
  const int N=1<<20; float* d; hipMalloc(&d,N*4);
  st=hiprandGenerateUniform(g,d,N); printf("GEN st=%d\n",(int)st); fflush(stdout);
  auto e=hipDeviceSynchronize(); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e));
  std::vector<float> h(N); hipMemcpy(h.data(),d,N*4,hipMemcpyDeviceToHost);
  double mean=0,var=0; for(float v:h) mean+=v; mean/=N; for(float v:h) var+=(v-mean)*(v-mean); var/=N;
  printf("HIPRAND mean=%.4f var=%.4f (targets 0.5 / 0.08333) VERDICT %s\n",mean,var,(fabs(mean-0.5)<0.002&&fabs(var-1.0/12)<0.002?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W}/hr.cpp","w").write(hr)
ARCH="--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036"
rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I/opt/rocm/include -o {W}/hr {W}/hr.cpp -L/opt/rocm/lib -lhiprand -lrocrand > {W}/hr-compile.log 2>&1; echo RC=$?; grep -E 'error:' {W}/hr-compile.log | head -3; ls -la {W}/hr 2>&1|head -1", timeout=900)
out("COMPILE hr: "+o[-700:])
for sub,arch,env in [("5700","gfx1010",{}),("9070","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]:
    hb(f"run hr {arch}")
    rc,o=run(f"timeout 120 {W}/hr '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=180, env=env)
    out(f"RUN hr {arch}: {o.strip()[-700:]}")
# CK attempt: compile a ck_tile host+device TU (tile engine header smoke) with timeout
ck=r'''
#include <ck_tile/core.hpp>
#include <ck_tile/host.hpp>
#include <cstdio>
int main(){ printf("CK_TILE headers compiled; tile=%d\n", (int)ck_tile::get_launch_parms(nullptr).grid_dim.x); return 0; }
'''
open(f"{W}/ck.cpp","w").write(ck)
hb("ck compile attempt")
rc,o=run(f"timeout 600 /opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I/opt/rocm/include -o {W}/ck {W}/ck.cpp > {W}/ck-compile.log 2>&1; echo RC=$?; grep -E 'error:' {W}/ck-compile.log | head -4; ls -la {W}/ck 2>&1|head -1", timeout=700)
out("COMPILE ck: "+o[-900:])
out("[done] remainder6")
