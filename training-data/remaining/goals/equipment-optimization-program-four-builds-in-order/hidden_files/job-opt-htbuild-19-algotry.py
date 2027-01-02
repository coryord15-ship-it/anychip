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
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash", env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
SRC=r'''
#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hiptensor/hiptensor.h>
#define CKH(x) do{hipError_t e=(x); if(e){printf("HIP_FAIL %s\n",hipGetErrorString(e)); return 2;}}while(0)
int main(int argc,char**argv){
  int dev=0; CKH(hipSetDevice(dev));
  hipDeviceProp_t p; CKH(hipGetDeviceProperties(&p,dev));
  printf("DEV %s arch=%s\n", p.name, p.gcnArchName);
  hiptensorHandle_t handle; hiptensorStatus_t st=hiptensorCreate(&handle);
  printf("ST create=%d\n",(int)st); if(st) return 3;
  const int64_t M=128,N=128,K=128;
  int64_t lA[2]={K,M}, sA[2]={1,K}, lB[2]={N,K}, sB[2]={1,N}, lD[2]={N,M}, sD[2]={1,N};
  int32_t mA[2]={0,1}, mB[2]={1,2}, mD[2]={0,2};
  hiptensorTensorDescriptor_t dA,dB,dC,dD;
  printf("ST dA=%d\n",(int)hiptensorCreateTensorDescriptor(handle,&dA,2,lA,sA,HIPTENSOR_R_16F,16));
  printf("ST dB=%d\n",(int)hiptensorCreateTensorDescriptor(handle,&dB,2,lB,sB,HIPTENSOR_R_16F,16));
  printf("ST dC=%d\n",(int)hiptensorCreateTensorDescriptor(handle,&dC,2,lD,sD,HIPTENSOR_R_16F,16));
  printf("ST dD=%d\n",(int)hiptensorCreateTensorDescriptor(handle,&dD,2,lD,sD,HIPTENSOR_R_16F,16));
  hiptensorOperationDescriptor_t op;
  st=hiptensorCreateContraction(handle,&op,dA,mA,HIPTENSOR_OP_IDENTITY,dB,mB,HIPTENSOR_OP_IDENTITY,dC,mD,HIPTENSOR_OP_IDENTITY,dD,mD,HIPTENSOR_COMPUTE_DESC_16F);
  printf("ST createContraction=%d\n",(int)st); if(st) return 4;
  struct V{const char* name; hiptensorAlgo_t algo; hiptensorJitMode_t jit;};
  V vs[]={{"DEFAULT_algo-1_jitNONE",HIPTENSOR_ALGO_DEFAULT,HIPTENSOR_JIT_MODE_NONE},
          {"ACTOR_CRITIC_-8_jitNONE",HIPTENSOR_ALGO_ACTOR_CRITIC,HIPTENSOR_JIT_MODE_NONE},
          {"DEFAULT_PATIENT_-6_jitNONE",HIPTENSOR_ALGO_DEFAULT_PATIENT,HIPTENSOR_JIT_MODE_NONE},
          {"DEFAULT_algo-1_jitDEFAULT",HIPTENSOR_ALGO_DEFAULT,HIPTENSOR_JIT_MODE_DEFAULT}};
  for(auto&v:vs){
    hiptensorPlanPreference_t pref;
    st=hiptensorCreatePlanPreference(handle,&pref,v.algo,v.jit);
    if(st){printf("VAR %s pref_st=%d\n",v.name,(int)st); continue;}
    hiptensorPlan_t plan=nullptr;
    st=hiptensorCreatePlan(handle,&plan,op,pref,268435456ULL);
    printf("VAR %s createPlan_st=%d plan=%p\n",v.name,(int)st,(void*)plan);
    if(st==0){ printf("WINNER %s\n", v.name); return 0; }
    hiptensorDestroyPlanPreference(pref);
  }
  printf("NO_VARIANT_PLANNED\n");
  return 5;
}
'''
open("/tmp/x","w").write(SRC)
hb("write plan-variant probe")
rc,o=run("cp /tmp/x ~/htprobe/planvar.cpp; wc -l ~/htprobe/planvar.cpp")
out(o[-300:])
SIDE="~/hiptensor-gfx1201-1036-install"
rc,o=run(f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -I{SIDE}/include -o ~/htprobe/planvar ~/htprobe/planvar.cpp -L{SIDE}/lib -lhiptensor -Wl,-rpath,{SIDE}/lib 2>&1 | head -8; ls -la ~/htprobe/planvar 2>/dev/null && echo BIN_OK", timeout=600)
out(o[-600:])
hb("run variants on gfx1201")
rc,o=run("~/htprobe/planvar", timeout=900, env={"HIP_VISIBLE_DEVICES":"0"})
out(f"RC={rc}\n"+o[-2500:])
out("[done] htbuild-algotry")
