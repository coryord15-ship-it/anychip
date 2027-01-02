#!/usr/bin/env python3
import os, subprocess, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=900, env=None):
    e=dict(os.environ); e.update(env or {})
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash", env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
PH="~/joe-link/opt-hiptensor-phases.json"
def phase_update(fn):
    try:
        d=json.load(open(PH)); fn(d); json.dump(d, open(PH,"w"), indent=1)
    except Exception as ex: out(f"PHASE_UPDATE_ERR {ex}")
def set_item(d, prefix, state=None, note=None):
    for it in d["items"]:
        if it["name"].startswith(prefix):
            if state: it["state"]=state
            if note is not None: it["note"]=note
SIDE="~/hiptensor-gfx1201-1036-install"
hb("box phases: grade gfx1201 running (08c uses the arch-correct compute descriptors (16F/16BF admit gfx1201 per hip_device.cpp matrixCoreSupport; 32F does not))")
phase_update(lambda d: set_item(d,"Grade gfx1201","running","08b running (08b: CreateContraction returned ARCH_MISMATCH(8) under COMPUTE_DESC_32F — hip_device.cpp matrixCoreSupport admits gfx1201 only for 16F/16BF compute)"))
hb("CreateContraction declaration + jit enum (for the record)")
rc,o=run(f"sed -n '150,167p' {SIDE}/include/hiptensor/hiptensor.h; grep -n 'HIPTENSOR_JIT' {SIDE}/include/hiptensor/hiptensor_types.h | head -6")
out(o[-2200:])
SRC=r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hiptensor/hiptensor.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#define CKH(x) do{ hipError_t e=(x); if(e!=hipSuccess){ printf("HIP_ERR %s @%d\n", hipGetErrorString(e), __LINE__); return 3; } }while(0)
#define CKT(x) do{ hiptensorStatus_t s=(x); printf("ST %s = %d\n", #x, (int)s); if(s!=HIPTENSOR_STATUS_SUCCESS){ printf("HT_FAIL @%d\n", __LINE__); return 4; } }while(0)
static uint32_t lcg=12345;
static float frand(){ lcg=lcg*1664525u+1013904223u; return ((lcg>>8)&0xFFFFFF)/(float)0x1000000*2.0f-1.0f; }
int run_case(hiptensorHandle_t handle, hiptensorDataType_t dt, hiptensorComputeDescriptor_t comp, const char* tag){
  const int64_t M=128,N=128,K=128;
  const int32_t mM=0,mN=1,mK=2;
  int64_t lensA[2]={M,K}, strA[2]={K,1}; int32_t modeA[2]={mM,mK};
  int64_t lensB[2]={K,N}, strB[2]={N,1}; int32_t modeB[2]={mK,mN};
  int64_t lensD[2]={M,N}, strD[2]={N,1}; int32_t modeD[2]={mM,mN};
  hiptensorTensorDescriptor_t dA,dB,dC,dD;
  CKT(hiptensorCreateTensorDescriptor(handle,&dA,2,lensA,strA,dt,16));
  CKT(hiptensorCreateTensorDescriptor(handle,&dB,2,lensB,strB,dt,16));
  CKT(hiptensorCreateTensorDescriptor(handle,&dC,2,lensD,strD,dt,16));
  CKT(hiptensorCreateTensorDescriptor(handle,&dD,2,lensD,strD,dt,16));
  hiptensorOperationDescriptor_t op;
  CKT(hiptensorCreateContraction(handle,&op,dA,modeA,HIPTENSOR_OP_IDENTITY,dB,modeB,HIPTENSOR_OP_IDENTITY,dC,modeD,HIPTENSOR_OP_IDENTITY,dD,modeD,comp));
  hiptensorPlanPreference_t pref;
  CKT(hiptensorCreatePlanPreference(handle,&pref,HIPTENSOR_ALGO_DEFAULT,HIPTENSOR_JIT_MODE_NONE));
  uint64_t wsEst=0;
  CKT(hiptensorEstimateWorkspaceSize(handle,op,pref,HIPTENSOR_WORKSPACE_DEFAULT,&wsEst));
  printf("WS_EST %llu\n",(unsigned long long)wsEst);
  hiptensorPlan_t plan;
  CKT(hiptensorCreatePlan(handle,&plan,op,pref,wsEst));
  // host data
  size_t nA=M*K,nB=K*N,nD=M*N;
  std::vector<float> hA(nA),hB(nB);
  for(size_t i=0;i<nA;i++) hA[i]=frand();
  for(size_t i=0;i<nB;i++) hB[i]=frand();
  // cpu fp64 reference
  std::vector<double> ref(nD,0.0);
  for(int64_t i=0;i<M;i++) for(int64_t j=0;j<N;j++){ double s=0; for(int64_t k=0;k<K;k++) s+=(double)hA[i*K+k]*(double)hB[k*N+j]; ref[i*N+j]=s; }
  void *dAv,*dBv,*dCv,*dDv,*dW=nullptr;
  auto enc=[&](const std::vector<float>& h, void** dev, size_t n){
    if(dt==HIPTENSOR_R_16F){ std::vector<__half> t(n); for(size_t i=0;i<n;i++) t[i]=__float2half(h[i]); CKH(hipMalloc(dev,n*sizeof(__half))); CKH(hipMemcpy(*dev,t.data(),n*sizeof(__half),hipMemcpyHostToDevice)); }
    else if(dt==HIPTENSOR_R_16BF){ std::vector<__hip_bfloat16> t(n); for(size_t i=0;i<n;i++) t[i]=__float2bfloat16(h[i]); CKH(hipMalloc(dev,n*sizeof(__hip_bfloat16))); CKH(hipMemcpy(*dev,t.data(),n*sizeof(__hip_bfloat16),hipMemcpyHostToDevice)); }
    else { CKH(hipMalloc(dev,n*sizeof(float))); CKH(hipMemcpy(*dev,h.data(),n*sizeof(float),hipMemcpyHostToDevice)); }
    return 0; };
  if(enc(hA,&dAv,nA)) return 3; if(enc(hB,&dBv,nB)) return 3;
  size_t esz=(dt==HIPTENSOR_R_32F?4:2); CKH(hipMalloc(&dCv,nD*esz)); CKH(hipMemset(dCv,0,nD*esz));
  CKH(hipMalloc(&dDv,nD*esz)); CKH(hipMemset(dDv,0,nD*esz));
  if(wsEst) CKH(hipMalloc(&dW,wsEst));
  float alpha=1.0f, beta=0.0f;
  CKT(hiptensorContract(handle,plan,&alpha,dAv,dBv,&beta,dCv,dDv,dW,wsEst,0));
  CKH(hipDeviceSynchronize());
  std::vector<float> got(nD);
  if(dt==HIPTENSOR_R_16F){ std::vector<__half> t(nD); CKH(hipMemcpy(t.data(),dDv,nD*sizeof(__half),hipMemcpyDeviceToHost)); for(size_t i=0;i<nD;i++) got[i]=__half2float(t[i]); }
  else if(dt==HIPTENSOR_R_16BF){ std::vector<__hip_bfloat16> t(nD); CKH(hipMemcpy(t.data(),dDv,nD*sizeof(__hip_bfloat16),hipMemcpyDeviceToHost)); for(size_t i=0;i<nD;i++) got[i]=__bfloat162float(t[i]); }
  else { CKH(hipMemcpy(got.data(),dDv,nD*sizeof(float),hipMemcpyDeviceToHost)); }
  double maxAbs=0,maxRel=0;
  for(size_t i=0;i<nD;i++){ double e=fabs((double)got[i]-ref[i]); double r=e/fmax(1.0,fabs(ref[i])); if(e>maxAbs)maxAbs=e; if(r>maxRel)maxRel=r; }
  printf("GRADE %s max_abs_err=%.6g max_rel_err=%.6g\n", tag, maxAbs, maxRel);
  return 0;
}
int main(){
  hipDeviceProp_t p; hipError_t e=hipGetDeviceProperties(&p,0); (void)e;
  printf("DEV0 %s arch=%s\n", p.name, p.gcnArchName); fflush(stdout);
  if(!strstr(p.gcnArchName,"gfx1201")){ printf("ARCH_MISMATCH\n"); return 7; }
  hiptensorHandle_t handle;
  CKT(hiptensorCreate(&handle));
  int rc1=run_case(handle,HIPTENSOR_R_16F,HIPTENSOR_COMPUTE_DESC_16F,"FP16_inout_16Fcompute");
  printf("CASE_FP16_RC %d\n", rc1);
  int rc2=run_case(handle,HIPTENSOR_R_16BF,HIPTENSOR_COMPUTE_DESC_16BF,"BF16_inout_16BFcompute");
  printf("CASE_BF16_RC %d\n", rc2);
  int rc3=run_case(handle,HIPTENSOR_R_32F,HIPTENSOR_COMPUTE_DESC_32F,"FP32_inout_32Fcompute_NEGCTRL");
  printf("CASE_FP32_RC %d\n", rc3);
  printf("MAIN_END\n");
  return (rc1==0 && rc2==0)?0:5;
}
'''
hb("write + compile grade (gfx1201, side lib)")
rc,o=run("cat > ~/htprobe/grade.cpp <<'EOF'\n"+SRC+"\nEOF\n"+f"/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -I{SIDE}/include -o ~/htprobe/grade ~/htprobe/grade.cpp -L{SIDE}/lib -lhiptensor -Wl,-rpath,{SIDE}/lib 2>&1 | head -30; ls -la ~/htprobe/grade 2>/dev/null && echo GRADE_BINARY_OK", timeout=600)
out(o[-2500:])
hb("run grade on gfx1201 (HIP_VISIBLE_DEVICES=0)")
rc,o=run("~/htprobe/grade", timeout=900, env={"HIP_VISIBLE_DEVICES":"0"})
out(f"GRADE_RC={rc}\n"+o[-3500:])
g16="FP16 line not captured"; 
import re
m=re.search(r"GRADE FP16\S* max_abs_err=(\S+) max_rel_err=(\S+)", o)
m2=re.search(r"GRADE BF16\S* max_abs_err=(\S+) max_rel_err=(\S+)", o)
note=f"gfx1201 grade rc={rc}; FP16: "+(f"max_abs={m.group(1)} max_rel={m.group(2)}" if m else "no GRADE line (see record)") + "; BF16: "+(f"max_abs={m2.group(1)} max_rel={m2.group(2)}" if m2 else "no GRADE line")+" (job opt-htbuild-08c-grade1201)"
phase_update(lambda d: set_item(d,"Grade gfx1201","done" if rc==0 else "failed",note))
out("GRADE_NOTE "+note)
out("[done] htbuild-grade1201c")
