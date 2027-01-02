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
def flip(idx, state, note):
    p="~/joe-link/opt-sweep-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1)
    except Exception as e: out(f"FLIP_ERR {e}")
W="~/sweep/c2"; run(f"mkdir -p {W}")
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
rc,o=run("grep -n 'hiptensorCreateTensorDescriptor\\|hiptensorCreateContractionDescriptor\\|hiptensorExecutePlan\\|hiptensorPlanGetAttribute\\|HIPTENSOR_PLAN_PREF_ATTR_WORKSPACE_SIZE_LIMIT\\|WORKSPACE_SIZE' /opt/rocm/include/hiptensor/hiptensor.h | head -20; sed -n '/hiptensorCreateTensorDescriptor(/,/^$/p' /opt/rocm/include/hiptensor/hiptensor.h | head -14; sed -n '/hiptensorCreateContractionDescriptor(/,/^$/p' /opt/rocm/include/hiptensor/hiptensor.h | head -20; grep -n 'RPP_HIP_BACKEND\\|RPP_HOST_BACKEND' /opt/rocm/include/rpp/rpp.h /opt/rocm/include/rpp/rppdefs.h | head -4; grep -n 'enum.*RpptRoiType' -A4 /opt/rocm/include/rpp/rppdefs.h | head -8; grep -n 'enum.*RpptLayout' -A5 /opt/rocm/include/rpp/rppdefs.h | head -9")
out("API2 "+o[:4500])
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
ht = DEVSEL + r'''
#include <hiptensor/hiptensor.h>
#include <vector>
#include <cmath>
#define CK(x) do{ auto s=(x); printf("%s st=%d\n", #x, (int)s); fflush(stdout); if(s!=HIPTENSOR_STATUS_SUCCESS) return 4; }while(0)
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  // D[m][n] = sum_k A[m][k]*B[k][n], M=N=K=16, f32
  const int M=16,N=16,K=16;
  std::vector<float> A(M*K),B(K*N),ref(M*N,0.f);
  for(int i=0;i<M*K;i++) A[i]=((i%13)-6)*0.1f;
  for(int i=0;i<K*N;i++) B[i]=((i%7)-3)*0.2f;
  for(int m=0;m<M;m++) for(int n=0;n<N;n++){ double s=0; for(int k=0;k<K;k++) s+=A[m*K+k]*B[k*N+n]; ref[m*N+n]=(float)s; }
  hiptensorHandle_t H; CK(hiptensorInit(&H));
  int32_t modeA[2]={'m','k'}, modeB[2]={'k','n'}, modeD[2]={'m','n'};
  uint64_t lenA[2]={M,K}, lenB[2]={K,N}, lenD[2]={M,N};
  hiptensorTensorDescriptor_t dA,dB,dD;
  CK(hiptensorCreateTensorDescriptor(H,&dA,2,lenA,nullptr,HIPTENSOR_R_32F,32));
  CK(hiptensorCreateTensorDescriptor(H,&dB,2,lenB,nullptr,HIPTENSOR_R_32F,32));
  CK(hiptensorCreateTensorDescriptor(H,&dD,2,lenD,nullptr,HIPTENSOR_R_32F,32));
  hiptensorOperationDescriptor_t op;
  CK(hiptensorCreateContractionDescriptor(H,&op,dA,modeA,HIPTENSOR_OP_IDENTITY,dB,modeB,HIPTENSOR_OP_IDENTITY,dD,modeD,HIPTENSOR_OP_IDENTITY,HIPTENSOR_COMPUTE_DESC_32F));
  hiptensorPlanPreference_t pref; CK(hiptensorCreatePlanPreference(H,&pref,HIPTENSOR_ALGO_DEFAULT,HIPTENSOR_JIT_MODE_NONE));
  hiptensorPlan_t plan; CK(hiptensorCreatePlan(H,&plan,op,pref,0));
  uint64_t ws=0; CK(hiptensorPlanGetAttribute(H,plan,HIPTENSOR_PLAN_ATTR_WORKSPACE_SIZE,&ws,sizeof(ws)));
  printf("WORKSPACE %lu\n",(unsigned long)ws);
  void* wbuf=nullptr; if(ws) hipMalloc(&wbuf,ws);
  float *pA,*pB,*pD; hipMalloc(&pA,M*K*4); hipMalloc(&pB,K*N*4); hipMalloc(&pD,M*N*4);
  hipMemcpy(pA,A.data(),M*K*4,hipMemcpyHostToDevice); hipMemcpy(pB,B.data(),K*N*4,hipMemcpyHostToDevice); hipMemset(pD,0,M*N*4);
  float alpha=1.f,beta=0.f;
  auto st=hiptensorExecutePlan(H,plan,&alpha,pA,pB,&beta,pD,nullptr,wbuf,ws,0);
  printf("EXEC st=%d\n",(int)st); fflush(stdout);
  auto e=hipDeviceSynchronize(); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e));
  std::vector<float> got(M*N); hipMemcpy(got.data(),pD,M*N*4,hipMemcpyDeviceToHost);
  double mx=0,mr=0; for(int i=0;i<M*N;i++){ mx=fmax(mx,fabs(got[i]-ref[i])); mr=fmax(mr,fabs(ref[i])); }
  printf("HIPTENSOR maxerr=%.3e rel=%.3e VERDICT %s\n",mx,mx/mr,(mx/mr<1e-4?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W}/ht.cpp","w").write(ht)
rpp = DEVSEL + r'''
#include <rpp/rpp.h>
#include <rpp/rppt.h>
#include <vector>
#include <cmath>
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  const int n=1,c=3,h=8,w=8; const int SZ=n*c*h*w;
  std::vector<unsigned char> src(SZ); for(int i=0;i<SZ;i++) src[i]=(unsigned char)((i*37)%200);
  hipStream_t stream; hipStreamCreate(&stream);
  rppHandle_t handle; auto cs=rppCreate(&handle, n, 0, stream, RppBackend::RPP_HIP_BACKEND);
  printf("CREATE st=%d\n",(int)cs); fflush(stdout); if(cs!=RPP_SUCCESS) return 4;
  RpptDesc sd{}, dd{};
  for(auto* d : {&sd,&dd}){ d->numDims=4; d->offsetInBytes=0; d->dataType=RpptDataType::U8; d->n=n; d->c=c; d->h=h; d->w=w; d->layout=RpptLayout::NCHW; d->strides.nStride=c*h*w; d->strides.cStride=h*w; d->strides.hStride=w; d->strides.wStride=1; }
  unsigned char *dsrc,*ddst; hipMalloc(&dsrc,SZ); hipMalloc(&ddst,SZ);
  hipMemcpy(dsrc,src.data(),SZ,hipMemcpyHostToDevice);
  float alpha[1]={1.5f}, beta[1]={10.0f};
  float *dalpha,*dbeta; hipMalloc(&dalpha,4); hipMalloc(&dbeta,4); hipMemcpy(dalpha,alpha,4,hipMemcpyHostToDevice); hipMemcpy(dbeta,beta,4,hipMemcpyHostToDevice);
  RpptROI roi{}; roi.xywhROI.x=0; roi.xywhROI.y=0; roi.xywhROI.roiWidth=w; roi.xywhROI.roiHeight=h;
  RpptROIPtr dRoi; hipMalloc(&dRoi,sizeof(RpptROI)); hipMemcpy(dRoi,&roi,sizeof(RpptROI),hipMemcpyHostToDevice);
  auto st=rppt_brightness_gpu(dsrc,&sd,ddst,&dd, dalpha, dbeta, dRoi, RpptRoiType::XYWH, handle);
  printf("BRIGHT st=%d\n",(int)st); fflush(stdout);
  auto e=hipStreamSynchronize(stream); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e));
  std::vector<unsigned char> got(SZ); hipMemcpy(got.data(),ddst,SZ,hipMemcpyDeviceToHost);
  int bad=0; for(int i=0;i<SZ;i++){ int exp=(int)std::min(255.0f, src[i]*1.5f+10.0f); if(abs((int)got[i]-exp)>1) bad++; }
  printf("RPP bad=%d/%d VERDICT %s\n",bad,SZ,(bad==0?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W}/rpp.cpp","w").write(rpp)
ARCH="--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036"
for name,libs in [("ht","-L/opt/rocm/lib -lhiptensor"),("rpp","-L/opt/rocm/lib -lrpp")]:
    hb(f"compile {name}")
    rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I/opt/rocm/include -o {W}/{name} {W}/{name}.cpp {libs} > {W}/{name}-compile.log 2>&1; echo RC=$?; grep -E 'error:' {W}/{name}-compile.log | head -6; ls -la {W}/{name} 2>&1|head -1", timeout=1200)
    out(f"COMPILE {name}: {o[-1300:]}")
CHIPS=[("5700","gfx1010",{}),("9070","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for name in ["ht","rpp"]:
    for sub,arch,env in CHIPS:
        hb(f"run {name} {arch}")
        rc,o=run(f"timeout 180 {W}/{name} '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=240, env=env)
        out(f"RUN {name} {arch}: {o.strip()[-1000:]}")
flip(9,"done","RPP graded all 3 chips (rppt_brightness_gpu vs CPU) - record-build5, job opt-sweep-12")
out("[done] sweep-tensor-rpp2")
