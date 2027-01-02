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
W="~/sweep/c1"; W2="~/sweep/hdr"
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
rc,o=run("sed -n '395,425p' /opt/rocm/include/rocprim/device/device_reduce.hpp; grep -n 'namespace' /opt/rocm/include/rocprim/device/device_reduce.hpp | head; grep -n 'device_reduce' /opt/rocm/include/rocprim/device/device_reduce.hpp | head")
out("PRIMAPI "+o[:2500])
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
rccl = DEVSEL + r'''
#include <rccl/rccl.h>
#include <vector>
#define CK(x) do{ auto s=(x); printf("%s st=%d %s\n", #x, (int)s, ncclGetErrorString(s)); fflush(stdout); if(s!=ncclSuccess) return 4; }while(0)
int main(int argc,char**argv){
  int ord=pick(argv[1],argv[2]); if(ord<0) return 3;
  ncclComm_t comm; int devs[1]={ord};
  CK(ncclCommInitAll(&comm,1,devs));
  const int N=256; std::vector<float> h(N); for(int i=0;i<N;i++) h[i]=i*0.5f-10.f;
  float *din,*dout; hipMalloc(&din,N*4); hipMalloc(&dout,N*4); hipMemcpy(din,h.data(),N*4,hipMemcpyHostToDevice);
  hipStream_t stream; hipStreamCreate(&stream);
  CK(ncclAllReduce(din,dout,N,ncclFloat,ncclSum,comm,stream));
  auto e=hipStreamSynchronize(stream); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e));
  std::vector<float> got(N); hipMemcpy(got.data(),dout,N*4,hipMemcpyDeviceToHost);
  double mx=0; for(int i=0;i<N;i++) mx=fmax(mx,fabs(got[i]-h[i]));
  printf("RCCL maxerr=%.3e VERDICT %s\n",mx,(mx<1e-5?"PASS":"FAIL"));
  ncclCommDestroy(comm); return 0; }
'''
open(f"{W}/rccl.cpp","w").write(rccl)
# rocPRIM using rocprim::reduce if that's the API; write both variants, compile whichever works
prim = DEVSEL + r'''
#include <rocprim/rocprim.hpp>
#include <vector>
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  const int N=1024; std::vector<float> h(N); double ref=0; for(int i=0;i<N;i++){h[i]=(i%97)*0.5f-3.0f; ref+=h[i];}
  float *din,*dout; hipMalloc(&din,N*4); hipMalloc(&dout,4); hipMemcpy(din,h.data(),N*4,hipMemcpyHostToDevice);
  void* tmp=nullptr; size_t tb=0;
  auto st=rocprim::reduce(tmp,tb,din,dout,N,rocprim::plus<float>(),0);
  printf("SIZE st=%d bytes=%zu\n",(int)st,tb); hipMalloc(&tmp,tb>0?tb:1);
  st=rocprim::reduce(tmp,tb,din,dout,N,rocprim::plus<float>(),0);
  float got=0; hipMemcpy(&got,dout,4,hipMemcpyDeviceToHost);
  printf("REDUCE st=%d got=%.4f ref=%.4f rel=%.3e VERDICT %s\n",(int)st,got,ref,(ref!=0?fabs(got-ref)/fabs(ref):fabs(got-ref)),(fabs(got-ref)<=1e-3*fabs(ref)?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W2}/prim.cpp","w").write(prim)
# rocSOLVER corrected recon: upper factor U (col-major), recon = U^T*U ; also dump factor for python check
rs = DEVSEL + r'''
#include <rocsolver/rocsolver.h>
#include <rocblas/rocblas.h>
#include <vector>
#include <cmath>
#include <cstdio>
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  const int N=32; std::vector<float> A(N*N), orig(N*N);
  for(int i=0;i<N;i++) for(int j=0;j<N;j++){ float v=(i==j)? (float)(N+4) : 1.0f/((i>j?i-j:j-i)+2); A[j*N+i]=v; orig[j*N+i]=v; }
  rocblas_handle H; auto bs=rocblas_create_handle(&H); printf("RB_CREATE st=%d\n",(int)bs); fflush(stdout);
  float* dA; int* dinfo; hipMalloc(&dA,N*N*4); hipMalloc(&dinfo,4); hipMemcpy(dA,A.data(),N*N*4,hipMemcpyHostToDevice);
  auto st=rocsolver_spotrf(H, rocblas_fill_upper, N, dA, N, dinfo);
  printf("SPOTRF st=%d\n",(int)st); fflush(stdout);
  auto e=hipDeviceSynchronize(); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e));
  int info=-99; hipMemcpy(&info,dinfo,4,hipMemcpyDeviceToHost);
  std::vector<float> U(N*N); hipMemcpy(U.data(),dA,N*N*4,hipMemcpyDeviceToHost);
  FILE* f=fopen("rs-factor.bin","wb"); fwrite(U.data(),4,N*N,f); fclose(f);
  auto Uat=[&](int r,int c)->double{ return (r<=c)? U[c*N+r] : 0.0; };
  double mx=0,mr=0; for(int i=0;i<N;i++) for(int j=0;j<N;j++){ double s=0; for(int k=0;k<N;k++) s+=Uat(k,i)*Uat(k,j); mx=fmax(mx,fabs(s-orig[j*N+i])); mr=fmax(mr,fabs(orig[j*N+i])); }
  printf("ROCSOLVER info=%d recon rel=%.3e VERDICT %s\n",info,mx/mr,(info==0&&mx/mr<1e-4?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W}/rs.cpp","w").write(rs)
ARCH="--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036"
for name,path,libs in [("rccl",W,"-L/opt/rocm/lib -lrccl"),("prim",W2,""),("rs",W,"-L/opt/rocm/lib -lrocsolver -lrocblas")]:
    hb(f"compile {name}")
    rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I/opt/rocm/include -o {path}/{name} {path}/{name}.cpp {libs} > {path}/{name}-compile2.log 2>&1; echo RC=$?; grep -E 'error:' {path}/{name}-compile2.log | head -5; ls -la {path}/{name} 2>&1|head -1", timeout=1200)
    out(f"COMPILE {name}: {o[-900:]}")
CHIPS=[("5700","gfx1010",{}),("9070","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for name,path in [("rccl",W),("prim",W2),("rs",W)]:
    for sub,arch,env in CHIPS:
        hb(f"run {name} {arch}")
        rc,o=run(f"cd {path} && timeout 180 ./{name} '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=240, env=env)
        out(f"RUN {name} {arch}: {o.strip()[-900:]}")
out("[done] sweep-fixes")
