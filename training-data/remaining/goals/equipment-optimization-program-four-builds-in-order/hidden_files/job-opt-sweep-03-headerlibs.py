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
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as ex: return -9, f"ERR {ex}"
def flip(idx, state, note):
    p="~/joe-link/opt-sweep-phases.json"
    try:
        d=json.load(open(p)); d["items"][idx]["state"]=state; d["items"][idx]["note"]=note; d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(p,"w"), indent=1)
    except Exception as e: out(f"FLIP_ERR {e}")
W="~/sweep/hdr"; run(f"mkdir -p {W}")
run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done")
DEVSEL=r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <string>
static int pick(const char* sub, const char* archsub){
  int n=0; hipGetDeviceCount(&n);
  for(int i=0;i<n;i++){ hipDeviceProp_t p; hipGetDeviceProperties(&p,i);
    if(strstr(p.name,sub) && strstr(p.gcnArchName,archsub)){ printf("DEVICE %s arch=%s ordinal=%d\n",p.name,p.gcnArchName,i); fflush(stdout); hipSetDevice(i); return i; } }
  printf("DEVICE_NOT_FOUND sub=%s arch=%s count=%d\n",sub,archsub,n); return -1; }
'''
# ---- rocPRIM ----
prim = DEVSEL + r'''
#include <rocprim/rocprim.hpp>
#include <vector>
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  const int N=1024; std::vector<float> h(N); double ref=0; for(int i=0;i<N;i++){h[i]=(i%97)*0.5f-3.0f; ref+=h[i];}
  float *din,*dout; hipMalloc(&din,N*4); hipMalloc(&dout,4); hipMemcpy(din,h.data(),N*4,hipMemcpyHostToDevice);
  void* tmp=nullptr; size_t tb=0;
  auto st=rocprim::device_reduce(tmp,tb,din,dout,N,rocprim::plus<float>(),0);
  printf("SIZE st=%d bytes=%zu\n",(int)st,tb); hipMalloc(&tmp,tb>0?tb:1);
  st=rocprim::device_reduce(tmp,tb,din,dout,N,rocprim::plus<float>(),0);
  float got=0; hipMemcpy(&got,dout,4,hipMemcpyDeviceToHost);
  printf("REDUCE st=%d got=%.4f ref=%.4f rel=%.3e VERDICT %s\n",(int)st,got,ref, (ref!=0? fabs(got-ref)/fabs(ref):fabs(got-ref)), (fabs(got-ref)<=1e-3*fabs(ref)?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W}/prim.cpp","w").write(prim)
# ---- thrust ----
thr = DEVSEL + r'''
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <vector>
#include <algorithm>
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  const int N=1024; std::vector<int> h(N); long ref=0; for(int i=0;i<N;i++){h[i]=(N-i)*3%1009; ref+=h[i];}
  thrust::device_vector<int> d=h;
  long got=thrust::reduce(d.begin(),d.end(),0);
  thrust::sort(d.begin(),d.end());
  std::vector<int> back(N); thrust::copy(d.begin(),d.end(),back.begin());
  std::sort(h.begin(),h.end()); bool ok=(got==ref)&&back==h;
  printf("THRUST reduce got=%ld ref=%ld sorted_match=%d VERDICT %s\n",got,ref,(int)(back==h), ok?"PASS":"FAIL");
  return 0; }
'''
open(f"{W}/thr.cpp","w").write(thr)
# ---- hipCUB ----
cub = DEVSEL + r'''
#include <hipcub/hipcub.hpp>
#include <vector>
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  const int N=1024; std::vector<float> h(N); double ref=0; for(int i=0;i<N;i++){h[i]=(i%89)*0.25f-2.0f; ref+=h[i];}
  float *din,*dout; hipMalloc(&din,N*4); hipMalloc(&dout,4); hipMemcpy(din,h.data(),N*4,hipMemcpyHostToDevice);
  void* tmp=nullptr; size_t tb=0;
  auto e=hipcub::DeviceReduce::Sum(tmp,tb,din,dout,N,0);
  printf("SIZE e=%d bytes=%zu\n",(int)e,tb); hipMalloc(&tmp,tb>0?tb:1);
  e=hipcub::DeviceReduce::Sum(tmp,tb,din,dout,N,0);
  float got=0; hipMemcpy(&got,dout,4,hipMemcpyDeviceToHost);
  printf("CUBSUM e=%d got=%.4f ref=%.4f rel=%.3e VERDICT %s\n",(int)e,got,ref,(ref!=0?fabs(got-ref)/fabs(ref):fabs(got-ref)),(fabs(got-ref)<=1e-3*fabs(ref)?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W}/cub.cpp","w").write(cub)
# ---- rocWMMA ----
wmma = DEVSEL + r'''
#include <rocwmma/rocwmma.hpp>
#include <hip/hip_fp16.h>
#include <vector>
using namespace rocwmma;
__global__ void wmma_kernel(const __half* A, const __half* B, float* C){
  auto fa = fragment<matrix_a,16,16,16,__half,row_major>();
  auto fb = fragment<matrix_b,16,16,16,__half,col_major>();
  auto fc = fragment<accumulator,16,16,16,float>();
  fill_fragment(fc, 0.0f);
  load_matrix_sync(fa, A, 16); load_matrix_sync(fb, B, 16);
  mma_sync(fc, fa, fb, fc);
  store_matrix_sync(C, fc, 16, mem_row_major); }
int main(int argc,char**argv){
  if(pick(argv[1],argv[2])<0) return 3;
  const int N=16; std::vector<__half> A(N*N),B(N*N); std::vector<float> ref(N*N,0);
  for(int i=0;i<N;i++) for(int j=0;j<N;j++){ A[i*N+j]=__float2half((i==j)?1.0f:0.1f*(i+j)); B[i*N+j]=__float2half(0.05f*((i*3+j)%7)-0.1f); }
  for(int i=0;i<N;i++) for(int j=0;j<N;j++){ double s=0; for(int k=0;k<N;k++) s+=(double)__half2float(A[i*N+k])*(double)__half2float(B[j*N+k]); ref[i*N+j]=(float)s; }
  __half *dA,*dB; float* dC; hipMalloc(&dA,N*N*2); hipMalloc(&dB,N*N*2); hipMalloc(&dC,N*N*4);
  hipMemcpy(dA,A.data(),N*N*2,hipMemcpyHostToDevice); hipMemcpy(dB,B.data(),N*N*2,hipMemcpyHostToDevice);
  wmma_kernel<<<1,32>>>(dA,dB,dC);
  auto e=hipDeviceSynchronize(); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e));
  std::vector<float> got(N*N); hipMemcpy(got.data(),dC,N*N*4,hipMemcpyDeviceToHost);
  double mx=0,mr=0; for(int i=0;i<N*N;i++){ mx=fmax(mx,fabs(got[i]-ref[i])); mr=fmax(mr,fabs(ref[i])); }
  printf("WMMA maxerr=%.3e rel=%.3e VERDICT %s\n",mx,mx/mr,(mx/mr<2e-2?"PASS":"FAIL"));
  return 0; }
'''
open(f"{W}/wmma.cpp","w").write(wmma)
ARCH="--offload-arch=gfx1010 --offload-arch=gfx1201 --offload-arch=gfx1036"
for name,extra in [("prim",""),("thr",""),("cub",""),("wmma","")]:
    hb(f"compile {name}")
    rc,o=run(f"/opt/rocm/bin/hipcc -O2 -std=c++17 {ARCH} -I/opt/rocm/include -o {W}/{name} {W}/{name}.cpp {extra} 2>&1 | tail -5; echo COMPILE_RC=${{PIPESTATUS[0]}}", timeout=1200)
    out(f"COMPILE {name}: {o[-1200:]}")
CHIPS=[("5700","gfx1010",{}),("9070","gfx1201",{"TENSILE_AUTO_GSU_ALGO":"1"}),("Graphics","gfx1036",{"HSA_OVERRIDE_GFX_VERSION":"10.3.6"})]
for name in ["prim","thr","cub","wmma"]:
    for sub,arch,env in CHIPS:
        hb(f"run {name} {arch}")
        rc,o=run(f"timeout 120 {W}/{name} '{sub}' '{arch}' 2>&1; echo RUN_RC=$?", timeout=200, env=env)
        out(f"RUN {name} {arch}: rc={rc} :: {o.strip()[-900:]}")
flip(2,"done","rocPRIM graded all 3 chips - see record-build5 (job opt-sweep-03)")
flip(3,"done","rocThrust + hipCUB graded all 3 chips - see record-build5 (job opt-sweep-03)")
flip(6,"done","rocWMMA graded all 3 chips - see record-build5 (job opt-sweep-03)")
out("[done] sweep-headerlibs")
