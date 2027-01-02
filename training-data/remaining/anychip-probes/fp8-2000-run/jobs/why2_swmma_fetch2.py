#!/usr/bin/env python3
"""SWMMAC fetch 2: (a) instruction census over ALL saved-temps assembly
from the main build; (b) dense f16 WMMA 16x16x16 counterpart (the K span
clang itself suggested), same rig."""
import os, subprocess
D = os.path.expanduser('~/why-phase/swmma')
def sh(cmd, t=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)
rc, out = sh(f"ls {D}/temps_main/ 2>/dev/null | head; echo ---; "
             f"grep -hoE 'v_(s)?wmma[a-z0-9_]*' {D}/temps_main/*.s 2>/dev/null | sort | uniq -c; echo ---; "
             f"grep -hoE 'v_(s)?wmma[a-z0-9_]*' {D}/temps/*.s 2>/dev/null | sort | uniq -c")
print('instruction census:', out.strip()[:1200], flush=True)

CPP = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
__global__ void t_f16d(int iters, float* sink){
  h8 a; for(int i=0;i<8;i++) a[i]=(_Float16)1.0f;
  h8 b; for(int i=0;i<8;i++) b[i]=(_Float16)1.0f;
  f8 c; for(int i=0;i<8;i++) c[i]=0.0f;
  for(int it=0; it<iters; it++){
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,c);
    a[0] = (_Float16)((float)a[0] + (float)((int)c[0] & 1));
  }
  if(c[0]==-12345.0f) sink[0]=1.0f;
}
__global__ void k_f16d(float av, float bv, float* out){
  h8 a; for(int i=0;i<8;i++) a[i]=(_Float16)av;
  h8 b; for(int i=0;i<8;i++) b[i]=(_Float16)bv;
  f8 c; for(int i=0;i<8;i++) c[i]=0.0f;
  f8 r = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,c);
  int lane = threadIdx.x & 31;
  for(int i=0;i<8;i++) out[lane*8+i]=r[i];
}
int main(){
  int ndev=0; hipGetDeviceCount(&ndev); int dev=-1;
  for(int i=0;i<ndev;i++){ hipDeviceProp_t pr; hipGetDeviceProperties(&pr,i);
    if(std::string(pr.name).find("9070 XT")!=std::string::npos){ dev=i; break; } }
  if(dev<0){ printf("NO 9070\n"); return 3; }
  hipSetDevice(dev);
  float* dF; float* dSink; hipMalloc(&dF,256*4); hipMalloc(&dSink,4);
  k_f16d<<<1,32>>>(3.0f,2.0f,dF); hipDeviceSynchronize();
  float h[256]; hipMemcpy(h,dF,256*4,hipMemcpyDeviceToHost);
  float mn=h[0], mx=h[0]; for(int i=0;i<256;i++){ mn=fminf(mn,h[i]); mx=fmaxf(mx,h[i]); }
  printf("dense f16 16x16x16 (3,2) -> min %.2f max %.2f (expect 96) %s\n", mn, mx,
         (mn==96.f&&mx==96.f)?"OK":"MISMATCH"); fflush(stdout);
  const int blocks=960, iters=20000;
  hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
  t_f16d<<<blocks,32>>>(100,dSink); hipDeviceSynchronize();
  hipEventRecord(e0); t_f16d<<<blocks,32>>>(iters,dSink); hipEventRecord(e1); hipDeviceSynchronize();
  float ms; hipEventElapsedTime(&ms,e0,e1);
  double ops=(double)blocks*iters;
  printf("dense f16 16x16x16: %.3f ms -> %.1f Gops/s | TOPS %.1f\n", ms,
         ops/(ms/1000.0)/1e9, ops*4096.0*2.0/(ms/1000.0)/1e12); fflush(stdout);
  return 0;
}
'''
srcp = os.path.join(D, 'dense_f16x16.cpp')
open(srcp, 'w').write(CPP)
exe = os.path.join(D, 'dense_f16x16')
blog = os.path.join(D, 'dense_f16x16.log')
rc, out = sh(f"/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 {srcp} -o {exe} > {blog} 2>&1; grep -E 'error' {blog} | head -6", 900)
if os.path.exists(exe):
    print('DENSE F16 16x16x16: BUILD OK', flush=True)
    rc, out = sh(exe, 600)
    print(out[:700], flush=True)
else:
    print('DENSE F16 16x16x16: FAIL —', out.strip()[:600], flush=True)
print('DONE', flush=True)
