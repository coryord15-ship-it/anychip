#!/usr/bin/env python3
"""SWMMAC fetch + dense-f16 counterpart attempt.
(1) Clean v_swmma* instruction census from the main build's assembly.
(2) Dense f16 WMMA throughput in the same rig (two signature variants)."""
import os, subprocess
D = os.path.expanduser('~/why-phase/swmma')
def sh(cmd, t=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)
rc, out = sh(f"grep -hoE 'v_swmma[a-z0-9_]*' {D}/temps_main/*-gfx1201.s 2>/dev/null | sort | uniq -c")
print('v_swmma census (main build):', out.strip()[:900], flush=True)

CPP = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
__global__ void t_f16d(int iters, float* sink){
  h16 a; for(int i=0;i<16;i++) a[i]=(_Float16)1.0f;
  h16 b; for(int i=0;i<16;i++) b[i]=(_Float16)1.0f;
  f8 c; for(int i=0;i<8;i++) c[i]=0.0f;
  for(int it=0; it<iters; it++){
#ifdef V2
    c = __builtin_amdgcn_wmma_f32_16x16x32_f16_w32(a,b,c);
#else
    c = __builtin_amdgcn_wmma_f32_16x16x32_f16_w32_gfx12(a,b,c);
#endif
    a[0] = (_Float16)((float)a[0] + (float)((int)c[0] & 1));
  }
  if(c[0]==-12345.0f) sink[0]=1.0f;
}
__global__ void k_f16d(float av, float bv, float* out){
  h16 a; for(int i=0;i<16;i++) a[i]=(_Float16)av;
  h16 b; for(int i=0;i<16;i++) b[i]=(_Float16)bv;
  f8 c; for(int i=0;i<8;i++) c[i]=0.0f;
#ifdef V2
  f8 r = __builtin_amdgcn_wmma_f32_16x16x32_f16_w32(a,b,c);
#else
  f8 r = __builtin_amdgcn_wmma_f32_16x16x32_f16_w32_gfx12(a,b,c);
#endif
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
  printf("dense f16 (3,2) -> min %.2f max %.2f (expect 192) %s\n", mn, mx,
         (mn==192.f&&mx==192.f)?"OK":"MISMATCH"); fflush(stdout);
  const int blocks=960, iters=20000;
  hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
  t_f16d<<<blocks,32>>>(100,dSink); hipDeviceSynchronize();
  hipEventRecord(e0); t_f16d<<<blocks,32>>>(iters,dSink); hipEventRecord(e1); hipDeviceSynchronize();
  float ms; hipEventElapsedTime(&ms,e0,e1);
  double ops=(double)blocks*iters;
  printf("dense f16: %.3f ms -> %.1f Gops/s | TOPS %.1f\n", ms, ops/(ms/1000.0)/1e9,
         ops*8192.0*2.0/(ms/1000.0)/1e12); fflush(stdout);
  return 0;
}
'''
srcp = os.path.join(D, 'dense_f16.cpp')
open(srcp, 'w').write(CPP)
for vname, vdef in (('gfx12', ''), ('plain', '-DV2')):
    exe = os.path.join(D, f'dense_f16_{vname}')
    blog = os.path.join(D, f'dense_{vname}.log')
    rc, out = sh(f"/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 {vdef} {srcp} -o {exe} > {blog} 2>&1; "
                 f"grep -E 'error' {blog} | head -6", 900)
    if os.path.exists(exe):
        print(f'DENSE F16 variant {vname}: BUILD OK', flush=True)
        rc, out = sh(exe, 600)
        print(out[:800], flush=True)
        break
    print(f'DENSE F16 variant {vname}: FAIL —', out.strip()[:600], flush=True)
print('DONE', flush=True)
