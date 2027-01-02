#!/usr/bin/env python3
"""WHY phase session 2 — SWMMAC main: correctness + throughput.
All 11 of Grok's swmmac variants compiled in the probe job; the f32_f16
device assembly contains v_swmmac_f32_16x16x32_f16 (confirmed via
--save-temps .s, the reliable disassembly path on this stack).
This job: (0) rocWMMA sparse-wrapper recon + dense f16 signature recon;
(1) per-variant disassembly via --save-temps assembly grep;
(2) constant-fill correctness with index-encoding sweep (layout-free);
(3) index-steering check (f32_f16); (4) issue-rate throughput vs dense."""
import os, subprocess, sys
D = os.path.expanduser('~/why-phase/swmma')
os.makedirs(D, exist_ok=True)
OUT = os.path.join(D, 'swmma_main_results.txt')
log = open(OUT, 'w')
def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + '\n'); log.flush()
def sh(cmd, t=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)

say('--- stage 0: rocWMMA sparse recon + dense f16 signature ---')
rc, out = sh("grep -rn 'swmmac\\|swmma' /opt/rocm/include/rocwmma/ 2>/dev/null | head -8")
say('rocWMMA swmma mentions:', (out.strip()[:600] if out.strip() else 'NONE'))
rc, out = sh("grep -rn 'wmma_f32_16x16x32_f16' /opt/rocm/include/rocwmma/internal/*.hpp 2>/dev/null | head -6")
say('rocWMMA dense f16 call sites:', (out.strip()[:800] if out.strip() else 'NONE'))

CPP = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef short s8 __attribute__((ext_vector_type(8)));
typedef short s16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef int i2 __attribute__((ext_vector_type(2)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef int i8v __attribute__((ext_vector_type(8)));

__global__ void k_f32_f16(float av, float bv, float c0, int idx, float* out){
  h8 a; for(int i=0;i<8;i++) a[i]=(_Float16)av;
  h16 b; for(int i=0;i<16;i++) b[i]=(_Float16)bv;
  f8 c; for(int i=0;i<8;i++) c[i]=c0;
  f8 r = __builtin_amdgcn_swmmac_f32_16x16x32_f16_w32(a,b,c,idx);
  int lane = threadIdx.x & 31;
  for(int i=0;i<8;i++) out[lane*8+i]=r[i];
}
__global__ void k_f32_f16_steer(int idx, float* out){
  // A uniform 1.0; B element (lane,slot) = pseudo-random code 1..29.
  h8 a; for(int i=0;i<8;i++) a[i]=(_Float16)1.0f;
  int lane = threadIdx.x & 31;
  h16 b; for(int i=0;i<16;i++) b[i]=(_Float16)(float)(((lane*16+i)%29)+1);
  f8 c; for(int i=0;i<8;i++) c[i]=0.0f;
  f8 r = __builtin_amdgcn_swmmac_f32_16x16x32_f16_w32(a,b,c,idx);
  for(int i=0;i<8;i++) out[lane*8+i]=r[i];
}
__global__ void k_f32_bf16(uint32_t ab, uint32_t bb, float c0, int idx, float* out){
  s8 a; for(int i=0;i<8;i++) a[i]=(short)(ab & 0xFFFF);
  s16 b; for(int i=0;i<16;i++) b[i]=(short)(bb & 0xFFFF);
  f8 c; for(int i=0;i<8;i++) c[i]=c0;
  f8 r = __builtin_amdgcn_swmmac_f32_16x16x32_bf16_w32(a,b,c,idx);
  int lane = threadIdx.x & 31;
  for(int i=0;i<8;i++) out[lane*8+i]=r[i];
}
__global__ void k_f16_f16(float av, float bv, float c0, int idx, float* out){
  h8 a; for(int i=0;i<8;i++) a[i]=(_Float16)av;
  h16 b; for(int i=0;i<16;i++) b[i]=(_Float16)bv;
  h8 c; for(int i=0;i<8;i++) c[i]=(_Float16)c0;
  h8 r = __builtin_amdgcn_swmmac_f16_16x16x32_f16_w32(a,b,c,idx);
  int lane = threadIdx.x & 31;
  for(int i=0;i<8;i++) out[lane*8+i]=(float)r[i];
}
__global__ void k_bf16_bf16(uint32_t ab, uint32_t bb, uint32_t c0b, int idx, int* out){
  s8 a; for(int i=0;i<8;i++) a[i]=(short)(ab & 0xFFFF);
  s16 b; for(int i=0;i<16;i++) b[i]=(short)(bb & 0xFFFF);
  s8 c; for(int i=0;i<8;i++) c[i]=(short)(c0b & 0xFFFF);
  s8 r = __builtin_amdgcn_swmmac_bf16_16x16x32_bf16_w32(a,b,c,idx);
  int lane = threadIdx.x & 31;
  for(int i=0;i<8;i++) out[lane*8+i]=(int)(uint16_t)r[i];
}
template<bool SA, bool SB>
__global__ void k_iu8(uint32_t aw, uint32_t bw, int c0, int idx, int* out){
  i2 a; a[0]=(int)aw; a[1]=(int)aw;
  i4 b; for(int i=0;i<4;i++) b[i]=(int)bw;
  i8v c; for(int i=0;i<8;i++) c[i]=c0;
  i8v r = __builtin_amdgcn_swmmac_i32_16x16x32_iu8_w32(SA,a,SB,b,c,idx,false);
  int lane = threadIdx.x & 31;
  for(int i=0;i<8;i++) out[lane*8+i]=r[i];
}
template<bool SA, bool SB>
__global__ void k_iu4_32(uint32_t aw, uint32_t bw, int c0, int idx, int* out){
  i2 b; b[0]=(int)bw; b[1]=(int)bw;
  i8v c; for(int i=0;i<8;i++) c[i]=c0;
  i8v r = __builtin_amdgcn_swmmac_i32_16x16x32_iu4_w32(SA,(int)aw,SB,b,c,idx,false);
  int lane = threadIdx.x & 31;
  for(int i=0;i<8;i++) out[lane*8+i]=r[i];
}
template<bool SA, bool SB>
__global__ void k_iu4_64(uint32_t aw, uint32_t bw, int c0, int idx, int* out){
  i2 a; a[0]=(int)aw; a[1]=(int)aw;
  i4 b; for(int i=0;i<4;i++) b[i]=(int)bw;
  i8v c; for(int i=0;i<8;i++) c[i]=c0;
  i8v r = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(SA,a,SB,b,c,idx,false);
  int lane = threadIdx.x & 31;
  for(int i=0;i<8;i++) out[lane*8+i]=r[i];
}
__global__ void k_fp8(uint32_t aw, uint32_t bw, int idx, float* out, int which){
  i2 a; a[0]=(int)aw; a[1]=(int)aw;
  i4 b; for(int i=0;i<4;i++) b[i]=(int)bw;
  f8 c; for(int i=0;i<8;i++) c[i]=0.0f;
  f8 r;
  if(which==0) r = __builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w32(a,b,c,idx);
  else if(which==1) r = __builtin_amdgcn_swmmac_f32_16x16x32_fp8_bf8_w32(a,b,c,idx);
  else if(which==2) r = __builtin_amdgcn_swmmac_f32_16x16x32_bf8_fp8_w32(a,b,c,idx);
  else r = __builtin_amdgcn_swmmac_f32_16x16x32_bf8_bf8_w32(a,b,c,idx);
  int lane = threadIdx.x & 31;
  for(int i=0;i<8;i++) out[lane*8+i]=r[i];
}
// ---- throughput kernels (dependent loop, register-resident) ----
__global__ void t_f16s(int iters, float* sink){
  h8 a; for(int i=0;i<8;i++) a[i]=(_Float16)1.0f;
  h16 b; for(int i=0;i<16;i++) b[i]=(_Float16)1.0f;
  f8 c; for(int i=0;i<8;i++) c[i]=0.0f;
  for(int it=0; it<iters; it++){
    c = __builtin_amdgcn_swmmac_f32_16x16x32_f16_w32(a,b,c,0x44444444);
    a[0] = (_Float16)((float)a[0] + (float)((int)c[0] & 1));
  }
  if(c[0]==-12345.0f) sink[0]=1.0f;
}
__global__ void t_iu8s(int iters, float* sink){
  i2 a; a[0]=0x01010101; a[1]=0x01010101;
  i4 b; for(int i=0;i<4;i++) b[i]=0x01010101;
  i8v c; for(int i=0;i<8;i++) c[i]=0;
  for(int it=0; it<iters; it++){
    c = __builtin_amdgcn_swmmac_i32_16x16x32_iu8_w32(false,a,false,b,c,0x44444444,false);
    a[0] += (c[0] & 1);
  }
  if(c[0]==-12345) sink[0]=1.0f;
}
__global__ void t_iu4s(int iters, float* sink){
  i2 b; b[0]=0x11111111; b[1]=0x11111111;
  i8v c; for(int i=0;i<8;i++) c[i]=0;
  int a = 0x11111111;
  for(int it=0; it<iters; it++){
    c = __builtin_amdgcn_swmmac_i32_16x16x32_iu4_w32(false,a,false,b,c,0x44444444,false);
    a += (c[0] & 1);
  }
  if(c[0]==-12345) sink[0]=1.0f;
}
__global__ void t_iu4s64(int iters, float* sink){
  i2 a; a[0]=0x11111111; a[1]=0x11111111;
  i4 b; for(int i=0;i<4;i++) b[i]=0x11111111;
  i8v c; for(int i=0;i<8;i++) c[i]=0;
  for(int it=0; it<iters; it++){
    c = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(false,a,false,b,c,0x44444444,false);
    a[0] += (c[0] & 1);
  }
  if(c[0]==-12345) sink[0]=1.0f;
}
__global__ void t_fp8s(int iters, float* sink){
  i2 a; a[0]=0x38383838; a[1]=0x38383838;
  i4 b; for(int i=0;i<4;i++) b[i]=0x38383838;
  f8 c; for(int i=0;i<8;i++) c[i]=0.0f;
  for(int it=0; it<iters; it++){
    c = __builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w32(a,b,c,0x44444444);
    a[0] += ((int)c[0] & 1);
  }
  if(c[0]==-12345.0f) sink[0]=1.0f;
}

static float* dF; static int* dI; static float* dSink;
static void statsF(const char* tag, double expect){
  float h[256]; hipMemcpy(h,dF,256*4,hipMemcpyDeviceToHost);
  float mn=h[0], mx=h[0]; for(int i=0;i<256;i++){ mn=fminf(mn,h[i]); mx=fmaxf(mx,h[i]); }
  printf("%s -> min %.4f max %.4f (expect %.4f) %s\n", tag, mn, mx, expect,
         (fabs((double)mn-expect)<0.01 && fabs((double)mx-expect)<0.01) ? "OK" : "MISMATCH");
  fflush(stdout);
}
static void statsI(const char* tag, int expect){
  int h[256]; hipMemcpy(h,dI,256*4,hipMemcpyDeviceToHost);
  int mn=h[0], mx=h[0]; for(int i=0;i<256;i++){ mn=mn<h[i]?mn:h[i]; mx=mx>h[i]?mx:h[i]; }
  printf("%s -> min %d max %d (expect %d) %s\n", tag, mn, mx, expect,
         (mn==expect && mx==expect) ? "OK" : "MISMATCH");
  fflush(stdout);
}
static float bf16dec(uint32_t bits){ uint32_t u=bits<<16; float f; memcpy(&f,&u,4); return f; }

int main(){
  int ndev=0; hipGetDeviceCount(&ndev); int dev=-1;
  for(int i=0;i<ndev;i++){ hipDeviceProp_t pr; hipGetDeviceProperties(&pr,i);
    if(std::string(pr.name).find("9070 XT")!=std::string::npos){ dev=i; break; } }
  if(dev<0){ printf("NO 9070\n"); return 3; }
  hipSetDevice(dev);
  hipMalloc(&dF, 256*4); hipMalloc(&dI, 256*4); hipMalloc(&dSink, 4);
  char tag[128];
  const int IDXDEF = 0x44444444;
  // ---- f32_f16 + index sweep ----
  printf("== f32_f16 ==\n"); fflush(stdout);
  k_f32_f16<<<1,32>>>(1,1,0,IDXDEF,dF); hipDeviceSynchronize(); statsF("f16s (1,1,0) idx=0x44444444", 16);
  k_f32_f16<<<1,32>>>(3,2,0,IDXDEF,dF); hipDeviceSynchronize(); statsF("f16s (3,2,0) idx=0x44444444", 96);
  k_f32_f16<<<1,32>>>(1,1,7,IDXDEF,dF); hipDeviceSynchronize(); statsF("f16s (1,1,7) idx=0x44444444", 23);
  k_f32_f16<<<1,32>>>(2,0,5,IDXDEF,dF); hipDeviceSynchronize(); statsF("f16s (2,0,5) idx=0x44444444", 5);
  k_f32_f16<<<1,32>>>(0,5,3,IDXDEF,dF); hipDeviceSynchronize(); statsF("f16s (0,5,3) idx=0x44444444", 3);
  const uint32_t sweep[] = {0x11111111u, 0x88888888u, 0x22222222u, 0xDDDDDDDDu, 0x77777777u,
                       0xEEEEEEEEu, 0xBBBBBBBBu, 0x00000000u, 0xFFFFFFFFu, 0x55555555u};
  for(int v : sweep){
    k_f32_f16<<<1,32>>>(3,2,0,(int)v,dF); hipDeviceSynchronize();
    snprintf(tag,sizeof tag,"f16s (3,2,0) idx=0x%08x", v); statsF(tag, 96);
  }
  // ---- steering: two legal patterns, coded B ----
  {
    float h1[256], h2[256], h3[256];
    k_f32_f16_steer<<<1,32>>>(0x44444444,dF); hipDeviceSynchronize(); hipMemcpy(h1,dF,256*4,hipMemcpyDeviceToHost);
    k_f32_f16_steer<<<1,32>>>(0xEEEEEEEE,dF); hipDeviceSynchronize(); hipMemcpy(h2,dF,256*4,hipMemcpyDeviceToHost);
    k_f32_f16_steer<<<1,32>>>(0x88888888,dF); hipDeviceSynchronize(); hipMemcpy(h3,dF,256*4,hipMemcpyDeviceToHost);
    int d12=0, d13=0; for(int i=0;i<256;i++){ if(h1[i]!=h2[i]) d12++; if(h1[i]!=h3[i]) d13++; }
    printf("STEER f16s: outputs differing idx(0,1)-vs-(2,3): %d/256 | (0,1)-vs-(0,2): %d/256\n", d12, d13); fflush(stdout);
    printf("STEER sample row0 idxA: %.1f %.1f %.1f %.1f | idxB: %.1f %.1f %.1f %.1f\n",
           h1[0],h1[1],h1[2],h1[3], h2[0],h2[1],h2[2],h2[3]); fflush(stdout);
  }
  // ---- f32_bf16 ----
  printf("== f32_bf16 ==\n"); fflush(stdout);
  k_f32_bf16<<<1,32>>>(0x3F80,0x3F80,0,IDXDEF,dF); hipDeviceSynchronize(); statsF("bf16s->f32 (1,1,0)", 16);
  k_f32_bf16<<<1,32>>>(0x4040,0x4000,0,IDXDEF,dF); hipDeviceSynchronize(); statsF("bf16s->f32 (3,2,0)", 96);
  // ---- f16_f16 ----
  printf("== f16_f16 ==\n"); fflush(stdout);
  k_f16_f16<<<1,32>>>(1,1,0,IDXDEF,dF); hipDeviceSynchronize(); statsF("f16s->f16 (1,1,0)", 16);
  k_f16_f16<<<1,32>>>(3,2,0,IDXDEF,dF); hipDeviceSynchronize(); statsF("f16s->f16 (3,2,0)", 96);
  // ---- bf16_bf16 ----
  printf("== bf16_bf16 ==\n"); fflush(stdout);
  k_bf16_bf16<<<1,32>>>(0x3F80,0x3F80,0,IDXDEF,dI); hipDeviceSynchronize();
  { int h[256]; hipMemcpy(h,dI,256*4,hipMemcpyDeviceToHost);
    float mn=1e30f, mx=-1e30f; for(int i=0;i<256;i++){ float v=bf16dec(h[i]&0xFFFF); mn=fminf(mn,v); mx=fmaxf(mx,v); }
    printf("bf16s->bf16 (1,1,0) -> min %.2f max %.2f (expect 16) %s\n", mn, mx, (mn==16.f&&mx==16.f)?"OK":"MISMATCH"); fflush(stdout); }
  k_bf16_bf16<<<1,32>>>(0x4040,0x4000,0,IDXDEF,dI); hipDeviceSynchronize();
  { int h[256]; hipMemcpy(h,dI,256*4,hipMemcpyDeviceToHost);
    float mn=1e30f, mx=-1e30f; for(int i=0;i<256;i++){ float v=bf16dec(h[i]&0xFFFF); mn=fminf(mn,v); mx=fmaxf(mx,v); }
    printf("bf16s->bf16 (3,2,0) -> min %.2f max %.2f (expect 96) %s\n", mn, mx, (mn==96.f&&mx==96.f)?"OK":"MISMATCH"); fflush(stdout); }
  // ---- iu8 ----
  printf("== iu8 ==\n"); fflush(stdout);
  k_iu8<false,false><<<1,32>>>(0x01010101u,0x01010101u,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu8s (1,1,0) u/u", 16);
  k_iu8<false,false><<<1,32>>>(0x03030303u,0x02020202u,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu8s (3,2,0) u/u", 96);
  k_iu8<false,false><<<1,32>>>(0xC8C8C8C8u,0x02020202u,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu8s (200,2,0) u/u", 6400);
  k_iu8<true,true><<<1,32>>>(0xFFFFFFFFu,0xFFFFFFFFu,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu8s (-1,-1,0) s/s", 16);
  k_iu8<true,false><<<1,32>>>(0xFFFFFFFFu,0x0F0F0F0Fu,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu8s (-1,15,0) s/u", -240);
  // ---- iu4 K=32 ----
  printf("== iu4_32 ==\n"); fflush(stdout);
  k_iu4_32<false,false><<<1,32>>>(0x11111111u,0x11111111u,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu4s32 (1,1,0) u/u", 16);
  k_iu4_32<false,false><<<1,32>>>(0x33333333u,0x22222222u,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu4s32 (3,2,0) u/u", 96);
  k_iu4_32<false,false><<<1,32>>>(0xFFFFFFFFu,0xFFFFFFFFu,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu4s32 (15,15,0) u/u", 3600);
  k_iu4_32<true,true><<<1,32>>>(0xFFFFFFFFu,0xFFFFFFFFu,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu4s32 (-1,-1,0) s/s", 16);
  k_iu4_32<true,false><<<1,32>>>(0xFFFFFFFFu,0xFFFFFFFFu,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu4s32 (-1,15,0) s/u", -240);
  // ---- iu4 K=64 ----
  printf("== iu4_64 ==\n"); fflush(stdout);
  k_iu4_64<false,false><<<1,32>>>(0x11111111u,0x11111111u,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu4s64 (1,1,0) u/u", 32);
  k_iu4_64<false,false><<<1,32>>>(0x33333333u,0x22222222u,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu4s64 (3,2,0) u/u", 192);
  k_iu4_64<false,false><<<1,32>>>(0xFFFFFFFFu,0xFFFFFFFFu,0,IDXDEF,dI); hipDeviceSynchronize(); statsI("iu4s64 (15,15,0) u/u", 7200);
  // ---- fp8 set (byte fills: e4m3 1.0=0x38, 2.0=0x40, 3.0=0x44; e5m2 1.0=0x3C, 2.0=0x40, 3.0=0x42) ----
  printf("== fp8 set ==\n"); fflush(stdout);
  k_fp8<<<1,32>>>(0x38383838u,0x38383838u,IDXDEF,dF,0); hipDeviceSynchronize(); statsF("fp8_fp8 (1,1)", 16);
  k_fp8<<<1,32>>>(0x40404040u,0x44444444u,IDXDEF,dF,0); hipDeviceSynchronize(); statsF("fp8_fp8 (2,3)", 96);
  k_fp8<<<1,32>>>(0x38383838u,0x3C3C3C3Cu,IDXDEF,dF,1); hipDeviceSynchronize(); statsF("fp8_bf8 (1,1)", 16);
  k_fp8<<<1,32>>>(0x40404040u,0x42424242u,IDXDEF,dF,1); hipDeviceSynchronize(); statsF("fp8_bf8 (2,3)", 96);
  k_fp8<<<1,32>>>(0x3C3C3C3Cu,0x38383838u,IDXDEF,dF,2); hipDeviceSynchronize(); statsF("bf8_fp8 (1,1)", 16);
  k_fp8<<<1,32>>>(0x40404040u,0x44444444u,IDXDEF,dF,2); hipDeviceSynchronize(); statsF("bf8_fp8 (2,3)", 96);
  k_fp8<<<1,32>>>(0x3C3C3C3Cu,0x3C3C3C3Cu,IDXDEF,dF,3); hipDeviceSynchronize(); statsF("bf8_bf8 (1,1)", 16);
  k_fp8<<<1,32>>>(0x40404040u,0x42424242u,IDXDEF,dF,3); hipDeviceSynchronize(); statsF("bf8_bf8 (2,3)", 96);
  // ---- throughput ----
  printf("== throughput (issue-rate, register-resident) ==\n"); fflush(stdout);
  const int blocks=960, iters=20000;
  hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
  auto bench=[&](const char* name, double macsEff, auto launch){
    launch(100); hipDeviceSynchronize();
    hipEventRecord(e0); launch(iters); hipEventRecord(e1); hipDeviceSynchronize();
    float ms; hipEventElapsedTime(&ms,e0,e1);
    double ops = (double)blocks*iters;
    double topsEff = ops*macsEff*2.0/(ms/1000.0)/1e12;
    double topsKept = topsEff/2.0;
    printf("%s: %.3f ms -> %.1f Gops/s | effective TOPS %.1f | kept-only TOPS %.1f\n",
           name, ms, ops/(ms/1000.0)/1e9, topsEff, topsKept); fflush(stdout);
  };
  bench("t_f16s  (16x16x32)", 8192.0, [&](int it){ t_f16s<<<blocks,32>>>(it,dSink); });
  bench("t_iu8s  (16x16x32)", 8192.0, [&](int it){ t_iu8s<<<blocks,32>>>(it,dSink); });
  bench("t_iu4s  (16x16x32)", 8192.0, [&](int it){ t_iu4s<<<blocks,32>>>(it,dSink); });
  bench("t_iu4s64(16x16x64)", 16384.0, [&](int it){ t_iu4s64<<<blocks,32>>>(it,dSink); });
  bench("t_fp8s  (16x16x32)", 8192.0, [&](int it){ t_fp8s<<<blocks,32>>>(it,dSink); });
  printf("MAIN DONE\n"); fflush(stdout);
  return 0;
}
'''
srcp = os.path.join(D, 'swmma_main.cpp')
open(srcp, 'w').write(CPP)
exe = os.path.join(D, 'swmma_main')
blog = os.path.join(D, 'build_main.log')
rc, out = sh(f"/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 {srcp} -o {exe} > {blog} 2>&1; grep -E 'error' {blog} | head -20", 900)
if not os.path.exists(exe):
    say('MAIN BUILD FAILED, error lines:', out[:2500])
    say('DONE'); log.close(); sys.exit(0)
say('MAIN BUILD OK')
# disassembly via --save-temps assembly (the path that works on this stack)
td = os.path.join(D, 'temps_main')
os.makedirs(td, exist_ok=True)
rc, out = sh(f"cd {td} && /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 --save-temps -c {srcp} -o m.o 2>&1 | head -5; "
             f"grep -hoE 'v_swmma[a-z0-9_]*' {td}/*-gfx1201.s 2>/dev/null | sort | uniq -c", 900)
say('disassembly v_swmma* counts:', out.strip()[:800] if out.strip() else '(none found)')
say('--- run ---')
rc, out = sh(exe, 1200)
say(out[:6000])
say('WROTE', OUT)
say('DONE')
log.close()
