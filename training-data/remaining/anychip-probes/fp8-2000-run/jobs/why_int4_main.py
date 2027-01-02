#!/usr/bin/env python3
"""Added item (Cory via Grok, Jan 1, 2027) — INT4 WMMA on gfx1201.
Stages: (1) extract the authoritative builtin signature from rocWMMA's
wmma_impl.hpp if present; probe sparse (swmma) names without the _gfx12
suffix; (2) compile a raw-builtin kernel (signature variants); (3) confirm
v_wmma_i32_16x16x32_iu4 in the disassembly; (4) layout-free correctness
(constant-fill matrices: C = K*a*b + C0 for every element, plus sign-flag
arms); (5) throughput iu4 vs iu8 (matrix TOPS, register-resident upper
bound — NOT shader-core packed-dot numbers)."""
import os, subprocess, sys
D = os.path.expanduser('~/why-phase/int4')
os.makedirs(D, exist_ok=True)
OUT = os.path.join(D, 'int4_results.txt')
log = open(OUT, 'w')
def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + '\n'); log.flush()
def sh(cmd, t=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout + r.stderr)

# ---- stage 1: signature recon ----
say('--- stage 1: rocWMMA signature recon + sparse name probe 2 ---')
rc, out = sh("grep -rn 'iu4\\|wmma_i32' /opt/rocm/include/rocwmma/internal/wmma_impl.hpp 2>/dev/null | head -10")
say(out[:1500] if out else '(no iu4 in wmma_impl.hpp)')
probe = '''
#if __has_builtin(__builtin_amdgcn_swmma_f32_16x16x32_f16_w32)
#pragma message("HAS swmma_f32_16x16x32_f16_w32")
#else
#pragma message("NO swmma_f32_16x16x32_f16_w32")
#endif
#if __has_builtin(__builtin_amdgcn_swmma_i32_16x16x32_iu8_w32)
#pragma message("HAS swmma_i32_16x16x32_iu8_w32")
#else
#pragma message("NO swmma_i32_16x16x32_iu8_w32")
#endif
#if __has_builtin(__builtin_amdgcn_swmma_i32_16x16x32_iu4_w32)
#pragma message("HAS swmma_i32_16x16x32_iu4_w32")
#else
#pragma message("NO swmma_i32_16x16x32_iu4_w32")
#endif
int y;
'''
src = os.path.join(D, 'probe2.cpp')
open(src, 'w').write(probe)
rc, out = sh(f"/opt/rocm/llvm/bin/clang++ -x hip --offload-arch=gfx1201 -E {src} 2>&1 | grep -oE '(HAS|NO) swmma[^\\\"]*' | sort -u")
say('sparse probe 2:', out[:600] if out else '(no output)')

# ---- stage 2: kernel build, signature variants ----
CPP = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
typedef int i2 __attribute__((ext_vector_type(2)));
typedef int i8v __attribute__((ext_vector_type(8)));

template<bool SA, bool SB>
__global__ void k_iu4(uint32_t anib, uint32_t bnib, int c0, int* out){
  i2 a, b; a[0]=(int)anib; a[1]=(int)anib; b[0]=(int)bnib; b[1]=(int)bnib;
  i8v c; for(int i=0;i<8;i++) c[i]=c0;
  i8v r = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(SA, a, SB, b, c, false);
  int lane = threadIdx.x & 31;
  for(int i=0;i<8;i++) out[lane*8+i]=r[i];
}
template<bool SA, bool SB>
__global__ void k_iu8(uint32_t aby, uint32_t bby, int c0, int* out){
  i2 a, b; a[0]=(int)aby; a[1]=(int)aby; b[0]=(int)bby; b[1]=(int)bby;
  i8v c; for(int i=0;i<8;i++) c[i]=c0;
  i8v r = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(SA, a, SB, b, c, false);
  int lane = threadIdx.x & 31;
  for(int i=0;i<8;i++) out[lane*8+i]=r[i];
}
__global__ void t_iu4(int iters, float* sink){
  i2 a, b; a[0]=0x11111111; a[1]=0x11111111; b[0]=0x11111111; b[1]=0x11111111;
  i8v c; for(int i=0;i<8;i++) c[i]=0;
  for(int it=0; it<iters; it++){
c = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(false, a, false, b, c, false);
    a[0] += (c[0] & 1); b[1] += (c[7] & 1);
  }
  if(c[0]==-12345) sink[0]=1.0f;
}
__global__ void t_iu8(int iters, float* sink){
  i2 a, b; a[0]=0x01010101; a[1]=0x01010101; b[0]=0x01010101; b[1]=0x01010101;
  i8v c; for(int i=0;i<8;i++) c[i]=0;
  for(int it=0; it<iters; it++){
c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a, false, b, c, false);
    a[0] += (c[0] & 1); b[1] += (c[7] & 1);
  }
  if(c[0]==-12345) sink[0]=1.0f;
}
int main(){
  int ndev=0; hipGetDeviceCount(&ndev); int dev=-1;
  for(int i=0;i<ndev;i++){ hipDeviceProp_t pr; hipGetDeviceProperties(&pr,i);
    if(std::string(pr.name).find("9070 XT")!=std::string::npos){ dev=i; break; } }
  if(dev<0){ printf("NO 9070\n"); return 3; }
  hipSetDevice(dev);
  int* dOut; float* dSink; hipMalloc(&dOut, 256*4); hipMalloc(&dSink, 4);
  int h[256];
  auto run4=[&](uint32_t an, uint32_t bn, int c0, int sa, int sb){
    if(sa&&sb) k_iu4<true,true><<<1,32>>>(an,bn,c0,dOut);
    else if(sa) k_iu4<true,false><<<1,32>>>(an,bn,c0,dOut);
    else if(sb) k_iu4<false,true><<<1,32>>>(an,bn,c0,dOut);
    else k_iu4<false,false><<<1,32>>>(an,bn,c0,dOut);
    hipDeviceSynchronize();
    hipMemcpy(h,dOut,256*4,hipMemcpyDeviceToHost);
    int mn=h[0], mx=h[0]; for(int i=0;i<256;i++){ mn=std::min(mn,h[i]); mx=std::max(mx,h[i]); }
    printf("IU4 anib=0x%08x bnib=0x%08x c0=%d sa=%d sb=%d -> min %d max %d\n", an,bn,c0,sa,sb,mn,mx); fflush(stdout);
    return mn; };
  auto run8=[&](uint32_t ab, uint32_t bb, int c0, int sa, int sb){
    if(sa&&sb) k_iu8<true,true><<<1,32>>>(ab,bb,c0,dOut);
    else if(sa) k_iu8<true,false><<<1,32>>>(ab,bb,c0,dOut);
    else if(sb) k_iu8<false,true><<<1,32>>>(ab,bb,c0,dOut);
    else k_iu8<false,false><<<1,32>>>(ab,bb,c0,dOut);
    hipDeviceSynchronize();
    hipMemcpy(h,dOut,256*4,hipMemcpyDeviceToHost);
    int mn=h[0], mx=h[0]; for(int i=0;i<256;i++){ mn=std::min(mn,h[i]); mx=std::max(mx,h[i]); }
    printf("IU8 aby=0x%08x bby=0x%08x c0=%d sa=%d sb=%d -> min %d max %d\n", ab,bb,c0,sa,sb,mn,mx); fflush(stdout);
    return mn; };
  run4(0x11111111u,0x11111111u,0,0,0);   // expect 32*1*1 = 32
  run4(0x33333333u,0x22222222u,0,0,0);   // expect 32*3*2 = 192
  run4(0xFFFFFFFFu,0xFFFFFFFFu,0,0,0);   // unsigned: 32*15*15 = 7200
  run4(0x00000000u,0x55555555u,0,0,0);   // expect 0
  run4(0x22222222u,0x33333333u,7,0,0);   // expect 192+7 = 199
  run4(0xFFFFFFFFu,0xFFFFFFFFu,0,1,1);   // signed: 32*(-1)*(-1) = 32
  run4(0xFFFFFFFFu,0xFFFFFFFFu,0,1,0);   // signed x unsigned: 32*(-1)*15 = -480
  run8(0x01010101u,0x01010101u,0,0,0);   // expect 16
  run8(0x03030303u,0x02020202u,0,0,0);   // expect 16*6 = 96
  // throughput
  const int blocks=960, iters=20000;
  hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
  t_iu4<<<blocks,32>>>(100,dSink); hipDeviceSynchronize();
  hipEventRecord(e0); t_iu4<<<blocks,32>>>(iters,dSink); hipEventRecord(e1); hipDeviceSynchronize();
  float ms; hipEventElapsedTime(&ms,e0,e1);
  double tops4 = (double)blocks*iters*16384.0*2.0/(ms/1000.0)/1e12;
  printf("IU4 throughput: %.3f ms -> %.2f TOPS (matrix, register-resident bound)\n", ms, tops4); fflush(stdout);
  t_iu8<<<blocks,32>>>(100,dSink); hipDeviceSynchronize();
  hipEventRecord(e0); t_iu8<<<blocks,32>>>(iters,dSink); hipEventRecord(e1); hipDeviceSynchronize();
  hipEventElapsedTime(&ms,e0,e1);
  double tops8 = (double)blocks*iters*8192.0*2.0/(ms/1000.0)/1e12;
  printf("IU8 throughput: %.3f ms -> %.2f TOPS (matrix, register-resident bound)\n", ms, tops8); fflush(stdout);
  return 0;
}
'''
srcp = os.path.join(D, 'int4.cpp')
open(srcp, 'w').write(CPP)
built = None
for v in (1,):
    exe = os.path.join(D, f'int4_v{v}')
    blog = os.path.join(D, 'build.log')
    rc, out = sh(f"/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 -DVARIANT={v} {srcp} -o {exe} > {blog} 2>&1; tail -30 {blog}", 900)
    if os.path.exists(exe):
        say(f'VARIANT {v}: BUILD OK')
        built = (v, exe)
        break
    say(f'VARIANT {v}: build failed, log tail:', out[:1800])
if not built:
    say('ALL VARIANTS FAILED TO BUILD')
    say('DONE'); log.close(); sys.exit(0)

# ---- stage 3: disassembly ----
v, exe = built
rc, out = sh(f"/opt/rocm/llvm/bin/llvm-objdump -d {exe} 2>/dev/null | grep -oE 'v_wmma[^ ]*' | sort | uniq -c | head -10", 300)
say('disassembly wmma instructions:', out[:800] if out else '(objdump found none — trying unbundled code object)')
if 'iu4' not in out:
    rc2, out2 = sh(f"cd {D} && /opt/rocm/llvm/bin/clang-offload-bundler --unbundle --type=o --input={exe} --output={D}/co.o --targets=hip-amdgcn-amd-amdhsa--gfx1201 2>&1 | head -3; "
                   f"/opt/rocm/llvm/bin/llvm-objdump -d {D}/co.o 2>/dev/null | grep -oE 'v_wmma[^ ]*' | sort | uniq -c | head -10", 300)
    say('unbundled disassembly:', out2[:800] if out2 else '(still none)')

# ---- stage 4+5: run ----
say('--- run ---')
rc, out = sh(f"{exe}", 1200)
say(out[:3000])
say('WROTE', OUT)
say('DONE')
log.close()
