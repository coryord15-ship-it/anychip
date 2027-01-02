#!/usr/bin/env python3
"""Survey A1e: characterize v_dot4_i32_i8 semantics on gfx1201 vs byte-MAC.
1M random int32 pairs (full byte range incl. negatives), device-side compare,
print first mismatches with hex operands + both results + candidate semantics
(unsigned, byte-reversed-b, byte-reversed-a) computed on host."""
import os, subprocess, time
os.nice(10)
D = "~/survey/a1"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

SRC = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
__device__ __forceinline__ int mac4(int a, int b, int c){
  int r = c;
  r += ((a<<24)>>24) * ((b<<24)>>24);
  r += (((a>>8)<<24)>>24) * (((b>>8)<<24)>>24);
  r += (((a>>16)<<24)>>24) * (((b>>16)<<24)>>24);
  r += (a>>24) * (b>>24);
  return r;
}
__device__ __forceinline__ int dot4(int a, int b, int c){
  int r = c;
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(r));
  return r;
}
__global__ void fuzz(const int* A, const int* B, int* bad, int* first_idx, int* first_dot, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i >= n) return;
  int c = (i % 7) - 3;
  int rm = mac4(A[i], B[i], c);
  int rd = dot4(A[i], B[i], c);
  if(rm != rd){
    int slot = atomicAdd(bad, 1);
    if(slot < 16){ first_idx[slot] = i; first_dot[slot] = rd; }
  }
}
int main(){
  hipSetDevice(0); hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  const int N = 1 << 20;
  int* hA = new int[N]; int* hB = new int[N];
  uint32_t s = 123456789u;
  auto rnd = [&](){ s ^= s << 13; s ^= s >> 17; s ^= s << 5; return (int)s; };
  for(int i=0;i<N;i++){ hA[i] = rnd(); hB[i] = rnd(); }
  // edge patterns first 8
  hA[0]=0x01020304; hB[0]=0x05060708;
  hA[1]=0xFF020304; hB[1]=0x05060708;   // negative byte in a
  hA[2]=0x01020304; hB[2]=0xF5060708;   // negative byte in b
  hA[3]=0x80808080; hB[3]=0x7f7f7f7f;
  hA[4]=0xFF000000; hB[4]=0x01000000;
  hA[5]=0x000000FF; hB[5]=0x000000FF;
  hA[6]=0x80000000; hB[6]=0x02000000;
  hA[7]=0x7FFFFFFF; hB[7]=0x01010101;
  int *dA, *dB, *dBad, *dFirst, *dDot;
  hipMalloc(&dA, N*4); hipMalloc(&dB, N*4); hipMalloc(&dBad, 4); hipMalloc(&dFirst, 64); hipMalloc(&dDot, 64);
  hipMemcpy(dA, hA, N*4, hipMemcpyHostToDevice);
  hipMemcpy(dB, hB, N*4, hipMemcpyHostToDevice);
  hipMemset(dBad, 0, 4);
  fuzz<<<(N+255)/256, 256>>>(dA, dB, dBad, dFirst, dDot, N);
  hipDeviceSynchronize();
  auto e = hipGetLastError();
  int bad = 0; hipMemcpy(&bad, dBad, 4, hipMemcpyDeviceToHost);
  int first[16]; hipMemcpy(first, dFirst, 64, hipMemcpyDeviceToHost);
  int fdot[16]; hipMemcpy(fdot, dDot, 64, hipMemcpyDeviceToHost);
  printf("N=%d BAD=%d err=%s\n", N, bad, hipGetErrorString(e));
  auto s8 = [](int v, int i){ return (int)(int8_t)((v >> (8*i)) & 0xff); };
  auto u8 = [](int v, int i){ return (int)((v >> (8*i)) & 0xff); };
  for(int s2=0; s2<bad && s2<8; s2++){
    int i = first[s2]; int a = hA[i], b = hB[i]; int c = (i % 7) - 3;
    int ss=0, uu=0, rb=0, ra=0;
    for(int j=0;j<4;j++){
      ss += s8(a,j)*s8(b,j);
      uu += u8(a,j)*u8(b,j);
      rb += s8(a,j)*s8(b,3-j);
      ra += s8(a,3-j)*s8(b,j);
    }
    printf("idx=%d a=%08x b=%08x c=%d DEVICEDOT=%d signed=%d unsigned=%d revb=%d reva=%d\n",
           i, (uint32_t)a, (uint32_t)b, c, fdot[s2], ss+c, uu+c, rb+c, ra+c);
  }
  return 0;
}
'''
with open(f"{D}/dotfuzz.cpp", "w") as f:
    f.write(SRC)
rc, o = run(f"cd {D} && hipcc -O3 --offload-arch=gfx1201 -o dotfuzz dotfuzz.cpp 2>&1 | grep -E 'error:' | head -3")
out("compile errors: " + (o.strip() or "(none)"))
rc, o = run(f"cd {D} && ./dotfuzz", timeout=300)
out(o)
out("DOTFUZZ DONE")
