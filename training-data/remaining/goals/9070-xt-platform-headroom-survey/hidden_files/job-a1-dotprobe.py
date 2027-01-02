#!/usr/bin/env python3
"""Survey A1b: find a working sdot4 route on gfx1201. Compile probes only."""
import os, subprocess, time
os.nice(10)
D = "~/survey/a1"
os.makedirs(D, exist_ok=True)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

SRC = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
__device__ int f_builtin(int a, int b, int c){ return __builtin_amdgcn_sdot4(a, b, c, false); }
__device__ int f_asm(int a, int b, int c){
  int r = c;
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(r));
  return r;
}
__global__ void k(int* o, int which){
  int a = 0x01020304, b = 0x05060708; // bytes a: 4,3,2,1 ; b: 8,7,6,5 -> dot=4*8+3*7+2*6+1*5=70
  o[0] = (which==0) ? f_builtin(a, b, 1000) : f_asm(a, b, 1000);
}
int main(){
  hipSetDevice(0);
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  int* d; hipMalloc(&d, 4);
  int h = -1;
  k<<<1,1>>>(d, 0); hipDeviceSynchronize();
  auto e = hipGetLastError();
  hipMemcpy(&h, d, 4, hipMemcpyDeviceToHost);
  printf("BUILTIN result=%d (want 1070) err=%s\n", h, hipGetErrorString(e));
  h = -1; hipMemcpy(d, &h, 4, hipMemcpyHostToDevice);
  k<<<1,1>>>(d, 1); hipDeviceSynchronize();
  e = hipGetLastError();
  hipMemcpy(&h, d, 4, hipMemcpyDeviceToHost);
  printf("ASM result=%d (want 1070) err=%s\n", h, hipGetErrorString(e));
  return 0;
}
'''
with open(f"{D}/dotprobe.cpp", "w") as f:
    f.write(SRC)
ATTEMPTS = [
    ("plain", "hipcc -O2 --offload-arch=gfx1201 -o dotprobe dotprobe.cpp"),
    ("xarch-mattr", "hipcc -O2 --offload-arch=gfx1201 -Xarch_gfx1201 -mattr=+dot1-insts -o dotprobe dotprobe.cpp"),
    ("mllvm-mattr", "hipcc -O2 --offload-arch=gfx1201 -mllvm -mattr=+dot1-insts -o dotprobe dotprobe.cpp"),
]
for name, cmd in ATTEMPTS:
    rc, o = run(f"cd {D} && {cmd} 2>&1 | tail -4")
    out(f"== {name}: rc={rc}")
    out(o[-800:])
    if rc == 0:
        rc2, o2 = run(f"cd {D} && ./dotprobe")
        out(o2)
        if "result=1070" in o2:
            out(f"DOT ROUTE FOUND: {name}")
            break
out("DOTPROBE DONE")
