#!/usr/bin/env python3
"""Survey A1c: split sdot4 probes (asm-only TU; builtin-only TUs with cc1 feature
flags / pragma). Full error lines shown."""
import os, subprocess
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

MAIN = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
__device__ int f(int, int, int);
__global__ void k(int* o){ int a = 0x01020304, b = 0x05060708; o[0] = f(a, b, 1000); }
int main(){
  hipSetDevice(0); hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  int* d; hipMalloc(&d, 4); int h = -1;
  k<<<1,1>>>(d); hipDeviceSynchronize();
  auto e = hipGetLastError();
  hipMemcpy(&h, d, 4, hipMemcpyDeviceToHost);
  printf("RESULT=%d (want 1070) err=%s\n", h, hipGetErrorString(e));
  return 0;
}
'''
ASM = r'''
__device__ int f(int a, int b, int c){
  int r = c;
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(r));
  return r;
}
'''
BUILTIN = r'''
__device__ int f(int a, int b, int c){ return __builtin_amdgcn_sdot4(a, b, c, false); }
'''
BUILTIN_PRAGMA = r'''
#pragma clang attribute push(__attribute__((target("dot1-insts"))), apply_to = function)
__device__ int f(int a, int b, int c){ return __builtin_amdgcn_sdot4(a, b, c, false); }
#pragma clang attribute pop
'''
for name, src in [("main", MAIN), ("asm", ASM), ("builtin", BUILTIN), ("builtinp", BUILTIN_PRAGMA)]:
    with open(f"{D}/dp_{name}.cpp", "w") as fh:
        fh.write(src)

def attempt(label, tu, extra=""):
    cmd = f"cd {D} && hipcc -O2 --offload-arch=gfx1201 {extra} -o dp_{label} dp_main.cpp dp_{tu}.cpp"
    rc, o = run(cmd + " 2>&1 | grep -E 'error|Error' | head -4")
    out(f"== {label}: compile_errors_below (pipeline rc={rc})")
    out(o if o.strip() else "(no error lines)")
    import os.path
    if os.path.exists(f"{D}/dp_{label}"):
        rc2, o2 = run(f"cd {D} && ./dp_{label}")
        out(o2)
        if "RESULT=1070" in o2:
            out(f"DOT ROUTE FOUND: {label}")
            return True
    return False

if attempt("asmonly", "asm"): raise SystemExit(0)
if attempt("builtinflag", "builtin", "-Xclang -target-feature -Xclang +dot1-insts"): raise SystemExit(0)
if attempt("builtinpragma", "builtinp"): raise SystemExit(0)
out("NO DOT ROUTE YET")
out("DOTPROBE2 DONE")
