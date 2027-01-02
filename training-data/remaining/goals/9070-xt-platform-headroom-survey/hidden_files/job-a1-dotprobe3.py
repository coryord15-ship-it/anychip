#!/usr/bin/env python3
"""Survey A1d: single-TU dot probes, full error text. One variant per file."""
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

TPL = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
__device__ int f(int a, int b, int c){
%%BODY%%
}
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
VARIANTS = {
  "asm": ('  int r = c;\n  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(r));\n  return r;', ""),
  "builtin": ('  return __builtin_amdgcn_sdot4(a, b, c, false);', ""),
  "builtin_flag": ('  return __builtin_amdgcn_sdot4(a, b, c, false);', "-Xclang -target-feature -Xclang +dot1-insts"),
  "builtin_xarch": ('  return __builtin_amdgcn_sdot4(a, b, c, false);', "-Xarch_gfx1201 -mattr=+dot1-insts"),
}
for name, (body, extra) in VARIANTS.items():
    fn = f"{D}/dp3_{name}.cpp"
    with open(fn, "w") as fh:
        fh.write(TPL.replace("%%BODY%%", body))
    binp = f"{D}/dp3_{name}"
    if os.path.exists(binp): os.remove(binp)
    rc, o = run(f"cd {D} && hipcc -O2 --offload-arch=gfx1201 {extra} -o dp3_{name} dp3_{name}.cpp 2>&1 | grep -E 'error:' | head -3")
    out(f"== {name}: errors: {o.strip() if o.strip() else '(none)'}")
    if os.path.exists(binp):
        rc2, o2 = run(f"cd {D} && ./dp3_{name}")
        out(o2)
        if "RESULT=1070" in o2:
            out(f"DOT ROUTE FOUND: {name} (extra flags: '{extra}')")
            break
    else:
        out(f"== {name}: no binary produced")
out("DOTPROBE3 DONE")
