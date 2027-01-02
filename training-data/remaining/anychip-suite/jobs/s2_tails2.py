#!/usr/bin/env python3
"""Battery session 2 — tails follow-up: clean int-GEMM rates, GGUF
enum + static libs, mixed-WMMA constant-fill execution proof,
C1/C2 staging recon on the PC."""
import json, os, subprocess, time
OUT = os.path.expanduser("~/battery-out")
WORK = os.path.expanduser("~/battery-out/s2")
os.makedirs(WORK, exist_ok=True)
res = {}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def sh(cmd, timeout=600, cwd=WORK):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        return r.returncode, (r.stdout + r.stderr)
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

beat("intgemm rerun (clean capture)")
rc, out = sh("./intgemm 2>/dev/null")
res['int_gemm_rates'] = [l for l in out.splitlines() if 'GOPS' in l]

beat("GGUF enum + libs")
rc, out = sh("awk '/enum ggml_type/,/};/' ~/wave4-llama/src/ggml/include/ggml.h | "
             "grep -o 'GGML_TYPE_[A-Z0-9_]*' | sort -u; echo --LIBS--; "
             "find ~/wave4-llama -name 'libggml*' 2>/dev/null | head; echo --ZB--; "
             "ls ~/zero-blocked 2>/dev/null; ls ~/battery-out 2>/dev/null | head -20")
res['gguf_types'] = [l.strip() for l in out.splitlines() if l.startswith('GGML_TYPE')]
res['gguf_libs_recon'] = out[out.find('--LIBS--'):][:1200]

beat("mixed WMMA constant-fill execution")
# A fragment: 8 bytes of fp8 codes for 1.0 (e4m3fn 0x38 / e5m2-bf8 0x3C);
# all-ones fragments make the result layout-invariant: C = K * 1 * 1 = 16.
src = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
typedef float v8f32 __attribute__((ext_vector_type(8)));
typedef int v2i32 __attribute__((ext_vector_type(2)));
__global__ void kfp8bf8(const int* a, const int* b, float* c) {
  v2i32 A = {a[0], a[1]}; v2i32 B = {b[0], b[1]};
  v8f32 C = {0,0,0,0,0,0,0,0};
  C = __builtin_amdgcn_wmma_f32_16x16x16_fp8_bf8_w32_gfx12(A, B, C);
  reinterpret_cast<v8f32*>(c)[0] = C;
}
__global__ void kbf8fp8(const int* a, const int* b, float* c) {
  v2i32 A = {a[0], a[1]}; v2i32 B = {b[0], b[1]};
  v8f32 C = {0,0,0,0,0,0,0,0};
  C = __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(A, B, C);
  reinterpret_cast<v8f32*>(c)[0] = C;
}
int main() {
  int ha[2], hb[2]; float hc[8];
  int *da, *db; float *dc;
  hipMalloc(&da, 8); hipMalloc(&db, 8); hipMalloc(&dc, 32);
  // fp8_bf8: A bytes = e4m3 1.0 (0x38), B bytes = e5m2 1.0 (0x3C)
  memset(ha, 0x38, 8); memset(hb, 0x3C, 8);
  hipMemcpy(da, ha, 8, hipMemcpyHostToDevice); hipMemcpy(db, hb, 8, hipMemcpyHostToDevice);
  kfp8bf8<<<1, 32>>>(da, db, dc); hipDeviceSynchronize();
  hipMemcpy(hc, dc, 32, hipMemcpyDeviceToHost);
  printf("fp8_bf8 C[0..3] = %.1f %.1f %.1f %.1f (expect 16)\n", hc[0], hc[1], hc[2], hc[3]);
  // bf8_fp8: A bytes = e5m2 1.0 (0x3C), B bytes = e4m3 1.0 (0x38)
  memset(ha, 0x3C, 8); memset(hb, 0x38, 8);
  hipMemcpy(da, ha, 8, hipMemcpyHostToDevice); hipMemcpy(db, hb, 8, hipMemcpyHostToDevice);
  kbf8fp8<<<1, 32>>>(da, db, dc); hipDeviceSynchronize();
  hipMemcpy(hc, dc, 32, hipMemcpyDeviceToHost);
  printf("bf8_fp8 C[0..3] = %.1f %.1f %.1f %.1f (expect 16)\n", hc[0], hc[1], hc[2], hc[3]);
  return 0;
}
'''
open(os.path.join(WORK, 'mixedfill.cpp'), 'w').write(src)
rc, out = sh("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 mixedfill.cpp -o mixedfill 2>&1 && ./mixedfill")
res['mixed_fill'] = {'rc': rc, 'out': out.strip()[:500]}
beat(f"mixed fill: {res['mixed_fill']}")

with open(os.path.join(OUT, 's2_tails2.json'), 'w') as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1)[:3500], flush=True)
beat("tails2 complete")
