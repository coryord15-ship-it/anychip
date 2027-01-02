# ext-e4-bench.py -- E4 main job: compile + run the gfx1201 WMMA peak
# microbench (iu4 K=32 vs iu8 K=16 vs fp8 K=16 vs f16 K=16 control).
# Signatures settled by probes 4-6:
#   iu4: __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(bool, v2i32,
#        bool, v2i32, v8i32, bool) -> v8i32
#   iu8: __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(same shape)
#   fp8: __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(v2i32,
#        v2i32, v8f32) -> v8f32
#   f16: __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v8f16, v8f16,
#        v8f32) -> v8f32
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SP = (r"D:\YourProject\gpu-driver-research\windows\venv-rocm10"
      r"\Lib\site-packages")
CORE = os.path.join(SP, "_rocm_sdk_core")
HIPCC = os.path.join(CORE, "bin", "hipcc.exe")
WORK = r"D:\YourProject\moe-arm2\wmma_peak"
os.makedirs(WORK, exist_ok=True)


def log(*a):
    print(*a, flush=True)


def run(cmd, timeout=600, cwd=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return -1, f"FAILED: {e}"


# ---- clean-machine gate -------------------------------------------------
rc, out = run(["tasklist", "/FI", "IMAGENAME eq llama-server.exe"])
llama = "llama-server.exe" in out and "INFO:" not in out.splitlines()[0]
log(f"gate: llama-server running = {llama}")
rc, out = run(["tasklist", "/FI", "IMAGENAME eq llama-bench.exe"])
log(f"gate: llama-bench running = {'llama-bench.exe' in out}")

SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

typedef int v2i32 __attribute__((ext_vector_type(2)));
typedef int v8i32 __attribute__((ext_vector_type(8)));
typedef float v8f32 __attribute__((ext_vector_type(8)));
typedef __fp16 v8f16 __attribute__((ext_vector_type(8)));

#define ROT8_I(OP) \
  c0 = OP(a, b, c0); c1 = OP(a, b, c1); c2 = OP(a, b, c2); \
  c3 = OP(a, b, c3); c4 = OP(a, b, c4); c5 = OP(a, b, c5); \
  c6 = OP(a, b, c6); c7 = OP(a, b, c7);

#define IU4(a, b, c) __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(false, a, false, b, c, false)
#define IU8(a, b, c) __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a, false, b, c, false)
#define FP8(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c)
#define F16(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c)

__global__ void k_iu4(int *out, int iters) {
  v2i32 a = {(int)threadIdx.x + 1, (int)threadIdx.x + 3};
  v2i32 b = {(int)threadIdx.x + 5, (int)threadIdx.x + 7};
  v8i32 c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {}, c6 = {}, c7 = {};
  for (int i = 0; i < iters; i++) { ROT8_I(IU4) }
  int s = c0[0]+c1[1]+c2[2]+c3[3]+c4[4]+c5[5]+c6[6]+c7[7];
  if (threadIdx.x == 9999) out[0] = s;
}
__global__ void k_iu8(int *out, int iters) {
  v2i32 a = {(int)threadIdx.x + 1, (int)threadIdx.x + 3};
  v2i32 b = {(int)threadIdx.x + 5, (int)threadIdx.x + 7};
  v8i32 c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {}, c6 = {}, c7 = {};
  for (int i = 0; i < iters; i++) { ROT8_I(IU8) }
  int s = c0[0]+c1[1]+c2[2]+c3[3]+c4[4]+c5[5]+c6[6]+c7[7];
  if (threadIdx.x == 9999) out[0] = s;
}
__global__ void k_fp8(int *out, int iters) {
  v2i32 a = {(int)threadIdx.x + 1, (int)threadIdx.x + 3};
  v2i32 b = {(int)threadIdx.x + 5, (int)threadIdx.x + 7};
  v8f32 c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {}, c6 = {}, c7 = {};
  for (int i = 0; i < iters; i++) {
    c0 = FP8(a, b, c0); c1 = FP8(a, b, c1); c2 = FP8(a, b, c2);
    c3 = FP8(a, b, c3); c4 = FP8(a, b, c4); c5 = FP8(a, b, c5);
    c6 = FP8(a, b, c6); c7 = FP8(a, b, c7);
  }
  float s = c0[0]+c1[1]+c2[2]+c3[3]+c4[4]+c5[5]+c6[6]+c7[7];
  if (threadIdx.x == 9999) out[0] = (int)s;
}
__global__ void k_f16(int *out, int iters) {
  v8f16 a = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  v8f16 b = {0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f};
  v8f32 c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {}, c6 = {}, c7 = {};
  for (int i = 0; i < iters; i++) {
    c0 = F16(a, b, c0); c1 = F16(a, b, c1); c2 = F16(a, b, c2);
    c3 = F16(a, b, c3); c4 = F16(a, b, c4); c5 = F16(a, b, c5);
    c6 = F16(a, b, c6); c7 = F16(a, b, c7);
  }
  float s = c0[0]+c1[1]+c2[2]+c3[3]+c4[4]+c5[5]+c6[6]+c7[7];
  if (threadIdx.x == 9999) out[0] = (int)s;
}

typedef void (*kern_t)(int *, int);

static double bench(kern_t k, int *dout, long long ops_per_wmma,
                    int iters, int blocks, int threads, const char *name) {
  // warmup
  k<<<blocks, threads>>>(dout, iters / 10);
  hipDeviceSynchronize();
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    printf("%s: LAUNCH/RUN ERROR %s\n", name, hipGetErrorString(err));
    return -1.0;
  }
  double best = 1e30;
  for (int rep = 0; rep < 5; rep++) {
    hipEvent_t s, e;
    hipEventCreate(&s); hipEventCreate(&e);
    hipEventRecord(s);
    k<<<blocks, threads>>>(dout, iters);
    hipEventRecord(e);
    hipEventSynchronize(e);
    float ms = 0.0f;
    hipEventElapsedTime(&ms, s, e);
    if (ms < best) best = ms;
    hipEventDestroy(s); hipEventDestroy(e);
  }
  long long waves = (long long)blocks * threads / 32;
  long long total_ops = waves * (long long)iters * 8 * ops_per_wmma;
  double tops = (double)total_ops / (best / 1000.0) / 1e12;
  printf("%s: best %.3f ms, iters %d, waves %lld -> %.2f TOPS\n",
         name, best, iters, waves, tops);
  fflush(stdout);
  return tops;
}

int main(int argc, char **argv) {
  hipDeviceProp_t prop;
  hipGetDeviceProperties(&prop, 0);
  printf("device: %s, CUs %d, clock %d MHz, warp %d\n", prop.name,
         prop.multiProcessorCount, prop.clockRate / 1000, prop.warpSize);
  size_t free_b = 0, tot_b = 0;
  hipMemGetInfo(&free_b, &tot_b);
  printf("vram free %.2f / %.2f GiB\n", free_b / 1073741824.0,
         tot_b / 1073741824.0);
  int *dout = nullptr;
  hipMalloc(&dout, 64);
  hipMemset(dout, 0, 64);
  const int blocks = 512, threads = 256;
  const int iters = 60000;
  bench(k_iu4, dout, 2LL*16*16*32, iters, blocks, threads, "iu4_k32");
  bench(k_iu8, dout, 2LL*16*16*16, iters, blocks, threads, "iu8_k16");
  bench(k_fp8, dout, 2LL*16*16*16, iters, blocks, threads, "fp8_k16");
  bench(k_f16, dout, 2LL*16*16*16, iters, blocks, threads, "f16_k16");
  hipFree(dout);
  printf("BENCH DONE\n");
  return 0;
}
"""

src_path = os.path.join(WORK, "wmma_bench.hip")
with open(src_path, "w") as f:
    f.write(SRC)
exe_path = os.path.join(WORK, "wmma_bench.exe")
rc, out = run([HIPCC, "--offload-arch=gfx1201", "-O3", src_path,
               "-o", exe_path], timeout=600, cwd=WORK)
log(f"compile rc={rc}")
if rc != 0:
    for ln in out.splitlines():
        if "error" in ln.lower() or "warning" in ln.lower():
            log(f"   {ln.strip()[:220]}")
    log("BENCHJOB FAILED AT COMPILE")
    sys.exit(0)

rc, out = run([exe_path], timeout=900, cwd=WORK)
log(f"run rc={rc}")
log(out)
log("BENCHJOB DONE")
