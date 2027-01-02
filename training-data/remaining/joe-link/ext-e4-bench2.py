# ext-e4-bench2.py -- E4 main job v2. v1 measured ~0 ms because LLVM
# proved the `threadIdx.x == 9999` sink dead (workitem-id range < 1024)
# and eliminated the loops. Fix: every thread unconditionally stores
# its accumulator sum to global memory (an unremovable side effect),
# per-variant sync + error checks, and a host readback checksum.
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


SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

typedef int v2i32 __attribute__((ext_vector_type(2)));
typedef int v8i32 __attribute__((ext_vector_type(8)));
typedef float v8f32 __attribute__((ext_vector_type(8)));
typedef __fp16 v8f16 __attribute__((ext_vector_type(8)));

#define IU4(a, b, c) __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(false, a, false, b, c, false)
#define IU8(a, b, c) __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a, false, b, c, false)
#define FP8(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c)
#define F16(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c)

__global__ void k_iu4(int *out, int iters) {
  v2i32 a = {(int)threadIdx.x + 1, (int)threadIdx.x + 3};
  v2i32 b = {(int)threadIdx.x + 5, (int)threadIdx.x + 7};
  v8i32 c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {}, c6 = {}, c7 = {};
  for (int i = 0; i < iters; i++) {
    c0 = IU4(a, b, c0); c1 = IU4(a, b, c1); c2 = IU4(a, b, c2);
    c3 = IU4(a, b, c3); c4 = IU4(a, b, c4); c5 = IU4(a, b, c5);
    c6 = IU4(a, b, c6); c7 = IU4(a, b, c7);
  }
  int s = c0[0]+c1[1]+c2[2]+c3[3]+c4[4]+c5[5]+c6[6]+c7[7];
  out[(blockIdx.x * blockDim.x + threadIdx.x) & 63] = s;
}
__global__ void k_iu8(int *out, int iters) {
  v2i32 a = {(int)threadIdx.x + 1, (int)threadIdx.x + 3};
  v2i32 b = {(int)threadIdx.x + 5, (int)threadIdx.x + 7};
  v8i32 c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {}, c6 = {}, c7 = {};
  for (int i = 0; i < iters; i++) {
    c0 = IU8(a, b, c0); c1 = IU8(a, b, c1); c2 = IU8(a, b, c2);
    c3 = IU8(a, b, c3); c4 = IU8(a, b, c4); c5 = IU8(a, b, c5);
    c6 = IU8(a, b, c6); c7 = IU8(a, b, c7);
  }
  int s = c0[0]+c1[1]+c2[2]+c3[3]+c4[4]+c5[5]+c6[6]+c7[7];
  out[(blockIdx.x * blockDim.x + threadIdx.x) & 63] = s;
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
  out[(blockIdx.x * blockDim.x + threadIdx.x) & 63] = (int)s;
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
  out[(blockIdx.x * blockDim.x + threadIdx.x) & 63] = (int)s;
}

typedef void (*kern_t)(int *, int);

static void bench(kern_t k, int *dout, long long ops_per_wmma,
                  int iters, int blocks, int threads, const char *name) {
  k<<<blocks, threads>>>(dout, iters / 10);
  hipError_t err = hipDeviceSynchronize();
  if (err != hipSuccess) {
    printf("%s: WARMUP ERROR %s\n", name, hipGetErrorString(err));
    fflush(stdout);
    return;
  }
  long long waves = (long long)blocks * threads / 32;
  long long total_ops = waves * (long long)iters * 8 * ops_per_wmma;
  double best = 1e30;
  for (int rep = 0; rep < 5; rep++) {
    hipEvent_t s, e;
    hipEventCreate(&s); hipEventCreate(&e);
    hipEventRecord(s);
    k<<<blocks, threads>>>(dout, iters);
    hipEventRecord(e);
    err = hipEventSynchronize(e);
    if (err != hipSuccess) {
      printf("%s: RUN ERROR %s\n", name, hipGetErrorString(err));
      fflush(stdout);
      return;
    }
    float ms = 0.0f;
    hipEventElapsedTime(&ms, s, e);
    double tops = (double)total_ops / (ms / 1000.0) / 1e12;
    printf("%s rep%d: %.3f ms -> %.2f TOPS\n", name, rep, ms, tops);
    fflush(stdout);
    if (ms < best) best = ms;
    hipEventDestroy(s); hipEventDestroy(e);
  }
  double tops = (double)total_ops / (best / 1000.0) / 1e12;
  printf("%s BEST: %.2f TOPS\n", name, tops);
  fflush(stdout);
}

int main(int argc, char **argv) {
  hipDeviceProp_t prop;
  hipGetDeviceProperties(&prop, 0);
  printf("device: %s, MPs %d, clock %d MHz, warp %d\n", prop.name,
         prop.multiProcessorCount, prop.clockRate / 1000, prop.warpSize);
  size_t free_b = 0, tot_b = 0;
  hipMemGetInfo(&free_b, &tot_b);
  printf("vram free %.2f / %.2f GiB\n", free_b / 1073741824.0,
         tot_b / 1073741824.0);
  int *dout = nullptr;
  hipMalloc(&dout, 64 * sizeof(int));
  hipMemset(dout, 0, 64 * sizeof(int));
  const int blocks = 512, threads = 256;
  const int iters = 60000;
  bench(k_iu4, dout, 2LL*16*16*32, iters, blocks, threads, "iu4_k32");
  bench(k_iu8, dout, 2LL*16*16*16, iters, blocks, threads, "iu8_k16");
  bench(k_fp8, dout, 2LL*16*16*16, iters, blocks, threads, "fp8_k16");
  bench(k_f16, dout, 2LL*16*16*16, iters, blocks, threads, "f16_k16");
  int h[64];
  hipMemcpy(h, dout, sizeof(h), hipMemcpyDeviceToHost);
  long long sum = 0;
  for (int i = 0; i < 64; i++) sum += h[i];
  printf("readback checksum (proves kernels ran): %lld\n", sum);
  hipFree(dout);
  printf("BENCH DONE\n");
  return 0;
}
"""

src_path = os.path.join(WORK, "wmma_bench2.hip")
with open(src_path, "w") as f:
    f.write(SRC)
exe_path = os.path.join(WORK, "wmma_bench2.exe")
rc, out = run([HIPCC, "--offload-arch=gfx1201", "-O3", src_path,
               "-o", exe_path], timeout=600, cwd=WORK)
log(f"compile rc={rc}")
if rc != 0:
    for ln in out.splitlines():
        if "error" in ln.lower():
            log(f"   {ln.strip()[:220]}")
    log("BENCHJOB FAILED AT COMPILE")
    sys.exit(0)

rc, out = run([exe_path], timeout=900, cwd=WORK)
log(f"run rc={rc}")
log(out)
log("BENCHJOB DONE")
