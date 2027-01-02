#!/usr/bin/env python3
"""Separate the layers of the iGPU MoE crash:
 1) A raw rocBLAS SGEMM on the iGPU (gfx1036), verified
    against the CPU. If this passes, stock rocBLAS does math
    on the iGPU and the MoE crash lives in ggml's kernels.
    If it fails, the wall is the library itself.
 2) The 35B bench on the iGPU with just ONE layer on it
    (-ngl 1), capturing the lines right before any abort.
The live Q-tip server is not touched.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
BTRI = "~/src/llama.cpp/build-hip-triple"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"

CPP = r"""
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <vector>
int main() {
    int n = 0; hipGetDeviceCount(&n);
    int dev = -1;
    for (int i = 0; i < n; i++) {
        hipDeviceProp_t p; hipGetDeviceProperties(&p, i);
        printf("DEV %d: %s arch=%s\n", i, p.name, p.gcnArchName);
        if (strstr(p.gcnArchName, "gfx1036")) dev = i;
    }
    if (dev < 0) { printf("NO_GFX1036\n"); return 1; }
    hipSetDevice(dev);
    const int M = 1024, N = 1024, K = 1024;
    std::vector<float> a(M*K), b(K*N), c(M*N), ref(M*N);
    for (int i = 0; i < M*K; i++) a[i] = (rand() % 17 - 8) / 8.0f;
    for (int i = 0; i < K*N; i++) b[i] = (rand() % 17 - 8) / 8.0f;
    float *da, *db, *dc;
    hipMalloc(&da, sizeof(float)*M*K); hipMalloc(&db, sizeof(float)*K*N); hipMalloc(&dc, sizeof(float)*M*N);
    hipMemcpy(da, a.data(), sizeof(float)*M*K, hipMemcpyHostToDevice);
    hipMemcpy(db, b.data(), sizeof(float)*K*N, hipMemcpyHostToDevice);
    rocblas_handle h; rocblas_status st = rocblas_create_handle(&h);
    printf("CREATE_STATUS: %d\n", (int)st);
    if (st != rocblas_status_success) return 2;
    float alpha = 1.0f, beta = 0.0f;
    st = rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none,
                       M, N, K, &alpha, da, M, db, K, &beta, dc, M);
    printf("SGEMM_STATUS: %d\n", (int)st);
    hipError_t he = hipDeviceSynchronize();
    printf("SYNC: %d\n", (int)he);
    if (st != rocblas_status_success) return 3;
    hipMemcpy(c.data(), dc, sizeof(float)*M*N, hipMemcpyDeviceToHost);
    double maxerr = 0;
    for (int j = 0; j < N; j++) for (int i = 0; i < M; i++) {
        double s = 0; for (int k = 0; k < K; k++) s += (double)a[k*M+i] * b[j*K+k];
        double e = fabs(s - c[j*M+i]); if (e > maxerr) maxerr = e;
    }
    printf("SGEMM_MAX_ERR: %g\n", maxerr);
    printf("ROCBLAS_IGPU_OK\n");
    return 0;
}
"""

def run(cmd, timeout=300, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

src = os.path.join(WORK, "rocblas_igpu_gemm.cpp")
with open(src, "w") as f:
    f.write(CPP)
exe = os.path.join(WORK, "rocblas_igpu_gemm")
rc, out = run(f"hipcc -O2 --offload-arch=gfx1036 {src} -o {exe} -lrocblas 2>&1 | tail -3", 600)
print(f"COMPILE rc={rc}: " + out.replace("\n", " | ")[:300], flush=True)
if rc == 0:
    rc, out = run(f"timeout 300 {exe} 2>&1 | tail -10", 330)
    print(f"ROCBLAS_PROBE rc={rc}: " + out.replace("\n", " | ")[:800], flush=True)

bench = os.path.join(BTRI, "bin/llama-bench")
rc, out = run(f"timeout 600 {bench} -m \"{MODEL}\" -ngl 1 -p 128 -n 32 2>&1 | tail -25", 660,
              {"HIP_VISIBLE_DEVICES": "2"})
print(f"BENCH_NGL1 rc={rc}: " + out.replace("\n", " | ")[-1100:], flush=True)
print("DONE_ROCBLAS_IGPU", flush=True)
