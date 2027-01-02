#!/usr/bin/env python3
"""Method 2 for the iGPU: HSA_OVERRIDE_GFX_VERSION=10.3.0 —
present the gfx1036 iGPU to the runtime as its gfx1030
sibling, so rocBLAS loads its native 1030 tables instead of
crashing. Parts:
 A) the rocBLAS SGEMM probe (device picked by name) under
    the override, verified against the CPU.
 B) llama-bench built for gfx1030: the 0.5B dense sanity,
    then the 35B with 10 layers on the iGPU (the MoE test
    that dumped core without the override).
The live Q-tip server is not touched.
"""
import subprocess, time, os

HOME = "~"
SRC = os.path.join(HOME, "src/llama.cpp")
WORK = "~/joe-link/gap-probe"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
MODEL05 = "~/l2r/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
OVR = {"HSA_OVERRIDE_GFX_VERSION": "10.3.0"}

CPP_FIX = r"""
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
        if (strstr(p.name, "Radeon Graphics")) dev = i;
    }
    if (dev < 0) { printf("NO_IGPU\n"); return 1; }
    hipSetDevice(dev);
    const int M = 1024, N = 1024, K = 1024;
    std::vector<float> a(M*K), b(K*N), c(M*N);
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

def streamed(cmd, logpath, cap, label):
    t0 = time.time()
    with open(logpath, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT,
                             env={**os.environ, "PATH": "/opt/rocm/bin:" + os.environ.get("PATH", "")})
        while p.poll() is None:
            el = time.time() - t0
            if el > cap:
                p.kill()
                return -99, int(el)
            print(f"PROGRESS {label} {int(el)}s", flush=True)
            try:
                p.wait(timeout=45)
            except subprocess.TimeoutExpired:
                pass
    return p.returncode, int(time.time() - t0)

src = os.path.join(WORK, "rocblas_igpu_gemm2.cpp")
with open(src, "w") as f:
    f.write(CPP_FIX)
exe = os.path.join(WORK, "rocblas_igpu_gemm2")
rc, out = run(f"hipcc -O2 --offload-arch=gfx1030 {src} -o {exe} -lrocblas 2>&1 | tail -2", 600)
print(f"COMPILE1030 rc={rc}: " + out.replace("\n", " | ")[:200], flush=True)
if rc == 0:
    rc, out = run(f"timeout 300 {exe} 2>&1 | grep -vE 'TensileLibrary' | tail -8", 330, OVR)
    print(f"ROCBLAS_OVR rc={rc}: " + out.replace("\n", " | ")[:700], flush=True)

bld = os.path.join(SRC, "build-hip-gfx1030")
bench = os.path.join(bld, "bin/llama-bench")
if not os.path.exists(bench):
    rc, out = run(f"cmake -S {SRC} -B {bld} -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1030 "
                  f"-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF 2>&1 | tail -2", 300)
    print(f"CONFIG1030 rc={rc}", flush=True)
    rc, secs = streamed(f"cmake --build {bld} --target llama-bench -j 8",
                        os.path.join(WORK, "bench1030-build.log"), 1800, "build1030")
    print(f"BUILD1030 rc={rc} secs={secs}", flush=True)
if os.path.exists(bench):
    env = dict(OVR); env["HIP_VISIBLE_DEVICES"] = "2"
    rc, out = run(f"timeout 300 {bench} -m {MODEL05} -ngl 99 -p 128 -n 32 2>&1 | tail -5", 330, env)
    print(f"BENCH05_OVR rc={rc}: " + out.replace("\n", " | ")[:600], flush=True)
    rc, out = run(f"timeout 900 {bench} -m \"{MODEL}\" -ngl 10 -p 128 -n 32 2>&1 | tail -6", 960, env)
    print(f"BENCH35_MOE_OVR rc={rc}: " + out.replace("\n", " | ")[:800], flush=True)
print("DONE_HSA_OVERRIDE", flush=True)
