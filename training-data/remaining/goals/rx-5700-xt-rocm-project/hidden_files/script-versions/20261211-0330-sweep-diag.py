#!/usr/bin/env python3
"""Diagnose the override sweep's anomalies:
- 3 fixed shapes and 4 untouched shapes read ~half speed in the
  sweep although the picks are verified correct.
- The sweep stopped at shape 116/128.
proof3 prints heuristic[0]'s workspace size and times it with its
own workspace and with a forced 512 MB workspace, stock vs override.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"

SRC = r'''
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#define HK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIP_ERR %s\n", hipGetErrorString(e)); return 3; } }while(0)
#define CK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("BLAS_ERR %d\n", (int)s); return 4; } }while(0)
static double timeit(hipblasLtHandle_t h, hipblasLtMatmulDesc_t desc,
    void* dA, hipblasLtMatrixLayout_t A, void* dB, hipblasLtMatrixLayout_t B,
    void* dC, hipblasLtMatrixLayout_t C, void* dD, hipblasLtMatrixLayout_t D,
    hipblasLtMatmulAlgo_t* algo, void* dws, size_t wsbytes, int M, int N, int K){
    float alpha = 1.0f, beta = 0.0f;
    auto st = hipblasLtMatmul(h, desc, &alpha, dA, A, dB, B, &beta, dC, C, dD, D, algo, dws, wsbytes, 0);
    if(st != HIPBLAS_STATUS_SUCCESS){ printf("RUN_ERR %d\n", (int)st); return -1; }
    HK(hipDeviceSynchronize());
    hipEvent_t e0, e1; HK(hipEventCreate(&e0)); HK(hipEventCreate(&e1));
    const int REPS = 200;
    HK(hipEventRecord(e0, 0));
    for(int r = 0; r < REPS; r++)
        hipblasLtMatmul(h, desc, &alpha, dA, A, dB, B, &beta, dC, C, dD, D, algo, dws, wsbytes, 0);
    HK(hipEventRecord(e1, 0)); HK(hipEventSynchronize(e1));
    float ms = 0; HK(hipEventElapsedTime(&ms, e0, e1));
    HK(hipEventDestroy(e0)); HK(hipEventDestroy(e1));
    return 2.0 * M * N * K / (ms / REPS * 1e-3) / 1e12;
}
int main(int argc, char** argv){
    int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
    int ndev = 0; HK(hipGetDeviceCount(&ndev));
    int dev = -1;
    for(int i = 0; i < ndev; i++){
        hipDeviceProp_t p; HK(hipGetDeviceProperties(&p, i));
        if(strstr(p.gcnArchName, "gfx1201")) dev = i;
    }
    if(dev < 0){ printf("NO_GFX1201\n"); return 2; }
    HK(hipSetDevice(dev));
    hipblasLtHandle_t h; CK(hipblasLtCreate(&h));
    hipblasLtMatmulDesc_t desc; CK(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    hipblasOperation_t opN = HIPBLAS_OP_N;
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    hipblasLtMatrixLayout_t A, B, C, D;
    CK(hipblasLtMatrixLayoutCreate(&A, HIP_R_16F, M, K, M));
    CK(hipblasLtMatrixLayoutCreate(&B, HIP_R_16F, K, N, K));
    CK(hipblasLtMatrixLayoutCreate(&C, HIP_R_16F, M, N, M));
    CK(hipblasLtMatrixLayoutCreate(&D, HIP_R_16F, M, N, M));
    void *dA, *dB, *dC, *dD;
    HK(hipMalloc(&dA, (size_t)M*K*2)); HK(hipMalloc(&dB, (size_t)K*N*2));
    HK(hipMalloc(&dC, (size_t)M*N*2)); HK(hipMalloc(&dD, (size_t)M*N*2));
    HK(hipMemset(dA, 0x3c, (size_t)M*K*2)); HK(hipMemset(dB, 0x3c, (size_t)K*N*2));
    HK(hipMemset(dC, 0, (size_t)M*N*2)); HK(hipMemset(dD, 0, (size_t)M*N*2));
    const size_t MAXWS = (size_t)1 << 29;
    void* dws = nullptr; HK(hipMalloc(&dws, MAXWS));
    hipblasLtMatmulPreference_t pref; CK(hipblasLtMatmulPreferenceCreate(&pref));
    size_t ws = MAXWS;
    CK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    std::vector<hipblasLtMatmulHeuristicResult_t> res(1024);
    int cnt = 0;
    CK(hipblasLtMatmulAlgoGetHeuristic(h, desc, A, B, C, D, pref, 1024, res.data(), &cnt));
    hipblasLtMatmulAlgo_t algo = res[0].algo;
    unsigned char idb[16]; memcpy(idb, &algo, 16);
    char idhex[40]; for(int i = 0; i < 16; i++) sprintf(idhex + 2*i, "%02x", idb[i]);
    double tfOwn = timeit(h, desc, dA, A, dB, B, dC, C, dD, D, &algo, dws, res[0].workspaceSize, M, N, K);
    double tfBig = timeit(h, desc, dA, A, dB, B, dC, C, dD, D, &algo, dws, MAXWS, M, N, K);
    printf("PROOF3 M=%d N=%d K=%d id=%s ws=%zu tfOwnWS=%.2f tf512MB=%.2f\n", M, N, K, idhex, res[0].workspaceSize, tfOwn, tfBig);
    return 0;
}
'''

def run(cmd, timeout=600, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

print(run("tail -4 screen-override-results.txt"), flush=True)
with open(os.path.join(WORK, "proof3.cpp"), "w") as f:
    f.write(SRC)
print(run("hipcc -O2 -o proof1201c proof3.cpp -lhipblaslt 2>&1 | head -5; ls -la proof1201c"), flush=True)
for tag, args in (("640_2048", "640 2048 2048"), ("1920_2048", "1920 2048 2048"),
                  ("1024_2048", "1024 2048 2048"), ("6656_4096", "6656 4096 4096")):
    print("STOCK_" + tag, run(f"timeout 300 ./proof1201c {args} 2>&1 | grep -E 'PROOF3|ERR|Segmentation'", 400), flush=True)
    print("OVER_" + tag, run(f"timeout 300 ./proof1201c {args} 2>&1 | grep -E 'PROOF3|ERR|Segmentation'", 400,
                             extra_env={"HIPBLASLT_TENSILE_LIBPATH": SIDE}), flush=True)
print("DONE_SWEEP_DIAG", flush=True)
