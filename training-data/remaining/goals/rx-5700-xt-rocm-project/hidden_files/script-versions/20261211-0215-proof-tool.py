#!/usr/bin/env python3
"""Build proof1201: a single-shape tool that asks hipBLASLt for its
default pick (heuristic result 0), prints that algo's id bytes, and
times it. Run stock vs override at the test shape and a control.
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
    std::vector<hipblasLtMatmulHeuristicResult_t> res(8);
    int cnt = 0;
    CK(hipblasLtMatmulAlgoGetHeuristic(h, desc, A, B, C, D, pref, 8, res.data(), &cnt));
    hipblasLtMatmulAlgo_t algo = res[0].algo;
    unsigned char idb[16]; memcpy(idb, &algo, 16);
    char idhex[40]; for(int i = 0; i < 16; i++) sprintf(idhex + 2*i, "%02x", idb[i]);
    float alpha = 1.0f, beta = 0.0f;
    auto st = hipblasLtMatmul(h, desc, &alpha, dA, A, dB, B, &beta, dC, C, dD, D, &algo, dws, res[0].workspaceSize, 0);
    if(st != HIPBLAS_STATUS_SUCCESS){ printf("RUN_ERR %d\n", (int)st); return 5; }
    HK(hipDeviceSynchronize());
    hipEvent_t e0, e1; HK(hipEventCreate(&e0)); HK(hipEventCreate(&e1));
    const int REPS = 30;
    HK(hipEventRecord(e0, 0));
    for(int r = 0; r < REPS; r++)
        hipblasLtMatmul(h, desc, &alpha, dA, A, dB, B, &beta, dC, C, dD, D, &algo, dws, res[0].workspaceSize, 0);
    HK(hipEventRecord(e1, 0)); HK(hipEventSynchronize(e1));
    float ms = 0; HK(hipEventElapsedTime(&ms, e0, e1));
    double tf = 2.0 * M * N * K / (ms / REPS * 1e-3) / 1e12;
    printf("PROOF M=%d N=%d K=%d defaultId=%s defaultTF=%.2f\n", M, N, K, idhex, tf);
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

with open(os.path.join(WORK, "proof.cpp"), "w") as f:
    f.write(SRC)
print(run("hipcc -O2 -o proof1201 proof.cpp -lhipblaslt 2>&1 | head -5; ls -la proof1201"), flush=True)
for tag, args, extra in (
    ("STOCK_1024", "1024 2048 2048", None),
    ("OVERRIDE_1024", "1024 2048 2048", {"HIPBLASLT_TENSILE_LIBPATH": SIDE}),
    ("CTRL_STOCK", "2048 4096 4096", None),
    ("CTRL_OVERRIDE", "2048 4096 4096", {"HIPBLASLT_TENSILE_LIBPATH": SIDE}),
):
    print(tag, run(f"timeout 300 ./proof1201 {args} 2>&1 | grep -E 'PROOF|ERR'", 400, extra_env=extra), flush=True)
print("DONE_PROOF_TOOL", flush=True)
