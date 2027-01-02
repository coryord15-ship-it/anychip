#!/usr/bin/env python3
"""Find the candidate that kills the sweep at M=6656 @ 4096 under
the override. screen1 times candidates one by one for a single
shape, printing TRY <i> <id> before each run so the last TRY line
before death names the culprit. Runs stock first (control), then
override. Then locates the culprit's home file.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
PYLIBS = os.path.join(WORK, "pylibs")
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
    std::vector<hipblasLtMatmulHeuristicResult_t> res(1024);
    int cnt = 0;
    CK(hipblasLtMatmulAlgoGetHeuristic(h, desc, A, B, C, D, pref, 1024, res.data(), &cnt));
    printf("CANDIDATES %d\n", cnt); fflush(stdout);
    float alpha = 1.0f, beta = 0.0f;
    for(int i = 0; i < cnt; i++){
        if(res[i].state != HIPBLAS_STATUS_SUCCESS) continue;
        hipblasLtMatmulAlgo_t algo = res[i].algo;
        size_t need = res[i].workspaceSize;
        unsigned char idb[16]; memcpy(idb, &algo, 16);
        char idhex[40]; for(int j = 0; j < 16; j++) sprintf(idhex + 2*j, "%02x", idb[j]);
        printf("TRY i=%d id=%s ws=%zu\n", i, idhex, need); fflush(stdout);
        if(need > MAXWS){ printf("SKIP_WS\n"); fflush(stdout); continue; }
        auto st = hipblasLtMatmul(h, desc, &alpha, dA, A, dB, B, &beta, dC, C, dD, D, &algo, dws, need, 0);
        if(st != HIPBLAS_STATUS_SUCCESS){ printf("RUN_ERR %d\n", (int)st); fflush(stdout); continue; }
        HK(hipDeviceSynchronize());
        printf("OK i=%d\n", i); fflush(stdout);
    }
    printf("SCREEN1_DONE\n");
    return 0;
}
'''

def run(cmd, timeout=900, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

with open(os.path.join(WORK, "screen1.cpp"), "w") as f:
    f.write(SRC)
print(run("hipcc -O2 -o screen1 screen1.cpp -lhipblaslt 2>&1 | head -5; ls -la screen1"), flush=True)
print("STOCK_RUN", run("timeout 600 ./screen1 6656 4096 4096 > s1_stock.txt 2>&1; echo rc=$?; tail -2 s1_stock.txt", 700), flush=True)
print("OVER_RUN", run("timeout 600 ./screen1 6656 4096 4096 > s1_over.txt 2>&1; echo rc=$?; tail -3 s1_over.txt", 700,
                      extra_env={"HIPBLASLT_TENSILE_LIBPATH": SIDE}), flush=True)
print("DONE_SCREEN1_CRASH", flush=True)
