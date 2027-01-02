import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W19 attempt matrix v2: modelled line-by-line on the proven
n268 construction (preference object, OP_T A layout). Adds scale-mode
attributes: OUTER_VEC_32F (RowWise) on A and/or B, x output types
fp32/bf16/fp16. GetHeuristic count + one matmul per combo."""
import subprocess, time, json, os
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
SRC = r'''
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
static const int M = 256, N = 256, K = 4096;
void try_combo(hipblasLtHandle_t H, void* dA, void* dB, void* sA, void* sB, void* ws,
               int aMode, int bMode, hipDataType outT, const char* tag) {
    hipblasLtMatmulDesc_t op; hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    hipblasOperation_t oa = HIPBLAS_OP_T, ob = HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &oa, sizeof(oa));
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &ob, sizeof(ob));
    void* pA = sA; void* pB = sB;
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pA, sizeof(pA));
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pB, sizeof(pB));
    if (aMode >= 0) hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &aMode, sizeof(aMode));
    if (bMode >= 0) hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &bMode, sizeof(bMode));
    hipblasLtMatrixLayout_t la, lb, lc;
    hipblasLtMatrixLayoutCreate(&la, HIP_R_8F_E4M3, K, M, K);
    hipblasLtMatrixLayoutCreate(&lb, HIP_R_8F_E4M3, K, N, K);
    hipblasLtMatrixLayoutCreate(&lc, outT, M, N, M);
    hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
    uint64_t wsb = (uint64_t)256 << 20;
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
    hipblasLtMatmulHeuristicResult_t hr[8]; int nres = 0;
    auto st = hipblasLtMatmulAlgoGetHeuristic(H, op, la, lb, lc, lc, pref, 8, hr, &nres);
    printf("%s heuristic=%d count=%d", tag, (int)st, nres);
    if (st == HIPBLAS_STATUS_SUCCESS && nres > 0) {
        void* dD; size_t osz = (outT == HIP_R_32F) ? 4 : 2;
        hipMalloc(&dD, (size_t)M * N * osz); hipMemset(dD, 0, (size_t)M * N * osz);
        float alpha = 1.f, beta = 0.f;
        auto st2 = hipblasLtMatmul(H, op, &alpha, dA, la, dB, lb, &beta, dD, lc, dD, lc, &hr[0].algo, ws, (size_t)256 << 20, 0);
        auto se = hipDeviceSynchronize();
        printf(" pick=%d matmul=%d sync=%d", hipblaslt_ext::getIndexFromAlgo(hr[0].algo), (int)st2, (int)se);
        hipFree(dD);
    }
    printf("\n"); fflush(stdout);
    hipblasLtMatmulDescDestroy(op); hipblasLtMatmulPreferenceDestroy(pref);
}
int main() {
    setenv("TENSILE_AUTO_GSU_ALGO", "1", 0);
    int ndev = 0; hipGetDeviceCount(&ndev); int dev = -1;
    for (int i = 0; i < ndev; i++) { hipDeviceProp_t pr; hipGetDeviceProperties(&pr, i);
        if (std::string(pr.name).find("9070 XT") != std::string::npos) { dev = i; break; } }
    if (dev < 0) { printf("NO 9070\n"); return 3; }
    hipSetDevice(dev);
    void *dA, *dB, *sA, *sB, *ws;
    hipMalloc(&dA, (size_t)M * K); hipMalloc(&dB, (size_t)K * N);
    hipMemset(dA, 0x2A, (size_t)M * K); hipMemset(dB, 0x2A, (size_t)K * N);
    hipMalloc(&sA, 4096 * 4); hipMalloc(&sB, 4096 * 4); hipMalloc(&ws, (size_t)256 << 20);
    std::vector<float> hv(4096, 0.01f);
    hipMemcpy(sA, hv.data(), 4096 * 4, hipMemcpyHostToDevice);
    hipMemcpy(sB, hv.data(), 4096 * 4, hipMemcpyHostToDevice);
    hipblasLtHandle_t H; hipblasLtCreate(&H);
    const int OUTER = 3;
    try_combo(H, dA, dB, sA, sB, ws, -1, -1, HIP_R_32F, "scalar_scalar_fp32out");
    try_combo(H, dA, dB, sA, sB, ws, -1, -1, HIP_R_16BF, "scalar_scalar_bf16out");
    try_combo(H, dA, dB, sA, sB, ws, OUTER, -1, HIP_R_32F, "outerA_scalarB_fp32out");
    try_combo(H, dA, dB, sA, sB, ws, OUTER, -1, HIP_R_16BF, "outerA_scalarB_bf16out");
    try_combo(H, dA, dB, sA, sB, ws, OUTER, -1, HIP_R_16F, "outerA_scalarB_fp16out");
    try_combo(H, dA, dB, sA, sB, ws, OUTER, OUTER, HIP_R_32F, "outer_outer_fp32out");
    try_combo(H, dA, dB, sA, sB, ws, OUTER, OUTER, HIP_R_16BF, "outer_outer_bf16out");
    try_combo(H, dA, dB, sA, sB, ws, OUTER, OUTER, HIP_R_16F, "outer_outer_fp16out");
    return 0;
}
'''
os.makedirs(os.path.expanduser('~/why-phase/w19'), exist_ok=True)
open(os.path.expanduser('~/why-phase/w19/w19.cpp'), 'w').write(SRC)
r = subprocess.run('cd ~/why-phase/w19 && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 w19.cpp -o w19 -lhipblaslt > build.log 2>&1; echo RC=$?; grep -E "error" build.log | head -5',
                   shell=True, capture_output=True, text=True)
hb('build: ' + (r.stdout + r.stderr)[-400:])
r = subprocess.run('cd ~/why-phase/w19 && ./w19', shell=True, capture_output=True, text=True, timeout=600)
hb('run:\n' + r.stdout[-1800:] + r.stderr[-200:])
with open(os.path.expanduser('~/fp8-2000-run-out/why2_w19.json'), 'w') as fh: json.dump({'raw': r.stdout}, fh, indent=1)
hb('WROTE why2_w19.json')
print('DONE')
