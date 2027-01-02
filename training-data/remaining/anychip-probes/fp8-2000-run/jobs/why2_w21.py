import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W21: Triton-era batched-broadcast asymmetry (#464) hunted in
the hipBLASLt strided-batched lane: zero-stride arms on rectangular
shapes where the tile schedule makes one operand the re-read one,
then the mirrored shape. Saving should follow the re-read operand
if the schedule story is true."""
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
void run(hipblasLtHandle_t H, long M, long N, long K, long B, long sA, long sB, const char* tag) {
    hipblasLtMatmulDesc_t op; hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    hipblasOperation_t oa = HIPBLAS_OP_T, ob = HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &oa, sizeof(oa));
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &ob, sizeof(ob));
    float one = 1.0f; void *sAp, *sBp;
    hipMalloc(&sAp, 4); hipMalloc(&sBp, 4);
    hipMemcpy(sAp, &one, 4, hipMemcpyHostToDevice); hipMemcpy(sBp, &one, 4, hipMemcpyHostToDevice);
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sAp, sizeof(sAp));
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sBp, sizeof(sBp));
    hipblasLtMatrixLayout_t la, lb, lc;
    hipblasLtMatrixLayoutCreate(&la, HIP_R_8F_E4M3, K, M, K);
    hipblasLtMatrixLayoutCreate(&lb, HIP_R_8F_E4M3, K, N, K);
    hipblasLtMatrixLayoutCreate(&lc, HIP_R_32F, M, N, M);
    int bc = (int)B; int64_t oA = sA, oB = sB, oD = (int64_t)M * N;
    hipblasLtMatrixLayoutSetAttribute(la, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(lb, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(lc, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(la, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &oA, sizeof(oA));
    hipblasLtMatrixLayoutSetAttribute(lb, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &oB, sizeof(oB));
    hipblasLtMatrixLayoutSetAttribute(lc, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &oD, sizeof(oD));
    hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
    uint64_t wsb = (uint64_t)256 << 20;
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
    hipblasLtMatmulHeuristicResult_t hr[4]; int nres = 0;
    auto st = hipblasLtMatmulAlgoGetHeuristic(H, op, la, lb, lc, lc, pref, 1, hr, &nres);
    if (st || !nres) { printf("%s HEURISTIC_FAIL %d nres=%d\n", tag, (int)st, nres); fflush(stdout); return; }
    void *dA, *dB, *dD, *ws;
    hipMalloc(&dA, (size_t)M * K * B); hipMalloc(&dB, (size_t)K * N * B);
    hipMalloc(&dD, (size_t)M * N * 4 * B); hipMalloc(&ws, (size_t)256 << 20);
    hipMemset(dA, 0x2A, (size_t)M * K * B); hipMemset(dB, 0x2A, (size_t)K * N * B);
    float alpha = 1.f, beta = 0.f;
    auto call = [&]() { return hipblasLtMatmul(H, op, &alpha, dA, la, dB, lb, &beta, dD, lc, dD, lc, &hr[0].algo, ws, (size_t)256 << 20, 0); };
    call(); hipDeviceSynchronize();
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    for (int i = 0; i < 200; i++) call();
    hipEventRecord(e1); hipDeviceSynchronize();
    float ms; hipEventElapsedTime(&ms, e0, e1);
    printf("%s pick=%d per_gemm_us=%.3f\n", tag, hipblaslt_ext::getIndexFromAlgo(hr[0].algo), ms * 1000.0 / 200.0 / B);
    fflush(stdout);
    hipFree(dA); hipFree(dB); hipFree(dD); hipFree(ws); hipFree(sAp); hipFree(sBp);
    hipblasLtMatmulDescDestroy(op); hipblasLtMatmulPreferenceDestroy(pref);
}
int main() {
    setenv("TENSILE_AUTO_GSU_ALGO", "1", 0);
    int ndev = 0; hipGetDeviceCount(&ndev); int dev = -1;
    for (int i = 0; i < ndev; i++) { hipDeviceProp_t pr; hipGetDeviceProperties(&pr, i);
        if (std::string(pr.name).find("9070 XT") != std::string::npos) { dev = i; break; } }
    hipSetDevice(dev);
    hipblasLtHandle_t H; hipblasLtCreate(&H);
    const long K = 4096;
    // tall-M shape: B operand (4096x128) is re-read across 4 M-tile rows
    run(H, 512, 128, K, 64, 512 * K, K * 128, "tallM_both_real");
    run(H, 512, 128, K, 64, 0, K * 128, "tallM_A_zero");
    run(H, 512, 128, K, 64, 512 * K, 0, "tallM_B_zero");
    // wide-N mirror: A operand (128x4096) is re-read across 4 N-tile columns
    run(H, 128, 512, K, 64, 128 * K, K * 512, "wideN_both_real");
    run(H, 128, 512, K, 64, 0, K * 512, "wideN_A_zero");
    run(H, 128, 512, K, 64, 128 * K, 0, "wideN_B_zero");
    // batch-count dependence at the #464-like square shape
    run(H, 128, 128, K, 8, 128 * K, K * 128, "sq_B8_both_real");
    run(H, 128, 128, K, 8, 128 * K, 0, "sq_B8_B_zero");
    run(H, 128, 128, K, 256, 128 * K, K * 128, "sq_B256_both_real");
    run(H, 128, 128, K, 256, 128 * K, 0, "sq_B256_B_zero");
    return 0;
}
'''
os.makedirs(os.path.expanduser('~/why-phase/w21'), exist_ok=True)
open(os.path.expanduser('~/why-phase/w21/w21.cpp'), 'w').write(SRC)
r = subprocess.run('cd ~/why-phase/w21 && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 w21.cpp -o w21 -lhipblaslt > build.log 2>&1; echo RC=$?; grep -E "error" build.log | head -5',
                   shell=True, capture_output=True, text=True)
hb('build: ' + (r.stdout + r.stderr)[-300:])
r = subprocess.run('cd ~/why-phase/w21 && ./w21', shell=True, capture_output=True, text=True, timeout=900)
hb('run:\n' + r.stdout[-1500:] + r.stderr[-200:])
with open(os.path.expanduser('~/fp8-2000-run-out/why2_w21.json'), 'w') as fh: json.dump({'raw': r.stdout}, fh, indent=1)
hb('WROTE why2_w21.json')
print('DONE')
