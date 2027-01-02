import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W19 attempt matrix: hipBLASLt FP8 TN with OUTER_VEC_32F
(RowWise) scale modes vs output type. GetSolutionCount + one real
matmul per combination; scalar-mode controls included."""
import subprocess, time, json, os
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
SRC = r'''
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
static const int M = 256, N = 256, K = 4096;
int try_combo(hipblasLtHandle_t h, int aMode, int bMode, hipDataType outT, const char* tag) {
    hipblasLtMatmulDesc_t desc;
    if (hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) { printf("%s DESC_FAIL\n", tag); return 0; }
    int rc = 0;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &rc, sizeof(rc)); // placeholder no-op guard
    int ta = 0, tb = 1; // A row-major (no trans), B col-major storage => TN
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    void *dA, *dB, *dD, *sA, *sB;
    hipMalloc(&dA, (size_t)M * K); hipMalloc(&dB, (size_t)K * N);
    hipMemset(dA, 0x2A, (size_t)M * K); hipMemset(dB, 0x2A, (size_t)K * N);
    size_t outElem = (outT == HIP_R_32F) ? 4 : 2;
    hipMalloc(&dD, (size_t)M * N * outElem); hipMemset(dD, 0, (size_t)M * N * outElem);
    hipMalloc(&sA, 4096 * 4); hipMalloc(&sB, 4096 * 4);
    std::vector<float> hv(4096, 0.01f);
    hipMemcpy(sA, hv.data(), 4096 * 4, hipMemcpyHostToDevice);
    hipMemcpy(sB, hv.data(), 4096 * 4, hipMemcpyHostToDevice);
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB));
    if (aMode >= 0) hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &aMode, sizeof(aMode));
    if (bMode >= 0) hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &bMode, sizeof(bMode));
    hipblasLtMatrixLayout_t lA, lB, lD;
    hipblasLtMatrixLayoutCreate(&lA, HIP_R_8F_E4M3, M, K, M);
    hipblasLtMatrixLayoutCreate(&lB, HIP_R_8F_E4M3, K, N, K);
    hipblasLtMatrixLayoutCreate(&lD, outT, M, N, M);
    hipblasLtMatmulHeuristicResult_t res[64];
    int cnt = 0;
    auto st = hipblasLtMatmulAlgoGetHeuristic(h, desc, lA, lB, lD, lD, HIPBLASLT_MATMUL_PERF_FALLBACK_HEURISTIC_CACHE, 64, res, &cnt);
    printf("%s heuristic_status=%d count=%d", tag, (int)st, cnt);
    if (cnt > 0) {
        float alpha = 1.f, beta = 0.f;
        auto st2 = hipblasLtMatmul(h, desc, &alpha, dA, lA, dB, lB, &beta, dD, lD, dD, lD, &res[0].algo, 0, nullptr, 0);
        auto se = hipDeviceSynchronize();
        printf(" matmul_status=%d sync=%d", (int)st2, (int)se);
    }
    printf("\n"); fflush(stdout);
    hipFree(dA); hipFree(dB); hipFree(dD); hipFree(sA); hipFree(sB);
    hipblasLtMatmulDescDestroy(desc);
    return cnt;
}
int main() {
    hipblasLtHandle_t h; hipblasLtCreate(&h);
    const int SCALAR = 0, OUTER = 3;
    try_combo(h, -1, -1, HIP_R_32F, "scalar_scalar_fp32out");
    try_combo(h, -1, -1, HIPBLAS_R_16BF, "scalar_scalar_bf16out");
    try_combo(h, OUTER, -1, HIP_R_32F, "outerA_scalarB_fp32out");
    try_combo(h, OUTER, -1, HIPBLAS_R_16BF, "outerA_scalarB_bf16out");
    try_combo(h, OUTER, -1, HIP_R_16F, "outerA_scalarB_fp16out");
    try_combo(h, OUTER, OUTER, HIP_R_32F, "outer_outer_fp32out");
    try_combo(h, OUTER, OUTER, HIPBLAS_R_16BF, "outer_outer_bf16out");
    try_combo(h, OUTER, OUTER, HIP_R_16F, "outer_outer_fp16out");
    return 0;
}
'''
os.makedirs(os.path.expanduser('~/why-phase/w19'), exist_ok=True)
open(os.path.expanduser('~/why-phase/w19/w19.hip'), 'w').write(SRC)
r = subprocess.run('cd ~/why-phase/w19 && /opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 w19.hip -o w19 -lhipblaslt 2> build.log; echo RC=$?; tail -3 build.log',
                   shell=True, capture_output=True, text=True)
hb('build: ' + (r.stdout + r.stderr)[-400:])
r = subprocess.run('cd ~/why-phase/w19 && TENSILE_AUTO_GSU_ALGO=1 ./w19', shell=True, capture_output=True, text=True, timeout=600)
hb('run:\n' + r.stdout[-1800:] + r.stderr[-200:])
with open(os.path.expanduser('~/fp8-2000-run-out/why2_w19.json'), 'w') as fh: json.dump({'raw': r.stdout}, fh, indent=1)
hb('WROTE why2_w19.json')
print('DONE')
