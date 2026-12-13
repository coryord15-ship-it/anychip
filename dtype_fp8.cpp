// fp8 (e4m3) probe: A/B HIP_R_8F_E4M3, C fp16, unit scales via desc attrs.
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <vector>
#include <cmath>
int main(){
    hipSetDevice(0);
    int M = 1024, N = 1024, K = 1024;
    std::vector<__hip_fp8_e4m3> hA(M * K), hB(K * N);
    for (int i = 0; i < M * K; i++) hA[i] = __hip_fp8_e4m3(((i % 7) - 3) * 0.25f);
    for (int i = 0; i < K * N; i++) hB[i] = __hip_fp8_e4m3(((i % 5) - 2) * 0.25f);
    void *dA, *dB, *dC, *dsa, *dsb;
    hipMalloc(&dA, hA.size()); hipMalloc(&dB, hB.size()); hipMalloc(&dC, (size_t)M * N * 2);
    float one = 1.0f; hipMalloc(&dsa, 4); hipMalloc(&dsb, 4);
    hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice);
    hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice);
    hipMemcpy(dsa, &one, 4, hipMemcpyHostToDevice); hipMemcpy(dsb, &one, 4, hipMemcpyHostToDevice);
    hipblasLtHandle_t h; hipblasLtCreate(&h);
    hipblasLtMatrixLayout_t lA, lB, lC;
    hipblasLtMatrixLayoutCreate(&lA, HIP_R_8F_E4M3, M, K, M);
    hipblasLtMatrixLayoutCreate(&lB, HIP_R_8F_E4M3, K, N, K);
    hipblasLtMatrixLayoutCreate(&lC, HIP_R_16F, M, N, M);
    hipblasLtMatmulDesc_t desc; hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    hipblasStatus_t s1 = hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dsa, sizeof(void*));
    hipblasStatus_t s2 = hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dsb, sizeof(void*));
    printf("FP8 scale attrs: %d %d\n", (int)s1, (int)s2);
    hipblasLtMatmulHeuristicResult_t res[4]; int cnt = 0;
    hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
    size_t maxws = 256ull * 1024 * 1024;
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxws, sizeof(maxws));
    hipblasStatus_t hs = hipblasLtMatmulAlgoGetHeuristic(h, desc, lA, lB, lC, lC, pref, 4, res, &cnt);
    if (hs != HIPBLAS_STATUS_SUCCESS || cnt == 0){ printf("FP8 HEUR_FAIL %d cnt=%d\n", (int)hs, cnt); return 0; }
    size_t ws = res[0].workspaceSize; void* dws = nullptr; if (ws) hipMalloc(&dws, ws);
    float alpha = 1.0f, beta = 0.0f;
    hipblasStatus_t ms = hipblasLtMatmul(h, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dC, lC, &res[0].algo, dws, ws, 0);
    if (ms != HIPBLAS_STATUS_SUCCESS){ printf("FP8 MATMUL_FAIL %d\n", (int)ms); return 0; }
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipDeviceSynchronize(); hipEventRecord(e0);
    int reps = 20;
    for (int i = 0; i < reps; i++) hipblasLtMatmul(h, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dC, lC, &res[0].algo, dws, ws, 0);
    hipEventRecord(e1); hipDeviceSynchronize();
    float el = 0; hipEventElapsedTime(&el, e0, e1);
    double tf = 2.0 * M * N * K / (el / reps / 1000.0) / 1e12;
    printf("FP8 NN OK tf1024=%.1f\n", tf);
    return 0;
}
