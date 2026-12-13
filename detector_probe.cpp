// detector prober: hipBLASLt heuristic-pick FP16 NN GEMM, timed per shape.
// Adaptive reps keep huge shapes affordable. Prints "TF MxNxK <tf>" or FAIL.
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
int main(int argc, char** argv){
    if (argc < 4){ printf("usage: M N K\n"); return 2; }
    int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
    hipSetDevice(0);
    __half *dA, *dB; float *dC;
    if (hipMalloc(&dA, (size_t)M*K*2) || hipMalloc(&dB, (size_t)K*N*2) || hipMalloc(&dC, (size_t)M*N*4)){
        printf("FAIL %dx%dx%d alloc\n", M, N, K); return 1; }
    hipblasLtHandle_t h; hipblasLtCreate(&h);
    hipblasLtMatrixLayout_t aD, bD, cD;
    hipblasLtMatrixLayoutCreate(&aD, HIP_R_16F, M, K, M);
    hipblasLtMatrixLayoutCreate(&bD, HIP_R_16F, K, N, K);
    hipblasLtMatrixLayoutCreate(&cD, HIP_R_32F, M, N, M);
    hipblasLtMatmulDesc_t desc; hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
    size_t ws = 32u<<20; hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    hipblasLtMatmulHeuristicResult_t res[8]; int cnt = 0;
    if (hipblasLtMatmulAlgoGetHeuristic(h, desc, aD, bD, cD, cD, pref, 8, res, &cnt) != HIPBLAS_STATUS_SUCCESS || cnt == 0){
        printf("FAIL %dx%dx%d heuristic\n", M, N, K); return 1; }
    float alpha = 1.0f, beta = 0.0f; hipStream_t stream = 0;
    auto run = [&](){ return hipblasLtMatmul(h, desc, &alpha, dA, aD, dB, bD, &beta, dC, cD, dC, cD, &res[0].algo, nullptr, 0, stream); };
    if (run() != HIPBLAS_STATUS_SUCCESS){ printf("FAIL %dx%dx%d gemm\n", M, N, K); return 1; }
    hipDeviceSynchronize();
    double flops = 2.0*M*N*K;
    int reps = (int)fmax(3.0, fmin(20.0, 2e11 / flops));
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    for (int i = 0; i < reps; i++) run();
    hipEventRecord(e1); hipDeviceSynchronize();
    float el = 0; hipEventElapsedTime(&el, e0, e1);
    double tf = flops / (el / reps / 1000.0) / 1e12;
    printf("TF %dx%dx%d %.2f\n", M, N, K, tf);
    return 0;
}
