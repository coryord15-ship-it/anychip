// detector round-2 prober: hipBLAS (rocBLAS path) FP16 GEMM NN, timed.
// Same col-major trick as fallback_hipblas.cpp; adaptive reps.
// Prints "TF MxNxK <tf>" or "FAIL MxNxK <stage>".
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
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
    hipblasHandle_t h;
    if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS){ printf("FAIL %dx%dx%d create\n", M, N, K); return 1; }
    float alpha = 1.0f, beta = 0.0f;
    auto gemm = [&](){ return hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
        dB, HIP_R_16F, N, dA, HIP_R_16F, K, &beta, dC, HIP_R_32F, N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT); };
    if (gemm() != HIPBLAS_STATUS_SUCCESS){ printf("FAIL %dx%dx%d gemm\n", M, N, K); return 1; }
    hipDeviceSynchronize();
    double flops = 2.0*M*N*K;
    int reps = (int)fmax(3.0, fmin(20.0, 2e11 / flops));
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    for (int i = 0; i < reps; i++) gemm();
    hipEventRecord(e1); hipDeviceSynchronize();
    float el = 0; hipEventElapsedTime(&el, e0, e1);
    double tf = flops / (el / reps / 1000.0) / 1e12;
    printf("TF %dx%dx%d %.2f\n", M, N, K, tf);
    return 0;
}
