// fallback prober: hipblas (rocBLAS path) FP16 GEMM NN, timed per shape.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
int main(int argc, char** argv){
    if (argc < 4){ printf("usage: M N K\n"); return 2; }
    int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
    hipSetDevice(0);
    __half *dA, *dB; float *dC;
    hipMalloc(&dA, (size_t)M * K * 2); hipMalloc(&dB, (size_t)K * N * 2); hipMalloc(&dC, (size_t)M * N * 4);
    hipblasHandle_t h; hipblasCreate(&h);
    float alpha = 1.0f, beta = 0.0f;
    // hipblas is col-major: compute C^T (N x M) = B^T (N x K) * A^T (K x M) with row-major inputs
    auto gemm = [&](){ return hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_N, N, M, K, &alpha,
        dB, HIP_R_16F, N, dA, HIP_R_16F, K, &beta, dC, HIP_R_32F, N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT); };
    if (gemm() != HIPBLAS_STATUS_SUCCESS){ printf("HIPBLAS_FAIL\n"); return 1; }
    hipDeviceSynchronize();
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0);
    int reps = 20;
    for (int i = 0; i < reps; i++) gemm();
    hipEventRecord(e1); hipDeviceSynchronize();
    float el = 0; hipEventElapsedTime(&el, e0, e1);
    double tf = 2.0 * M * N * K / (el / reps / 1000.0) / 1e12;
    printf("HIPBLAS %dx%dx%d tf=%.2f\n", M, N, K, tf);
    return 0;
}
