/* C7 — raw-HIP single-device vehicle (second alternate lane to the iGPU).
 * The campaign's iGPU crash lived in the torch/HIP job lane (torch's
 * multi-device init + hipBLASLt handle path). A raw HIP binary that sets
 * exactly one device and calls hipBLAS directly is a different lane to the
 * same silicon. Device is chosen by ordinal (argv[1]); the device NAME is
 * printed from the runtime so the run proves which silicon it hit.
 * Build: see build_hip.sh (arch comes from rocminfo, never assumed).
 */
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#define HC(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    printf("HIP fail %s line %d\n", hipGetErrorString(e), __LINE__); return 1; } } while (0)

int main(int argc, char **argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    int S = argc > 2 ? atoi(argv[2]) : 256;
    HC(hipSetDevice(dev));
    hipDeviceProp_t prop; HC(hipGetDeviceProperties(&prop, dev));
    printf("device %d: %s (gcnArch %s)\n", dev, prop.name, prop.gcnArchName);
    const int M = S, N = S, K = S;
    std::vector<__half> A(M * K), B(K * N);
    std::vector<float> C(M * N);
    for (int i = 0; i < M * K; i++) A[i] = __float2half(sinf(i * 0.01f) * 0.5f);
    for (int i = 0; i < K * N; i++) B[i] = __float2half(cosf(i * 0.013f) * 0.5f);
    __half *dA, *dB; float *dC;
    HC(hipMalloc(&dA, A.size() * 2)); HC(hipMalloc(&dB, B.size() * 2));
    HC(hipMalloc(&dC, C.size() * 4));
    HC(hipMemcpy(dA, A.data(), A.size() * 2, hipMemcpyHostToDevice));
    HC(hipMemcpy(dB, B.data(), B.size() * 2, hipMemcpyHostToDevice));
    hipblasHandle_t h; hipblasCreate(&h);
    float alpha = 1.0f, beta = 0.0f;
    /* row-major via the col-major transpose identity: C^T = B^T @ A^T */
    hipblasStatus_t st = hipblasGemmEx(h, HIPBLAS_OP_N, HIPBLAS_OP_N,
        N, M, K, &alpha, dB, HIP_R_16F, N, dA, HIP_R_16F, K,
        &beta, dC, HIP_R_32F, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    if (st != HIPBLAS_STATUS_SUCCESS) { printf("hipblasGemmEx status %d\n", (int)st); return 1; }
    HC(hipDeviceSynchronize());
    HC(hipMemcpy(C.data(), dC, C.size() * 4, hipMemcpyDeviceToHost));
    double maxerr = 0;
    for (int t = 0; t < 64; t++) {
        int r = (t * 37) % M, c = (t * 53) % N; double acc = 0;
        for (int k = 0; k < K; k++)
            acc += (double)__half2float(A[r * K + k]) * (double)__half2float(B[k * N + c]);
        double e = fabs(C[r * N + c] - acc); if (e > maxerr) maxerr = e;
    }
    printf("FP16 GEMM %dx%dx%d on %s: max err (64 samples) %.4g -> %s\n",
           M, N, K, prop.name, maxerr, maxerr < 0.05 ? "PASS" : "FAIL");
    return maxerr < 0.05 ? 0 : 1;
}
