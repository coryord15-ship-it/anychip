// FP64 throughput + sample values for ULP scoring vs CPU binary64.
// Build on the owner's box:
//   hipcc --offload-arch=gfx1201 gpu_probes/live/fp64_math.hip -o fp64_math
//   ./fp64_math
// Prints one JSON object on stdout. No numbers are invented on the host.
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define HIP_CHECK(cmd) do { \
    hipError_t _e = (cmd); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %s at %s:%d\n", \
                hipGetErrorString(_e), __FILE__, __LINE__); \
        exit(2); \
    } \
} while (0)

__global__ void fp64_fma_kernel(double *out, int n, int inner) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double x = 1.0 + (double)(i % 1024) * 1.0e-6;
    double y = 0.5;
    for (int k = 0; k < inner; ++k) {
        y = fma(y, x, 1.0e-9);
    }
    out[i] = y;
}

__global__ void fp64_ops_kernel(double *divv, double *sqrtv, double *sinv, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double x = 0.25 + (double)i * 1.0e-4;
    divv[i] = 1.0 / x;
    sqrtv[i] = sqrt(x);
    sinv[i] = sin(x);
}

int main(void) {
    const int n = 1 << 20;
    const int inner = 256;
    const int n_ops = 8;
    double *d_out = NULL, *d_div = NULL, *d_sqrt = NULL, *d_sin = NULL;
    HIP_CHECK(hipMalloc(&d_out, n * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_div, n_ops * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_sqrt, n_ops * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_sin, n_ops * sizeof(double)));

    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    // Warmup
    hipLaunchKernelGGL(fp64_fma_kernel, dim3(blocks), dim3(threads), 0, 0,
                       d_out, n, inner);
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipEventRecord(start, 0));
    hipLaunchKernelGGL(fp64_fma_kernel, dim3(blocks), dim3(threads), 0, 0,
                       d_out, n, inner);
    HIP_CHECK(hipEventRecord(stop, 0));
    HIP_CHECK(hipEventSynchronize(stop));
    float ms = 0.f;
    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));

    hipLaunchKernelGGL(fp64_ops_kernel, dim3(1), dim3(n_ops), 0, 0,
                       d_div, d_sqrt, d_sin, n_ops);
    HIP_CHECK(hipDeviceSynchronize());

    double h_div[8], h_sqrt[8], h_sin[8];
    HIP_CHECK(hipMemcpy(h_div, d_div, sizeof(h_div), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_sqrt, d_sqrt, sizeof(h_sqrt), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_sin, d_sin, sizeof(h_sin), hipMemcpyDeviceToHost));

    double seconds = (double)ms / 1000.0;
    // Each inner iteration is one FMA = 2 FLOPs.
    double ops = (double)n * (double)inner * 2.0;
    double gflops = seconds > 0.0 ? (ops / seconds) / 1.0e9 : 0.0;

    printf("{\n");
    printf("  \"fp64_gflops\": %.17g,\n", gflops);
    printf("  \"ops\": %.17g,\n", ops);
    printf("  \"seconds\": %.17g,\n", seconds);
    printf("  \"shape\": \"fp64-fma n=%d inner=%d\",\n", n, inner);
    printf("  \"pairs\": [\n");
    for (int i = 0; i < n_ops; ++i) {
        double x = 0.25 + (double)i * 1.0e-4;
        printf("    {\"op\": \"div\", \"measured\": %.17g, \"reference\": %.17g},\n",
               h_div[i], 1.0 / x);
        printf("    {\"op\": \"sqrt\", \"measured\": %.17g, \"reference\": %.17g},\n",
               h_sqrt[i], sqrt(x));
        printf("    {\"op\": \"sin\", \"measured\": %.17g, \"reference\": %.17g}%s\n",
               h_sin[i], sin(x), (i + 1 == n_ops) ? "" : ",");
    }
    printf("  ]\n}\n");

    HIP_CHECK(hipFree(d_out));
    HIP_CHECK(hipFree(d_div));
    HIP_CHECK(hipFree(d_sqrt));
    HIP_CHECK(hipFree(d_sin));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    return 0;
}
