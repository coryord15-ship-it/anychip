// Memory-model litmus: MP, SB, IRIW, atomic-add coherence.
// Build:
//   hipcc --offload-arch=gfx1201 gpu_probes/live/memory_litmus.hip -o memory_litmus
//   ./memory_litmus
// Prints outcome histograms as JSON. Forbidden counts are results.
#include <hip/hip_runtime.h>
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

__global__ void mp_kernel(int *data, int *flag, int *r_flag, int *r_data,
                          int iters) {
    // Two threads, one block. Thread 0 writes data then flag.
    // Thread 1 reads flag then data. Histogram is accumulated on host
    // from per-iteration snapshots stored in r_flag/r_data.
    int tid = threadIdx.x;
    for (int i = 0; i < iters; ++i) {
        if (tid == 0) {
            data[i] = 0;
            flag[i] = 0;
        }
        __syncthreads();
        if (tid == 0) {
            data[i] = 1;
            __threadfence();
            flag[i] = 1;
        } else if (tid == 1) {
            int f = flag[i];
            __threadfence();
            int d = data[i];
            r_flag[i] = f;
            r_data[i] = d;
        }
        __syncthreads();
    }
}

__global__ void sb_kernel(int *x, int *y, int *r0, int *r1, int iters) {
    int tid = threadIdx.x;
    for (int i = 0; i < iters; ++i) {
        if (tid == 0) {
            x[i] = 0;
            y[i] = 0;
        }
        __syncthreads();
        if (tid == 0) {
            x[i] = 1;
            __threadfence();
            r0[i] = y[i];
        } else if (tid == 1) {
            y[i] = 1;
            __threadfence();
            r1[i] = x[i];
        }
        __syncthreads();
    }
}

__global__ void iriw_kernel(int *x, int *y, int *a, int *b, int *c, int *d,
                            int iters) {
    int tid = threadIdx.x;
    for (int i = 0; i < iters; ++i) {
        if (tid == 0) {
            x[i] = 0;
            y[i] = 0;
        }
        __syncthreads();
        if (tid == 0) {
            x[i] = 1;
        } else if (tid == 1) {
            y[i] = 1;
        } else if (tid == 2) {
            a[i] = x[i];
            __threadfence();
            b[i] = y[i];
        } else if (tid == 3) {
            c[i] = y[i];
            __threadfence();
            d[i] = x[i];
        }
        __syncthreads();
    }
}

__global__ void atomic_add_kernel(int *counter, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(counter, 1);
}

int main(void) {
    const int iters = 100000;
    const int n_atomic = 1 << 20;
    int *data, *flag, *r_flag, *r_data;
    int *x, *y, *r0, *r1;
    int *ix, *iy, *a, *b, *c, *d;
    int *counter;
    HIP_CHECK(hipMalloc(&data, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&flag, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&r_flag, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&r_data, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&x, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&y, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&r0, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&r1, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&ix, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&iy, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&a, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&b, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&c, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&d, iters * sizeof(int)));
    HIP_CHECK(hipMalloc(&counter, sizeof(int)));
    HIP_CHECK(hipMemset(counter, 0, sizeof(int)));

    hipLaunchKernelGGL(mp_kernel, dim3(1), dim3(2), 0, 0,
                       data, flag, r_flag, r_data, iters);
    hipLaunchKernelGGL(sb_kernel, dim3(1), dim3(2), 0, 0,
                       x, y, r0, r1, iters);
    hipLaunchKernelGGL(iriw_kernel, dim3(1), dim3(4), 0, 0,
                       ix, iy, a, b, c, d, iters);
    int threads = 256;
    int blocks = (n_atomic + threads - 1) / threads;
    hipLaunchKernelGGL(atomic_add_kernel, dim3(blocks), dim3(threads), 0, 0,
                       counter, n_atomic);
    HIP_CHECK(hipDeviceSynchronize());

    int *h_rf = (int *)malloc(iters * sizeof(int));
    int *h_rd = (int *)malloc(iters * sizeof(int));
    int *h_r0 = (int *)malloc(iters * sizeof(int));
    int *h_r1 = (int *)malloc(iters * sizeof(int));
    int *h_a = (int *)malloc(iters * sizeof(int));
    int *h_b = (int *)malloc(iters * sizeof(int));
    int *h_c = (int *)malloc(iters * sizeof(int));
    int *h_d = (int *)malloc(iters * sizeof(int));
    HIP_CHECK(hipMemcpy(h_rf, r_flag, iters * sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_rd, r_data, iters * sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_r0, r0, iters * sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_r1, r1, iters * sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_a, a, iters * sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_b, b, iters * sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_c, c, iters * sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_d, d, iters * sizeof(int), hipMemcpyDeviceToHost));
    int h_counter = 0;
    HIP_CHECK(hipMemcpy(&h_counter, counter, sizeof(int), hipMemcpyDeviceToHost));

    int mp_f1_d1 = 0, mp_f1_d0 = 0, mp_f0_d0 = 0, mp_f0_d1 = 0;
    for (int i = 0; i < iters; ++i) {
        if (h_rf[i] == 1 && h_rd[i] == 1) mp_f1_d1++;
        else if (h_rf[i] == 1 && h_rd[i] == 0) mp_f1_d0++;
        else if (h_rf[i] == 0 && h_rd[i] == 0) mp_f0_d0++;
        else mp_f0_d1++;
    }
    int sb_00 = 0, sb_other = 0;
    for (int i = 0; i < iters; ++i) {
        if (h_r0[i] == 0 && h_r1[i] == 0) sb_00++;
        else sb_other++;
    }
    int iriw_bad = 0, iriw_ok = 0;
    for (int i = 0; i < iters; ++i) {
        if (h_a[i] == 0 && h_b[i] == 1 && h_c[i] == 1 && h_d[i] == 0)
            iriw_bad++;
        else
            iriw_ok++;
    }

    printf("{\n");
    printf("  \"shape\": \"litmus iters=%d atomic_n=%d\",\n", iters, n_atomic);
    printf("  \"tests\": {\n");
    printf("    \"mp\": {\"iterations\": %d, \"histogram\": {"
           "\"flag1_data1\": %d, \"flag1_data0\": %d, "
           "\"flag0_data0\": %d, \"flag0_data1\": %d}},\n",
           iters, mp_f1_d1, mp_f1_d0, mp_f0_d0, mp_f0_d1);
    printf("    \"sb\": {\"iterations\": %d, \"histogram\": {"
           "\"r0_0_r1_0\": %d, \"other\": %d}},\n",
           iters, sb_00, sb_other);
    printf("    \"iriw\": {\"iterations\": %d, \"histogram\": {"
           "\"seen_01_10\": %d, \"other\": %d}},\n",
           iters, iriw_bad, iriw_ok);
    printf("    \"atomic_add\": {\"iterations\": 1, \"histogram\": {"
           "\"final_mismatch\": %d}}\n",
           h_counter == n_atomic ? 0 : 1);
    printf("  },\n");
    printf("  \"atomic_add\": {\"final\": %d, \"expected\": %d}\n",
           h_counter, n_atomic);
    printf("}\n");

    free(h_rf); free(h_rd); free(h_r0); free(h_r1);
    free(h_a); free(h_b); free(h_c); free(h_d);
    return 0;
}
