// ============================================================
// THE MANAGER - v0 proof of concept (Cory's design, Dec 11 2026)
//
// One virtual device. The caller submits matrix work and gets
// results back; the caller never picks a side. Inside, the CPU
// is the dispatcher: it calibrates itself against the iGPU on
// the actual work shapes, then decides piece by piece what it
// computes itself and what it hands to the iGPU. Both sides
// work on the SAME memory (managed allocation on the shared
// RAM pool - on this APU there is no copy, the memory is one).
//
// Work shapes are expert-shaped GEMMs (an MoE expert firing:
// M = tokens routed to the expert, K = hidden 2048,
// N = expert width 768), the manager's first proof target.
//
// Build: hipcc --offload-arch=gfx1030 -O3 manager_v0.cpp
//        -lrocblas -o manager_v0
// Run:   HIP_VISIBLE_DEVICES=2 HSA_OVERRIDE_GFX_VERSION=10.3.0
//        ./manager_v0
// ============================================================
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <random>
#include <algorithm>

static void die_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) { printf("HIP_FAIL %s: %s\n", what, hipGetErrorString(e)); exit(2); }
}
static void die_rb(rocblas_status s, const char* what) {
    if (s != rocblas_status_success) { printf("ROCBLAS_FAIL %s: %d\n", what, (int)s); exit(3); }
}

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Plain honest CPU SGEMM, C = A*B, row-major, ikj order.
static void cpu_sgemm(int M, int N, int K, const float* A, const float* B, float* C) {
    memset(C, 0, (size_t)M * N * sizeof(float));
    for (int i = 0; i < M; i++) {
        const float* arow = A + (size_t)i * K;
        float* crow = C + (size_t)i * N;
        for (int k = 0; k < K; k++) {
            float a = arow[k];
            const float* brow = B + (size_t)k * N;
            for (int j = 0; j < N; j++) crow[j] += a * brow[j];
        }
    }
}

// Double-precision reference for verification.
static double max_err_vs_ref(int M, int N, int K, const float* A, const float* B, const float* C) {
    double worst = 0.0;
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) acc += (double)A[(size_t)i * K + k] * (double)B[(size_t)k * N + j];
            double d = fabs(acc - (double)C[(size_t)i * N + j]);
            if (d > worst) worst = d;
        }
    return worst;
}

struct Task { int M; float *A, *B, *C; };

int main() {
    const int K = 2048, N = 768;
    printf("MANAGER_V0 start (K=%d N=%d, expert-shaped GEMMs)\n", K, N);

    // --- Open the iGPU through ROCm (override presents gfx1030).
    int devs = 0;
    die_hip(hipGetDeviceCount(&devs), "device count");
    die_hip(hipSetDevice(0), "set device");
    hipDeviceProp_t prop;
    die_hip(hipGetDeviceProperties(&prop, 0), "props");
    printf("IGPU_DEVICE: %s (visible devices=%d, mem=%.2f GB)\n",
           prop.name, devs, prop.totalGlobalMem / 1e9);
    rocblas_handle handle;
    die_rb(rocblas_create_handle(&handle), "create handle");

    // rocBLAS is column-major: compute C^T = B^T * A^T to get
    // the row-major product. All buffers are MANAGED memory -
    // one pool, both sides read and write it in place.
    auto run_igpu = [&](int M, float* A, float* B, float* C) {
        const float alpha = 1.0f, beta = 0.0f;
        die_rb(rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none,
                             N, M, K, &alpha, B, N, A, K, &beta, C, N), "sgemm");
        die_hip(hipDeviceSynchronize(), "sync");
    };

    const int Ms[] = {1, 2, 4, 8, 16, 32, 64};
    const int NM = 7;
    std::vector<float*> As(NM), Bs(NM), Cs(NM);
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (int t = 0; t < NM; t++) {
        int M = Ms[t];
        die_hip(hipMallocManaged(&As[t], (size_t)M * K * sizeof(float)), "alloc A");
        die_hip(hipMallocManaged(&Bs[t], (size_t)K * N * sizeof(float)), "alloc B");
        die_hip(hipMallocManaged(&Cs[t], (size_t)M * N * sizeof(float)), "alloc C");
        for (size_t i = 0; i < (size_t)M * K; i++) As[t][i] = dist(rng);
        for (size_t i = 0; i < (size_t)K * N; i++) Bs[t][i] = dist(rng);
    }

    // --- CALIBRATION: the manager measures both sides itself.
    // No borrowed numbers; the dispatch table comes from here.
    double cpu_ms[NM], igpu_ms[NM];
    printf("CALIBRATION (median of 5):\n");
    for (int t = 0; t < NM; t++) {
        int M = Ms[t];
        std::vector<double> ct, gt;
        for (int r = 0; r < 5; r++) {
            auto t0 = Clock::now(); cpu_sgemm(M, N, K, As[t], Bs[t], Cs[t]); ct.push_back(ms_since(t0));
            t0 = Clock::now(); run_igpu(M, As[t], Bs[t], Cs[t]); gt.push_back(ms_since(t0));
        }
        std::sort(ct.begin(), ct.end()); std::sort(gt.begin(), gt.end());
        cpu_ms[t] = ct[2]; igpu_ms[t] = gt[2];
        printf("  M=%2d  cpu=%8.3f ms  igpu=%8.3f ms  -> %s\n",
               M, cpu_ms[t], igpu_ms[t], igpu_ms[t] < cpu_ms[t] ? "IGPU" : "CPU");
        double err = max_err_vs_ref(M, N, K, As[t], Bs[t], Cs[t]);
        printf("        verify vs float64 ref: max_err=%.5f\n", err);
    }

    // --- THE STREAM: 240 expert firings, sizes like real MoE
    // routing (most experts get few tokens, some get many).
    std::vector<int> stream;
    std::discrete_distribution<int> pick({30, 25, 18, 12, 8, 5, 2});
    for (int i = 0; i < 240; i++) stream.push_back(pick(rng));

    double mgr_total = 0.0, cpu_only_total = 0.0;
    int to_igpu = 0, to_cpu = 0, verified = 0;
    double worst_err = 0.0;
    for (int idx : stream) {
        int M = Ms[idx];
        cpu_only_total += cpu_ms[idx];
        auto t0 = Clock::now();
        bool use_igpu = igpu_ms[idx] < cpu_ms[idx] * 0.95;
        if (use_igpu) { run_igpu(M, As[idx], Bs[idx], Cs[idx]); to_igpu++; }
        else { cpu_sgemm(M, N, K, As[idx], Bs[idx], Cs[idx]); to_cpu++; }
        mgr_total += ms_since(t0);
        if (idx <= 3 || verified % 17 == 0) {  // verify a spread
            double e = max_err_vs_ref(M, N, K, As[idx], Bs[idx], Cs[idx]);
            if (e > worst_err) worst_err = e;
            verified++;
        }
    }
    printf("STREAM: 240 firings | dispatched: %d to CPU, %d to iGPU\n", to_cpu, to_igpu);
    printf("STREAM: manager total = %.1f ms | CPU-only would be = %.1f ms | ratio = %.2fx\n",
           mgr_total, cpu_only_total, cpu_only_total / mgr_total);
    printf("STREAM: verified %d results, worst max_err vs float64 = %.5f\n", verified, worst_err);
    printf("MANAGER_V0_DONE\n");
    return 0;
}
