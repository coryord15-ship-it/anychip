// dtype probe: hipBLASLt GEMM across dtypes x layouts, gfx1201.
// Logical C(MxN) = op(A) * op(B); storage follows the layout; CPU anchor
// is computed from the same logical values in double.
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>

static float frand(int i){ return ((int)((i * 2654435761u) >> 8) % 200 - 100) / 100.0f; }

struct Cfg { const char* name; hipDataType a, b, c; hipblasComputeType_t comp; hipDataType scale; double tol; };
static int run_one(const Cfg& cfg, bool ta, bool tb, int M, int N, int K, bool check, double* out_tf){
    // logical values
    std::vector<double> A(M * K), B(K * N);
    for (int i = 0; i < M * K; i++) A[i] = frand(i + 7);
    for (int i = 0; i < K * N; i++) B[i] = frand(i + 131);
    // storage buffers (column-major): A stored (ta? KxM : MxK), B stored (tb? NxK : KxN)
    int arows = ta ? K : M, acols = ta ? M : K;
    int brows = tb ? N : K, bcols = tb ? K : N;
    auto bytes = [](hipDataType t, size_t n){ return n * (t == HIP_R_32F || t == HIP_R_32I ? 4 : t == HIP_R_8I || t == HIP_R_8F_E4M3 ? 1 : 2); };
    size_t na = (size_t)arows * acols, nb = (size_t)brows * bcols, nc = (size_t)M * N;
    std::vector<unsigned char> hA(bytes(cfg.a, na)), hB(bytes(cfg.b, nb));
    auto put = [](unsigned char* buf, hipDataType t, size_t idx, double v){
        if (t == HIP_R_16F) { __half h = __float2half((float)v); memcpy(buf + idx * 2, &h, 2); }
        else if (t == HIP_R_16BF) { __hip_bfloat16 h = __float2bfloat16((float)v); memcpy(buf + idx * 2, &h, 2); }
        else if (t == HIP_R_8I) { int8_t q = (int8_t)lrint(v * 4); memcpy(buf + idx, &q, 1); }
        else if (t == HIP_R_32F) { float f = (float)v; memcpy(buf + idx * 4, &f, 4); }
    };
    auto get = [](const unsigned char* buf, hipDataType t, size_t idx) -> double {
        if (t == HIP_R_16F) { __half h; memcpy(&h, buf + idx * 2, 2); return __half2float(h); }
        if (t == HIP_R_16BF) { __hip_bfloat16 h; memcpy(&h, buf + idx * 2, 2); return __bfloat162float(h); }
        if (t == HIP_R_8I) { int8_t q; memcpy(&q, buf + idx, 1); return q / 4.0; }
        float f; memcpy(&f, buf + idx * 4, 4); return f;
    };
    // fill storage from logical (col-major index = row + col*rows)
    for (int c = 0; c < acols; c++) for (int r = 0; r < arows; r++){
        double v = ta ? A[c * K + r] : A[r * K + c]; put(hA.data(), cfg.a, r + (size_t)c * arows, v); }
    for (int c = 0; c < bcols; c++) for (int r = 0; r < brows; r++){
        double v = tb ? B[c * N + r] : B[r * N + c]; put(hB.data(), cfg.b, r + (size_t)c * brows, v); }
    void *dA, *dB, *dC;
    hipMalloc(&dA, hA.size()); hipMalloc(&dB, hB.size()); hipMalloc(&dC, bytes(cfg.c, nc));
    hipMemcpy(dA, hA.data(), hA.size(), hipMemcpyHostToDevice);
    hipMemcpy(dB, hB.data(), hB.size(), hipMemcpyHostToDevice);
    hipblasLtHandle_t h; hipblasLtCreate(&h);
    hipblasLtMatrixLayout_t lA, lB, lC;
    hipblasLtMatrixLayoutCreate(&lA, cfg.a, arows, acols, arows);
    hipblasLtMatrixLayoutCreate(&lB, cfg.b, brows, bcols, brows);
    hipblasLtMatrixLayoutCreate(&lC, cfg.c, M, N, M);
    hipblasLtMatmulDesc_t desc; hipblasLtMatmulDescCreate(&desc, cfg.comp, cfg.scale);
    hipblasOperation_t oA = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N, oB = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &oA, sizeof(oA));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &oB, sizeof(oB));
    float alpha_f = 1.0f, beta_f = 0.0f;
    int32_t alpha_i = 1, beta_i = 0;
    const void* alpha = (cfg.comp == HIPBLAS_COMPUTE_32I) ? (const void*)&alpha_i : (const void*)&alpha_f;
    const void* beta = (cfg.comp == HIPBLAS_COMPUTE_32I) ? (const void*)&beta_i : (const void*)&beta_f;
    hipblasLtMatmulHeuristicResult_t res[4]; int cnt = 0;
    hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
    size_t maxws = 256ull * 1024 * 1024;
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxws, sizeof(maxws));
    hipblasStatus_t hs = hipblasLtMatmulAlgoGetHeuristic(h, desc, lA, lB, lC, lC, pref, 4, res, &cnt);
    if (hs != HIPBLAS_STATUS_SUCCESS || cnt == 0){ printf("HEUR_FAIL %d cnt=%d\n", (int)hs, cnt); return 3; }
    size_t ws = res[0].workspaceSize; void* dws = nullptr; if (ws) hipMalloc(&dws, ws);
    hipblasStatus_t ms = hipblasLtMatmul(h, desc, alpha, dA, lA, dB, lB, beta, dC, lC, dC, lC, &res[0].algo, dws, ws, 0);
    if (ms != HIPBLAS_STATUS_SUCCESS){ printf("MATMUL_FAIL %d\n", (int)ms); return 4; }
    hipDeviceSynchronize();
    if (check){
        std::vector<unsigned char> hC(bytes(cfg.c, nc));
        hipMemcpy(hC.data(), dC, hC.size(), hipMemcpyDeviceToHost);
        double maxrel = 0;
        for (int n = 0; n < N; n++) for (int m = 0; m < M; m++){
            double s = 0; for (int k = 0; k < K; k++) s += get(hA.data(), cfg.a, ta ? (k + (size_t)m * K) : (m + (size_t)k * M)) * get(hB.data(), cfg.b, tb ? (n + (size_t)k * N) : (k + (size_t)n * K));
            double got;
            if (cfg.c == HIP_R_32I) { int32_t q; memcpy(&q, hC.data() + (size_t)(m + n * M) * 4, 4); got = q / 16.0; }
            else if (cfg.c == HIP_R_16F) { __half hh; memcpy(&hh, hC.data() + (size_t)(m + n * M) * 2, 2); got = __half2float(hh); }
            else { float f; memcpy(&f, hC.data() + (size_t)(m + n * M) * 4, 4); got = f; }
            double rel = fabs(got - s) / (fabs(s) + 1.0);
            if (rel > maxrel) maxrel = rel;
        }
        printf("CHECK maxrel=%.5f tol=%.3f -> %s\n", maxrel, cfg.tol, maxrel <= cfg.tol ? "OK" : "WRONG");
        if (maxrel > cfg.tol) return 5;
    }
    if (out_tf){
        hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
        for (int i = 0; i < 3; i++) hipblasLtMatmul(h, desc, alpha, dA, lA, dB, lB, beta, dC, lC, dC, lC, &res[0].algo, dws, ws, 0);
        hipDeviceSynchronize();
        hipEventRecord(e0);
        int reps = 20;
        for (int i = 0; i < reps; i++) hipblasLtMatmul(h, desc, alpha, dA, lA, dB, lB, beta, dC, lC, dC, lC, &res[0].algo, dws, ws, 0);
        hipEventRecord(e1); hipDeviceSynchronize();
        float ms_el = 0; hipEventElapsedTime(&ms_el, e0, e1);
        *out_tf = 2.0 * M * N * K / (ms_el / reps / 1000.0) / 1e12;
    }
    hipFree(dA); hipFree(dB); hipFree(dC); if (dws) hipFree(dws);
    hipblasLtDestroy(h);
    return 0;
}

int main(){
    hipSetDevice(0);
    Cfg cfgs[] = {
        {"fp16", HIP_R_16F, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F, HIP_R_32F, 0.02},
        {"bf16", HIP_R_16BF, HIP_R_16BF, HIP_R_32F, HIPBLAS_COMPUTE_32F, HIP_R_32F, 0.05},
        {"fp32", HIP_R_32F, HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F, HIP_R_32F, 0.001},
        {"int8", HIP_R_8I, HIP_R_8I, HIP_R_32I, HIPBLAS_COMPUTE_32I, HIP_R_32I, 0.01},
    };
    const char* lname[4] = {"NN", "NT", "TN", "TT"};
    for (auto& cfg : cfgs){
        for (int li = 0; li < 4; li++){
            bool ta = li >= 2, tb = (li % 2) == 1;
            int rc = run_one(cfg, ta, tb, 64, 64, 64, true, nullptr);
            if (rc != 0){ printf("DTYPE %s %s CHECK_FAIL rc=%d\n", cfg.name, lname[li], rc); continue; }
            double tf1 = 0, tf2 = 0;
            rc = run_one(cfg, ta, tb, 1024, 1024, 1024, false, &tf1);
            if (rc == 0) rc = run_one(cfg, ta, tb, 2048, 4096, 2048, false, &tf2);
            printf("DTYPE %s %s OK tf1024=%.1f tf2048x4096x2048=%.1f\n", cfg.name, lname[li], tf1, tf2);
            fflush(stdout);
        }
    }
    printf("DTYPE-MAIN DONE\n");
    return 0;
}
