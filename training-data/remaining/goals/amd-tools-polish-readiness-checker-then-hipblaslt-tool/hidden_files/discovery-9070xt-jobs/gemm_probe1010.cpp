// gemm_probe.cpp — parametric GEMM probe for the discovery grid.
// Modes:
//   grid : real operands from files, fixed convention — A file is
//          row-major [M,K], B file is row-major [K,N]; internally a
//          col-major TT call so the C file comes out row-major [N,M]
//          transposed view (driver reshapes). C written as fp32
//          (or int32 for int8).
//   scan : synthetic square operands (Dec-probe fill pattern), literal
//          col-major orientation flags, times EVERY heuristic algo.
//   tf32 : rocBLAS hipblasGemmEx fp32 with TF32 math mode if the
//          headers provide it (grid convention, C fp32 out).
//   dgemm: rocBLAS hipblasDgemm (grid convention, C fp64 out).
//   cgemm/zgemm: rocBLAS complex (grid convention; A/B files hold
//          interleaved re,im pairs in the grid operand layout).
// Always prints the device list and the arch of the device used.
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>
#include <hip/hip_fp16.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void die(const char* m, int s) { printf("FATAL %s status=%d\n", m, s); exit(2); }
#define CK(x) do { auto _s = (x); if (_s) die(#x, (int)_s); } while (0)

static std::vector<char> readfile(const char* p) {
    FILE* f = fopen(p, "rb");
    if (!f) { printf("FATAL cannot open %s\n", p); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> b(n);
    if (n && fread(b.data(), 1, n, f) != (size_t)n) { printf("FATAL short read %s\n", p); exit(2); }
    fclose(f); return b;
}
static void writefile(const char* p, const void* d, size_t n) {
    FILE* f = fopen(p, "wb"); fwrite(d, 1, n, f); fclose(f);
}

static int pick_device(const char* arch_sub) {
    int n = 0; hipGetDeviceCount(&n);
    int chosen = -1;
    for (int i = 0; i < n; i++) {
        hipDeviceProp_t pr; hipGetDeviceProperties(&pr, i);
        printf("DEVICE %d name=%s arch=%s\n", i, pr.name, pr.gcnArchName);
        if (strstr(pr.gcnArchName, arch_sub)) chosen = i;
    }
    if (chosen < 0) { printf("FATAL no device matching %s\n", arch_sub); exit(2); }
    hipSetDevice(chosen);
    printf("USING device %d\n", chosen);
    return chosen;
}

struct Args {
    std::string mode = "grid", dtype = "fp16", arch = "gfx1201";
    std::string afile, bfile, cfile;
    int M = 2048, N = 2048, K = 2048, reps = 20, algo_index = 0;
    char ta = 'T', tb = 'T';
    float ascale = 1.0f, bscale = 1.0f;
    bool list_algos = false;
};
static Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--mode") a.mode = v;
        else if (k == "--dtype") a.dtype = v;
        else if (k == "--arch") a.arch = v;
        else if (k == "--a") a.afile = v;
        else if (k == "--b") a.bfile = v;
        else if (k == "--c") a.cfile = v;
        else if (k == "--m") a.M = atoi(v.c_str());
        else if (k == "--n") a.N = atoi(v.c_str());
        else if (k == "--k") a.K = atoi(v.c_str());
        else if (k == "--reps") a.reps = atoi(v.c_str());
        else if (k == "--algo-index") a.algo_index = atoi(v.c_str());
        else if (k == "--ta") a.ta = v[0];
        else if (k == "--tb") a.tb = v[0];
        else if (k == "--ascale") a.ascale = atof(v.c_str());
        else if (k == "--bscale") a.bscale = atof(v.c_str());
        else if (k == "--list-algos") a.list_algos = atoi(v.c_str()) != 0;
    }
    return a;
}

static hipDataType dtype_of(const std::string& d) {
    if (d == "fp16") return HIP_R_16F;
    if (d == "bf16") return HIP_R_16BF;
    if (d == "fp32") return HIP_R_32F;
    if (d == "int8") return HIP_R_8I;
    if (d == "fp8e4m3") return HIP_R_8F_E4M3;
    if (d == "fp8e5m2") return HIP_R_8F_E5M2;
    printf("FATAL bad dtype %s\n", d.c_str()); exit(2);
}
static size_t dtype_bytes(const std::string& d) {
    if (d == "fp16" || d == "bf16") return 2;
    if (d == "fp32") return 4;
    return 1;
}

// Timed run with proper workspace handling via a heuristic result.
static double timed_lt(hipblasLtHandle_t h, hipblasLtMatmulDesc_t desc,
                       hipblasLtMatrixLayout_t lA, hipblasLtMatrixLayout_t lB,
                       hipblasLtMatrixLayout_t lC, const void* alpha,
                       const void* dA, const void* dB, const void* beta, void* dC,
                       hipblasLtMatmulHeuristicResult_t& res, int M, int N, int K,
                       int reps, bool* ok) {
    void* dws = nullptr;
    if (res.workspaceSize) CK(hipMalloc(&dws, res.workspaceSize));
    hipblasStatus_t s = hipblasLtMatmul(h, desc, alpha, dA, lA, dB, lB, beta,
                                        dC, lC, dC, lC, &res.algo, dws, res.workspaceSize, 0);
    if (s != HIPBLAS_STATUS_SUCCESS) { *ok = false; if (dws) hipFree(dws); return -(double)s; }
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    CK(hipDeviceSynchronize());
    hipEventRecord(e0);
    for (int i = 0; i < reps; i++)
        hipblasLtMatmul(h, desc, alpha, dA, lA, dB, lB, beta, dC, lC, dC, lC,
                        &res.algo, dws, res.workspaceSize, 0);
    hipEventRecord(e1); CK(hipDeviceSynchronize());
    float ms = 0; hipEventElapsedTime(&ms, e0, e1);
    if (dws) hipFree(dws);
    *ok = true;
    double sec = (ms / reps) / 1000.0;
    return 2.0 * M * N * K / sec / 1e12;
}

int main(int argc, char** argv) {
    Args A = parse(argc, argv);
    pick_device(A.arch.c_str());
    int M = A.M, N = A.N, K = A.K;

    if (A.mode == "dgemm" || A.mode == "tf32" || A.mode == "cgemm" || A.mode == "zgemm" || A.mode == "hgrid") {
        // rocBLAS path, grid convention (see file header).
        hipblasHandle_t h; CK(hipblasCreate(&h));
        auto Ahost = readfile(A.afile.c_str());
        auto Bhost = readfile(A.bfile.c_str());
        void *dA, *dB, *dC;
        CK(hipMalloc(&dA, Ahost.size())); CK(hipMalloc(&dB, Bhost.size()));
        CK(hipMemcpy(dA, Ahost.data(), Ahost.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(dB, Bhost.data(), Bhost.size(), hipMemcpyHostToDevice));
        hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
        if (A.mode == "dgemm") {
            CK(hipMalloc(&dC, (size_t)M * N * 8));
            double alpha = 1.0, beta = 0.0;
            auto call = [&]() {
                return hipblasDgemm(h, HIPBLAS_OP_T, HIPBLAS_OP_T, M, N, K, &alpha,
                                    (const double*)dA, K, (const double*)dB, N, &beta, (double*)dC, M);
            };
            CK(call()); CK(hipDeviceSynchronize());
            hipEventRecord(e0);
            for (int i = 0; i < A.reps; i++) call();
            hipEventRecord(e1); CK(hipDeviceSynchronize());
            float ms = 0; hipEventElapsedTime(&ms, e0, e1);
            std::vector<double> C((size_t)M * N);
            CK(hipMemcpy(C.data(), dC, C.size() * 8, hipMemcpyDeviceToHost));
            writefile(A.cfile.c_str(), C.data(), C.size() * 8);
            printf("RESULT mode=dgemm tf=%.3f ms=%.3f\n", 2.0 * M * N * K / ((ms / A.reps) / 1000.0) / 1e12, ms / A.reps);
            return 0;
        }
        if (A.mode == "tf32") {
#ifdef HIPBLAS_TF32_TENSOR_OP_MATH
            CK(hipblasSetMathMode(h, HIPBLAS_TF32_TENSOR_OP_MATH));
            printf("TF32 math mode set\n");
#else
            printf("RESULT mode=tf32 tf=-1 ms=-1 note=HIPBLAS_TF32_TENSOR_OP_MATH not in headers\n");
            return 0;
#endif
            CK(hipMalloc(&dC, (size_t)M * N * 4));
            float alpha = 1.0f, beta = 0.0f;
            auto call = [&]() {
                return hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_T, M, N, K, &alpha,
                                     dA, HIP_R_32F, K, dB, HIP_R_32F, N, &beta,
                                     dC, HIP_R_32F, M, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            };
            auto s0 = call();
            if (s0 != HIPBLAS_STATUS_SUCCESS) { printf("RESULT mode=tf32 tf=-1 ms=-1 gemmex_status=%d\n", (int)s0); return 0; }
            CK(hipDeviceSynchronize());
            hipEventRecord(e0);
            for (int i = 0; i < A.reps; i++) call();
            hipEventRecord(e1); CK(hipDeviceSynchronize());
            float ms = 0; hipEventElapsedTime(&ms, e0, e1);
            std::vector<float> C((size_t)M * N);
            CK(hipMemcpy(C.data(), dC, C.size() * 4, hipMemcpyDeviceToHost));
            writefile(A.cfile.c_str(), C.data(), C.size() * 4);
            printf("RESULT mode=tf32 tf=%.3f ms=%.3f\n", 2.0 * M * N * K / ((ms / A.reps) / 1000.0) / 1e12, ms / A.reps);
            return 0;
        }
        if (A.mode == "hgrid") {
            // hipblas GemmEx route (rocBLAS underneath), grid convention.
            // dtype: fp16/bf16/fp32 -> C fp32; int8 -> C int32.
            bool is8 = (A.dtype == "int8");
            hipDataType at = dtype_of(A.dtype);
            hipDataType ct = is8 ? HIP_R_32I : HIP_R_32F;
            hipblasComputeType_t comp = is8 ? HIPBLAS_COMPUTE_32I : HIPBLAS_COMPUTE_32F;
            size_t csz = (size_t)M * N * 4;
            CK(hipMalloc(&dC, csz));
            float af = 1.0f, bf = 0.0f; int ai = 1, bi = 0;
            const void* alpha = is8 ? (const void*)&ai : (const void*)&af;
            const void* beta = is8 ? (const void*)&bi : (const void*)&bf;
            auto call = [&]() {
                return hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_T, M, N, K, alpha,
                                     dA, at, K, dB, at, N, beta, dC, ct, M, comp, HIPBLAS_GEMM_DEFAULT);
            };
            auto s0 = call();
            if (s0 != HIPBLAS_STATUS_SUCCESS) { printf("RESULT mode=hgrid dtype=%s tf=-1 gemmex_status=%d\n", A.dtype.c_str(), (int)s0); return 0; }
            CK(hipDeviceSynchronize());
            hipEventRecord(e0);
            for (int i = 0; i < A.reps; i++) call();
            hipEventRecord(e1); CK(hipDeviceSynchronize());
            float ms = 0; hipEventElapsedTime(&ms, e0, e1);
            std::vector<char> C(csz);
            CK(hipMemcpy(C.data(), dC, csz, hipMemcpyDeviceToHost));
            writefile(A.cfile.c_str(), C.data(), csz);
            printf("RESULT mode=hgrid dtype=%s tf=%.3f ms=%.3f\n", A.dtype.c_str(),
                   2.0 * M * N * K / ((ms / A.reps) / 1000.0) / 1e12, ms / A.reps);
            return 0;
        }
        // complex paths: element = 2 floats (cgemm) or 2 doubles (zgemm)
        bool isz = (A.mode == "zgemm");
        size_t esz = isz ? 16 : 8;
        CK(hipMalloc(&dC, (size_t)M * N * esz));
        hipEventRecord(e0); // reuse events; real timing below
        if (!isz) {
            hipComplex alpha{1.0f, 0.0f}, beta{0.0f, 0.0f};
            auto call = [&]() {
                return hipblasCgemm(h, HIPBLAS_OP_T, HIPBLAS_OP_T, M, N, K, &alpha,
                                    (const hipComplex*)dA, K, (const hipComplex*)dB, N,
                                    &beta, (hipComplex*)dC, M);
            };
            CK(call()); CK(hipDeviceSynchronize());
            hipEventRecord(e0);
            for (int i = 0; i < A.reps; i++) call();
            hipEventRecord(e1); CK(hipDeviceSynchronize());
            float ms = 0; hipEventElapsedTime(&ms, e0, e1);
            std::vector<char> C((size_t)M * N * esz);
            CK(hipMemcpy(C.data(), dC, C.size(), hipMemcpyDeviceToHost));
            writefile(A.cfile.c_str(), C.data(), C.size());
            printf("RESULT mode=cgemm tf=%.3f ms=%.3f (complex flops counted 4x real)\n",
                   8.0 * M * N * K / ((ms / A.reps) / 1000.0) / 1e12, ms / A.reps);
            return 0;
        } else {
            hipDoubleComplex alpha{1.0, 0.0}, beta{0.0, 0.0};
            auto call = [&]() {
                return hipblasZgemm(h, HIPBLAS_OP_T, HIPBLAS_OP_T, M, N, K, &alpha,
                                    (const hipDoubleComplex*)dA, K, (const hipDoubleComplex*)dB, N,
                                    &beta, (hipDoubleComplex*)dC, M);
            };
            CK(call()); CK(hipDeviceSynchronize());
            hipEventRecord(e0);
            for (int i = 0; i < A.reps; i++) call();
            hipEventRecord(e1); CK(hipDeviceSynchronize());
            float ms = 0; hipEventElapsedTime(&ms, e0, e1);
            std::vector<char> C((size_t)M * N * esz);
            CK(hipMemcpy(C.data(), dC, C.size(), hipMemcpyDeviceToHost));
            writefile(A.cfile.c_str(), C.data(), C.size());
            printf("RESULT mode=zgemm tf=%.3f ms=%.3f (complex flops counted 4x real)\n",
                   8.0 * M * N * K / ((ms / A.reps) / 1000.0) / 1e12, ms / A.reps);
            return 0;
        }
    }

    // ---- hipblasLt modes: grid + scan ----
    hipDataType dt = dtype_of(A.dtype);
    size_t eb = dtype_bytes(A.dtype);
    bool isfp8 = (A.dtype == "fp8e4m3" || A.dtype == "fp8e5m2");
    bool isint8 = (A.dtype == "int8");
    hipblasLtHandle_t h; CK(hipblasLtCreate(&h));

    std::vector<char> Ahost, Bhost;
    if (A.mode == "grid") {
        Ahost = readfile(A.afile.c_str());
        Bhost = readfile(A.bfile.c_str());
    } else { // scan: Dec-probe fill pattern
        Ahost.resize((size_t)M * K * eb); Bhost.resize((size_t)K * N * eb);
        for (size_t i = 0; i < (size_t)M * K; i++) {
            float v = ((int)(i % 7) - 3) * 0.25f;
            if (A.dtype == "fp16") { __half hv = __float2half(v); memcpy(&Ahost[i * 2], &hv, 2); }
            else if (A.dtype == "fp32") memcpy(&Ahost[i * 4], &v, 4);
            else { __hip_fp8_e4m3 hv(v); Ahost[i] = *(char*)&hv; }
        }
        for (size_t i = 0; i < (size_t)K * N; i++) {
            float v = ((int)(i % 5) - 2) * 0.25f;
            if (A.dtype == "fp16") { __half hv = __float2half(v); memcpy(&Bhost[i * 2], &hv, 2); }
            else if (A.dtype == "fp32") memcpy(&Bhost[i * 4], &v, 4);
            else { __hip_fp8_e4m3 hv(v); Bhost[i] = *(char*)&hv; }
        }
    }
    void *dA, *dB, *dC, *dsa = nullptr, *dsb = nullptr;
    CK(hipMalloc(&dA, Ahost.size())); CK(hipMalloc(&dB, Bhost.size()));
    CK(hipMemcpy(dA, Ahost.data(), Ahost.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dB, Bhost.data(), Bhost.size(), hipMemcpyHostToDevice));
    hipDataType ctype = isint8 ? HIP_R_32I : HIP_R_32F;
    size_t cb = isint8 ? 4 : 4;
    CK(hipMalloc(&dC, (size_t)M * N * cb));

    hipblasLtMatmulDesc_t desc;
    hipblasComputeType_t comp = isint8 ? HIPBLAS_COMPUTE_32I : HIPBLAS_COMPUTE_32F;
    hipDataType scale_t = isint8 ? HIP_R_32I : HIP_R_32F;
    CK(hipblasLtMatmulDescCreate(&desc, comp, scale_t));
    hipblasOperation_t opa, opb;
    hipblasLtMatrixLayout_t lA, lB, lC;
    if (A.mode == "grid") {
        opa = HIPBLAS_OP_T; opb = HIPBLAS_OP_T;
        CK(hipblasLtMatrixLayoutCreate(&lA, dt, K, M, K));
        CK(hipblasLtMatrixLayoutCreate(&lB, dt, N, K, N));
        CK(hipblasLtMatrixLayoutCreate(&lC, ctype, M, N, M));
    } else {
        opa = (A.ta == 'T') ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        opb = (A.tb == 'T') ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        int64_t rA = (A.ta == 'T') ? K : M, cA = (A.ta == 'T') ? M : K;
        int64_t rB = (A.tb == 'T') ? N : K, cB = (A.tb == 'T') ? K : N;
        CK(hipblasLtMatrixLayoutCreate(&lA, dt, rA, cA, rA));
        CK(hipblasLtMatrixLayoutCreate(&lB, dt, rB, cB, rB));
        CK(hipblasLtMatrixLayoutCreate(&lC, ctype, M, N, M));
    }
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opa, sizeof(opa)));
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opb, sizeof(opb)));
    if (isfp8) {
        CK(hipMalloc(&dsa, 4)); CK(hipMalloc(&dsb, 4));
        float sa = A.ascale, sb = A.bscale;
        CK(hipMemcpy(dsa, &sa, 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dsb, &sb, 4, hipMemcpyHostToDevice));
        auto s1 = hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dsa, sizeof(void*));
        auto s2 = hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dsb, sizeof(void*));
        printf("FP8 scale attrs status: %d %d\n", (int)s1, (int)s2);
    }
    hipblasLtMatmulPreference_t pref;
    CK(hipblasLtMatmulPreferenceCreate(&pref));
    size_t maxws = 256ull * 1024 * 1024;
    CK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxws, sizeof(maxws)));
    const int MAXALGO = 24;
    std::vector<hipblasLtMatmulHeuristicResult_t> res(MAXALGO);
    int cnt = 0;
    auto hs = hipblasLtMatmulAlgoGetHeuristic(h, desc, lA, lB, lC, lC, pref, MAXALGO, res.data(), &cnt);
    if (hs != HIPBLAS_STATUS_SUCCESS || cnt == 0) {
        printf("RESULT mode=%s dtype=%s tf=-1 heur_status=%d cnt=%d\n", A.mode.c_str(), A.dtype.c_str(), (int)hs, cnt);
        return 0;
    }
    printf("HEURISTIC algos=%d\n", cnt);
    float alpha_f = 1.0f, beta_f = 0.0f;
    int alpha_i = 1, beta_i = 0;
    const void* alpha = isint8 ? (const void*)&alpha_i : (const void*)&alpha_f;
    const void* beta = isint8 ? (const void*)&beta_i : (const void*)&beta_f;

    if (A.list_algos) {
        for (int i = 0; i < cnt; i++) {
            bool ok = false;
            double tf = timed_lt(h, desc, lA, lB, lC, alpha, dA, dB, beta, dC, res[i], M, N, K, 10, &ok);
            printf("ALGO %d status=%s tf=%.3f ws=%zu\n", i, ok ? "ok" : "FAIL", ok ? tf : -tf, res[i].workspaceSize);
        }
        return 0;
    }
    int idx = A.algo_index;
    if (idx < 0 || idx >= cnt) idx = 0;
    bool ok = false;
    double tf = timed_lt(h, desc, lA, lB, lC, alpha, dA, dB, beta, dC, res[idx], M, N, K, A.reps, &ok);
    if (!ok) { printf("RESULT mode=%s dtype=%s tf=-1 matmul_fail_code=%.0f\n", A.mode.c_str(), A.dtype.c_str(), -tf); return 0; }
    std::vector<char> C((size_t)M * N * cb);
    CK(hipMemcpy(C.data(), dC, C.size(), hipMemcpyDeviceToHost));
    if (A.mode == "grid") writefile(A.cfile.c_str(), C.data(), C.size());
    printf("RESULT mode=%s dtype=%s tf=%.3f algo_idx=%d\n", A.mode.c_str(), A.dtype.c_str(), tf, idx);
    return 0;
}
