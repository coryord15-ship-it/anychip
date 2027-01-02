#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hipsparselt/hipsparselt.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

static float toF(const void* p, hipDataType t, size_t i)
{
    if(t == HIP_R_16F)
        return (float)((const __half*)p)[i];
    if(t == HIP_R_16BF)
        return (float)((const hip_bfloat16*)p)[i];
    if(t == HIP_R_8I)
        return (float)((const int8_t*)p)[i];
    if(t == HIP_R_32F)
        return ((const float*)p)[i];
    return 0.f;
}
static void fromF(void* p, hipDataType t, size_t i, float v)
{
    if(t == HIP_R_16F)
        ((__half*)p)[i] = (__half)v;
    else if(t == HIP_R_16BF)
        ((hip_bfloat16*)p)[i] = (hip_bfloat16)v;
    else if(t == HIP_R_8I)
        ((int8_t*)p)[i] = (int8_t)v;
    else if(t == HIP_R_32F)
        ((float*)p)[i] = v;
}
static size_t esz(hipDataType t)
{
    return (t == HIP_R_16F || t == HIP_R_16BF) ? 2 : (t == HIP_R_8I ? 1 : 4);
}

struct Case
{
    const char*   name;
    hipDataType   dt; // A/B element type
    hipDataType   odt; // C/D element type
    int           compute; // hipsparseLtComputetype_t value
    int           prune; // hipsparseLtPruneAlg_t value
    int           sparse_b;
    long          m, n, k;
    int           batch;
    int           alg_loop; // also iterate ALG_CONFIG_ID values at plan init
};

static void run_case(const Case& cs)
{
    long m = cs.m, n = cs.n, k = cs.k;
    int  batch = cs.batch;
    // Stored geometry, COL order, trans_a = NT, trans_b = T (upstream example layout)
    long   lda = m, ldb = n, ldc = m, ldd = m;
    long   size_a = m * k, size_b = n * k, size_c = m * n;
    size_t ea = esz(cs.dt), eo = esz(cs.odt);
    std::vector<char> ha(size_a * batch * ea), hb(size_b * batch * ea),
        hc(size_c * batch * eo), hd(size_c * batch * eo),
        hpr((cs.sparse_b ? size_b : size_a) * batch * ea);
    srand(1);
    for(long i = 0; i < size_a * batch; i++)
        fromF(ha.data(), cs.dt, i, (rand() % 7) - 3);
    for(long i = 0; i < size_b * batch; i++)
        fromF(hb.data(), cs.dt, i, (rand() % 7) - 3);
    for(long i = 0; i < size_c * batch; i++)
        fromF(hc.data(), cs.odt, i, 0.f);

    void *da, *db, *dc, *dd, *dp;
    int*  dvalid;
    hipMalloc(&da, size_a * batch * ea);
    hipMalloc(&db, size_b * batch * ea);
    hipMalloc(&dc, size_c * batch * eo);
    hipMalloc(&dd, size_c * batch * eo);
    hipMalloc(&dp, (cs.sparse_b ? size_b : size_a) * batch * ea);
    hipMalloc(&dvalid, sizeof(int));
    hipMemcpy(da, ha.data(), size_a * batch * ea, hipMemcpyHostToDevice);
    hipMemcpy(db, hb.data(), size_b * batch * ea, hipMemcpyHostToDevice);
    hipMemcpy(dc, hc.data(), size_c * batch * eo, hipMemcpyHostToDevice);

    hipsparseLtHandle_t handle;
    hipsparseStatus_t   st_init = hipsparseLtInit(&handle);
    hipsparseLtMatDescriptor_t      matA, matB, matC, matD;
    hipsparseLtMatmulDescriptor_t   matmul;
    hipsparseLtMatmulAlgSelection_t alg_sel;
    hipsparseStatus_t stA, stB, stC, stD, stMM, stAlg, stPrune, stCheck = (hipsparseStatus_t)-1,
                               stPlan = (hipsparseStatus_t)-1;
    int valid = -99;
    if(!cs.sparse_b)
    {
        stA = hipsparseLtStructuredDescriptorInit(
            &handle, &matA, m, k, lda, 16, cs.dt, HIPSPARSE_ORDER_COL, HIPSPARSELT_SPARSITY_50_PERCENT);
        stB = hipsparseLtDenseDescriptorInit(&handle, &matB, n, k, ldb, 16, cs.dt, HIPSPARSE_ORDER_COL);
    }
    else
    {
        stA = hipsparseLtDenseDescriptorInit(&handle, &matA, m, k, lda, 16, cs.dt, HIPSPARSE_ORDER_COL);
        stB = hipsparseLtStructuredDescriptorInit(
            &handle, &matB, n, k, ldb, 16, cs.dt, HIPSPARSE_ORDER_COL, HIPSPARSELT_SPARSITY_50_PERCENT);
    }
    stC = hipsparseLtDenseDescriptorInit(&handle, &matC, m, n, ldc, 16, cs.odt, HIPSPARSE_ORDER_COL);
    stD = hipsparseLtDenseDescriptorInit(&handle, &matD, m, n, ldd, 16, cs.odt, HIPSPARSE_ORDER_COL);
    // batch attributes, as the upstream example sets them on all four descriptors
    long sa = size_a, sb = size_b, sc = size_c;
    int  bc = batch;
    hipsparseLtMatDescSetAttribute(&handle, &matA, HIPSPARSELT_MAT_NUM_BATCHES, &bc, sizeof(bc));
    hipsparseLtMatDescSetAttribute(&handle, &matA, HIPSPARSELT_MAT_BATCH_STRIDE, &sa, sizeof(sa));
    hipsparseLtMatDescSetAttribute(&handle, &matB, HIPSPARSELT_MAT_NUM_BATCHES, &bc, sizeof(bc));
    hipsparseLtMatDescSetAttribute(&handle, &matB, HIPSPARSELT_MAT_BATCH_STRIDE, &sb, sizeof(sb));
    hipsparseLtMatDescSetAttribute(&handle, &matC, HIPSPARSELT_MAT_NUM_BATCHES, &bc, sizeof(bc));
    hipsparseLtMatDescSetAttribute(&handle, &matC, HIPSPARSELT_MAT_BATCH_STRIDE, &sc, sizeof(sc));
    hipsparseLtMatDescSetAttribute(&handle, &matD, HIPSPARSELT_MAT_NUM_BATCHES, &bc, sizeof(bc));
    hipsparseLtMatDescSetAttribute(&handle, &matD, HIPSPARSELT_MAT_BATCH_STRIDE, &sc, sizeof(sc));

    stMM  = hipsparseLtMatmulDescriptorInit(&handle,
                                           &matmul,
                                           HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                           HIPSPARSE_OPERATION_TRANSPOSE,
                                           &matA,
                                           &matB,
                                           &matC,
                                           &matD,
                                           (hipsparseLtComputetype_t)cs.compute);
stAlg = (hipsparseStatus_t)-77; // deferred in prune-first variant
    fprintf(stderr, "STAGE desc done stA=%d stB=%d stC=%d stD=%d stMM=%d stAlg=%d\n",(int)stA,(int)stB,(int)stC,(int)stD,(int)stMM,(int)stAlg);
    if((stAlg != HIPSPARSE_STATUS_SUCCESS && stAlg != (hipsparseStatus_t)-77) || stMM != HIPSPARSE_STATUS_SUCCESS)
    {
        printf("CASE %s dt=%d odt=%d compute=%d prune=%s sparse=%s m=%ld n=%ld k=%ld batch=%d | "
               "init=%d descA=%d descB=%d descC=%d descD=%d matmulInit=%d algSel=%d prune=SKIP "
               "pruneCheck=SKIP valid=- plan=SKIP (stopped at failed alg selection)\n",
               cs.name, (int)cs.dt, (int)cs.odt, cs.compute, cs.prune == 0 ? "TILE" : "STRIP",
               cs.sparse_b ? "B" : "A", m, n, k, batch, (int)st_init, (int)stA, (int)stB,
               (int)stC, (int)stD, (int)stMM, (int)stAlg);
        fflush(stdout);
        hipsparseLtDestroy(&handle);
        hipFree(da); hipFree(db); hipFree(dc); hipFree(dd); hipFree(dp); hipFree(dvalid);
        return;
    }
    stPrune = hipsparseLtSpMMAPrune(
        &handle, &matmul, cs.sparse_b ? db : da, dp, (hipsparseLtPruneAlg_t)cs.prune, nullptr);
    hipStreamSynchronize(nullptr);
    if(stPrune == HIPSPARSE_STATUS_SUCCESS)
    {
        int hv = -99;
        hipMemset(dvalid, 0, sizeof(int));
        stCheck = hipsparseLtSpMMAPruneCheck(&handle, &matmul, dp, dvalid, nullptr);
        hipStreamSynchronize(nullptr);
        hipMemcpy(&hv, dvalid, sizeof(int), hipMemcpyDeviceToHost);
        valid = hv;
        hipMemcpy(hpr.data(), dp, (cs.sparse_b ? size_b : size_a) * batch * ea, hipMemcpyDeviceToHost);
    }
    fprintf(stderr, "STAGE prune done stPrune=%d check=%d valid=%d\n",(int)stPrune,(int)stCheck,valid);
    stAlg = hipsparseLtMatmulAlgSelectionInit(
        &handle, &alg_sel, &matmul, HIPSPARSELT_MATMUL_ALG_DEFAULT);
    fprintf(stderr, "STAGE prune-first alg done stAlg=%d\n", (int)stAlg);
    hipsparseLtMatmulPlan_t plan;
    stPlan = (stAlg == HIPSPARSE_STATUS_SUCCESS)
                 ? hipsparseLtMatmulPlanInit(&handle, &plan, &matmul, &alg_sel)
                 : stAlg;
    fprintf(stderr, "STAGE plan done stPlan=%d\n",(int)stPlan);
    printf("CASE %s dt=%d odt=%d compute=%d prune=%s sparse=%s m=%ld n=%ld k=%ld batch=%d | "
           "init=%d descA=%d descB=%d descC=%d descD=%d matmulInit=%d algSel=%d prune=%d "
           "pruneCheck=%d valid=%d plan=%d",
           cs.name,
           (int)cs.dt,
           (int)cs.odt,
           cs.compute,
           cs.prune == 0 ? "TILE" : "STRIP",
           cs.sparse_b ? "B" : "A",
           m,
           n,
           k,
           batch,
           (int)st_init,
           (int)stA,
           (int)stB,
           (int)stC,
           (int)stD,
           (int)stMM,
           (int)stAlg,
           (int)stPrune,
           (int)stCheck,
           valid,
           (int)stPlan);
    if(cs.alg_loop && stPlan != HIPSPARSE_STATUS_SUCCESS)
    {
        int maxid = -1;
        hipsparseLtMatmulAlgAttribute_t dummy;
        (void)dummy;
        hipsparseStatus_t stq = hipsparseLtMatmulAlgGetAttribute(
            &handle, &alg_sel, HIPSPARSELT_MATMUL_ALG_CONFIG_MAX_ID, &maxid, sizeof(maxid));
        printf(" | algMaxIdQuery=%d maxId=%d | configIds:", (int)stq, maxid);
        int lim = (maxid >= 0 && maxid < 64) ? maxid : -1;
        for(int cid = 0; cid <= lim; cid++)
        {
            hipsparseLtMatmulAlgSelection_t as2;
            hipsparseLtMatmulAlgSelectionInit(&handle, &as2, &matmul, HIPSPARSELT_MATMUL_ALG_DEFAULT);
            hipsparseLtMatmulAlgSetAttribute(
                &handle, &as2, HIPSPARSELT_MATMUL_ALG_CONFIG_ID, &cid, sizeof(cid));
            hipsparseLtMatmulPlan_t p2;
            hipsparseStatus_t       s2 = hipsparseLtMatmulPlanInit(&handle, &p2, &matmul, &as2);
            printf(" %d:%d", cid, (int)s2);
            if(s2 == HIPSPARSE_STATUS_SUCCESS)
                hipsparseLtMatmulPlanDestroy(&p2);
        }
    }
    double maxrel = -1;
    if(stPlan == HIPSPARSE_STATUS_SUCCESS)
    {
        size_t ws = 0, csz = 0, cbsz = 0;
        hipsparseStatus_t stWs = hipsparseLtMatmulGetWorkspace(&handle, &plan, &ws);
        hipsparseStatus_t stCs = hipsparseLtSpMMACompressedSize(&handle, &plan, &csz, &cbsz);
        void *dws = nullptr, *dcomp, *dcbuf;
        if(ws)
            hipMalloc(&dws, ws);
        hipMalloc(&dcomp, csz ? csz : 16);
        hipMalloc(&dcbuf, cbsz ? cbsz : 16);
        hipsparseStatus_t stComp = hipsparseLtSpMMACompress(&handle, &plan, dp, dcomp, dcbuf, nullptr);
        float  alpha_f = 1.f, beta_f = 0.f;
        int    alpha_i = 1, beta_i = 0;
        void*  palpha = (cs.compute == (int)HIPSPARSELT_COMPUTE_32I) ? (void*)&alpha_i : (void*)&alpha_f;
        void*  pbeta  = (cs.compute == (int)HIPSPARSELT_COMPUTE_32I) ? (void*)&beta_i : (void*)&beta_f;
        hipStream_t streams[1] = {nullptr};
        hipsparseStatus_t stMMrun = hipsparseLtMatmul(&handle,
                                                      &plan,
                                                      palpha,
                                                      cs.sparse_b ? da : dcomp,
                                                      cs.sparse_b ? dcomp : db,
                                                      pbeta,
                                                      dc,
                                                      dd,
                                                      dws,
                                                      streams,
                                                      1);
        hipError_t herr = hipStreamSynchronize(nullptr);
        hipMemcpy(hd.data(), dd, size_c * batch * eo, hipMemcpyDeviceToHost);
        // CPU FP64 reference: D = A_pruned x B^T-logical (beta=0)
        double maxdiff = 0, maxref = 0;
        for(int b = 0; b < batch; b++)
        {
            for(long i = 0; i < m; i++)
            {
                for(long j = 0; j < n; j++)
                {
                    double acc = 0;
                    for(long kk = 0; kk < k; kk++)
                    {
                        // A stored col-major m x k: A(i,kk) at i + kk*lda (batch offset b*size_a)
                        float av = cs.sparse_b
                                       ? toF(ha.data(), cs.dt, b * size_a + i + kk * lda)
                                       : toF(hpr.data(), cs.dt, b * size_a + i + kk * lda);
                        // B stored col-major n x k, transposed: Blog(kk,j) = Bstored(j,kk) at j + kk*ldb
                        float bv = cs.sparse_b
                                       ? toF(hpr.data(), cs.dt, b * size_b + j + kk * ldb)
                                       : toF(hb.data(), cs.dt, b * size_b + j + kk * ldb);
                        acc += (double)av * (double)bv;
                    }
                    float got = toF(hd.data(), cs.odt, b * size_c + i + j * ldd);
                    double d = fabs((double)got - acc);
                    if(d > maxdiff)
                        maxdiff = d;
                    if(fabs(acc) > maxref)
                        maxref = fabs(acc);
                }
            }
        }
        maxrel = maxref > 0 ? maxdiff / maxref : maxdiff;
        printf(" | ws=%d csz=%d compress=%d matmul=%d hipSync=%d maxrel=%.3e",
               (int)stWs,
               (int)stCs,
               (int)stComp,
               (int)stMMrun,
               (int)herr,
               maxrel);
        hipsparseLtMatmulPlanDestroy(&plan);
        hipFree(dcomp);
        hipFree(dcbuf);
        if(dws)
            hipFree(dws);
    }
    printf("\n");
    fflush(stdout);
    hipsparseLtMatDescriptorDestroy(&matA);
    hipsparseLtMatDescriptorDestroy(&matB);
    hipsparseLtMatDescriptorDestroy(&matC);
    hipsparseLtMatDescriptorDestroy(&matD);
    hipsparseLtDestroy(&handle);
    hipFree(da);
    hipFree(db);
    hipFree(dc);
    hipFree(dd);
    hipFree(dp);
    hipFree(dvalid);
}

int main(int argc, char** argv)
{
    hipDeviceProp_t p;
    hipGetDeviceProperties(&p, 0);
    printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
    // compute enum: HIPSPARSELT_COMPUTE_32I=1? order in header: 16F=0, 32I, 32F, TF32...
    // Use named constants directly below.
    Case cases[] = {
        // name, dt, odt, compute, prune, sparse_b, m, n, k, batch, alg_loop
        {"sweep-defaults-127x128x129", HIP_R_16F, HIP_R_16F, HIPSPARSELT_COMPUTE_32F, 1, 0, 127, 128, 129, 1, 0},
        {"f16-strip-A-128", HIP_R_16F, HIP_R_16F, HIPSPARSELT_COMPUTE_32F, 1, 0, 128, 128, 128, 1, 1},
        {"f16-tile-A-128", HIP_R_16F, HIP_R_16F, HIPSPARSELT_COMPUTE_32F, 0, 0, 128, 128, 128, 1, 0},
        {"f16-strip-B-128", HIP_R_16F, HIP_R_16F, HIPSPARSELT_COMPUTE_32F, 1, 1, 128, 128, 128, 1, 0},
        {"f16-strip-A-64", HIP_R_16F, HIP_R_16F, HIPSPARSELT_COMPUTE_32F, 1, 0, 64, 64, 64, 1, 0},
        {"f16-strip-A-256", HIP_R_16F, HIP_R_16F, HIPSPARSELT_COMPUTE_32F, 1, 0, 256, 256, 256, 1, 0},
        {"f16-strip-A-1024", HIP_R_16F, HIP_R_16F, HIPSPARSELT_COMPUTE_32F, 1, 0, 1024, 1024, 1024, 1, 0},
        {"f16-strip-A-128-batch2", HIP_R_16F, HIP_R_16F, HIPSPARSELT_COMPUTE_32F, 1, 0, 128, 128, 128, 2, 0},
        {"bf16-strip-A-128", HIP_R_16BF, HIP_R_16BF, HIPSPARSELT_COMPUTE_32F, 1, 0, 128, 128, 128, 1, 0},
        {"bf16-strip-A-256", HIP_R_16BF, HIP_R_16BF, HIPSPARSELT_COMPUTE_32F, 1, 0, 256, 256, 256, 1, 0},
        {"i8-strip-A-128", HIP_R_8I, HIP_R_8I, HIPSPARSELT_COMPUTE_32I, 1, 0, 128, 128, 128, 1, 0},
        {"i8-strip-A-256", HIP_R_8I, HIP_R_8I, HIPSPARSELT_COMPUTE_32I, 1, 0, 256, 256, 256, 1, 0},
        {"f32-tf32-strip-A-128", HIP_R_32F, HIP_R_32F, HIPSPARSELT_COMPUTE_TF32, 1, 0, 128, 128, 128, 1, 0},
    };
    if(argc > 1)
    {
        int idx = atoi(argv[1]);
        if(idx >= 0 && idx < (int)(sizeof(cases) / sizeof(cases[0])))
            run_case(cases[idx]);
        printf("HARNESS_DONE\n");
        return 0;
    }
    for(auto& c : cases)
        run_case(c);
    printf("HARNESS_DONE\n");
    return 0;
}
