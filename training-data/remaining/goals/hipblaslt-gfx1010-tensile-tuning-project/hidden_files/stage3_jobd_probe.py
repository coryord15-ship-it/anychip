import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=1200, env=None):
    e = dict(os.environ); e.update(env or {})
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
    return (r.stdout + r.stderr)
os.makedirs(os.path.expanduser('~/stage3/probe'), exist_ok=True)
LOG = os.path.expanduser('~/stage3/jobd_probe.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)

CPP = r'''
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>

#define HIPCHK(x) do{ hipError_t e=(x); if(e!=hipSuccess){ printf("HIPERR %s @%d\n", hipGetErrorString(e), __LINE__); exit(3);} }while(0)

static double lcg(unsigned &s){ s = s*1664525u + 1013904223u; return ((s>>8) & 0xFFFFFF) / 8388608.0 - 1.0; }

template<typename T>
int run_case(const char* tname, hipblasDatatype_t dtype, hipblasComputeType_t compute, hipDataType scaleT,
             char ta, char tb, int M, int N, int K, int iters){
    hipblasOperation_t opA = (ta=='N') ? HIPBLAS_OP_N : HIPBLAS_OP_T;
    hipblasOperation_t opB = (tb=='N') ? HIPBLAS_OP_N : HIPBLAS_OP_T;
    int rowsA = (ta=='N') ? M : K, colsA = (ta=='N') ? K : M;
    int rowsB = (tb=='N') ? K : N, colsB = (tb=='N') ? N : K;
    int lda = rowsA, ldb = rowsB, ldc = M, ldd = M;
    std::vector<double> hA((size_t)lda*colsA), hB((size_t)ldb*colsB);
    unsigned s1 = 12345u + M*7 + N*13 + K, s2 = 987654u + K*3;
    for(auto &v : hA) v = lcg(s1);
    for(auto &v : hB) v = lcg(s2);
    std::vector<T> dAin(hA.size()), dBin(hB.size());
    for(size_t i=0;i<hA.size();i++) dAin[i]=(T)hA[i];
    for(size_t i=0;i<hB.size();i++) dBin[i]=(T)hB[i];
    T *dA,*dB,*dC,*dD;
    HIPCHK(hipMalloc(&dA, sizeof(T)*dAin.size()));
    HIPCHK(hipMalloc(&dB, sizeof(T)*dBin.size()));
    HIPCHK(hipMalloc(&dC, sizeof(T)*(size_t)M*N));
    HIPCHK(hipMalloc(&dD, sizeof(T)*(size_t)M*N));
    HIPCHK(hipMemcpy(dA, dAin.data(), sizeof(T)*dAin.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dB, dBin.data(), sizeof(T)*dBin.size(), hipMemcpyHostToDevice));
    HIPCHK(hipMemset(dC, 0, sizeof(T)*(size_t)M*N));
    HIPCHK(hipMemset(dD, 0, sizeof(T)*(size_t)M*N));
    hipblasLtHandle_t handle; hipblasStatus_t st = hipblasLtCreate(&handle);
    if(st != HIPBLAS_STATUS_SUCCESS){ printf("RESULT %s %c%c M=%d N=%d K=%d CREATE_FAIL st=%d\n", tname, ta, tb, M, N, K, (int)st); return 1; }
    hipblasLtMatmulDesc_t desc;
    st = hipblasLtMatmulDescCreate(&desc, compute, scaleT);
    if(st != HIPBLAS_STATUS_SUCCESS){ printf("RESULT %s %c%c M=%d N=%d K=%d DESC_FAIL st=%d\n", tname, ta, tb, M, N, K, (int)st); return 1; }
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    hipblasLtMatrixLayout_t lA,lB,lC,lD;
    hipblasLtMatrixLayoutCreate(&lA, dtype, rowsA, colsA, lda);
    hipblasLtMatrixLayoutCreate(&lB, dtype, rowsB, colsB, ldb);
    hipblasLtMatrixLayoutCreate(&lC, dtype, M, N, ldc);
    hipblasLtMatrixLayoutCreate(&lD, dtype, M, N, ldd);
    hipblasLtMatmulPreference_t pref; hipblasLtMatmulPreferenceCreate(&pref);
    size_t maxWs = 0;
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PERF_MAX_WORKSPACE_BYTES, &maxWs, sizeof(maxWs));
    hipblasLtMatmulHeuristicResult_t results[4]; int nAlgo = 0;
    st = hipblasLtMatmulAlgoGetHeuristic(handle, desc, lA, lB, lC, lD, pref, 4, results, &nAlgo);
    if(st != HIPBLAS_STATUS_SUCCESS || nAlgo == 0){
        printf("RESULT %s %c%c M=%d N=%d K=%d NO_ALGO st=%d n=%d\n", tname, ta, tb, M, N, K, (int)st, nAlgo);
        return 2;
    }
    double alpha_d = 1.0, beta_d = 0.0; float alpha_f = 1.0f, beta_f = 0.0f;
    const void* alpha = (scaleT==HIPBLAS_R_64F) ? (const void*)&alpha_d : (const void*)&alpha_f;
    const void* beta  = (scaleT==HIPBLAS_R_64F) ? (const void*)&beta_d  : (const void*)&beta_f;
    size_t wsSize = results[0].workspaceSize;
    void* ws = nullptr; if(wsSize) HIPCHK(hipMalloc(&ws, wsSize));
    st = hipblasLtMatmul(handle, desc, alpha, dA, lA, dB, lB, beta, dC, lC, dD, lD, &results[0].algo, ws, wsSize, 0);
    if(st != HIPBLAS_STATUS_SUCCESS){ printf("RESULT %s %c%c M=%d N=%d K=%d MATMUL_FAIL st=%d\n", tname, ta, tb, M, N, K, (int)st); return 1; }
    HIPCHK(hipDeviceSynchronize());
    std::vector<T> hD((size_t)M*N);
    HIPCHK(hipMemcpy(hD.data(), dD, sizeof(T)*hD.size(), hipMemcpyDeviceToHost));
    double maxAbs = 0.0, maxRel = 0.0;
    for(int j=0;j<N;j++) for(int i=0;i<M;i++){
        double acc = 0.0;
        for(int l=0;l<K;l++){
            double av = (ta=='N') ? hA[(size_t)i + (size_t)l*lda] : hA[(size_t)l + (size_t)i*lda];
            double bv = (tb=='N') ? hB[(size_t)l + (size_t)j*ldb] : hB[(size_t)j + (size_t)l*ldb];
            acc += av*bv;
        }
        double got = (double)hD[(size_t)i + (size_t)j*ldd];
        double err = fabs(got - acc);
        if(err > maxAbs) maxAbs = err;
        double rel = err / (fabs(acc) > 1.0 ? fabs(acc) : 1.0);
        if(rel > maxRel) maxRel = rel;
    }
    hipEvent_t ev0, ev1; hipEventCreate(&ev0); hipEventCreate(&ev1);
    for(int w=0; w<3; w++) hipblasLtMatmul(handle, desc, alpha, dA, lA, dB, lB, beta, dC, lC, dD, lD, &results[0].algo, ws, wsSize, 0);
    HIPCHK(hipDeviceSynchronize());
    hipEventRecord(ev0);
    for(int it=0; it<iters; it++) hipblasLtMatmul(handle, desc, alpha, dA, lA, dB, lB, beta, dC, lC, dD, lD, &results[0].algo, ws, wsSize, 0);
    hipEventRecord(ev1); HIPCHK(hipDeviceSynchronize());
    float ms = 0; hipEventElapsedTime(&ms, ev0, ev1);
    double sec = (ms/1000.0)/iters;
    double gflops = 2.0*M*N*K/sec/1e9;
    printf("RESULT %s %c%c M=%d N=%d K=%d maxAbsErr=%.3e maxRelErr=%.3e GFLOPS=%.2f algoFound=%d\n", tname, ta, tb, M, N, K, maxAbs, maxRel, gflops, nAlgo);
    hipblasLtMatmulPreferenceDestroy(pref);
    hipblasLtMatrixLayoutDestroy(lA); hipblasLtMatrixLayoutDestroy(lB); hipblasLtMatrixLayoutDestroy(lC); hipblasLtMatrixLayoutDestroy(lD);
    hipblasLtMatmulDescDestroy(desc); hipblasLtDestroy(handle);
    hipFree(dA); hipFree(dB); hipFree(dC); hipFree(dD); if(ws) hipFree(ws);
    return 0;
}

int main(int argc, char** argv){
    int ndev = 0; HIPCHK(hipGetDeviceCount(&ndev));
    int target = -1;
    for(int i=0;i<ndev;i++){
        hipDeviceProp_t p; HIPCHK(hipGetDeviceProperties(&p, i));
        printf("DEVICE %d name=%s arch=%s\n", i, p.name, p.gcnArchName);
        if(target < 0 && std::string(p.gcnArchName).find("gfx1010") == 0) target = i;
    }
    if(target < 0){ printf("NO_GFX1010_DEVICE\n"); return 4; }
    HIPCHK(hipSetDevice(target));
    printf("TARGET device %d (gfx1010)\n", target);
    if(argc > 1 && std::string(argv[1]) == "enum") return 0;
    // cases: dtype transA transB M N K
    struct Case { const char* t; char a; char b; int m; int n; int k; };
    Case cases[] = {
        {"f32",'N','T',256,64,32}, {"f32",'N','T',512,256,32}, {"f32",'N','T',1024,1024,32}, {"f32",'N','T',64,64,32},
        {"f32",'N','N',256,64,32}, {"f32",'N','T',256,64,64},
        {"f64",'N','T',256,64,32}, {"f64",'N','T',512,256,32}, {"f64",'N','T',1024,1024,32}, {"f64",'N','T',64,64,32},
        {"f64",'N','N',256,64,32},
    };
    for(auto &c : cases){
        if(std::string(c.t)=="f32") run_case<float>("f32", HIPBLAS_R_32F, HIPBLAS_COMPUTE_32F, HIPBLAS_R_32F, c.a, c.b, c.m, c.n, c.k, 20);
        else run_case<double>("f64", HIPBLAS_R_64F, HIPBLAS_COMPUTE_64F, HIPBLAS_R_64F, c.a, c.b, c.m, c.n, c.k, 20);
        fflush(stdout);
    }
    printf("PROBE_DONE\n");
    return 0;
}
'''
with open(os.path.expanduser('~/stage3/probe/probe.cpp'),'w') as fh: fh.write(CPP)
emit("=== compile probe ===")
emit(run("cd ~/stage3/probe && /opt/rocm-7.2.4/bin/hipcc -O2 -I$HOME/hipblaslt-gfx1010-install/include probe.cpp -o probe -L$HOME/hipblaslt-gfx1010-install/lib -lhipblaslt -Wl,-rpath,$HOME/hipblaslt-gfx1010-install/lib:/opt/rocm-7.2.4/lib 2>&1 | tail -n 20; ls -la probe 2>/dev/null", timeout=900))
emit("=== enum devices ===")
emit(run("cd ~/stage3/probe && LD_LIBRARY_PATH=$HOME/hipblaslt-gfx1010-install/lib:/opt/rocm-7.2.4/lib ./probe enum", timeout=300))
emit("=== VRAM before ===")
emit(run("/opt/rocm-7.2.4/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'"))
emit("=== run probe cases ===")
emit(run("cd ~/stage3/probe && LD_LIBRARY_PATH=$HOME/hipblaslt-gfx1010-install/lib:/opt/rocm-7.2.4/lib ./probe 2>&1", timeout=1200))
emit("=== VRAM after ===")
emit(run("/opt/rocm-7.2.4/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used'"))
print("DONE_STAGE3_JOBD", flush=True)
