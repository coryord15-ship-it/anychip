#!/usr/bin/env python3
"""Survey B6: build proof_tn -- a hipBLASLt caller replicating torch's FP16
linear call (transa=T, transb=N, compute F32, from the B4 log). Prints the
heuristic default algo id + solution index, TF (two in-process passes, second
reported, Dec 11 warm-pass protocol), and an FP64-anchor grade."""
import base64, os, subprocess
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/b"
os.makedirs(D, exist_ok=True)
def out(s=""): print(s, flush=True)
def run(cmd, timeout=900, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
CPP = r"""
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#define CK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("ERR hipblaslt %d at line %d\n",(int)s,__LINE__); return 2; } }while(0)
#define HK(x) do{ auto s=(x); if(s!=hipSuccess){ printf("ERR hip %d at line %d\n",(int)s,__LINE__); return 2; } }while(0)
static float rnd(uint32_t &s){ s = s*1664525u + 1013904223u; return ((s>>9) & 0xFFFF) / 32768.0f - 1.0f; }
int main(int argc, char** argv){
    int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
    hipblasLtHandle_t h; CK(hipblasLtCreate(&h));
    hipblasLtMatmulDesc_t desc; CK(hipblasLtMatmulDescCreate(&desc, HIPBLASLT_COMPUTE_F32, HIP_R_32F));
    hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    hipblasLtMatrixLayout_t lA, lB, lD;
    CK(hipblasLtMatrixLayoutCreate(&lA, HIP_R_16F, K, M, K));   // stored A: (K x M), op -> MxK
    CK(hipblasLtMatrixLayoutCreate(&lB, HIP_R_16F, K, N, K));   // stored B: (K x N)
    CK(hipblasLtMatrixLayoutCreate(&lD, HIP_R_16F, M, N, M));   // D: (M x N) col-major
    // host data
    std::vector<__half> hA((size_t)K*M), hB((size_t)K*N);
    std::vector<double> Alog((size_t)M*K), Blog((size_t)K*N);
    uint32_t s = 12345;
    for (size_t i=0;i<Alog.size();i++) Alog[i] = rnd(s);
    for (size_t i=0;i<Blog.size();i++) Blog[i] = rnd(s);
    for (int m=0;m<M;m++) for (int k=0;k<K;k++) hA[(size_t)m*K+k] = __float2half((float)Alog[(size_t)m*K+k]);
    for (int n=0;n<N;n++) for (int k=0;k<K;k++) hB[(size_t)n*K+k] = __float2half((float)Blog[(size_t)k*N+n]);
    void *dA,*dB,*dD; HK(hipMalloc(&dA, hA.size()*2)); HK(hipMalloc(&dB, hB.size()*2)); HK(hipMalloc(&dD, (size_t)M*N*2));
    HK(hipMemcpy(dA, hA.data(), hA.size()*2, hipMemcpyHostToDevice));
    HK(hipMemcpy(dB, hB.data(), hB.size()*2, hipMemcpyHostToDevice));
    hipblasLtMatmulPreference_t pref; CK(hipblasLtMatmulPreferenceCreate(&pref));
    size_t maxws = (size_t)512*1024*1024;
    CK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxws, sizeof(maxws)));
    hipblasLtMatmulHeuristicResult_t res[16]; int cnt = 0;
    CK(hipblasLtMatmulAlgoGetHeuristic(h, desc, lA, lB, lD, lD, HIPBLASLT_MATMUL_PERF_NONE, pref, 16, res, &cnt));
    printf("HEURISTIC count=%d\n", cnt);
    hipblasLtMatmulAlgo_t algo = res[0].algo;
    unsigned char* ab = (unsigned char*)&algo;
    char idhex[33]; for (int i=0;i<16;i++) sprintf(idhex+2*i, "%02x", ab[i]); idhex[32]=0;
    uint32_t solidx; memcpy(&solidx, ab, 4);
    printf("DEFAULT id=%s index=%u ws=%zu\n", idhex, solidx, res[0].workspaceSize);
    size_t wsbytes = res[0].workspaceSize > 79691776 ? res[0].workspaceSize : 79691776;
    void* ws; HK(hipMalloc(&ws, wsbytes));
    float alpha = 1.0f, beta = 0.0f;
    auto call = [&]() { return hipblasLtMatmul(h, desc, &alpha, dA, lA, dB, lB, &beta, dD, lD, dD, lD, &algo, ws, wsbytes, 0); };
    CK(call()); HK(hipDeviceSynchronize());
    // grade vs FP64
    std::vector<__half> hD((size_t)M*N);
    HK(hipMemcpy(hD.data(), dD, hD.size()*2, hipMemcpyDeviceToHost));
    double num=0, den=0;
    for (int n=0;n<N;n++) for (int m=0;m<M;m++){
        double ref=0; for (int k=0;k<K;k++) ref += Alog[(size_t)m*K+k]*Blog[(size_t)k*N+n];
        double got = __half2float(hD[(size_t)n*M+m]);
        num += (got-ref)*(got-ref); den += ref*ref;
    }
    printf("GRADE rel=%.3e\n", sqrt(num/den));
    // timing: two passes of 50, report second (warm-pass protocol)
    for (int pass=0; pass<2; pass++){
        for (int i=0;i<10;i++) call();
        HK(hipDeviceSynchronize());
        hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
        hipEventRecord(e0);
        for (int i=0;i<50;i++) call();
        hipEventRecord(e1); HK(hipDeviceSynchronize());
        float ms; hipEventElapsedTime(&ms, e0, e1);
        double tf = 2.0*M*N*K / (ms/50.0) / 1e9;
        printf("PASS%d %.4f ms %.1f TF\n", pass, ms/50.0, tf);
    }
    return 0;
}
"""
open(f"{D}/proof_tn.cpp", "w").write(CPP)
rc, o = run(f"cd {D} && /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 proof_tn.cpp -o proof_tn -lhipblaslt 2>&1 | head -20; ls -la proof_tn 2>/dev/null")
out("== build rc=" + str(rc)); out(o[-1200:])
env = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}
rc, o = run(f"{D}/proof_tn 1024 2048 2048", timeout=600, env=env)
out(f"== proof_tn 1024 2048 2048 rc={rc}"); out(o[-900:])
out("B6 DONE")
