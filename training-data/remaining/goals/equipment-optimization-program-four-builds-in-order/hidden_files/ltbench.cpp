// ltbench.cpp - hipBLASLt FP16 GEMM bench + FP64-anchor grade tool for Build 4 (gfx1201).
// Usage:
//   ltbench bench M N K <N|T> reps     -> default pick id + median TF (warm: 3 warmup calls, then reps timed batches)
//   ltbench grade M N K <N|T>          -> default pick id + max rel err vs CPU FP64 reference
// transb: N = Ailk_Bljk? NO: N -> TRANSA=N,TRANSB=N (Ailk_Bljk naming is TN file);
//         this tool: 'N' means both operands untransposed (NN problem, Ailk? -> hipblaslt NN),
//         'T' means TRANSB=T (the TN-extension caller orientation).
// Device: scans for gcnArchName gfx1201 and asserts the marketing name contains "9070".
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#define HK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIP_ERR %s\n", hipGetErrorString(e)); return 3; } }while(0)
#define CK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("BLAS_ERR %d\n", (int)s); return 4; } }while(0)

static hipblasLtHandle_t h;
static int pickDevice(){
    int ndev=0; HK(hipGetDeviceCount(&ndev));
    for(int i=0;i<ndev;i++){
        hipDeviceProp_t p; HK(hipGetDeviceProperties(&p,i));
        if(strstr(p.gcnArchName,"gfx1201")){
            printf("DEVICE %d name=%s arch=%s\n", i, p.name, p.gcnArchName);
            if(!strstr(p.name,"9070")){ printf("NAME_ASSERT_FAIL\n"); return -1; }
            HK(hipSetDevice(i)); return i;
        }
    }
    printf("NO_GFX1201\n"); return -1;
}

struct Gemm {
    hipblasLtMatmulDesc_t desc; hipblasLtMatrixLayout_t A,B,C,D;
    void *dA,*dB,*dC,*dD,*dws; size_t wsSize; hipblasLtMatmulAlgo_t algo; char idhex[40];
};

static int setup(Gemm& g, int M, int N, int K, char tb){
    CK(hipblasLtCreate(&h));
    CK(hipblasLtMatmulDescCreate(&g.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    hipblasOperation_t opN=HIPBLAS_OP_N, opT=HIPBLAS_OP_T;
    CK(hipblasLtMatmulDescSetAttribute(g.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    hipblasOperation_t opB = (tb=='T') ? opT : opN;
    CK(hipblasLtMatmulDescSetAttribute(g.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
    // A stored MxK col-major ld=M. B: NN -> KxN col-major ld=K. T -> stored NxK col-major ld=N (logical KxN after transpose).
    CK(hipblasLtMatrixLayoutCreate(&g.A, HIP_R_16F, M, K, M));
    if(tb=='T') CK(hipblasLtMatrixLayoutCreate(&g.B, HIP_R_16F, N, K, N));
    else        CK(hipblasLtMatrixLayoutCreate(&g.B, HIP_R_16F, K, N, K));
    CK(hipblasLtMatrixLayoutCreate(&g.C, HIP_R_16F, M, N, M));
    CK(hipblasLtMatrixLayoutCreate(&g.D, HIP_R_16F, M, N, M));
    size_t nb = (size_t)K*N;
    HK(hipMalloc(&g.dA,(size_t)M*K*2)); HK(hipMalloc(&g.dB,nb*2));
    HK(hipMalloc(&g.dC,(size_t)M*N*2)); HK(hipMalloc(&g.dD,(size_t)M*N*2));
    const size_t MAXWS=(size_t)1<<29;
    HK(hipMalloc(&g.dws,MAXWS));
    hipblasLtMatmulPreference_t pref; CK(hipblasLtMatmulPreferenceCreate(&pref));
    size_t ws=MAXWS;
    CK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    std::vector<hipblasLtMatmulHeuristicResult_t> res(64);
    int cnt=0;
    CK(hipblasLtMatmulAlgoGetHeuristic(h, g.desc, g.A, g.B, g.C, g.D, pref, 64, res.data(), &cnt));
    if(cnt<1){ printf("NO_ALGO\n"); return 5; }
    g.algo=res[0].algo; g.wsSize=res[0].workspaceSize;
    unsigned char idb[16]; memcpy(idb,&g.algo,16);
    for(int i=0;i<16;i++) sprintf(g.idhex+2*i,"%02x",idb[i]);
    return 0;
}

static float frand(unsigned& s){ s = s*1664525u + 1013904223u; return ((s>>8)&0xFFFF)/65535.0f*1.6f-0.8f; }

int main(int argc, char** argv){
    if(argc<6){ printf("USAGE ltbench <bench|grade> M N K <N|T> [reps]\n"); return 1; }
    const char* mode=argv[1];
    int M=atoi(argv[2]), N=atoi(argv[3]), K=atoi(argv[4]); char tb=argv[5][0];
    int reps = argc>6 ? atoi(argv[6]) : 30;
    if(pickDevice()<0) return 2;
    Gemm g; int rc=setup(g,M,N,K,tb); if(rc) return rc;
    printf("PICK id=%s\n", g.idhex);
    float alpha=1.0f, beta=0.0f;
    if(!strcmp(mode,"bench")){
        auto run=[&](){ return hipblasLtMatmul(h,g.desc,&alpha,g.dA,g.A,g.dB,g.B,&beta,g.dC,g.C,g.dD,g.D,&g.algo,g.dws,g.wsSize,0); };
        HK(hipMemset(g.dA,0x3c,(size_t)M*K*2)); HK(hipMemset(g.dB,0x3c,(size_t)K*N*2));
        for(int i=0;i<3;i++){ if(run()!=HIPBLAS_STATUS_SUCCESS){ printf("RUN_ERR\n"); return 5; } }
        HK(hipDeviceSynchronize());
        std::vector<double> ts;
        hipEvent_t e0,e1; HK(hipEventCreate(&e0)); HK(hipEventCreate(&e1));
        for(int r=0;r<reps;r++){
            HK(hipEventRecord(e0,0));
            if(run()!=HIPBLAS_STATUS_SUCCESS){ printf("RUN_ERR\n"); return 5; }
            HK(hipEventRecord(e1,0)); HK(hipEventSynchronize(e1));
            float ms; HK(hipEventElapsedTime(&ms,e0,e1)); ts.push_back(ms);
        }
        std::sort(ts.begin(),ts.end());
        double med=ts[ts.size()/2];
        double tf=2.0*M*N*K/(med*1e-3)/1e12;
        printf("BENCH M=%d N=%d K=%d TB=%c median_ms=%.4f TF=%.2f\n", M,N,K,tb,med,tf);
        return 0;
    }
    if(!strcmp(mode,"grade")){
        // deterministic pseudo-random inputs in [-0.8,0.8], FP16-valued
        std::vector<__half> hA((size_t)M*K), hB((size_t)K*N);
        unsigned s=12345u;
        for(size_t i=0;i<hA.size();i++) hA[i]=__float2half(frand(s));
        for(size_t i=0;i<hB.size();i++) hB[i]=__float2half(frand(s));
        HK(hipMemcpy(g.dA,hA.data(),hA.size()*2,hipMemcpyHostToDevice));
        // B device buffer holds the STORED matrix: NN -> KxN col-major (same array);
        // T -> stored NxK col-major = the transpose view of logical KxN: fill accordingly.
        std::vector<__half> hBs((size_t)K*N);
        if(tb=='T'){ for(int n=0;n<N;n++) for(int k=0;k<K;k++) hBs[(size_t)n + (size_t)k*N] = hB[(size_t)k + (size_t)n*K]; }
        else hBs=hB;
        HK(hipMemcpy(g.dB,hBs.data(),hBs.size()*2,hipMemcpyHostToDevice));
        auto st=hipblasLtMatmul(h,g.desc,&alpha,g.dA,g.A,g.dB,g.B,&beta,g.dC,g.C,g.dD,g.D,&g.algo,g.dws,g.wsSize,0);
        if(st!=HIPBLAS_STATUS_SUCCESS){ printf("RUN_ERR %d\n",(int)st); return 5; }
        HK(hipDeviceSynchronize());
        std::vector<__half> hD((size_t)M*N);
        HK(hipMemcpy(hD.data(),g.dD,hD.size()*2,hipMemcpyDeviceToHost));
        double maxRel=0.0, maxAbs=0.0; long bad=0;
        #pragma omp parallel for reduction(max:maxRel,maxAbs) reduction(+:bad) schedule(static)
        for(int n=0;n<N;n++){
            for(int m=0;m<M;m++){
                double acc=0.0;
                for(int k=0;k<K;k++){
                    double a=__half2float(hA[(size_t)m + (size_t)k*M]);
                    double b=__half2float(hB[(size_t)k + (size_t)n*K]);
                    acc+=a*b;
                }
                double got=__half2float(hD[(size_t)m + (size_t)n*M]);
                double d=fabs(got-acc); double rel=d/(fabs(acc)+1e-3);
                if(d>maxAbs)maxAbs=d; if(rel>maxRel)maxRel=rel;
                if(!(got==got)) bad++;
            }
        }
        printf("GRADE M=%d N=%d K=%d TB=%c maxAbs=%.3e maxRel=%.3e nan=%ld\n", M,N,K,tb,maxAbs,maxRel,bad);
        return 0;
    }
    printf("BAD_MODE\n"); return 1;
}
