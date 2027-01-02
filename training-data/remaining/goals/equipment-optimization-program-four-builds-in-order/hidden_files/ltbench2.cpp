// ltbench2.cpp - Build 4 sweep/force tool for our gfx1201 hipBLASLt.
// Modes:
//   sweep M N K <N|T>           -> enumerate heuristic algos, time each, print top10 by TF
//   forcebench M N K <N|T> idx reps -> time the algo whose solution index == idx
//   forcegrade M N K <N|T> idx  -> FP64-anchor grade of the algo with solution index == idx
// Device: gfx1201 asserted by arch + "9070" in name.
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
static hipblasLtMatmulDesc_t desc;
static hipblasLtMatrixLayout_t A,B,C,D;
static void *dA,*dB,*dC,*dD,*dws;
static const size_t MAXWS=(size_t)1<<29;
static std::vector<hipblasLtMatmulHeuristicResult_t> RES;

static unsigned idxOf(const hipblasLtMatmulAlgo_t& a){
    unsigned v; memcpy(&v,&a,4); return v;
}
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
static int setup(int M,int N,int K,char tb){
    CK(hipblasLtCreate(&h));
    CK(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    hipblasOperation_t opN=HIPBLAS_OP_N, opT=HIPBLAS_OP_T;
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    hipblasOperation_t opB=(tb=='T')?opT:opN;
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
    CK(hipblasLtMatrixLayoutCreate(&A, HIP_R_16F, M, K, M));
    if(tb=='T') CK(hipblasLtMatrixLayoutCreate(&B, HIP_R_16F, N, K, N));
    else        CK(hipblasLtMatrixLayoutCreate(&B, HIP_R_16F, K, N, K));
    CK(hipblasLtMatrixLayoutCreate(&C, HIP_R_16F, M, N, M));
    CK(hipblasLtMatrixLayoutCreate(&D, HIP_R_16F, M, N, M));
    HK(hipMalloc(&dA,(size_t)M*K*2)); HK(hipMalloc(&dB,(size_t)K*N*2));
    HK(hipMalloc(&dC,(size_t)M*N*2)); HK(hipMalloc(&dD,(size_t)M*N*2));
    HK(hipMalloc(&dws,MAXWS));
    hipblasLtMatmulPreference_t pref; CK(hipblasLtMatmulPreferenceCreate(&pref));
    size_t ws=MAXWS;
    CK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    RES.assign(2048, hipblasLtMatmulHeuristicResult_t{});
    int cnt=0;
    CK(hipblasLtMatmulAlgoGetHeuristic(h, desc, A, B, C, D, pref, 2048, RES.data(), &cnt));
    RES.resize(cnt);
    printf("HEURISTIC_COUNT %d\n", cnt);
    return cnt>0?0:5;
}
static hipblasStatus_t runAlgo(const hipblasLtMatmulHeuristicResult_t& r){
    float alpha=1.0f, beta=0.0f;
    return hipblasLtMatmul(h, desc, &alpha, dA, A, dB, B, &beta, dC, C, dD, D, &r.algo, dws, r.workspaceSize, 0);
}
static float frand(unsigned& s){ s = s*1664525u + 1013904223u; return ((s>>8)&0xFFFF)/65535.0f*1.6f-0.8f; }

int main(int argc, char** argv){
    if(argc<6){ printf("USAGE\n"); return 1; }
    const char* mode=argv[1];
    int M=atoi(argv[2]), N=atoi(argv[3]), K=atoi(argv[4]); char tb=argv[5][0];
    if(pickDevice()<0) return 2;
    int rc=setup(M,N,K,tb); if(rc) return rc;
    if(!strcmp(mode,"sweep")){
        HK(hipMemset(dA,0x3c,(size_t)M*K*2)); HK(hipMemset(dB,0x3c,(size_t)K*N*2));
        struct R{ unsigned idx; double tf; };
        std::vector<R> out;
        hipEvent_t e0,e1; HK(hipEventCreate(&e0)); HK(hipEventCreate(&e1));
        for(size_t i=0;i<RES.size();i++){
            if(runAlgo(RES[i])!=HIPBLAS_STATUS_SUCCESS) continue;
            HK(hipDeviceSynchronize());
            const int REPS=15;
            HK(hipEventRecord(e0,0));
            bool ok=true;
            for(int r=0;r<REPS;r++) if(runAlgo(RES[i])!=HIPBLAS_STATUS_SUCCESS){ ok=false; break; }
            HK(hipEventRecord(e1,0)); HK(hipEventSynchronize(e1));
            if(!ok) continue;
            float ms; HK(hipEventElapsedTime(&ms,e0,e1));
            double tf=2.0*M*N*K/(ms/REPS*1e-3)/1e12;
            out.push_back({idxOf(RES[i].algo), tf});
        }
        std::sort(out.begin(), out.end(), [](const R&a, const R&b){ return a.tf>b.tf; });
        printf("SWEEP M=%d N=%d K=%d TB=%c valid=%zu\n", M,N,K,tb,out.size());
        for(size_t i=0;i<std::min<size_t>(out.size(),10);i++) printf("  TOP idx=%u TF=%.2f\n", out[i].idx, out[i].tf);
        return 0;
    }

    if(!strcmp(mode,"sweeprep")){
        HK(hipMemset(dA,0x3c,(size_t)M*K*2)); HK(hipMemset(dB,0x3c,(size_t)K*N*2));
        struct R{ unsigned idx; double tf; };
        std::vector<R> out;
        hipEvent_t e0,e1; HK(hipEventCreate(&e0)); HK(hipEventCreate(&e1));
        for(size_t i=0;i<RES.size();i++){
            if(runAlgo(RES[i])!=HIPBLAS_STATUS_SUCCESS) continue;
            HK(hipDeviceSynchronize());
            std::vector<double> ts;
            bool ok=true;
            for(int r=0;r<20;r++){
                HK(hipEventRecord(e0,0));
                if(runAlgo(RES[i])!=HIPBLAS_STATUS_SUCCESS){ ok=false; break; }
                HK(hipEventRecord(e1,0)); HK(hipEventSynchronize(e1));
                float ms; HK(hipEventElapsedTime(&ms,e0,e1)); ts.push_back(ms);
            }
            if(!ok) continue;
            std::sort(ts.begin(),ts.end());
            double med=ts[ts.size()/2];
            out.push_back({idxOf(RES[i].algo), 2.0*M*N*K/(med*1e-3)/1e12});
        }
        std::sort(out.begin(), out.end(), [](const R&a, const R&b){ return a.tf>b.tf; });
        printf("SWEEPREP M=%d N=%d K=%d TB=%c valid=%zu\n", M,N,K,tb,out.size());
        for(size_t i=0;i<std::min<size_t>(out.size(),10);i++) printf("  TOP idx=%u TF=%.2f\n", out[i].idx, out[i].tf);
        return 0;
    }
    // force modes
    unsigned want=(unsigned)atoi(argv[6]);
    const hipblasLtMatmulHeuristicResult_t* fr=nullptr;
    for(auto& r: RES) if(idxOf(r.algo)==want){ fr=&r; break; }
    if(!fr){ printf("IDX_NOT_IN_HEURISTIC %u\n", want); return 6; }
    if(!strcmp(mode,"forcebench")){
        int reps = argc>7 ? atoi(argv[7]) : 30;
        HK(hipMemset(dA,0x3c,(size_t)M*K*2)); HK(hipMemset(dB,0x3c,(size_t)K*N*2));
        for(int i=0;i<3;i++) runAlgo(*fr);
        HK(hipDeviceSynchronize());
        std::vector<double> ts; hipEvent_t e0,e1; HK(hipEventCreate(&e0)); HK(hipEventCreate(&e1));
        for(int r=0;r<reps;r++){
            HK(hipEventRecord(e0,0)); runAlgo(*fr); HK(hipEventRecord(e1,0)); HK(hipEventSynchronize(e1));
            float ms; HK(hipEventElapsedTime(&ms,e0,e1)); ts.push_back(ms);
        }
        std::sort(ts.begin(),ts.end());
        double med=ts[ts.size()/2];
        printf("FORCEBENCH M=%d N=%d K=%d TB=%c idx=%u median_ms=%.4f TF=%.2f\n", M,N,K,tb,want,med,2.0*M*N*K/(med*1e-3)/1e12);
        return 0;
    }
    if(!strcmp(mode,"forcegrade")){
        std::vector<__half> hA((size_t)M*K), hB((size_t)K*N);
        unsigned s=12345u;
        for(size_t i=0;i<hA.size();i++) hA[i]=__float2half(frand(s));
        for(size_t i=0;i<hB.size();i++) hB[i]=__float2half(frand(s));
        HK(hipMemcpy(dA,hA.data(),hA.size()*2,hipMemcpyHostToDevice));
        std::vector<__half> hBs((size_t)K*N);
        if(tb=='T'){ for(int n=0;n<N;n++) for(int k=0;k<K;k++) hBs[(size_t)n + (size_t)k*N] = hB[(size_t)k + (size_t)n*K]; }
        else hBs=hB;
        HK(hipMemcpy(dB,hBs.data(),hBs.size()*2,hipMemcpyHostToDevice));
        if(runAlgo(*fr)!=HIPBLAS_STATUS_SUCCESS){ printf("RUN_ERR\n"); return 5; }
        HK(hipDeviceSynchronize());
        std::vector<__half> hD((size_t)M*N);
        HK(hipMemcpy(hD.data(),dD,hD.size()*2,hipMemcpyDeviceToHost));
        double maxRel=0.0, maxAbs=0.0; long bad=0;
        #pragma omp parallel for reduction(max:maxRel,maxAbs) reduction(+:bad) schedule(static)
        for(int n=0;n<N;n++){
            for(int m=0;m<M;m++){
                double acc=0.0;
                for(int k=0;k<K;k++) acc += (double)__half2float(hA[(size_t)m + (size_t)k*M]) * (double)__half2float(hB[(size_t)k + (size_t)n*K]);
                double got=__half2float(hD[(size_t)m + (size_t)n*M]);
                double d=fabs(got-acc); double rel=d/(fabs(acc)+1e-3);
                if(d>maxAbs)maxAbs=d; if(rel>maxRel)maxRel=rel;
                if(!(got==got)) bad++;
            }
        }
        printf("FORCEGRADE M=%d N=%d K=%d TB=%c idx=%u maxAbs=%.3e maxRel=%.3e nan=%ld\n", M,N,K,tb,want,maxAbs,maxRel,bad);
        return 0;
    }
    printf("BAD_MODE\n"); return 1;
}
