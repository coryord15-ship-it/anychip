#!/usr/bin/env python3
"""Lane5 probe1 mid: file-free 224x2048x2048 hipBLASLt, sampled-entry FP64 CPU reference computed in C++.
Also checks for hipblaslt-bench on the box."""
import os, subprocess
os.nice(10)
WD="~/hunt-diff"
print(subprocess.run(["bash","-c","ls /opt/rocm/bin | grep -i blas; ls /opt/rocm/libexec 2>/dev/null | head"],capture_output=True,text=True).stdout, flush=True)
CPP=r"""
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#define CK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIPERR %d\n",(int)e); return 3; } }while(0)
#define BK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("BLASERR %d\n",(int)s); return 4; } }while(0)
int main(){
    CK(hipSetDevice(0));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop,0));
    printf("DEVICE %s arch %s\n", prop.name, prop.gcnArchName); fflush(stdout);
    int M=224,N=2048,K=2048;
    std::mt19937 rng(42); std::uniform_real_distribution<float> U(-1.f,1.f);
    std::vector<__half> hA((size_t)M*K), hB((size_t)K*N);
    std::vector<float> fA((size_t)M*K), fB((size_t)K*N);
    for(size_t i=0;i<fA.size();i++){ fA[i]=U(rng); hA[i]=__float2half(fA[i]); }
    for(size_t i=0;i<fB.size();i++){ fB[i]=U(rng); hB[i]=__float2half(fB[i]); }
    // buffers are col-major: A(i,k) at k*M+i — fill accordingly: hA currently in index order; treat index as flat col-major and set fA same flat
    __half *dA,*dB; float* dD;
    CK(hipMalloc(&dA,hA.size()*2)); CK(hipMalloc(&dB,hB.size()*2)); CK(hipMalloc(&dD,(size_t)M*N*4));
    CK(hipMemcpy(dA,hA.data(),hA.size()*2,hipMemcpyHostToDevice));
    CK(hipMemcpy(dB,hB.data(),hB.size()*2,hipMemcpyHostToDevice));
    hipblasLtHandle_t lt; BK(hipblasLtCreate(&lt));
    hipblasLtMatrixLayout_t lA,lB,lD;
    BK(hipblasLtMatrixLayoutCreate(&lA,HIP_R_16F,M,K,M));
    BK(hipblasLtMatrixLayoutCreate(&lB,HIP_R_16F,K,N,K));
    BK(hipblasLtMatrixLayoutCreate(&lD,HIP_R_32F,M,N,M));
    hipblasLtMatmulDesc_t desc; BK(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));
    hipblasOperation_t opN=HIPBLAS_OP_N;
    BK(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&opN,sizeof(opN)));
    BK(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSB,&opN,sizeof(opN)));
    float alpha=1,beta=0;
    auto st=hipblasLtMatmul(lt,desc,&alpha,dA,lA,dB,lB,&beta,dD,lD,dD,lD,nullptr,nullptr,0,0);
    printf("MATMUL st=%d\n",(int)st); fflush(stdout);
    std::vector<float> hD((size_t)M*N);
    CK(hipMemcpy(hD.data(),dD,(size_t)M*N*4,hipMemcpyDeviceToHost));
    // reference for sampled entries: A(i,k)=fA[k*M+i], B(k,n)=fB[n*K+k], D(i,n) at n*M+i
    int bad=0;
    std::mt19937 pick(7);
    for(int t=0;t<32;t++){
        int i=pick()%M, n=pick()%N;
        double ref=0; for(int k=0;k<K;k++) ref += (double)__half2float(hA[(size_t)k*M+i]) * (double)__half2float(hB[(size_t)n*K+k]);
        double got=hD[(size_t)n*M+i];
        double err=fabs(got-ref);
        if(err>0.5) bad++;
        if(t<8) printf("entry i=%d n=%d got %.3f ref %.3f err %.3g\n", i,n,got,ref,err);
    }
    printf("SAMPLED BAD %d/32\n", bad); fflush(stdout);
    return 0;
}
"""
open(f"{WD}/mid.cpp","w").write(CPP)
r=subprocess.run(["/opt/rocm/bin/hipcc","-O2","--offload-arch=gfx1201","-o",f"{WD}/mid",f"{WD}/mid.cpp","-L/opt/rocm/lib","-lhipblaslt"],capture_output=True,text=True,timeout=600)
print("BUILD",r.returncode,(r.stdout+r.stderr)[-800:], flush=True)
if r.returncode==0:
    env=dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"]="1"
    p=subprocess.run([f"{WD}/mid"],capture_output=True,text=True,timeout=600,env=env)
    print(p.stdout); print(p.stderr[-500:])
print("MID DONE", flush=True)
