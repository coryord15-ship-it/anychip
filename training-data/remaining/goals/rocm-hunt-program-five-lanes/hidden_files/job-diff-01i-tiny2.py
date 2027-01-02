#!/usr/bin/env python3
"""Lane5 probe1 tiny2: non-square 2x3x5 hipBLASLt, values built in C++, no file IO. Pins layout at non-square dims."""
import os, subprocess
os.nice(10)
WD="~/hunt-diff"
CPP=r"""
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#define CK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIPERR %d\n",(int)e); return 3; } }while(0)
#define BK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("BLASERR %d\n",(int)s); return 4; } }while(0)
int main(){
    CK(hipSetDevice(0));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop,0));
    printf("DEVICE %s arch %s\n", prop.name, prop.gcnArchName);
    int M=2,N=3,K=5;
    float Af[10]={1,2,3,4,5, 6,7,8,9,10};            // row-major MxK
    float Bf[15]={1,0,2, 0,1,0, 3,0,0, 0,0,1, 1,1,0}; // row-major KxN
    // expected A@B row-major 2x3: row0: 1+0+9+0+5=15, 0+2+0+0+5=7, 2+0+0+4+0=6 ; row1: 6+0+24+0+10=40, 0+7+0+0+10=17, 12+0+0+9+0=21
    __half hA[10],hB[15];
    for(int i=0;i<M;i++) for(int k=0;k<K;k++) hA[k*M+i]=__float2half(Af[i*K+k]);
    for(int k=0;k<K;k++) for(int n=0;n<N;n++) hB[n*K+k]=__float2half(Bf[k*N+n]);
    __half *dA,*dB; float* dD;
    CK(hipMalloc(&dA,20)); CK(hipMalloc(&dB,30)); CK(hipMalloc(&dD,24));
    CK(hipMemcpy(dA,hA,20,hipMemcpyHostToDevice)); CK(hipMemcpy(dB,hB,30,hipMemcpyHostToDevice));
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
    printf("MATMUL st=%d\n",(int)st);
    float hD[6]; CK(hipMemcpy(hD,dD,24,hipMemcpyDeviceToHost));
    printf("D buffer:"); for(int i=0;i<6;i++) printf(" %.1f",hD[i]); printf("\n");
    printf("Expected col-major D (15,40, 7,17, 6,21) if Dcol=A@B col-major.\n");
    return 0;
}
"""
open(f"{WD}/tiny2.cpp","w").write(CPP)
r=subprocess.run(["/opt/rocm/bin/hipcc","-O2","--offload-arch=gfx1201","-o",f"{WD}/tiny2",f"{WD}/tiny2.cpp","-L/opt/rocm/lib","-lhipblaslt"],capture_output=True,text=True,timeout=600)
print("BUILD",r.returncode,(r.stdout+r.stderr)[-800:])
if r.returncode==0:
    env=dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"]="1"
    p=subprocess.run([f"{WD}/tiny2"],capture_output=True,text=True,timeout=300,env=env)
    print(p.stdout); print(p.stderr[-500:])
print("TINY2 DONE", flush=True)
