#!/usr/bin/env python3
"""Lane5 probe1 tiny diag: 4x4x4 hipBLASLt with identity/distinct values to pin the layout convention."""
import os, subprocess
os.nice(10)
WD="~/hunt-diff"
CPP=r"""
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstring>
#define CK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIPERR %d\n",(int)e); return 3; } }while(0)
#define BK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("BLASERR %d\n",(int)s); return 4; } }while(0)
int main(){
    CK(hipSetDevice(0));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop,0));
    printf("DEVICE %s arch %s\n", prop.name, prop.gcnArchName);
    int M=4,N=4,K=4;
    // logical row-major A (MxK): rows [1 2 3 4; 0 1 0 0; 0 0 1 0; 0 0 0 1], B (KxN) = identity-ish diag 10,20,30,40 with B[0][1]=5
    float Af[16]={1,2,3,4, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    float Bf[16]={10,5,0,0, 0,20,0,0, 0,0,30,0, 0,0,0,40};
    __half hA[16],hB[16];
    // col-major buffers: buf[i + k*M] = logical(i,k)
    for(int i=0;i<M;i++) for(int k=0;k<K;k++) hA[k*M+i]=__float2half(Af[i*K+k]);
    for(int k=0;k<K;k++) for(int n=0;n<N;n++) hB[n*K+k]=__float2half(Bf[k*N+n]);
    __half *dA,*dB; float* dD;
    CK(hipMalloc(&dA,32)); CK(hipMalloc(&dB,32)); CK(hipMalloc(&dD,64));
    CK(hipMemcpy(dA,hA,32,hipMemcpyHostToDevice)); CK(hipMemcpy(dB,hB,32,hipMemcpyHostToDevice));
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
    float hD[16]; CK(hipMemcpy(hD,dD,64,hipMemcpyDeviceToHost));
    printf("D buffer (col-major order):"); for(int i=0;i<16;i++) printf(" %.1f",hD[i]); printf("\n");
    printf("Expected logical row-major A@B: row0: 10 45 90 160 ; row1: 0 20 0 0 ; row2: 0 0 30 0 ; row3: 0 0 0 40\n");
    return 0;
}
"""
open(f"{WD}/tiny.cpp","w").write(CPP)
r=subprocess.run(["/opt/rocm/bin/hipcc","-O2","--offload-arch=gfx1201","-o",f"{WD}/tiny",f"{WD}/tiny.cpp","-L/opt/rocm/lib","-lhipblaslt"],capture_output=True,text=True,timeout=600)
print("BUILD",r.returncode,(r.stdout+r.stderr)[-800:])
if r.returncode==0:
    import os as _os
    env=dict(_os.environ); env["TENSILE_AUTO_GSU_ALGO"]="1"
    p=subprocess.run([f"{WD}/tiny"],capture_output=True,text=True,timeout=300,env=env)
    print(p.stdout); print(p.stderr[-500:])
print("TINY DONE", flush=True)
