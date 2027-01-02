#!/usr/bin/env python3
"""Lane5 Probe 2: (a) StaggerU large-lda fp32 NN on gfx1201; (b) sudot4 documented signature on gfx1201.
(a) hipBLASLt 1.5.0 changelog: 'Fixed hipblasLtMatmul returning HSA_STATUS_ERROR_MEMORY_FAULT or silently
incorrect results for fp32 NN GEMMs with large leading dimensions on gfx1201, caused by the StaggerU
global-read increment overflowing a signed 32-bit register.' We sweep lda up to 2^25 with K=16 and K=64
(element offsets past 2^31), grade every output entry against a double-precision host reference.
Each lda case is its own subprocess (a memory fault = reproduced fault variant, job continues).
TENSILE_AUTO_GSU_ALGO=1 is SET for this probe (not a GSU test).
(b) sudot4: compile the exact handbook signature __builtin_amdgcn_sudot4(bool,int,bool,int,int,bool)
for gfx1201 and grade all four sign combinations against host int math. Canary first (previous jobs
had no hang; canary included per discipline after the probe-1 series anyway).
"""
import os, subprocess
os.nice(10)
WD="~/hunt-diff"
os.makedirs(WD, exist_ok=True)
print("[hb] probe2 start", flush=True)

STAG = r"""
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#define CK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIPERR %d %s\n",(int)e,hipGetErrorString(e)); return 3; } }while(0)
#define BK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("BLASERR %d\n",(int)s); return 4; } }while(0)
int main(int argc,char**argv){
    long lda=atol(argv[1]); int K=atoi(argv[2]);
    int M=64,N=64;
    CK(hipSetDevice(0));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop,0));
    printf("DEVICE %s arch %s lda=%ld K=%d\n", prop.name, prop.gcnArchName, lda, K); fflush(stdout);
    if(!strstr(prop.name,"9070")){ printf("NAMEASSERT FAIL\n"); return 2; }
    float* dA; CK(hipMalloc(&dA,(size_t)lda*K*sizeof(float)));
    CK(hipMemset(dA,0,(size_t)lda*K*sizeof(float)));
    std::vector<float> colA(M), hB((size_t)K*N);
    for(int k=0;k<K;k++){ for(int i=0;i<M;i++) colA[i]=((i*7+k*13)%17-8)*0.25f; CK(hipMemcpy(dA+(size_t)k*lda,colA.data(),M*sizeof(float),hipMemcpyHostToDevice)); }
    for(size_t i=0;i<hB.size();i++) hB[i]=((int)(i*5)%13-6)*0.125f;
    float *dB,*dD; CK(hipMalloc(&dB,hB.size()*sizeof(float))); CK(hipMalloc(&dD,(size_t)M*N*sizeof(float)));
    CK(hipMemcpy(dB,hB.data(),hB.size()*sizeof(float),hipMemcpyHostToDevice));
    hipblasLtHandle_t lt; BK(hipblasLtCreate(&lt));
    hipblasLtMatrixLayout_t lA,lB,lD;
    BK(hipblasLtMatrixLayoutCreate(&lA,HIP_R_32F,M,K,lda));
    BK(hipblasLtMatrixLayoutCreate(&lB,HIP_R_32F,K,N,K));
    BK(hipblasLtMatrixLayoutCreate(&lD,HIP_R_32F,M,N,M));
    hipblasLtMatmulDesc_t desc; BK(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));
    hipblasOperation_t opN=HIPBLAS_OP_N;
    BK(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&opN,sizeof(opN)));
    BK(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSB,&opN,sizeof(opN)));
    float alpha=1,beta=0;
    auto st=hipblasLtMatmul(lt,desc,&alpha,dA,lA,dB,lB,&beta,dD,lD,dD,lD,nullptr,nullptr,0,0);
    printf("MATMUL st=%d\n",(int)st); fflush(stdout);
    CK(hipDeviceSynchronize());
    std::vector<float> hD((size_t)M*N); CK(hipMemcpy(hD.data(),dD,(size_t)M*N*sizeof(float),hipMemcpyDeviceToHost));
    int bad=0; double worst=0;
    for(int n=0;n<N;n++) for(int i=0;i<M;i++){
        double ref=0; for(int k=0;k<K;k++) ref += (double)((i*7+k*13)%17-8)*0.25 * (double)((int)((size_t)n*K+k)*5%13-6)*0.125;
        double got=hD[(size_t)n*M+i]; double err=fabs(got-ref); if(err>worst)worst=err;
        if(err>1e-3) bad++;
    }
    printf("STAG lda=%ld K=%d BAD %d/%d worst_abs %.3g\n", lda, K, bad, M*N, worst); fflush(stdout);
    return 0;
}
"""
open(f"{WD}/stag.cpp","w").write(STAG)
r=subprocess.run(["/opt/rocm/bin/hipcc","-O2","--offload-arch=gfx1201","-o",f"{WD}/stag",f"{WD}/stag.cpp","-L/opt/rocm/lib","-lhipblaslt"],capture_output=True,text=True,timeout=600)
print("STAG BUILD",r.returncode,(r.stdout+r.stderr)[-600:], flush=True)
env=dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"]="1"
if r.returncode==0:
    for lda,K in [(64,16),(1<<20,16),(1<<24,16),(1<<25,16),(1<<25,64)]:
        try:
            p=subprocess.run([f"{WD}/stag",str(lda),str(K)],capture_output=True,text=True,timeout=600,env=env)
            print(f"--- lda={lda} K={K} rc={p.returncode}"); print(p.stdout[-700:]); print(p.stderr[-300:], flush=True)
        except subprocess.TimeoutExpired:
            print(f"--- lda={lda} K={K} HANG (timeout)", flush=True)

SUDOT = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k_sudot(int* out, int a, int b, int c){
    int i=threadIdx.x;
    if(i==0) out[0]=__builtin_amdgcn_sudot4(true,  a, true,  b, c, false);
    if(i==1) out[1]=__builtin_amdgcn_sudot4(false, a, false, b, c, false);
    if(i==2) out[2]=__builtin_amdgcn_sudot4(true,  a, false, b, c, false);
    if(i==3) out[3]=__builtin_amdgcn_sudot4(false, a, true,  b, c, false);
}
int main(){
    hipSetDevice(0);
    hipDeviceProp_t prop; hipGetDeviceProperties(&prop,0);
    printf("DEVICE %s arch %s\n", prop.name, prop.gcnArchName); fflush(stdout);
    int a=0x7F80'02FF; // bytes (LSB first): FF,02,80,7F
    int b=0x08070605; // bytes: 05,06,07,08
    int c=100;
    int* d; hipMalloc(&d,16);
    k_sudot<<<1,4>>>(d,a,b,c);
    auto e=hipDeviceSynchronize(); printf("SYNC %d %s\n",(int)e,hipGetErrorString(e));
    int h[4]; hipMemcpy(h,d,16,hipMemcpyDeviceToHost);
    auto lane=[&](int x,int idx,bool sgn)->int{ int v=(x>>(8*idx))&0xFF; return sgn&&v>=128? v-256 : v; };
    const bool S[4][2]={{1,1},{0,0},{1,0},{0,1}};
    for(int t=0;t<4;t++){ int ref=c; for(int j=0;j<4;j++) ref+=lane(a,j,S[t][0])*lane(b,j,S[t][1]);
        printf("combo s%d%d got %d want %d %s\n", (int)S[t][0],(int)S[t][1], h[t], ref, h[t]==ref?"OK":"MISMATCH"); }
    return 0;
}
"""
open(f"{WD}/sudot.cpp","w").write(SUDOT.replace("'",""))
r=subprocess.run(["/opt/rocm/bin/hipcc","-O2","--offload-arch=gfx1201","-o",f"{WD}/sudot",f"{WD}/sudot.cpp"],capture_output=True,text=True,timeout=600)
print("SUDOT BUILD",r.returncode, flush=True)
print((r.stdout+r.stderr)[:2500], flush=True)
if r.returncode==0:
    p=subprocess.run([f"{WD}/sudot"],capture_output=True,text=True,timeout=300,env=env)
    print(p.stdout); print(p.stderr[-400:], flush=True)
print("PROBE2 DONE", flush=True)
