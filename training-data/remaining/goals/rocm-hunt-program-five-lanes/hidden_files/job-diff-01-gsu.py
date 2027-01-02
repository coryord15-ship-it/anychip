#!/usr/bin/env python3
"""Lane5 Probe 1: Zinc GSU MultipleBuffer corruption attempt on gfx1201 (RX 9070 XT).

HEADLINE: TENSILE_AUTO_GSU_ALGO is DELIBERATELY ABSENT in the target process —
lifting Cory's standing guard inside this one graded probe is the measurement.
A second, guarded process (guard ON) runs the main shape as control.
Method (mirrors Zinc's standalone repro): F16->F32 hipBLASLt GEMM at short-prompt
shapes; a DIFFERENT-shape GEMM runs between target calls; every target result is
graded against a float64 CPU reference (numpy). Garbage tiles (1e8/NaN class)
are flagged at a loose tolerance — legit F16->F32 GEMM error is ~1e-3 relative.
Device name-asserted (ordinal 0, must contain '9070'). GPU work in subprocesses
with timeouts (hang discipline).
"""
import os, subprocess, sys, textwrap, time
os.nice(10)
WD = "~/hunt-diff"
os.makedirs(WD, exist_ok=True)
print("[hb] probe1 start", flush=True)

CPP = r"""
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIPERR %d %s\n",(int)e,hipGetErrorString(e)); return 3; } }while(0)
#define BK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("BLASERR %d\n",(int)s); return 4; } }while(0)

int main(int argc, char** argv){
    // args: M N K  reps  outprefix  seedshape(0/1 disturber on)
    int M=atoi(argv[1]), N=atoi(argv[2]), K=atoi(argv[3]), reps=atoi(argv[4]);
    const char* outp=argv[5]; int disturb=atoi(argv[6]);
    CK(hipSetDevice(0));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop,0));
    printf("DEVICE %s arch %s\n", prop.name, prop.gcnArchName); fflush(stdout);
    if(!strstr(prop.name,"9070")){ printf("NAMEASSERT FAIL\n"); return 2; }
    hipblasLtHandle_t lt; BK(hipblasLtCreate(&lt));
    auto run_gemm = [&](int m,int n,int k, const __half* A, const __half* B, float* D, hipStream_t st)->int{
        hipblasLtMatrixLayout_t lA,lB,lD;
        BK(hipblasLtMatrixLayoutCreate(&lA,HIP_R_16F,k,m,k)); // A is K x M col-major (= M x K row-major logical)
        BK(hipblasLtMatrixLayoutCreate(&lB,HIP_R_16F,n,k,n)); // B is N x K col-major
        BK(hipblasLtMatrixLayoutCreate(&lD,HIP_R_32F,n,m,n)); // D is N x M col-major
        hipblasLtMatmulDesc_t desc; BK(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));
        hipblasOperation_t t=T(HIPBLAS_OP_T); // placeholder never used
        return 0;
    };
    (void)run_gemm;
    // Direct implementation, NN in col-major terms: Dcol(N x M) = Bcol(N x K) * Acol(K x M)
    // Logical row-major problem: Drow(M x N) = Arow(M x K) * Brow(K x N); col-major D = Brow^T * Arow^T handled by layouts below.
    hipblasLtMatrixLayout_t lA,lB,lD;
    BK(hipblasLtMatrixLayoutCreate(&lA,HIP_R_16F,M,K,M)); // col-major MxK buffer = row-major KxM; we instead build true col-major inputs on host
    BK(hipblasLtMatrixLayoutCreate(&lB,HIP_R_16F,K,N,K));
    BK(hipblasLtMatrixLayoutCreate(&lD,HIP_R_32F,M,N,M));
    hipblasLtMatmulDesc_t desc; BK(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));
    hipblasOperation_t opN=HIPBLAS_OP_N;
    BK(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&opN,sizeof(opN)));
    BK(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSB,&opN,sizeof(opN)));
    // host inputs (col-major): A is MxK col-major, B is KxN col-major; files hold exactly that
    std::vector<__half> hA((size_t)M*K), hB((size_t)K*N);
    FILE* f=fopen((std::string(outp)+"_A.bin").c_str(),"rb"); if(!f){printf("no A file\n");return 5;} fread(hA.data(),2,hA.size(),f); fclose(f);
    f=fopen((std::string(outp)+"_B.bin").c_str(),"rb"); if(!f){printf("no B file\n");return 5;} fread(hB.data(),2,hB.size(),f); fclose(f);
    __half *dA,*dB; float* dD;
    CK(hipMalloc(&dA,hA.size()*2)); CK(hipMalloc(&dB,hB.size()*2)); CK(hipMalloc(&dD,(size_t)M*N*4));
    CK(hipMemcpy(dA,hA.data(),hA.size()*2,hipMemcpyHostToDevice));
    CK(hipMemcpy(dB,hB.data(),hB.size()*2,hipMemcpyHostToDevice));
    // disturber buffers: different shape (M2=M, N2=1024, K2=512)
    int M2=M,N2=1024,K2=512; __half *eA,*eB; float* eD;
    CK(hipMalloc(&eA,(size_t)M2*K2*2)); CK(hipMalloc(&eB,(size_t)K2*N2*2)); CK(hipMalloc(&eD,(size_t)M2*N2*4));
    CK(hipMemcpy(eA,dA,(size_t)M2*K2*2,hipMemcpyDeviceToDevice)); CK(hipMemcpy(eB,dB,(size_t)K2*N2*2,hipMemcpyDeviceToDevice));
    hipblasLtMatrixLayout_t eLA,eLB,eLD; hipblasLtMatmulDesc_t edesc;
    BK(hipblasLtMatrixLayoutCreate(&eLA,HIP_R_16F,M2,K2,M2));
    BK(hipblasLtMatrixLayoutCreate(&eLB,HIP_R_16F,K2,N2,K2));
    BK(hipblasLtMatrixLayoutCreate(&eLD,HIP_R_32F,M2,N2,M2));
    BK(hipblasLtMatmulDescCreate(&edesc,HIPBLAS_COMPUTE_32F,HIP_R_32F));
    BK(hipblasLtMatmulDescSetAttribute(edesc,HIPBLASLT_MATMUL_DESC_TRANSA,&opN,sizeof(opN)));
    BK(hipblasLtMatmulDescSetAttribute(edesc,HIPBLASLT_MATMUL_DESC_TRANSB,&opN,sizeof(opN)));
    float alpha=1.0f, beta=0.0f;
    void* ws=nullptr; size_t wsbytes=(size_t)512*1024*1024; CK(hipMalloc(&ws,wsbytes));
    std::vector<float> hD((size_t)M*N);
    FILE* out=fopen((std::string(outp)+"_D.bin").c_str(),"wb");
    for(int r=0;r<reps;r++){
        if(disturb){
            BK(hipblasLtMatmul(lt,edesc,&alpha,eA,eLA,eB,eLB,&beta,eD,eLD,eD,eLD,nullptr,ws,wsbytes,0));
        }
        auto st=hipblasLtMatmul(lt,desc,&alpha,dA,lA,dB,lB,&beta,dD,lD,dD,lD,nullptr,ws,wsbytes,0);
        if(st!=HIPBLAS_STATUS_SUCCESS){ printf("MATMUL ERR %d at rep %d\n",(int)st,r); return 6; }
        CK(hipMemcpy(hD.data(),dD,(size_t)M*N*4,hipMemcpyDeviceToHost));
        fwrite(hD.data(),4,hD.size(),out); fflush(out);
        if(r%100==99) printf("rep %d done\n", r+1), fflush(stdout);
    }
    fclose(out);
    printf("CALLER DONE reps=%d\n", reps); fflush(stdout);
    return 0;
}
"""
# remove the placeholder lambda mess: it references T() which does not exist; strip it
CPP = CPP.replace("""    auto run_gemm = [&](int m,int n,int k, const __half* A, const __half* B, float* D, hipStream_t st)->int{
        hipblasLtMatrixLayout_t lA,lB,lD;
        BK(hipblasLtMatrixLayoutCreate(&lA,HIP_R_16F,k,m,k)); // A is K x M col-major (= M x K row-major logical)
        BK(hipblasLtMatrixLayoutCreate(&lB,HIP_R_16F,n,k,n)); // B is N x K col-major
        BK(hipblasLtMatrixLayoutCreate(&lD,HIP_R_32F,n,m,n)); // D is N x M col-major
        hipblasLtMatmulDesc_t desc; BK(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));
        hipblasOperation_t t=T(HIPBLAS_OP_T); // placeholder never used
        return 0;
    };
    (void)run_gemm;
""", "")
open(f"{WD}/gsu.cpp","w").write(CPP)
r = subprocess.run(["/opt/rocm/bin/hipcc","-O2","--offload-arch=gfx1201","-o",f"{WD}/gsu",f"{WD}/gsu.cpp","-L/opt/rocm/lib","-lhipblaslt"], capture_output=True, text=True, timeout=600)
print("BUILD rc", r.returncode); print((r.stdout+r.stderr)[:3000], flush=True); print((r.stdout+r.stderr)[-2000:], flush=True)
if r.returncode!=0: print("PROBE1 BUILD FAILED"); sys.exit(0)

# numpy lives in the system python3, not the agent python (Lane 2 lesson)
HELPER = r"""
import numpy as np, sys
mode=sys.argv[1]
if mode=="gen":
    pref,M,N,K = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    rng = np.random.default_rng(20261214+int(pref.rsplit("s",1)[1]))
    A = rng.uniform(-1,1,size=(M,K)).astype(np.float16)
    B = rng.uniform(-1,1,size=(K,N)).astype(np.float16)
    # tofile() always writes C order (diag4 proved it) — write transposed-contiguous to get true F-order bytes
    np.ascontiguousarray(A.T).tofile(pref+"_A.bin")
    np.ascontiguousarray(B.T).tofile(pref+"_B.bin")
    ref = (A.astype(np.float64) @ B.astype(np.float64))
    ref.astype(np.float64).tofile(pref+"_ref.bin")
    print("GEN OK", pref)
else:
    pref,M,N,reps = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    Draw = np.fromfile(pref+"_D.bin", dtype=np.float32).reshape((reps, N, M))
    D = Draw.transpose(0,2,1).reshape((reps, M*N))  # D buffer is col-major MxN: flat index n*M+i
    refF = np.fromfile(pref+"_ref.bin", dtype=np.float64).reshape(-1)  # ref saved C order MxN
    bad=0; worst=0.0
    scale = np.max(np.abs(refF))+1e-9
    for i in range(reps):
        d = D[i].astype(np.float64)
        if not np.all(np.isfinite(d)): err=1e9
        else: err = np.max(np.abs(d-refF))/scale
        worst=max(worst,err)
        if err>1e-2: bad+=1
    print(f"GRADE bad {bad}/{reps} worst_rel {worst:.3g}")
"""
open(f"{WD}/gen_grade.py","w").write(HELPER)
def syspy(args, timeout=900):
    return subprocess.run(["/usr/bin/python3", f"{WD}/gen_grade.py"]+args, capture_output=True, text=True, timeout=timeout)
shapes = [(224,2048,2048,400),(224,512,2048,400),(240,1024,4096,400)]
summary=[]
for si,(M,N,K,reps) in enumerate(shapes):
    pref = f"{WD}/s{si}"
    g = syspy(["gen", pref, str(M), str(N), str(K)])
    print(g.stdout, g.stderr[-500:], flush=True)
    for guard in ([0,1] if si==0 else [0]):
        env = dict(os.environ); env.pop("TENSILE_AUTO_GSU_ALGO", None)
        if guard: env["TENSILE_AUTO_GSU_ALGO"]="1"
        t0=time.time()
        try:
            p = subprocess.run([f"{WD}/gsu",str(M),str(N),str(K),str(reps),pref,"1"], capture_output=True, text=True, timeout=1200, env=env, cwd=WD)
            out = p.stdout+p.stderr
        except subprocess.TimeoutExpired:
            summary.append((si,guard,"HANG")); print(f"shape{si} guard{guard} HANG", flush=True); continue
        print(f"--- shape{si} M{M} N{N} K{K} guard={guard} rc={p.returncode} {time.time()-t0:.0f}s")
        print(out[-1200:], flush=True)
        if p.returncode!=0: summary.append((si,guard,f"RC{p.returncode}")); continue
        gr = syspy(["grade", pref, str(M), str(N), str(reps)])
        print(gr.stdout, gr.stderr[-500:], flush=True)
        summary.append((si,guard,gr.stdout.strip()))
    print("[hb] shape done", flush=True)
print("PROBE1 SUMMARY:", summary, flush=True)
print("PROBE1 DONE", flush=True)
