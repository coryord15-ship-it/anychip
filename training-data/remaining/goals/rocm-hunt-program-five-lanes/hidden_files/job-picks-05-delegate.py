#!/usr/bin/env python3
"""Lane 3: caller v2 with solution_index forcing + get_solutions enumeration +
dtype modes; rocprof CSV traces map which library serves each shape class."""
import csv, glob, json, os, subprocess, time
os.nice(10)
HOME = "~"; WORK = f"{HOME}/hunt-picks"
PH = f"{HOME}/joe-link/hunt-picks-phases.json"
def out(s=""): print(s, flush=True)
def flip(idx, state, note=None):
    try:
        d = json.load(open(PH)); d["items"][idx]["state"] = state
        if note is not None: d["items"][idx]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: out(f"flip fail: {e!r}")
def run(cmd, timeout=600, env=None):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, cwd=WORK)
    return p.returncode, (p.stdout or "") + (p.stderr or "")

CPP = r'''
#include <rocblas/rocblas.h>
#include <rocblas/internal/rocblas-beta.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#define CK(x) do{ auto s=(x); if(s!=rocblas_status_success){printf("ROCBLAS ERR %d at %s\n",(int)s,#x); return 2;} }while(0)
#define HK(x) do{ auto e=(x); if(e!=hipSuccess){printf("HIP ERR %s\n",hipGetErrorString(e)); return 3;} }while(0)
int main(int argc, char** argv){
  // m n k ta tb iters reps grade solidx mode(ex|ex16|s|d|enum)
  int m=atoi(argv[1]), n=atoi(argv[2]), k=atoi(argv[3]);
  char ta=argv[4][0], tb=argv[5][0];
  int iters=atoi(argv[6]), reps=atoi(argv[7]); int grade=atoi(argv[8]);
  int solidx=atoi(argv[9]); const char* mode=argv[10];
  hipDeviceProp_t prop; HK(hipGetDeviceProperties(&prop,0));
  printf("DEVICE %s arch %s\n", prop.name, prop.gcnArchName);
  if(!strstr(prop.name,"9070 XT")){ printf("NAME ASSERT FAIL\n"); return 4; }
  rocblas_handle h; CK(rocblas_create_handle(&h));
  rocblas_operation opa = (ta=='T'||ta=='t')?rocblas_operation_transpose:rocblas_operation_none;
  rocblas_operation opb = (tb=='T'||tb=='t')?rocblas_operation_transpose:rocblas_operation_none;
  int lda = (opa==rocblas_operation_none)?m:k;
  int ldb = (opb==rocblas_operation_none)?k:n;
  int ldc = m;
  size_t na=(size_t)lda*(opa==rocblas_operation_none?k:m), nb=(size_t)ldb*(opb==rocblas_operation_none?n:k), nc=(size_t)m*n;
  void *A,*B,*C; int esz = (!strcmp(mode,"d"))?8:(!strcmp(mode,"s")?4:2);
  HK(hipMalloc(&A,na*esz)); HK(hipMalloc(&B,nb*esz)); HK(hipMalloc(&C,nc*4>nc*esz?nc*4:nc*esz));
  std::vector<float> fA(na), fB(nb); srand(12345);
  for(auto &x:fA) x=(rand()/(float)RAND_MAX-0.5f)*0.2f;
  for(auto &x:fB) x=(rand()/(float)RAND_MAX-0.5f)*0.2f;
  if(esz==2){ std::vector<__half> hA(na),hB(nb); for(size_t i=0;i<na;i++)hA[i]=(__half)fA[i]; for(size_t i=0;i<nb;i++)hB[i]=(__half)fB[i];
    HK(hipMemcpy(A,hA.data(),na*2,hipMemcpyHostToDevice)); HK(hipMemcpy(B,hB.data(),nb*2,hipMemcpyHostToDevice)); }
  else if(esz==4){ HK(hipMemcpy(A,fA.data(),na*4,hipMemcpyHostToDevice)); HK(hipMemcpy(B,fB.data(),nb*4,hipMemcpyHostToDevice)); }
  else { std::vector<double> dA(na),dB(nb); for(size_t i=0;i<na;i++)dA[i]=fA[i]; for(size_t i=0;i<nb;i++)dB[i]=fB[i];
    HK(hipMemcpy(A,dA.data(),na*8,hipMemcpyHostToDevice)); HK(hipMemcpy(B,dB.data(),nb*8,hipMemcpyHostToDevice)); }
  float alpha=1.0f, beta=0.0f; double dalpha=1.0, dbeta=0.0;
  rocblas_datatype ct = (!strcmp(mode,"ex16"))?rocblas_datatype_f16_r:rocblas_datatype_f32_r;
  rocblas_datatype ot = (!strcmp(mode,"ex16"))?rocblas_datatype_f16_r:rocblas_datatype_f32_r;
  auto gemm = [&]() -> rocblas_status {
    if(!strcmp(mode,"s")) return rocblas_sgemm(h,opa,opb,m,n,k,&alpha,(const float*)A,lda,(const float*)B,ldb,&beta,(float*)C,ldc);
    if(!strcmp(mode,"d")) return rocblas_dgemm(h,opa,opb,m,n,k,&dalpha,(const double*)A,lda,(const double*)B,ldb,&dbeta,(double*)C,ldc);
    return rocblas_gemm_ex(h,opa,opb,m,n,k,&alpha,A,rocblas_datatype_f16_r,lda,B,rocblas_datatype_f16_r,ldb,&beta,C,ot,ldc,C,ot,ldc,ct,rocblas_gemm_algo_standard,solidx,0);
  };
  if(!strcmp(mode,"enum")){
    rocblas_int cnt=0;
    CK(rocblas_gemm_ex_get_solutions(h,opa,opb,m,n,k,&alpha,A,rocblas_datatype_f16_r,lda,B,rocblas_datatype_f16_r,ldb,&beta,C,rocblas_datatype_f32_r,ldc,C,rocblas_datatype_f32_r,ldc,rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,nullptr,&cnt));
    std::vector<rocblas_int> lst(cnt);
    rocblas_int sz=cnt;
    CK(rocblas_gemm_ex_get_solutions(h,opa,opb,m,n,k,&alpha,A,rocblas_datatype_f16_r,lda,B,rocblas_datatype_f16_r,ldb,&beta,C,rocblas_datatype_f32_r,ldc,C,rocblas_datatype_f32_r,ldc,rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,lst.data(),&sz));
    printf("ENUM count=%d indices:", (int)sz);
    for(int i=0;i<sz;i++) printf(" %d", (int)lst[i]);
    printf("\n"); return 0;
  }
  CK(gemm()); HK(hipDeviceSynchronize());
  std::vector<double> times; hipEvent_t e0,e1; HK(hipEventCreate(&e0)); HK(hipEventCreate(&e1));
  for(int r=0;r<reps;r++){ HK(hipEventRecord(e0)); for(int i=0;i<iters;i++) CK(gemm()); HK(hipEventRecord(e1)); HK(hipEventSynchronize(e1)); float ms; HK(hipEventElapsedTime(&ms,e0,e1)); times.push_back(ms/iters); }
  std::sort(times.begin(),times.end()); double med=times[times.size()/2];
  printf("RESULT m=%d n=%d k=%d %c%c mode=%s sol=%d median_ms=%.4f TF=%.2f\n",m,n,k,ta,tb,mode,solidx,med,2.0*m*n*k/(med*1e-3)/1e12);
  if(grade){
    double *Ad,*Bd,*Cd; HK(hipMalloc(&Ad,na*8)); HK(hipMalloc(&Bd,nb*8)); HK(hipMalloc(&Cd,nc*8));
    std::vector<double> hAd(na),hBd(nb); for(size_t i=0;i<na;i++)hAd[i]=fA[i]; for(size_t i=0;i<nb;i++)hBd[i]=fB[i];
    HK(hipMemcpy(Ad,hAd.data(),na*8,hipMemcpyHostToDevice)); HK(hipMemcpy(Bd,hBd.data(),nb*8,hipMemcpyHostToDevice));
    CK(rocblas_dgemm(h,opa,opb,m,n,k,&dalpha,Ad,lda,Bd,ldb,&dbeta,Cd,ldc)); HK(hipDeviceSynchronize());
    std::vector<double> hCd(nc); HK(hipMemcpy(hCd.data(),Cd,nc*8,hipMemcpyDeviceToHost));
    double num=0,den=0;
    if(esz==2 && ct==rocblas_datatype_f32_r){ std::vector<float> hC(nc); HK(hipMemcpy(hC.data(),C,nc*4,hipMemcpyDeviceToHost)); for(size_t i=0;i<nc;i++){double d=hC[i]-hCd[i]; num+=d*d; den+=hCd[i]*hCd[i];} }
    else if(esz==2){ std::vector<__half> hC(nc); HK(hipMemcpy(hC.data(),C,nc*2,hipMemcpyDeviceToHost)); for(size_t i=0;i<nc;i++){double d=(float)hC[i]-hCd[i]; num+=d*d; den+=hCd[i]*hCd[i];} }
    else if(esz==4){ std::vector<float> hC(nc); HK(hipMemcpy(hC.data(),C,nc*4,hipMemcpyDeviceToHost)); for(size_t i=0;i<nc;i++){double d=hC[i]-hCd[i]; num+=d*d; den+=hCd[i]*hCd[i];} }
    else { for(size_t i=0;i<nc;i++){double d=0; den+=hCd[i]*hCd[i]; num+=d;} }
    printf("GRADE rel_err=%.6e\n", sqrt(num/std::max(den,1e-30)));
  }
  return 0;
}
'''
open(f"{WORK}/roc_gemm2.cpp","w").write(CPP)
rc, o = run("/opt/rocm/bin/hipcc -O2 -o roc_gemm2 roc_gemm2.cpp -lrocblas -lamdhip64 2>&1 | tail -3; ls -la roc_gemm2")
out("COMPILE:\n"+o[-500:])
rc, o = run("TENSILE_AUTO_GSU_ALGO=1 ./roc_gemm2 256 256 256 N N 5 3 1 0 ex")
out("SMOKE:\n"+o)
if "GRADE" not in o: out("SMOKE FAIL"); raise SystemExit(5)
out("ENUM 2048 NN ex:")
rc, o = run("TENSILE_AUTO_GSU_ALGO=1 ./roc_gemm2 2048 2048 2048 N N 1 1 0 0 enum"); out(o)
def kernels(tag, args):
    run(f"rm -rf tr-{tag}")
    run(f"TENSILE_AUTO_GSU_ALGO=1 rocprofv3 --kernel-trace --output-format csv --output-directory tr-{tag} --output-file kt -- ./roc_gemm2 {args} 2>&1 | tail -1", timeout=900)
    names = {}
    for f in glob.glob(f"{WORK}/tr-{tag}/*kernel_trace*.csv"):
        for row in csv.DictReader(open(f, errors="replace")):
            nm = row.get("Kernel_Name","")
            if nm and "fillBuffer" not in nm: names[nm] = names.get(nm,0)+1
    out(f"KERNELS {tag} ({args}):")
    for nm, c in names.items(): out(f"  x{c} {nm[:180]}")
    return names
kernels("tn4096", "4096 512 4096 T N 3 1 0 0 ex")
kernels("dec16", "4096 16 4096 N N 3 1 0 0 ex")
kernels("ffn", "11008 512 4096 N N 3 1 0 0 ex")
kernels("sgemm", "2048 2048 2048 N N 3 1 0 0 s")
kernels("ex16", "2048 2048 2048 N N 3 1 0 0 ex16")
out("DELEGATE JOB DONE")
