#!/usr/bin/env python3
"""Lane 3 steps 1-2: dump full fallback matching tables; build roc_gemm caller
(rocBLAS gemm_ex, FP16 in / F32 compute, FP64 dgemm anchor grade, hipEvent
timing, device name-assert); trace default picks via ROCBLAS_LAYER profile."""
import json, os, subprocess, sys, time
os.nice(10)
try:
    import msgpack
except ImportError:
    os.execv("/usr/bin/python3", ["/usr/bin/python3"] + sys.argv)
HOME = "~"; WORK = f"{HOME}/hunt-picks"; os.makedirs(WORK, exist_ok=True)
PH = f"{HOME}/joe-link/hunt-picks-phases.json"
L = "/opt/rocm/lib/rocblas/library"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(idx, state, note=None):
    try:
        d = json.load(open(PH)); d["items"][idx]["state"] = state
        if note is not None: d["items"][idx]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: out(f"flip fail: {e!r}")
def run(cmd, timeout=600, env=None):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
    return p.returncode, (p.stdout or "") + (p.stderr or "")

flip(0, "done", "Recon DONE: ROCm 7.2.4, librocblas.so.5.2.70204. gfx1201 ships NO tuned Tensile libraries - the 17,653 B TensileLibrary_lazy_gfx1201.dat references ONLY *_fallback libraries (55 fallback_gfx1201.hsaco code files; zero *_gfx1201.dat/.co tuned files; gfx942 has 297 files by contrast). Steering: ROCBLAS_TENSILE_LIBPATH + ROCBLAS_LAYER/ROCBLAS_LOG_* env strings present in librocblas.so (verbatim in record). No solution-index API in installed headers.")
flip(1, "running", "Building roc_gemm caller; tracing default picks with ROCBLAS_LAYER profile logging.")

# 1. full table dumps
for f in ["TensileLibrary_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback.dat",
          "TensileLibrary_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_fallback.dat",
          "TensileLibrary_Type_HH_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback.dat"]:
    d = msgpack.unpack(open(os.path.join(L, f), "rb"), raw=False, strict_map_key=False)
    sols = d["solutions"]
    def walk(lib, acc):
        if isinstance(lib, dict):
            if lib.get("type") == "Matching": acc.extend(lib.get("table", []))
            for v in lib.values(): walk(v, acc)
        elif isinstance(lib, list):
            for v in lib: walk(v, acc)
    tab = []; walk(d["library"], tab)
    json.dump({"file": f, "indices": [s["index"] for s in sols],
               "names": {str(s["index"]): s["name"] for s in sols}, "table": tab},
              open(f"{WORK}/table-{f[:44]}.json", "w"), indent=1)
    out(f"{f}: {len(sols)} solutions, indices {sols[0]['index']}..{sols[-1]['index']}, matching entries {len(tab)}")
    for e in tab[:4]: out(f"   key={e.get('key')} -> idx {e.get('index')} speed={e.get('speed')}")
    out("   (full table in saved JSON)")

# 2. caller
CPP = r'''
#include <rocblas/rocblas.h>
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
  // args: m n k transa(N/T) transb(N/T) iters reps grade(0/1)
  int m=atoi(argv[1]), n=atoi(argv[2]), k=atoi(argv[3]);
  char ta=argv[4][0], tb=argv[5][0];
  int iters=atoi(argv[6]), reps=atoi(argv[7]); int grade=argc>8?atoi(argv[8]):0;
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
  rocblas_half *A,*B; float *C;
  HK(hipMalloc(&A,na*2)); HK(hipMalloc(&B,nb*2)); HK(hipMalloc(&C,nc*4));
  std::vector<__half> hA(na), hB(nb);
  srand(12345);
  for(auto &x:hA) x=(__half)((rand()/(float)RAND_MAX-0.5f)*0.2f);
  for(auto &x:hB) x=(__half)((rand()/(float)RAND_MAX-0.5f)*0.2f);
  HK(hipMemcpy(A,hA.data(),na*2,hipMemcpyHostToDevice));
  HK(hipMemcpy(B,hB.data(),nb*2,hipMemcpyHostToDevice));
  float alpha=1.0f, beta=0.0f;
  auto gemm=[&](){ return rocblas_gemm_ex(h,opa,opb,m,n,k,&alpha,A,rocblas_datatype_f16_r,lda,B,rocblas_datatype_f16_r,ldb,&beta,C,rocblas_datatype_f32_r,ldc,C,rocblas_datatype_f32_r,ldc,rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0); };
  CK(gemm()); HK(hipDeviceSynchronize());
  std::vector<double> times;
  hipEvent_t e0,e1; HK(hipEventCreate(&e0)); HK(hipEventCreate(&e1));
  for(int r=0;r<reps;r++){
    HK(hipEventRecord(e0));
    for(int i=0;i<iters;i++) CK(gemm());
    HK(hipEventRecord(e1)); HK(hipEventSynchronize(e1));
    float ms; HK(hipEventElapsedTime(&ms,e0,e1)); times.push_back(ms/iters);
  }
  std::sort(times.begin(),times.end());
  double med=times[times.size()/2];
  double tf=2.0*m*n*k/(med*1e-3)/1e12;
  printf("RESULT m=%d n=%d k=%d %c%c median_ms=%.4f TF=%.2f reps=%s\n",m,n,k,ta,tb,med,tf,"");
  for(double t:times) printf("  rep_ms=%.4f\n",t);
  if(grade){
    // FP64 anchor via rocblas_dgemm on same values
    double *Ad,*Bd,*Cd; HK(hipMalloc(&Ad,na*8)); HK(hipMalloc(&Bd,nb*8)); HK(hipMalloc(&Cd,nc*8));
    std::vector<double> hAd(na),hBd(nb);
    for(size_t i=0;i<na;i++) hAd[i]=(float)hA[i];
    for(size_t i=0;i<nb;i++) hBd[i]=(float)hB[i];
    HK(hipMemcpy(Ad,hAd.data(),na*8,hipMemcpyHostToDevice));
    HK(hipMemcpy(Bd,hBd.data(),nb*8,hipMemcpyHostToDevice));
    double da=1.0, db=0.0;
    CK(rocblas_dgemm(h,opa,opb,m,n,k,&da,Ad,lda,Bd,ldb,&db,Cd,ldc));
    HK(hipDeviceSynchronize());
    std::vector<float> hC(nc); std::vector<double> hCd(nc);
    HK(hipMemcpy(hC.data(),C,nc*4,hipMemcpyDeviceToHost));
    HK(hipMemcpy(hCd.data(),Cd,nc*8,hipMemcpyDeviceToHost));
    double num=0,den=0; for(size_t i=0;i<nc;i++){ double d=hC[i]-hCd[i]; num+=d*d; den+=hCd[i]*hCd[i]; }
    printf("GRADE rel_err=%.6e\n", sqrt(num/std::max(den,1e-30)));
  }
  return 0;
}
'''
open(f"{WORK}/roc_gemm.cpp","w").write(CPP)
rc, o = run(f"cd {WORK} && /opt/rocm/bin/hipcc -O2 -o roc_gemm roc_gemm.cpp -lrocblas -lamdhip64 2>&1 | tail -5; ls -la roc_gemm")
out("COMPILE:\n"+o[-800:])
rc, o = run(f"cd {WORK} && TENSILE_AUTO_GSU_ALGO=1 ./roc_gemm 256 256 256 N N 5 3 1")
out("SMOKE:\n"+o)
if "DEVICE" not in o or "GRADE" not in o:
    out("SMOKE FAILED - abort"); flip(1, "failed", "Caller build/smoke failed - see hunt-picks-03 log."); raise SystemExit(5)
hb("caller smoke OK")
# 3. trace default picks at target shapes
SHAPES = [(2048,2048,2048,'N','N'), (4096,512,4096,'T','N'), (4096,16,4096,'N','N'), (11008,512,4096,'N','N')]
for (m,n,k,ta,tb) in SHAPES:
    rc, o = run(f"cd {WORK} && TENSILE_AUTO_GSU_ALGO=1 ROCBLAS_LAYER=4 ./roc_gemm {m} {n} {k} {ta} {tb} 3 1 0 2>&1 | grep -E 'Cijk_|RESULT|DEVICE' | head -8", timeout=300)
    out(f"TRACE {m}x{n}x{k} {ta}{tb}:\n"+o[:1500])
flip(1, "done", "Trace done - see hunt-picks-03 log for ROCBLAS_LAYER profile output per shape.")
out("TRACE JOB DONE")
