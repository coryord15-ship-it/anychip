#!/usr/bin/env python3
"""Lane 3: caller v3 (sweep + interleaved A/B modes), enum counts per shape,
default-index identification test (force first-listed index, rocprof compare),
DGEMM delegation probe."""
import csv, glob, json, os, subprocess, time
os.nice(10)
HOME = "~"; WORK = f"{HOME}/hunt-picks"
PH = f"{HOME}/joe-link/hunt-picks-phases.json"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(idx, state, note=None):
    try:
        d = json.load(open(PH)); d["items"][idx]["state"] = state
        if note is not None: d["items"][idx]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: out(f"flip fail: {e!r}")
def run(cmd, timeout=900, env=None):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, cwd=WORK)
    return p.returncode, (p.stdout or "") + (p.stderr or "")

flip(1, "done", "Trace DONE: rocBLAS 7.2.4 delegates GEMM to hipBLASLt/TensileLite on gfx1201 (librocblas.so.5 DT_NEEDED libhipblaslt.so.1; dispatched kernels are hipBLASLt-library kernels, ISA1201 MFMA). NN 2048^3 -> Cijk_Ailk_Bljk_HSS_BH_Bias_HA_S_SAV MT128x128x32 MI16x16x1 (rocprof CSV). TN 4096x512x4096, decode 4096x16x4096, FFN 11008x512x4096, SGEMM, FP16-nonHPA all dispatch TensileLite UserArgs kernels too. rocblas_gemm_ex_get_solutions enumerates 407 forceable solutions at NN 2048^3 (idx 87594-87999 + 88787).")
flip(2, "running", "Baseline + sweep infrastructure running (caller v3: sweep / interleaved A/B modes).")

CPP = open(f"{WORK}/roc_gemm2.cpp").read()
# v3: insert sweep/ab handling before the timing block by patching mode dispatch
CPP = CPP.replace('''  if(!strcmp(mode,"enum")){''', '''  if(!strcmp(mode,"sweep") || !strcmp(mode,"ab")){
    // enumerate solutions for this problem (FP16 HPA ex only)
    rocblas_int cnt=0;
    CK(rocblas_gemm_ex_get_solutions(h,opa,opb,m,n,k,&alpha,A,rocblas_datatype_f16_r,lda,B,rocblas_datatype_f16_r,ldb,&beta,C,rocblas_datatype_f32_r,ldc,C,rocblas_datatype_f32_r,ldc,rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,nullptr,&cnt));
    std::vector<rocblas_int> lst(cnt); rocblas_int sz=cnt;
    CK(rocblas_gemm_ex_get_solutions(h,opa,opb,m,n,k,&alpha,A,rocblas_datatype_f16_r,lda,B,rocblas_datatype_f16_r,ldb,&beta,C,rocblas_datatype_f32_r,ldc,C,rocblas_datatype_f32_r,ldc,rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,lst.data(),&sz));
    lst.resize(sz);
    auto run_sol = [&](int sol, int it, double &ms_out) -> bool {
      auto g = [&](){ return rocblas_gemm_ex(h,opa,opb,m,n,k,&alpha,A,rocblas_datatype_f16_r,lda,B,rocblas_datatype_f16_r,ldb,&beta,C,rocblas_datatype_f32_r,ldc,C,rocblas_datatype_f32_r,ldc,rocblas_datatype_f32_r,rocblas_gemm_algo_standard,sol,0); };
      if(g()!=rocblas_status_success) return false;
      hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b);
      hipEventRecord(a); for(int i=0;i<it;i++) g(); hipEventRecord(b);
      if(hipEventSynchronize(b)!=hipSuccess) return false;
      float ms; hipEventElapsedTime(&ms,a,b); ms_out = ms/it; hipEventDestroy(a); hipEventDestroy(b);
      return true;
    };
    if(!strcmp(mode,"sweep")){
      printf("SWEEP count=%d\\n", (int)lst.size());
      double ms0; if(run_sol(0, iters, ms0)) printf("SWEEP idx=0 TF=%.2f ms=%.4f (DEFAULT)\\n", 2.0*m*n*k/(ms0*1e-3)/1e12, ms0);
      for(int idx : lst){ double ms; if(run_sol(idx, iters, ms)) printf("SWEEP idx=%d TF=%.2f ms=%.4f\\n", idx, 2.0*m*n*k/(ms*1e-3)/1e12, ms); else printf("SWEEP idx=%d ERR\\n", idx); fflush(stdout); }
      return 0;
    } else {
      int A = solidx, B = grade; // reuse args: solidx=A idx, grade=B idx; reps=rounds
      std::vector<double> ra, rb;
      for(int r=0;r<reps;r++){ double ms; if(!run_sol(A, iters, ms)){printf("AB A ERR\\n"); return 6;} ra.push_back(ms); if(!run_sol(B, iters, ms)){printf("AB B ERR\\n"); return 6;} rb.push_back(ms); }
      auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
      double ma=med(ra), mb=med(rb);
      printf("AB A=%d median_ms=%.4f TF=%.2f | B=%d median_ms=%.4f TF=%.2f | ratio B/A speed=%.4f\\n", A, ma, 2.0*m*n*k/(ma*1e-3)/1e12, B, mb, 2.0*m*n*k/(mb*1e-3)/1e12, ma/mb);
      return 0;
    }
  }
  if(!strcmp(mode,"enum")){''')
open(f"{WORK}/roc_gemm3.cpp","w").write(CPP)
rc, o = run("/opt/rocm/bin/hipcc -O2 -o roc_gemm3 roc_gemm3.cpp -lrocblas -lamdhip64 2>&1 | grep -E 'error' | head -3; ls -la roc_gemm3")
out("COMPILE3:\n"+o[-400:])
rc, o = run("TENSILE_AUTO_GSU_ALGO=1 ./roc_gemm3 256 256 256 N N 3 1 0 0 ab")
out("AB SMOKE (A=B=0, expect ratio ~1):\n"+o)
for (m,n,k,ta,tb,tag) in [(4096,512,4096,'T','N','S2-TN'),(4096,16,4096,'N','N','S3-dec'),(11008,512,4096,'N','N','S4-ffn')]:
    rc, o = run(f"TENSILE_AUTO_GSU_ALGO=1 ./roc_gemm2 {m} {n} {k} {ta} {tb} 1 1 0 0 enum")
    line = [l for l in o.splitlines() if l.startswith("ENUM")]
    out(f"{tag}: " + (line[0][:120] if line else o[:200]))
def kernels(tag, args, binary="roc_gemm3"):
    run(f"rm -rf tr-{tag}")
    run(f"TENSILE_AUTO_GSU_ALGO=1 rocprofv3 --kernel-trace --output-format csv --output-directory tr-{tag} --output-file kt -- ./{binary} {args} 2>&1 | tail -1", timeout=900)
    names = {}
    for f in glob.glob(f"{WORK}/tr-{tag}/*kernel_trace*.csv"):
        for row in csv.DictReader(open(f, errors="replace")):
            nm = row.get("Kernel_Name","")
            if nm and "fillBuffer" not in nm: names[nm] = names.get(nm,0)+1
    out(f"KERNELS {tag} ({args}):")
    for nm, c in names.items(): out(f"  x{c} {nm}")
    return names
# default kernel at S1 (from job 04c): GRVWA8_GRVWB4, LBSPPB256, EPS0, Bias SAV.
# force first-listed enum index 88787 and compare:
kernels("force88787", "2048 2048 2048 N N 3 1 0 88787 ex")
kernels("dgemm", "2048 2048 2048 N N 3 1 0 0 d", binary="roc_gemm2")
out("SWEEPINFRA DONE")
