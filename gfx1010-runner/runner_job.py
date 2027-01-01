import subprocess, os, re, shlex, threading

# ============================================================================
# GFX1010 VERIFICATION RUNNER - box job (assembled from preserved scripts)
# Section 1 (FP16 proof suite): stage12 job59 part B/B2 pattern - staged copy
#   of the CURRENT production install + fixed writer's proof-seed library
#   (~/stage12-work/lib-proof12), Stage 9 suite probe in its Stage 12
#   corrected permanent form (~/stage9-proof/probe_fp16.cpp).
# Section 2 (write census): census3 harness source preserved verbatim from
#   stage11 job18-census3.py, compiled against the same staged install.
# Section 3 (FP32 control): stage12 job59 part A/A2 pattern - Stage 3 probe
#   (~/stage3/probe/probe.cpp) against the production install directly.
# No new test logic, no new pass criteria. Full outputs land in
# ~/runner-work/; only the verdict block is printed.
# Box paths default to the historical locations and are overridable:
#   ANYCHIP_PROBE_FP16, ANYCHIP_HIPBLASLT_GFX1010_INSTALL,
#   ANYCHIP_LIB_PROOF12, ANYCHIP_STAGE3_PROBE.
# ============================================================================

HOME = os.path.expanduser("~")
WORK = f"{HOME}/runner-work"

def _box_path(env_name, default):
    return os.path.expanduser(os.environ.get(env_name, default))

PROBE_FP16 = _box_path("ANYCHIP_PROBE_FP16", "~/stage9-proof/probe_fp16.cpp")
HIPBLASLT_INSTALL = _box_path(
    "ANYCHIP_HIPBLASLT_GFX1010_INSTALL", "~/hipblaslt-gfx1010-install")
LIB_PROOF12 = _box_path("ANYCHIP_LIB_PROOF12", "~/stage12-work/lib-proof12")
STAGE3_PROBE = _box_path("ANYCHIP_STAGE3_PROBE", "~/stage3/probe/probe.cpp")
Q_PROBE_FP16 = shlex.quote(PROBE_FP16)
Q_HIPBLASLT_INSTALL = shlex.quote(HIPBLASLT_INSTALL)
Q_LIB_PROOF12 = shlex.quote(LIB_PROOF12)
Q_STAGE3_PROBE = shlex.quote(STAGE3_PROBE)
os.makedirs(WORK, exist_ok=True)
LOG = open(f"{WORK}/full_log.txt", "w")

_stop = threading.Event()
def _hb():
    while not _stop.wait(60):
        print("heartbeat runner alive", flush=True)
threading.Thread(target=_hb, daemon=True).start()

def run(cmd, timeout=1700):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr)
    except Exception as e:
        return f"<error: {e}>"

def log(s):
    LOG.write(s + "\n"); LOG.flush()

print("heartbeat runner start", flush=True)
for pat in ["llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cl[i]", "proof120[1]"]:
    run(f"pkill -f '{pat}'", timeout=30)

V = {}   # verdict key=value pairs

# ---------------- Section 0: staging (stage12 job59-B pattern) ----------------
print("heartbeat runner staging", flush=True)
stage_log = []
stage_log.append("VRAM baseline:\n" + run("/opt/rocm/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used' | head -4", timeout=60))
stage_log.append("checks:\n" + run(
    f"ls {Q_LIB_PROOF12}/library/gfx1010/ | wc -l; "
    f"grep -c 'double s = bias\\[i\\];' {Q_PROBE_FP16}; "
    f"ls -d {Q_HIPBLASLT_INSTALL}", timeout=60))
stage_log.append("stage install-proofR:\n" + run(
    f"rm -rf ~/runner-work/install-proofR && cp -r {Q_HIPBLASLT_INSTALL} ~/runner-work/install-proofR && "
    "cd ~/runner-work/install-proofR/lib/hipblaslt/library/gfx1010 && "
    f"cp {Q_LIB_PROOF12}/library/gfx1010/TensileLibrary_lazy_gfx1010.dat.zlib . && "
    f"cp {Q_LIB_PROOF12}/library/gfx1010/TensileLiteLibrary_lazy_gfx1010_Mapping.dat.zlib . && "
    f"cp {Q_LIB_PROOF12}/library/gfx1010/TensileLiteLibrary_lazy_gfx1010_UidMapping.dat.zlib . && "
    f"cp {Q_LIB_PROOF12}/library/gfx1010/Kernels.so-000-gfx1010.hsaco . && "
    f"cp {Q_LIB_PROOF12}/library/gfx1010/TensileLibrary_HH_SH_HA_Bias_SAV_UA_Type_HS_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat.zlib . && "
    f"cp {Q_LIB_PROOF12}/library/gfx1010/TensileLibrary_HH_SH_HA_Bias_SAV_UA_Type_HS_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.co . && echo STAGED_R_OK", timeout=600))
log("\n".join(stage_log))
V["staged_ok"] = "STAGED_R_OK" in stage_log[-1]

# ---------------- Section 1: FP16 proof suite (stage12 job59-B2) ----------------
print("heartbeat runner section1 proof suite", flush=True)
s1 = run(
    f"INST=$HOME/runner-work/install-proofR; /opt/rocm-7.2.4/bin/hipcc -O2 -I$INST/include {Q_PROBE_FP16} -o ~/runner-work/probe_fp16_R -L$INST/lib -lhipblaslt -Wl,-rpath,$INST/lib > ~/runner-work/compile_R.log 2>&1; echo COMPILE_EXIT=$?; grep -E 'error' ~/runner-work/compile_R.log | head -3", timeout=600)
log("S1 compile:\n" + s1)
s1run = run(
    "cd ~/runner-work && timeout 1500 ./probe_fp16_R > ~/runner-work/probe_out.txt 2>&1; echo PROBE_EXIT=$?; cat ~/runner-work/probe_out.txt", timeout=1600)
log("S1 run:\n" + s1run)
probe_txt = s1run
m = re.search(r"PROBE_FAILS=(\d+)", probe_txt)
V["s1_probe_fails"] = int(m.group(1)) if m else -1
m = re.search(r"PROBE_EXIT=(\d+)", probe_txt)
V["s1_probe_exit"] = int(m.group(1)) if m else -1
cases = re.findall(r"^CASE (\S+) M=(\d+) N=(\d+) K=(\d+) algos=(\d+)", probe_txt, re.M)
V["s1_cases"] = len(cases)
V["s1_algos_per_case"] = ",".join(sorted(set(c[4] for c in cases))) if cases else ""
mism = [int(x) for x in re.findall(r"mismatches=(\d+) /", probe_txt)]
V["s1_total_mismatches"] = sum(mism)
V["s1_case_algo_lines"] = len(mism)
dev = re.search(r"DEVICE: (.+)", probe_txt)
V["s1_device"] = dev.group(1).strip() if dev else "?"
V["s1_pass"] = (V["s1_probe_fails"] == 0 and V["s1_probe_exit"] == 0 and V["s1_cases"] == 11)

# ---------------- Section 2: write census (stage11 job18 census3, verbatim) ----------------
print("heartbeat runner section2 census", flush=True)
cpp = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;
#define CK(x) do{ hipError_t e=(x); if(e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(e), __LINE__); fflush(stdout); exit(2);} }while(0)
#define BK(x) do{ hipblasStatus_t s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("BLAS ERR %d @%d\n", (int)s, __LINE__); fflush(stdout); exit(3);} }while(0)
int main(int argc, char** argv){
  int algoIdx = argc > 1 ? atoi(argv[1]) : 0;
  CK(hipSetDevice(1));
  hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, 1));
  printf("DEVICE: %s arch=%s\n", prop.name, prop.gcnArchName); fflush(stdout);
  hipblasLtHandle_t h; BK(hipblasLtCreate(&h));
  const int M=64, N=64, K=64;
  vector<__half> Abuf((size_t)K*M), Bbuf((size_t)K*N);
  for(int i=0;i<M;i++) for(int k=0;k<K;k++) Abuf[(size_t)k + (size_t)i*K] = __float2half(i==k?1.0f:0.0f);
  for(int k=0;k<K;k++) for(int j=0;j<N;j++) Bbuf[(size_t)k + (size_t)j*K] = __float2half(k<32 ? (float)(k*64+j+1) : 0.0f);
  vector<float> biasf(N, 0.0f);
  const size_t BIGF = 8388608;            // 32 MiB of floats
  const size_t DOFF = 2097152;            // D placed at +8 MiB (float units)
  vector<float> big(BIGF, 0.0f);
  void *dA,*dB,*dC,*dBig,*dBias;
  CK(hipMalloc(&dBig, BIGF*4));
  CK(hipMalloc(&dA, Abuf.size()*2)); CK(hipMalloc(&dB, Bbuf.size()*2));
  CK(hipMalloc(&dC, (size_t)M*N*4));
  CK(hipMalloc(&dBias, biasf.size()*4));
  float* dD = (float*)dBig + DOFF;
  CK(hipMemcpy(dA, Abuf.data(), Abuf.size()*2, hipMemcpyHostToDevice));
  CK(hipMemcpy(dB, Bbuf.data(), Bbuf.size()*2, hipMemcpyHostToDevice));
  CK(hipMemcpy(dC, big.data(), (size_t)M*N*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dBig, big.data(), BIGF*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dBias, biasf.data(), biasf.size()*4, hipMemcpyHostToDevice));
  hipblasLtMatmulDesc_t desc; BK(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  hipblasOperation_t tA = HIPBLAS_OP_T, tB = HIPBLAS_OP_N;
  BK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA)));
  BK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB)));
  hipblasLtEpilogue_t epi = HIPBLASLT_EPILOGUE_BIAS;
  BK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
  BK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &dBias, sizeof(dBias)));
  hipDataType biasType = HIP_R_32F;
  BK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType, sizeof(biasType)));
  hipblasLtMatrixLayout_t lA,lB,lC,lD;
  BK(hipblasLtMatrixLayoutCreate(&lA, HIP_R_16F, K, M, K));
  BK(hipblasLtMatrixLayoutCreate(&lB, HIP_R_16F, K, N, K));
  BK(hipblasLtMatrixLayoutCreate(&lC, HIP_R_32F, M, N, M));
  BK(hipblasLtMatrixLayoutCreate(&lD, HIP_R_32F, M, N, M));
  hipblasLtMatmulPreference_t pref; BK(hipblasLtMatmulPreferenceCreate(&pref));
  size_t maxWsPref = 64ull<<20;
  BK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxWsPref, sizeof(maxWsPref)));
  hipblasLtMatmulHeuristicResult_t results[4]; int returned = 0;
  BK(hipblasLtMatmulAlgoGetHeuristic(h, desc, lA, lB, lC, lD, pref, 4, results, &returned));
  printf("algos=%d use=%d\n", returned, algoIdx); fflush(stdout);
  void* dWs; CK(hipMalloc(&dWs, 1ull<<20));
  float alpha = 1.0f, beta = 0.0f;
  hipblasStatus_t st = hipblasLtMatmul(h, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dD, lD, &results[algoIdx].algo, dWs, results[algoIdx].workspaceSize, 0);
  printf("matmul st=%d\n", (int)st); fflush(stdout);
  CK(hipDeviceSynchronize());
  CK(hipMemcpy(big.data(), dBig, BIGF*4, hipMemcpyDeviceToHost));
  long nz = 0; long firstNz = -1, lastNz = -1;
  for(size_t o=0;o<BIGF;o++) if(big[o] != 0.0f){ nz++; if(firstNz<0) firstNz=(long)o; lastNz=(long)o; }
  printf("nonzero total=%ld firstRelD=%ld lastRelD=%ld\n", nz, firstNz-(long)DOFF, lastNz-(long)DOFF); fflush(stdout);
  for(size_t o=0;o<BIGF;o++) if(big[o] != 0.0f){
    long v = (long)big[o] - 1;
    printf("NZ rel=%ld val=%g src=(%ld,%ld)\n", (long)o-(long)DOFF, big[o], v/64, v%64); fflush(stdout);
  }
  // C buffer check: did anything write into dC?
  vector<float> cbuf((size_t)M*N, 0.0f);
  CK(hipMemcpy(cbuf.data(), dC, (size_t)M*N*4, hipMemcpyDeviceToHost));
  long cnz = 0; for(size_t o=0;o<(size_t)M*N;o++) if(cbuf[o] != 0.0f) cnz++;
  printf("C buffer nonzero=%ld\n", cnz); fflush(stdout);
  printf("CENSUS3 END\n"); fflush(stdout);
  return 0;
}
'''
open(f"{WORK}/census3.cpp", "w").write(cpp)
s2c = run(
    f"/opt/rocm/bin/amdclang++ -O2 -D__HIP_PLATFORM_AMD__ -o {WORK}/census3 {WORK}/census3.cpp "
    f"-I/opt/rocm/include -L{WORK}/install-proofR/lib -L/opt/rocm-7.2.4/lib -lhipblaslt -lamdhip64 "
    f"-Wl,-rpath,{WORK}/install-proofR/lib:/opt/rocm-7.2.4/lib 2>&1 | head -20", timeout=600)
log("S2 compile:\n" + (s2c if s2c.strip() else "OK"))
s2 = run(f"cd {WORK} && timeout 600 ./census3 0 > {WORK}/census_out.txt 2>&1; echo CENSUS_EXIT=$?; cat {WORK}/census_out.txt", timeout=700)
log("S2 run: full NZ listing in ~/runner-work/census_out.txt on the box")
ct = s2
m = re.search(r"algos=(\d+)", ct); V["s2_algos"] = int(m.group(1)) if m else -1
m = re.search(r"nonzero total=(\d+) firstRelD=(-?\d+) lastRelD=(-?\d+)", ct)
V["s2_nz"] = int(m.group(1)) if m else -1
V["s2_first"] = int(m.group(2)) if m else 0
V["s2_last"] = int(m.group(3)) if m else 0
m = re.search(r"C buffer nonzero=(\d+)", ct); V["s2_c_nz"] = int(m.group(1)) if m else -1
viol = 0; nzlines = 0
for mm in re.finditer(r"NZ rel=(-?\d+) val=(\S+) src=\((-?\d+),(-?\d+)\)", ct):
    nzlines += 1
    rel, si, sj = int(mm.group(1)), int(mm.group(3)), int(mm.group(4))
    if not (0 <= rel < 4096) or si != rel % 64 or sj != rel // 64:
        viol += 1
V["s2_nz_lines"] = nzlines
V["s2_law_violations"] = viol
V["s2_pass"] = (V["s2_nz"] == 2048 and V["s2_first"] == 0 and V["s2_last"] == 4063
                and V["s2_c_nz"] == 0 and viol == 0 and V["s2_algos"] >= 1)

# ---------------- Section 3: FP32 control (stage12 job59-A/A2) ----------------
print("heartbeat runner section3 fp32 control", flush=True)
s3c = run(
    f"INST={Q_HIPBLASLT_INSTALL}; /opt/rocm-7.2.4/bin/hipcc -O2 -I$INST/include {Q_STAGE3_PROBE} -o ~/runner-work/probe_stage3_R -L$INST/lib -lhipblaslt -Wl,-rpath,$INST/lib:/opt/rocm-7.2.4/lib > ~/runner-work/compile_s3.log 2>&1; echo COMPILE_EXIT=$?; grep -E 'error' ~/runner-work/compile_s3.log | head -3", timeout=600)
log("S3 compile:\n" + s3c)
s3 = run(
    "cd ~/runner-work && timeout 900 ./probe_stage3_R > ~/runner-work/fp32_out.txt 2>&1; echo RUN_EXIT=$?; cat ~/runner-work/fp32_out.txt", timeout=1000)
log("S3 run:\n" + s3)
expected = {(64,64,32): 1.188e-06, (256,64,32): 1.529e-06, (512,256,32): 1.811e-06,
            (1024,1024,32): 2.374e-06, (256,64,64): 3.288e-06}
got = {}
for mm in re.finditer(r"RESULT f32 NT M=(\d+) N=(\d+) K=(\d+) maxAbsErr=(\S+)", s3):
    got[(int(mm.group(1)), int(mm.group(2)), int(mm.group(3)))] = float(mm.group(4))
V["s3_cases"] = []
s3_ok = True
for k in sorted(expected):
    g = got.get(k)
    ok = (g is not None and g == expected[k])
    s3_ok = s3_ok and ok
    V["s3_cases"].append(f"{k[0]}x{k[1]}x{k[2]} got={g if g is not None else 'MISSING'} want={expected[k]:.3e} {'OK' if ok else 'MISMATCH'}")
V["s3_nn_no_algo"] = bool(re.search(r"RESULT f32 NN M=256 N=64 K=32 NO_ALGO", s3))
V["s3_pass"] = s3_ok and V["s3_nn_no_algo"]

# ---------------- verdict block ----------------
overall = bool(V["staged_ok"]) and V["s1_pass"] and V["s2_pass"] and V["s3_pass"]
lines = ["===RUNNER_VERDICT_BEGIN==="]
lines.append(f"staged_ok={V['staged_ok']}")
lines.append(f"s1_device={V['s1_device']}")
lines.append(f"s1_cases={V['s1_cases']} s1_algos_per_case={V['s1_algos_per_case']} s1_total_mismatches={V['s1_total_mismatches']} s1_case_algo_lines={V['s1_case_algo_lines']}")
lines.append(f"s1_probe_fails={V['s1_probe_fails']} s1_probe_exit={V['s1_probe_exit']} s1_pass={V['s1_pass']}")
lines.append(f"s2_algos={V['s2_algos']} s2_nz={V['s2_nz']} s2_first={V['s2_first']} s2_last={V['s2_last']} s2_c_nz={V['s2_c_nz']} s2_law_violations={V['s2_law_violations']}")
lines.append(f"s2_pass={V['s2_pass']}")
for c in V["s3_cases"]:
    lines.append("s3_case " + c)
lines.append(f"s3_nn_no_algo={V['s3_nn_no_algo']} s3_pass={V['s3_pass']}")
lines.append(f"OVERALL={'PASS' if overall else 'FAIL'}")
lines.append("===RUNNER_VERDICT_END===")
block = "\n".join(lines)
open(f"{WORK}/verdict.txt", "w").write(block + "\n")
LOG.write("\n" + block + "\n"); LOG.close()
_stop.set()
print("heartbeat runner done", flush=True)
print(block, flush=True)
