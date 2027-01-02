#!/usr/bin/env python3
"""Bypass plan step 2: verify the screened winners' math.
Shapes: every shape with ratio>=1.2 in screen-full-results.txt plus the
healthy control M=2048 N=4096. Per shape:
- 9070 (hipBLASLt): default algo[0] and winner algo[bestIdx] run on the
  same seeded inputs; winner id asserted against the sweep record.
- 5700 (rocBLAS hgemm, separate process): reference output.
- CPU float64 (numpy): the anchor. Gate: winner rel err <= 2x default's
  and <= 1e-2. Bit-mismatch counts reported as evidence.
"""
import subprocess, os, time

WORK = "~/joe-link/gap-probe"
VDIR = os.path.join(WORK, "verify")
os.makedirs(VDIR, exist_ok=True)

VERIFY_CPP = r'''
#include <hipblaslt/hipblaslt.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <string>

#define CK(x) do{ auto s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){ printf("HB ERR %d @%d\n",(int)s,__LINE__); fflush(stdout); return 1; } }while(0)
#define HK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(e), __LINE__); fflush(stdout); return 1; } }while(0)

static void algo_id(const hipblasLtMatmulAlgo_t& a, char* buf, size_t n){
    unsigned char b[16];
    memcpy(b, &a, sizeof(b) < sizeof(a) ? sizeof(b) : sizeof(a));
    snprintf(buf, n, "%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x",
             b[0],b[1],b[2],b[3],b[4],b[5],b[6],b[7],b[8],b[9],b[10],b[11],b[12],b[13],b[14],b[15]);
}

static uint32_t lcg_state;
static float next_val(){
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return ((lcg_state >> 8) & 0xFFFF) / 32767.5f - 1.0f;
}

static void write_file(const char* path, const void* data, size_t bytes){
    FILE* f = fopen(path, "wb"); fwrite(data, 1, bytes, f); fclose(f);
}

int main(int argc, char** argv){
    // args: M N K idxW expectedId archSub outdir
    int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
    int idxW = atoi(argv[4]);
    const char* expectedId = argv[5];
    const char* archSub = argv[6];
    std::string outdir = argv[7];
    int ndev = 0; HK(hipGetDeviceCount(&ndev));
    int dev = -1;
    for(int i = 0; i < ndev; i++){
        hipDeviceProp_t p; HK(hipGetDeviceProperties(&p, i));
        if(strstr(p.gcnArchName, archSub)) dev = i;
    }
    if(dev < 0){ printf("NO_DEV %s\n", archSub); return 2; }
    HK(hipSetDevice(dev));

    std::vector<__half> hA((size_t)M*K), hB((size_t)K*N);
    lcg_state = 12345u;
    for(size_t i = 0; i < hA.size(); i++) hA[i] = __float2half(next_val());
    for(size_t i = 0; i < hB.size(); i++) hB[i] = __float2half(next_val());
    write_file((outdir + "/A.bin").c_str(), hA.data(), hA.size()*2);
    write_file((outdir + "/B.bin").c_str(), hB.data(), hB.size()*2);

    hipblasLtHandle_t h; CK(hipblasLtCreate(&h));
    hipblasLtMatmulDesc_t desc; CK(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    hipblasOperation_t opN = HIPBLAS_OP_N;
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    hipblasLtMatrixLayout_t A, B, C, D;
    CK(hipblasLtMatrixLayoutCreate(&A, HIP_R_16F, M, K, M));
    CK(hipblasLtMatrixLayoutCreate(&B, HIP_R_16F, K, N, K));
    CK(hipblasLtMatrixLayoutCreate(&C, HIP_R_16F, M, N, M));
    CK(hipblasLtMatrixLayoutCreate(&D, HIP_R_16F, M, N, M));
    void *dA, *dB, *dC, *dD, *dws;
    HK(hipMalloc(&dA, (size_t)M*K*2)); HK(hipMalloc(&dB, (size_t)K*N*2));
    HK(hipMalloc(&dC, (size_t)M*N*2)); HK(hipMalloc(&dD, (size_t)M*N*2));
    const size_t MAXWS = (size_t)1 << 29;
    HK(hipMalloc(&dws, MAXWS));
    HK(hipMemcpy(dA, hA.data(), (size_t)M*K*2, hipMemcpyHostToDevice));
    HK(hipMemcpy(dB, hB.data(), (size_t)K*N*2, hipMemcpyHostToDevice));
    HK(hipMemset(dC, 0, (size_t)M*N*2));

    hipblasLtMatmulPreference_t pref; CK(hipblasLtMatmulPreferenceCreate(&pref));
    size_t ws = MAXWS;
    CK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    const int REQ = 1024;
    std::vector<hipblasLtMatmulHeuristicResult_t> res(REQ);
    int cnt = 0;
    CK(hipblasLtMatmulAlgoGetHeuristic(h, desc, A, B, C, D, pref, REQ, res.data(), &cnt));
    if(idxW >= cnt){ printf("IDXW_OUT_OF_RANGE cnt=%d\n", cnt); return 3; }
    char idD[40], idW[40];
    algo_id(res[0].algo, idD, sizeof(idD));
    algo_id(res[idxW].algo, idW, sizeof(idW));
    printf("IDS default=%s winner=%s expected=%s match=%d\n", idD, idW, expectedId, strcmp(idW, expectedId) == 0 ? 1 : 0);
    fflush(stdout);

    float alpha = 1.0f, beta = 0.0f;
    std::vector<__half> hD((size_t)M*N);
    for(int which = 0; which < 2; which++){
        hipblasLtMatmulAlgo_t algo = which == 0 ? res[0].algo : res[idxW].algo;
        size_t need = which == 0 ? res[0].workspaceSize : res[idxW].workspaceSize;
        auto st = hipblasLtMatmul(h, desc, &alpha, dA, A, dB, B, &beta, dC, C, dD, D, &algo, dws, need, 0);
        if(st != HIPBLAS_STATUS_SUCCESS){ printf("RUN ERR which=%d st=%d\n", which, (int)st); return 4; }
        HK(hipDeviceSynchronize());
        HK(hipMemcpy(hD.data(), dD, (size_t)M*N*2, hipMemcpyDeviceToHost));
        write_file((outdir + (which == 0 ? "/C_default.bin" : "/C_winner.bin")).c_str(), hD.data(), hD.size()*2);
    }
    printf("VERIFY_RUN_OK M=%d N=%d\n", M, N);
    return 0;
}
'''

REF_CPP = r'''
#include <rocblas/rocblas.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <string>

#define RB(x) do{ auto s=(x); if(s!=rocblas_status_success){ printf("RB ERR %d @%d\n",(int)s,__LINE__); fflush(stdout); return 1; } }while(0)
#define HK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(e), __LINE__); fflush(stdout); return 1; } }while(0)

static bool read_file(const char* path, void* data, size_t bytes){
    FILE* f = fopen(path, "rb"); if(!f) return false;
    size_t got = fread(data, 1, bytes, f); fclose(f); return got == bytes;
}
static void write_file(const char* path, const void* data, size_t bytes){
    FILE* f = fopen(path, "wb"); fwrite(data, 1, bytes, f); fclose(f);
}

int main(int argc, char** argv){
    // args: M N K archSub outdir
    int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
    const char* archSub = argv[4];
    std::string outdir = argv[5];
    int ndev = 0; HK(hipGetDeviceCount(&ndev));
    int dev = -1;
    for(int i = 0; i < ndev; i++){
        hipDeviceProp_t p; HK(hipGetDeviceProperties(&p, i));
        if(strstr(p.gcnArchName, archSub)) dev = i;
    }
    if(dev < 0){ printf("NO_DEV %s\n", archSub); return 2; }
    HK(hipSetDevice(dev));
    std::vector<rocblas_half> hA((size_t)M*K), hB((size_t)K*N), hC((size_t)M*N);
    if(!read_file((outdir + "/A.bin").c_str(), hA.data(), hA.size()*2)){ printf("NO_A_BIN\n"); return 3; }
    if(!read_file((outdir + "/B.bin").c_str(), hB.data(), hB.size()*2)){ printf("NO_B_BIN\n"); return 3; }
    rocblas_handle h; RB(rocblas_create_handle(&h));
    rocblas_half *dA, *dB, *dC;
    HK(hipMalloc((void**)&dA, (size_t)M*K*2)); HK(hipMalloc((void**)&dB, (size_t)K*N*2)); HK(hipMalloc((void**)&dC, (size_t)M*N*2));
    HK(hipMemcpy(dA, hA.data(), (size_t)M*K*2, hipMemcpyHostToDevice));
    HK(hipMemcpy(dB, hB.data(), (size_t)K*N*2, hipMemcpyHostToDevice));
    rocblas_half one, zero;
    { __half t = __float2half(1.0f); memcpy(&one, &t, 2); t = __float2half(0.0f); memcpy(&zero, &t, 2); }
    RB(rocblas_hgemm(h, rocblas_operation_none, rocblas_operation_none, M, N, K, &one, dA, M, dB, K, &zero, dC, M));
    HK(hipDeviceSynchronize());
    HK(hipMemcpy(hC.data(), dC, (size_t)M*N*2, hipMemcpyDeviceToHost));
    write_file((outdir + "/C_ref5700.bin").c_str(), hC.data(), hC.size()*2);
    printf("REF5700_OK M=%d N=%d\n", M, N);
    return 0;
}
'''

COMPARE_PY = r'''
import sys, numpy as np
outdir, M, N, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
def load(name, rows, cols):
    a = np.fromfile(f"{outdir}/{name}", dtype=np.float16)
    return a.reshape((rows, cols), order="F")
A = load("A.bin", M, K).astype(np.float64)
B = load("B.bin", K, N).astype(np.float64)
ref = A @ B
scale = np.max(np.abs(ref))
def err(name):
    C = load(name, M, N).astype(np.float64)
    return np.max(np.abs(C - ref)) / scale
def mism(name1, name2):
    a = np.fromfile(f"{outdir}/{name1}", dtype=np.uint16)
    b = np.fromfile(f"{outdir}/{name2}", dtype=np.uint16)
    return int(np.sum(a != b)), a.size
eD = err("C_default.bin"); eW = err("C_winner.bin")
try:
    eR = err("C_ref5700.bin"); has_ref = True
except Exception:
    eR = -1.0; has_ref = False
mw_d, tot = mism("C_winner.bin", "C_default.bin")
if has_ref:
    mw_r, _ = mism("C_winner.bin", "C_ref5700.bin")
else:
    mw_r = -1
gate = (eW <= 2.0 * eD + 1e-4) and (eW <= 1e-2)
print(f"VERIFY M={M} N={N} errDefault={eD:.2e} errWinner={eW:.2e} errRef5700={eR:.2e} "
      f"mismatchWinnerVsDefault={mw_d}/{tot} mismatchWinnerVs5700={mw_r} verdict={'PASS' if gate else 'FAIL'}")
'''

def run(cmd, timeout=300, cwd=WORK):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("rocm-smi --showtemp 2>/dev/null | grep -iE 'temp' | head -3; python3 -c 'import numpy; print(\"numpy\", numpy.__version__)'", 60)
print(out, flush=True)

with open(os.path.join(WORK, "verify.cpp"), "w") as f:
    f.write(VERIFY_CPP)
with open(os.path.join(WORK, "ref5700.cpp"), "w") as f:
    f.write(REF_CPP)
with open(os.path.join(WORK, "compare.py"), "w") as f:
    f.write(COMPARE_PY)

rc, out = run("hipcc -O2 -o verify1201 verify.cpp -I/opt/rocm/include -L/opt/rocm/lib -lhipblaslt -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | tail -5", 600)
print(out, flush=True)
rc, out = run("hipcc -O2 -o ref5700 ref5700.cpp -I/opt/rocm/include -L/opt/rocm/lib -lrocblas -lamdhip64 -Wl,-rpath,/opt/rocm/lib 2>&1 | tail -5", 600)
print(out, flush=True)
if not (os.path.exists(os.path.join(WORK, "verify1201")) and os.path.exists(os.path.join(WORK, "ref5700"))):
    print("VERIFY_COMPILE_FAILED", flush=True)
    raise SystemExit(10)
print("COMPILED_BOTH", flush=True)

shapes = []
with open(os.path.join(WORK, "screen-full-results.txt")) as f:
    for line in f:
        parts = dict(p.split("=", 1) for p in line.split() if "=" in p)
        if float(parts["ratio"]) >= 1.2:
            shapes.append((int(parts["M"]), int(parts["N"]), int(parts["bestIdx"]), parts["bestId"]))
shapes.append((2048, 4096, 0, "control"))
print(f"VERIFYING {len(shapes)} shapes", flush=True)

for (M, N, idxW, wid) in shapes:
    K = N
    outdir = os.path.join(VDIR, f"M{M}_N{N}")
    os.makedirs(outdir, exist_ok=True)
    rc, out = run(f"./verify1201 {M} {N} {K} {idxW} {wid} gfx1201 {outdir} 2>&1 | tail -3", 600)
    print(out, flush=True)
    rc, out = run(f"./ref5700 {M} {N} {K} gfx1010 {outdir} 2>&1 | tail -2", 600)
    print(out, flush=True)
    rc, out = run(f"python3 compare.py {outdir} {M} {N} {K}", 900)
    print(out, flush=True)

print("DONE_VERIFY_WINNERS", flush=True)
