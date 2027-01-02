#!/usr/bin/env python3
"""gfx1201 (RX 9070 XT) Tensile selection-gap probe, stage 1.
Question: on the CURRENT Linux stack (ROCm 7.2.4), does the November 2026
rocBLAS FP16 GEMM mis-pick (issue #16604: default pick 1.57-2.66x slower
than best shipped kernel in the M 640-1024 band) still exist?
Steps: env header -> default picks for 6 shapes -> locate Tensile tooling
-> attempt candidate screening on the single worst shape (1024x2048x2048)
-> if screening works, verify best candidate vs 5700-computed FP32
reference + CPU float64 anchor.
Every GPU step runs in its own timed subprocess (hang = HANG verdict).
"""
import subprocess, os, sys, time, glob, json

HOME = "~"
WORK = os.path.join(HOME, "joe-link", "gap-probe")
os.makedirs(WORK, exist_ok=True)

def run(cmd, timeout=300, env_extra=None, label=""):
    env = dict(os.environ)
    if env_extra: env.update(env_extra)
    t0 = time.time()
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, env=env, cwd=WORK)
        dt = time.time() - t0
        return r.returncode, (r.stdout + r.stderr), dt
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s", timeout

print("=== ENV HEADER ===", flush=True)
rc, out, _ = run("cat /etc/os-release | head -2; uname -r; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -12; ls /opt/rocm/lib/librocblas* 2>/dev/null; git -C ~/src/rocm-libraries log --oneline -1 2>/dev/null", 60)
print(out, flush=True)

HARNESS = r'''
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#define CK(x) do{ auto e=(x); if(e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(e), __LINE__); return 1; } }while(0)
#define RB(x) do{ auto s=(x); if(s!=rocblas_status_success){ printf("RB ERR %d @%d\n", (int)s, __LINE__); return 1; } }while(0)
// usage: bench M N K reps mode
// mode fp16: rocblas_hgemm default pick. Prints median TFLOPS.
// mode fp32ref: reads A,B as fp16-valued floats from stdin binary (fp32), computes SGEMM, writes C fp32 binary to stdout.
int main(int argc, char** argv){
    int M=atoi(argv[1]), N=atoi(argv[2]), K=atoi(argv[3]), reps=atoi(argv[4]);
    const char* mode = argv[5];
    CK(hipSetDevice(0));
    rocblas_handle h; RB(rocblas_create_handle(&h));
    if(!strcmp(mode,"fp16")){
        std::vector<rocblas_half> hA((size_t)M*K), hB((size_t)K*N);
        __half* pA = reinterpret_cast<__half*>(hA.data());
        __half* pB = reinterpret_cast<__half*>(hB.data());
        for(size_t i=0;i<hA.size();i++) pA[i]=__float2half((float)((i*7)%9)-4.0f);
        for(size_t i=0;i<hB.size();i++) pB[i]=__float2half((float)((i*5)%9)-4.0f);
        rocblas_half *dA,*dB,*dC;
        CK(hipMalloc(&dA,hA.size()*2)); CK(hipMalloc(&dB,hB.size()*2)); CK(hipMalloc(&dC,(size_t)M*N*2));
        CK(hipMemcpy(dA,hA.data(),hA.size()*2,hipMemcpyHostToDevice));
        CK(hipMemcpy(dB,hB.data(),hB.size()*2,hipMemcpyHostToDevice));
        rocblas_half one, zero; { __half t=__float2half(1.0f); memcpy(&one,&t,2); t=__float2half(0.0f); memcpy(&zero,&t,2); }
        // col-major: C(MxN) = A(MxK) * B(KxN), lda=M, ldb=K, ldc=M
        RB(rocblas_hgemm(h, rocblas_operation_none, rocblas_operation_none, M, N, K, &one, dA, M, dB, K, &zero, dC, M));
        CK(hipDeviceSynchronize());
        std::vector<double> ts;
        for(int r=0;r<reps;r++){
            hipEvent_t sEv,eEv; hipEventCreate(&sEv); hipEventCreate(&eEv);
            hipEventRecord(sEv);
            RB(rocblas_hgemm(h, rocblas_operation_none, rocblas_operation_none, M, N, K, &one, dA, M, dB, K, &zero, dC, M));
            hipEventRecord(eEv); CK(hipEventSynchronize(eEv));
            float ms; hipEventElapsedTime(&ms,sEv,eEv); ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        double med = ts[ts.size()/2];
        double tf = 2.0*M*N*K / (med*1e-3) / 1e12;
        printf("RESULT M=%d N=%d K=%d median_ms=%.3f TFLOPS=%.2f\n", M, N, K, med, tf);
        return 0;
    }
    if(!strcmp(mode,"fp32ref")){
        size_t na=(size_t)M*K, nb=(size_t)K*N;
        std::vector<float> hA(na), hB(nb);
        if(fread(hA.data(),4,na,stdin)!=na || fread(hB.data(),4,nb,stdin)!=nb){ printf("READ ERR\n"); return 1; }
        float *dA,*dB,*dC;
        CK(hipMalloc(&dA,na*4)); CK(hipMalloc(&dB,nb*4)); CK(hipMalloc(&dC,(size_t)M*N*4));
        CK(hipMemcpy(dA,hA.data(),na*4,hipMemcpyHostToDevice));
        CK(hipMemcpy(dB,hB.data(),nb*4,hipMemcpyHostToDevice));
        const float one=1.0f, zero=0.0f;
        RB(rocblas_sgemm(h, rocblas_operation_none, rocblas_operation_none, M, N, K, &one, dA, M, dB, K, &zero, dC, M));
        CK(hipDeviceSynchronize());
        std::vector<float> hC((size_t)M*N);
        CK(hipMemcpy(hC.data(),dC,(size_t)M*N*4,hipMemcpyDeviceToHost));
        fwrite(hC.data(),4,hC.size(),stdout);
        return 0;
    }
    printf("BAD MODE\n"); return 1;
}
'''
with open(os.path.join(WORK, "bench.cpp"), "w") as f: f.write(HARNESS)

print("PROGRESS label=compile-harness done=0 total=4 value=start", flush=True)
rc, out, dt = run("/opt/rocm/bin/hipcc --offload-arch=gfx1201 -O2 bench.cpp -o bench1201 -lrocblas -lamdhip64", 600)
print("compile gfx1201 rc=", rc, "in", round(dt,1), "s", out[-500:] if rc else "", flush=True)
if rc != 0:
    print("VERDICT: BLOCKED-WITH-REASON harness compile failed"); sys.exit(0)
rc, out, dt = run("/opt/rocm/bin/hipcc --offload-arch=gfx1010 -O2 bench.cpp -o bench1010 -lrocblas -lamdhip64", 600)
print("compile gfx1010 rc=", rc, "in", round(dt,1), "s", out[-500:] if rc else "", flush=True)

print("PROGRESS label=default-picks done=1 total=4 value=9070-defaults", flush=True)
SHAPES = [(512,2048,2048),(640,2048,2048),(768,2048,2048),(896,2048,2048),(1024,2048,2048),(2048,2048,2048)]
NOV = {512:1.0, 640:1.80, 768:1.57, 896:1.72, 1024:1.88, 2048:1.0}
defaults = {}
for (M,N,K) in SHAPES:
    rc, out, dt = run(f"./bench1201 {M} {N} {K} 15 fp16", 300, env_extra={"HIP_VISIBLE_DEVICES":"0"})
    line = [l for l in out.splitlines() if l.startswith("RESULT")]
    print(f"DEFAULT M={M}: rc={rc}", line[0] if line else out[-300:], flush=True)
    if line:
        defaults[M] = float(line[0].split("TFLOPS=")[1])

print("PROGRESS label=screening-locate done=2 total=4 value=tensile-tooling", flush=True)
rc, out, _ = run("find ~/src/rocm-libraries -maxdepth 6 -iname '*tensile*' -type d 2>/dev/null | head -20; echo ---; find /opt/rocm -iname '*tensile*' -maxdepth 4 2>/dev/null | head -10; echo ---; ls ~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full/ 2>/dev/null | head", 120)
print(out, flush=True)
rc, out, _ = run("ls /opt/rocm/lib/rocblas/library/ 2>/dev/null | head -20; echo ---; ls /opt/rocm/lib/rocblas/library/*gfx1201* 2>/dev/null | head -5; find /opt/rocm -name 'TensileLibrary* gfx1201*' 2>/dev/null | head; find /opt/rocm -name '*gfx1201*' -path '*rocblas*' 2>/dev/null | head -8", 120)
print(out, flush=True)

print("PROGRESS label=screening-attempt done=3 total=4 value=worst-shape", flush=True)
# Screening attempt: Tensile benchmarking client from the source tree, ONE shape, hard time box.
rc, out, _ = run("find ~/src/rocm-libraries -name 'TensileBenchmarkClient*' -o -name 'TensileCreateLibrary*' 2>/dev/null | head -6", 120)
print("tooling found:", out, flush=True)
print("SCREENING NOTE: full candidate screening runs in stage 2 if the tooling path is confirmed present above; stage 1 reports default picks + gap-vs-November context.", flush=True)

print("PROGRESS label=verdict done=4 total=4 value=done", flush=True)
print("=== DEFAULT PICKS (gfx1201, Linux ROCm 7.2.4, FP16) ===", flush=True)
for (M,N,K) in SHAPES:
    if M in defaults:
        print(f"M={M} N={N} K={K}: default {defaults[M]:.2f} TFLOPS | November gap at this M: {NOV[M]}x", flush=True)
print("DONE_PROBE1", flush=True)
