#!/usr/bin/env python3
"""5700 witness at matching precision: rocblas_gemm_ex with FP32
compute (the path PyTorch uses, proven by R1) instead of plain
hgemm's FP16 accumulation. Overwrites C_ref5700.bin per shape,
then re-runs the compares.
"""
import subprocess, os, glob, re

WORK = "~/joe-link/gap-probe"
PYLIBS = os.path.join(WORK, "pylibs")
PREFIX = "~/rocblas-gfx1010-install"

REFEX_CPP = r'''
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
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
    float one = 1.0f, zero = 0.0f;
    RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_none, M, N, K,
                        &one, dA, rocblas_datatype_f16_r, M,
                        dB, rocblas_datatype_f16_r, K,
                        &zero, dC, rocblas_datatype_f16_r, M,
                        dC, rocblas_datatype_f16_r, M,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    HK(hipDeviceSynchronize());
    HK(hipMemcpy(hC.data(), dC, (size_t)M*N*2, hipMemcpyDeviceToHost));
    write_file((outdir + "/C_ref5700.bin").c_str(), hC.data(), hC.size()*2);
    printf("REF5700EX_OK M=%d N=%d\n", M, N);
    return 0;
}
'''

def run(cmd, timeout=600, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

with open(os.path.join(WORK, "ref5700ex.cpp"), "w") as f:
    f.write(REFEX_CPP)
rc, out = run("hipcc -O2 -o ref5700ex ref5700ex.cpp -I/opt/rocm/include "
              f"-L{PREFIX}/lib -L/opt/rocm/lib -lrocblas -lamdhip64 "
              f"-Wl,-rpath,{PREFIX}/lib -Wl,-rpath,/opt/rocm/lib 2>&1 | tail -3; ls -la ref5700ex 2>&1", 600)
print(out, flush=True)
if not os.path.exists(os.path.join(WORK, "ref5700ex")):
    print("REFEX_LINK_FAILED", flush=True)
    raise SystemExit(10)

VDIR = os.path.join(WORK, "verify")
dirs = sorted(glob.glob(os.path.join(VDIR, "M*_N*")))
for d in dirs:
    m = re.search(r"M(\d+)_N(\d+)$", d)
    M, N = int(m.group(1)), int(m.group(2))
    rc, out = run(f"./ref5700ex {M} {N} {N} gfx1010 {d} 2>&1 | tail -1", 300)
    print(out, flush=True)

for d in dirs:
    m = re.search(r"M(\d+)_N(\d+)$", d)
    M, N = int(m.group(1)), int(m.group(2))
    rc, out = run(f"python3 compare.py {d} {M} {N} {N}", 900, extra_env={"PYTHONPATH": PYLIBS})
    print(out.strip().splitlines()[-1] if out.strip() else "NO_OUTPUT", flush=True)
print("DONE_REF5700_EX", flush=True)
