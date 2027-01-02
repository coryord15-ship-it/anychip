#!/usr/bin/env python3
"""Survey E: iGPU (gfx1036) bounded roles OUTSIDE the per-token path.
Hard rules honored: never in a generation loop, no 35B (synthetic RAM tables
only), HSA_OVERRIDE_GFX_VERSION=10.3.6 only for iGPU processes, 5700 untouched.
Roles measured: (1) zero-copy host-memory read rates (iGPU shared RAM vs 9070
over PCIe) for staging-style passes; (2) embedding-row gather iGPU vs CPU;
(3) a repack-style transform (B8-X2 blocks -> FP16) iGPU vs CPU in shared RAM;
(4) FP64 grading feasibility on gfx1036 (correctness vs CPU + rate)."""
import os, subprocess, textwrap
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/e"
os.makedirs(D, exist_ok=True)
VENV = f"{HOME}/torch1201-venv/bin/python"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=1200, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
CPP = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#define HK(x) do{ auto s=(x); if(s!=hipSuccess){ printf("ERR hip %d line %d\n",(int)s,__LINE__); return 2; } }while(0)
__global__ void zc_sum(const float* p, size_t n, double* out){
    size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x, stride = gridDim.x*(size_t)blockDim.x;
    double s = 0; for (size_t j=i;j<n;j+=stride) s += p[j];
    if (s == 12345.678) out[0] = s; // never true; keeps the reads alive
}
__global__ void gather_rows(const __half* table, const int* idx, __half* outp, int rows, int dim){
    int r = blockIdx.x; if (r >= rows) return;
    const __half* src = table + (size_t)idx[r]*dim;
    __half* dst = outp + (size_t)r*dim;
    for (int i=threadIdx.x;i<dim;i+=blockDim.x) dst[i] = src[i];
}
__global__ void repack_dequant(const unsigned char* blocks, __half* outp, int nblocks){
    // block: 34 bytes = fp16 scale + 32 int8; one thread per block, 32 outputs
    int b = blockIdx.x*(int)blockDim.x + threadIdx.x; if (b >= nblocks) return;
    const unsigned char* p = blocks + (size_t)b*34;
    __half sc; memcpy(&sc, p, 2);
    float s = __half2float(sc);
    for (int i=0;i<32;i++){ signed char q = (signed char)p[2+i]; outp[(size_t)b*32+i] = __float2half(q*s); }
}
__global__ void gemm_f64(const double* A, const double* B, double* C, int n){
    int r = blockIdx.y*blockDim.y + threadIdx.y, c = blockIdx.x*blockDim.x + threadIdx.x;
    if (r>=n || c>=n) return;
    double s = 0; for (int k=0;k<n;k++) s += A[(size_t)r*n+k]*B[(size_t)k*n+c];
    C[(size_t)r*n+c] = s;
}
int main(int argc, char** argv){
    int want = atoi(argv[1]); // device index to use
    int nd = 0; HK(hipGetDeviceCount(&nd));
    for (int i=0;i<nd;i++){ hipDeviceProp_t p; HK(hipGetDeviceProperties(&p, i)); printf("DEV %d %s %s\n", i, p.name, p.gcnArchName); }
    HK(hipSetDevice(want));
    hipDeviceProp_t prop; HK(hipGetDeviceProperties(&prop, want));
    printf("USING %d %s %s\n", want, prop.name, prop.gcnArchName);
    // (1) zero-copy read: 512MB host-mapped floats
    size_t NF = (size_t)128*1024*1024;
    float* hbuf = nullptr; HK(hipHostMalloc(&hbuf, NF*4, hipHostMallocMapped));
    for (size_t i=0;i<NF;i++) hbuf[i] = (i%1024)*0.001f;
    float* dptr = nullptr; HK(hipHostGetDevicePointer((void**)&dptr, hbuf, 0));
    double* dout; HK(hipMalloc(&dout, 8));
    auto timeit = [&](auto fn, int reps){ fn(); HK(hipDeviceSynchronize());
        hipEvent_t a,b; hipEventCreate(&a); hipEventCreate(&b); hipEventRecord(a);
        for (int i=0;i<reps;i++) fn(); hipEventRecord(b); HK(hipDeviceSynchronize());
        float ms; hipEventElapsedTime(&ms, a, b); return ms/reps; };
    float ms = timeit([&]{ zc_sum<<<256, 256>>>(dptr, NF, dout); }, 10);
    printf("ZC_READ %.1f GB/s (%.2f ms per 512MB pass)\n", (NF*4)/(ms/1000.0)/1e9, ms);
    // (2) gather: table 151936 x 2048 fp16 in host-mapped memory, 128 rows x 2000 iters
    int DIM = 2048, ROWS = 128, VOCAB = 151936;
    __half* htab = nullptr; HK(hipHostMalloc(&htab, (size_t)VOCAB*DIM*2, hipHostMallocMapped));
    for (size_t i=0;i<(size_t)VOCAB*DIM;i++) htab[i] = __float2half((i%2048)*0.001f);
    __half *dtab; HK(hipHostGetDevicePointer((void**)&dtab, htab, 0));
    std::vector<int> hidx(ROWS); for (int i=0;i<ROWS;i++) hidx[i] = (i*1237)%VOCAB;
    int* didx; HK(hipMalloc(&didx, ROWS*4)); HK(hipMemcpy(didx, hidx.data(), ROWS*4, hipMemcpyHostToDevice));
    __half *hout = nullptr; HK(hipHostMalloc(&hout, (size_t)ROWS*DIM*2, hipHostMallocMapped));
    __half *doutp; HK(hipHostGetDevicePointer((void**)&doutp, hout, 0));
    ms = timeit([&]{ gather_rows<<<ROWS, 256>>>(dtab, didx, doutp, ROWS, DIM); }, 2000);
    printf("GATHER %.1f us per 128-row lookup (%.0f lookups/s)\n", ms*1000, 1000.0/ms);
    // grade gather: row 0 element 5 == table[idx[0]][5]
    float got = __half2float(hout[5]); float wantv = ((size_t)hidx[0]*DIM+5)%2048*0.001f;
    printf("GATHER_GRADE got=%.4f want=%.4f %s\n", got, wantv, fabsf(got-wantv)<0.01f?"PASS":"FAIL");
    // (3) repack in shared RAM: 1M blocks
    int NB = 1<<20;
    unsigned char* hblk = nullptr; HK(hipHostMalloc(&hblk, (size_t)NB*34, hipHostMallocMapped));
    for (size_t i=0;i<(size_t)NB*34;i++) hblk[i] = (unsigned char)(i*7+3);
    unsigned char* dblk; HK(hipHostGetDevicePointer((void**)&dblk, hblk, 0));
    __half* hrp = nullptr; HK(hipHostMalloc(&hrp, (size_t)NB*32*2, hipHostMallocMapped));
    __half* drp; HK(hipHostGetDevicePointer((void**)&drp, hrp, 0));
    ms = timeit([&]{ repack_dequant<<<(NB+255)/256, 256>>>(dblk, drp, NB); }, 20);
    printf("REPACK %.1f GB/s out (%.2f ms per 64MB out)\n", ((size_t)NB*32*2)/(ms/1000.0)/1e9, ms);
    // (4) FP64 gemm 384^3 grade + rate
    int n = 384;
    std::vector<double> hA((size_t)n*n), hB((size_t)n*n);
    srand(3); for (auto& v : hA) v = rand()/(double)RAND_MAX - 0.5; for (auto& v : hB) v = rand()/(double)RAND_MAX - 0.5;
    double *dA,*dB,*dC; HK(hipMalloc(&dA, n*n*8)); HK(hipMalloc(&dB, n*n*8)); HK(hipMalloc(&dC, n*n*8));
    HK(hipMemcpy(dA, hA.data(), n*n*8, hipMemcpyHostToDevice)); HK(hipMemcpy(dB, hB.data(), n*n*8, hipMemcpyHostToDevice));
    dim3 gr(n/16+1, n/16+1), bl(16,16);
    ms = timeit([&]{ gemm_f64<<<gr, bl>>>(dA, dB, dC, n); }, 10);
    std::vector<double> hC((size_t)n*n); HK(hipMemcpy(hC.data(), dC, n*n*8, hipMemcpyDeviceToHost));
    double num=0, den=0;
    for (int r=0;r<n;r+=37) for (int c=0;c<n;c+=29){ double ref=0; for (int k=0;k<n;k++) ref += hA[(size_t)r*n+k]*hB[(size_t)k*n+c];
        double d = hC[(size_t)r*n+c]-ref; num += d*d; den += ref*ref; }
    printf("FP64_GEMM rel=%.3e %.2f GFLOPS %s\n", sqrt(num/den), 2.0*n*n*n/(ms/1000.0)/1e9, (sqrt(num/den)<1e-12)?"PASS":"FAIL");
    return 0;
}
"""
open(f"{D}/igpu_roles.cpp", "w").write(CPP)
for arch, name in [("gfx1036", "igpu"), ("gfx1201", "d9070")]:
    rc, o = run(f"cd {D} && /opt/rocm/bin/hipcc -O3 --offload-arch={arch} igpu_roles.cpp -o roles_{name} 2>&1 | grep -E 'error' | head -5; test -x roles_{name} && echo BUILD_OK_{name}")
    out(f"== build {name}: {o.strip()[-200:]}")
# enumerate first (system rocm, no override): find the iGPU index + the 9070 index
rc, o = run(f"{D}/roles_d9070 0 2>&1 | grep -E 'DEV|USING' | head -6", timeout=300, env={"HIP_VISIBLE_DEVICES": ""})
out("== enumeration"); out(o[-600:])
# CPU baselines via torch (gather + repack)
CPU = textwrap.dedent("""
    import torch, time
    torch.set_num_threads(8)
    tab = torch.randn(151936, 2048, dtype=torch.float16)
    idx = torch.arange(128) * 1237 % 151936
    for _ in range(200): _ = tab[idx]
    t0 = time.perf_counter()
    for _ in range(2000): _ = tab[idx]
    dt = (time.perf_counter() - t0) / 2000
    print(f"CPU GATHER {dt*1e6:.1f} us per 128-row lookup")
    blk = torch.randint(0, 255, (1<<20, 34), dtype=torch.uint8)
    def repack():
        sc = blk[:, :2].view(torch.float16).float()
        q = blk[:, 2:].view(torch.int8).float()
        return (q * sc)
    _ = repack()
    t0 = time.perf_counter()
    for _ in range(20): _ = repack()
    dt = (time.perf_counter() - t0) / 20
    print(f"CPU REPACK {64/(dt)/1000:.1f} GB/s out ({dt*1000:.1f} ms per 64MB out)")
""")
open("/tmp/e_cpu.py", "w").write(CPU)
rc, o = run(f"{VENV} /tmp/e_cpu.py 2>&1 | grep -E 'CPU' | head -4", timeout=900)
out("== CPU baselines"); out(o[-400:])
out("E1 (builds + enumeration + CPU baselines) DONE — device runs follow in E2")
