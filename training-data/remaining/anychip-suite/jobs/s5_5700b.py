#!/usr/bin/env python3
"""Battery session 5 — 5700 XT legs on the WORKING emulated
vehicles (torch 2.11 has no gfx1010 kernels at all — even tensor
fill faults; that absence is itself the #1918 headline):
(1) HIP hand kernels on gfx1010 (conversion LUT vs arithmetic,
    FP8-emulated GEMM vs FP32, scalar vs packed, shuffle dot,
    occupancy) — legs #1877 #1878 #1907 #1909 #1910 #1924;
(2) sustained emulated GEMM with hwmon8 power/clocks — #1904
    #1905 (5700 arms);
(3) llama.cpp build-s5 on ROCm1 — #1891 #1892 arms.
Fix state re-verified. Board/suite records only."""
import json, os, subprocess, time
OUT = os.path.expanduser("~/battery-out")
RESF = os.path.join(OUT, "s5_5700b.json")
W = "/tmp/s5700b"; os.makedirs(W, exist_ok=True)
res = {"boundary": {"device": "RX 5700 XT gfx1010 card2 PCI 0000:07:00.0 hwmon8",
                    "vehicles": "HIP hand kernels (hipcc gfx1010) + llama.cpp build-s5 ROCm1",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def save():
    with open(RESF, 'w') as f: json.dump(res, f, indent=1)
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True); save()
def sh(cmd, timeout=300, cwd=None):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd or W)
        return r.returncode, (r.stdout + r.stderr)
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
fx = {}
for fn in ("0000:03:00.0", "0000:03:00.1", "0000:07:00.0", "0000:07:00.1"):
    rc, out = sh(f"cat /sys/bus/pci/devices/{fn}/power/control")
    fx[fn] = out.strip()
res['fix_state_power_control'] = fx
beat(f"fix state: {fx}")
HW8 = "/sys/class/hwmon/hwmon8"
def rd(p):
    try:
        with open(p) as f: return int(f.read().strip())
    except Exception: return None
def sclk8():
    v = rd(f"{HW8}/freq1_input"); return v / 1e6 if v else None
def pow8():
    v = rd(f"{HW8}/power1_average"); return v / 1e6 if v else None

CPP = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <math.h>
// E4M3FN decode via arithmetic (branchless-ish)
__device__ float dec_arith(unsigned char c) {
    int s = (c & 0x80) ? -1 : 1, e = (c >> 3) & 0xF, m = c & 0x7;
    if (e == 0xF && m == 0x7) return NAN;
    if (e == 0) return s * (m / 8.0f) * 0.015625f;
    return s * (1.0f + m / 8.0f) * ldexpf(1.0f, e - 7);
}
__device__ float dec_e5_arith(unsigned char c) {
    int s = (c & 0x80) ? -1 : 1, e = (c >> 2) & 0x1F, m = c & 0x3;
    if (e == 0x1F) return m ? NAN : s * INFINITY;
    if (e == 0) return s * (m / 4.0f) * ldexpf(1.0f, -14);
    return s * (1.0f + m / 4.0f) * ldexpf(1.0f, e - 15);
}
// conversion kernels: float -> e4m3 code (arithmetic RNE via
// round-to-nearest on the ladder is approximated by the cast
// through decode-compare; here: nearest-code by construction
// using the standard trick of adding the ladder midpoint is long;
// for THROUGHPUT comparison we use the same decode-side cost both
// arms: decode e4m3 (LUT) vs decode e4m3 (arith) vs decode e5m2.
__global__ void dec_lut(const unsigned char* in, float* out, const float* lut, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n) out[i] = lut[in[i]];
}
__global__ void dec_a4(const unsigned char* in, float* out, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n) out[i] = dec_arith(in[i]);
}
__global__ void dec_a5(const unsigned char* in, float* out, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n) out[i] = dec_e5_arith(in[i]);
}
__global__ void dec_lut4(const unsigned int* in, float4* out, const float* lut, long n4) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n4) {
        unsigned int w = in[i];
        out[i] = make_float4(lut[w & 0xFF], lut[(w >> 8) & 0xFF],
                             lut[(w >> 16) & 0xFF], lut[(w >> 24) & 0xFF]);
    }
}
// emulated FP8 GEMM: A,B are e4m3 codes; decode in-kernel; FP32 acc
__global__ void gemm_emul(const unsigned char* A, const unsigned char* B,
                          const float* lut, float* C, int M, int N, int K) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += lut[A[m * K + k]] * lut[B[k * N + n]];
    C[m * N + n] = acc;
}
// FP32 GEMM (same structure) as the no-emulation baseline
__global__ void gemm_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += A[m * K + k] * B[k * N + n];
    C[m * N + n] = acc;
}
// dot products: scalar per-thread vs wavefront shuffle reduction
__global__ void dot_scalar(const unsigned char* a, const unsigned char* b,
                           const float* lut, float* out, int K) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += lut[a[k]] * lut[b[k]];
    if (t == 0) out[0] = acc;
}
__global__ void dot_shuffle(const unsigned char* a, const unsigned char* b,
                            const float* lut, float* out, int K) {
    int lane = threadIdx.x & 63;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 64) acc += lut[a[k]] * lut[b[k]];
    for (int off = 32; off > 0; off >>= 1)
        acc += __shfl_down(acc, off, 64);
    if (lane == 0) out[0] = acc;
}
int main(int argc, char** argv) {
    hipSetDevice(0); // ROCR_VISIBLE_DEVICES=1 -> the 5700
    hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
    printf("DEV %s\n", p.name);
    // LUT
    float lut_h[256];
    for (int c = 0; c < 256; c++) {
        int s = (c & 0x80) ? -1 : 1, e = (c >> 3) & 0xF, m = c & 0x7;
        if (e == 0xF && m == 0x7) lut_h[c] = NAN;
        else if (e == 0) lut_h[c] = s * (m / 8.0f) * 0.015625f;
        else lut_h[c] = s * (1.0f + m / 8.0f) * ldexpf(1.0f, e - 7);
    }
    float* lut; hipMalloc(&lut, 256 * 4);
    hipMemcpy(lut, lut_h, 256 * 4, hipMemcpyHostToDevice);
    const long NC = 1 << 26;
    unsigned char* codes; float* fvals;
    hipMalloc(&codes, NC); hipMalloc(&fvals, NC * 4);
    hipMemset(codes, 0x2A, NC);
    auto timeit = [&](const char* name, auto launch, long elems) {
        hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
        launch(); hipDeviceSynchronize();
        hipEventRecord(a);
        for (int i = 0; i < 20; i++) launch();
        hipEventRecord(b); hipDeviceSynchronize();
        float ms; hipEventElapsedTime(&ms, a, b);
        printf("TIME %s %.3f ms %.1f Melem/s\n", name, ms / 20,
               elems / (ms / 20) / 1e3);
    };
    timeit("dec_lut", [&]{ dec_lut<<<(NC + 255) / 256, 256>>>(codes, fvals, lut, NC); }, NC);
    timeit("dec_arith_e4m3", [&]{ dec_a4<<<(NC + 255) / 256, 256>>>(codes, fvals, NC); }, NC);
    timeit("dec_arith_e5m2", [&]{ dec_a5<<<(NC + 255) / 256, 256>>>(codes, fvals, NC); }, NC);
    timeit("dec_lut_packed4", [&]{ dec_lut4<<<(NC / 4 + 255) / 256, 256>>>((unsigned int*)codes, (float4*)fvals, lut, NC / 4); }, NC);
    // occupancy / registers for the convert kernel
    hipFuncAttributes attr;
    hipFuncGetAttributes(&attr, (const void*)dec_lut);
    int blocks = 0;
    hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, (const void*)dec_lut, 256, 0);
    printf("OCC dec_lut regs=%d blocks_per_sm=%d\n", attr.numRegs, blocks);
    hipFuncGetAttributes(&attr, (const void*)gemm_emul);
    blocks = 0;
    hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, (const void*)gemm_emul, 256, 0);
    printf("OCC gemm_emul regs=%d blocks_per_sm=%d\n", attr.numRegs, blocks);
    // GEMMs at 1024^3 and 2048^3
    for (int S : {1024, 2048}) {
        int M = S, N = S, K = S;
        unsigned char *dA, *dB; float *dC, *fA, *fB;
        hipMalloc(&dA, (long)M * K); hipMalloc(&dB, (long)K * N);
        hipMalloc(&dC, (long)M * N * 4);
        hipMalloc(&fA, (long)M * K * 4); hipMalloc(&fB, (long)K * N * 4);
        hipMemset(dA, 0x2A, (long)M * K); hipMemset(dB, 0x31, (long)K * N);
        hipMemset(fA, 0x3C, (long)M * K * 4); hipMemset(fB, 0x3C, (long)K * N * 4);
        dim3 grid(N / 16, M / 16), blk(16, 16);
        hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
        gemm_emul<<<grid, blk>>>(dA, dB, lut, dC, M, N, K);
        hipDeviceSynchronize();
        hipEventRecord(a);
        for (int i = 0; i < 5; i++) gemm_emul<<<grid, blk>>>(dA, dB, lut, dC, M, N, K);
        hipEventRecord(b); hipDeviceSynchronize();
        float ms; hipEventElapsedTime(&ms, a, b);
        printf("GEMM emul %d %.3f ms %.2f TF\n", S, ms / 5, 2.0 * M * N * K / (ms / 5) / 1e9);
        gemm_f32<<<grid, blk>>>(fA, fB, dC, M, N, K);
        hipDeviceSynchronize();
        hipEventRecord(a);
        for (int i = 0; i < 5; i++) gemm_f32<<<grid, blk>>>(fA, fB, dC, M, N, K);
        hipEventRecord(b); hipDeviceSynchronize();
        hipEventElapsedTime(&ms, a, b);
        printf("GEMM f32 %d %.3f ms %.2f TF\n", S, ms / 5, 2.0 * M * N * K / (ms / 5) / 1e9);
        hipFree(dA); hipFree(dB); hipFree(dC); hipFree(fA); hipFree(fB);
    }
    // dot products K=1M
    const int KD = 1 << 20;
    float* dout; hipMalloc(&dout, 4);
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    dot_scalar<<<1, 1>>>(codes, codes, lut, dout, KD);
    hipDeviceSynchronize();
    hipEventRecord(a);
    for (int i = 0; i < 10; i++) dot_scalar<<<1, 1>>>(codes, codes, lut, dout, KD);
    hipEventRecord(b); hipDeviceSynchronize();
    float ms; hipEventElapsedTime(&ms, a, b);
    printf("DOT scalar %.3f ms %.1f Mmac/s\n", ms / 10, KD / (ms / 10) / 1e3);
    dot_shuffle<<<1, 64>>>(codes, codes, lut, dout, KD);
    hipDeviceSynchronize();
    hipEventRecord(a);
    for (int i = 0; i < 10; i++) dot_shuffle<<<1, 64>>>(codes, codes, lut, dout, KD);
    hipEventRecord(b); hipDeviceSynchronize();
    hipEventElapsedTime(&ms, a, b);
    printf("DOT shuffle %.3f ms %.1f Mmac/s\n", ms / 10, KD / (ms / 10) / 1e3);
    printf("ALLDONE\n");
    return 0;
}
"""
with open(os.path.join(W, 'emu5700.cpp'), 'w') as f:
    f.write(CPP)
rc, out = sh("/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1010 -o emu5700 emu5700.cpp > build.log 2>&1; echo rc=$?; tail -3 build.log")
res['hip_build'] = out[-300:]
beat(f"hip build: {out.strip()[-120:]}")
if 'rc=0' in out:
    rc, out = sh("ROCR_VISIBLE_DEVICES=1 ./emu5700", timeout=600)
    res['hip_run'] = out[-2200:]
    beat(f"hip run rc={rc}")
    for line in out.splitlines():
        if line.startswith(('TIME', 'OCC', 'GEMM', 'DOT', 'DEV')):
            beat("  " + line)

# sustained emulated GEMM for #1904/#1905 (5700 arms): reuse the
# binary? simpler: 45 s of repeated 1024^3 emul GEMM via a loop
# flag is not built in; use llama-bench ROCm1 below as the
# sustained vehicle and sample power/clocks during it.
BIN = os.path.expanduser("~/wave4-llama/src/build-s5/bin")
GGUF = os.path.join(OUT, "s5", "fp8_test.gguf")
import threading
samples = {'pow': [], 'sclk': []}
stop_flag = [False]
def sampler():
    while not stop_flag[0]:
        p, s = pow8(), sclk8()
        if p: samples['pow'].append(p)
        if s: samples['sclk'].append(s)
        time.sleep(1.0)
th = threading.Thread(target=sampler); th.start()
rc, out = sh(f"{BIN}/llama-bench -m {GGUF} -ngl 99 -p 512 -n 128 -r 8 --device ROCm1 2>&1 | tail -6",
             timeout=600)
stop_flag[0] = True; th.join()
res['llama_bench_rocm1'] = {'rc': rc, 'out': out[-800:],
                            'pow_med_w': float(sorted(samples['pow'])[len(samples['pow']) // 2]) if samples['pow'] else None,
                            'sclk_samples': samples['sclk']}
beat(f"llama-bench ROCm1 rc={rc}")
rc, out = sh(f"{BIN}/llama-perplexity -m {GGUF} -f {os.path.join(OUT, 's5', 'ppl_text.txt')} "
             f"-c 512 --chunks 6 -ngl 99 --device ROCm1 2>&1 | tail -4", timeout=900)
res['llama_ppl_rocm1'] = {'rc': rc, 'out': out[-400:]}
beat(f"llama ppl ROCm1 rc={rc}")
save()
beat("5700b complete")
