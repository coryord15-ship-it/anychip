import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""WHY W16 build+run: fp32 global atomicAdd throughput vs contention,
separated from any GEMM; plus the #321 epilogue volume costed both
ways (contended atomics vs staged deterministic reduction)."""
import subprocess, time, json, os
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
SRC = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
__global__ void atomic_kernel(float* dst, int naddr, int adds_per_thread) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int a = tid % naddr;
    for (int i = 0; i < adds_per_thread; i++) atomicAdd(&dst[a], 1.0f);
}
__global__ void staged_write(float* ws, int adds_per_thread) {
    // deterministic leg part 1: each thread writes its partial to its own slot
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.f;
    for (int i = 0; i < adds_per_thread; i++) acc += 1.0f;
    ws[tid] = acc;
}
__global__ void staged_reduce(const float* ws, float* out, int n, int parts) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float acc = 0.f;
    for (int p = 0; p < parts; p++) acc += ws[tid + p * n];
    out[tid] = acc;
}
static double timeit(void (*fn)(void*), void* ctx, int reps) {
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    fn(ctx); hipDeviceSynchronize();
    hipEventRecord(a);
    for (int i = 0; i < reps; i++) fn(ctx);
    hipEventRecord(b); hipDeviceSynchronize();
    float ms; hipEventElapsedTime(&ms, a, b);
    return ms / reps;
}
struct Ctx { float* d; float* w; float* o; int naddr; int nthreads; int apt; int n; int parts; };
static void run_atomic(void* p) { Ctx* c = (Ctx*)p; atomic_kernel<<<c->nthreads / 256, 256>>>(c->d, c->naddr, c->apt); }
static void run_staged(void* p) { Ctx* c = (Ctx*)p; staged_write<<<c->nthreads / 256, 256>>>(c->w, c->apt); staged_reduce<<< (c->n + 255) / 256, 256>>>(c->w, c->o, c->n, c->parts); }
int main() {
    // #321 epilogue volume: 1024x1024 outputs x 16 split-K partials = 16.7M atomic adds
    const int TOTAL_THREADS = 1 << 20;         // 1,048,576 threads
    const int APT = 16;                        // adds per thread -> 16.7M adds
    float *dst, *ws, *out;
    hipMalloc(&dst, 1 << 20); hipMalloc(&ws, TOTAL_THREADS * 4); hipMalloc(&out, 1 << 22);
    Ctx c{dst, ws, out, 1, TOTAL_THREADS, APT, 1024 * 1024, 16};
    int addrs[] = {1, 16, 256, 4096, 65536, 1048576};
    for (int na : addrs) {
        hipMemset(dst, 0, 1 << 20);
        c.naddr = na;
        double ms = timeit(run_atomic, &c, 20);
        double gadds = (double)TOTAL_THREADS * APT / (ms / 1000.0) / 1e9;
        printf("ATOMIC naddr=%d ms=%.4f Gadds/s=%.2f\n", na, ms, gadds); fflush(stdout);
    }
    double ms = timeit(run_staged, &c, 20);
    printf("STAGED ms=%.4f (write partials + tree reduce, same 16.7M contributions)\n", ms); fflush(stdout);
    // uncontended plain global adds for reference (no atomicity): reuse staged_write only
    struct L { static void f(void* p) { Ctx* c = (Ctx*)p; staged_write<<<c->nthreads / 256, 256>>>(c->w, c->apt); } };
    double ms2 = timeit(L::f, &c, 20);
    printf("PLAINACC ms=%.4f (register accumulate + one write per thread)\n", ms2); fflush(stdout);
    return 0;
}
'''
os.makedirs(os.path.expanduser('~/why-phase/w16'), exist_ok=True)
open(os.path.expanduser('~/why-phase/w16/atomic_bench.hip'), 'w').write(SRC)
r = subprocess.run('cd ~/why-phase/w16 && /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 atomic_bench.hip -o atomic_bench 2> build.log; echo RC=$?; tail -3 build.log',
                   shell=True, capture_output=True, text=True)
hb('build: ' + (r.stdout + r.stderr)[-300:])
r = subprocess.run('cd ~/why-phase/w16 && ./atomic_bench', shell=True, capture_output=True, text=True, timeout=600)
hb('run: ' + r.stdout[-1200:] + r.stderr[-200:])
res = {'raw': r.stdout}
with open(os.path.expanduser('~/fp8-2000-run-out/why2_w16.json'), 'w') as fh: json.dump(res, fh, indent=1)
hb('WROTE why2_w16.json')
print('DONE')
