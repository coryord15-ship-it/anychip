import subprocess, threading, time, os, sys, json, ctypes

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "wave4-results-g2b"); os.makedirs(OUT, exist_ok=True)
WORK = os.path.join(HOME, "wave4", "g2"); os.makedirs(WORK, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), row), flush=True)

def sh(cmd, t=120):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t).stdout.strip()
    except Exception as e:
        return f"ERR {e}"

emit({'phase': 'claims_amdsmi', 'static': sh('/opt/rocm/bin/amd-smi static 2>/dev/null | head -80', 60),
      'clocks': sh('/opt/rocm/bin/amd-smi metric --clock 2>/dev/null | head -40', 60)})

# ---- p14 fixed: c_size_t argtypes ----
hip = ctypes.CDLL('/opt/rocm/lib/libamdhip64.so')
hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
hip.hipMalloc.restype = ctypes.c_int
hip.hipFree.argtypes = [ctypes.c_void_p]
cnt = ctypes.c_int()
hip.hipGetDeviceCount(ctypes.byref(cnt))
emit({'phase': 'hip_device_count', 'count': cnt.value})
for i in range(cnt.value):
    hip.hipSetDevice(i)
    namebuf = ctypes.create_string_buffer(256)
    hip.hipDeviceGetName(namebuf, 256, i)
    name = namebuf.value.decode()
    free_b, tot_b = ctypes.c_size_t(), ctypes.c_size_t()
    hip.hipMemGetInfo(ctypes.byref(free_b), ctypes.byref(tot_b))
    def try_alloc(gib):
        ptr = ctypes.c_void_p()
        rc = hip.hipMalloc(ctypes.byref(ptr), int(gib * 2**30))
        if rc == 0:
            hip.hipFree(ptr); return True
        hip.hipGetLastError()
        return False
    best = 0.0; g = 1.0
    while g <= 64 and try_alloc(g):
        best = g; g *= 2
    lo_b, hi_b = best, min(g, 64.0)
    while hi_b - lo_b > 0.25:
        mid = (lo_b + hi_b) / 2
        if try_alloc(mid): lo_b = mid
        else: hi_b = mid
    emit({'phase': 'p14', 'device': i, 'name': name,
          'meminfo_total_gib': round(tot_b.value / 2**30, 2),
          'largest_single_alloc_gib': round(lo_b, 2)})

# ---- p28 for 5700 + iGPU via a HIP C++ probe (torch segfaults on the 5700) ----
BW_CPP = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
__global__ void copyK(const float4* a, float4* b, long n){
 long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
 long stride = (long)gridDim.x * blockDim.x;
 for(long j = i; j < n; j += stride) b[j] = a[j];
}
__global__ void writeK(float4* b, long n, float v){
 long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
 long stride = (long)gridDim.x * blockDim.x;
 for(long j = i; j < n; j += stride) b[j] = make_float4(v, v, v, v);
}
int main(int argc, char** argv){
 int dev = atoi(argv[1]);
 hipSetDevice(dev);
 hipDeviceProp_t p; hipGetDeviceProperties(&p, dev);
 long N = 64L * 1024 * 1024; // float4 count = 1 GiB
 float4 *a = nullptr, *b = nullptr;
 if(hipMalloc(&a, N * 16) || hipMalloc(&b, N * 16)){ printf("{\"dev\":%d,\"name\":\"%s\",\"error\":\"malloc\"}\n", dev, p.name); return 0; }
 hipEvent_t s, e; hipEventCreate(&s); hipEventCreate(&e);
 auto timeit = [&](auto fn){
   for(int i = 0; i < 3; i++) fn();
   hipDeviceSynchronize();
   std::vector<float> ts;
   for(int i = 0; i < 11; i++){ hipEventRecord(s); fn(); hipEventRecord(e); hipDeviceSynchronize();
     float t; hipEventElapsedTime(&t, s, e); ts.push_back(t); }
   std::sort(ts.begin(), ts.end()); return ts[ts.size() / 2];
 };
 double bytes = (double)N * 16;
 float tc = timeit([&]{ copyK<<<2048, 256>>>(a, b, N); });
 float tw = timeit([&]{ writeK<<<2048, 256>>>(b, N, 1.0f); });
 printf("{\"dev\":%d,\"name\":\"%s\",\"total_mb\":%zu,\"copy_gbs\":%.1f,\"write_gbs\":%.1f}\n",
        dev, p.name, p.totalGlobalMem >> 20, 2 * bytes / (tc / 1e3) / 1e9, bytes / (tw / 1e3) / 1e9);
 hipFree(a); hipFree(b);
 return 0;
}
'''
open(WORK + '/bw.cpp', 'w').write(BW_CPP)
rc = sh("/opt/rocm/bin/hipcc -O2 -o %s/bw %s/bw.cpp" % (WORK, WORK))
emit({'phase': 'bw_compile', 'rc': rc})
if rc == 0:
    for d in range(cnt.value):
        out = sh(f"{WORK}/bw {d}", 120)
        for line in out.splitlines():
            if line.startswith('{'):
                emit({'phase': 'p28hip', **json.loads(line)})

# ---- p20 launch overhead via torch on device 0 ----
TORCH_PART = r'''
import torch, time, json
def emit(row): print("ROWJSON " + json.dumps(row), flush=True)
torch.cuda.set_device(0)
x = torch.zeros(1, device=0)
a16 = torch.zeros(16, 3, device=0); b16 = torch.zeros(3, 1, device=0)
for label, fn in (('add_1elem', lambda: x.add_(1.0)), ('mm_1x1', lambda: torch.mm(a16[:1, :1], b16[:1, :1])),
                  ('mm_16x1x3', lambda: torch.mm(a16, b16))):
    for N in (100, 10000):
        for _ in range(50): fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N): fn()
        enqueue_us = (time.perf_counter() - t0) / N * 1e6
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N):
            fn(); torch.cuda.synchronize()
        sync_us = (time.perf_counter() - t0) / N * 1e6
        emit({'phase': 'p20', 'op': label, 'n': N, 'enqueue_us_per_launch': round(enqueue_us, 2),
              'sync_us_per_launch': round(sync_us, 2)})
# queue-depth: how far ahead can the CPU run before the queue throttles enqueue?
fn = lambda: x.add_(1.0)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(100000): fn()
enq = (time.perf_counter() - t0) / 100000 * 1e6
t1 = time.perf_counter(); torch.cuda.synchronize(); drain = time.perf_counter() - t1
emit({'phase': 'p20', 'op': 'add_1elem_x100k', 'enqueue_us_per_launch': round(enq, 2), 'drain_s': round(drain, 3)})
print("TORCH_PART_DONE", flush=True)
'''
tp = os.path.join(WORK, 'g2b_torch.py')
open(tp, 'w').write(TORCH_PART)
pr = subprocess.Popen([os.path.expanduser('~/torch211-venv/bin/python'), tp],
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in pr.stdout:
    line = line.rstrip()
    if line.startswith('ROWJSON '): emit(json.loads(line[8:]))
    else: print('[torch] ' + line, flush=True)
pr.wait()
emit({'phase': 'torch_part_exit', 'rc': pr.returncode})
jf.close()
print('G2B DONE', flush=True)
_stop = True
