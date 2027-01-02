import subprocess, threading, time, os, sys, json

_stop = False
def heartbeat():
    t0 = time.time()
    while not _stop:
        time.sleep(30); print(f"[hb {int(time.time()-t0)}s]", flush=True)
threading.Thread(target=heartbeat, daemon=True).start()

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "wave4-results-rerun5700"); os.makedirs(OUT, exist_ok=True)
WORK = os.path.join(HOME, "wave4", "rerun5700"); os.makedirs(WORK, exist_ok=True)
jf = open(OUT + '/results.jsonl', 'w')
def emit(row):
    jf.write(json.dumps(row) + '\n'); jf.flush()
    print('[%s] %s' % (time.strftime('%H:%M:%S'), row), flush=True)

def sh(cmd, t=180, env=None):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t, env=env)
        return r.returncode, (r.stdout + r.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"

# ---- fix state: verify (and set if needed) on BOTH 5700 XT PCI functions ----
def read_ctrl(f):
    rc, out = sh(f"cat /sys/bus/pci/devices/{f}/power/control")
    return out
fix = {}
for f in ("0000:07:00.0", "0000:07:00.1"):
    before = read_ctrl(f)
    if before != "on":
        sh(f"echo on | sudo -n tee /sys/bus/pci/devices/{f}/power/control >/dev/null")
    after = read_ctrl(f)
    fix[f] = {"before": before, "after": after}
emit({'phase': 'fix_state_5700', **fix})

# ---- route assets recon ----
rc, out = sh("ls ~/rocblas-gfx1010-install/lib/ 2>/dev/null | head; echo ---; ls ~/stage5-fp16-out2/library/gfx1010/; echo ---; ls ~/hipblaslt-gfx1010-install/lib/*.so* | head")
emit({'phase': 'route_assets', 'listing': out})

CPP = r'''
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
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

int main(){
 int cnt = 0; hipGetDeviceCount(&cnt);
 int sel = -1; hipDeviceProp_t sp;
 for(int i = 0; i < cnt; i++){
   hipDeviceProp_t p; hipGetDeviceProperties(&p, i);
   printf("{\"phase\":\"device\",\"index\":%d,\"name\":\"%s\",\"arch\":\"%s\",\"total_mb\":%zu}\n",
          i, p.name, p.gcnArchName, (size_t)(p.totalGlobalMem >> 20)); fflush(stdout);
   if(strstr(p.name, "5700")){ sel = i; sp = p; }
 }
 if(sel < 0){ printf("{\"phase\":\"fatal\",\"error\":\"no device with 5700 in name\"}\n"); return 3; }
 if(!strstr(sp.gcnArchName, "gfx1010")){ printf("{\"phase\":\"fatal\",\"error\":\"selected device arch is not gfx1010\"}\n"); return 3; }
 hipSetDevice(sel);
 printf("{\"phase\":\"selected\",\"index\":%d,\"name\":\"%s\",\"arch\":\"%s\"}\n", sel, sp.name, sp.gcnArchName); fflush(stdout);

 // ---- route proof: rocBLAS handle through our published library (ROCBLAS_LIB_PATH env) ----
 rocblas_handle handle = nullptr;
 rocblas_status st = rocblas_create_handle(&handle);
 printf("{\"phase\":\"rocblas_handle\",\"status\":%d}\n", (int)st); fflush(stdout);
 if(st != rocblas_status_success){ printf("{\"phase\":\"fatal\",\"error\":\"rocblas_create_handle failed - STOP, no fallback\"}\n"); return 4; }
 hipblasLtHandle_t lt = nullptr;
 hipblasStatus_t lst = hipblasLtCreate(&lt);
 printf("{\"phase\":\"hipblaslt_handle_seed\",\"status\":%d}\n", (int)lst); fflush(stdout);

 // informational: tiny FP32 GEMM through the rocBLAS handle (recorded either way; gate is handle creation)
 {
   const int M = 64, N = 64, K = 64;
   float *dA=nullptr,*dB=nullptr,*dC=nullptr;
   hipMalloc(&dA, (size_t)M*K*4); hipMalloc(&dB, (size_t)K*N*4); hipMalloc(&dC, (size_t)M*N*4);
   hipMemset(dA, 0, (size_t)M*K*4); hipMemset(dB, 0, (size_t)K*N*4); hipMemset(dC, 0, (size_t)M*N*4);
   float alpha = 1.0f, beta = 0.0f;
   rocblas_status gst = rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none,
                                      M, N, K, &alpha, dA, M, dB, K, &beta, dC, M);
   hipError_t serr = hipDeviceSynchronize();
   printf("{\"phase\":\"rocblas_sgemm_probe\",\"gemm_status\":%d,\"sync_err\":%d}\n", (int)gst, (int)serr); fflush(stdout);
   hipFree(dA); hipFree(dB); hipFree(dC);
   if(serr != hipSuccess) hipGetLastError();
 }

 // ---- #28 bandwidth legs: same probe patterns as job_g2b (copy + write, 1 GiB float4 buffers) ----
 long N4 = 64L * 1024 * 1024;
 float4 *a = nullptr, *b = nullptr;
 if(hipMalloc(&a, N4 * 16) || hipMalloc(&b, N4 * 16)){ printf("{\"phase\":\"fatal\",\"error\":\"bw malloc\"}\n"); return 5; }
 hipEvent_t s, e; hipEventCreate(&s); hipEventCreate(&e);
 auto timeit = [&](auto fn){
   for(int i = 0; i < 3; i++) fn();
   hipDeviceSynchronize();
   std::vector<float> ts;
   for(int i = 0; i < 11; i++){ hipEventRecord(s); fn(); hipEventRecord(e); hipDeviceSynchronize();
     float t; hipEventElapsedTime(&t, s, e); ts.push_back(t); }
   std::sort(ts.begin(), ts.end()); return ts[ts.size() / 2];
 };
 double bytes = (double)N4 * 16;
 float tc = timeit([&]{ copyK<<<2048, 256>>>(a, b, N4); });
 float tw = timeit([&]{ writeK<<<2048, 256>>>(b, N4, 1.0f); });
 printf("{\"phase\":\"p28_rerun\",\"name\":\"%s\",\"total_mb\":%zu,\"copy_gbs\":%.1f,\"write_gbs\":%.1f}\n",
        sp.name, (size_t)(sp.totalGlobalMem >> 20), 2 * bytes / (tc / 1e3) / 1e9, bytes / (tw / 1e3) / 1e9); fflush(stdout);
 hipFree(a); hipFree(b);
 hipDeviceSynchronize();

 // ---- #14 allocation leg: job_g2b's fixed binary search, native size_t (in-process, after handle) ----
 size_t free_b = 0, tot_b = 0;
 hipMemGetInfo(&free_b, &tot_b);
 auto try_alloc = [&](double gib){
   void* ptr = nullptr;
   hipError_t rc = hipMalloc(&ptr, (size_t)(gib * 1099511627776.0 / 1024.0));
   if(rc == hipSuccess){ hipFree(ptr); return true; }
   hipGetLastError(); return false;
 };
 double best = 0.0, g = 1.0;
 while(g <= 64 && try_alloc(g)){ best = g; g *= 2; }
 double lo_b = best, hi_b = std::min(g, 64.0);
 while(hi_b - lo_b > 0.25){
   double mid = (lo_b + hi_b) / 2;
   if(try_alloc(mid)) lo_b = mid; else hi_b = mid;
 }
 printf("{\"phase\":\"p14_rerun\",\"name\":\"%s\",\"meminfo_total_gib\":%.2f,\"largest_single_alloc_gib\":%.2f}\n",
        sp.name, tot_b / 1073741824.0, lo_b); fflush(stdout);

 if(lt) hipblasLtDestroy(lt);
 rocblas_destroy_handle(handle);
 printf("{\"phase\":\"done\"}\n"); fflush(stdout);
 return 0;
}
'''
open(WORK + '/rerun.cpp', 'w').write(CPP)

SEED_LIB = HOME + "/hipblaslt-gfx1010-install/lib"
ROC_LIB = HOME + "/rocblas-gfx1010-install/lib"
env = dict(os.environ)
env['LD_LIBRARY_PATH'] = f"{ROC_LIB}:{SEED_LIB}:/opt/rocm/lib:" + env.get('LD_LIBRARY_PATH', '')
env['ROCBLAS_LIB_PATH'] = HOME + "/stage5-fp16-out2/library"
env['HIPBLASLT_LIB_PATH'] = HOME + "/hipblaslt-gfx1010-install/lib/hipblaslt/library"
env['ROCBLAS_LAYER'] = '2'
emit({'phase': 'route_env', 'LD_LIBRARY_PATH': env['LD_LIBRARY_PATH'],
      'ROCBLAS_LIB_PATH': env['ROCBLAS_LIB_PATH'], 'HIPBLASLT_LIB_PATH': env['HIPBLASLT_LIB_PATH']})

rc, out = sh(f"/opt/rocm/bin/hipcc -O2 -I/opt/rocm/include -o {WORK}/rerun {WORK}/rerun.cpp "
             f"-L{ROC_LIB} -L{SEED_LIB} -L/opt/rocm/lib -lrocblas -lhipblaslt -lamdhip64", 300)
emit({'phase': 'compile', 'rc': rc, 'tail': out[-500:]})
if rc != 0:
    emit({'phase': 'fatal', 'error': 'compile failed'})
    jf.close(); print('RERUN5700 COMPILE FAILED', flush=True); _stop = True; sys.exit(0)

rc, out = sh(f"ldd {WORK}/rerun | grep -Ei 'rocblas|hipblaslt|amdhip'", 60, env=env)
emit({'phase': 'ldd_route', 'resolved': out})

pr = subprocess.Popen([WORK + '/rerun'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, bufsize=1, env=env)
rocblas_log_lines = []
for line in pr.stdout:
    line = line.rstrip()
    if line.startswith('{'):
        try: emit(json.loads(line))
        except Exception: print('[probe] ' + line, flush=True)
    elif 'rocblas' in line.lower() or 'tensile' in line.lower():
        rocblas_log_lines.append(line[:300])
    else:
        print('[probe] ' + line, flush=True)
pr.wait()
emit({'phase': 'probe_exit', 'rc': pr.returncode})
if rocblas_log_lines:
    emit({'phase': 'rocblas_layer_log_sample', 'lines': rocblas_log_lines[:12]})
jf.close()
print('RERUN5700 DONE rc=%d' % pr.returncode, flush=True)
_stop = True
