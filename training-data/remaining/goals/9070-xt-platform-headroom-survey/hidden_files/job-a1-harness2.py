#!/usr/bin/env python3
"""Survey A1 (fixed): B8-X2 GEMV on gfx1201 with the B4 bias-correction scheme.
v_dot4 on this stack computes UNSIGNED byte dots (fuzz-proven, job A1e), so:
weights pre-biased on host (byte XOR 0x80), activations biased at quantize time,
per-block correction S = P - 128*(Wsum+Xsum) - 524288 with int16 block sums.
Variants: dotbias (warp/row), dotbias_u2, byte-MAC (B1, correct reference).
FP64 anchor grades all. TENSILE_AUTO_GSU_ALGO=1. Clocks via sysfs pp_dpm_sclk
of the card at PCI 0000:03:00.0. Also: llvm-mc encoding check signed vs unsigned."""
import os, subprocess, threading, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/a1"
os.makedirs(D, exist_ok=True)
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=600, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

clocks = []
stop_clk = threading.Event()
def clk_sampler():
    card = None
    import glob
    for c in glob.glob("/sys/class/drm/card[0-9]*"):
        try:
            if "0000:03:00.0" in os.readlink(c + "/device"):
                card = c; break
        except Exception:
            pass
    if not card:
        return
    while not stop_clk.is_set():
        try:
            with open(card + "/device/pp_dpm_sclk") as f:
                for line in f:
                    if "*" in line:
                        clocks.append(int(line.split(":")[1].strip().split()[0].replace("Mhz", "")))
        except Exception:
            pass
        time.sleep(0.3)

hb("llvm-mc encoding check")
rc, o = run("MC=/opt/rocm/lib/llvm/bin/llvm-mc; "
            "echo 'v_dot4_i32_i8 v0, v1, v2, v0' | $MC -arch=amdgcn -mcpu=gfx1201 --show-encoding 2>&1; "
            "echo 'v_dot4_u32_u8 v0, v1, v2, v0' | $MC -arch=amdgcn -mcpu=gfx1201 --show-encoding 2>&1")
out(o)

HARNESS = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <string>
#include <fstream>
#define CK(x) do{ auto _e=(x); if(_e!=hipSuccess){ printf("HIP ERR %s @%d\n", hipGetErrorString(_e), __LINE__); exit(2);} }while(0)
#define BK(x) do{ auto _e=(x); if(_e!=HIPBLAS_STATUS_SUCCESS){ printf("HIPBLAS ERR %d @%d\n", (int)_e, __LINE__); exit(2);} }while(0)

struct __attribute__((packed)) Block { __half d; int8_t qs[32]; };
static_assert(sizeof(Block)==34, "block must be 34B");
struct __attribute__((packed)) BlockA { __half d; __half s; int8_t qs[32]; };
static_assert(sizeof(BlockA)==36, "q8_1 block must be 36B");
static __host__ __device__ inline float h2f(__half h){ return __half2float(h); }
static __host__ __device__ inline __half f2h(float f){ return __float2half(f); }

static void quantize_q81(const float* x, BlockA* out, int16_t* xsum, size_t nblocks){
  for(size_t b=0;b<nblocks;b++){
    const float* s = x + b*32;
    float mx = 0.f, sum = 0.f; for(int i=0;i<32;i++){ mx = fmaxf(mx, fabsf(s[i])); sum += s[i]; }
    float d = mx/127.f; out[b].d = f2h(d); out[b].s = f2h(sum);
    float dd = h2f(out[b].d);
    int qs = 0;
    for(int i=0;i<32;i++){
      int q = (dd>0)? (int)lrintf(s[i]/dd) : 0;
      q = q>127?127:(q<-127?-127:q);
      out[b].qs[i] = (int8_t)q; qs += q;
    }
    xsum[b] = (int16_t)qs;
  }
}
static std::vector<float> read_npy(const char* path, int& rows, int& cols){
  std::ifstream f(path, std::ios::binary);
  if(!f){ printf("NO FILE %s\n", path); exit(2); }
  char magic[6]; f.read(magic,6);
  uint8_t maj, min; f.read((char*)&maj,1); f.read((char*)&min,1);
  uint16_t hlen; f.read((char*)&hlen,2);
  std::vector<char> hdr(hlen); f.read(hdr.data(), hlen);
  std::string h(hdr.data(), hlen);
  auto sp = h.find("'shape':");
  auto lp = h.find('(', sp), rp = h.find(')', sp);
  std::string sh = h.substr(lp+1, rp-lp-1);
  rows = std::stoi(sh); auto cm = sh.find(',');
  cols = (cm==std::string::npos)? 1 : std::stoi(sh.substr(cm+1));
  std::vector<float> v((size_t)rows*cols);
  f.read((char*)v.data(), v.size()*4);
  return v;
}
static std::vector<char> read_bin(const char* path){
  std::ifstream f(path, std::ios::binary|std::ios::ate);
  if(!f){ printf("NO FILE %s\n", path); exit(2); }
  size_t n = f.tellg(); f.seekg(0);
  std::vector<char> v(n); f.read(v.data(), n); return v;
}

__device__ __forceinline__ int dp4a_mac(int a, int b, int c){
  int r = c;
  r += ((a<<24)>>24) * ((b<<24)>>24);
  r += (((a>>8)<<24)>>24) * (((b>>8)<<24)>>24);
  r += (((a>>16)<<24)>>24) * (((b>>16)<<24)>>24);
  r += (a>>24) * (b>>24);
  return r;
}
__device__ __forceinline__ int dp4a_u(int a, int b, int c){
  int r = c;
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(r));
  return r;
}

// GEMV with pre-biased operands + correction. Wb: biased weight blocks (qs^0x80).
// Xbw: biased activation words (nb*8 int32, qs^0x80). Wsum/Xsum: signed byte sums.
__global__ void gemv_dotbias(const Block* __restrict__ Wb, const int* __restrict__ Xbw,
                             const __half* __restrict__ Xd, const int16_t* __restrict__ Wsum,
                             const int16_t* __restrict__ Xsum,
                             float* __restrict__ Y, int K){
  int row = blockIdx.x * (blockDim.x/32) + (threadIdx.x/32);
  int lane = threadIdx.x % 32;
  int nb = K/32;
  float acc = 0.f;
  const Block* wrow = Wb + (size_t)row * nb;
  const int16_t* srow = Wsum + (size_t)row * nb;
  for(int b = lane; b < nb; b += 32){
    const Block& wb = wrow[b];
    int P = 0;
    #pragma unroll
    for(int j=0;j<8;j++){
      int wv; memcpy(&wv, wb.qs + 4*j, 4);
      P = dp4a_u(wv, Xbw[b*8+j], P);
    }
    int S = P - 128 * ((int)srow[b] + (int)Xsum[b]) - 524288;
    acc += h2f(wb.d) * h2f(Xd[b]) * (float)S;
  }
  #pragma unroll
  for(int off=16; off>0; off>>=1) acc += __shfl_xor(acc, off);
  if(lane==0) Y[row] = acc;
}

__global__ void gemv_mac(const Block* __restrict__ W, const BlockA* __restrict__ X,
                         float* __restrict__ Y, int K){
  int row = blockIdx.x * (blockDim.x/32) + (threadIdx.x/32);
  int lane = threadIdx.x % 32;
  int nb = K/32;
  float acc = 0.f;
  const Block* wrow = W + (size_t)row * nb;
  for(int b = lane; b < nb; b += 32){
    const Block& wb = wrow[b];
    const BlockA& xb = X[b];
    int sumi = 0;
    #pragma unroll
    for(int j=0;j<8;j++){
      int wv, xv; memcpy(&wv, wb.qs + 4*j, 4); memcpy(&xv, xb.qs + 4*j, 4);
      sumi = dp4a_mac(wv, xv, sumi);
    }
    acc += h2f(wb.d) * h2f(xb.d) * (float)sumi;
  }
  #pragma unroll
  for(int off=16; off>0; off>>=1) acc += __shfl_xor(acc, off);
  if(lane==0) Y[row] = acc;
}

static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }

int main(){
  CK(hipSetDevice(0));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("9070")==std::string::npos){ printf("ABORT: not the 9070\n"); return 3; }
  hipblasHandle_t hb; BK(hipblasCreate(&hb));
  struct T { const char* name; int M, K; };
  std::vector<T> ts = {{"q17",2048,2048},{"k17",256,2048},{"gate17",11008,2048},{"down17",2048,11008}};
  const char* B3 = "~/hip-kernel/b3";
  const int ROUNDS = 7, ITERS = 25;

  for(auto t : ts){
    int M = t.M, K = t.K, nb = K/32;
    char path[512];
    snprintf(path, 512, "%s/%s.b8x2.bin", B3, t.name);
    auto wbin = read_bin(path);
    const Block* Wq = (const Block*)wbin.data();
    // host: biased weights + weight block sums
    std::vector<char> wbbin = wbin;
    Block* Wb = (Block*)wbbin.data();
    std::vector<int16_t> Wsum((size_t)M*nb);
    for(size_t i=0;i<(size_t)M*nb;i++){
      int s = 0;
      for(int j=0;j<32;j++){ s += (int)Wq[i].qs[j]; Wb[i].qs[j] = (int8_t)(Wq[i].qs[j] ^ 0x80); }
      Wsum[i] = (int16_t)s;
    }
    snprintf(path, 512, "%s/%s.deq.f32.npy", B3, t.name);
    int rr, cc; auto Wdeq = read_npy(path, rr, cc);
    snprintf(path, 512, "%s/%s.wf16.bin", B3, t.name);
    auto wfbin = read_bin(path);
    std::vector<float> x(K);
    snprintf(path, 512, "%s/%s_x1.bin", B3, t.name);
    std::ifstream xf(path, std::ios::binary|std::ios::ate);
    bool have_x = xf && (size_t)xf.tellg() == (size_t)K*4;
    if(have_x){ xf.seekg(0); xf.read((char*)x.data(), K*4); printf("%s act=saved_x1\n", t.name); }
    else { std::mt19937 rng(777); std::normal_distribution<float> dx(0.f, 0.5f); for(auto& v : x) v = dx(rng); printf("%s act=synthetic_seeded\n", t.name); }
    std::vector<BlockA> Xq(nb);
    std::vector<int16_t> Xsum(nb);
    quantize_q81(x.data(), Xq.data(), Xsum.data(), nb);
    // biased activation words + scales
    std::vector<int> Xbw((size_t)nb*8);
    std::vector<__half> Xd(nb);
    for(int b=0;b<nb;b++){
      Xd[b] = Xq[b].d;
      for(int j=0;j<8;j++){ int w; memcpy(&w, Xq[b].qs + 4*j, 4); Xbw[b*8+j] = w ^ 0x80808080; }
    }
    // FP64 anchor
    std::vector<double> ref(M, 0.0), xa(K);
    for(int b=0;b<nb;b++){ float dd = h2f(Xq[b].d); for(int j=0;j<32;j++) xa[b*32+j] = (double)dd * (double)Xq[b].qs[j]; }
    for(int m=0;m<M;m++){ double acc = 0.0; const float* wr = &Wdeq[(size_t)m*K]; for(int k=0;k<K;k++) acc += (double)wr[k] * xa[k]; ref[m] = acc; }
    double refnorm = 0.0; for(double v : ref) refnorm += v*v; refnorm = sqrt(refnorm);

    Block *dW, *dWb; BlockA *dX; int *dXbw; __half *dXd; int16_t *dWsum, *dXsum;
    float *dY, *dYm, *dYc; __half *dWf, *dXh;
    CK(hipMalloc(&dW, wbin.size())); CK(hipMemcpy(dW, wbin.data(), wbin.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dWb, wbbin.size())); CK(hipMemcpy(dWb, wbbin.data(), wbbin.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dX, Xq.size()*sizeof(BlockA))); CK(hipMemcpy(dX, Xq.data(), Xq.size()*sizeof(BlockA), hipMemcpyHostToDevice));
    CK(hipMalloc(&dXbw, Xbw.size()*4)); CK(hipMemcpy(dXbw, Xbw.data(), Xbw.size()*4, hipMemcpyHostToDevice));
    CK(hipMalloc(&dXd, nb*2)); CK(hipMemcpy(dXd, Xd.data(), nb*2, hipMemcpyHostToDevice));
    CK(hipMalloc(&dWsum, Wsum.size()*2)); CK(hipMemcpy(dWsum, Wsum.data(), Wsum.size()*2, hipMemcpyHostToDevice));
    CK(hipMalloc(&dXsum, nb*2)); CK(hipMemcpy(dXsum, Xsum.data(), nb*2, hipMemcpyHostToDevice));
    CK(hipMalloc(&dY, M*4)); CK(hipMalloc(&dYm, M*4)); CK(hipMalloc(&dYc, M*4));
    CK(hipMalloc(&dWf, wfbin.size())); CK(hipMemcpy(dWf, wfbin.data(), wfbin.size(), hipMemcpyHostToDevice));
    std::vector<__half> xh(K); for(int k=0;k<K;k++) xh[k] = f2h(x[k]);
    CK(hipMalloc(&dXh, K*2)); CK(hipMemcpy(dXh, xh.data(), K*2, hipMemcpyHostToDevice));
    dim3 grid(M/8), block(256);
    auto launch_dot = [&](){ gemv_dotbias<<<grid, block>>>(dWb, dXbw, dXd, dWsum, dXsum, dY, K); };
    auto launch_mac = [&](){ gemv_mac<<<grid, block>>>(dW, dX, dYm, K); };
    const float alpha = 1.f, beta = 0.f;
    auto launch_car = [&](){
      BK(hipblasGemmEx(hb, HIPBLAS_OP_T, HIPBLAS_OP_N, M, 1, K, &alpha,
                       dWf, HIP_R_16F, K, dXh, HIP_R_16F, K, &beta,
                       dYc, HIP_R_32F, M, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    };
    std::vector<float> y(M);
    auto relerr = [&](float* dy){
      CK(hipMemcpy(y.data(), dy, M*4, hipMemcpyDeviceToHost));
      double num = 0.0; for(int m=0;m<M;m++){ double d = (double)y[m]-ref[m]; num += d*d; }
      return sqrt(num)/refnorm;
    };
    launch_dot(); CK(hipDeviceSynchronize()); double e_dot = relerr(dY);
    std::vector<float> ydot(M); CK(hipMemcpy(ydot.data(), dY, M*4, hipMemcpyDeviceToHost));
    launch_mac(); CK(hipDeviceSynchronize()); double e_mac = relerr(dYm);
    std::vector<float> ymac(M); CK(hipMemcpy(ymac.data(), dYm, M*4, hipMemcpyDeviceToHost));
    double maxdiff = 0.0; for(int m=0;m<M;m++) maxdiff = fmax(maxdiff, fabs((double)ydot[m]-ymac[m]));
    launch_car(); CK(hipDeviceSynchronize()); double e_car = relerr(dYc);
    printf("GRADE %s dotbias=%.3e mac=%.3e carrier=%.3e maxdiff_dot_vs_mac=%.3e\n", t.name, e_dot, e_mac, e_car, maxdiff);
    hipEvent_t ev0, ev1; CK(hipEventCreate(&ev0)); CK(hipEventCreate(&ev1));
    auto timeit = [&](int which){
      std::vector<double> ts_;
      for(int r=0;r<ROUNDS;r++){
        CK(hipEventRecord(ev0));
        for(int i=0;i<ITERS;i++){ if(which==0) launch_dot(); else if(which==1) launch_mac(); else launch_car(); }
        CK(hipEventRecord(ev1)); CK(hipEventSynchronize(ev1));
        float ms; CK(hipEventElapsedTime(&ms, ev0, ev1));
        ts_.push_back(ms/ITERS);
      }
      return median(ts_);
    };
    for(int i=0;i<5;i++){ launch_dot(); launch_mac(); launch_car(); }
    CK(hipDeviceSynchronize());
    double t_dot = timeit(0), t_mac = timeit(1), t_car = timeit(2);
    double bytes_dot = (double)M*nb*36, bytes_mac = (double)M*nb*34, f16b = (double)M*K*2;
    printf("TIME %s dotbias=%.4f ms (%.1f GB/s @36B/blk) | mac=%.4f ms (%.1f GB/s @34B/blk) | carrier=%.4f ms (%.1f GB/s fp16) | vs_carrier dot=%.2fx mac=%.2fx\n",
           t.name, t_dot, bytes_dot/t_dot/1e6, t_mac, bytes_mac/t_mac/1e6, t_car, f16b/t_car/1e6, t_car/t_dot, t_car/t_mac);
    CK(hipFree(dW)); CK(hipFree(dWb)); CK(hipFree(dX)); CK(hipFree(dXbw)); CK(hipFree(dXd));
    CK(hipFree(dWsum)); CK(hipFree(dXsum)); CK(hipFree(dY)); CK(hipFree(dYm)); CK(hipFree(dYc));
    CK(hipFree(dWf)); CK(hipFree(dXh));
    CK(hipEventDestroy(ev0)); CK(hipEventDestroy(ev1));
  }
  hipblasDestroy(hb);
  printf("A1F HARNESS DONE\n");
  return 0;
}
'''
with open(f"{D}/a1f_harness.cpp", "w") as f:
    f.write(HARNESS)
hb("compiling gfx1201")
rc, o = run(f"cd {D} && hipcc -O3 --offload-arch=gfx1201 -o a1f_harness a1f_harness.cpp -lhipblas 2>&1 | grep -E 'error:' | head -5")
out("compile errors: " + (o.strip() or "(none)"))
hb("running")
th = threading.Thread(target=clk_sampler, daemon=True); th.start()
rc, o = run(f"cd {D} && ./a1f_harness", timeout=900, env={"TENSILE_AUTO_GSU_ALGO": "1"})
stop_clk.set()
out(o)
out(f"RUN rc={rc}")
if clocks:
    cs = sorted(clocks)
    out(f"CLOCKS sclk samples={len(cs)} median={cs[len(cs)//2]} MHz max={cs[-1]} MHz")
else:
    out("CLOCKS none captured")
out("A1F DONE")
