#!/usr/bin/env python3
"""Survey A1: B8-X2 packed GEMV ported to gfx1201 (RX 9070 XT) vs hipBLASLt FP16
carrier, on the real Qwen2.5-3B layer-17 tensors from the HIP series.
Variants: sdot4 (warp/row), sdot4_u2 (2 blocks/lane/iter), byte-MAC (B1 code,
cross-check). FP64 anchor grades all (dequantized operands, double accumulation).
TENSILE_AUTO_GSU_ALGO=1 set for the run. Name-assert '9070'. Clocks sampled
under load via rocm-smi in a side thread."""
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
    while not stop_clk.is_set():
        try:
            r = subprocess.run("rocm-smi -d 0 --showclocks --csv", shell=True,
                               capture_output=True, text=True, timeout=10)
            for line in (r.stdout or "").splitlines():
                if "sclk" in line and "MHz" in line:
                    parts = line.replace('"', "").split(",")
                    for p in parts:
                        p = p.strip()
                        if p.endswith("MHz"):
                            try: clocks.append(int(p[:-3].strip().split()[0]))
                            except Exception: pass
        except Exception:
            pass
        time.sleep(0.4)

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

static void quantize_q81(const float* x, BlockA* out, size_t nblocks){
  for(size_t b=0;b<nblocks;b++){
    const float* s = x + b*32;
    float mx = 0.f, sum = 0.f; for(int i=0;i<32;i++){ mx = fmaxf(mx, fabsf(s[i])); sum += s[i]; }
    float d = mx/127.f; out[b].d = f2h(d); out[b].s = f2h(sum);
    float dd = h2f(out[b].d);
    for(int i=0;i<32;i++){
      int q = (dd>0)? (int)lrintf(s[i]/dd) : 0;
      q = q>127?127:(q<-127?-127:q);
      out[b].qs[i] = (int8_t)q;
    }
  }
}

// minimal npy v1 reader for '<f4' 2D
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
__device__ __forceinline__ int dp4a_dot(int a, int b, int c){
  // __builtin_amdgcn_sdot4 is feature-gated off under hipcc for gfx1201 in this
  // stack (probe A1b); the inline-asm v_dot4_i32_i8 route assembles AND returns
  // correct results on gfx1201 (probe A1d: RESULT=1070 exact) - unlike gfx1010,
  // where the same instruction returned zeros (HIP B2, closed).
  int r = c;
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(r));
  return r;
}

template<bool USE_DOT>
__global__ void gemv_b8x2(const Block* __restrict__ W, const BlockA* __restrict__ X,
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
      int wv, xv;
      memcpy(&wv, wb.qs + 4*j, 4);
      memcpy(&xv, xb.qs + 4*j, 4);
      sumi = USE_DOT ? dp4a_dot(wv, xv, sumi) : dp4a_mac(wv, xv, sumi);
    }
    acc += h2f(wb.d) * h2f(xb.d) * (float)sumi;
  }
  #pragma unroll
  for(int off=16; off>0; off>>=1) acc += __shfl_xor(acc, off);
  if(lane==0) Y[row] = acc;
}

__global__ void gemv_b8x2_u2(const Block* __restrict__ W, const BlockA* __restrict__ X,
                             float* __restrict__ Y, int K){
  int row = blockIdx.x * (blockDim.x/32) + (threadIdx.x/32);
  int lane = threadIdx.x % 32;
  int nb = K/32;
  float acc0 = 0.f, acc1 = 0.f;
  const Block* wrow = W + (size_t)row * nb;
  for(int b = lane; b + 32 < nb + 32; b += 64){
    if(b < nb){
      const Block& wb = wrow[b]; const BlockA& xb = X[b];
      int sumi = 0;
      #pragma unroll
      for(int j=0;j<8;j++){ int wv, xv; memcpy(&wv, wb.qs+4*j, 4); memcpy(&xv, xb.qs+4*j, 4); sumi = dp4a_dot(wv, xv, sumi); }
      acc0 += h2f(wb.d) * h2f(xb.d) * (float)sumi;
    }
    if(b + 32 < nb){
      const Block& wb = wrow[b+32]; const BlockA& xb = X[b+32];
      int sumi = 0;
      #pragma unroll
      for(int j=0;j<8;j++){ int wv, xv; memcpy(&wv, wb.qs+4*j, 4); memcpy(&xv, xb.qs+4*j, 4); sumi = dp4a_dot(wv, xv, sumi); }
      acc1 += h2f(wb.d) * h2f(xb.d) * (float)sumi;
    }
  }
  float acc = acc0 + acc1;
  #pragma unroll
  for(int off=16; off>0; off>>=1) acc += __shfl_xor(acc, off);
  if(lane==0) Y[row] = acc;
}

static double median(std::vector<double> v){ std::sort(v.begin(), v.end()); return v[v.size()/2]; }

int main(int argc, char** argv){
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
    if((int)wbin.size() != M*nb*34){ printf("%s BAD b8x2 size %zu\n", t.name, wbin.size()); return 2; }
    const Block* Wq = (const Block*)wbin.data();
    snprintf(path, 512, "%s/%s.deq.f32.npy", B3, t.name);
    int rr, cc; auto Wdeq = read_npy(path, rr, cc);
    if(rr!=M || cc!=K){ printf("%s BAD deq shape %dx%d\n", t.name, rr, cc); return 2; }
    snprintf(path, 512, "%s/%s.wf16.bin", B3, t.name);
    auto wfbin = read_bin(path);
    if((int)wfbin.size() != M*K*2){ printf("%s BAD wf16 size\n", t.name); return 2; }
    // activation: saved x1 if size matches, else seeded synthetic
    std::vector<float> x(K);
    snprintf(path, 512, "%s/%s_x1.bin", B3, t.name);
    std::ifstream xf(path, std::ios::binary|std::ios::ate);
    bool have_x = xf && (size_t)xf.tellg() == (size_t)K*4;
    if(have_x){ xf.seekg(0); xf.read((char*)x.data(), K*4); printf("%s act=saved_x1\n", t.name); }
    else {
      std::mt19937 rng(777); std::normal_distribution<float> dx(0.f, 0.5f);
      for(auto& v : x) v = dx(rng);
      printf("%s act=synthetic_seeded\n", t.name);
    }
    std::vector<BlockA> Xq(nb);
    quantize_q81(x.data(), Xq.data(), nb);
    // FP64 anchor from dequantized operands
    std::vector<double> ref(M, 0.0);
    std::vector<double> xa(K);
    for(int b=0;b<nb;b++){ float dd = h2f(Xq[b].d); for(int j=0;j<32;j++) xa[b*32+j] = (double)dd * (double)Xq[b].qs[j]; }
    for(int m=0;m<M;m++){
      double acc = 0.0;
      const float* wr = &Wdeq[(size_t)m*K];
      for(int k=0;k<K;k++) acc += (double)wr[k] * xa[k];
      ref[m] = acc;
    }
    double refnorm = 0.0; for(double v : ref) refnorm += v*v; refnorm = sqrt(refnorm);

    Block *dW; BlockA *dX; float *dY; __half *dWf, *dXh; float* dYc;
    CK(hipMalloc(&dW, wbin.size())); CK(hipMemcpy(dW, wbin.data(), wbin.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dX, Xq.size()*sizeof(BlockA))); CK(hipMemcpy(dX, Xq.data(), Xq.size()*sizeof(BlockA), hipMemcpyHostToDevice));
    CK(hipMalloc(&dY, M*4));
    CK(hipMalloc(&dWf, wfbin.size())); CK(hipMemcpy(dWf, wfbin.data(), wfbin.size(), hipMemcpyHostToDevice));
    std::vector<__half> xh(K); for(int k=0;k<K;k++) xh[k] = f2h(x[k]);
    CK(hipMalloc(&dXh, K*2)); CK(hipMemcpy(dXh, xh.data(), K*2, hipMemcpyHostToDevice));
    CK(hipMalloc(&dYc, M*4));
    dim3 grid(M/8), block(256); // 8 warps = 8 rows per block
    auto launch_ours = [&](int which){
      if(which==0) gemv_b8x2<true><<<grid, block>>>(dW, dX, dY, K);
      else if(which==1) gemv_b8x2_u2<<<grid, block>>>(dW, dX, dY, K);
      else gemv_b8x2<false><<<grid, block>>>(dW, dX, dY, K);
    };
    const float alpha = 1.f, beta = 0.f;
    auto launch_car = [&](){
      BK(hipblasGemmEx(hb, HIPBLAS_OP_T, HIPBLAS_OP_N, M, 1, K, &alpha,
                       dWf, HIP_R_16F, K, dXh, HIP_R_16F, K, &beta,
                       dYc, HIP_R_32F, M, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    };
    // correctness
    std::vector<float> y(M);
    auto relerr = [&](float* dy){
      CK(hipMemcpy(y.data(), dy, M*4, hipMemcpyDeviceToHost));
      double num = 0.0; for(int m=0;m<M;m++){ double d = (double)y[m]-ref[m]; num += d*d; }
      return sqrt(num)/refnorm;
    };
    launch_ours(0); CK(hipDeviceSynchronize());
    double e_dot = relerr(dY);
    launch_ours(1); CK(hipDeviceSynchronize());
    double e_u2 = relerr(dY);
    launch_ours(2); CK(hipDeviceSynchronize());
    double e_mac = relerr(dY);
    // bit-identity dot vs mac
    std::vector<float> ydot(M); CK(hipMemcpy(ydot.data(), dY, M*4, hipMemcpyDeviceToHost));
    launch_ours(0); CK(hipDeviceSynchronize());
    std::vector<float> ydot2(M); CK(hipMemcpy(ydot2.data(), dY, M*4, hipMemcpyDeviceToHost));
    launch_car(); CK(hipDeviceSynchronize());
    double e_car = relerr(dYc);
    printf("GRADE %s dot=%.3e u2=%.3e mac=%.3e carrier=%.3e\n", t.name, e_dot, e_u2, e_mac, e_car);
    // interleaved timing: per-call ms from ITERS-launch windows
    hipEvent_t ev0, ev1; CK(hipEventCreate(&ev0)); CK(hipEventCreate(&ev1));
    auto timeit = [&](int which){
      std::vector<double> ts_;
      for(int r=0;r<ROUNDS;r++){
        CK(hipEventRecord(ev0));
        for(int i=0;i<ITERS;i++){ if(which<3) launch_ours(which); else launch_car(); }
        CK(hipEventRecord(ev1)); CK(hipEventSynchronize(ev1));
        float ms; CK(hipEventElapsedTime(&ms, ev0, ev1));
        ts_.push_back(ms/ITERS);
      }
      return median(ts_);
    };
    // warmup
    for(int i=0;i<5;i++){ launch_ours(0); launch_ours(1); launch_car(); }
    CK(hipDeviceSynchronize());
    double t_dot = timeit(0), t_u2 = timeit(1), t_car = timeit(3);
    double packed = (double)M*nb*34, f16b = (double)M*K*2;
    printf("TIME %s dot=%.4f ms (%.1f GB/s packed) | u2=%.4f ms (%.1f GB/s) | carrier=%.4f ms (%.1f GB/s fp16) | speedup_dot=%.2fx\n",
           t.name, t_dot, packed/t_dot/1e6, t_u2, packed/t_u2/1e6, t_car, f16b/t_car/1e6, t_car/t_dot);
    CK(hipFree(dW)); CK(hipFree(dX)); CK(hipFree(dY)); CK(hipFree(dWf)); CK(hipFree(dXh)); CK(hipFree(dYc));
    CK(hipEventDestroy(ev0)); CK(hipEventDestroy(ev1));
  }
  hipblasDestroy(hb);
  printf("A1 HARNESS DONE\n");
  return 0;
}
'''
with open(f"{D}/a1_harness.cpp", "w") as f:
    f.write(HARNESS)
hb("compiling gfx1201")
rc, o = run(f"cd {D} && hipcc -O3 --offload-arch=gfx1201 -o a1_harness a1_harness.cpp -lhipblas 2>&1 | tail -5")
out(o[-1500:])
if rc != 0:
    out("COMPILE FAILED"); raise SystemExit(2)
hb("running (TENSILE_AUTO_GSU_ALGO=1)")
th = threading.Thread(target=clk_sampler, daemon=True); th.start()
rc, o = run(f"cd {D} && ./a1_harness", timeout=900, env={"TENSILE_AUTO_GSU_ALGO": "1"})
stop_clk.set()
out(o)
out(f"RUN rc={rc}")
if clocks:
    cs = sorted(clocks)
    out(f"CLOCKS sclk samples={len(cs)} median={cs[len(cs)//2]} MHz max={cs[-1]} MHz")
else:
    out("CLOCKS none captured")
rc2, o2 = run("cat /opt/rocm/.info/version; hipcc --version | head -2")
out("VERSIONS: " + o2.replace("\n", " | "))
out("A1 DONE")
