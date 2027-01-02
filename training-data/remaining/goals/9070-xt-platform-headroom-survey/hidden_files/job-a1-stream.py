#!/usr/bin/env python3
"""Survey A1g: streaming (cache-defeating) GEMV race on gfx1201.
R=6 rotating weight buffers (footprint >> 64MB Infinity Cache) so launches
stream from DRAM like real full-model decode. Variants: dotbias, byte-MAC,
hipBLASLt FP16 carrier. 3 s burn-in for DVFS; sysfs clock sampling throughout.
FP64 anchor grade re-checked on buffer 0 for each variant."""
import os, subprocess, threading, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/a1"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=900, env=None):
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
    import glob
    card = None
    for c in glob.glob("/sys/class/drm/card[0-9]*"):
        try:
            if "0000:03:00.0" in os.readlink(c + "/device"):
                card = c; break
        except Exception:
            pass
    if not card: return
    while not stop_clk.is_set():
        try:
            with open(card + "/device/pp_dpm_sclk") as f:
                for line in f:
                    if "*" in line:
                        clocks.append(int(line.split(":")[1].strip().split()[0].replace("Mhz", "")))
        except Exception:
            pass
        time.sleep(0.2)

SRC = open(f"{D}/a1f_harness.cpp").read()
# Transform the A1f harness into the streaming variant:
# 1) R rotating buffers: replace single-buffer allocs with vectors and index launches.
# Simpler and safer: write a dedicated main via marker replacement of timing section.
start = SRC.index("int main(){")
head = SRC[:start]
MAIN = r'''
int main(){
  CK(hipSetDevice(0));
  hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0));
  printf("DEVICE %s arch=%s\n", p.name, p.gcnArchName);
  if(std::string(p.name).find("9070")==std::string::npos){ printf("ABORT: not the 9070\n"); return 3; }
  hipblasHandle_t hb; BK(hipblasCreate(&hb));
  struct T { const char* name; int M, K; };
  std::vector<T> ts = {{"q17",2048,2048},{"gate17",11008,2048},{"down17",2048,11008}};
  const char* B3 = "~/hip-kernel/b3";
  const int R = 6, ROUNDS = 7, ITERS = 25;

  for(auto t : ts){
    int M = t.M, K = t.K, nb = K/32;
    char path[512];
    snprintf(path, 512, "%s/%s.b8x2.bin", B3, t.name);
    auto wbin = read_bin(path);
    const Block* Wq = (const Block*)wbin.data();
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
    if(have_x){ xf.seekg(0); xf.read((char*)x.data(), K*4); }
    else { std::mt19937 rng(777); std::normal_distribution<float> dx(0.f, 0.5f); for(auto& v : x) v = dx(rng); }
    std::vector<BlockA> Xq(nb);
    std::vector<int16_t> Xsum(nb);
    quantize_q81(x.data(), Xq.data(), Xsum.data(), nb);
    std::vector<int> Xbw((size_t)nb*8);
    std::vector<__half> Xd(nb);
    for(int b=0;b<nb;b++){
      Xd[b] = Xq[b].d;
      for(int j=0;j<8;j++){ int w; memcpy(&w, Xq[b].qs + 4*j, 4); Xbw[b*8+j] = w ^ 0x80808080; }
    }
    std::vector<double> ref(M, 0.0), xa(K);
    for(int b=0;b<nb;b++){ float dd = h2f(Xq[b].d); for(int j=0;j<32;j++) xa[b*32+j] = (double)dd * (double)Xq[b].qs[j]; }
    for(int m=0;m<M;m++){ double acc = 0.0; const float* wr = &Wdeq[(size_t)m*K]; for(int k=0;k<K;k++) acc += (double)wr[k] * xa[k]; ref[m] = acc; }
    double refnorm = 0.0; for(double v : ref) refnorm += v*v; refnorm = sqrt(refnorm);

    BlockA *dX; int *dXbw; __half *dXd; int16_t *dXsum;
    CK(hipMalloc(&dX, Xq.size()*sizeof(BlockA))); CK(hipMemcpy(dX, Xq.data(), Xq.size()*sizeof(BlockA), hipMemcpyHostToDevice));
    CK(hipMalloc(&dXbw, Xbw.size()*4)); CK(hipMemcpy(dXbw, Xbw.data(), Xbw.size()*4, hipMemcpyHostToDevice));
    CK(hipMalloc(&dXd, nb*2)); CK(hipMemcpy(dXd, Xd.data(), nb*2, hipMemcpyHostToDevice));
    CK(hipMalloc(&dXsum, nb*2)); CK(hipMemcpy(dXsum, Xsum.data(), nb*2, hipMemcpyHostToDevice));
    std::vector<__half> xh(K); for(int k=0;k<K;k++) xh[k] = f2h(x[k]);
    __half* dXh; CK(hipMalloc(&dXh, K*2)); CK(hipMemcpy(dXh, xh.data(), K*2, hipMemcpyHostToDevice));
    float *dY; CK(hipMalloc(&dY, M*4));
    // R rotating buffers per variant
    std::vector<Block*> dW(R), dWb(R); std::vector<int16_t*> dWs(R); std::vector<__half*> dWf(R);
    for(int r=0;r<R;r++){
      CK(hipMalloc(&dW[r], wbin.size())); CK(hipMemcpy(dW[r], wbin.data(), wbin.size(), hipMemcpyHostToDevice));
      CK(hipMalloc(&dWb[r], wbbin.size())); CK(hipMemcpy(dWb[r], wbbin.data(), wbbin.size(), hipMemcpyHostToDevice));
      CK(hipMalloc(&dWs[r], Wsum.size()*2)); CK(hipMemcpy(dWs[r], Wsum.data(), Wsum.size()*2, hipMemcpyHostToDevice));
      CK(hipMalloc(&dWf[r], wfbin.size())); CK(hipMemcpy(dWf[r], wfbin.data(), wfbin.size(), hipMemcpyHostToDevice));
    }
    dim3 grid(M/8), block(256);
    const float alpha = 1.f, beta = 0.f;
    auto launch = [&](int which, int r){
      if(which==0) gemv_dotbias<<<grid, block>>>(dWb[r], dXbw, dXd, dWs[r], dXsum, dY, K);
      else if(which==1) gemv_mac<<<grid, block>>>(dW[r], dX, dY, K);
      else BK(hipblasGemmEx(hb, HIPBLAS_OP_T, HIPBLAS_OP_N, M, 1, K, &alpha,
                       dWf[r], HIP_R_16F, K, dXh, HIP_R_16F, K, &beta,
                       dY, HIP_R_32F, M, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    };
    // grade on buffer 0
    std::vector<float> y(M);
    auto relerr = [&](){
      CK(hipMemcpy(y.data(), dY, M*4, hipMemcpyDeviceToHost));
      double num = 0.0; for(int m=0;m<M;m++){ double d = (double)y[m]-ref[m]; num += d*d; }
      return sqrt(num)/refnorm;
    };
    launch(0,0); CK(hipDeviceSynchronize()); double e0 = relerr();
    launch(1,0); CK(hipDeviceSynchronize()); double e1 = relerr();
    launch(2,0); CK(hipDeviceSynchronize()); double e2 = relerr();
    printf("GRADE-STREAM %s dotbias=%.3e mac=%.3e carrier=%.3e\n", t.name, e0, e1, e2);
    // burn-in 3 s continuous (DVFS)
    {
      auto t0 = std::chrono::steady_clock::now();
      int i = 0;
      while(std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count() < 3.0){
        launch(1, i % R); i++;
      }
      CK(hipDeviceSynchronize());
    }
    hipEvent_t ev0, ev1; CK(hipEventCreate(&ev0)); CK(hipEventCreate(&ev1));
    auto timeit = [&](int which){
      std::vector<double> ts_;
      for(int rd=0;rd<ROUNDS;rd++){
        CK(hipEventRecord(ev0));
        for(int i=0;i<ITERS;i++) launch(which, i % R);
        CK(hipEventRecord(ev1)); CK(hipEventSynchronize(ev1));
        float ms; CK(hipEventElapsedTime(&ms, ev0, ev1));
        ts_.push_back(ms/ITERS);
      }
      return median(ts_);
    };
    double t_dot = timeit(0), t_mac = timeit(1), t_car = timeit(2);
    double bytes_dot = (double)M*nb*36, bytes_mac = (double)M*nb*34, f16b = (double)M*K*2;
    printf("STREAM %s dotbias=%.4f ms (%.1f GB/s) | mac=%.4f ms (%.1f GB/s) | carrier=%.4f ms (%.1f GB/s) | vs_carrier dot=%.2fx mac=%.2fx\n",
           t.name, t_dot, bytes_dot/t_dot/1e6, t_mac, bytes_mac/t_mac/1e6, t_car, f16b/t_car/1e6, t_car/t_dot, t_car/t_mac);
    for(int r=0;r<R;r++){ CK(hipFree(dW[r])); CK(hipFree(dWb[r])); CK(hipFree(dWs[r])); CK(hipFree(dWf[r])); }
    CK(hipFree(dX)); CK(hipFree(dXbw)); CK(hipFree(dXd)); CK(hipFree(dXsum)); CK(hipFree(dXh)); CK(hipFree(dY));
    CK(hipEventDestroy(ev0)); CK(hipEventDestroy(ev1));
  }
  hipblasDestroy(hb);
  printf("A1G STREAM DONE\n");
  return 0;
}
'''
new_src = head + '#include <chrono>\n' + MAIN
with open(f"{D}/a1g_harness.cpp", "w") as f:
    f.write(new_src)
hb("compiling")
rc, o = run(f"cd {D} && hipcc -O3 --offload-arch=gfx1201 -o a1g_harness a1g_harness.cpp -lhipblas 2>&1 | grep -E 'error:' | head -5")
out("compile errors: " + (o.strip() or "(none)"))
hb("running")
th = threading.Thread(target=clk_sampler, daemon=True); th.start()
rc, o = run(f"cd {D} && ./a1g_harness", timeout=900, env={"TENSILE_AUTO_GSU_ALGO": "1"})
stop_clk.set()
out(o)
out(f"RUN rc={rc}")
if clocks:
    cs = sorted(clocks)
    hi = [c for c in cs if c > 1500]
    out(f"CLOCKS sclk samples={len(cs)} median={cs[len(cs)//2]} MHz max={cs[-1]} MHz samples>1500MHz={len(hi)}")
else:
    out("CLOCKS none captured")
out("A1G DONE")
