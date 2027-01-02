import json, os, re, subprocess, sys, time

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.expanduser("~/battery-out/verify")
os.makedirs(WORK, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201", "rocm": "7.2.4",
                    "toolchain": "hipcc -O3, --offload-arch=gfx1201",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z"),
                    "rig_basis": "WHY session 1/2 rigs (why_int4_main.py, "
                                 "why2_swmma_main.py): dependent chain, "
                                 "register-resident, 960 waves x 20000 iters "
                                 "baseline; clocks pinned high this run"}}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def pin(level):
    try:
        r = subprocess.run(["sudo", "-n", "rocm-smi", f"--setperflevel={level}"],
                           capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()[:100]
    except Exception as e:
        return f"ERR {e}"

CPP = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
typedef int i2 __attribute__((ext_vector_type(2)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef int i8v __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef _Float16 h16 __attribute__((ext_vector_type(16)));

// ---------------- dense ops ----------------
struct OpDIU8 {
  i2 a, b; i8v c;
  __device__ void init(int seed){ a[0]=a[1]=0x01010101+seed; b[0]=b[1]=0x01010101; c[0]=c[1]=c[2]=c[3]=c[4]=c[5]=c[6]=c[7]=0; }
  __device__ void step(){ c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false,a,false,b,c,false); a[0] += (c[0]&1); b[1] += (c[7]&1); }
  __device__ int sink(){ return c[0]; }
  static constexpr double MACS = 4096.0;
};
struct OpDIU4 {
  i2 a, b; i8v c;
  __device__ void init(int seed){ a[0]=a[1]=0x11111111+seed; b[0]=b[1]=0x11111111; c[0]=c[1]=c[2]=c[3]=c[4]=c[5]=c[6]=c[7]=0; }
  __device__ void step(){ c = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(false,a,false,b,c,false); a[0] += (c[0]&1); b[1] += (c[7]&1); }
  __device__ int sink(){ return c[0]; }
  static constexpr double MACS = 8192.0;
};
struct OpDF16F32 {
  h8 a, b; f8 c;
  __device__ void init(int seed){ for(int i=0;i<8;i++){ a[i]=(_Float16)(1.0f+seed); b[i]=(_Float16)1.0f; c[i]=0.0f; } }
  __device__ void step(){ c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,c); a[0] = (_Float16)((float)a[0] + (float)((int)c[0]&1)); }
  __device__ int sink(){ return (int)c[0]; }
  static constexpr double MACS = 4096.0;
};
struct OpDF16F16 {
  h8 a, b, c;
  __device__ void init(int seed){ for(int i=0;i<8;i++){ a[i]=(_Float16)(1.0f+seed); b[i]=(_Float16)1.0f; c[i]=(_Float16)0.0f; } }
  __device__ void step(){ c = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a,b,c); a[0] = (_Float16)((float)a[0] + (float)((int)c[0]&1)); }
  __device__ int sink(){ return (int)c[0]; }
  static constexpr double MACS = 4096.0;
};
// ---------------- sparse ops ----------------
struct OpSIU8 {
  i2 a; i4 b; i8v c; int idx;
  __device__ void init(int seed){ a[0]=a[1]=0x01010101+seed; for(int i=0;i<4;i++) b[i]=0x01010101; c[0]=c[1]=c[2]=c[3]=c[4]=c[5]=c[6]=c[7]=0; idx=0x44444444; }
  __device__ void step(){ c = __builtin_amdgcn_swmmac_i32_16x16x32_iu8_w32(false,a,false,b,c,idx,false); a[0] += (c[0]&1); }
  __device__ int sink(){ return c[0]; }
  static constexpr double MACS = 8192.0; // effective (full span)
};
struct OpSIU8IdxFB { // index fed back from accumulator
  i2 a; i4 b; i8v c; int idx;
  __device__ void init(int seed){ a[0]=a[1]=0x01010101+seed; for(int i=0;i<4;i++) b[i]=0x01010101; c[0]=c[1]=c[2]=c[3]=c[4]=c[5]=c[6]=c[7]=0; idx=0x44444444; }
  __device__ void step(){ c = __builtin_amdgcn_swmmac_i32_16x16x32_iu8_w32(false,a,false,b,c,idx,false); a[0] += (c[0]&1); idx += (c[1]&1); }
  __device__ int sink(){ return c[0]+idx; }
  static constexpr double MACS = 8192.0;
};
struct OpSIU8IdxALU { // index advanced by an independent ALU op per iter
  i2 a; i4 b; i8v c; int idx;
  __device__ void init(int seed){ a[0]=a[1]=0x01010101+seed; for(int i=0;i<4;i++) b[i]=0x01010101; c[0]=c[1]=c[2]=c[3]=c[4]=c[5]=c[6]=c[7]=0; idx=0x44444444; }
  __device__ void step(){ idx += 0x11111111; c = __builtin_amdgcn_swmmac_i32_16x16x32_iu8_w32(false,a,false,b,c,idx,false); a[0] += (c[0]&1); }
  __device__ int sink(){ return c[0]+idx; }
  static constexpr double MACS = 8192.0;
};
struct OpSIU4 {
  int a; i2 b; i8v c;
  __device__ void init(int seed){ a=0x11111111+seed; b[0]=b[1]=0x11111111; c[0]=c[1]=c[2]=c[3]=c[4]=c[5]=c[6]=c[7]=0; }
  __device__ void step(){ c = __builtin_amdgcn_swmmac_i32_16x16x32_iu4_w32(false,a,false,b,c,0x44444444,false); a += (c[0]&1); }
  __device__ int sink(){ return c[0]; }
  static constexpr double MACS = 8192.0;
};
struct OpSIU4FB {
  int a; i2 b; i8v c; int idx;
  __device__ void init(int seed){ a=0x11111111+seed; b[0]=b[1]=0x11111111; c[0]=c[1]=c[2]=c[3]=c[4]=c[5]=c[6]=c[7]=0; idx=0x44444444; }
  __device__ void step(){ c = __builtin_amdgcn_swmmac_i32_16x16x32_iu4_w32(false,a,false,b,c,idx,false); a += (c[0]&1); idx += (c[1]&1); }
  __device__ int sink(){ return c[0]+idx; }
  static constexpr double MACS = 8192.0;
};
struct OpSIU464 {
  i2 a; i4 b; i8v c;
  __device__ void init(int seed){ a[0]=a[1]=0x11111111+seed; for(int i=0;i<4;i++) b[i]=0x11111111; c[0]=c[1]=c[2]=c[3]=c[4]=c[5]=c[6]=c[7]=0; }
  __device__ void step(){ c = __builtin_amdgcn_swmmac_i32_16x16x64_iu4_w32(false,a,false,b,c,0x44444444,false); a[0] += (c[0]&1); }
  __device__ int sink(){ return c[0]; }
  static constexpr double MACS = 16384.0;
};
struct OpSF16 {
  h8 a; h16 b; f8 c;
  __device__ void init(int seed){ for(int i=0;i<8;i++) a[i]=(_Float16)(1.0f+seed); for(int i=0;i<16;i++) b[i]=(_Float16)1.0f; for(int i=0;i<8;i++) c[i]=0.0f; }
  __device__ void step(){ c = __builtin_amdgcn_swmmac_f32_16x16x32_f16_w32(a,b,c,0x44444444); a[0] = (_Float16)((float)a[0] + (float)((int)c[0]&1)); }
  __device__ int sink(){ return (int)c[0]; }
  static constexpr double MACS = 8192.0;
};
template<int WHICH>
struct OpSFP8 {
  i2 a; i4 b; f8 c;
  __device__ void init(int seed){ a[0]=a[1]=0x38383838+seed; for(int i=0;i<4;i++) b[i]=0x38383838; for(int i=0;i<8;i++) c[i]=0.0f; }
  __device__ void step(){
    if(WHICH==0) c = __builtin_amdgcn_swmmac_f32_16x16x32_fp8_fp8_w32(a,b,c,0x44444444);
    else if(WHICH==1) c = __builtin_amdgcn_swmmac_f32_16x16x32_fp8_bf8_w32(a,b,c,0x44444444);
    else if(WHICH==2) c = __builtin_amdgcn_swmmac_f32_16x16x32_bf8_fp8_w32(a,b,c,0x44444444);
    else c = __builtin_amdgcn_swmmac_f32_16x16x32_bf8_bf8_w32(a,b,c,0x44444444);
    a[0] += ((int)c[0]&1);
  }
  __device__ int sink(){ return (int)c[0]; }
  static constexpr double MACS = 8192.0;
};

// ---------------- chain kernel ----------------
template<typename OP, int ILP>
__global__ void chain_kernel(int iters, float* sink){
  OP ops[ILP];
  #pragma unroll
  for(int j=0;j<ILP;j++) ops[j].init(j);
  for(int it=0; it<iters; it++){
    #pragma unroll
    for(int j=0;j<ILP;j++) ops[j].step();
  }
  int s = 0;
  #pragma unroll
  for(int j=0;j<ILP;j++) s += ops[j].sink();
  if(s==-12345) sink[0]=1.0f;
}

static float* dSink;
static hipEvent_t e0, e1;
template<typename OP, int ILP>
void run(const char* name, int blocks, int iters){
  auto kern = chain_kernel<OP, ILP>;
  hipFuncAttributes attr; hipFuncGetAttributes(&attr, (const void*)kern);
  kern<<<blocks,32>>>(10, dSink); hipDeviceSynchronize();
  hipEventRecord(e0); kern<<<blocks,32>>>(iters, dSink); hipEventRecord(e1); hipDeviceSynchronize();
  float ms; hipEventElapsedTime(&ms, e0, e1);
  double ops = (double)blocks * iters * ILP;
  double gops = ops/(ms/1000.0)/1e9;
  double tops = ops * OP::MACS * 2.0/(ms/1000.0)/1e12;
  printf("ARM %s blocks=%d ilp=%d iters=%d vgpr=%d ms=%.3f gops=%.2f tops_eff=%.1f\n",
         name, blocks, ILP, iters, attr.numRegs, ms, gops, tops); fflush(stdout);
}

int main(){
  int ndev=0; hipGetDeviceCount(&ndev); int dev=-1;
  for(int i=0;i<ndev;i++){ hipDeviceProp_t pr; hipGetDeviceProperties(&pr,i);
    if(std::string(pr.name).find("9070 XT")!=std::string::npos){ dev=i; break; } }
  if(dev<0){ printf("NO 9070\n"); return 3; }
  hipSetDevice(dev);
  hipMalloc(&dSink, 4); hipEventCreate(&e0); hipEventCreate(&e1);
  const int BASE = 20000;
  auto iters_for = [&](int blocks){ int it = (int)(960.0*BASE/blocks); return it<4000?4000:it; };
  // repro arms (original rig configuration)
  run<OpDIU8,1>("D_IU8", 960, BASE);
  run<OpDIU4,1>("D_IU4", 960, BASE);
  run<OpDF16F32,1>("D_F16_F32ACC", 960, BASE);
  run<OpDF16F16,1>("D_F16_F16ACC", 960, BASE);
  run<OpSIU8,1>("S_IU8", 960, BASE);
  run<OpSIU4,1>("S_IU4_32", 960, BASE);
  run<OpSIU464,1>("S_IU4_64", 960, BASE);
  run<OpSF16,1>("S_F16", 960, BASE);
  run<OpSFP8<0>,1>("S_FP8_FP8", 960, BASE);
  run<OpSFP8<1>,1>("S_FP8_BF8", 960, BASE);
  run<OpSFP8<2>,1>("S_BF8_FP8", 960, BASE);
  run<OpSFP8<3>,1>("S_BF8_BF8", 960, BASE);
  // index-operand isolation (sparse iu8 / iu4)
  run<OpSIU8IdxFB,1>("S_IU8_IDXFB", 960, BASE);
  run<OpSIU8IdxALU,1>("S_IU8_IDXALU", 960, BASE);
  run<OpSIU4FB,1>("S_IU4_IDXFB", 960, BASE);
  // ILP ladder at 960 blocks
  run<OpDIU8,2>("D_IU8", 960, BASE);
  run<OpDIU8,4>("D_IU8", 960, BASE);
  run<OpDIU4,2>("D_IU4", 960, BASE);
  run<OpDIU4,4>("D_IU4", 960, BASE);
  run<OpDF16F32,4>("D_F16_F32ACC", 960, BASE);
  run<OpDF16F16,4>("D_F16_F16ACC", 960, BASE);
  run<OpSIU8,2>("S_IU8", 960, BASE);
  run<OpSIU8,4>("S_IU8", 960, BASE);
  run<OpSIU4,4>("S_IU4_32", 960, BASE);
  run<OpSF16,4>("S_F16", 960, BASE);
  run<OpSFP8<0>,4>("S_FP8_FP8", 960, BASE);
  // waves ladder at ILP=1
  run<OpDIU8,1>("D_IU8", 1920, iters_for(1920));
  run<OpDIU8,1>("D_IU8", 3072, iters_for(3072));
  run<OpDIU4,1>("D_IU4", 1920, iters_for(1920));
  run<OpDIU4,1>("D_IU4", 3072, iters_for(3072));
  run<OpSIU8,1>("S_IU8", 3072, iters_for(3072));
  // combined: full occupancy + ILP
  run<OpDIU8,4>("D_IU8", 3072, iters_for(3072));
  run<OpDIU4,4>("D_IU4", 3072, iters_for(3072));
  run<OpSIU8,4>("S_IU8", 3072, iters_for(3072));
  run<OpSF16,4>("S_F16", 3072, iters_for(3072));
  run<OpDF16F16,4>("D_F16_F16ACC", 3072, iters_for(3072));
  printf("VERIFY DONE\n"); fflush(stdout);
  return 0;
}
'''

srcp = os.path.join(WORK, "verify_rig.cpp")
with open(srcp, "w") as f:
    f.write(CPP)
res["pin"] = pin("high")
time.sleep(2)
beat("compiling verification rig")
rc = subprocess.run(f"/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1201 {srcp} -o {WORK}/verify_rig > {WORK}/build.log 2>&1; grep -E 'error' {WORK}/build.log | head -20",
                    shell=True, capture_output=True, text=True, timeout=600, cwd=WORK)
build_log = (rc.stdout + rc.stderr).strip()
res["build_tail"] = build_log[-1500:]
if not os.path.exists(os.path.join(WORK, "verify_rig")):
    print("BUILD FAILED:", build_log[:2000], flush=True)
    res["unpin"] = pin("auto")
    with open(os.path.join(OUT, "s1_verify_rig.json"), "w") as f:
        json.dump(res, f, indent=1)
    sys.exit(0)
beat("running verification rig")
# clock sampler in background of the run
smi_out = []
def sample_clocks():
    for _ in range(40):
        try:
            r = subprocess.run(["rocm-smi", "--showclocks"], capture_output=True, text=True, timeout=10)
            m = re.search(r"sclk clock level: \d+: \((\d+)Mhz\)", r.stdout)
            if m:
                smi_out.append(int(m.group(1)))
        except Exception:
            pass
        time.sleep(2)
import threading
th = threading.Thread(target=sample_clocks, daemon=True)
th.start()
r = subprocess.run([os.path.join(WORK, "verify_rig")], capture_output=True, text=True, timeout=1200)
th.join(timeout=2)
out = r.stdout + r.stderr
res["sclk_samples_mhz"] = smi_out
arms = []
for line in out.splitlines():
    m = re.match(r"ARM (\S+) blocks=(\d+) ilp=(\d+) iters=(\d+) vgpr=(\d+) ms=([\d.]+) gops=([\d.]+) tops_eff=([\d.]+)", line)
    if m:
        arms.append({"arm": m.group(1), "blocks": int(m.group(2)), "ilp": int(m.group(3)),
                     "iters": int(m.group(4)), "vgpr": int(m.group(5)), "ms": float(m.group(6)),
                     "gops": float(m.group(7)), "tops_eff": float(m.group(8))})
        beat(f"  {m.group(1)} b={m.group(2)} ilp={m.group(3)}: {m.group(7)} Gops/s, {m.group(8)} TOPS, vgpr {m.group(5)}")
res["arms"] = arms
res["done_marker"] = "VERIFY DONE" in out
res["unpin"] = pin("auto")
with open(os.path.join(OUT, "s1_verify_rig.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({"n_arms": len(arms), "sclk_range": [min(smi_out), max(smi_out)] if smi_out else None,
                  "done": res["done_marker"]}, indent=1), flush=True)
beat("verification rig complete")
