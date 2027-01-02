import glob, json, os, re, statistics, subprocess, sys, threading, time

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.expanduser("~/battery-out/followup")
os.makedirs(WORK, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201 (card1, PCI 0000:03:00.0)",
                    "rocm": "7.2.4",
                    "toolchain": "hipcc -O3, --offload-arch=gfx1201",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z"),
                    "rig_basis": "follow-up to the settlement session: FB1 "
                                 "(single accumulator-feedback-add) dense "
                                 "integer arms at best configs + LDS-fed "
                                 "F16 WMMA issue attempt. Chain kernel and "
                                 "dense op structs byte-identical to "
                                 "verify/settle rigs; FB1 = dense op minus "
                                 "the second feedback add "
                                 "(b[1] += (c[7]&1) dropped)."}}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def pin(level):
    try:
        r = subprocess.run(["sudo", "-n", "rocm-smi", f"--setperflevel={level}"],
                           capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()[:100]
    except Exception as e:
        return f"ERR {e}"

# --- device attribution recon (endpoint-keyed, settlement discipline) ---
card1 = os.path.realpath("/sys/class/drm/card1/device")
res["card1_pci"] = card1
hwmon_files = sorted(glob.glob("/sys/class/drm/card1/device/hwmon/hwmon*/freq1_input"))
res["card1_hwmon_freq1"] = hwmon_files
beat(f"card1 pci={card1} hwmon={hwmon_files}")

CPP = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
typedef int i2 __attribute__((ext_vector_type(2)));
typedef int i8v __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));

// ---- dense, two feedback adds (control; byte-identical to verify/settle rigs)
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
// ---- FB1: single feedback add (the b[1] add dropped) - matches settle rig FB1 arms
struct OpFB1IU8 {
  i2 a, b; i8v c;
  __device__ void init(int seed){ a[0]=a[1]=0x01010101+seed; b[0]=b[1]=0x01010101; c[0]=c[1]=c[2]=c[3]=c[4]=c[5]=c[6]=c[7]=0; }
  __device__ void step(){ c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false,a,false,b,c,false); a[0] += (c[0]&1); }
  __device__ int sink(){ return c[0]; }
  static constexpr double MACS = 4096.0;
};
struct OpFB1IU4 {
  i2 a, b; i8v c;
  __device__ void init(int seed){ a[0]=a[1]=0x11111111+seed; b[0]=b[1]=0x11111111; c[0]=c[1]=c[2]=c[3]=c[4]=c[5]=c[6]=c[7]=0; }
  __device__ void step(){ c = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(false,a,false,b,c,false); a[0] += (c[0]&1); }
  __device__ int sink(){ return c[0]; }
  static constexpr double MACS = 8192.0;
};

// ---------------- chain kernel (identical to verify/settle) ----------------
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

// ---------------- LDS-fed F16 WMMA kernel ----------------
// Per-wave private LDS region (2048 halves). Each step loads both operand
// fragments from LDS at a data-dependent offset (rot advances by an
// accumulator-derived amount each iteration, so the loads cannot be
// hoisted out of the loop), issues ILP independent wmma chains, RU of
// which may share one loaded fragment pair (register reuse, as a real
// GEMM kernel reuses a loaded fragment across accumulators).
template<int ILP, int RU>
__global__ void lds_f16_kernel(int iters, float* sink){
  __shared__ _Float16 lds[8][2048];
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  _Float16* flat = &lds[0][0];
  for(int i = threadIdx.x; i < 8*2048; i += blockDim.x){
    flat[i] = (_Float16)(0.5f + (i % 7) * 0.125f);
  }
  __syncthreads();
  f8 c[ILP*RU];
  float fb[ILP*RU];
  #pragma unroll
  for(int j=0;j<ILP*RU;j++){ for(int k=0;k<8;k++) c[j][k]=0.0f; fb[j]=0.0f; }
  int rot = lane * 8;
  for(int it=0; it<iters; it++){
    #pragma unroll
    for(int j=0;j<ILP;j++){
      int addr = (rot + j*512) & 2047;
      h8 a = *(const h8*)(&lds[wave][addr]);
      h8 b = *(const h8*)(&lds[wave][(addr + 1024) & 2047]);
      #pragma unroll
      for(int r=0;r<RU;r++){
        int idx = j*RU + r;
        h8 aa = a; aa[0] = (_Float16)((float)aa[0] + fb[idx]);
        c[idx] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aa, b, c[idx]);
        fb[idx] = (float)((int)c[idx][0] & 1);
      }
    }
    rot = (rot + (((int)c[0][0] & 1) * 8) + 8) & 2047;
  }
  float s = 0.0f;
  #pragma unroll
  for(int j=0;j<ILP*RU;j++) s += c[j][0] + fb[j];
  if(s == -12345.0f) sink[0] = s;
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

template<int ILP, int RU>
void run_lds(const char* name, int waves, int iters){
  auto kern = lds_f16_kernel<ILP, RU>;
  hipFuncAttributes attr; hipFuncGetAttributes(&attr, (const void*)kern);
  int blocks = waves / 8;
  kern<<<blocks,256>>>(10, dSink); hipDeviceSynchronize();
  hipEventRecord(e0); kern<<<blocks,256>>>(iters, dSink); hipEventRecord(e1); hipDeviceSynchronize();
  float ms; hipEventElapsedTime(&ms, e0, e1);
  double ops = (double)waves * iters * ILP * RU;
  double gops = ops/(ms/1000.0)/1e9;
  double tops = ops * 4096.0 * 2.0/(ms/1000.0)/1e12;
  printf("ARM %s blocks=%d waves=%d ilp=%d ru=%d iters=%d vgpr=%d lds=%d ms=%.3f gops=%.2f tops_eff=%.1f\n",
         name, blocks, waves, ILP, RU, iters, attr.numRegs, (int)attr.sharedSizeBytes, ms, gops, tops); fflush(stdout);
}

int main(){
  int ndev=0; hipGetDeviceCount(&ndev); int dev=-1;
  for(int i=0;i<ndev;i++){ hipDeviceProp_t pr; hipGetDeviceProperties(&pr,i);
    if(std::string(pr.name).find("9070 XT")!=std::string::npos){ dev=i; break; } }
  if(dev<0){ printf("NO 9070\n"); return 3; }
  hipSetDevice(dev);
  hipDeviceProp_t pr; hipGetDeviceProperties(&pr, dev);
  char bus[64]; hipDeviceGetPCIBusId(bus, 64, dev);
  printf("DEVICE idx=%d name=%s pci=%s\n", dev, pr.name, bus); fflush(stdout);
  hipMalloc(&dSink, 4); hipEventCreate(&e0); hipEventCreate(&e1);
  const int BASE = 20000;
  auto iters_for = [&](int blocks){ int it = (int)(960.0*BASE/blocks); return it<4000?4000:it; };
  // FB1 controls at the settlement's measured config (anchor check)
  run<OpFB1IU4,1>("FB1_IU4", 960, BASE);
  run<OpFB1IU8,1>("FB1_IU8", 960, BASE);
  // FB1 ladder
  run<OpFB1IU4,4>("FB1_IU4", 960, BASE);
  run<OpFB1IU4,8>("FB1_IU4", 960, BASE);
  run<OpFB1IU8,4>("FB1_IU8", 960, BASE);
  run<OpFB1IU8,8>("FB1_IU8", 960, BASE);
  run<OpFB1IU4,1>("FB1_IU4", 3072, iters_for(3072));
  run<OpFB1IU4,4>("FB1_IU4", 3072, iters_for(3072));
  run<OpFB1IU4,8>("FB1_IU4", 3072, iters_for(3072));
  run<OpFB1IU8,1>("FB1_IU8", 3072, iters_for(3072));
  run<OpFB1IU8,4>("FB1_IU8", 3072, iters_for(3072));
  run<OpFB1IU8,8>("FB1_IU8", 3072, iters_for(3072));
  // two-feedback controls at the settlement's best config (same-job anchors)
  run<OpDIU4,8>("D_IU4", 3072, iters_for(3072));
  run<OpDIU8,8>("D_IU8", 3072, iters_for(3072));
  // LDS-fed F16 attempt
  run_lds<4,1>("LDS_F16", 960, BASE);
  run_lds<4,1>("LDS_F16", 3072, iters_for(3072));
  run_lds<8,1>("LDS_F16", 3072, iters_for(3072));
  run_lds<4,4>("LDS_F16_RU4", 3072, iters_for(3072));
  run_lds<4,1>("LDS_F16", 6144, iters_for(6144));
  printf("FOLLOWUP DONE\n"); fflush(stdout);
  return 0;
}
'''

srcp = os.path.join(WORK, "followup_rig.cpp")
with open(srcp, "w") as f:
    f.write(CPP)
res["pin"] = pin("high")
time.sleep(2)
beat("compiling followup rig")
with open(f"{WORK}/build.log", "w") as _bf:
    subprocess.run(["/opt/rocm/bin/hipcc", "-O3", "--offload-arch=gfx1201", srcp, "-o", f"{WORK}/followup_rig"],
                   stdout=_bf, stderr=subprocess.STDOUT, text=True, timeout=600, cwd=WORK)
_errs = [l for l in open(f"{WORK}/build.log").read().splitlines() if "error" in l][:20]
rc = subprocess.CompletedProcess([], 0, stdout="\n".join(_errs) + ("\n" if _errs else ""), stderr="")
build_log = (rc.stdout + rc.stderr).strip()
res["build_tail"] = build_log[-1500:]
binp = os.path.join(WORK, "followup_rig")
if not os.path.exists(binp):
    print("BUILD FAILED:", build_log[:2000], flush=True)
    res["unpin"] = pin("auto")
    with open(os.path.join(OUT, "followup_rig.json"), "w") as f:
        json.dump(res, f, indent=1)
    sys.exit(0)

# ISA check: are ds_read instructions actually present (anti-hoisting evidence)?
try:
    dis = subprocess.run(["/opt/rocm/bin/llvm-objdump", "-d", binp],
                         capture_output=True, text=True, timeout=300).stdout
    res["isa_ds_read_count"] = len(re.findall(r"\bds_read", dis))
    res["isa_ds_load_count"] = len(re.findall(r"\bds_load", dis))
    res["isa_wmma_count"] = len(re.findall(r"v_wmma", dis))
    beat(f"ISA: ds_read={res['isa_ds_read_count']} ds_load={res['isa_ds_load_count']} v_wmma={res['isa_wmma_count']}")
except Exception as e:
    res["isa_check_error"] = str(e)

beat("running followup rig (sclk sampler on card1 hwmon)")
samples = []
stop = threading.Event()
def sampler():
    if not hwmon_files:
        return
    p = hwmon_files[0]
    while not stop.is_set():
        try:
            with open(p) as f:
                v = int(f.read().strip())
            samples.append(v / 1e6 if v > 100000 else float(v))
        except Exception:
            pass
        time.sleep(0.01)
th = threading.Thread(target=sampler, daemon=True)
th.start()
r = subprocess.run([binp], capture_output=True, text=True, timeout=1200)
stop.set(); th.join(timeout=2)
out = r.stdout + r.stderr
res["device_line"] = next((ln for ln in out.splitlines() if ln.startswith("DEVICE")), None)
if samples:
    res["sclk_mhz"] = {"n": len(samples), "median": statistics.median(samples),
                       "min": min(samples), "max": max(samples)}
arms = []
pat = re.compile(r"ARM (\S+) blocks=(\d+)(?: waves=(\d+))? ilp=(\d+)(?: ru=(\d+))? iters=(\d+) vgpr=(\d+)(?: lds=(\d+))? ms=([\d.]+) gops=([\d.]+) tops_eff=([\d.]+)")
for line in out.splitlines():
    m = pat.match(line)
    if m:
        arms.append({"arm": m.group(1), "blocks": int(m.group(2)),
                     "waves": int(m.group(3)) if m.group(3) else int(m.group(2)),
                     "ilp": int(m.group(4)), "ru": int(m.group(5)) if m.group(5) else 1,
                     "iters": int(m.group(6)), "vgpr": int(m.group(7)),
                     "lds_bytes": int(m.group(8)) if m.group(8) else None,
                     "ms": float(m.group(9)), "gops": float(m.group(10)),
                     "tops_eff": float(m.group(11))})
        beat(f"  {m.group(1)} b={m.group(2)} ilp={m.group(4)} ru={m.group(5) or 1}: {m.group(10)} Gops/s, {m.group(11)} TOPS")
res["arms"] = arms
res["done_marker"] = "FOLLOWUP DONE" in out
res["unpin"] = pin("auto")
with open(os.path.join(OUT, "followup_rig.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({"n_arms": len(arms),
                  "sclk_median": res.get("sclk_mhz", {}).get("median"),
                  "device_line": res["device_line"],
                  "done": res["done_marker"]}, indent=1), flush=True)
beat("followup rig complete")
