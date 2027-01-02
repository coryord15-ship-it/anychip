import glob, json, os, re, statistics, subprocess, sys, threading, time

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.expanduser("~/battery-out/followup")
os.makedirs(WORK, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201 (card1, PCI 0000:03:00.0)",
                    "rocm": "7.2.4",
                    "toolchain": "hipcc -O3, --offload-arch=gfx1201",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z"),
                    "rig_basis": "followup rig rerun with sustained warmup: "
                                 "run 1's FB1 anchors read 5-6.5% under the "
                                 "settlement's while its two-add controls read "
                                 "+1.1-1.3% over - suspected cold-start clock "
                                 "ramp on the early arms. This run warms the "
                                 "card for ~2.5 s before timing and repeats "
                                 "the (960,1) FB1 anchors at the end."}}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def pin(level):
    try:
        r = subprocess.run(["sudo", "-n", "rocm-smi", f"--setperflevel={level}"],
                           capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()[:100]
    except Exception as e:
        return f"ERR {e}"

hwmon_files = sorted(glob.glob("/sys/class/drm/card1/device/hwmon/hwmon*/freq1_input"))
res["card1_hwmon_freq1"] = hwmon_files

CPP = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
typedef int i2 __attribute__((ext_vector_type(2)));
typedef int i8v __attribute__((ext_vector_type(8)));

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
  hipDeviceProp_t pr; hipGetDeviceProperties(&pr, dev);
  char bus[64]; hipDeviceGetPCIBusId(bus, 64, dev);
  printf("DEVICE idx=%d name=%s pci=%s\n", dev, pr.name, bus); fflush(stdout);
  hipMalloc(&dSink, 4); hipEventCreate(&e0); hipEventCreate(&e1);
  const int BASE = 20000;
  auto iters_for = [&](int blocks){ int it = (int)(960.0*BASE/blocks); return it<4000?4000:it; };
  // sustained warmup (~2.5 s of dense IU4 chain work), timed but not an arm
  {
    auto kern = chain_kernel<OpDIU4, 4>;
    kern<<<3072,32>>>(10, dSink); hipDeviceSynchronize();
    hipEventRecord(e0); kern<<<3072,32>>>(5000000, dSink); hipEventRecord(e1); hipDeviceSynchronize();
    float ms; hipEventElapsedTime(&ms, e0, e1);
    printf("WARM ms=%.1f\n", ms); fflush(stdout);
  }
  run<OpFB1IU4,1>("FB1_IU4_A", 960, BASE);
  run<OpFB1IU8,1>("FB1_IU8_A", 960, BASE);
  run<OpFB1IU4,4>("FB1_IU4", 3072, iters_for(3072));
  run<OpFB1IU4,8>("FB1_IU4", 3072, iters_for(3072));
  run<OpFB1IU8,4>("FB1_IU8", 3072, iters_for(3072));
  run<OpFB1IU8,8>("FB1_IU8", 3072, iters_for(3072));
  run<OpDIU4,8>("D_IU4", 3072, iters_for(3072));
  run<OpDIU8,8>("D_IU8", 3072, iters_for(3072));
  run<OpFB1IU4,1>("FB1_IU4_B", 960, BASE);
  run<OpFB1IU8,1>("FB1_IU8_B", 960, BASE);
  printf("FOLLOWUP2 DONE\n"); fflush(stdout);
  return 0;
}
'''

srcp = os.path.join(WORK, "followup_rig2.cpp")
with open(srcp, "w") as f:
    f.write(CPP)
res["pin"] = pin("high")
time.sleep(2)
beat("compiling followup rig 2")
with open(f"{WORK}/build2.log", "w") as _bf:
    subprocess.run(["/opt/rocm/bin/hipcc", "-O3", "--offload-arch=gfx1201", srcp, "-o", f"{WORK}/followup_rig2"],
                   stdout=_bf, stderr=subprocess.STDOUT, text=True, timeout=600, cwd=WORK)
_errs = [l for l in open(f"{WORK}/build2.log").read().splitlines() if "error" in l][:20]
rc = subprocess.CompletedProcess([], 0, stdout="\n".join(_errs) + ("\n" if _errs else ""), stderr="")
build_log = (rc.stdout + rc.stderr).strip()
res["build_tail"] = build_log[-1500:]
binp = os.path.join(WORK, "followup_rig2")
if not os.path.exists(binp):
    print("BUILD FAILED:", build_log[:2000], flush=True)
    res["unpin"] = pin("auto")
    with open(os.path.join(OUT, "followup_rig2.json"), "w") as f:
        json.dump(res, f, indent=1)
    sys.exit(0)

beat("running followup rig 2 (sampler on card1 hwmon)")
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
res["warm_line"] = next((ln for ln in out.splitlines() if ln.startswith("WARM")), None)
if samples:
    half = samples[len(samples)//2:]
    res["sclk_mhz"] = {"n": len(samples), "median": statistics.median(samples),
                       "min": min(samples), "max": max(samples),
                       "median_second_half": statistics.median(half)}
arms = []
pat = re.compile(r"ARM (\S+) blocks=(\d+) ilp=(\d+) iters=(\d+) vgpr=(\d+) ms=([\d.]+) gops=([\d.]+) tops_eff=([\d.]+)")
for line in out.splitlines():
    m = pat.match(line)
    if m:
        arms.append({"arm": m.group(1), "blocks": int(m.group(2)), "ilp": int(m.group(3)),
                     "iters": int(m.group(4)), "vgpr": int(m.group(5)), "ms": float(m.group(6)),
                     "gops": float(m.group(7)), "tops_eff": float(m.group(8))})
        beat(f"  {m.group(1)} b={m.group(2)} ilp={m.group(3)}: {m.group(7)} Gops/s, {m.group(8)} TOPS")
res["arms"] = arms
res["done_marker"] = "FOLLOWUP2 DONE" in out
res["unpin"] = pin("auto")

# ISA attempt on a relocatable device object (run-1 check failed on paths)
isa = {}
try:
    subprocess.run(["/opt/rocm/bin/hipcc", "-O3", "--offload-arch=gfx1201", "-c", os.path.join(WORK, 'followup_rig.cpp'), "-o", f"{WORK}/followup_rig.o"],
                   capture_output=True, text=True, timeout=600, cwd=WORK)
    dis = subprocess.run(["/opt/rocm/llvm/bin/llvm-objdump", "-d", os.path.join(WORK, "followup_rig.o")],
                         capture_output=True, text=True, timeout=300).stdout
    isa["objdump_d_chars"] = len(dis)
    isa["ds_load"] = len(re.findall(r"\bds_load", dis))
    isa["ds_read"] = len(re.findall(r"\bds_read", dis))
    isa["v_wmma"] = len(re.findall(r"v_wmma", dis))
    beat(f"ISA(.o): chars={isa['objdump_d_chars']} ds_load={isa['ds_load']} ds_read={isa['ds_read']} v_wmma={isa['v_wmma']}")
except Exception as e:
    isa["error"] = str(e)
res["isa"] = isa

with open(os.path.join(OUT, "followup_rig2.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({"n_arms": len(arms), "sclk": res.get("sclk_mhz"),
                  "warm": res["warm_line"], "isa": isa,
                  "done": res["done_marker"]}, indent=1), flush=True)
beat("followup rig 2 complete")
