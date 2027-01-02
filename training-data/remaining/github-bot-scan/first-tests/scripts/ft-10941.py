# Job: rocm-systems #10941 repro — hipMemcpy2DAsync tall/unaligned H2D hang test
# Run ONLY when the FP8-2000 campaign is finished (Cory's priority order).
# Geometry taken verbatim from PR #10940's hip-tests case
# Unit_hipMemcpy2DAsync_gfx1201_TallUnalignedH2D (w=272, h=4096, pitch=748)
# plus the PR's original hang example (w=272, h=360448, pitch=748).
import subprocess, os, sys, time, json

WORK = os.path.expanduser("~/first-tests/10941")
os.makedirs(WORK, exist_ok=True)
os.environ["HIP_VISIBLE_DEVICES"] = "0"  # 9070 XT only; program asserts gfx1201

SRC = r"""
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  size_t width  = (size_t)atol(argv[1]);
  size_t height = (size_t)atol(argv[2]);
  size_t pitch  = (size_t)atol(argv[3]);
  hipDeviceProp_t prop{};
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) { printf("NO_DEVICE\n"); return 2; }
  if (hipGetDeviceProperties(&prop, device) != hipSuccess) { printf("NO_PROP\n"); return 2; }
  printf("DEVICE %s\n", prop.gcnArchName);
  if (std::string(prop.gcnArchName).find("gfx1201") == std::string::npos) {
    printf("SKIP not gfx1201\n"); return 3;
  }
  void* d = nullptr;
  if (hipMalloc(&d, pitch * height) != hipSuccess) { printf("MALLOC_FAIL\n"); return 2; }
  std::vector<uint8_t> h(pitch * height, 0x5A);
  for (size_t y = 0; y < height; ++y)
    std::memset(h.data() + y * pitch, (int)(y & 0xFF), width);
  // pageable host source, exactly like the hip-tests case
  hipError_t e1 = hipMemcpy2DAsync(d, pitch, h.data(), pitch, width, height,
                                   hipMemcpyHostToDevice, hipStreamPerThread);
  printf("H2D_QUEUED err=%d\n", (int)e1); fflush(stdout);
  hipError_t e2 = hipStreamSynchronize(hipStreamPerThread);
  printf("H2D_SYNC err=%d\n", (int)e2); fflush(stdout);
  if (e1 != hipSuccess || e2 != hipSuccess) { printf("COPY_FAIL\n"); return 4; }
  std::vector<uint8_t> back(pitch * height, 0);
  hipError_t e3 = hipMemcpy2DAsync(back.data(), pitch, d, pitch, width, height,
                                   hipMemcpyDeviceToHost, hipStreamPerThread);
  hipError_t e4 = hipStreamSynchronize(hipStreamPerThread);
  printf("D2H_SYNC err=%d\n", (int)e4); fflush(stdout);
  if (e3 != hipSuccess || e4 != hipSuccess) { printf("COPY_FAIL\n"); return 4; }
  for (size_t y = 0; y < height; ++y)
    if (std::memcmp(back.data() + y * pitch, h.data() + y * pitch, width) != 0) {
      printf("DATA_MISMATCH row=%zu\n", y); return 5;
    }
  hipFree(d);
  printf("OK\n");
  return 0;
}
"""

def run(cmd, timeout, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                          timeout=timeout, **kw)

print("== build ==", flush=True)
with open(os.path.join(WORK, "repro.cpp"), "w") as f:
    f.write(SRC)
r = run(f"/opt/rocm/bin/hipcc -O2 -o {WORK}/repro {WORK}/repro.cpp", 600)
print((r.stdout + r.stderr)[-2000:], flush=True)
if r.returncode != 0:
    print("BUILD_FAILED"); sys.exit(1)
print(run("/opt/rocm/bin/hipcc --version | head -2; ls -la /opt/rocm/lib/libamdhip64.so*", 60).stdout, flush=True)

CONFIGS = [
    # (label, width, height, pitch, iterations, per-iter timeout s)
    ("A_reporter_reduced", 272, 4096,   748, 10, 30),
    ("B_reporter_original", 272, 360448, 748, 3, 60),
    ("C_control_aligned",  1024, 4096,  1024, 3, 30),
]

results = {}
gpu_wedged = False
for label, w, h, p, iters, tmo in CONFIGS:
    if gpu_wedged:
        results[label] = "SKIPPED_GPU_WEDGED"
        continue
    outcomes = []
    for i in range(iters):
        print(f"[{label}] iter {i+1}/{iters} w={w} h={h} pitch={p}", flush=True)
        try:
            rr = run(f"{WORK}/repro {w} {h} {p}", tmo)
            tail = (rr.stdout + rr.stderr).strip().splitlines()
            ok = rr.returncode == 0 and tail and tail[-1] == "OK"
            outcomes.append("OK" if ok else f"FAIL rc={rr.returncode} tail={tail[-3:]}")
            print("   ->", outcomes[-1], flush=True)
            if not ok:
                break
        except subprocess.TimeoutExpired:
            outcomes.append(f"HANG (killed at {tmo}s)")
            print("   -> HANG", flush=True)
            # sanity: is the GPU still alive for other work?
            try:
                s = run("timeout 20 /opt/rocm/bin/rocm-smi --showproductname | head -4", 40)
                alive = "9070" in s.stdout
            except Exception:
                alive = False
            print("   gpu-alive-after-hang:", alive, flush=True)
            if not alive:
                gpu_wedged = True
            break
    results[label] = outcomes

print("== summary ==", flush=True)
print(json.dumps(results, indent=1), flush=True)
with open(os.path.join(WORK, "results.json"), "w") as f:
    json.dump(results, f, indent=1)
hangs = any("HANG" in o for v in results.values() if isinstance(v, list) for o in v)
print("VERDICT:", "REPRODUCED" if hangs else "CLEAN (unless FAILs above)", flush=True)
print("FT10941_DONE", flush=True)
