#!/usr/bin/env python3
"""Battery session 2 — census tails + recon.
Sections: device attribution, HIP int-shader GEMM existence/rates,
mixed fp8/bf8 WMMA 16x16x16 exposure refinement, CPU anchors
(FP128/FP80), GGUF vehicle type list + dequant-oracle attempt,
box recon for later legs. Fail-soft per section.
Boundary: gfx1201, ROCm 7.2.4, pinned high for timed arms, sclk
sampled from the measured card's own hwmon (PCI-resolved)."""
import json, os, re, subprocess, sys, time, threading

# NOTE (Jan 2, 2027): this lane originally drove its probes through a
# shell-string helper. It was rewritten to argv-list subprocess calls
# because pr-guard bars shell invocation in this repo. Each call site keeps
# the original semantics (2>/dev/null, 2>&1, pipes to head/grep/sort,
# && chains) reproduced in Python; outputs land in the same res[]
# fields in the same order.

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.expanduser("~/battery-out/s2")
os.makedirs(WORK, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201", "rocm": "7.2.4",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def run(argv, timeout=600, cwd=WORK, merge=False, drop_err=False):
    """Run one command as an argv list (no shell). Returns
    (rc, stdout+stderr) — the old sh() contract. merge=True folds
    stderr into stdout (2>&1); drop_err=True discards it (2>/dev/null)."""
    try:
        r = subprocess.run(argv, stdout=subprocess.PIPE, text=True,
                           timeout=timeout, cwd=cwd,
                           stderr=(subprocess.STDOUT if merge else
                                   subprocess.DEVNULL if drop_err else
                                   subprocess.PIPE))
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
def head(text, n=10):
    """First n lines of text, like head (default 10)."""
    return "".join(text.splitlines(keepends=True)[:n])
def grep_lines(text, needle, ignore_case=False):
    if ignore_case:
        return "".join(l for l in text.splitlines(keepends=True)
                       if needle.lower() in l.lower())
    return "".join(l for l in text.splitlines(keepends=True)
                   if needle in l)
def grep_after(text, needle, after):
    """grep -A<after>: matching lines plus <after> following lines."""
    lines = text.splitlines(keepends=True)
    keep = set()
    for i, l in enumerate(lines):
        if needle in l:
            keep.update(range(i, min(len(lines), i + after + 1)))
    return "".join(lines[i] for i in sorted(keep))

# ---------- device attribution: PCI endpoint is the identity ----------
def hwmon_for_pci(pci):
    for card in os.listdir('/sys/class/drm'):
        dev = f'/sys/class/drm/{card}/device'
        try:
            rp = os.path.realpath(dev)
        except OSError:
            continue
        if rp.rstrip('/').endswith(pci):
            hw = os.path.join(dev, 'hwmon')
            if os.path.isdir(hw):
                for h in os.listdir(hw):
                    p = os.path.join(hw, h, 'freq1_input')
                    if os.path.exists(p):
                        return p
    return None

PCI_9070 = '0000:03:00.0'
SCLK = hwmon_for_pci(PCI_9070)
res['attribution'] = {'pci_9070': PCI_9070, 'sclk_path': SCLK}
beat(f"attribution: 9070 sclk path = {SCLK}")

samples = []
sampling = threading.Event()
def sampler():
    while not sampling.is_set():
        try:
            with open(SCLK) as f:
                samples.append(int(f.read().strip()) // 10 ** 6)
        except Exception:
            pass
        time.sleep(0.01)

def pin(level):
    rc, out = run(["sudo", "-n", "rocm-smi", f"--setperflevel={level}"],
                  timeout=60)
    return out.strip()[:150]

# ---------- recon ----------
beat("recon")
rc, out = run(["ls", "/mnt/nvme-stage/models/llm"], drop_err=True)
out += "--\n"
_, o = run(["ls", os.path.expanduser("~/models")], drop_err=True)
out += o + "--\n"
_, o = run(["ls", os.path.expanduser("~/.cache/huggingface/hub")],
           drop_err=True)
out += o + "--\n"
_, o = run(["find", "/mnt/nvme-stage/models", "-maxdepth", "3",
            "-name", "*.gguf"], drop_err=True)
out += head(o, 8) + "--\n"
_, o = run(["ls", os.path.expanduser("~/wave4-llama")], drop_err=True)
out += o
_, o = run(["ls", os.path.expanduser("~/wave4-llama/src")], drop_err=True)
out += head(o)
res['recon_models'] = out[:2500]
_, o = run(["python3", "-c", 'import gguf; print("gguf-pkg", gguf.__version__)'],
           merge=True)
out = head(o, 2)
_, o = run([os.path.expanduser("~/torch211-venv/bin/python"), "-c",
            'import gguf; print("venv gguf ok")'], merge=True)
out += head(o, 2)
_, o = run(["python3", "-c", 'import numpy; print("sys numpy", numpy.__version__)'],
           merge=True)
out += head(o, 2)
_, o = run(["which", "glslangValidator", "gcc", "g++"], drop_err=True)
out += o
_, o = run(["ldconfig", "-p"])
out += head(grep_lines(o, "quadmath", ignore_case=True), 2)
_, o = run(["vulkaninfo", "--summary"], drop_err=True)
out += head(grep_after(o, "deviceName", 1), 12)
res['recon_tools'] = out[:2000]

# ---------- CPU anchors: FP128 (libquadmath) + FP80 ----------
beat("CPU anchors")
csrc = r'''
#include <stdio.h>
#include <quadmath.h>
int main(void) {
  __float128 a = 1.0Q/3.0Q, b = 2.0Q/3.0Q, c = a + b;
  char buf[128]; quadmath_snprintf(buf, sizeof buf, "%.30Qe", c);
  printf("fp128_1/3+2/3=%s\n", buf);
  printf("sizeof_long_double=%zu\n", sizeof(long double));
  long double x = 1.0L/3.0L;
  printf("fp80_1/3_hex=%La\n", x);
  return 0;
}'''
open(os.path.join(WORK, 'anchors.c'), 'w').write(csrc)
rc, out = run(["gcc", "anchors.c", "-lquadmath", "-o", "anchors"],
              merge=True)
if rc == 0:
    rc, o = run(["./anchors"])
    out += o
res['cpu_anchors'] = {'rc': rc, 'out': out.strip()[:400]}

# ---------- GGUF vehicle type list ----------
beat("GGUF vehicle census")
_, o = run(["grep", "-n", "GGML_TYPE_",
            os.path.expanduser("~/wave4-llama/src/ggml/include/ggml.h")],
           drop_err=True)
out = head(o, 80)
out += "--TREE--\n"
_, o = run(["ls", os.path.expanduser("~/wave4-llama/src")], drop_err=True)
out += head(o, 5)
_, o = run(["find", os.path.expanduser("~/wave4-llama"), "-name",
            "libggml*.a"], drop_err=True)
out += head(o, 6)
res['gguf_vehicle_raw'] = out[:3000]

# ---------- exposure refinement: mixed fp8/bf8 WMMA at 16x16x16 ----------
beat("exposure refinement: mixed WMMA 16x16x16")
CANDS = [
    "__builtin_amdgcn_wmma_f32_16x16x16_fp8_bf8_w32_gfx12",
    "__builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12",
    "__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12",   # control YES (s1)
    "__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12",       # control YES (s1)
    "__builtin_amdgcn_wmma_f32_16x16x16_zz9_w32_gfx12",       # control NO
]
src = "\n".join(
    f"#if __has_builtin({n})\nTOKEN_YES_{i}\n#else\nTOKEN_NO_{i}\n#endif"
    for i, n in enumerate(CANDS)) + "\n"
open(os.path.join(WORK, 'hasb2.cpp'), 'w').write(src)
rc, out = run(["/opt/rocm/bin/hipcc", "-x", "hip", "--offload-arch=gfx1201",
               "--cuda-device-only", "-E", "hasb2.cpp", "-o", "hasb2.ii"])
ii = ''
try:
    ii = open(os.path.join(WORK, 'hasb2.ii')).read()
except OSError:
    pass
hasb = {n: (f"TOKEN_YES_{i}" in ii) for i, n in enumerate(CANDS)}
res['exposure_mixed_wmma'] = hasb
beat(f"mixed WMMA: {hasb}")
# tier-2 call probe if a mixed spelling is present
for nm, a_ty in (("fp8_bf8", "fp8"), ("bf8_fp8", "bf8")):
    key = f"__builtin_amdgcn_wmma_f32_16x16x16_{nm}_w32_gfx12"
    if not hasb.get(key):
        continue
    other = "bf8" if nm == "fp8_bf8" else "fp8"
    code = ('#include <hip/hip_runtime.h>\n#include <cstdint>\n'
            'typedef float v8f32 __attribute__((ext_vector_type(8)));\n'
            'typedef int v2i32 __attribute__((ext_vector_type(2)));\n'
            '__global__ void k(const int* a, const int* b, float* c) {\n'
            '  v2i32 A = {a[0], a[1]}; v2i32 B = {b[0], b[1]};\n'
            '  v8f32 C = {0,0,0,0,0,0,0,0};\n'
            f'  C = __builtin_amdgcn_wmma_f32_16x16x16_{nm}_w32_gfx12(A, B, C);\n'
            '  reinterpret_cast<v8f32*>(c)[0] = C;\n}\n'
            'int main() { return 0; }\n')
    fn = f'call_{nm}.cpp'
    open(os.path.join(WORK, fn), 'w').write(code)
    rc, out = run(["/opt/rocm/bin/hipcc", "-x", "hip",
                   "--offload-arch=gfx1201", "-c", fn, "-o", f"{fn}.o"],
                  merge=True)
    dis = ''
    if rc == 0:
        rc2, o = run(["/opt/rocm/llvm/bin/llvm-objdump", "-d", f"{fn}.o"],
                     drop_err=True)
        found = []
        for line in o.splitlines():
            found += re.findall(r"v_wmma[^ ]*", line)
        out2 = "".join(s + "\n" for s in sorted(set(found))[:4])
        dis = out2.strip()
    res.setdefault('exposure_mixed_calls', {})[nm] = {
        'compiles': rc == 0, 'instr': dis, 'err': out[:200] if rc != 0 else ''}

# ---------- HIP integer shader GEMM existence + rate class ----------
beat("HIP int shader GEMM")
res['pin'] = pin('high')
time.sleep(2)
sampling.clear(); samples.clear()
th = threading.Thread(target=sampler, daemon=True); th.start()
hip = r'''
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <chrono>
template <typename T, typename ACC>
__global__ void gemm(const T* A, const T* B, ACC* C, int M, int N, int K) {
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= M || c >= N) return;
  ACC acc = 0;
  for (int k = 0; k < K; k++) acc += (ACC)A[r * K + k] * (ACC)B[k * N + c];
  C[r * N + c] = acc;
}
template <typename T, typename ACC>
double run(int M, const char* nm) {
  T *a, *b; ACC *c;
  hipMalloc(&a, (size_t)M * M * sizeof(T)); hipMalloc(&b, (size_t)M * M * sizeof(T));
  hipMalloc(&c, (size_t)M * M * sizeof(ACC));
  dim3 bs(16, 16), gs(M / 16, M / 16);
  gemm<T, ACC><<<gs, bs>>>(a, b, c, M, M, M); hipDeviceSynchronize();
  auto t0 = std::chrono::steady_clock::now();
  int reps = 20;
  for (int i = 0; i < reps; i++) gemm<T, ACC><<<gs, bs>>>(a, b, c, M, M, M);
  hipDeviceSynchronize();
  auto t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
  double gops = 2.0 * M * M * M / ms / 1e6;
  printf("%s %d^3 ms=%.3f GOPS=%.2f\n", nm, M, ms, gops);
  hipFree(a); hipFree(b); hipFree(c);
  return gops;
}
int main() {
  run<int32_t, int32_t>(1024, "INT32");
  run<int64_t, int64_t>(1024, "INT64");
  run<int16_t, int32_t>(1024, "INT16_i32acc");
  run<uint8_t, int32_t>(1024, "UINT8_i32acc");
  return 0;
}
'''
open(os.path.join(WORK, 'intgemm.cpp'), 'w').write(hip)
rc, out = run(["/opt/rocm/bin/hipcc", "-O3", "--offload-arch=gfx1201",
               "intgemm.cpp", "-o", "intgemm"], merge=True)
if rc == 0:
    rc, o = run(["./intgemm"])
    out += o
res['int_gemm'] = {'rc': rc, 'out': out.strip()[:800]}
sampling.set()
if samples:
    ss = sorted(samples)
    res['sclk_during_int_gemm'] = {'median': ss[len(ss) // 2], 'n': len(ss),
                                    'min': ss[0], 'max': ss[-1]}
res['unpin'] = pin('auto')
beat(f"int gemm done rc={rc}; sclk={res.get('sclk_during_int_gemm')}")

with open(os.path.join(OUT, 's2_census_tails.json'), 'w') as f:
    json.dump(res, f, indent=1)
print(json.dumps({k: (str(v)[:300]) for k, v in res.items()}, indent=1), flush=True)
beat("census tails complete")
