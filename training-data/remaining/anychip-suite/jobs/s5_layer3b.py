#!/usr/bin/env python3
"""Battery session 5 — Layer 3 part B: HIP intrinsic lane
(hip_fp8.h struct constructors + the free cvt function if the
header exposes one; saturation arms separated) and the Triton
retry with literal dtypes. Same probes/definition as part A.
Device: RX 9070 XT gfx1201 (HIP device 0, name-asserted)."""
import base64, json, os, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.join(OUT, "s5", "l3b")
os.makedirs(WORK, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201 (HIP device 0)",
                    "stack": "ROCm 7.2.4 hip_fp8.h, hipcc; triton (torch-bundled)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def sh(cmd, timeout=600):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=WORK)
        return r.returncode, (r.stdout + r.stderr)
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

P = json.loads(r'''{"bits_b64": "TRAINING_PAYLOAD payloads/85b7d75bc9b2b198.b64.txt", "class_legend": ["boundary", "exact", "f16bf16", "midpoint", "rand_hot", "rand_logspread", "rand_unit", "rand_weight", "special_inf", "special_nan", "special_negzero", "special_zero", "subnormal"], "class_codes": "TRAINING_PAYLOAD payloads/57e39ea65a5f5b4e.b64.txt", "expected_b64": {"E4M3FN": "TRAINING_PAYLOAD payloads/5b52737bcb2359c7.b64.txt", "E5M2": "TRAINING_PAYLOAD payloads/519eb11ecd28fb22.b64.txt", "E4M3FNUZ": "TRAINING_PAYLOAD payloads/e8f5dc8aa9bd4f3d.b64.txt", "E5M2FNUZ": "TRAINING_PAYLOAD payloads/6940ce31cbdba8d7.b64.txt"}, "n": 4956}''')
bits = np.frombuffer(base64.b64decode(P['bits_b64']), dtype='<u4')
classes = [P['class_legend'][ord(ch) - 65] for ch in P['class_codes']]
EXP = {nm: np.frombuffer(base64.b64decode(b), dtype=np.uint8)
       for nm, b in P['expected_b64'].items()}
x32 = bits.view(np.float32).copy()
N = len(bits)
np.save(os.path.join(WORK, 'probes.npy'), x32)

NANPAT = {'E4M3FN': lambda c: c == 0x7F or c == 0xFF,
          'E5M2': lambda c: (c & 0x7F) > 0x7C,
          'E4M3FNUZ': lambda c: c == 0x80 or c == 0xFF,
          'E5M2FNUZ': lambda c: c == 0x80 or c == 0xFF}
def compare(codes, nm):
    exp = EXP[nm].astype(np.uint32)
    codes = codes.astype(np.uint32)
    mism = codes != exp
    nanrow = np.array([cl == 'special_nan' for cl in classes])
    classmatch = np.array([bool(NANPAT[nm](int(c))) for c in codes])
    mism_eff = mism & ~(nanrow & classmatch)
    by_class = {}
    for cl in sorted(set(classes)):
        m = np.array([c == cl for c in classes])
        by_class[cl] = {'n': int(m.sum()), 'mismatch': int((mism_eff & m).sum())}
    rows = []
    directed = ~np.array([cl.startswith('rand') for cl in classes])
    for i in np.where(mism_eff & directed)[0]:
        rows.append({'i': int(i), 'x': float(x32[i]), 'class': classes[i],
                     'lane': int(codes[i]), 'expected': int(exp[i])})
    return {'mismatch': int(mism_eff.sum()), 'mismatch_exact': int(mism.sum()),
            'by_class': by_class, 'directed_mismatches': rows[:60]}
lanes = {}

# ---------- header recon (recorded) ----------
HDR = "/opt/rocm-7.2.4/include/hip/amd_detail/amd_hip_fp8.h"
rc, out = sh(f"grep -n 'float_to_fp8\\|fp8_to_float\\|__cvt\\|cvt_' {HDR} | head -20; "
             f"sed -n '680,745p' {HDR}")
res['header_recon'] = out[:2500]
beat("header recon recorded")

# ---------- HIP lane ----------
CPP = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>
#include <cstdio>
#include <cstring>
__global__ void cvt(const float* x, unsigned char* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    // 8 arms: 4 interpretations x {NOSAT, SATFINITE} via the
    // header's public cvt function (the struct constructors all
    // route through it with SATFINITE).
    out[i * 8 + 0] = __hip_cvt_float_to_fp8(v, __HIP_NOSAT, __HIP_E4M3);
    out[i * 8 + 1] = __hip_cvt_float_to_fp8(v, __HIP_SATFINITE, __HIP_E4M3);
    out[i * 8 + 2] = __hip_cvt_float_to_fp8(v, __HIP_NOSAT, __HIP_E5M2);
    out[i * 8 + 3] = __hip_cvt_float_to_fp8(v, __HIP_SATFINITE, __HIP_E5M2);
    out[i * 8 + 4] = __hip_cvt_float_to_fp8(v, __HIP_NOSAT, __HIP_E4M3_FNUZ);
    out[i * 8 + 5] = __hip_cvt_float_to_fp8(v, __HIP_SATFINITE, __HIP_E4M3_FNUZ);
    out[i * 8 + 6] = __hip_cvt_float_to_fp8(v, __HIP_NOSAT, __HIP_E5M2_FNUZ);
    out[i * 8 + 7] = __hip_cvt_float_to_fp8(v, __HIP_SATFINITE, __HIP_E5M2_FNUZ);
}
int main(int argc, char** argv) {
    int dev = 0; hipSetDevice(dev);
    hipDeviceProp_t p; hipGetDeviceProperties(&p, dev);
    printf("DEV %s\n", p.name);
    FILE* f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END);
    long nb = ftell(f); fseek(f, 0, SEEK_SET);
    int n = nb / 4;
    float* hx = (float*)malloc(nb);
    if (fread(hx, 1, nb, f) != (size_t)nb) return 2;
    fclose(f);
    float* dx; unsigned char* dout;
    hipMalloc(&dx, nb); hipMalloc(&dout, (size_t)n * 8);
    hipMemcpy(dx, hx, nb, hipMemcpyHostToDevice);
    cvt<<<(n + 255) / 256, 256>>>(dx, dout, n);
    hipError_t e = hipDeviceSynchronize();
    if (e != hipSuccess) { printf("HIPERR %s\n", hipGetErrorString(e)); return 3; }
    unsigned char* hout = (unsigned char*)malloc((size_t)n * 8);
    hipMemcpy(hout, dout, (size_t)n * 8, hipMemcpyDeviceToHost);
    FILE* o = fopen(argv[2], "wb"); fwrite(hout, 1, (size_t)n * 8, o); fclose(o);
    printf("DONE n=%d\n", n);
    return 0;
}
"""
with open(os.path.join(WORK, 'hip_lane.cpp'), 'w') as f:
    f.write(CPP)
rc, out = sh("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -o hip_lane hip_lane.cpp > build.log 2>&1; echo rc=$?; tail -5 build.log")
res['hip_build'] = out[-500:]
beat(f"hip build: {out.strip()[-200:]}")
if 'rc=0' in out:
    x32.astype('<f4').tofile(os.path.join(WORK, 'probes.bin'))
    rc, out = sh("./hip_lane probes.bin codes.bin")
    beat(f"hip run rc={rc}: {out.strip()[-200:]}")
    res['hip_run'] = out.strip()[-300:]
    if rc == 0 and '9070' in out:
        raw = np.fromfile(os.path.join(WORK, 'codes.bin'), dtype=np.uint8).reshape(-1, 8)
        arms = (('E4M3FN', 0, 'nosat'), ('E4M3FN', 1, 'sat'),
                ('E5M2', 2, 'nosat'), ('E5M2', 3, 'sat'),
                ('E4M3FNUZ', 4, 'nosat'), ('E4M3FNUZ', 5, 'sat'),
                ('E5M2FNUZ', 6, 'nosat'), ('E5M2FNUZ', 7, 'sat'))
        for nm, j, sat in arms:
            lanes[f'hip_{sat}_{nm}'] = compare(raw[:, j], nm)
            beat(f"hip {sat} {nm}: mism {lanes[f'hip_{sat}_{nm}']['mismatch']}")
    else:
        res['hip_wall'] = f"run failed or wrong device: {out[-300:]}"
else:
    res['hip_wall'] = f"compile failed: {out[-800:]}"
res['lanes'] = lanes

# ---------- Triton retry (literal dtypes) ----------
beat("triton retry")
try:
    import torch, triton, triton.language as tl
    dev = torch.device('cuda:0')
    xt = torch.tensor(x32, device=dev)
    modsrc = """
import triton, triton.language as tl
@triton.jit
def k_e4m3fn(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = x.to(tl.float8e4nv)
    tl.store(o_ptr + offs, y.to(tl.int16, bitcast=True), mask=m)
@triton.jit
def k_e5m2(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = x.to(tl.float8e5)
    tl.store(o_ptr + offs, y.to(tl.int16, bitcast=True), mask=m)
@triton.jit
def k_e4m3fnuz(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = x.to(tl.float8e4b8)
    tl.store(o_ptr + offs, y.to(tl.int16, bitcast=True), mask=m)
@triton.jit
def k_e5m2fnuz(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = x.to(tl.float8e5b16)
    tl.store(o_ptr + offs, y.to(tl.int16, bitcast=True), mask=m)
"""
    with open(os.path.join(WORK, 'tritk.py'), 'w') as f:
        f.write(modsrc)
    sys.path.insert(0, WORK)
    import tritk
    def mk(dt_expr, out_dtype):
        return {'tl.float8e4nv': tritk.k_e4m3fn, 'tl.float8e5': tritk.k_e5m2,
                'tl.float8e4b8': tritk.k_e4m3fnuz,
                'tl.float8e5b16': tritk.k_e5m2fnuz}[dt_expr]
    for nm, expr in (('E4M3FN', 'tl.float8e4nv'), ('E5M2', 'tl.float8e5'),
                     ('E4M3FNUZ', 'tl.float8e4b8'), ('E5M2FNUZ', 'tl.float8e5b16')):
        key = f'triton2_{nm}'
        try:
            k = mk(expr, None)
            out = torch.empty(N, dtype=torch.int16, device=dev)
            k[((N + 1023) // 1024,)](xt, out, N, BLOCK=1024)
            torch.cuda.synchronize()
            codes = (out.cpu().numpy() & 0xFF).astype(np.uint8)
            lanes[key] = compare(codes, nm)
            beat(f"triton2 {nm}: mism {lanes[key]['mismatch']}")
        except Exception as ex:
            lanes[key] = {'wall': f'{type(ex).__name__}: {str(ex)[:1200]}'}
            beat(f"triton2 {nm}: WALL {str(ex)[:150]}")
except Exception as ex:
    res['triton2_wall'] = f'{type(ex).__name__}: {str(ex)[:300]}'
res['lanes'] = lanes

with open(os.path.join(OUT, 's5_layer3b.json'), 'w') as f:
    json.dump(res, f, indent=1)
for k, v in lanes.items():
    print(k, v.get('mismatch', str(v.get('wall'))[:80]), flush=True)
beat("layer3b complete")
