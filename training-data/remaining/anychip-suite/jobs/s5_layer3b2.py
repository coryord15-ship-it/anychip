#!/usr/bin/env python3
"""Battery session 5 — Layer 3 part B2: HIP lane bisect (one
interp x saturation arm per process; the combined kernel faulted
the queue with an HSA hardware exception) + Triton store fix
(bitcast to int8, not int16)."""
import base64, json, os, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.join(OUT, "s5", "l3b2")
os.makedirs(WORK, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201 (HIP device 0)",
                    "stack": "ROCm 7.2.4 hip_fp8.h, hipcc; triton (torch-bundled)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def sh(cmd, timeout=300):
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
x32.astype('<f4').tofile(os.path.join(WORK, 'probes.bin'))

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

CPP = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>
#include <cstdio>
#include <cstdlib>
__global__ void cvt(const float* x, unsigned char* out, int n, int interp, int sat) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __hip_cvt_float_to_fp8(x[i],
        sat ? __HIP_SATFINITE : __HIP_NOSAT,
        (__hip_fp8_interpretation_t)interp);
}
int main(int argc, char** argv) {
    hipSetDevice(0);
    hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
    printf("DEV %s\n", p.name); fflush(stdout);
    int interp = atoi(argv[3]), sat = atoi(argv[4]);
    FILE* f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END);
    long nb = ftell(f); fseek(f, 0, SEEK_SET);
    int n = nb / 4;
    float* hx = (float*)malloc(nb);
    if (fread(hx, 1, nb, f) != (size_t)nb) return 2;
    fclose(f);
    float* dx; unsigned char* dout;
    hipMalloc(&dx, nb); hipMalloc(&dout, n);
    hipMemcpy(dx, hx, nb, hipMemcpyHostToDevice);
    cvt<<<(n + 255) / 256, 256>>>(dx, dout, n, interp, sat);
    hipError_t e = hipDeviceSynchronize();
    if (e != hipSuccess) { printf("HIPERR %s\n", hipGetErrorString(e)); return 3; }
    unsigned char* hout = (unsigned char*)malloc(n);
    hipMemcpy(hout, dout, n, hipMemcpyDeviceToHost);
    FILE* o = fopen(argv[2], "wb"); fwrite(hout, 1, n, o); fclose(o);
    printf("DONE n=%d interp=%d sat=%d\n", n, interp, sat);
    return 0;
}
"""
with open(os.path.join(WORK, 'hip_arm.cpp'), 'w') as f:
    f.write(CPP)
rc, out = sh("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -o hip_arm hip_arm.cpp > build.log 2>&1; echo rc=$?; tail -3 build.log")
res['hip_build'] = out[-300:]
beat(f"hip build: {out.strip()[-120:]}")
ARMS = (('E4M3FN', 0), ('E5M2', 1), ('E4M3FNUZ', 2), ('E5M2FNUZ', 3))
if 'rc=0' in out:
    for nm, interp in ARMS:
        for sat in (1, 0):
            key = f"hip_{'sat' if sat else 'nosat'}_{nm}"
            rc, out = sh(f"./hip_arm probes.bin codes_{interp}_{sat}.bin {interp} {sat}")
            tail = out.strip().replace('\n', ' | ')[-220:]
            beat(f"{key}: rc={rc} {tail}")
            if rc == 0 and '9070' in out:
                codes = np.fromfile(os.path.join(WORK, f'codes_{interp}_{sat}.bin'),
                                    dtype=np.uint8)
                lanes[key] = compare(codes, nm)
                lanes[key]['run'] = tail
                beat(f"  {key}: mism {lanes[key]['mismatch']}")
            else:
                lanes[key] = {'wall': f"rc={rc}: {tail}"}
res['lanes'] = lanes

# device health after the arms
rc, out = sh("rocm-smi --showtemp --showclocks 2>/dev/null | head -12")
res['post_health'] = out[-400:]
beat("post-arm health recorded")

# ---------- Triton store fix ----------
beat("triton retry 2")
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
    tl.store(o_ptr + offs, y.to(tl.int8, bitcast=True), mask=m)
@triton.jit
def k_e5m2(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = x.to(tl.float8e5)
    tl.store(o_ptr + offs, y.to(tl.int8, bitcast=True), mask=m)
@triton.jit
def k_e4m3fnuz(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = x.to(tl.float8e4b8)
    tl.store(o_ptr + offs, y.to(tl.int8, bitcast=True), mask=m)
@triton.jit
def k_e5m2fnuz(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = x.to(tl.float8e5b16)
    tl.store(o_ptr + offs, y.to(tl.int8, bitcast=True), mask=m)
"""
    with open(os.path.join(WORK, 'tritk2.py'), 'w') as f:
        f.write(modsrc)
    sys.path.insert(0, WORK)
    import tritk2
    for nm, k in (('E4M3FN', tritk2.k_e4m3fn), ('E5M2', tritk2.k_e5m2),
                  ('E4M3FNUZ', tritk2.k_e4m3fnuz), ('E5M2FNUZ', tritk2.k_e5m2fnuz)):
        key = f'triton_{nm}'
        try:
            out = torch.empty(N, dtype=torch.int8, device=dev)
            k[((N + 1023) // 1024,)](xt, out, N, BLOCK=1024)
            torch.cuda.synchronize()
            codes = out.cpu().numpy().view(np.uint8)
            lanes[key] = compare(codes, nm)
            beat(f"triton {nm}: mism {lanes[key]['mismatch']}")
        except Exception as ex:
            lanes[key] = {'wall': f'{type(ex).__name__}: {str(ex)[-700:]}'}
            beat(f"triton {nm}: WALL {str(ex)[-150:]}")
except Exception as ex:
    res['triton_wall'] = f'{type(ex).__name__}: {str(ex)[:300]}'
res['lanes'] = lanes

with open(os.path.join(OUT, 's5_layer3b2.json'), 'w') as f:
    json.dump(res, f, indent=1)
for k, v in lanes.items():
    print(k, v.get('mismatch', str(v.get('wall'))[:80]), flush=True)
beat("layer3b2 complete")
