#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""C1c: repairs + gaps from C1/C1b - midpoint battery numbers, triton subnormal
with correct grid, monotonicity incl. triton + break locations, scaled_mm 16x16,
HIP hip_fp8.h device conversion attempt, Vulkan fp8 evidence detail."""
import os, sys, json, subprocess, time
os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
import numpy as np
import torch
assert '9070' in torch.cuda.get_device_name(0)
def sh(cmd, t=180):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f'ERR {e}'
def build_table(ebits, mbits, bias, specials):
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(128):
        e = (c >> mbits) & emax_field; m = c & ((1 << mbits) - 1)
        if e == emax_field:
            if specials == 'ieee': continue
            if m == (1 << mbits) - 1: continue
            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        elif e == 0: v = (m / (1 << mbits)) * 2.0 ** (1 - bias)
        else: v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        vals.append(v); codes.append(c)
    return np.array(vals), np.array(codes, dtype=np.uint8)
class Ref:
    def __init__(self, ebits, mbits, bias, specials):
        self.mbits, self.specials = mbits, specials
        self.vals, self.codes = build_table(ebits, mbits, bias, specials)
        self.max_finite = self.vals[-1]
        self.top_mid = self.vals[-1] + (self.vals[-1] - self.vals[-2]) / 2
        self.inf_code = ((1 << ebits) - 1) << mbits
    def quantize(self, x):
        ax = np.abs(x.astype(np.float64)); v, c = self.vals, self.codes
        idx = np.searchsorted(v, ax); idxc = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idxc] == ax)
        hi_i = np.minimum(idx, len(v) - 1); lo_i = np.maximum(idx - 1, 0)
        d_lo = ax - v[lo_i]; d_hi = v[hi_i] - ax
        choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & (((c[lo_i] & ((1 << self.mbits) - 1)) % 2) == 1))
        pick = np.where(choose_hi, hi_i, lo_i); pick = np.where(exact, idxc, pick)
        codes = c[pick].astype(np.int64); deq = v[pick].copy()
        over = ax > self.max_finite
        if over.any():
            if self.specials == 'ieee':
                is_inf = over & (ax > self.top_mid)
                codes = np.where(is_inf, self.inf_code, codes); deq = np.where(is_inf, np.inf, deq)
            else:
                codes = np.where(over, int(c[-1]), codes); deq = np.where(over, self.max_finite, deq)
        sign = x < 0
        codes = np.where(sign, codes + 128, codes); deq = np.where(sign, -deq, deq)
        codes = np.where(x == 0, 0, codes); deq = np.where(x == 0, 0.0, deq)
        return codes.astype(np.uint8), deq
REFS = {'e4m3fn': Ref(4, 3, 7, 'fn'), 'e5m2': Ref(5, 2, 15, 'ieee')}
DT = {'e4m3fn': torch.float8_e4m3fn, 'e5m2': torch.float8_e5m2}
import triton, triton.language as tl
@triton.jit
def cvt_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr, FMT: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    if FMT == 0: y = x.to(tl.float8e4nv)
    else: y = x.to(tl.float8e5)
    tl.store(o_ptr + offs, y.to(tl.uint8, bitcast=True), mask=m)
def triton_cast(x, fcode):
    t = torch.from_numpy(np.ascontiguousarray(x)).to('cuda')
    o = torch.empty_like(t, dtype=torch.uint8)
    cvt_kernel[(triton.cdiv(t.numel(), 1024),)](t, o, t.numel(), BLOCK=1024, FMT=fcode)
    torch.cuda.synchronize()
    return o.cpu().numpy()
def torch_cast(x, fmt, dev):
    return torch.from_numpy(np.ascontiguousarray(x)).to(dev).to(DT[fmt]).view(torch.uint8).cpu().numpy()

print('== midpoint battery ==', flush=True)
for fmt, fcode in [('e4m3fn', 0), ('e5m2', 1)]:
    ref = REFS[fmt]; v = ref.vals
    mid = (v[:-1] + v[1:]) / 2
    x = np.concatenate([mid, -mid]).astype(np.float32)
    rc, _ = ref.quantize(x.astype(np.float64))
    for lane, fn in [('torch-gpu', lambda z: torch_cast(z, fmt, 'cuda')),
                     ('torch-cpu', lambda z: torch_cast(z, fmt, 'cpu')),
                     ('triton', lambda z: triton_cast(z, fcode))]:
        c = fn(x)
        print(fmt, lane, 'midpoints', x.size, 'non-RNE', int((c != rc).sum()), flush=True)
    xt = np.array([ref.top_mid, -ref.top_mid, ref.top_mid * (1 + 2**-20), ref.max_finite, ref.max_finite * 1.5], dtype=np.float32)
    rc, _ = ref.quantize(xt.astype(np.float64))
    print(fmt, 'top ref codes', rc.tolist(), flush=True)
    for lane, fn in [('torch-gpu', lambda z: torch_cast(z, fmt, 'cuda')),
                     ('torch-cpu', lambda z: torch_cast(z, fmt, 'cpu')),
                     ('triton', lambda z: triton_cast(z, fcode))]:
        print(fmt, lane, 'top codes', fn(xt).tolist(), flush=True)

print('== triton subnormal, correct grid ==', flush=True)
for fmt, fcode in [('e4m3fn', 0), ('e5m2', 1)]:
    sub = torch.full((1 << 26,), 1e-42, dtype=torch.float32, device='cuda')
    nor = torch.full((1 << 26,), 0.5, dtype=torch.float32, device='cuda')
    so = torch.empty_like(sub, dtype=torch.uint8); no = torch.empty_like(nor, dtype=torch.uint8)
    g = (triton.cdiv(sub.numel(), 1024),)
    def timeit(tt, oo):
        for _ in range(2): cvt_kernel[g](tt, oo, tt.numel(), BLOCK=1024, FMT=fcode)
        torch.cuda.synchronize(); ts = []
        for _ in range(5):
            s = time.time(); cvt_kernel[g](tt, oo, tt.numel(), BLOCK=1024, FMT=fcode)
            torch.cuda.synchronize(); ts.append(time.time() - s)
        return float(np.median(ts))
    ts_ = timeit(sub, so); tn_ = timeit(nor, no)
    print(fmt, 'triton t_subnormal', ts_, 't_normal', tn_,
          'sub hist', {int(k): int(v) for k, v in zip(*np.unique(so.cpu().numpy(), return_counts=True))}, flush=True)

print('== monotonicity + break locations ==', flush=True)
rng = np.random.default_rng(42)
for fmt, fcode in [('e4m3fn', 0), ('e5m2', 1)]:
    ref = REFS[fmt]
    v = ref.vals
    parts = [v, (v[:-1] + v[1:]) / 2, v * (1 + 2**-13)]
    lg = rng.uniform(-9, 6, 100000)
    parts += [10.0 ** lg]
    xs = np.sort(np.concatenate(parts).astype(np.float32))
    xs = xs[np.isfinite(xs)]
    for lane, fn in [('torch-gpu', lambda z: torch_cast(z, fmt, 'cuda')),
                     ('triton', lambda z: triton_cast(z, fcode))]:
        c = fn(xs).astype(np.int64)
        br = np.where(np.diff(c) < 0)[0]
        locs = [(float(xs[i]), int(c[i]), int(c[i + 1])) for i in br[:6]]
        print(fmt, lane, 'pos breaks', len(br), locs, flush=True)
    xn = -xs[::-1]
    for lane, fn in [('torch-gpu', lambda z: torch_cast(z, fmt, 'cuda')),
                     ('triton', lambda z: triton_cast(z, fcode))]:
        c = fn(xn).astype(np.int64)
        br = np.where(np.diff(c) < 0)[0]
        print(fmt, lane, 'neg breaks', len(br), flush=True)

print('== scaled_mm 16x16 with Inf operand ==', flush=True)
for fmt in ['e4m3fn', 'e5m2']:
    a = torch.eye(16, dtype=torch.float32, device='cuda')
    a[0, 0] = np.inf
    a = a.to(DT[fmt])
    b = torch.ones((16, 16), dtype=torch.float32, device='cuda').to(DT[fmt])
    try:
        out = torch._scaled_mm(a, b.t(), scale_a=torch.tensor(1.0, device='cuda'),
                               scale_b=torch.tensor(1.0, device='cuda'), out_dtype=torch.float32)
        o = out.cpu().numpy()
        print(fmt, 'row0 finite:', np.isfinite(o[0]).tolist()[:6], 'row1 finite:', np.isfinite(o[1]).tolist()[:6], flush=True)
    except Exception as e:
        print(fmt, 'scaled_mm raised:', str(e)[:160], flush=True)

print('== HIP hip_fp8.h device conversion attempt ==', flush=True)
hip_src = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>
#include <cstdio>
__global__ void k43(const float* x, unsigned char* o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { __hip_fp8_e4m3 v(x[i]); o[i] = v.__x; }
}
__global__ void k52(const float* x, unsigned char* o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { __hip_fp8_e5m2 v(x[i]); o[i] = v.__x; }
}
int main() {
    float h[8] = {0.0f, -0.0f, 1.0f, 448.0f, 500.0f, 1e30f, INFINITY, NAN};
    float* dx; unsigned char* do_; unsigned char ho[8];
    hipMalloc(&dx, 32); hipMalloc(&do_, 8);
    hipMemcpy(dx, h, 32, hipMemcpyHostToDevice);
    k43<<<1, 8>>>(dx, do_, 8); hipMemcpy(ho, do_, 8, hipMemcpyDeviceToHost);
    printf("e4m3:"); for (int i = 0; i < 8; i++) printf(" %u", ho[i]); printf("\n");
    k52<<<1, 8>>>(dx, do_, 8); hipMemcpy(ho, do_, 8, hipMemcpyDeviceToHost);
    printf("e5m2:"); for (int i = 0; i < 8; i++) printf(" %u", ho[i]); printf("\n");
    printf("HIPFP8 OK\n");
    return 0;
}
'''
open('/tmp/hipfp8.cpp', 'w').write(hip_src)
print(sh('cd /tmp && /opt/rocm/bin/hipcc -O2 hipfp8.cpp -o hipfp8 2>&1 | head -20 && ./hipfp8', t=300), flush=True)

print('== Vulkan fp8 evidence detail ==', flush=True)
print(sh("vulkaninfo 2>/dev/null | grep -iE 'float8|fp8' | head -5"), flush=True)
print(sh("grep -n 'F8\\|FP8\\|FLOAT8' ~/wave4-llama-vk/src/ggml/include/ggml.h | head -8; grep -rn 'VK_EXT_shader_float8' ~/wave4-llama-vk/src/ggml/src/ggml-vulkan/ 2>/dev/null | head -3"), flush=True)
print('C1C DONE', flush=True)
