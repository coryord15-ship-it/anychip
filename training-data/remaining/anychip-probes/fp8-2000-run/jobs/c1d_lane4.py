#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""C1d: last C-lane gaps - midpoint counts, e4m3fn top codes, correct negative-half
monotonicity, HIP gfx1201 compile retry, ggml F8_E4M3 chunk-quantize probe."""
import os, sys, subprocess
os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
import numpy as np
import torch
assert '9070' in torch.cuda.get_device_name(0)
def sh(cmd, t=300):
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
    print(fmt, 'top ref', rc.tolist(), flush=True)
    for lane, fn in [('torch-gpu', lambda z: torch_cast(z, fmt, 'cuda')),
                     ('triton', lambda z: triton_cast(z, fcode))]:
        print(fmt, lane, 'top', fn(xt).tolist(), flush=True)
    # negative-half monotonicity: values ascending (most negative first);
    # sign-magnitude byte codes must be NON-INCREASING; a break is an increase.
    xn = -np.sort(v)[::-1].astype(np.float32)
    xn = np.concatenate([xn, (-mid)[::-1]]).astype(np.float32)
    xn = np.sort(xn)
    for lane, fn in [('torch-gpu', lambda z: torch_cast(z, fmt, 'cuda')),
                     ('triton', lambda z: triton_cast(z, fcode))]:
        c = fn(xn).astype(np.int64)
        print(fmt, lane, 'neg-half true breaks (code increases)', int((np.diff(c) > 0).sum()), 'of', len(xn) - 1, flush=True)

print('== HIP retry gfx1201 ==', flush=True)
print(sh('cd /tmp && /opt/rocm/bin/hipcc --offload-arch=gfx1201 -O2 hipfp8.cpp -o hipfp8 2>&1 | grep -v Wunused | head -8; ./hipfp8', t=300), flush=True)
print('== ggml F8_E4M3 quantize probe ==', flush=True)
print(sh("ls ~/wave4-llama-vk/build/bin/*.so* 2>/dev/null | head; for so in ~/wave4-llama-vk/build/bin/libggml-cpu*.so ~/wave4-llama/build/bin/libggml-cpu*.so; do echo \"-- $so\"; nm -D \"$so\" 2>/dev/null | grep -i 'quantize_chunk\\|dequantize_row' | head -4; done"), flush=True)
print('C1D DONE', flush=True)
