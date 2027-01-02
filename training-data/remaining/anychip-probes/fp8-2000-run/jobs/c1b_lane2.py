#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""C1b: C1 follow-up - midpoint battery, top-midpoint, Inf handling (#102/#103),
lane_c1.json digest, HIP-lane conversion via hip_fp8.h, Vulkan evidence."""
import os, sys, json, subprocess, time
os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
import numpy as np
import torch
assert '9070' in torch.cuda.get_device_name(0)
def sh(cmd, t=120):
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
    ref = REFS[fmt]
    v = ref.vals
    mid = (v[:-1] + v[1:]) / 2
    x = np.concatenate([mid, -mid]).astype(np.float32)
    rc, _ = ref.quantize(x.astype(np.float64))
    for lane, fn in [('torch-gpu', lambda z: torch_cast(z, fmt, 'cuda')),
                     ('torch-cpu', lambda z: torch_cast(z, fmt, 'cpu')),
                     ('triton', lambda z: triton_cast(z, fcode))]:
        c = fn(x)
        print(fmt, lane, 'midpoints', x.size, 'non-RNE', int((c != rc).sum()), flush=True)
    # exact top midpoint + just above/below
    xt = np.array([ref.top_mid, -ref.top_mid, ref.top_mid * (1 + 2**-20), ref.max_finite], dtype=np.float32)
    rc, _ = ref.quantize(xt.astype(np.float64))
    print(fmt, 'top-mid ref codes', rc.tolist(), flush=True)
    for lane, fn in [('torch-gpu', lambda z: torch_cast(z, fmt, 'cuda')),
                     ('torch-cpu', lambda z: torch_cast(z, fmt, 'cpu')),
                     ('triton', lambda z: triton_cast(z, fcode))]:
        print(fmt, lane, 'top-mid codes', fn(xt).tolist(), flush=True)

print('== #102/#103 Inf handling (torch-gpu cast + scaled_mm) ==', flush=True)
for fmt in ['e4m3fn', 'e5m2']:
    xt = np.array([1.0, np.inf, 2.0, -np.inf, 0.5], dtype=np.float32)
    c = torch_cast(xt, fmt, 'cuda')
    solo = torch_cast(np.array([1.0, 2.0, 0.5], dtype=np.float32), fmt, 'cuda')
    print(fmt, 'with-inf codes', c.tolist(), 'solo neighbours', solo.tolist(),
          'neighbours unchanged:', bool(c[0] == solo[0] and c[2] == solo[1] and c[4] == solo[2]), flush=True)
    a = torch.from_numpy(np.array([[np.inf, 1.0], [1.0, 1.0]], dtype=np.float32)).to('cuda').to(DT[fmt])
    b = torch.ones((2, 2), dtype=torch.float32, device='cuda').to(DT[fmt])
    try:
        out = torch._scaled_mm(a, b, scale_a=torch.tensor(1.0, device='cuda'),
                               scale_b=torch.tensor(1.0, device='cuda'), out_dtype=torch.float32)
        print(fmt, 'scaled_mm with Inf operand ->', out.cpu().numpy().tolist(), flush=True)
    except Exception as e:
        print(fmt, 'scaled_mm with Inf operand raised:', str(e)[:200], flush=True)

print('== lane_c1.json digest ==', flush=True)
P = os.path.expanduser('~/fp8-2000-run-out/lane_c1.json')
if os.path.exists(P):
    L = json.load(open(P))
    for lane, fd in L['lanes'].items():
        for fmt in ['e4m3fn', 'e5m2']:
            if fmt in fd:
                d = fd[fmt]
                print(lane, fmt, {k: d[k] for k in ['mismatch', 'max_step_diff', 'n_stepdiff_gt1', 'sign_asym',
                                                    't_subnormal_s', 't_normal_s'] if k in d}, flush=True)
                print('  specials_codes', d.get('specials_codes'), flush=True)
                print('  specials_back_bits', [hex(v) for v in d.get('specials_back_bits', [])], flush=True)
                print('  topcode_readback', d.get('topcode_readback'), flush=True)
                print('  subnormal_code_hist nonzero', {i: v for i, v in enumerate(d.get('subnormal_code_hist', [])) if v}, flush=True)
        print(lane, 'monotonic breaks pos/neg', fd.get('monotonic_breaks_pos'), fd.get('monotonic_breaks_neg'), flush=True)
else:
    print('lane_c1.json MISSING', flush=True)

print('== HIP lane evidence ==', flush=True)
print(sh("grep -n 'fp8\\|FP8' ~/fp8-hammer/fp8bench.cpp | head -15"), flush=True)
print(sh("ls /opt/rocm/include/hip/ | grep -i fp8; grep -n 'cvt_float_to_fp8\\|__hip_fp8_e4m3\\|__hip_fp8_e5m2' /opt/rocm/include/hip/hip_fp8.h 2>/dev/null | head -15"), flush=True)
print('== Vulkan evidence ==', flush=True)
print(sh("vulkaninfo 2>/dev/null | grep -ciE 'float8|fp8'; find ~/wave4-llama-vk -name '*.comp' 2>/dev/null | head -3; grep -rliE 'float8|f8e4m3|fp8' ~/wave4-llama-vk/src 2>/dev/null | head -5"), flush=True)
print('C1B DONE', flush=True)
