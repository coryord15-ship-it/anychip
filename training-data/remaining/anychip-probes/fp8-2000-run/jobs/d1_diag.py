#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""D1: characterise C1's lane-vs-reference mismatches by bucket."""
import os, sys, json, zlib, base64
os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
import numpy as np
import torch
assert '9070' in torch.cuda.get_device_name(0)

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
        self.mbits, self.specials, self.ebits = mbits, specials, ebits
        self.vals, self.codes = build_table(ebits, mbits, bias, specials)
        self.max_finite = self.vals[-1]
        self.top_mid = self.vals[-1] + (self.vals[-1] - self.vals[-2]) / 2
        self.inf_code = ((1 << ebits) - 1) << mbits
        self.smallest_normal = self.vals[8] if mbits == 3 else self.vals[4]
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
rng = np.random.default_rng(42)
def build_sweep(ref):
    v = ref.vals
    parts = [v, -v]
    mid = (v[:-1] + v[1:]) / 2
    parts += [mid, -mid]
    parts += [v * (1 + 2**-13), v * (1 - 2**-13), -v * (1 + 2**-13)]
    lg = rng.uniform(-9, 6, 100000)
    parts += [10.0 ** lg, -(10.0 ** lg)]
    parts += [rng.uniform(-3, 3, 50000)]
    parts += [np.array([0.0, -0.0, 1e30, -1e30, 1e-30, -1e-30, 1e-45, -1e-45])]
    x = np.concatenate(parts).astype(np.float32)
    return x[np.isfinite(x)]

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

def buckets(x, ref_codes, lane_codes, ref):
    mm = ref_codes != lane_codes
    idxs = np.where(mm)[0]
    out = {'total_mismatch': int(mm.sum())}
    if len(idxs) == 0: return out
    ax = np.abs(x[idxs].astype(np.float64))
    rc = ref_codes[idxs]; lc = lane_codes[idxs]
    bands = {'subnormal_out': (rc & 0x7F) < (8 if ref.mbits == 3 else 4),
             'below_smallest_normal_in': ax < ref.smallest_normal,
             'top_region': ax > ref.vals[-3],
             'lane_code_zero': (lc & 0x7F) == 0,
             'delta_plus1': (lc.astype(int) - rc.astype(int)) == 1,
             'delta_minus1': (lc.astype(int) - rc.astype(int)) == -1}
    for k, m in bands.items(): out[k] = int(m.sum())
    out['samples'] = [(float(x[i]), int(ref_codes[i]), int(lane_codes[i])) for i in idxs[:15]]
    return out

for fmt, fcode in [('e4m3fn', 0), ('e5m2', 1)]:
    ref = REFS[fmt]
    x = build_sweep(ref)
    ref_codes, _ = ref.quantize(x.astype(np.float64))
    print(f'== {fmt} sweep {x.size} ==', flush=True)
    for lane, dev in [('torch-gpu', 'cuda'), ('torch-cpu', 'cpu')]:
        c = torch.from_numpy(x.copy()).to(dev).to(DT[fmt]).view(torch.uint8).cpu().numpy()
        print(lane, json.dumps(buckets(x, ref_codes, c, ref)), flush=True)
    t = torch.from_numpy(x.copy()).to('cuda'); o = torch.empty_like(t, dtype=torch.uint8)
    grid = (triton.cdiv(t.numel(), 1024),)
    cvt_kernel[grid](t, o, t.numel(), BLOCK=1024, FMT=fcode)
    torch.cuda.synchronize()
    print('triton', json.dumps(buckets(x, ref_codes, o.cpu().numpy(), ref)), flush=True)
    # fp16-intermediate hypothesis for torch-gpu
    x16 = x.astype(np.float16).astype(np.float64)
    rc16, _ = ref.quantize(x16)
    c = torch.from_numpy(x.copy()).to('cuda').to(DT[fmt]).view(torch.uint8).cpu().numpy()
    print('torch-gpu vs ref(fp16(x)) mismatches:', int((rc16 != c).sum()), 'of', x.size, flush=True)
print('D1 DONE', flush=True)
