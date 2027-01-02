#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign C1: per-lane FP8 conversion behaviour on the 9070 XT.
Lanes: torch-gpu, torch-cpu, triton (hip-intrinsic + vulkan handled in C1b).
Reference = fp8ref semantics (numpy bulk implementation, verified in-job)."""
import os, sys, json, time, math, zlib, base64
os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
os.environ.setdefault('TENSILE_AUTO_GSU_ALGO', '1')
import numpy as np
import torch

TESTVEC_BLOB = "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"
assert '9070' in torch.cuda.get_device_name(0)
print('device:', torch.cuda.get_device_name(0), flush=True)
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)

# ---- reference (fp8bulk logic, numpy) ----
def build_table(ebits, mbits, bias, specials):
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(128):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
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
        ax = np.abs(x.astype(np.float64))
        v, c = self.vals, self.codes
        idx = np.searchsorted(v, ax)
        idxc = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idxc] == ax)
        hi_i = np.minimum(idx, len(v) - 1); lo_i = np.maximum(idx - 1, 0)
        d_lo = ax - v[lo_i]; d_hi = v[hi_i] - ax
        choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & (((c[lo_i] & ((1 << self.mbits) - 1)) % 2) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        pick = np.where(exact, idxc, pick)
        codes = c[pick].astype(np.int64); deq = v[pick].copy()
        over = ax > self.max_finite
        if over.any():
            if self.specials == 'ieee':
                is_inf = over & (ax > self.top_mid)
                codes = np.where(is_inf, self.inf_code, codes)
                deq = np.where(is_inf, np.inf, deq)
            else:
                codes = np.where(over, int(c[-1]), codes); deq = np.where(over, self.max_finite, deq)
        sign = x < 0
        codes = np.where(sign, codes + 128, codes)
        deq = np.where(sign, -deq, deq)
        codes = np.where(x == 0, 0, codes); deq = np.where(x == 0, 0.0, deq)
        return codes.astype(np.uint8), deq
    def mag_index(self, code_arr):
        """map byte codes to magnitude-table indices (for step-distance); specials -> -1"""
        lut = np.full(256, -1, dtype=np.int64)
        for i, c in enumerate(self.codes): lut[c] = i; lut[c + 128] = i
        return lut[np.asarray(code_arr)]

REFS = {'e4m3fn': Ref(4, 3, 7, 'fn'), 'e5m2': Ref(5, 2, 15, 'ieee')}
vec = json.loads(zlib.decompress(base64.b64decode(TESTVEC_BLOB)).decode())
for nm, rk in [('e4m3fn', 'e4m3fn'), ('e5m2', 'e5m2')]:
    codes, _ = REFS[nm].quantize(np.array(vec['x']))
    bad = sum(1 for a, b in zip(codes.tolist(), vec[rk]) if a != b)
    assert bad == 0, (nm, bad)
hb('in-job reference verified vs fp8ref vectors')

# ---- sweep construction ----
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
SWEEPS = {nm: build_sweep(r) for nm, r in REFS.items()}
SPECIALS = np.array([0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000,
                     0x7F800001, 0xFF800001, 0x7F800002, 0x7FA00000, 0x7FFFFFFF, 0xFF800010,
                     0x00000001, 0x80000001, 0x00400000, 0x007FFFFF, 0x7F7FFFFF, 0xFF7FFFFF],
                    dtype=np.uint32)

def analyse(lane, fmt, x32, codes_lane):
    """Compare lane codes vs reference over sweep x32 (float32 numpy). Returns dict."""
    ref = REFS[fmt]
    ref_codes, ref_deq = ref.quantize(x32.astype(np.float64))
    ok = codes_lane == ref_codes
    li = ref.mag_index(codes_lane); ri = ref.mag_index(ref_codes)
    both = (li >= 0) & (ri >= 0)
    dstep = np.abs(li - ri)[both]
    # halfway subset: exact midpoints
    v = ref.vals
    return {'n': int(x32.size), 'mismatch': int((~ok).sum()),
            'max_step_diff': int(dstep.max()) if dstep.size else 0,
            'n_stepdiff_gt1': int((dstep > 1).sum()),
            'sign_asym': None}
def sign_asym(lane_codes_pos, lane_codes_neg):
    return int((lane_codes_neg != (lane_codes_pos | 0x80)).sum())

results = {'lanes': {}}
# ---- lane: torch-gpu / torch-cpu ----
DT = {'e4m3fn': torch.float8_e4m3fn, 'e5m2': torch.float8_e5m2}
for lane, dev in [('torch-gpu', 'cuda'), ('torch-cpu', 'cpu')]:
    results['lanes'][lane] = {}
    for fmt in ['e4m3fn', 'e5m2']:
        x = SWEEPS[fmt]
        t = torch.from_numpy(x.copy()).to(dev)
        c = t.to(DT[fmt]).view(torch.uint8).cpu().numpy()
        a = analyse(lane, fmt, x, c)
        # sign symmetry
        xp = np.abs(x)
        cp = torch.from_numpy(xp.copy()).to(dev).to(DT[fmt]).view(torch.uint8).cpu().numpy()
        cn = torch.from_numpy((-xp).copy()).to(dev).to(DT[fmt]).view(torch.uint8).cpu().numpy()
        a['sign_asym'] = sign_asym(cp, cn)
        # specials battery
        sp = torch.from_numpy(SPECIALS.copy()).view(torch.float32).to(dev)
        spc = sp.to(DT[fmt]).view(torch.uint8).cpu().numpy()
        back = sp.to(DT[fmt]).float().cpu().numpy()
        a['specials_codes'] = [int(v) for v in spc]
        a['specials_back_bits'] = [int(v) for v in back.view(np.float32).view(np.uint32)]
        # top-code readback (#70): bytes 0x7E,0x7F (and sign variants) as fp8 -> float
        raw = torch.tensor([0x7E, 0x7F, 0xFE, 0xFF], dtype=torch.uint8).to(dev)
        a['topcode_readback'] = raw.view(DT[fmt]).float().cpu().numpy().tolist()
        # subnormal timing (#104)
        sub = torch.full((1 << 26,), 1e-42, dtype=torch.float32).to(dev)
        nor = torch.full((1 << 26,), 0.5, dtype=torch.float32).to(dev)
        def timeit(tt):
            for _ in range(2): tt.to(DT[fmt])
            if dev == 'cuda': torch.cuda.synchronize()
            ts = []
            for _ in range(5):
                s = time.time(); tt.to(DT[fmt])
                if dev == 'cuda': torch.cuda.synchronize()
                ts.append(time.time() - s)
            return float(np.median(ts))
        a['t_subnormal_s'] = timeit(sub); a['t_normal_s'] = timeit(nor)
        subc = sub.to(DT[fmt]).view(torch.uint8)
        a['subnormal_code_hist'] = torch.bincount(subc.cpu().to(torch.int64), minlength=256).numpy().tolist()
        results['lanes'][lane][fmt] = a
        hb(f'{lane} {fmt} done: mismatch {a["mismatch"]}/{a["n"]}')
    # monotonicity (#95) on e4m3fn sweep sorted by sign-magnitude order
    fmt = 'e4m3fn'; x = SWEEPS[fmt]
    order = np.argsort(np.where(x >= 0, x, -x - 1e30))  # placeholder replaced below
    xs = np.sort(x[x >= 0]); 
    t = torch.from_numpy(xs.copy()).to(dev)
    c = t.to(DT[fmt]).view(torch.uint8).cpu().numpy().astype(np.int64)
    results['lanes'][lane]['monotonic_breaks_pos'] = int((np.diff(c) < 0).sum())
    xn = np.sort(-x[x < 0])
    t = torch.from_numpy((-xn).copy()).to(dev)
    c = t.to(DT[fmt]).view(torch.uint8).cpu().numpy().astype(np.int64)
    results['lanes'][lane]['monotonic_breaks_neg'] = int((np.diff(c) < 0).sum())

# ---- lane: triton ----
import triton, triton.language as tl
@triton.jit
def cvt_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr, FMT: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    if FMT == 0:
        y = x.to(tl.float8e4nv)
    else:
        y = x.to(tl.float8e5)
    tl.store(o_ptr + offs, y.to(tl.uint8, bitcast=True), mask=m)
@triton.jit
def cvt_back_kernel(o_ptr, y_ptr, n, BLOCK: tl.constexpr, FMT: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    b = tl.load(o_ptr + offs, mask=m)
    if FMT == 0:
        y = b.to(tl.float8e4nv, bitcast=True)
    else:
        y = b.to(tl.float8e5, bitcast=True)
    tl.store(y_ptr + offs, y.to(tl.float32), mask=m)
results['lanes']['triton'] = {}
for fmt, fcode in [('e4m3fn', 0), ('e5m2', 1)]:
    x = SWEEPS[fmt]
    t = torch.from_numpy(x.copy()).to('cuda')
    o = torch.empty_like(t, dtype=torch.uint8)
    BLOCK = 1024
    grid = (triton.cdiv(t.numel(), BLOCK),)
    cvt_kernel[grid](t, o, t.numel(), BLOCK=BLOCK, FMT=fcode)
    torch.cuda.synchronize()
    c = o.cpu().numpy()
    a = analyse('triton', fmt, x, c)
    xp = np.abs(x)
    tp = torch.from_numpy(xp.copy()).to('cuda'); op = torch.empty_like(tp, dtype=torch.uint8)
    cvt_kernel[grid](tp, op, tp.numel(), BLOCK=BLOCK, FMT=fcode)
    tn = torch.from_numpy((-xp).copy()).to('cuda'); on = torch.empty_like(tn, dtype=torch.uint8)
    cvt_kernel[grid](tn, on, tn.numel(), BLOCK=BLOCK, FMT=fcode)
    torch.cuda.synchronize()
    a['sign_asym'] = sign_asym(op.cpu().numpy(), on.cpu().numpy())
    sp = torch.from_numpy(SPECIALS.copy()).view(torch.float32).to('cuda')
    spo = torch.empty(sp.numel(), dtype=torch.uint8, device='cuda')
    cvt_kernel[(1,)](sp, spo, sp.numel(), BLOCK=1024, FMT=fcode)
    torch.cuda.synchronize()
    a['specials_codes'] = [int(v) for v in spo.cpu().numpy()]
    raw = torch.tensor([0x7E, 0x7F, 0xFE, 0xFF], dtype=torch.uint8, device='cuda')
    back = torch.empty(4, dtype=torch.float32, device='cuda')
    cvt_back_kernel[(1,)](raw, back, 4, BLOCK=1024, FMT=fcode)
    torch.cuda.synchronize()
    a['topcode_readback'] = back.cpu().numpy().tolist()
    spb = torch.empty(sp.numel(), dtype=torch.float32, device='cuda')
    cvt_back_kernel[(1,)](spo, spb, sp.numel(), BLOCK=1024, FMT=fcode)
    torch.cuda.synchronize()
    a['specials_back_bits'] = [int(v) for v in spb.cpu().numpy().view(np.float32).view(np.uint32)]
    sub = torch.full((1 << 26,), 1e-42, dtype=torch.float32, device='cuda')
    nor = torch.full((1 << 26,), 0.5, dtype=torch.float32, device='cuda')
    so = torch.empty_like(sub, dtype=torch.uint8)
    def timeit(tt, oo):
        for _ in range(2): cvt_kernel[grid](tt, oo, tt.numel(), BLOCK=BLOCK, FMT=fcode)
        torch.cuda.synchronize(); ts = []
        for _ in range(5):
            s = time.time(); cvt_kernel[grid](tt, oo, tt.numel(), BLOCK=BLOCK, FMT=fcode)
            torch.cuda.synchronize(); ts.append(time.time() - s)
        return float(np.median(ts))
    no = torch.empty_like(nor, dtype=torch.uint8)
    a['t_subnormal_s'] = timeit(sub, so); a['t_normal_s'] = timeit(nor, no)
    a['subnormal_code_hist'] = torch.bincount(so.cpu().to(torch.int64), minlength=256).numpy().tolist()
    results['lanes']['triton'][fmt] = a
    hb(f'triton {fmt} done: mismatch {a["mismatch"]}/{a["n"]}')

out = os.path.expanduser('~/fp8-2000-run-out')
os.makedirs(out, exist_ok=True)
json.dump(results, open(f'{out}/lane_c1.json', 'w'))
print(json.dumps({l: {f: {k: v for k, v in d.items() if k not in ('specials_codes', 'specials_back_bits', 'subnormal_code_hist')} for f, d in fd.items() if isinstance(fd, dict)} for l, fd in results['lanes'].items()}, default=str)[:3000], flush=True)
print('C1 DONE', flush=True)
