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

TESTVEC_BLOB = "TRAINING_PAYLOAD payloads/1a8d758805be11e8.b64.txt"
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
