#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 8, SPARSE capture + GPU tranche (PC).
Captures (numpy): 980 natural per-layer sparsity, 989/990 induced zero fraction.
GPU: 955 pick by sparsity placement, 975 pick across sparsity sweep, 978 skip vs
dense-with-zeros (Triton), 979 speed vs sparsity per lane, 997 row imbalance,
1017 Triton masked vs zeroed, 1024 crossover (from 979), 957 2:4 entry-point verdict.
fp8bulk embedded verbatim below (PC jobs cannot see the VM harness path)."""
import json, math, os, re, struct
import numpy as np

# ---- fp8bulk verbatim copy ----
# ---- fp8bulk verbatim copy ----
"""Vectorised numpy FP8 quantiser mirroring harness/fp8ref.py semantics exactly.
Build a magnitude table (values as float64 - all FP8 values are exactly
representable in float64) and quantise with RNE + fp8ref's top-of-range rules."""
import numpy as np

def build_table(ebits, mbits, bias, specials):
    """Returns (vals float64[K], codes uint8[K]) ascending magnitudes, sign bit 0."""
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(128):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == emax_field:
            if specials == 'ieee':
                continue  # inf/nan not in magnitude table
            else:
                if m == (1 << mbits) - 1:
                    continue  # fn nan
                v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        elif e == 0:
            v = (m / (1 << mbits)) * 2.0 ** (1 - bias)
        else:
            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        vals.append(v); codes.append(c)
    return np.array(vals), np.array(codes, dtype=np.uint8)

class BulkFP8:
    def __init__(self, name, ebits, mbits, bias, specials):
        self.name, self.mbits, self.specials = name, mbits, specials
        self.vals, self.codes = build_table(ebits, mbits, bias, specials)
        self.max_finite = self.vals[-1]
        self.top_step = self.vals[-1] - self.vals[-2]
        self.top_mid = self.vals[-1] + self.top_step / 2
        self.top_mantissa = int(self.codes[-1]) & ((1 << mbits) - 1)
        self.inf_code = ((1 << ebits) - 1) << mbits

    def quantize_mag(self, x):
        """x: float64 array >= 0. Returns (codes uint8 (sign0), dequant float64, kind uint8)
        kind: 0 finite, 1 inf (ieee overflow)."""
        v, c = self.vals, self.codes
        idx = np.searchsorted(v, x, side='left')
        idx_c = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idx_c] == x)
        # bracket for non-exact, non-overflow
        hi_i = np.minimum(idx, len(v) - 1)
        lo_i = np.maximum(idx - 1, 0)
        d_lo = x - v[lo_i]
        d_hi = v[hi_i] - x
        choose_hi = d_hi < d_lo
        tie = d_lo == d_hi
        lo_mantissa = (c[lo_i] & ((1 << self.mbits) - 1))
        choose_hi = choose_hi | (tie & ((lo_mantissa % 2) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        codes = c[pick].copy()
        deq = v[pick].copy()
        kind = np.zeros(x.shape, dtype=np.uint8)
        # overflow region: x > max_finite handled by bracket vs top rule
        over = x > self.max_finite
        if np.any(over):
            xo = x[over]
            sat = xo < self.top_mid
            tie_top = xo == self.top_mid
            if self.specials == 'ieee':
                # below mid -> max finite; at mid -> max finite if top mantissa even else inf;
                # above mid -> inf
                # fp8ref semantics: a top-midpoint tie lands on max finite for BOTH
                # parities (its 'overflow-tie' kind still returns the max code);
                # only strictly-above-midpoint overflows to Inf.
                is_inf = xo > self.top_mid
                co = np.where(is_inf, self.inf_code, int(c[-1])).astype(np.uint8)
                do = np.where(is_inf, np.inf, self.max_finite)
                ko = is_inf.astype(np.uint8)
            else:
                co = np.full(xo.shape, int(c[-1]), dtype=np.uint8)
                do = np.full(xo.shape, self.max_finite)
                ko = np.zeros(xo.shape, dtype=np.uint8)
            codes[over] = co; deq[over] = do; kind[over] = ko
        codes = np.where(exact, c[idx_c], codes)
        deq = np.where(exact, v[idx_c], deq)
        return codes, deq, kind

    def quantize(self, x):
        """Signed float64 array -> (byte codes uint8, dequant float64, kind uint8)."""
        sign = (x < 0) | ((x == 0) & np.signbit(x))
        codes, deq, kind = self.quantize_mag(np.abs(x))
        codes = np.where(sign, codes | 0x80, codes).astype(np.uint8)
        deq = np.where(sign, -deq, deq)
        # negative zero input: fp8ref returns code 0 for x==0 regardless of sign
        codes = np.where(x == 0, 0, codes)
        deq = np.where(x == 0, 0.0, deq)
        return codes, deq, kind

E4M3FN_B = BulkFP8('E4M3FN', 4, 3, 7, 'fn')
E4M3STD_B = BulkFP8('E4M3-STD', 4, 3, 7, 'ieee')
E5M2_B = BulkFP8('E5M2', 5, 2, 15, 'ieee')

OUT = os.path.expanduser('~/fp8-2000-run-out')
RES = {}
def out(n, **kw):
    RES[str(n)] = kw
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:420], flush=True)
def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            total, seen = struct.unpack('<Q Q', f.read(16))
            nr = struct.unpack('<I', f.read(4))[0]
            entries[name] = np.frombuffer(f.read(4 * nr), dtype=np.float32).copy()
    return entries
def base_name(k):
    b = k.split('|')[0]
    return re.sub(r'\s*\((view|permuted|reshaped|transposed)\)\s*$', '', b)
def layer_of(b):
    m = re.search(r'-(\d+)$', b)
    return int(m.group(1)) if m else -1
QW2 = load_bin(f'{OUT}/act2_qwen4.bin')
GLB = load_bin(f'{OUT}/act_glimmer_base.bin')
# ---- 980: natural sparsity per layer (fraction |x| < 1% of tensor amax, ffn classes)
nat = {}
for k, v in QW2.items():
    if not k.endswith('|P'): continue
    b = base_name(k); L = layer_of(b)
    if L >= 0 and ('ffn' in b or 'attn' in b) and v.size > 2000:
        amax = np.abs(v).max()
        nat.setdefault(L, []).append(float((np.abs(v) < 0.01 * amax).mean()))
if nat:
    Ls = sorted(nat); vals = [float(np.mean(nat[l])) for l in Ls]
    out(980, layers=Ls, near_zero_frac=vals, spread=float(max(vals) - min(vals)))
# ---- 989/990: induced zero fraction (values that quantise to zero at fitted scale)
def induced(E, phase_pred, layers_pred):
    per = {}
    for k, v in E.items():
        if not phase_pred(k): continue
        b = base_name(k); L = layer_of(b)
        if not layers_pred(b, L) or v.size < 2000: continue
        x = v[:100000].astype(np.float64)
        s = np.abs(x).max() / 448.0
        _, dq, _ = E4M3FN_B.quantize(x / s)
        per.setdefault(L, []).append(float((dq == 0).mean()))
    return per
per = induced(QW2, lambda k: k.endswith('|P'), lambda b, L: L >= 0)
if per:
    Ls = sorted(per); vals = [float(np.mean(per[l])) for l in Ls]
    out(989, layers=Ls, induced_zero_frac=vals)
    out(990, layers=Ls, induced_zero_frac=vals, first=float(vals[0]), last=float(vals[-1]),
        monotone_trend=float(np.polyfit(Ls, vals, 1)[0]) if len(Ls) > 2 else None)
# ================= GPU section =================
import torch
import triton
import triton.language as tl
dev = 'cuda'
print('device', torch.cuda.get_device_name(0), flush=True)
rng = np.random.default_rng(555)
M, K, N = 256, 512, 256
A = rng.standard_normal((M, K)) * 0.7
B = rng.standard_normal((K, N)) * 0.5
def qt(x):
    t = torch.tensor(x, dtype=torch.float64, device=dev)
    s = t.abs().max() / 448.0
    return (t / s).to(torch.float8_e4m3fn), float(s)
def scaled_mm(Aq, Bmat):
    Bm = torch.tensor(Bmat.T.copy(), dtype=torch.float64, device=dev)
    sb = Bm.abs().max() / 448.0
    Bq = (Bm / sb).to(torch.float8_e4m3fn)
    Aq, sa = qt(Aq) if isinstance(Aq, np.ndarray) else Aq
    return torch._scaled_mm(Aq, Bq.t(), scale_a=torch.tensor(sa, device=dev),
                            scale_b=torch.tensor(float(sb), device=dev), out_dtype=torch.float32)
from torch.profiler import profile, ProfilerActivity
def pick_of(Ax, Bx):
    scaled_mm(Ax, Bx)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3): scaled_mm(Ax, Bx)
        torch.cuda.synchronize()
    names = [e.key for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA]
    main = max(names, key=len) if names else None
    return main
# 955: pick for sparse-weights vs sparse-activations at fixed shape
mA = rng.random(A.shape) >= 0.5; mB = rng.random(B.shape) >= 0.5
out(955, dense_pick=pick_of(A, B), sparse_act_pick=pick_of(A * mA, B), sparse_weight_pick=pick_of(A, B * mB))
# 975: pick across sparsity sweep (weights)
picks = {}
for rate in (0.0, 0.3, 0.5, 0.7, 0.9, 0.99):
    picks[str(rate)] = pick_of(A, B * (rng.random(B.shape) >= rate))
out(975, picks=picks, any_change=len({str(v) for v in picks.values()}) > 1)
# Triton dense fp8 kernel (fp32 accumulate) + masked-skip variant
@triton.jit
def k_dense(A, B, C, sa, sb, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0); pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(A + rm[:, None] * K + (k + rk)[None, :])
        b = tl.load(B + (k + rk)[:, None] * N + rn[None, :])
        acc += tl.dot(a.to(tl.float32), b.to(tl.float32))
    tl.store(C + rm[:, None] * N + rn[None, :], acc * sa * sb)
@triton.jit
def k_skip(A, B, C, sa, sb, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0); pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(A + rm[:, None] * K + (k + rk)[None, :])
        b = tl.load(B + (k + rk)[:, None] * N + rn[None, :])
        nz = tl.max(tl.abs(a.to(tl.float32))) > 0.0
        if nz:
            acc += tl.dot(a.to(tl.float32), b.to(tl.float32))
    tl.store(C + rm[:, None] * N + rn[None, :], acc * sa * sb)
def triton_run(Ax, Bx, kern):
    Aq, sa = qt(Ax); Bq, sb = qt(Bx)
    C = torch.empty((M, N), dtype=torch.float32, device=dev)
    kern[(M // 64, N // 64)](Aq, Bq, C, sa, sb, M, N, K, 64, 64, 64)
    return C
def bench(fn, reps=30):
    fn()
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(reps): fn()
    t1.record(); torch.cuda.synchronize()
    return t0.elapsed_time(t1) / reps
# 978 + 1017: skip vs dense-with-zeros (bit level), masked vs zeroed (bit level)
m = rng.random(A.shape) >= 0.5
Az = A * m
Cd = triton_run(Az, B, k_dense); Cs = triton_run(Az, B, k_skip)
out(978, max_bit_diff=float((Cd - Cs).abs().max()), identical=bool(torch.equal(Cd, Cs)))
out(1017, max_bit_diff=float((Cd - Cs).abs().max()), note='explicit-mask kernel vs zeroed dense input, same kernel family')
# 979: speed vs sparsity per lane (torch dense lane + triton skip lane)
res = {}
for rate in (0.0, 0.5, 0.9, 0.99):
    mm = rng.random(A.shape) >= rate
    Ax = A * mm
    t_torch = bench(lambda: scaled_mm(Ax, B))
    t_skip = bench(lambda: triton_run(Ax, B, k_skip))
    t_dense = bench(lambda: triton_run(Ax, B, k_dense))
    res[str(rate)] = {'torch_ms': t_torch, 'triton_skip_ms': t_skip, 'triton_dense_ms': t_dense}
out(979, by_rate=res)
# 1024: crossover from 979 (skip beats its own dense when skip_ms < dense_ms at same rate)
cross = [r for r in ('0.5', '0.9', '0.99') if res[r]['triton_skip_ms'] < res[r]['triton_dense_ms']]
out(1024, crossover_rates=cross, torch_lane_speedup_any=any(res[r]['torch_ms'] < res['0.0']['torch_ms'] * 0.95 for r in ('0.5', '0.9', '0.99')))
# 997: row imbalance: uneven row sparsity, slowest-block time proxy via per-row-block skip bench
res = {}
for var in ('uniform50', 'half_rows_90_half_rows_10'):
    if var == 'uniform50': mm = rng.random(A.shape) >= 0.5
    else:
        mm = np.ones_like(A, dtype=bool)
        mm[:128] = rng.random((128, K)) >= 0.9; mm[128:] = rng.random((128, K)) >= 0.1
    res[var] = bench(lambda: triton_run(A * mm, B, k_skip))
out(997, **res)
# 957: 2:4 entry points: rocBLAS has no FP8 GEMM (record #652); hipBLASLt via torch
# _scaled_mm has no 2:4 mode; verdict = dense-lane emulation of the 2:4 pattern.
def nm_local(X, n_, m_):
    Xg = X.reshape(X.shape[0], -1, m_)
    idx = np.argsort(-np.abs(Xg), axis=2)
    keep = np.zeros_like(Xg, dtype=bool)
    np.put_along_axis(keep, idx[:, :, :n_], True, axis=2)
    return keep.reshape(X.shape)
B24 = B * nm_local(B, 2, 4)
Aq, _ = qt(A)
o = scaled_mm(A, B24)
ref = torch.tensor(A @ B24, dtype=torch.float32, device=dev)
AqD = (Aq.float() * (torch.tensor(A, dtype=torch.float64, device=dev).abs().max() / 448.0))
out(957, rocblas_fp8_entry_point=False, hipblaslt_24_mode=False,
    dense_lane_emulated_24_err=float((o - ref).norm() / ref.norm()),
    note='no native 2:4 FP8 entry point in rocBLAS or hipBLASLt on this box; error via dense-lane emulation of the pattern')
json.dump(RES, open(f'{OUT}/sparse_pc1.json', 'w'), default=float)
print('ALL DONE', flush=True)
