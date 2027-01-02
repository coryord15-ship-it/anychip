#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 4 SCALE lab6 (lane / timing tranche).
Ideas: 205, 206, 207, 208, 209, 222, 228, 229, 230, 231, 232.
Timing discipline (session-3 #121 lesson): interleaved A/B rounds, medians
reported, final-round values checked for clock drift.
Lanes: torch 2.11 ROCm path, Triton, numpy reference. hipBLASLt takes scales
as inputs (no cast pass exists to time) - stated, not measured, where relevant.
"""
import json, math, os, struct, glob, time
os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
os.environ.setdefault('TENSILE_AUTO_GSU_ALGO', '1')
import numpy as np
import torch
t0 = time.time()
def hb(m):
    print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
    try:  # per-leg checkpoint: a late crash must not lose completed legs
        if R:
            with open(f'{OUTD}/scale_lab6.json', 'w') as _f:
                json.dump(R, _f, indent=1, default=float)
    except Exception:
        pass
dev = 'cuda'
torch.cuda.init()
hb(f'torch {torch.__version__} device {torch.cuda.get_device_name(0)}')
R = {}
OUTD = os.path.expanduser('~/fp8-2000-run-out')

def bench(fn, rounds=5, warmup=3):
    """Interleaved-safe single-fn bench: returns median ms of `rounds` timed runs."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return float(np.median(ts)), ts

def bench_pair(fa, fb, rounds=5):
    """Alternate A/B within each round (drift control). Returns (medA, medB, lastA, lastB)."""
    for _ in range(2):
        fa(); fb()
    torch.cuda.synchronize()
    A, B = [], []
    for _ in range(rounds):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fa(); e.record(); torch.cuda.synchronize(); A.append(s.elapsed_time(e))
        s.record(); fb(); e.record(); torch.cuda.synchronize(); B.append(s.elapsed_time(e))
    return float(np.median(A)), float(np.median(B)), A[-1], B[-1]

# ---------------- #209: amax behaviour with NaN / Inf per lane ----------------
hb('#209 start')
import triton
import triton.language as tl

@triton.jit
def amax_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    acc = 0.0
    for off in range(0, N, BLOCK):
        v = tl.load(x_ptr + off + tl.arange(0, BLOCK), mask=off + tl.arange(0, BLOCK) < N)
        acc = tl.maximum(acc, tl.max(tl.abs(v)))
    tl.store(out_ptr, acc)

def triton_amax(x):
    out = torch.zeros(1, device=dev, dtype=torch.float32)
    amax_kernel[(1,)](x, out, x.numel(), BLOCK=8192)
    torch.cuda.synchronize()
    return float(out.item())

def amax_lanes(vec_np):
    r = {}
    r['numpy'] = float(np.amax(np.abs(vec_np)))
    tc = torch.tensor(vec_np, dtype=torch.float32)
    r['torch_cpu'] = float(torch.amax(torch.abs(tc)).item())
    tg = tc.to(dev)
    r['torch_gpu_tensor'] = float(torch.amax(torch.abs(tg)).item())
    r['torch_gpu_row'] = float(torch.amax(torch.abs(tg.reshape(1, -1)), dim=1).item())
    r['triton'] = triton_amax(tg)
    return r
base = np.random.default_rng(4).normal(0, 1, size=100000).astype(np.float32)
v_nan = base.copy(); v_nan[50000] = np.nan
v_inf = base.copy(); v_inf[50000] = np.inf
v_ninf = base.copy(); v_ninf[50000] = -np.inf
R['209'] = {'clean': amax_lanes(base), 'one_nan': amax_lanes(v_nan),
            'one_pos_inf': amax_lanes(v_inf), 'one_neg_inf': amax_lanes(v_ninf)}
hb('#209 done')

# ---------------- #222: same scale, three cast lanes ----------------
hb('#222 start')
GLIMMER_DIR = '/mnt/nvme-stage/models/glimmer-1.5-hf'
def read_safetensors(path):
    with open(path, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hlen))
        base_off = 8 + hlen
        for name, meta in header.items():
            if name == '__metadata__': continue
            b0, b1 = meta['data_offsets']
            f.seek(base_off + b0)
            raw = f.read(b1 - b0)
            dt = meta['dtype']
            if dt == 'BF16':
                u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
                arr = (u << 16).view(np.float32)
            elif dt == 'F16':
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=np.float32)
            yield name, np.ascontiguousarray(arr, dtype=np.float32), tuple(meta['shape'])
GLG = None
for sp in sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors'))):
    with open(sp, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hlen))
    for name in header:
        if 'mlp.gate_proj.weight' in name and 'layers.10.' in name:
            for n2, arr, shape in read_safetensors(sp):
                if n2 == name:
                    GLG = arr.reshape(shape)[:256]
    if GLG is not None: break
hb(f'GLG slice {None if GLG is None else GLG.shape}')
x_np = GLG.astype(np.float64)
s_val = float(np.abs(x_np).max()) / 448.0
# numpy reference codes via the fp8 table (e4m3fn)
vals = []
for c in range(128):
    e, m = (c >> 3) & 15, c & 7
    if e == 15:
        if m == 7: continue
        v = (1.0 + m / 8) * 2.0 ** (e - 7)
    elif e == 0:
        v = (m / 8) * 2.0 ** (1 - 7)
    else:
        v = (1.0 + m / 8) * 2.0 ** (e - 7)
    vals.append(v)
vals = np.array(vals)
def np_codes(x):
    ax = np.abs(x)
    idx = np.searchsorted(vals, ax)
    hi = np.minimum(idx, len(vals) - 1); lo = np.maximum(idx - 1, 0)
    choose_hi = (vals[hi] - ax) < (ax - vals[lo])
    tie = (vals[hi] - ax) == (ax - vals[lo])
    choose_hi = choose_hi | (tie & ((lo % 2) == 1))
    pick = np.where(choose_hi, hi, lo)
    pick = np.where(ax > vals[-1], len(vals) - 1, pick)
    codes = pick.astype(np.uint8)
    codes = np.where(x < 0, codes | 0x80, codes)
    return np.where(x == 0, 0, codes).astype(np.uint8)
def relrms_clamped(deq, x):
    return float(np.sqrt(((deq - x) ** 2).sum() / (x ** 2).sum()))
ref_codes = np_codes(x_np / s_val)
ref_deq = np.where(ref_codes & 0x80, -1.0, 1.0) * vals[np.minimum(ref_codes & 0x7F, len(vals) - 1)] * s_val
xg = torch.tensor((x_np / s_val).astype(np.float32), device=dev)
torch_codes = xg.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy().astype(np.uint8)
@triton.jit
def cast_kernel(x_ptr, o_ptr, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + off, mask=off < N)
    tl.store(o_ptr + off, v.to(tl.float8e4nv), mask=off < N)
def triton_codes(x):
    o = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    grid = ((x.numel() + 8191) // 8192,)
    cast_kernel[grid](x, o, x.numel(), BLOCK=8192)
    torch.cuda.synchronize()
    return o.view(torch.uint8).cpu().numpy().astype(np.uint8)
tri_codes = triton_codes(xg)
def lane_stats(codes):
    deq = np.where(codes & 0x80, -1.0, 1.0) * vals[np.minimum(codes & 0x7F, len(vals) - 1)] * s_val
    return {'err': relrms_clamped(deq, x_np),
            'disagree_vs_ref_share': float((codes != ref_codes).mean())}
R['222'] = {'numpy_ref': {'err': relrms_clamped(ref_deq, x_np), 'disagree_vs_ref_share': 0.0},
            'torch_gpu': lane_stats(torch_codes), 'triton': lane_stats(tri_codes)}
hb('#222 done')

# self-check: np_codes vs brute-force nearest (tie -> even mantissa) on a sample
samp = (np.random.default_rng(2).normal(0, 0.03, size=4000)).astype(np.float64)
d = np.abs(np.abs(samp)[:, None] - vals[None, :])
mind = d.min(axis=1, keepdims=True)
cand = d <= mind + 1e-18
pick_bf = np.zeros(len(samp), dtype=int)
for i in range(len(samp)):
    cs = np.where(cand[i])[0]
    if len(cs) == 1:
        pick_bf[i] = cs[0]
    else:
        ev = [c for c in cs if (c & 7) % 2 == 0]
        pick_bf[i] = ev[0] if ev else cs[0]
over = np.abs(samp) > vals[-1]
pick_bf[over] = len(vals) - 1
bf_codes = np.where(samp < 0, pick_bf | 0x80, pick_bf).astype(np.uint8)
bf_codes = np.where(samp == 0, 0, bf_codes).astype(np.uint8)
agree = float((bf_codes == np_codes(samp)).mean())
R['222_selfcheck'] = {'bruteforce_agreement': agree}
hb(f'#222 self-check agreement {agree}')
assert agree > 0.999, 'np_codes self-check FAILED'

# ---------------- #205/#206/#232: dynamic cast pass vs GEMM ----------------
hb('#205/#206 start')
K, N = 4096, 4096
def make_operands(M):
    a = (torch.randn(M, K, device=dev) * 0.03)
    b = (torch.randn(N, K, device=dev) * 0.03)
    return a, b
def cast_pass(a):
    s = torch.amax(torch.abs(a)) / 448.0
    return (a / s).to(torch.float8_e4m3fn), s
def gemm(a, b):
    af, sa = cast_pass(a)
    bf = (b / (torch.amax(torch.abs(b)) / 448.0)).to(torch.float8_e4m3fn)
    return torch._scaled_mm(af, bf.t(), scale_a=sa, scale_b=torch.tensor(1.0, device=dev),
                            out_dtype=torch.float32)
sweep = {}
for M in (1, 16, 256, 1024, 4096, 8192, 32768):
    a, b = make_operands(M)
    tc, _ = bench(lambda: cast_pass(a))
    tg, _ = bench(lambda: gemm(a, b))
    sweep[str(M)] = {'cast_ms': tc, 'gemm_ms': tg, 'cast_share': tc / tg}
    hb(f'M={M} cast {tc:.3f} ms gemm {tg:.3f} ms share {tc/tg:.4f}')
    del a, b
    torch.cuda.empty_cache()
R['205_206'] = sweep
# calibration cost: one amax pass over 16M values (static-scale calibration probe)
big = torch.randn(16_777_216, device=dev)
tcal, _ = bench(lambda: torch.amax(torch.abs(big)))
R['232'] = {'cast_share_by_M': {k: v['cast_share'] for k, v in sweep.items()},
            'calibration_amax_16M_ms': tcal}
hb('#205/#206/#232 done')

# ---------------- #207/#208: fused (Triton) vs separate (torch) cast ----------------
hb('#207/#208 start')
@triton.jit
def amax_atomic_kernel(x_ptr, g_ptr, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x_ptr + off, mask=off < N, other=0.0)
    m = tl.max(tl.abs(v))
    tl.atomic_max(g_ptr, m)
@triton.jit
def cast_with_gmax_kernel(x_ptr, o_ptr, g_ptr, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(g_ptr)
    s = g / 448.0
    v = tl.load(x_ptr + off, mask=off < N)
    tl.store(o_ptr + off, (v / s).to(tl.float8e4nv), mask=off < N)
def triton_fused_cast(a):
    g = torch.zeros(1, device=dev, dtype=torch.float32)
    grid = ((a.numel() + 8191) // 8192,)
    amax_atomic_kernel[grid](a, g, a.numel(), BLOCK=8192)
    o = torch.empty_like(a, dtype=torch.float8_e4m3fn)
    cast_with_gmax_kernel[grid](a, o, g, a.numel(), BLOCK=8192)
    return o
a = torch.randn(4096, 4096, device=dev) * 0.03
# correctness spot-check: fused vs torch cast codes agreement
ct = cast_pass(a)[0].view(torch.uint8)
cf = triton_fused_cast(a).view(torch.uint8)
agree = float((ct == cf).float().mean().item())
med_sep, med_fus, last_sep, last_fus = bench_pair(lambda: cast_pass(a), lambda: triton_fused_cast(a))
R['207_208'] = {'code_agreement': agree, 'torch_separate_ms': med_sep, 'triton_fused_ms': med_fus,
                'last_round': [last_sep, last_fus], 'saving_ms': med_sep - med_fus,
                'hipblaslt': 'scales are GEMM inputs - no cast/amax pass exists in that lane'}
hb(f'#207/#208 done agree={agree} sep={med_sep:.3f} fused={med_fus:.3f}')

# ---------------- #228: scale-table lookup cost ----------------
hb('#228 start')
table = torch.rand(1_000_000, device=dev)
idx = torch.randint(0, 1_000_000, (53248,), device=dev)
direct = torch.rand(53248, device=dev)
t_look, _ = bench(lambda: table[idx])
t_dir, _ = bench(lambda: direct * 1.0)
R['228'] = {'gather_ms': t_look, 'direct_use_ms': t_dir, 'added_ms': t_look - t_dir,
            'n_scales': 53248}
hb('#228 done')

# ---------------- #229: strided scale layout ----------------
hb('#229 start')
big_scale = torch.rand(53248 * 2, device=dev)
strided = big_scale[::2]
contig = strided.contiguous()
src = torch.randn(53248, 4096, device=dev) * 0.03
def apply_strided():
    return (src * strided[:, None]).to(torch.float8_e4m3fn)
def apply_contig():
    return (src * contig[:, None]).to(torch.float8_e4m3fn)
ms, mc, ls, lc = bench_pair(apply_strided, apply_contig)
R['229'] = {'strided_ms': ms, 'contiguous_ms': mc, 'last_round': [ls, lc],
            'slowdown': ms / mc if mc > 0 else None}
hb('#229 done')

# ---------------- #230: broadcast scale materialisation ----------------
hb('#230 start')
rows = torch.randn(4096, 4096, device=dev) * 0.03
scalar = torch.tensor(0.001, device=dev)
vec = torch.full((4096, 1), 0.001, device=dev)
mb_, mv_, lb, lv = bench_pair(lambda: (rows / scalar).to(torch.float8_e4m3fn),
                              lambda: (rows / vec).to(torch.float8_e4m3fn))
R['230'] = {'broadcast_scalar_ms': mb_, 'materialised_vector_ms': mv_, 'last_round': [lb, lv],
            'wasted_bytes_if_materialised_fp32': (4096 - 1) * 4}
hb('#230 done')

# ---------------- #231: scale application order (fp32 simulation) ----------------
hb('#231 start')
rng = np.random.default_rng(6)
Wn = (rng.normal(0, 0.03, size=(256, 512))).astype(np.float64)
An = (rng.normal(0, 0.5, size=(512, 256))).astype(np.float64)
Y = Wn @ An
KB = 32
nb = 512 // KB
def order_pre():
    acc = np.zeros((256, 256), dtype=np.float32)
    for b in range(nb):
        Wb = Wn[:, b * KB:(b + 1) * KB]; Ab = An[b * KB:(b + 1) * KB, :]
        sw = np.abs(Wb).max() / 448.0; sa = np.abs(Ab).max() / 448.0
        Wq = (np.clip(np.round(Wb / sw), -448, 448) * sw).astype(np.float32)
        Aq = (np.clip(np.round(Ab / sa), -448, 448) * sa).astype(np.float32)
        acc = (acc + Wq @ Aq).astype(np.float32)
    return acc.astype(np.float64)
def order_post():
    # accumulate raw integer-code products per block in fp32, scale each block partial at the end
    acc = np.zeros((256, 256), dtype=np.float32)
    for b in range(nb):
        Wb = Wn[:, b * KB:(b + 1) * KB]; Ab = An[b * KB:(b + 1) * KB, :]
        sw = np.abs(Wb).max() / 448.0; sa = np.abs(Ab).max() / 448.0
        Wc = np.clip(np.round(Wb / sw), -448, 448).astype(np.float32)
        Ac = np.clip(np.round(Ab / sa), -448, 448).astype(np.float32)
        acc = (acc + (Wc @ Ac) * np.float32(sw * sa)).astype(np.float32)
    return acc.astype(np.float64)
def relrms_np(aa, bb):
    return float(np.sqrt(((aa - bb) ** 2).sum() / (bb ** 2).sum()))
R['231'] = {'err_pre_scale_operands': relrms_np(order_pre(), Y),
            'err_post_scale_partials': relrms_np(order_post(), Y),
            'lanes': 'torch _scaled_mm and hipBLASLt take scales on the operands (pre only); Triton templates can also scale the accumulator in the epilogue'}
hb('#231 done')

with open(f'{OUTD}/scale_lab6.json', 'w') as f:
    json.dump(R, f, indent=1, default=float)
hb(f'LAB6 DONE keys={sorted(R.keys())}')
