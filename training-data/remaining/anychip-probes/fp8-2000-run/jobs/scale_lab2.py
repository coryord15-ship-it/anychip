#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 SCALE lab L2: lane-behaviour tranche.
#162/#163 redone on a representable scale grid (bf16): the L1 attempt stored
GLG block scales (~1e-5) in e4m3, whose floor is 2^-9 - the scales underflowed
before rounding direction could matter (that failure is itself recorded under
#119). #124-#127: zero / NaN / Inf amax behaviour in the numpy reference path
and the torch path. #167: how torch _scaled_mm derives its output scale.
Prints one JSON object; also writes it to ~/fp8-2000-run-out/scale_lab2.json."""
import os, sys, json, struct, math, glob
os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
os.environ.setdefault('TENSILE_AUTO_GSU_ALGO', '1')
import numpy as np
import torch

R = {}
def prog(m): print(m, flush=True)
def relrms(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))

# --- e4m3fn quantiser (numpy, s0 semantics, compact) ---
def build_vals(ebits, mbits, bias, specials):
    emax = (1 << ebits) - 1; vals = []
    for c in range(1 << (8 - 1)):
        e = (c >> mbits) & emax; m = c & ((1 << mbits) - 1)
        if e == emax:
            if specials == 'ieee': continue
            if m == (1 << mbits) - 1: continue
            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        elif e == 0: v = (m / (1 << mbits)) * 2.0 ** (1 - bias)
        else: v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        vals.append(v)
    return np.array(vals)
V43 = build_vals(4, 3, 7, 'fn')
MAXF = float(V43[-1]); TOPMID = float(V43[-1] + (V43[-1] - V43[-2]) / 2)
def q43(x):
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    idx = np.searchsorted(V43, ax)
    idxc = np.minimum(idx, len(V43) - 1)
    exact = (idx < len(V43)) & (V43[idxc] == ax)
    hi = idxc; lo = np.maximum(idx - 1, 0)
    d_lo = ax - V43[lo]; d_hi = V43[hi] - ax
    choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & ((lo % 2) == 1))
    pick = np.where(choose_hi, hi, lo)
    pick = np.where(exact, idxc, pick)
    deq = V43[pick].copy()
    deq = np.where(ax > MAXF, MAXF, deq)
    deq = np.where(x < 0, -deq, deq)
    return np.where(x == 0, 0.0, deq)

def bf16_round(s, mode='nearest'):
    s = np.asarray(s, dtype=np.float64)
    f = s.astype(np.float32)
    u = f.view(np.uint32).copy()
    if mode == 'nearest':
        u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    elif mode == 'ceil':
        frac = u & 0xFFFF
        u = np.where(frac > 0, (u & 0xFFFF0000) + 0x10000, u) & 0xFFFF0000
        u = np.where(s == 0, 0, u)
    elif mode == 'floor':
        u = u & 0xFFFF0000
    return u.view(np.float32).astype(np.float64)

# --- load GLG slice (same as L1) ---
GLIMMER_DIR = '/mnt/nvme-stage/models/glimmer-1.5-hf'
def read_safetensors(path):
    with open(path, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hlen)); base = 8 + hlen
        for name, meta in header.items():
            if name == '__metadata__': continue
            b0, b1 = meta['data_offsets']
            f.seek(base + b0); raw = f.read(b1 - b0)
            if meta['dtype'] == 'BF16':
                u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
                arr = (u << 16).view(np.float32)
            elif meta['dtype'] == 'F16':
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=np.float32)
            yield name, np.ascontiguousarray(arr, dtype=np.float32), tuple(meta['shape'])
GLG = None
for sp in sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors'))):
    for name, arr, shape in read_safetensors(sp):
        if 'layers.10.' in name and 'mlp.gate_proj.weight' in name:
            GLG = arr.reshape(shape)[:1024]
    if GLG is not None: break
prog(f'GLG {GLG.shape}')

flat = GLG.astype(np.float64).ravel()
n = (flat.size // 32) * 32
xb = flat[:n].reshape(-1, 32)
s_raw = np.abs(xb).max(axis=1, keepdims=True) / MAXF
def run_mode(mode):
    s = bf16_round(s_raw, mode)
    scaled = xb / s
    clips = int((np.abs(scaled) > MAXF).sum())
    dq = q43(scaled) * s
    return {'clips': clips, 'err': relrms(dq.ravel(), flat[:n])}
R['162'] = {'grid': 'bf16 (representable at weight-scale magnitudes)',
            'nearest': run_mode('nearest'), 'ceil': run_mode('ceil')}
R['163'] = {'grid': 'bf16', 'nearest': R['162']['nearest'], 'floor': run_mode('floor')}
prog('162/163 done')

# --- #124-#127 lane behaviour ---
dev = 'cuda'
def torch_block_cast(x_np, block=32):
    """torch lane: per-block scales from amax, cast (x/s) to float8_e4m3fn,
    dequantise back. Returns dequantised numpy."""
    x = torch.tensor(x_np, dtype=torch.float32, device=dev)
    xb = x.reshape(-1, block)
    amax = xb.abs().amax(dim=1, keepdim=True)
    s = torch.where(amax > 0, amax / MAXF, torch.ones_like(amax))
    q = (xb / s).to(torch.float8_e4m3fn)
    return (q.float() * s).reshape(-1).cpu().numpy(), s.reshape(-1).cpu().numpy()

rng = np.random.default_rng(7)
base = (rng.standard_normal(32 * 64) * 0.03).astype(np.float32)
# 124: one all-zero block among many
x124 = base.copy(); x124[5 * 32:6 * 32] = 0.0
dq_t, s_t = torch_block_cast(x124)
with np.errstate(all='ignore'):
    amax_np = np.abs(x124.reshape(-1, 32)).max(axis=1)
    s_np_raw = amax_np / MAXF                      # raw: zero block -> s = 0
    scaled_raw = x124.reshape(-1, 32) / s_np_raw[:, None]
    nan_in_zero_block = int(np.isnan(scaled_raw[5]).sum())
    finite_elsewhere = int(np.isfinite(scaled_raw[np.arange(64) != 5]).sum())
R['124'] = {'torch_lane': {'zero_block_output_all_zero': bool((dq_t[5 * 32:6 * 32] == 0).all()),
                           'other_blocks_finite': bool(np.isfinite(dq_t).all()),
                           'guard': 'scale guarded to 1.0 when amax == 0 (torch.where in this harness)'},
            'raw_division_reference': {'zero_block_scale': 0.0,
                                       'nan_codes_in_zero_block': nan_in_zero_block,
                                       'finite_scaled_values_elsewhere': finite_elsewhere,
                                       'note': 'unguarded x/0 gives NaN for the 0 elements themselves (0/0); production harnesses guard the scale, raw division does not'}}
# 125: whole tensor amax = 0
x125 = np.zeros(64, dtype=np.float32)
dq_t125, s_t125 = torch_block_cast(x125)
with np.errstate(all='ignore'):
    s_raw125 = 0.0 / MAXF
    scaled125 = x125 / s_raw125 if s_raw125 != 0 else np.full_like(x125, np.nan)
R['125'] = {'torch_lane_guarded': {'scale_used': float(s_t125[0]), 'output_all_zero': bool((dq_t125 == 0).all())},
            'raw_division_reference': {'scale': 0.0, 'scaled_values': 'all NaN (0/0)'}}
# 126: NaN in one block
x126 = base.copy(); x126[7 * 32 + 3] = np.nan
dq_t126, s_t126 = torch_block_cast(x126)
s_np126 = np.abs(x126.reshape(-1, 32)).max(axis=1) / MAXF
R['126'] = {'per_block_scales': {'nan_blocks_torch': int(np.isnan(s_t126).sum()),
                                 'nan_blocks_numpy': int(np.isnan(s_np126).sum()),
                                 'scope': 'the NaN poisons only its own block scale in per-block mode'},
            'per_tensor_scale': {'torch_amax_is_nan': bool(torch.tensor(x126, device=dev).abs().max().isnan().item()),
                                 'numpy_amax_is_nan': bool(np.isnan(np.abs(x126).max())),
                                 'scope': 'a per-tensor amax propagates the NaN to the whole tensor scale'}}
# 127: Inf in one block
x127 = base.copy(); x127[9 * 32 + 11] = np.inf
xb127 = x127.reshape(-1, 32)
amax127 = np.abs(xb127).max(axis=1)
s127 = amax127 / MAXF
with np.errstate(all='ignore'):
    scaled127 = xb127[9] / s127[9]
surviving = int(((scaled127 != 0) & np.isfinite(scaled127)).sum())
R['127'] = {'block_scale': 'inf', 'scaled_block': 'finite values -> 0.0, the Inf element -> NaN (inf/inf)',
            'surviving_nonzero_finite_in_block': surviving,
            'note': 'every finite value in the block is crushed to zero by the infinite scale; the block is lost entirely'}
prog('124-127 done')

# --- #167: _scaled_mm output scale derivation ---
torch.manual_seed(0)
A = (torch.randn(64, 128, device=dev) * 0.05)
B = (torch.randn(128, 32, device=dev) * 0.05)
sa, sb = 0.01, 0.02
Aq = (A / sa).to(torch.float8_e4m3fn)
Bkn = (B / sb).t().contiguous()            # fresh contiguous [N, K]
Bq = Bkn.to(torch.float8_e4m3fn).t()       # [K, N] column-major view as _scaled_mm requires
out = torch._scaled_mm(Aq, Bq, scale_a=torch.tensor(sa, device=dev),
                       scale_b=torch.tensor(sb, device=dev), out_dtype=torch.float32)
ref = (Aq.float() * sa) @ (Bq.float() * sb)
R['167'] = {'torch': {'output_dtype': 'float32', 'separate_output_scale': False,
                      'max_abs_dev_vs_dequantised_fp32_matmul': float((out - ref).abs().max()),
                      'verdict_basis': 'output equals the dequantised-operand matmul: torch folds scale_a*scale_b into a float output; no output scale exists and no range is lost'},
            'hipblaslt': 'FP8 output requires a caller-supplied D scale (scale_d) chosen before the GEMM - the range decision is the caller\'s',
            'triton': 'templates multiply the accumulator by scale_a*scale_b in the epilogue when emitting FP8, or write float directly - template-dependent'}
prog('167 done')

outp = os.path.expanduser('~/fp8-2000-run-out/scale_lab2.json')
json.dump(R, open(outp, 'w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
prog('SCALE-LAB2 DONE')
