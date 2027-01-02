#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""SCALE lab L3b: #147 (fixed tensor divisible by both block sizes), #148, and an
interleaved re-bench of #121's pow2-vs-free timing (the L3 sequential bench showed
an implausible 11.5% pow2 gain - verify before any verdict)."""
import json, math, re, struct, time
import numpy as np
t0 = time.time()
def hb(m): print(f'[{time.time()-t0:8.1f}s] {m}', flush=True)
OUT = os.path.expanduser('~/fp8-2000-run-out')
R = {}

def build_table(ebits, mbits, bias, specials):
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(128):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == emax_field:
            if specials == 'ieee':
                continue
            if m == (1 << mbits) - 1:
                continue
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
        self.max_finite = float(self.vals[-1])
        self.top_mid = float(self.vals[-1] + (self.vals[-1] - self.vals[-2]) / 2)
        self.inf_code = ((1 << ebits) - 1) << mbits
    def quantize_mag(self, x):
        v, c = self.vals, self.codes
        idx = np.searchsorted(v, x, side='left')
        idx_c = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idx_c] == x)
        hi_i = np.minimum(idx, len(v) - 1); lo_i = np.maximum(idx - 1, 0)
        d_lo = x - v[lo_i]; d_hi = v[hi_i] - x
        choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & (((c[lo_i] & ((1 << self.mbits) - 1)) % 2) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        codes = np.where(exact, c[idx_c], c[pick]).copy(); deq = np.where(exact, v[idx_c], v[pick]).copy()
        kind = np.zeros(x.shape, dtype=np.uint8)
        over = x > self.max_finite
        if np.any(over):
            xo = x[over]
            if self.specials == 'ieee':
                is_inf = xo > self.top_mid
                codes[over] = np.where(is_inf, self.inf_code, int(c[-1])).astype(np.uint8)
                deq[over] = np.where(is_inf, np.inf, self.max_finite); kind[over] = is_inf.astype(np.uint8)
            else:
                codes[over] = int(c[-1]); deq[over] = self.max_finite
        return codes, deq, kind
    def quantize(self, x):
        x = np.asarray(x, dtype=np.float64)
        sign = (x < 0) | ((x == 0) & np.signbit(x))
        codes, deq, kind = self.quantize_mag(np.abs(x))
        codes = np.where(sign, codes | 0x80, codes).astype(np.uint8)
        deq = np.where(sign, -deq, deq)
        return np.where(x == 0, 0, codes).astype(np.uint8), np.where(x == 0, 0.0, deq), kind

E4 = BulkFP8('E4M3FN', 4, 3, 7, 'fn')
MAXF = E4.max_finite
def relrms(deq, x):
    x = np.asarray(x, dtype=np.float64); deq = np.asarray(deq, dtype=np.float64)
    d = float((x ** 2).sum())
    return math.sqrt(float(((deq - x) ** 2).sum()) / d) if d > 0 else 0.0
def block_q(x, block):
    xf = np.asarray(x, dtype=np.float64).ravel()
    n = (xf.size // block) * block
    xb = xf[:n].reshape(-1, block)
    amax = np.abs(xb).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / MAXF, 1.0)
    out = (E4.quantize(xb / s)[1] * s).ravel()
    if n < xf.size:
        tail = xf[n:]
        st = np.abs(tail).max() / MAXF if np.abs(tail).max() > 0 else 1.0
        out = np.concatenate([out, E4.quantize(tail / st)[1] * st])
    return out

def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            f.read(16)
            nr = struct.unpack('<I', f.read(4))[0]
            entries[name] = np.frombuffer(f.read(4 * nr), dtype=np.float32).copy()
    return entries
SUFFIX = re.compile(r'\s*\((view|permuted|reshaped|transposed)\)\s*$')
def parse_name(name):
    n = name
    while SUFFIX.search(n):
        n = SUFFIX.sub('', n)
    m = re.match(r'^(.*)-(\d+)$', n)
    return (m.group(1), int(m.group(2))) if m else (n, None)
def class_map(entries):
    cm = {}
    for name, arr in entries.items():
        b, _ = parse_name(name)
        cm.setdefault(b, []).append((name, arr))
    return cm
def pool(cm, bases, cap=2_000_000, seed=11):
    parts = [arr for b in bases for _, arr in cm.get(b, [])]
    x = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    if x.size > cap:
        x = x[np.random.default_rng(seed).choice(x.size, cap, replace=False)]
    return x

QCM = class_map(load_bin(f'{OUT}/act_qwen4.bin'))
QW_ACT_BASES = ['norm', 'hc_norm', 'l_last', 'final_output', 'linear_attn_out', 'attn_output',
    'ffn_moe_gate', 'ffn_moe_up', 'ffn_moe_swiglu', 'ffn_moe_down', 'ffn_moe_out', 'ffn_moe_weighted',
    'ffn_gate', 'ffn_up', 'ffn_swiglu', 'ffn_out', 'ffn_shexp', 'ffn_shexp_gated',
    'linear_attn_qkvz', 'linear_attn_qkv_mixed', 'q_conv', 'k_conv', 'v_conv',
    'conv_output_silu', 'z', 'new_state', 'state_predelta', 'ple_embd', 'model.input_embed', 'result_norm']
QA = pool(QCM, QW_ACT_BASES)
hb(f'QA {QA.size:,}')

# #148: K=1000, block=128 -> 7 full blocks + 104-value tail
x148 = QA[:1000].astype(np.float64)
own = block_q(x148, 128)
xb8 = x148[:896].reshape(-1, 128)
s8 = np.abs(xb8).max(axis=1, keepdims=True) / MAXF
s_last = float(s8[-1, 0])
tail_inherit = np.concatenate([(E4.quantize(xb8 / s8)[1] * s8).ravel(),
                               E4.quantize(x148[896:] / s_last)[1] * s_last])
R['148'] = {'tail_own_scale_err': relrms(own, x148), 'tail_inherited_scale_err': relrms(tail_inherit, x148),
            'lanes': 'numpy reference and the torch cast harness both give the partial block its own amax scale; '
                     'torch _scaled_mm accepts only per-tensor/per-row scales in this stack, so partial blocks never reach the GEMM lane'}
hb(f"#148 {R['148']}")

import torch
torch.manual_seed(0)
dev = 'cuda'
def bench(fn, iters=60):
    for _ in range(6): fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.time() - t) / iters * 1000.0

# #121 interleaved re-bench: alternate free/pow2 within each round, 5 rounds
A = torch.randn(2048, 4096, device=dev) * 0.05
B = torch.randn(4096, 2048, device=dev) * 0.05
def gemm_with_scale(sa_val):
    Aq = (A / sa_val).to(torch.float8_e4m3fn)
    Bq = (B.t().contiguous() / sa_val).to(torch.float8_e4m3fn).t()
    return torch._scaled_mm(Aq, Bq, scale_a=torch.tensor(sa_val, device=dev),
                            scale_b=torch.tensor(sa_val, device=dev), out_dtype=torch.float32)
free_ts, pow2_ts = [], []
for r in range(5):
    free_ts.append(bench(lambda: gemm_with_scale(0.0137), iters=30))
    pow2_ts.append(bench(lambda: gemm_with_scale(0.015625), iters=30))
R['121_rebench'] = {'free_ms_rounds': free_ts, 'pow2_ms_rounds': pow2_ts,
                    'free_median': float(np.median(free_ts)), 'pow2_median': float(np.median(pow2_ts))}
hb(f"#121 rebench {R['121_rebench']}")

# #147: tensor sized divisible by 256 and 96 (256*96*64 values)
Y = torch.randn(256 * 96 * 64, device=dev) * 0.05
def scale_pass_flat(x, block):
    xb = x.reshape(-1, block)
    amax = xb.abs().amax(dim=1, keepdim=True)
    s = torch.where(amax > 0, amax / MAXF, torch.ones_like(amax))
    return (xb / s).to(torch.float8_e4m3fn), s
t_al = bench(lambda: scale_pass_flat(Y, 256))
t_st = bench(lambda: scale_pass_flat(Y, 96))
R['147'] = {'quantise_pass_ms_aligned256': t_al, 'quantise_pass_ms_straddle96': t_st,
            'scale_segments_per_256_tile': {'aligned': 1, 'straddle96': 3},
            'scale_count_ratio': (Y.numel() // 96) / (Y.numel() // 256)}
hb(f"#147 {R['147']}")

json.dump(R, open(f'{OUT}/scale_lab3b.json', 'w'), indent=1, default=float)
hb('SCALE-LAB3B DONE')
print(json.dumps(R, indent=1, default=float)[:4000], flush=True)
