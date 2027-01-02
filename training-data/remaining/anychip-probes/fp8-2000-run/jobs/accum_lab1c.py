#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 5, accum_lab1c: second reruns.
- #244 Glimmer side: lab1b's exact-name lookup failed; this uses lab4a's
  proven substring match ('layers.10.' + 'mlp.gate_proj.weight') and prints
  the real tensor name found.
- #265 third regime: random-walk partials never reach e5m2's 57344 ceiling
  (0 clips in two regimes). Saturation needs drift: same-sign products with
  mean 256, sigma 64 - partials cross the ceiling linearly. Counts steps
  where |partial| exceeds max_finite, split into saturate-band (<= top_mid,
  rounds to 57344) and overflow (> top_mid, becomes Inf under 'ieee')."""
import json, struct, time, glob
import numpy as np

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/accum_lab1c.json'
R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try:
        with open(OUT, 'w') as f: json.dump(R, f, indent=1, default=float)
    except Exception as e:
        print('checkpoint failed:', e, flush=True)

def build_table(nbits, ebits, mbits, bias, specials):
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(1 << (nbits - 1)):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == emax_field:
            if specials == 'ieee': continue
            if m == (1 << mbits) - 1: continue
            v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        elif e == 0: v = (m / (1 << mbits)) * 2.0 ** (1 - bias)
        else: v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        vals.append(v); codes.append(c)
    return np.array(vals), np.array(codes, dtype=np.int64)

class Fmt:
    def __init__(self, name, nbits, ebits, mbits, bias, specials):
        self.name, self.mbits, self.specials = name, mbits, specials
        self.vals, self.codes = build_table(nbits, ebits, mbits, bias, specials)
        self.max_finite = float(self.vals[-1])
        self.top_mid = float(self.vals[-1] + (self.vals[-1] - self.vals[-2]) / 2)
    def q(self, x):
        x = np.asarray(x, dtype=np.float64)
        ax = np.abs(x); v, c = self.vals, self.codes
        idx = np.searchsorted(v, ax)
        idxc = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idxc] == ax)
        hi_i = idxc; lo_i = np.maximum(idx - 1, 0)
        d_lo = ax - v[lo_i]; d_hi = v[hi_i] - ax
        choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & (((c[lo_i] & ((1 << self.mbits) - 1)) % 2) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        pick = np.where(exact, idxc, pick)
        deq = v[pick].copy()
        over = ax > self.max_finite
        if over.any():
            if self.specials == 'ieee':
                deq = np.where(over & (ax > self.top_mid), np.inf, deq)
            else:
                deq = np.where(over, self.max_finite, deq)
        deq = np.where(x < 0, -deq, deq)
        deq = np.where(x == 0, 0.0, deq)
        return deq

E4M3 = Fmt('e4m3fn', 8, 4, 3, 7, 'fn')
E5M2 = Fmt('e5m2', 8, 5, 2, 15, 'ieee')
MF = E4M3.max_finite

def to_bf16(x):
    x = np.asarray(x, dtype=np.float64).astype(np.float32)
    u = x.view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000)
    return r.view(np.float32).astype(np.float64)

def rnd(x, prec):
    if prec == 'f32': return np.asarray(x, dtype=np.float64).astype(np.float32).astype(np.float64)
    if prec == 'f16':
        with np.errstate(over='ignore', invalid='ignore'):
            return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float64)
    if prec == 'bf16': return to_bf16(x)
    raise ValueError(prec)

def accum_serial(P, prec):
    acc = np.zeros(P.shape[0], dtype=np.float64)
    for k in range(P.shape[1]):
        acc = rnd(acc + P[:, k], prec)
    return acc

def relerr(a, ref):
    return float(np.sqrt(np.mean((a - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))

# ---------- #265 drift regime ----------
rng = np.random.default_rng(2651)
sat = {}
for K in [256, 1024, 4096]:
    P = rng.normal(256.0, 64.0, (48, K))
    acc = np.zeros(P.shape[0]); sat_ev = np.zeros(P.shape[0]); inf_ev = np.zeros(P.shape[0])
    for k in range(K):
        nxt = acc + P[:, k]
        sat_ev += ((np.abs(nxt) > E5M2.max_finite) & (np.abs(nxt) <= E5M2.top_mid)).astype(float)
        inf_ev += (np.abs(nxt) > E5M2.top_mid).astype(float)
        acc = E5M2.q(nxt)
    ref = P.sum(axis=1)
    sat[str(K)] = {'mean_saturate_events_per_dot': float(sat_ev.mean()),
                   'mean_overflow_to_inf_events_per_dot': float(inf_ev.mean()),
                   'share_dots_ending_nonfinite': float((~np.isfinite(acc)).mean()),
                   'final_err_vs_fp64_finite_only': relerr(acc[np.isfinite(acc)], ref[np.isfinite(acc)]) if np.isfinite(acc).any() else None}
R['265'] = {'regime': 'same-sign drift products, mean 256 sigma 64', 'by_K': sat,
            'walk_regimes_note': 'zero-mean products sigma 24 (normalised) and sigma 256: 0 ceiling events at every K - random-walk partials stay under the ceiling'}
prog('#265 drift done')

# ---------- #244 Glimmer side via substring match ----------
def st_headers(path):
    with open(path, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(hlen)), hlen

def st_read(path, want):
    hdr, hlen = st_headers(path)
    info = hdr[want]
    b0, b1 = info['data_offsets']
    with open(path, 'rb') as f:
        f.seek(8 + hlen + b0)
        raw = f.read(b1 - b0)
    dt = info['dtype']
    if dt == 'BF16':
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        arr = u.view(np.float32).astype(np.float64)
    elif dt == 'F16':
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float64)
    elif dt == 'F32':
        arr = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    else:
        raise ValueError(dt)
    return arr.reshape(info['shape'])

try:
    GW = None; gname = None
    for sf in sorted(glob.glob('/mnt/nvme-stage/models/glimmer-1.5-hf/*.safetensors')):
        hdr, _ = st_headers(sf)
        for name in hdr:
            if name == '__metadata__': continue
            if 'layers.10.' in name and 'mlp.gate_proj.weight' in name:
                GW = st_read(sf, name); gname = name; break
        if GW is not None: break
    if GW is None:
        R['244'] = {'glimmer_dense_gate': {'error': 'no layers.10 mlp.gate_proj tensor in any shard'}}
    else:
        rng2 = np.random.default_rng(244)
        K = GW.shape[1]
        x = rng2.standard_normal((32, K))
        sx = np.abs(x).max(axis=1, keepdims=True) / MF
        xq = np.clip(E4M3.q(x / sx) * sx, -MF * sx, MF * sx)
        rows = {}
        idxs = list(range(0, GW.shape[0], max(1, GW.shape[0] // 16)))[:16]
        for oi in idxs:
            w = GW[oi]
            sw = np.abs(w).max() / MF
            wq = np.clip(E4M3.q(w / sw) * sw, -MF * sw, MF * sw)
            P = xq * wq
            ref = P.sum(axis=1)
            rows[str(oi)] = {p: relerr(accum_serial(P, p), ref) for p in ['f32', 'bf16', 'f16']}
        agg = {p: float(np.mean([r[p] for r in rows.values()])) for p in ['f32', 'bf16', 'f16']}
        R['244'] = {'glimmer_dense_gate': {'tensor_name': gname, 'K': int(K),
                                           'n_output_rows': len(rows), 'mean_err_by_prec': agg},
                    'qwen4_expert_gate_from_lab1b': {'K': 2048, 'mean_err_by_prec': {'f32': 7.594376314775274e-07, 'bf16': 0.04714240933637501, 'f16': 0.006197515357928226}}}
    prog('#244 glimmer done')
except Exception as e:
    R['244'] = {'error': str(e)}
    prog(f'#244 FAILED {e}')

prog('ACCUM LAB1C DONE')
