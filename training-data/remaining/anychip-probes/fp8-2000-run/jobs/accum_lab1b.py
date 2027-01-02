#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 5, accum_lab1b: rerun of #244 (real-model dots) and #265
(e5m2 saturation, fixed regime) after lab1's first pass.
- #244: lab1's leg died on `import safetensors` (not installed in the venv).
  Glimmer weights are read here with a minimal safetensors reader (8-byte
  header length + JSON header + raw bf16 payload), Qwen4 expert weights from
  the F16 GGUF as before.
- #265: lab1 used sigma=24 operand draws, but make_products re-normalises by
  per-tensor amax, so post-quantisation products stayed O(1) and no partial
  ever approached e5m2's 57344 ceiling (0 clips at every K - a true but empty
  measurement). The rerun scales the PRODUCTS directly (product_sigma=256),
  which is the regime the idea asks about: partial sums that can reach the
  accumulator's ceiling.
Same accumulation engine semantics as accum_lab1 (serial, RNE per step)."""
import json, struct, time, glob
import numpy as np

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/accum_lab1b.json'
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
    if prec == 'f64': return x
    if prec == 'f32': return np.asarray(x, dtype=np.float64).astype(np.float32).astype(np.float64)
    if prec == 'f16':
        with np.errstate(over='ignore', invalid='ignore'):
            return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float64)
    if prec == 'bf16': return to_bf16(x)
    if prec == 'e5m2': return E5M2.q(x)
    if prec == 'e4m3': return E4M3.q(x)
    raise ValueError(prec)

def accum_serial(P, prec):
    acc = np.zeros(P.shape[0], dtype=np.float64)
    for k in range(P.shape[1]):
        acc = rnd(acc + P[:, k], prec)
    return acc

def relerr(a, ref):
    return float(np.sqrt(np.mean((a - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))

# ---------- #265 rerun: products at a scale that can reach the ceiling ----------
rng = np.random.default_rng(265)
sat = {}
for K in [256, 1024, 4096, 16384]:
    P = rng.standard_normal((48, K)) * 256.0
    acc = np.zeros(P.shape[0]); events = np.zeros(P.shape[0]); worst = np.zeros(P.shape[0])
    for k in range(K):
        nxt = acc + P[:, k]
        q = E5M2.q(nxt)
        ev = np.abs(nxt) > E5M2.max_finite
        events += ev.astype(float)
        worst = np.maximum(worst, np.where(ev, np.abs(nxt) - E5M2.max_finite, 0.0))
        acc = q
    ref = P.sum(axis=1)
    sat[str(K)] = {'mean_clip_events_per_dot': float(events.mean()),
                   'share_dots_with_any_clip': float((events > 0).mean()),
                   'mean_worst_excess_when_clipped': float(worst[events > 0].mean()) if (events > 0).any() else 0.0,
                   'final_err_vs_fp64': relerr(acc, ref),
                   'share_dots_ending_nonfinite': float((~np.isfinite(acc)).mean())}
R['265'] = {'product_sigma': 256.0, 'e5m2_max_finite': E5M2.max_finite, 'by_K': sat,
            'lab1_empty_regime_note': 'sigma=24 normalised products: 0 clips at K<=16384 (partials never reached the ceiling)'}
prog('#265 rerun done')

# ---------- #244: real-model dots ----------
def read_gguf_header(path):
    with open(path, 'rb') as f:
        magic, version, nt, nkv = struct.unpack('<I I Q Q', f.read(24))
        assert magic == 0x46554747
        def rd_str(f):
            ln = struct.unpack('<Q', f.read(8))[0]
            return f.read(ln).decode('utf-8', 'replace')
        def rd_val(f, t):
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if t == 8: return rd_str(f)
            if t == 9:
                et, ln = struct.unpack('<I Q', f.read(12))
                return [rd_val(f, et) for _ in range(ln)]
            raw = f.read(sizes[t])
            fmtch = {0: '<B', 1: '<b', 2: '<h', 3: '<H', 4: '<i', 5: '<I', 6: '<f', 7: '<?', 10: '<q', 11: '<Q', 12: '<d'}
            return struct.unpack(fmtch[t], raw)[0] if t in fmtch else raw
        align = 32; kv = {}
        for _ in range(nkv):
            k = rd_str(f); t = struct.unpack('<I', f.read(4))[0]
            v = rd_val(f, t); kv[k] = v
            if k == 'general.alignment': align = v if isinstance(v, int) else 32
        tensors = []
        for _ in range(nt):
            name = rd_str(f)
            nd = struct.unpack('<I', f.read(4))[0]
            dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
            tt = struct.unpack('<I', f.read(4))[0]
            off = struct.unpack('<Q', f.read(8))[0]
            tensors.append((name, dims, tt, off))
        data_start = (f.tell() + align - 1) // align * align
    return data_start, tensors, kv

def st_read(path, want):
    with open(path, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        if want not in hdr: return None
        info = hdr[want]
        b0, b1 = info['data_offsets']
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
    QWEN4_GGUF = '/mnt/nvme-stage/models/work/auth-phase2/qwen4-f16.gguf'
    ds, tensors, kv = read_gguf_header(QWEN4_GGUF)
    Wexp = None
    for name, dims, tt, off in tensors:
        if name == 'blk.10.ffn_gate_exps.weight':
            n = int(np.prod(dims))
            with open(QWEN4_GGUF, 'rb') as f:
                f.seek(ds + off); raw = f.read(n * 2)
            Wexp = np.frombuffer(raw, dtype=np.float16).astype(np.float64).reshape(dims)
    E0 = Wexp.reshape(256, 512, 2048)[0]  # expert 0: (512 outputs, 2048 K), ggml ne order [hidden fastest]
    GW = None
    for sf in sorted(glob.glob('/mnt/nvme-stage/models/glimmer-1.5-hf/*.safetensors')):
        GW = st_read(sf, 'model.layers.10.mlp.gate_proj.weight')
        if GW is not None: break
    out = {}
    rng2 = np.random.default_rng(244)
    for label, Wm in [('qwen4_expert_gate', E0), ('glimmer_dense_gate', GW)]:
        if Wm is None:
            out[label] = {'error': 'tensor not found'}
            continue
        K = Wm.shape[1]
        x = rng2.standard_normal((32, K))
        sx = np.abs(x).max(axis=1, keepdims=True) / MF
        xq = np.clip(E4M3.q(x / sx) * sx, -MF * sx, MF * sx)
        rows = {}
        idxs = list(range(0, Wm.shape[0], max(1, Wm.shape[0] // 16)))[:16]
        for oi in idxs:
            w = Wm[oi]
            sw = np.abs(w).max() / MF
            wq = np.clip(E4M3.q(w / sw) * sw, -MF * sw, MF * sw)
            P = xq * wq
            ref = P.sum(axis=1)
            rows[str(oi)] = {p: relerr(accum_serial(P, p), ref) for p in ['f32', 'bf16', 'f16']}
        agg = {p: float(np.mean([r[p] for r in rows.values()])) for p in ['f32', 'bf16', 'f16']}
        gap = {p: agg[p] for p in agg}
        out[label] = {'K': int(K), 'n_output_rows': len(rows), 'mean_err_by_prec': agg}
    if 'qwen4_expert_gate' in out and 'glimmer_dense_gate' in out and 'mean_err_by_prec' in out.get('qwen4_expert_gate', {}) and 'mean_err_by_prec' in out.get('glimmer_dense_gate', {}):
        out['gap_bf16_minus_f32'] = {
            'qwen4_expert': out['qwen4_expert_gate']['mean_err_by_prec']['bf16'] - out['qwen4_expert_gate']['mean_err_by_prec']['f32'],
            'glimmer_dense': out['glimmer_dense_gate']['mean_err_by_prec']['bf16'] - out['glimmer_dense_gate']['mean_err_by_prec']['f32']}
    R['244'] = out
    prog('#244 done')
except Exception as e:
    R['244'] = {'error': str(e)}
    prog(f'#244 FAILED {e}')

prog('ACCUM LAB1B DONE')
