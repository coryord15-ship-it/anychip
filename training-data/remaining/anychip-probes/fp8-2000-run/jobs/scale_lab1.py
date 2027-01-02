#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign SCALE layer lab L1 (weights-side tranche).
Real tensors: Glimmer safetensors (layer-10 q/gate/o slices, embed slice,
sampled q_proj layers) and Qwen4 blk.10 ffn_gate_exps from the F16 GGUF.
Quantisation: fp8ref-exact numpy (FmtCPU, s0/s1-verified semantics).
Prints one JSON object of raw measurements; verdict prose is written from it.
Ideas covered: 111,113,114,118,119,120,122,123,124,125,126,127,128,129,130,
135,136,137,138,139,142,143,144,145,146,149,150,156,157,158,159,160,161,
162,163,164,165,166,167."""
import os, sys, json, struct, math, glob
os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
os.environ.setdefault('TENSILE_AUTO_GSU_ALGO', '1')
import numpy as np

R = {}
def prog(m): print(m, flush=True)
def relrms(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))

# ---------- formats (s0_anchor semantics) ----------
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
        self.name, self.mbits, self.specials, self.nbits = name, mbits, specials, nbits
        self.vals, self.codes = build_table(nbits, ebits, mbits, bias, specials)
        self.max_finite = float(self.vals[-1])
        self.top_mid = float(self.vals[-1] + (self.vals[-1] - self.vals[-2]) / 2)
    def q(self, x):
        """x float array -> dequantised float64 array (sign applied)."""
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

def round_scale(s, mode):
    """Round scale value(s) to a storage grid. mode: fp32, bf16, e4m3, e5m2,
    pow2, pow2ceil, e4m3ceil, e4m3floor."""
    s = np.asarray(s, dtype=np.float64)
    if mode == 'fp32': return s.astype(np.float32).astype(np.float64)
    if mode == 'bf16':
        u = s.astype(np.float32).view(np.uint32)
        u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
        return u.view(np.float32).astype(np.float64)
    if mode == 'pow2': return np.exp2(np.round(np.log2(np.maximum(s, 1e-300))))
    if mode == 'pow2ceil': return np.exp2(np.ceil(np.log2(np.maximum(s, 1e-300))))
    if mode in ('e4m3', 'e5m2'):
        f = E4M3 if mode == 'e4m3' else E5M2
        return f.q(s)
    if mode == 'e4m3ceil':
        v = E4M3.vals
        i = np.searchsorted(v, s)
        return v[np.minimum(i, len(v) - 1)]
    if mode == 'e4m3floor':
        v = E4M3.vals
        i = np.searchsorted(v, s)
        return v[np.maximum(i - 1, 0)]
    raise ValueError(mode)

def scaled_q(x, fmt, axis_mode, block=None, scale_mode='fp32', clip_pct=None):
    """Quantise x with scales derived per axis_mode. Returns dequantised array.
    axis_mode: tensor | row | col | block (flat, needs block) | tile (needs block=(a,b))"""
    x = np.asarray(x, dtype=np.float32)
    xf = x.astype(np.float64)
    if axis_mode == 'tensor':
        amax = np.abs(xf).max()
        if clip_pct is not None:
            amax = np.percentile(np.abs(xf), clip_pct)
        s = amax / fmt.max_finite if amax > 0 else 1.0
        s = float(round_scale(np.array([s]), scale_mode)[0])
        return fmt.q(xf / s) * s
    if axis_mode == 'row':
        amax = np.abs(xf).max(axis=1, keepdims=True)
        s = np.where(amax > 0, amax / fmt.max_finite, 1.0)
        s = round_scale(s, scale_mode)
        return fmt.q(xf / s) * s
    if axis_mode == 'col':
        amax = np.abs(xf).max(axis=0, keepdims=True)
        s = np.where(amax > 0, amax / fmt.max_finite, 1.0)
        s = round_scale(s, scale_mode)
        return fmt.q(xf / s) * s
    if axis_mode == 'block':
        flat = xf.ravel()
        n = (flat.size // block) * block
        xb = flat[:n].reshape(-1, block)
        amax = np.abs(xb).max(axis=1, keepdims=True)
        s = np.where(amax > 0, amax / fmt.max_finite, 1.0)
        s = round_scale(s, scale_mode)
        out = (fmt.q(xb / s) * s).ravel()
        if n < flat.size:
            tail = flat[n:]
            st = np.abs(tail).max() / fmt.max_finite if np.abs(tail).max() > 0 else 1.0
            out = np.concatenate([out, fmt.q(tail / st) * st])
        return out.reshape(x.shape)
    if axis_mode == 'tile':
        a, b = block
        Rr, Cc = xf.shape
        out = np.empty_like(xf)
        for i in range(0, Rr, a):
            for j in range(0, Cc, b):
                t = xf[i:i + a, j:j + b]
                amax = np.abs(t).max()
                s = amax / fmt.max_finite if amax > 0 else 1.0
                out[i:i + a, j:j + b] = fmt.q(t / s) * s
        return out
    raise ValueError(axis_mode)

# ---------- tensor loading ----------
GLIMMER_DIR = '/mnt/nvme-stage/models/glimmer-1.5-hf'
QWEN4_GGUF = '/mnt/nvme-stage/models/work/auth-phase2/qwen4-f16.gguf'

def read_safetensors(path):
    with open(path, 'rb') as f:
        hlen = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(hlen))
        base = 8 + hlen
        for name, meta in header.items():
            if name == '__metadata__': continue
            b0, b1 = meta['data_offsets']
            f.seek(base + b0)
            raw = f.read(b1 - b0)
            dt = meta['dtype']
            if dt == 'BF16':
                u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
                arr = (u << 16).view(np.float32)
            elif dt == 'F16':
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            elif dt == 'F32':
                arr = np.frombuffer(raw, dtype=np.float32)
            else:
                raise ValueError(dt)
            yield name, np.ascontiguousarray(arr, dtype=np.float32), tuple(meta['shape'])

def load_glimmer_tensor(want_sub, want_layer=None):
    shards = sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors')))
    for sp in shards:
        with open(sp, 'rb') as f:
            hlen = struct.unpack('<Q', f.read(8))[0]
            header = json.loads(f.read(hlen))
        for name, meta in header.items():
            if want_sub in name and (want_layer is None or f'layers.{want_layer}.' in name):
                for n2, arr, shape in read_safetensors(sp):
                    if n2 == name:
                        return name, arr.reshape(shape) if len(shape) == 2 else arr, shape
    raise KeyError(want_sub)

def glimmer_headers():
    shards = sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors')))
    out = []
    for sp in shards:
        with open(sp, 'rb') as f:
            hlen = struct.unpack('<Q', f.read(8))[0]
            header = json.loads(f.read(hlen))
        for name, meta in header.items():
            if name == '__metadata__': continue
            out.append((name, tuple(meta['shape'])))
    return out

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
            v = rd_val(f, t)
            kv[k] = v
            if k == 'general.alignment':
                align = v if isinstance(v, int) else 32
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

def load_qwen4_flat(want, n_values):
    data_start, tensors, kv = read_gguf_header(QWEN4_GGUF)
    for name, dims, tt, off in tensors:
        if name == want:
            assert tt == 1, (name, tt)
            with open(QWEN4_GGUF, 'rb') as f:
                f.seek(data_start + off)
                raw = f.read(n_values * 2)
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32), dims, kv
    raise KeyError(want)

prog('loading tensors')
n_q, GLQ, shp_q = load_glimmer_tensor('self_attn.q_proj.weight', 10)
GLQ = GLQ[:1024]
prog(f'GLQ {n_q} {GLQ.shape}')
n_g, GLG, shp_g = load_glimmer_tensor('mlp.gate_proj.weight', 10)
GLG = GLG[:1024]
prog(f'GLG {n_g} {GLG.shape}')
n_o, GLO, shp_o = load_glimmer_tensor('self_attn.o_proj.weight', 10)
GLO = GLO[:1024]
prog(f'GLO {n_o} {GLO.shape}')
n_e, EMB, shp_e = load_glimmer_tensor('embed_tokens.weight')
EMB = EMB[:4096]
prog(f'EMB {n_e} {EMB.shape}')
QWG, qwg_dims, QKV = load_qwen4_flat('blk.10.ffn_gate_exps.weight', 4199936)
prog(f'QWG dims {qwg_dims}')
np.save('/tmp/_lab_tensors.npy', np.zeros(1))  # scratch marker

# ---------- 111 / 150: scaling axes on GLQ + GLG ----------
for tname, T in (('GLQ', GLQ), ('GLG', GLG)):
    R[f'111_{tname}'] = {
        'per_tensor': relrms(scaled_q(T, E4M3, 'tensor'), T),
        'per_row_out': relrms(scaled_q(T, E4M3, 'row'), T),
        'per_col_in': relrms(scaled_q(T, E4M3, 'col'), T),
        'per_token_note': 'per-token is the activation-side name for the contraction-axis scale; on a weight matrix it coincides with per_col_in',
    }
prog('111 done')

# ---------- 113: tile vs row at equal scale count ----------
T = GLQ
a = 64; b = T.shape[1] // a
tile_err = relrms(scaled_q(T, E4M3, 'tile', block=(a, b)), T)
row_err = R['111_GLQ']['per_row_out']
R['113'] = {'tile_shape': [a, b], 'tile_scales': (T.shape[0] // a) * (T.shape[1] // b),
            'row_scales': T.shape[0], 'tile_err': tile_err, 'row_err': row_err,
            'diff': tile_err - row_err}
prog('113 done')

# ---------- 114: block-size error curve on GLG flat ----------
curve = {}
for bs in (16, 32, 64, 128, 256, 512, 1024):
    curve[bs] = relrms(scaled_q(GLG, E4M3, 'block', block=bs), GLG)
curve['tensor'] = relrms(scaled_q(GLG, E4M3, 'tensor'), GLG)
base = curve[16]
knee = min(bs for bs in (16, 32, 64, 128, 256, 512, 1024) if curve[bs] <= 1.05 * base)
R['114'] = {'curve': curve, 'knee_block': knee, 'criterion': 'smallest block with error <= 1.05x block-16 error'}
prog('114 done')

# ---------- 118/119/120: scale storage formats (block-32 on GLG) ----------
e_fp32 = relrms(scaled_q(GLG, E4M3, 'block', block=32, scale_mode='fp32'), GLG)
R['118'] = {'fp32_scale_err': e_fp32,
            'bf16_scale_err': relrms(scaled_q(GLG, E4M3, 'block', block=32, scale_mode='bf16'), GLG)}
R['119'] = {'e4m3_scale_err': relrms(scaled_q(GLG, E4M3, 'block', block=32, scale_mode='e4m3'), GLG),
            'e5m2_scale_err': relrms(scaled_q(GLG, E4M3, 'block', block=32, scale_mode='e5m2'), GLG),
            'fp32_scale_err': e_fp32}
R['120'] = {'pow2_scale_err': relrms(scaled_q(GLG, E4M3, 'block', block=32, scale_mode='pow2'), GLG),
            'fp32_scale_err': e_fp32}
prog('118-120 done')

# ---------- 122/123: scale underflow / saturation ----------
def block_scales(x, block, fmt):
    flat = np.abs(np.asarray(x, dtype=np.float64)).ravel()
    n = (flat.size // block) * block
    xb = flat[:n].reshape(-1, block)
    return xb.max(axis=1) / fmt.max_finite
sc32 = block_scales(GLG, 32, E4M3)
R['122'] = {'e5m2_min_subnormal': 2.0 ** -16, 'underflow_threshold_scale': 2.0 ** -17,
            'trigger_amax_e4m3data': 448.0 * 2.0 ** -17,
            'measured_zero_scales_glg_block32_in_e5m2': int((round_scale(sc32, 'e5m2') == 0).sum()),
            'n_scales': int(sc32.size), 'min_scale': float(sc32.min())}
R['123'] = {'e4m3_max': 448.0, 'trigger_amax_e4m3data': 448.0 * 448.0,
            'trigger_amax_e5m2data': 448.0 * 57344.0,
            'measured_saturated_glg_block32_in_e4m3': int((sc32 > 448.0).sum()),
            'max_scale': float(sc32.max()),
            'glimmer_max_weight_overall': 34.25, 'qwen4_max_weight_overall': 237.16}
prog('122-123 done')

# ---------- 128/129/130: outlier mechanics on GLG blocks ----------
flat = GLG.astype(np.float64).ravel()
n32 = (flat.size // 32) * 32
blocks = flat[:n32].reshape(-1, 32).copy()
med = np.median(np.abs(blocks))
def nonoutlier_err(bl):
    dq = scaled_q(bl, E4M3, 'block', block=32)
    return dq
base_blocks = blocks.copy()
res128 = {}
for mult in (10, 100):
    mod = blocks.copy()
    amax_i = np.abs(mod).argmax(axis=1)
    rows = np.arange(mod.shape[0])
    orig_vals = mod[rows, amax_i].copy()
    mod[rows, amax_i] = np.sign(np.where(orig_vals == 0, 1, orig_vals)) * med * mult
    dq_mod = scaled_q(mod, E4M3, 'block', block=32)
    mask = np.ones(mod.shape, dtype=bool); mask[rows, amax_i] = False
    e_with = float(np.sqrt((((dq_mod - mod) ** 2) * mask).sum() / ((mod ** 2) * mask).sum()))
    dq_base = scaled_q(base_blocks, E4M3, 'block', block=32)
    e_base = float(np.sqrt((((dq_base - base_blocks) ** 2) * mask).sum() / ((base_blocks ** 2) * mask).sum()))
    res128[mult] = {'err_nonoutlier_with_outlier': e_with, 'err_nonoutlier_baseline': e_base,
                    'increase_ratio': e_with / e_base}
R['128'] = res128
res129 = {}
tensor_err_small = None
for mult in (2, 5, 10, 20, 50, 100, 200, 500):
    mod = blocks.copy()
    amax_i = np.abs(mod).argmax(axis=1)
    rows = np.arange(mod.shape[0])
    mod[rows, amax_i] = med * mult
    dq_mod = scaled_q(mod, E4M3, 'block', block=32)
    mask = np.ones(mod.shape, dtype=bool); mask[rows, amax_i] = False
    e_block = float(np.sqrt((((dq_mod - mod) ** 2) * mask).sum() / ((mod ** 2) * mask).sum()))
    dq_t = scaled_q(mod, E4M3, 'tensor')
    e_tensor = float(np.sqrt((((dq_t - mod) ** 2) * mask).sum() / ((mod ** 2) * mask).sum()))
    res129[mult] = {'block_err_small': e_block, 'tensor_err_small': e_tensor,
                    'block_still_protects': bool(e_block < e_tensor)}
R['129'] = {'by_outlier_to_median_ratio': res129, 'block_median_abs': float(med)}
res130 = {}
for pct in (100, 99.9, 99.5, 99, 98, 95, 90):
    dq = scaled_q(GLG, E4M3, 'tensor', clip_pct=pct)
    res130[pct] = relrms(dq, GLG)
R['130'] = {'errors_by_clip_percentile': res130,
            'best': min(res130, key=res130.get)}
prog('128-130 done')

# ---------- 135/136/137: storage + traffic arithmetic ----------
R['135'] = {'block32_fp32scale_share': (4 / 32) / (1 + 4 / 32),
            'block128_fp32scale_share': (4 / 128) / (1 + 4 / 128),
            'block32_e4m3scale_share': (1 / 32) / (1 + 1 / 32),
            'block128_e4m3scale_share': (1 / 128) / (1 + 1 / 128),
            'note': 'share of total operand traffic (1 byte/elem FP8 data + scale bytes) attributable to scales'}
hdrs = glimmer_headers()
tot_el = sum(int(np.prod(s)) for _, s in hdrs)
tot_rows = sum(s[0] for _, s in hdrs if len(s) >= 1)
n_t = len(hdrs)
R['136'] = {'n_tensors': n_t, 'total_elements': tot_el,
            'per_tensor_bytes': n_t * 4,
            'per_row_bytes': tot_rows * 4,
            'block128_bytes': math.ceil(tot_el / 128) * 4,
            'block32_bytes': math.ceil(tot_el / 32) * 4,
            'block16_bytes': math.ceil(tot_el / 16) * 4,
            'scale_dtype': 'fp32 (4 bytes); divide by 4 for e4m3-stored scales'}
kvkeys = {k: v for k, v in QKV.items() if isinstance(v, (int, float))}
R['137'] = {'qwen4_metadata_ints': kvkeys}
prog('135-137 done (137 config in results prose)')

# ---------- 138: shared scale across layers (role q_proj, sampled layers) ----------
layers = (0, 13, 26, 39, 51)
ts = []
for L in layers:
    _, t, _ = load_glimmer_tensor('self_attn.q_proj.weight', L)
    ts.append(t[:256].astype(np.float64))
per_layer = [relrms(scaled_q(t, E4M3, 'tensor'), t) for t in ts]
allmax = max(np.abs(t).max() for t in ts)
shared_errs = []
for t in ts:
    s = allmax / E4M3.max_finite
    shared_errs.append(relrms(E4M3.q(t / s) * s, t))
R['138'] = {'layers_sampled': layers, 'per_layer_errs': per_layer,
            'shared_scale_errs': shared_errs,
            'added_per_layer': [se - pe for se, pe in zip(shared_errs, per_layer)]}
prog('138 done')

# ---------- 139: shared scale across experts (Qwen4 layer 10 gate) ----------
exp = QWG.reshape(256, -1).astype(np.float64)
per_exp = []
for i in range(256):
    per_exp.append(relrms(scaled_q(exp[i], E4M3, 'tensor'), exp[i]))
s_all = np.abs(exp).max() / E4M3.max_finite
shared_exp = [relrms(E4M3.q(exp[i] / s_all) * s_all, exp[i]) for i in range(256)]
added = np.array(shared_exp) - np.array(per_exp)
worst = int(np.argmax(added))
smallest_amax = int(np.argmin(np.abs(exp).max(axis=1)))
R['139'] = {'worst_expert_by_added_error': worst, 'added_worst': float(added[worst]),
            'per_expert_err_worst': float(per_exp[worst]), 'shared_err_worst': float(shared_exp[worst]),
            'smallest_amax_expert': smallest_amax, 'added_smallest_amax': float(added[smallest_amax]),
            'note': 'least-used expert proxied by smallest tensor amax (routing counts need activation capture)'}
prog('139 done')

# ---------- 142/143/144/145/146: two-level + MX ----------
T = GLG
e_block = relrms(scaled_q(T, E4M3, 'block', block=128), T)
# two-level: tensor scale first, then block scales on the rescaled tensor
s_t = np.abs(T).max() / E4M3.max_finite
T1 = (T.astype(np.float64) / s_t)
dq2 = scaled_q(T1, E4M3, 'block', block=128) * s_t
R['142'] = {'block128_alone_err': e_block, 'two_level_err': relrms(dq2, T),
            'storage_note': 'two-level adds one fp32 per tensor over block-alone at the same block size'}
# 143: second level pow2
flat = T1.ravel(); n = (flat.size // 128) * 128
xb = flat[:n].reshape(-1, 128)
amax = np.abs(xb).max(axis=1, keepdims=True)
s2 = np.where(amax > 0, amax / E4M3.max_finite, 1.0)
s2p = round_scale(s2, 'pow2')
dq143 = (E4M3.q(xb / s2p) * s2p).ravel()
tail = flat[n:]
st = np.abs(tail).max() / E4M3.max_finite if tail.size and np.abs(tail).max() > 0 else 1.0
dq143 = np.concatenate([dq143, E4M3.q(tail / st) * st]).reshape(T.shape) * s_t
R['143'] = {'two_level_pow2_second_err': relrms(dq143, T), 'two_level_free_second_err': R['142']['two_level_err']}
# 144/146: MX-style pow2 shared scale per block vs free scale (GLG block32 + block128)
for bs, key in ((32, '144'), (128, '144b')):
    e_free = relrms(scaled_q(T, E4M3, 'block', block=bs), T)
    e_mx = relrms(scaled_q(T, E4M3, 'block', block=bs, scale_mode='pow2'), T)
    R[key] = {'block': bs, 'free_scale_err': e_free, 'mx_pow2_scale_err': e_mx,
              'shared_exponent_component': e_mx - e_free,
              'unscaled_element_err': relrms(E4M3.q(T), T)}
R['146'] = {'e8m0_pow2_err_block32_GLQ': relrms(scaled_q(GLQ, E4M3, 'block', block=32, scale_mode='pow2'), GLQ),
            'fp32_scale_err_block32_GLQ': relrms(scaled_q(GLQ, E4M3, 'block', block=32, scale_mode='fp32'), GLQ)}
# 145: MX failing block size on wide-range tensors (QWG flat + EMB flat)
R['145'] = {}
for tname, TT in (('QWG', QWG.reshape(1, -1)), ('EMB', EMB)):
    row = {}
    for bs in (32, 64, 128, 256):
        ef = relrms(scaled_q(TT, E4M3, 'block', block=bs), TT)
        em = relrms(scaled_q(TT, E4M3, 'block', block=bs, scale_mode='pow2'), TT)
        row[bs] = {'free': ef, 'mx': em, 'ratio': em / ef}
    R['145'][tname] = row
prog('142-146 done')

# ---------- 149/165/166: GEMM probe ----------
W = GLQ.astype(np.float64)          # [1024, 4096] (q_proj rows are 4096 wide)
xs = EMB[:8].astype(np.float64)     # 8 real vectors of width 4096 (embed rows)
y_ref = xs @ W.T
def gemm_err(w_mode, x_mode):
    Wq = scaled_q(W, E4M3, w_mode) if w_mode else W
    if x_mode:
        xq = np.stack([scaled_q(x.reshape(1, -1), E4M3, 'tensor').ravel() for x in xs])
    else:
        xq = xs
    return relrms(xq @ Wq.T, y_ref)
e_col = gemm_err('col', None); e_tok = gemm_err(None, 'tensor'); e_both = gemm_err('col', 'tensor')
R['149'] = {'err_weight_col_only': e_col, 'err_activation_token_only': e_tok,
            'err_combined': e_both, 'sum': e_col + e_tok, 'max': max(e_col, e_tok),
            'relation': 'less-than-sum' if e_both < e_col + e_tok else 'sum-or-more'}
def perturbed_scale_err(T, pct, axis='tensor'):
    dq = scaled_q(T, E4M3, axis)
    s = np.abs(T).max() / E4M3.max_finite
    dq_p = E4M3.q(T.astype(np.float64) / (s * (1 + pct))) * (s * (1 + pct))
    return relrms(dq_p, T), relrms(dq, T)
R['165'] = {}
for tname, T in (('GLQ_weights', GLQ),):
    ep, e0 = perturbed_scale_err(T, 0.01)
    R['165'][tname] = {'err_at_exact_scale': e0, 'err_at_plus1pct_scale': ep, 'added': ep - e0}
# activation-side sensitivity: perturb x scale in the GEMM probe
xq = np.stack([scaled_q(x.reshape(1, -1), E4M3, 'tensor').ravel() for x in xs])
s_x = np.abs(xs).max(axis=1) / E4M3.max_finite
xq_p = np.stack([ (E4M3.q(xs[i] / (s_x[i] * 1.01)) * (s_x[i] * 1.01)) for i in range(8)])
R['165']['activations_in_gemm'] = {'err_at_exact_scale': relrms(xq @ W.T, y_ref),
                                  'err_at_plus1pct_scale': relrms(xq_p @ W.T, y_ref)}
R['166'] = {}
for tname, T in (('GLQ_smooth', GLQ), ('QWG_outlier_heavy', QWG.reshape(1, -1))):
    ep, e0 = perturbed_scale_err(T, 0.10)
    R['166'][tname] = {'err_at_exact_scale': e0, 'err_at_plus10pct_scale': ep, 'added': ep - e0,
                       'amax_over_rms': float(np.abs(T).max() / np.sqrt((T.astype(np.float64) ** 2).mean()))}
prog('149/165/166 done')

# ---------- 156/157/158: scale statistic variants ----------
def stat_scale_err(T, stat):
    xf = T.astype(np.float64)
    if stat == 'amax': s0 = np.abs(xf).max() / E4M3.max_finite
    elif stat == 'meanabs':
        c = float(np.mean(np.abs(E4M3.vals)))
        s0 = np.abs(xf).mean() / c
    elif stat == 'rms':
        c = float(np.sqrt((E4M3.vals ** 2).mean()))
        s0 = np.sqrt((xf ** 2).mean()) / c
    dq = E4M3.q(xf / s0) * s0
    over = int((np.abs(xf / s0) > E4M3.top_mid).sum())
    return relrms(dq, xf), over
R['156'] = {'amax': stat_scale_err(GLG, 'amax'), 'meanabs': stat_scale_err(GLG, 'meanabs')}
R['157'] = {'amax': stat_scale_err(GLG, 'amax'), 'rms': stat_scale_err(GLG, 'rms')}
res158 = {}
for h in (0.5, 0.75, 0.9, 1.0, 1.1, 1.25):
    s0 = np.abs(GLG).max() / (E4M3.max_finite * h)
    dq = E4M3.q(GLG.astype(np.float64) / s0) * s0
    res158[h] = relrms(dq, GLG)
R['158'] = {'errors_by_headroom_factor': res158, 'best': min(res158, key=res158.get),
            'note': 'scale = amax/(max_finite*h); h<1 lands the max below the format top (headroom), h>1 pushes past it'}
prog('156-158 done')

# ---------- 159/160: binade occupancy + subnormal share ----------
def binade_stats(T):
    xf = np.abs(T.astype(np.float64))
    s = xf.max() / E4M3.max_finite
    sc = xf / s
    top = E4M3.vals[-1]
    in_top = float(((sc >= E4M3.vals[-2]) & (sc <= top)).mean())
    p99 = np.percentile(sc, 99)
    def binade_of(v):
        i = np.searchsorted(E4M3.vals, v)
        return float(E4M3.vals[min(i, len(E4M3.vals) - 1)])
    wasted = math.log2(top / binade_of(p99)) if p99 > 0 else float('inf')
    return {'share_in_top_binade': in_top, 'wasted_binades_above_p99': wasted}
R['159'] = {'GLQ': binade_stats(GLQ), 'GLG': binade_stats(GLG), 'QWG': binade_stats(QWG)}
def subnormal_share(T, mode, block=None):
    dq_scaled = None
    xf = np.asarray(T, dtype=np.float64)
    if mode == 'tensor':
        s = np.abs(xf).max() / E4M3.max_finite
        sc = xf / s
    elif mode == 'block':
        flat = xf.ravel(); n = (flat.size // block) * block
        xb = flat[:n].reshape(-1, block)
        s = np.abs(xb).max(axis=1, keepdims=True) / E4M3.max_finite
        sc = (xb / np.where(s > 0, s, 1.0)).ravel()
    elif mode == 'row':
        s = np.abs(xf).max(axis=1, keepdims=True) / E4M3.max_finite
        sc = (xf / np.where(s > 0, s, 1.0)).ravel()
    asn = np.abs(sc)
    return float(((asn > 0) & (asn < 2.0 ** -6)).mean())
R['160'] = {'per_tensor': subnormal_share(GLG, 'tensor'),
            'block128': subnormal_share(GLG, 'block', 128),
            'block32': subnormal_share(GLG, 'block', 32),
            'per_row': subnormal_share(GLG, 'row'),
            'note': 'share of scaled values in the e4m3 subnormal range (0, 2^-6)'}
prog('159-160 done')

# ---------- 161/162/163/164: scale rounding direction ----------
T = GLG
e0 = relrms(scaled_q(T, E4M3, 'block', block=32), T)
res161 = {}
for eps in (-0.05, 0.05):
    flat = T.astype(np.float64).ravel(); n = (flat.size // 32) * 32
    xb = flat[:n].reshape(-1, 32)
    s = np.abs(xb).max(axis=1, keepdims=True) / E4M3.max_finite * (1 + eps)
    dq = (E4M3.q(xb / s) * s).ravel()
    tail = flat[n:]
    if tail.size:
        st = np.abs(tail).max() / E4M3.max_finite * (1 + eps)
        dq = np.concatenate([dq, E4M3.q(tail / st) * st])
    res161[eps] = relrms(dq.reshape(T.shape), T)
R['161'] = {'err_scale_minus5pct': res161[-0.05], 'err_exact': e0, 'err_scale_plus5pct': res161[0.05],
            'safer': 'larger' if res161[0.05] < res161[-0.05] else 'smaller'}
def clip_count(T, scale_mode):
    flat = np.abs(T.astype(np.float64)).ravel(); n = (flat.size // 32) * 32
    xb = flat[:n].reshape(-1, 32)
    s = np.abs(xb).max(axis=1, keepdims=True) / E4M3.max_finite
    s = round_scale(s, scale_mode)
    return int((np.abs(xb / s) > E4M3.max_finite).sum()), relrms((E4M3.q(xb / s) * s).reshape(T.shape[0], -1)[:, :T.shape[1]] if False else (E4M3.q(xb / s) * s).ravel()[:T.size].reshape(T.shape), T)
c_near, e_near = clip_count(T, 'e4m3')
c_up, e_up = clip_count(T, 'e4m3ceil')
c_dn, e_dn = clip_count(T, 'e4m3floor')
R['162'] = {'mode': 'ceil', 'clips_nearest': c_near, 'clips_ceil': c_up, 'err_nearest': e_near, 'err_ceil': e_up}
R['163'] = {'mode': 'floor', 'clips_nearest': c_near, 'clips_floor': c_dn, 'err_nearest': e_near, 'err_floor': e_dn}
R['164'] = {'fp32_scale_err': e0,
            'bf16_applied_scale_err': relrms(scaled_q(T, E4M3, 'block', block=32, scale_mode='bf16'), T)}
prog('161-164 done')

outp = os.path.expanduser('~/fp8-2000-run-out/scale_lab1.json')
json.dump(R, open(outp, 'w'), indent=1, default=float)
prog(f'wrote {outp}')
prog('SCALE-LAB1 DONE')
