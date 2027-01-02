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
def prog(m):
    print(m, flush=True)
    try:  # per-leg checkpoint: a late crash must not lose completed legs
        _od = os.path.expanduser('~/fp8-2000-run-out')
        os.makedirs(_od, exist_ok=True)
        with open(f'{_od}/scale_lab4a.json', 'w') as _f:
            json.dump(R, _f, indent=1, default=float)
    except Exception:
        pass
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


# ================= session 4 SCALE lab4a (weights/exact) =================
import torch  # noqa: E402  (only for #171 round-trip lane)
MF = E4M3.max_finite
def q_cl(x, s):
    """Quantise x with scale s (scalar or broadcastable), clamped dequant."""
    xf = np.asarray(x, dtype=np.float64)
    d = E4M3.q(xf / s) * s
    return np.clip(d, -MF * np.asarray(s, dtype=np.float64), MF * np.asarray(s, dtype=np.float64))
def amax_s(x):
    a = float(np.abs(np.asarray(x, dtype=np.float64)).max())
    return a / MF if a > 0 else 1.0
def err_of(x, dq):
    return relrms(dq, x)
def block_flat_err(x, B, fmt=E4M3):
    xf = np.asarray(x, dtype=np.float64).ravel()
    n = (xf.size // B) * B
    xb = xf[:n].reshape(-1, B)
    amax = np.abs(xb).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / fmt.max_finite, 1.0)
    d = fmt.q(xb / s) * s
    d = np.clip(d, -fmt.max_finite * s, fmt.max_finite * s)
    return relrms(d, xb), float((np.abs(xb) > s * fmt.max_finite).mean())
def tensor_err(x, fmt=E4M3):
    s = amax_s(x) if fmt is E4M3 else (float(np.abs(x).max()) / fmt.max_finite if np.abs(x).max() > 0 else 1.0)
    d = fmt.q(np.asarray(x, dtype=np.float64) / s) * s
    d = np.clip(d, -fmt.max_finite * s, fmt.max_finite * s)
    return relrms(d, x)

# ---------- #227: scale-storage break-even (arithmetic) ----------
R['227'] = {nm: {'scale_bytes_per_elem': {str(B): round(b / B, 4) for B in (1, 2, 4, 8, 16, 32)},
                 'breakeven_block': b}  # scale bytes == data bytes (1 B/elem) at B == b
            for nm, b in (('fp32', 4), ('bf16', 2), ('e8m0', 1))}
prog('#227 done')

# ---------- #189: constant tensors ----------
out189 = {}
for c in (1.0, 0.037, 3.1e-3, 1e-6):
    x = np.full(100000, c, dtype=np.float64)
    out189[str(c)] = {'tensor_err': tensor_err(x), 'block32_err': block_flat_err(x, 32)[0]}
x0 = np.zeros(100000)
out189['zero'] = {'tensor_err': tensor_err(x0)}
R['189'] = out189
prog('#189 done')

# ---------- #170: quantise/dequantise scale mismatch (GLG block-32) ----------
xf = GLG.astype(np.float64).ravel()
n32 = (xf.size // 32) * 32
xb = xf[:n32].reshape(-1, 32)
amax_b = np.abs(xb).max(axis=1, keepdims=True)
s_b = np.where(amax_b > 0, amax_b / MF, 1.0)
base_dq = q_cl(xb, s_b)
base_err = relrms(base_dq, xb)
mm = {'matched_err': base_err}
for dn, delta in (('0.1%', 1e-3), ('1%', 1e-2), ('5%', 5e-2)):
    dq = E4M3.q(xb / s_b) * (s_b * (1 + delta))
    dq = np.clip(dq, -MF * s_b * (1 + delta), MF * s_b * (1 + delta))
    mm[dn] = {'err': relrms(dq, xb), 'added': relrms(dq, xb) - base_err}
s_bf = round_scale(s_b.ravel(), 'bf16').reshape(s_b.shape)
dq = np.clip(E4M3.q(xb / s_b) * s_bf, -MF * s_bf, MF * s_bf)
mm['bf16_stored_dequant'] = {'err': relrms(dq, xb), 'added': relrms(dq, xb) - base_err}
s_e5 = E5M2.q(s_b)
dq = np.clip(E4M3.q(xb / s_b) * s_e5, -MF * s_e5, MF * s_e5)
mm['e5m2_stored_dequant'] = {'err': relrms(dq, xb), 'added': relrms(dq, xb) - base_err}
R['170'] = mm
prog('#170 done')

# ---------- #171: checkpoint save/load round trips of a scale set ----------
scales = s_b.ravel().astype(np.float32).copy()
rt = {}
tmpd = os.path.expanduser('~/fp8-2000-run-out/rt171')
os.makedirs(tmpd, exist_ok=True)
np.save(f'{tmpd}/s.npy', scales); back = np.load(f'{tmpd}/s.npy')
rt['npy'] = {'dtype': str(back.dtype), 'max_abs_change': float(np.abs(back.astype(np.float64) - scales).max())}
torch.save(torch.from_numpy(scales), f'{tmpd}/s.pt'); back = torch.load(f'{tmpd}/s.pt').numpy()
rt['torch_pt'] = {'dtype': str(back.dtype), 'max_abs_change': float(np.abs(back.astype(np.float64) - scales).max())}
# manual safetensors: header json + raw payload
hdr = {'scales': {'dtype': 'F32', 'shape': list(scales.shape), 'data_offsets': [0, int(scales.nbytes)]}}
hj = json.dumps(hdr).encode()
with open(f'{tmpd}/s.safetensors', 'wb') as f:
    f.write(struct.pack('<Q', len(hj))); f.write(hj); f.write(scales.tobytes())
with open(f'{tmpd}/s.safetensors', 'rb') as f:
    ln = struct.unpack('<Q', f.read(8))[0]; hj2 = json.loads(f.read(ln)); off = hj2['scales']['data_offsets']
    f.seek(8 + ln + off[0]); back = np.frombuffer(f.read(off[1] - off[0]), dtype=np.float32)
rt['safetensors'] = {'dtype': str(back.dtype), 'max_abs_change': float(np.abs(back.astype(np.float64) - scales).max())}
with open(f'{tmpd}/s.json', 'w') as f: json.dump(scales.tolist(), f)
back = np.array(json.load(open(f'{tmpd}/s.json')), dtype=np.float64).astype(np.float32)
rt['json_repr'] = {'dtype': 'float32(after cast)', 'max_abs_change': float(np.abs(back.astype(np.float64) - scales).max())}
for nm, dt in (('bf16', np.float32), ):
    pass
u = scales.astype(np.float32).view(np.uint32)
bf = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)
rt['stored_bf16'] = {'dtype': 'bf16 grid in f32', 'max_abs_change': float(np.abs(bf.astype(np.float64) - scales).max()),
                     'max_rel_change': float((np.abs(bf.astype(np.float64) - scales) / scales).max())}
f16 = scales.astype(np.float16).astype(np.float32)
rt['stored_fp16'] = {'dtype': 'fp16', 'max_abs_change': float(np.abs(f16.astype(np.float64) - scales).max()),
                     'max_rel_change': float((np.abs(f16.astype(np.float64) - scales) / scales).max())}
R['171'] = rt
prog('#171 done')

# ---------- #179/#180: embedding vs projection vs head granularity ----------
def gran_row(x):
    return {'tensor': tensor_err(x), 'row': relrms(scaled_q(x, E4M3, 'row'), x),
            'col': relrms(scaled_q(x, E4M3, 'col'), x),
            'block32': block_flat_err(x, 32)[0], 'block128': block_flat_err(x, 128)[0]}
R['179'] = {'embedding': gran_row(EMB), 'q_proj': gran_row(GLQ)}
prog('#179 done')
try:
    n_h, HEAD, shp_h = load_glimmer_tensor('lm_head.weight')
    head_src = 'lm_head.weight'
except Exception as e:
    n_h, HEAD, shp_h = load_glimmer_tensor('embed_tokens.weight')
    head_src = 'embed_tokens.weight (tied head)'
HEAD = HEAD[:1024]
R['180'] = {'source': head_src, 'shape': list(HEAD.shape), **gran_row(HEAD)}
prog('#180 done')

# ---------- GEMM probe setup for #168/#169/#182/#183/#184/#185/#187 ----------
W = GLQ[:256, :].astype(np.float64)          # weights [N=256, K]
A = EMB[:512, :].astype(np.float64).T        # activations [K, M=512] (columns = tokens)
assert W.shape[1] == A.shape[0], (W.shape, A.shape)
Y = W @ A
def qk_operand(X, mode, kb=32):
    """Quantise an operand [., K] with scales along the K (last) axis.
    mode: tensor | row (per row over K) | kblock (per row x K-block)."""
    Xf = np.asarray(X, dtype=np.float64)
    if mode == 'tensor':
        return q_cl(Xf, amax_s(Xf))
    if mode == 'row':
        s = np.abs(Xf).max(axis=1, keepdims=True)
        s = np.where(s > 0, s / MF, 1.0)
        return q_cl(Xf, s)
    if mode == 'kblock':
        N, K = Xf.shape
        Xb = Xf.reshape(N, K // kb, kb)
        s = np.abs(Xb).max(axis=2, keepdims=True)
        s = np.where(s > 0, s / MF, 1.0)
        return q_cl(Xb, s).reshape(N, K)
    raise ValueError(mode)
def gemm_err(wmode, amode):
    Wq = qk_operand(W, wmode)
    Aq = qk_operand(A.T, amode).T   # A stored [K, M]; quantise per token-column: rows of A.T
    return relrms(Wq @ Aq, Y)
E_tt = gemm_err('tensor', 'tensor')
E_ft = gemm_err('kblock', 'tensor')   # fine weights, tensor activations
E_tf = gemm_err('tensor', 'kblock')   # tensor weights, fine activations
E_ff = gemm_err('kblock', 'kblock')
E_rt = gemm_err('row', 'tensor'); E_tr = gemm_err('tensor', 'row'); E_rr = gemm_err('row', 'row')
R['gemm_probe'] = {'E_tt': E_tt, 'E_ft': E_ft, 'E_tf': E_tf, 'E_ff': E_ff,
                   'E_rowW': E_rt, 'E_rowA': E_tr, 'E_row_both': E_rr}
R['182'] = {'benefit_fine_weights': E_tt - E_ft, 'benefit_fine_activations': E_tt - E_tf,
            'E_tt': E_tt, 'E_ft': E_ft, 'E_tf': E_tf}
R['183'] = {'benefit_fine_act_when_W_coarse': E_tt - E_tf,
            'benefit_fine_act_when_W_fine': E_ft - E_ff,
            'disappeared_share': 1 - (E_tt - E_tf) / (E_ft - E_ff) if E_ft > E_ff else None}
R['184'] = {'benefit_fine_W_when_A_coarse': E_tt - E_ft,
            'benefit_fine_W_when_A_fine': E_tf - E_ff,
            'disappeared_share': 1 - (E_tt - E_ft) / (E_tf - E_ff) if E_tf > E_ff else None}
R['187'] = {'W_kblock_err': E_ft, 'W_rowscale_err': E_rt, 'A_kblock_err': E_tf, 'A_rowscale_err': E_tr,
            'note': 'reduction-axis blocking vs output-axis (per-row) scales, other operand per-tensor'}
prog('#182/#183/#184/#187 done')

# #185: equal scale budget: W has 256 rows x K cols; A has M=512 tokens x K.
K = W.shape[1]
def budget_err(w_frac):
    """Total budget = scales for block-32 on W alone. Split by fraction."""
    total_scales = 256 * (K // 32)
    nw = int(total_scales * w_frac); na = total_scales - nw
    DIVS = [d for d in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048) if K % d == 0]
    def snap(B):
        return min(DIVS, key=lambda d: abs(d - B))
    bw = snap(max(1, int(round(256 * K / max(nw, 1)))))
    ba = snap(max(1, int(round(512 * K / max(na, 1)))))
    def qo(X, B, rows):
        Xf = np.asarray(X, dtype=np.float64)
        if B >= Xf.shape[1]:
            return qk_operand(Xf, 'row')
        Xb = Xf.reshape(rows, Xf.shape[1] // B, B)
        s = np.abs(Xb).max(axis=2, keepdims=True); s = np.where(s > 0, s / MF, 1.0)
        return q_cl(Xb, s).reshape(Xf.shape)
    Wq = qo(W, bw, 256) if nw > 0 else qk_operand(W, 'tensor')
    Aq = qo(A.T, ba, 512).T if na > 0 else qk_operand(A.T, 'tensor').T
    return relrms(Wq @ Aq, Y)
R['185'] = {f'w{int(f*100)}': budget_err(f) for f in (0.0, 0.25, 0.5, 0.75, 1.0)}
prog('#185 done')

# ---------- #168/#169: accumulation over scaled blocks ----------
KB = 128
nb = K // KB
Wb = W.reshape(256, nb, KB); Ab = A.reshape(nb, KB, 512)
# partials: quantise each block's operands per-row, fp64 partial dots
partials = np.zeros((nb, 256, 512))
for b in range(nb):
    Wq = qk_operand(Wb[:, b, :], 'row')
    Aq = qk_operand(Ab[b].T, 'row').T
    partials[b] = Wq @ Aq
Y64 = partials.sum(axis=0)
def acc_err(mode, interval=4):
    if mode == 'fp64':
        return relrms(Y64, Y)
    acc = np.zeros((256, 512), dtype=np.float32)
    if mode == 'seq32':
        for b in range(nb):
            acc = (acc + partials[b].astype(np.float32)).astype(np.float32)
        return relrms(acc.astype(np.float64), Y)
    if mode == 'promote':
        buf = np.zeros((256, 512), dtype=np.float64)
        for b in range(nb):
            buf += partials[b]
            if (b + 1) % interval == 0:
                acc = buf.astype(np.float32); buf = acc.astype(np.float64)
        return relrms(buf, Y)
    raise ValueError(mode)
R['168'] = {'n_blocks': nb, 'seq32': acc_err('seq32'), 'fp64': acc_err('fp64'),
            'promote4': acc_err('promote', 4), 'promote16': acc_err('promote', 16),
            'promote1': acc_err('promote', 1)}
# #169: smallest partial that still moves an fp32 accumulator (ulp probe on the
# sequentially-accumulated fp32 result)
acc32 = np.zeros((256, 512), dtype=np.float32)
for b in range(nb):
    acc32 = (acc32 + partials[b].astype(np.float32)).astype(np.float32)
fin = acc32.astype(np.float64)
ulp = np.spacing(np.abs(fin).astype(np.float32)).astype(np.float64)
pmed = np.median(np.abs(partials))
R['169'] = {'acc_rms': float(np.sqrt((fin ** 2).mean())), 'median_partial_abs': float(pmed),
            'median_ulp_of_acc': float(np.median(ulp)),
            'smallest_moving_partial_ratio': float(np.median(ulp) / 2 / pmed)}
prog('#168/#169 done')

# ---------- #181/#239: token-major full save (Glimmer ffn_norm-24, 256x6656) ----------
OUTD = os.path.expanduser('~/fp8-2000-run-out')
ffn_path = f'{OUTD}/act_glimmer_base_full_ffn_norm-24.f32'
X = np.frombuffer(open(ffn_path, 'rb').read(), dtype=np.float32).astype(np.float64).reshape(256, 6656)
R['181'] = {'per_token_rows_err': relrms(scaled_q(X, E4M3, 'row'), X),
            'per_row_on_transposed_err': relrms(scaled_q(X.T, E4M3, 'row').T, X),
            'per_tensor_err': tensor_err(X)}
prog('#181 done')
tok_amax = np.abs(X).max(axis=1)
med_tok = int(np.argsort(tok_amax)[len(tok_amax) // 2])
s_med = tok_amax[med_tok] / MF
def tok_err(i, s):
    return relrms(q_cl(X[i], s), X[i])
R['239'] = {'median_token': med_tok, 'amax_min': float(tok_amax.min()), 'amax_med': float(tok_amax[med_tok]),
            'amax_max': float(tok_amax.max()),
            'err_smallest_token_median_scale': tok_err(int(np.argmin(tok_amax)), s_med),
            'err_median_token_median_scale': tok_err(med_tok, s_med),
            'err_largest_token_median_scale': tok_err(int(np.argmax(tok_amax)), s_med),
            'err_smallest_token_own_scale': tok_err(int(np.argmin(tok_amax)), amax_s(X[int(np.argmin(tok_amax))])),
            'err_largest_token_own_scale': tok_err(int(np.argmax(tok_amax)), amax_s(X[int(np.argmax(tok_amax))]))}
prog('#239 done')

# ---------- #190: subnormal-magnitude blocks ----------
g = GLG.astype(np.float64).ravel()
s_t = amax_s(g)
sub = np.abs(g) < s_t * (2.0 ** -6)
sub_vals = g[sub]
own_s = amax_s(sub_vals)
d_t = q_cl(sub_vals, s_t)
d_b = q_cl(sub_vals, own_s)
R['190'] = {'subnormal_share_of_tensor': float(sub.mean()), 'n_sub': int(sub.sum()),
            'err_under_tensor_scale': relrms(d_t, sub_vals),
            'err_under_own_scale': relrms(d_b, sub_vals),
            'share_normal_after_own_scale': float((np.abs(d_b) >= (2.0 ** -6) * own_s).mean())}
prog('#190 done')

# ---------- #191: scale smoothing across neighbouring blocks ----------
def smooth_err(x, B=32):
    xf = np.asarray(x, dtype=np.float64).ravel()
    n = (xf.size // B) * B
    xb = xf[:n].reshape(-1, B)
    amax = np.abs(xb).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / MF, 1.0)
    d0 = np.clip(E4M3.q(xb / s) * s, -MF * s, MF * s)
    e0 = relrms(d0, xb)
    sg = s.ravel().copy()
    sm = sg.copy()
    if len(sg) >= 3:
        sm[1:-1] = np.sqrt(sg[:-2] * sg[2:])
    sm2 = sm.reshape(-1, 1)
    d1 = np.clip(E4M3.q(xb / sm2) * sm2, -MF * sm2, MF * sm2)
    return e0, relrms(d1, xb)
e0, e1 = smooth_err(GLG); f0, f1 = smooth_err(QWG)
R['191'] = {'GLG': {'independent': e0, 'smoothed': e1, 'diff': e1 - e0},
            'QWG': {'independent': f0, 'smoothed': f1, 'diff': f1 - f0}}
prog('#191 done')

# ---------- #192: clip values vs clip scale ----------
for pct in (99.9, 99.0):
    c = np.percentile(np.abs(g), pct)
    xc = np.clip(g, -c, c)
    e_val = relrms(q_cl(xc, amax_s(xc)), g)          # data clipped, error vs original
    e_scl = relrms(q_cl(g, c / MF), g)               # scale clipped only, tail saturates
    R[f'192_p{pct}'] = {'clip_values_err': e_val, 'clip_scale_err': e_scl}
prog('#192 done')

# ---------- #199: rotary granularity ----------
hd, theta, npos = 128, 500000.0, 8192
freqs = theta ** (-np.arange(0, hd, 2) / hd)
ang = np.outer(np.arange(npos), freqs)
COS, SIN = np.cos(ang), np.sin(ang)
def coef_err(C, mode):
    if mode == 'tensor':
        return relrms(q_cl(C, amax_s(C)), C)
    if mode == 'per_freq':
        s = np.abs(C).max(axis=0, keepdims=True); s = np.where(s > 0, s / MF, 1.0)
        return relrms(q_cl(C, s), C)
    if mode == 'block64':
        Cb = C.reshape(-1, 64, C.shape[1])
        s = np.abs(Cb).max(axis=1, keepdims=True); s = np.where(s > 0, s / MF, 1.0)
        return relrms(q_cl(Cb, s).reshape(C.shape), C)
    raise ValueError(mode)
def rot_out_err(Cq, pos):
    v = EMB[:4096].astype(np.float64).ravel()[:4096].reshape(-1, hd)
    x1, x2 = v[:, 0::2], v[:, 1::2]
    c, s = COS[pos], SIN[pos]
    cq, sq = Cq[0][pos], Cq[1][pos]
    y = np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=1)
    yq = np.concatenate([x1 * cq - x2 * sq, x1 * sq + x2 * cq], axis=1)
    return relrms(yq, y)
rot = {}
for mode in ('tensor', 'per_freq', 'block64'):
    Cq = (q_cl(COS, amax_s(COS)) if mode == 'tensor' else None)
    if mode == 'per_freq':
        sC = np.where(np.abs(COS).max(axis=0, keepdims=True) > 0, np.abs(COS).max(axis=0, keepdims=True) / MF, 1.0)
        sS = np.where(np.abs(SIN).max(axis=0, keepdims=True) > 0, np.abs(SIN).max(axis=0, keepdims=True) / MF, 1.0)
        Cq = (q_cl(COS, sC), q_cl(SIN, sS))
    elif mode == 'block64':
        def bq(C):
            Cb = C.reshape(-1, 64, C.shape[1])
            s = np.abs(Cb).max(axis=1, keepdims=True); s = np.where(s > 0, s / MF, 1.0)
            return q_cl(Cb, s).reshape(C.shape)
        Cq = (bq(COS), bq(SIN))
    else:
        Cq = (q_cl(COS, amax_s(COS)), q_cl(SIN, amax_s(SIN)))
    rot[mode] = {'coef_err_cos': coef_err(COS, mode),
                 'out_err': {str(p): rot_out_err(Cq, p) for p in (0, 100, 1000, 8000)}}
R['199'] = rot
prog('#199 done')

# ---------- #200/#201: per-head / per-GQA-group scales ----------
def head_err(T, rows_per_head=128):
    Tf = np.asarray(T, dtype=np.float64)
    nh = Tf.shape[0] // rows_per_head
    Tt = Tf[:nh * rows_per_head].reshape(nh, rows_per_head, -1)
    s_all = amax_s(Tt)
    per_head, shared = [], []
    for h in range(nh):
        per_head.append(tensor_err(Tt[h]))
        shared.append(relrms(q_cl(Tt[h], s_all), Tt[h]))
    return {'n_heads': nh, 'err_per_head_scale': float(np.mean(per_head)),
            'err_shared': float(np.mean(shared)), 'worst_head_shared_err': float(np.max(shared)),
            'worst_head': int(np.argmax(shared))}
R['200'] = head_err(GLQ)
_, KP, _ = load_glimmer_tensor('self_attn.k_proj.weight', 10)
_, VP, _ = load_glimmer_tensor('self_attn.v_proj.weight', 10)
R['201'] = {'K': head_err(KP), 'V': head_err(VP)}
prog('#200/#201 done')

# ---------- #204: thin calibration for one expert (QWG chunks of 16384) ----------
exp = QWG.reshape(256, -1).astype(np.float64)
rng = np.random.default_rng(11)
thin = []
for i in range(256):
    sub = rng.choice(exp[i], size=1024, replace=False)
    s_thin = amax_s(sub)
    thin.append(relrms(q_cl(exp[i], s_thin), exp[i]) - tensor_err(exp[i]))
thin = np.array(thin)
smallest_amax_exp = int(np.argmin(np.abs(exp).max(axis=1)))
R['204'] = {'added_err_median': float(np.median(thin)), 'added_err_max': float(thin.max()),
            'worst_expert': int(np.argmax(thin)),
            'smallest_amax_expert': smallest_amax_exp, 'added_smallest_amax': float(thin[smallest_amax_exp])}
prog('#204 done')

# ---------- #210: sampled amax ----------
def sampled_amax(x, rates=(0.001, 0.01, 0.05, 0.1, 0.25), trials=200):
    xf = np.abs(np.asarray(x, dtype=np.float64).ravel())
    true = xf.max()
    out = {}
    r = np.random.default_rng(3)
    for rate in rates:
        k = max(16, int(xf.size * rate))
        ests = np.array([xf[r.choice(xf.size, size=k, replace=False)].max() for _ in range(trials)])
        rel = (true - ests) / true
        out[str(rate)] = {'median_rel_under': float(np.median(rel)), 'p95_rel_under': float(np.percentile(rel, 95))}
    return out
R['210'] = {'GLG': sampled_amax(GLG), 'QWG': sampled_amax(QWG)}
prog('#210 done')

# ---------- #214/#215/#216: tensor-parallel shards ----------
sh = np.array_split(GLQ.astype(np.float64), 4, axis=1)
s_shards = np.array([amax_s(s_) for s_ in sh])
s_glob = amax_s(GLQ)
def apply_scale(T, s):
    return relrms(q_cl(T, s), T)
R['214'] = {'shard_scales': s_shards.tolist(), 'global_scale': s_glob,
            'disagreement_ratio_max_min': float(s_shards.max() / s_shards.min())}
R['215'] = {'err_max_rule': apply_scale(GLQ, s_shards.max()),
            'err_geomean_rule': apply_scale(GLQ, float(np.exp(np.log(s_shards).mean()))),
            'err_median_rule': apply_scale(GLQ, float(np.median(s_shards))),
            'err_own_global': apply_scale(GLQ, s_glob)}
R['216'] = {'candidate_rules': ['max', 'geomean', 'median'], 'see': '215'}
prog('#214/#215/#216 done')

# ---------- #220/#221: loss-scale interaction and order ----------
qw = QWG.astype(np.float64)
o220 = {}
for L in (2.0 ** -8, 1.0, 2.0 ** 8, 2.0 ** 16):
    xd = qw * L
    dq = q_cl(xd, amax_s(xd)) / L
    dq_static = q_cl(xd, amax_s(qw)) / L   # scale computed pre-loss-scale, applied after
    o220[f'L{L:g}'] = {'dynamic_err': relrms(dq, qw),
                       'static_err': relrms(dq_static, qw),
                       'static_clip_share': float((np.abs(xd) > amax_s(qw) * MF).mean())}
R['220'] = o220
L = 2.0 ** 8
ordA = q_cl(qw, amax_s(qw)) * L                       # quantise, then loss-scale the dequant
ordB = q_cl(qw * L, amax_s(qw * L))                   # loss-scale, then quantise (own scale)
R['221'] = {'err_quantise_then_scale': relrms(ordA, qw * L), 'err_scale_then_quantise': relrms(ordB, qw * L)}
prog('#220/#221 done')

# ---------- #223: cross-format scale transfer ----------
s3 = amax_s(GLG); s2 = float(np.abs(GLG).max()) / E5M2.max_finite
d_e5_own = np.clip(E5M2.q(GLG.astype(np.float64) / s2) * s2, -E5M2.max_finite * s2, E5M2.max_finite * s2)
d_e5_fgn = np.clip(E5M2.q(GLG.astype(np.float64) / s3) * s3, -E5M2.max_finite * s3, E5M2.max_finite * s3)
d_e4_own = q_cl(GLG, s3)
d_e4_fgn = q_cl(GLG, s2)
R['223'] = {'e5m2_own_err': relrms(d_e5_own, GLG), 'e5m2_with_e4m3_scale_err': relrms(d_e5_fgn, GLG),
            'e4m3_own_err': relrms(d_e4_own, GLG), 'e4m3_with_e5m2_scale_err': relrms(d_e4_fgn, GLG)}
prog('#223 done')

# ---------- #224: cross-model scale transfer (q_proj role) ----------
QWQ, qwq_dims, _ = load_qwen4_flat('blk.11.attn_q.weight', 4199936)  # blk.10 is a linear-attn layer (attn_qkv_gate only); blk.11 is the nearest full-attn layer
QWQ = QWQ.astype(np.float64).ravel()   # flat prefix sample of the tensor
s_gl = amax_s(GLQ); s_qw = amax_s(QWQ)
R['224'] = {'glimmer_scale': s_gl, 'qwen4_scale': s_qw,
            'glimmer_err_own': tensor_err(GLQ), 'glimmer_err_qwen4_scale': relrms(q_cl(GLQ, s_qw), GLQ),
            'qwen4_err_own': tensor_err(QWQ), 'qwen4_err_glimmer_scale': relrms(q_cl(QWQ, s_gl), QWQ)}
prog('#224 done')

# ---------- #225: first/middle/last layer scales ----------
lay = {}
for L in (0, 26, 51):
    _, T, _ = load_glimmer_tensor('self_attn.q_proj.weight', L)
    lay[L] = T[:1024].astype(np.float64)
sL = {L: amax_s(T) for L, T in lay.items()}
R['225'] = {'scales': {str(L): sL[L] for L in lay},
            'err_first_own': tensor_err(lay[0]), 'err_first_middle_scale': relrms(q_cl(lay[0], sL[26]), lay[0]),
            'err_last_own': tensor_err(lay[51]), 'err_last_middle_scale': relrms(q_cl(lay[51], sL[26]), lay[51])}
prog('#225 done')

# ---------- #226: 8-bit scale storage shifts the block-size knee ----------
cur = {}
for mode in ('fp32', 'bf16', 'pow2'):
    c = {}
    for B in (16, 32, 64, 128, 256, 1024):
        c[str(B)] = relrms(scaled_q(GLG, E4M3, 'block', block=B, scale_mode=mode), GLG)
    c['tensor'] = relrms(scaled_q(GLG, E4M3, 'tensor', scale_mode=mode), GLG)
    ref = c['16']
    knee = max(B for B in (16, 32, 64, 128, 256, 1024) if c[str(B)] <= ref * 1.027)
    cur[mode] = {'curve': c, 'knee_within_2.7pct_of_block16': knee}
R['226'] = cur
prog('#226 done')

# ---------- #233: epsilon ----------
tiny = (GLG.astype(np.float64).ravel() * 1e-25)
o233 = {}
for eps in (0.0, 1e-38, 1e-30, 1e-20, 1e-12):
    s = (np.abs(tiny).max() + eps) / MF
    o233[f'eps{eps:g}'] = relrms(q_cl(tiny, s), tiny)
rel_e = {}
for frac in (0.0, 1e-6, 1e-3, 1e-2, 0.1, 1.0):
    s = (np.abs(g).max() * (1 + frac)) / MF
    rel_e[f'frac{frac:g}'] = relrms(q_cl(g, s), g)
R['233'] = {'near_zero_abs_eps': o233, 'relative_eps_on_GLG': rel_e}
prog('#233 done')

# ---------- #237: scale validation ----------
xf32 = GLG.astype(np.float64).ravel()
nB = (xf32.size // 32) * 32
xbb = xf32[:nB].reshape(-1, 32)
s_true = np.where(np.abs(xbb).max(axis=1) > 0, np.abs(xbb).max(axis=1) / MF, 1.0)
rng2 = np.random.default_rng(5)
def catch(corr, check):
    s_c = s_true.copy()
    idx = rng2.choice(len(s_c), size=len(s_c) // 100, replace=False)
    s_c[idx] = corr(s_c[idx], idx)
    if check == 'finite_positive':
        return float((~(np.isfinite(s_c[idx]) & (s_c[idx] > 0))).mean())
    if check == 'recompute_full':
        return float((np.abs(np.log2(s_c[idx] / s_true[idx])) > 2).mean())
    if check == 'combined':
        bad = ~(np.isfinite(s_c[idx]) & (s_c[idx] > 0)) | (np.abs(np.log2(np.where(s_c[idx] > 0, s_c[idx], np.nan) / s_true[idx])) > 2)
        return float(np.nanmean(bad.astype(np.float64)))
    raise ValueError(check)
corrs = {'nan': lambda v, i: np.full_like(v, np.nan), 'zero': lambda v, i: np.zeros_like(v),
         'negative': lambda v, i: -v, 'x100': lambda v, i: v * 100, 'x0.01': lambda v, i: v * 0.01,
         'swapped': lambda v, i: s_true[(i + 5000) % len(s_true)]}
R['237'] = {cn: {chk: catch(cf, chk) for chk in ('finite_positive', 'recompute_full', 'combined')}
            for cn, cf in corrs.items()}
prog('#237 done')

# ---------- #240: sign-split scales ----------
def sign_split_err(x):
    xf = np.asarray(x, dtype=np.float64)
    pos, neg = xf[xf > 0], xf[xf < 0]
    sp = amax_s(pos) if pos.size else 1.0
    sn = amax_s(neg) if neg.size else 1.0
    d = np.where(xf > 0, q_cl(np.where(xf > 0, xf, 0.0), sp), q_cl(np.where(xf < 0, xf, 0.0), sn))
    d = np.where(xf == 0, 0.0, d)
    return relrms(d, xf)
R['240'] = {'GLG': {'symmetric': tensor_err(GLG), 'sign_split': sign_split_err(GLG)},
            'EMB': {'symmetric': tensor_err(EMB), 'sign_split': sign_split_err(EMB)},
            'GLG_skew': float((np.abs(GLG.astype(np.float64)) > 0).mean())}
prog('#240 done')

with open(f'{OUTD}/scale_lab4a.json', 'w') as f:
    json.dump(R, f, indent=1, default=float)
prog(f'LAB4A DONE keys={sorted(R.keys())}')
