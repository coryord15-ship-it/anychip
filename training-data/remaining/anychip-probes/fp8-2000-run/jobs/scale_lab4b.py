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
        _d = globals().get('R4') or R
        if _d:
            _od = os.path.expanduser('~/fp8-2000-run-out')
            os.makedirs(_od, exist_ok=True)
            with open(f'{_od}/scale_lab4b.json', 'w') as _f:
                json.dump(_d, _f, indent=1, default=float)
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


import re
MF = E4M3.max_finite
def q_cl(x, s):
    xf = np.asarray(x, dtype=np.float64)
    d = E4M3.q(xf / s) * s
    return np.clip(d, -MF * np.asarray(s, dtype=np.float64), MF * np.asarray(s, dtype=np.float64))
def amax_s(x):
    a = float(np.abs(np.asarray(x, dtype=np.float64)).max())
    return a / MF if a > 0 else 1.0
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
    a = float(np.abs(np.asarray(x, dtype=np.float64)).max())
    s = a / fmt.max_finite if a > 0 else 1.0
    d = fmt.q(np.asarray(x, dtype=np.float64) / s) * s
    d = np.clip(d, -fmt.max_finite * s, fmt.max_finite * s)
    return relrms(d, x)

# ================= session 4 SCALE lab4b (activation-side) =================
import struct
OUTD = os.path.expanduser('~/fp8-2000-run-out')
def load_bin(path):
    entries = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<I', f.read(4))[0]
        for _ in range(n):
            nl = struct.unpack('<H', f.read(2))[0]
            name = f.read(nl).decode()
            struct.unpack('<Q Q', f.read(16))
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
QW = load_bin(f'{OUTD}/act_qwen4.bin')
GLB = load_bin(f'{OUTD}/act_glimmer_base.bin')
prog(f'entries qwen {len(QW)} glimmer {len(GLB)}')
print('NAMES moe/router/kq:', [k for k in QW if any(t in k for t in ('moe', 'router', 'kq', 'soft', 'swiglu'))][:20], flush=True)
EXCL = ('kq', 'soft', 'cache', 'mask', 'router', 'logits', 'gate', 'prob')
def gen_pool(entries, cap=4_000_000, seed=7, excl=EXCL):
    parts = [a for nm, a in entries.items() if not any(k in nm for k in excl)]
    x = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    if x.size > cap:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(x.size, cap, replace=False)]
    return x.astype(np.float64)
pool_q = gen_pool(QW)
R4 = {}

# ---------- #188: sparse (top-10% masked) activation pool ----------
rows = pool_q[: (pool_q.size // 4096) * 4096].reshape(-1, 4096)
thr = np.percentile(np.abs(rows), 90, axis=1, keepdims=True)
mask = np.abs(rows) >= thr
nz = rows[mask]
R4['188'] = {'nonzero_share': float(mask.mean()),
             'err_tensor_nonzeros': relrms(q_cl(nz, amax_s(rows)), nz),
             'err_block32_nonzeros': block_flat_err(rows, 32)[0] if False else None}
# block-32 error restricted to nonzeros: recompute directly
xf = rows.ravel()
n32 = (xf.size // 32) * 32
xb = xf[:n32].reshape(-1, 32)
am = np.abs(xb).max(axis=1, keepdims=True)
sb = np.where(am > 0, am / MF, 1.0)
db = np.clip(E4M3.q(xb / sb) * sb, -MF * sb, MF * sb)
mb = mask.ravel()[:n32].reshape(-1, 32)
R4['188']['err_block32_nonzeros'] = float(np.sqrt(((db - xb)[mb] ** 2).sum() / (xb[mb] ** 2).sum()))
prog('#188 done')

# ---------- #193: gated-unit scale (post-activation range) ----------
post_names = [k for k in QW if 'swiglu' in k or 'ffn_gate_par' in k]
# gen_pool's EXCL filter drops every 'gate'-named tensor, so a gate-only pool
# comes back empty and amax_s() dies on a zero-size reduction - fall back to
# the simulation branch whenever the capture pool is empty (session-5 fix).
post = gen_pool({k: QW[k] for k in post_names}, cap=1_000_000, excl=()) if post_names else np.zeros(0)
if post_names and post.size:
    gate_names = [k for k in QW if k.startswith('ffn_gate-')]
    pre = gen_pool({k: QW[k] for k in gate_names}, cap=1_000_000, excl=()) if gate_names else pool_q
    if not pre.size:
        pre = pool_q
    src = 'capture'
else:
    rng = np.random.default_rng(8)
    g_ = pool_q[:1_000_000]; u_ = pool_q[1_000_000:2_000_000]
    silu = g_ / (1 + np.exp(-g_))
    post = silu * u_
    pre = g_
    src = 'simulation (silu(g)*u over pool slices)'
e_own = relrms(q_cl(post, amax_s(post)), post)
e_pre = relrms(q_cl(post, amax_s(pre)), post)
R4['193'] = {'source': src, 'err_own_scale': e_own, 'err_pre_activation_scale': e_pre,
             'change': e_pre - e_own}
prog('#193 done')

# ---------- #194: residual addition rescaling ----------
rng = np.random.default_rng(12)
def pick_pool(entries, base):
    arrs = [a for nm, a in entries.items() if parse_name(nm)[0] == base]
    return np.concatenate(arrs).astype(np.float64) if arrs else np.zeros(0)
# The Qwen4 capture has no 'attn_norm'/'ffn_norm' bases (recon16, session 5):
# its per-layer residual pre-norm outputs are base 'norm' (41 tensors).
# Split them by layer parity into the two addend pools; the substitution is
# recorded in the result and the verdict.
_norm_layers = sorted(((parse_name(nm)[1], a) for nm, a in QW.items()
                       if parse_name(nm)[0] == 'norm' and parse_name(nm)[1] is not None),
                      key=lambda t: t[0])
x1 = np.concatenate([a for l, a in _norm_layers if l % 2 == 0]).astype(np.float64)
x2 = np.concatenate([a for l, a in _norm_layers if l % 2 == 1]).astype(np.float64)
m = min(x1.size, x2.size, 1_000_000)
x1, x2 = x1[:m], x2[:m]
truth = x1 + x2
s1, s2 = amax_s(x1), amax_s(x2)
q1, q2 = q_cl(x1, s1), q_cl(x2, s2)
summ = q1 + q2
pol = {'fresh_amax_of_sum': amax_s(truth), 'branch1_scale': s1,
       'max_branch_scale': max(s1, s2), 'rms_matched': float(np.sqrt(s1 ** 2 + s2 ** 2))}
R4['194'] = {k: relrms(q_cl(summ, sv), truth) for k, sv in pol.items()}
R4['194']['source'] = 'Qwen4 capture base norm (even/odd layer split); attn_norm/ffn_norm absent from capture'
prog('#194 done')

# ---------- #195/#196: residual stream scale propagation ----------
def layer_pool(entries, base, layer):
    arrs = [a for nm, a in entries.items() if parse_name(nm) == (base, layer)]
    return np.concatenate(arrs).astype(np.float64) if arrs else None
rng = np.random.default_rng(13)
x0 = layer_pool(QW, 'norm', 0)  # capture base is 'norm', not 'ffn_norm' (recon16)
if x0 is not None and x0.size >= 8192:
    cur = rng.choice(x0, size=8192, replace=False)
    shadow = cur.copy()
    s0 = amax_s(cur)
    carried = q_cl(cur, s0)
    ef, ec = [], []
    for l in range(1, 40):
        dl = layer_pool(QW, 'norm', l)
        if dl is None or dl.size < 8192:
            continue
        delta = rng.choice(dl, size=8192, replace=False)
        shadow = shadow + delta
        fresh = q_cl(shadow, amax_s(shadow))
        carried = q_cl(carried + delta, s0)
        ef.append(relrms(fresh, shadow)); ec.append(relrms(carried, shadow))
    ef = np.array(ef); ec = np.array(ec)
    cross = int(np.argmax(ec > 2 * ef)) if (ec > 2 * ef).any() else None
    cross_base = int(np.argmax(ec > 0.0265)) if (ec > 0.0265).any() else None
    R4['195'] = {'layers': len(ef), 'err_fresh_first': float(ef[0]), 'err_fresh_last': float(ef[-1]),
                 'err_carried_first': float(ec[0]), 'err_carried_last': float(ec[-1]),
                 'growth_per_layer_carried': float((ec[-1] - ec[0]) / max(len(ec) - 1, 1))}
    R4['196'] = {'layers_until_carried_gt_2x_fresh': cross,
                 'layers_until_carried_gt_baseline_0.0265': cross_base}
else:
    R4['195'] = {'error': 'norm layer pools unavailable'}
    R4['196'] = {'error': 'norm layer pools unavailable'}
prog('#195/#196 done')

# ---------- #197/#198/#186: attention stages (toy model over captured pools) ----------
kq_post = [k for k in QW if 'soft' in k]
kq_pre = [k for k in QW if 'kq' in k and 'soft' not in k]
probs_pool = gen_pool({k: QW[k] for k in kq_post}, cap=1_000_000, excl=()) if kq_post else None
kv_pool = gen_pool({k: QW[k] for k in QW if k.startswith('cache_v')}, cap=1_000_000, excl=())
kk_pool = gen_pool({k: QW[k] for k in QW if k.startswith('cache_k')}, cap=1_000_000, excl=())
if kq_pre:
    pre_pool = gen_pool({k: QW[k] for k in kq_pre}, cap=1_000_000, excl=())
    R4['197'] = {'source': 'capture',
                 'pre_tensor_err': tensor_err(pre_pool), 'pre_block32_err': block_flat_err(pre_pool, 32)[0],
                 'post_tensor_err_e4m3': tensor_err(probs_pool),
                 'post_tensor_err_e5m2': float(relrms(np.clip(E5M2.q(probs_pool / (np.abs(probs_pool).max() / E5M2.max_finite)) * (np.abs(probs_pool).max() / E5M2.max_finite), -E5M2.max_finite * (np.abs(probs_pool).max() / E5M2.max_finite), E5M2.max_finite * (np.abs(probs_pool).max() / E5M2.max_finite)), probs_pool))}
else:
    R4['197'] = {'source': 'no pre-softmax tensor in capture',
                 'post_tensor_err_e4m3': tensor_err(probs_pool) if probs_pool is not None else None}
prog('#197 done')
# toy attention: 64 trials, seq 256, head_dim 128
rng = np.random.default_rng(14)
def toy_trials(mode):
    errs = []
    for _ in range(64):
        V = rng.choice(kv_pool, size=(256, 128))
        K = rng.choice(kk_pool, size=(256, 128))
        q = rng.choice(pool_q, size=(128,))
        p = rng.choice(probs_pool, size=256)
        p = np.abs(p); p = p / p.sum()
        out = p @ V
        if mode == 'P':
            pq = q_cl(p, amax_s(p))
            errs.append(relrms(pq @ V, out))
        elif mode == 'V':
            Vq = q_cl(V, amax_s(V))
            errs.append(relrms(p @ Vq, out))
        elif mode == 'K':
            Kq = q_cl(K, amax_s(K))
            sc = (Kq @ q) / np.sqrt(128)
            pq = np.exp(sc - sc.max()); pq = pq / pq.sum()
            errs.append(relrms(pq @ V, out))
        elif mode == 'Kb':
            Kb = K.reshape(256, 4, 32)
            sb = np.abs(Kb).max(axis=2, keepdims=True); sb = np.where(sb > 0, sb / MF, 1.0)
            Kq = np.clip(E4M3.q(Kb / sb) * sb, -MF * sb, MF * sb).reshape(256, 128)
            sc = (Kq @ q) / np.sqrt(128)
            pq = np.exp(sc - sc.max()); pq = pq / pq.sum()
            errs.append(relrms(pq @ V, out))
        elif mode == 'Vb':
            Vb = V.reshape(256, 4, 32)
            sb = np.abs(Vb).max(axis=2, keepdims=True); sb = np.where(sb > 0, sb / MF, 1.0)
            Vq = np.clip(E4M3.q(Vb / sb) * sb, -MF * sb, MF * sb).reshape(256, 128)
            errs.append(relrms(p @ Vq, out))
    return float(np.median(errs))
if probs_pool is not None and kv_pool.size and kk_pool.size:
    R4['198'] = {'err_quantise_P': toy_trials('P'), 'err_quantise_V': toy_trials('V')}
    R4['186'] = {'err_K_tensor': toy_trials('K'), 'err_K_block32': toy_trials('Kb'),
                 'err_V_tensor': toy_trials('V'), 'err_V_block32': toy_trials('Vb'),
                 'note': 'toy attention over captured pools; equal budget = block-32 on one side vs per-tensor on the other'}
prog('#198/#186 done')

# ---------- #202/#203: router on real tokens (layer 24 full save + F16 gate_inp) ----------
try:
    X24 = np.frombuffer(open(f'{OUTD}/act_qwen4_full_ffn_norm-24.f32', 'rb').read(),
                        dtype=np.float32).astype(np.float64).reshape(256, 4096)
    WG, wg_dims, _ = load_qwen4_flat('blk.24.ffn_gate_inp.weight', 1048576)
    WGr = WG.astype(np.float64).reshape(4096, 256)
    logits = X24 @ WGr
    def topk_agree(Lq, L, k=8):
        a = np.argpartition(-L, k, axis=1)[:, :k]
        b = np.argpartition(-Lq, k, axis=1)[:, :k]
        inter = np.array([len(set(a[i]) & set(b[i])) for i in range(L.shape[0])])
        return float((inter / k).mean())
    def flip_rate(Lq, L, k=8):
        a = np.array([set(np.argpartition(-L[i], k)[:k]) for i in range(L.shape[0])])
        b = np.array([set(np.argpartition(-Lq[i], k)[:k]) for i in range(Lq.shape[0])])
        return float(np.mean([1 - len(a[i] & b[i]) / k for i in range(L.shape[0])]))
    # #203: quantise the logits themselves
    lq_t = q_cl(logits, amax_s(logits))
    lb = logits.reshape(256, -1)
    lq_b = block_flat_err(logits, 32)
    R4['203'] = {'agreement_tensor_scale': topk_agree(lq_t, logits),
                 'logits_block32_err': lq_b[0], 'logits_tensor_err': tensor_err(logits)}
    # #202: quantise the router input at two granularities
    x_t = q_cl(X24, amax_s(X24))
    xb = X24.reshape(256, 128, 32)
    sb = np.abs(xb).max(axis=2, keepdims=True); sb = np.where(sb > 0, sb / MF, 1.0)
    x_b = np.clip(E4M3.q(xb / sb) * sb, -MF * sb, MF * sb).reshape(256, 4096)
    R4['202'] = {'flip_rate_input_tensor_scale': flip_rate(x_t @ WGr, logits),
                 'flip_rate_input_block32': flip_rate(x_b @ WGr, logits)}
    prog('#202/#203 done')
except Exception as e:
    R4['202'] = {'error': str(e)}; R4['203'] = {'error': str(e)}
    prog(f'#202/#203 FAILED {e}')

# ---------- #217/#218/#219: gradient-side simulations ----------
rng = np.random.default_rng(15)
n = 1_000_000
t3 = rng.standard_t(3, size=n) * (pool_q.std() / np.sqrt(3.0))
lap = rng.laplace(0, pool_q.std() / np.sqrt(2.0), size=n)
def curve(x):
    return {'tensor': tensor_err(x), 'block128': block_flat_err(x, 128)[0], 'block32': block_flat_err(x, 32)[0]}
R4['217'] = {'student_t3': curve(t3), 'laplace': curve(lap), 'activations_pool': curve(pool_q[:n])}
s_act = amax_s(pool_q)
R4['218'] = {'grad_own_scale_err': tensor_err(t3),
             'grad_with_activation_scale_err': relrms(q_cl(t3, s_act), t3),
             'activation_scale': s_act, 'grad_own_scale': amax_s(t3)}
CH = 8192
CQ = [pool_q[i * CH:(i + 1) * CH] for i in range(200)]
ls_act = np.log2([amax_s(c) for c in CQ])
gch = []
for i, c in enumerate(CQ):
    gain = np.exp(rng.normal(0, 0.5)) * (8.0 if i % 25 == 24 else 1.0)
    gch.append(c * gain)
ls_grad = np.log2([amax_s(c) for c in gch])
R4['219'] = {'activation_log2scale_std': float(ls_act.std()), 'activation_max_jump': float(np.abs(np.diff(ls_act)).max()),
             'gradproxy_log2scale_std': float(ls_grad.std()), 'gradproxy_max_jump': float(np.abs(np.diff(ls_grad)).max())}
prog('#217/#218/#219 done')

with open(f'{OUTD}/scale_lab4b.json', 'w') as f:
    json.dump(R4, f, indent=1, default=float)
prog(f'LAB4B DONE keys={sorted(R4.keys())}')
