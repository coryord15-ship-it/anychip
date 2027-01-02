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
        _d = globals().get('R5') or R
        if _d:
            _od = os.path.expanduser('~/fp8-2000-run-out')
            os.makedirs(_od, exist_ok=True)
            with open(f'{_od}/scale_lab5b.json', 'w') as _f:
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


MF = E4M3.max_finite
def q_cl(x, s):
    xf = np.asarray(x, dtype=np.float64)
    d = E4M3.q(xf / s) * s
    return np.clip(d, -MF * np.asarray(s, dtype=np.float64), MF * np.asarray(s, dtype=np.float64))
def amax_s(x):
    a = float(np.abs(np.asarray(x, dtype=np.float64)).max())
    return a / MF if a > 0 else 1.0

# ================= session 4 SCALE lab5 (sequence simulations) =================
# Machinery: successive 8192-value chunks of the A1 activation pools (same
# convention as session 3's L3). All simulations labelled as such in verdicts.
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
EXCL = ('kq', 'soft', 'cache', 'mask', 'router', 'logits', 'gate', 'prob')
def gen_pool(entries, cap=4_000_000, seed=7):
    parts = [a for nm, a in entries.items()
             if not any(k in nm for k in EXCL) and '|' not in nm]
    x = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    if x.size > cap:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(x.size, cap, replace=False)]
    return x.astype(np.float64)
QW = load_bin(f'{OUTD}/act_qwen4.bin')
GLB = load_bin(f'{OUTD}/act_glimmer_base.bin')
pool_q = gen_pool(QW); pool_g = gen_pool(GLB)
prog(f'pools: qwen {pool_q.size}, glimmer {pool_g.size}')
CH = 8192
def chunks(x, n=200):
    return [x[i * CH:(i + 1) * CH] for i in range(n) if (i + 1) * CH <= x.size]
CQ = chunks(pool_q); CG = chunks(pool_g)
def cerr(x, s):
    return relrms(q_cl(x, s), x)
def dyn_err(x):
    return cerr(x, amax_s(x))
R5 = {}
hist_max = lambda hist: max(hist) if hist else 0.0

# ---------- #172: delayed scaling, empty / zero-seeded history ----------
x0 = CQ[0]
R5['172'] = {'first_step_err_zero_seeded_guard': cerr(x0, 1.0),
             'first_step_err_dynamic': dyn_err(x0),
             'note': 'zero-seeded amax history -> scale guard substitutes 1.0, i.e. unscaled quantisation'}
prog('#172 done')

# ---------- #173: distribution shift recovery (delayed W16) ----------
seq = CQ[:100] + CG[:100]
W = 16
errs, dyns = [], []
for t, x in enumerate(seq):
    hist = [np.abs(c).max() for c in seq[max(0, t - W):t]]
    s = (max(hist) / MF) if hist else 1.0
    errs.append(cerr(x, s)); dyns.append(dyn_err(x))
errs = np.array(errs); dyns = np.array(dyns)
base = dyns[100:].mean()
rec = None
for t in range(100, 200):
    if errs[t] <= 1.05 * dyns[t]:
        rec = t - 100; break
R5['173'] = {'err_at_shift': float(errs[100]), 'dyn_at_shift': float(dyns[100]),
             'steps_to_recover_within_5pct': rec,
             'mean_err_after_shift': float(errs[100:].mean()), 'mean_dyn_after': float(dyns[100:].mean())}
prog('#173 done')

# ---------- #174/#175: NaN / Inf in the amax history ----------
def poison_run(kind, W=16, n=200):
    seq = CQ[:n]
    amaxes = np.array([np.abs(c).max() for c in seq])
    bad = 50
    amaxes[bad] = np.nan if kind == 'nan' else np.inf
    out_max, out_mean = [], []
    for t in range(n):
        h = amaxes[max(0, t - W):t]
        smax = np.max(h) if h.size else 0.0
        smean = np.mean(h) if h.size else 0.0
        out_max.append(cerr(seq[t], smax / MF) if np.isfinite(smax) and smax > 0 else (1.0 if smax == np.inf else float('nan')))
        out_mean.append(cerr(seq[t], smean / MF) if np.isfinite(smean) and smean > 0 else (1.0 if smean == np.inf else float('nan')))
    def persist(out):
        # steps after the poisoned chunk enters history during which error is corrupted (>2x dynamic or nan)
        cnt = 0
        for t in range(bad + 1, n):
            e, d = out[t], dyn_err(seq[t])
            if not np.isfinite(e) or e > 2 * d:
                cnt += 1
            else:
                break
        return cnt
    return {'max_history_persistence_steps': persist(out_max), 'mean_history_persistence_steps': persist(out_mean),
            'window': W}
R5['174'] = poison_run('nan')
R5['175'] = poison_run('inf')
prog('#174/#175 done')

# ---------- #176: activation-scale update cadence ----------
dyn_mean = np.mean([dyn_err(c) for c in CQ])
cad = {}
for C in (1, 2, 4, 8, 16, 32, 64):
    es = []
    s = None
    for t, x in enumerate(CQ):
        if t % C == 0:
            s = amax_s(x)
        es.append(cerr(x, s))
    cad[str(C)] = {'mean': float(np.mean(es)), 'worst': float(np.max(es))}
R5['176'] = {'dynamic_mean': float(dyn_mean), 'by_cadence': cad}
prog('#176 done')

# ---------- #177: weight-scale cadence under drift ----------
def drift_run(std_pct, cadence, steps=200, seed=9):
    rng = np.random.default_rng(seed)
    base = GLG.astype(np.float64)
    cur = base.copy()
    s = amax_s(cur)
    es = []
    for t in range(steps):
        if t % cadence == 0:
            s = amax_s(cur)
        es.append(cerr(cur, s))
        if t % 25 == 0:
            print(f'#177 std{std_pct} cad{cadence} step {t}', flush=True)
        cur = cur * np.exp(rng.normal(0, std_pct, size=cur.shape))
    fresh = np.mean([cerr(base, amax_s(base))])
    return float(np.mean(es)), float(np.max(es)), float(fresh)
o177 = {}
for std_pct in (0.001, 0.01):
    for C in (1, 4, 16, 64, 200):
        m, w, f = drift_run(std_pct, C)
        o177[f'std{std_pct}_cad{C}'] = {'mean': m, 'worst': w, 'fresh_mean': f}
R5['177'] = o177
prog('#177 done')

# ---------- #178: frozen KV scales while activations update ----------
try:
    E2 = load_bin(f'{OUTD}/act2_qwen4.bin')
    win = {}
    for key, arr in E2.items():
        if '|W' not in key:
            continue
        base, tag = key.rsplit('|', 1)
        g = 'cache_k' if base.startswith('cache_k') else ('cache_v' if base.startswith('cache_v') else None)
        if g:
            win.setdefault(g, {}).setdefault(int(tag[1:]), []).append(arr)
    o178 = {}
    for g, wd in win.items():
        x0 = np.concatenate(wd[0]); s0 = amax_s(x0)
        rows = []
        for w in range(8):
            xw = np.concatenate(wd[w])
            rows.append({'w': w, 'err_frozen': cerr(xw, s0), 'err_fresh': dyn_err(xw)})
        o178[g] = rows
    R5['178'] = o178
    prog('#178 done')
except Exception as e:
    R5['178'] = {'error': str(e)}
    prog(f'#178 FAILED {e}')

# ---------- #212: running maximum that never decreases ----------
run_max = 0.0
ratios = []
for t, x in enumerate(CQ):
    a = np.abs(x).max()
    run_max = max(run_max, a)
    ratios.append(cerr(x, run_max / MF) / dyn_err(x))
ratios = np.array(ratios)
dbl = int(np.argmax(ratios >= 2.0)) if (ratios >= 2.0).any() else None
R5['212'] = {'first_step_err_ratio_ge_2': dbl, 'final_ratio': float(ratios[-1]),
             'median_ratio': float(np.median(ratios))}
prog('#212 done')

# ---------- #213: running average of amax with spikes ----------
amaxes = np.array([np.abs(c).max() for c in CQ])
med_a = np.median(amaxes)
spike_idx = [t for t in range(len(CQ)) if amaxes[t] > 3 * med_a]
run_avg_err, dyn_spike = [], []
for t, x in enumerate(CQ):
    s = amaxes[:t + 1].mean() / MF
    if t in spike_idx:
        run_avg_err.append(cerr(x, s)); dyn_spike.append(dyn_err(x))
R5['213'] = {'n_spike_chunks': len(spike_idx),
             'mean_err_on_spikes_running_avg': float(np.mean(run_avg_err)) if run_avg_err else None,
             'mean_err_on_spikes_dynamic': float(np.mean(dyn_spike)) if dyn_spike else None}
prog('#213 done')

with open(f'{OUTD}/scale_lab5b.json', 'w') as f:
    json.dump(R5, f, indent=1, default=float)
prog(f'LAB5B DONE keys={sorted(R5.keys())}')
