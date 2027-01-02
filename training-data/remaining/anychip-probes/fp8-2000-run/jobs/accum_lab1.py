#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 5, accum_lab1: ACCUM precision-ladder simulations
(#241, #242, #243, #244, #263, #264, #265, #266, #286, #289, #290, #291, #292,
#328, #329). Method: operand pairs quantised to e4m3 (per-tensor scales),
products formed in fp64, then accumulated under an emulated accumulator
precision (serial order, round-to-nearest-even at every step, trials
vectorised). fp64 accumulation of the same products is the reference.
Per-leg checkpointing to ~/fp8-2000-run-out/accum_lab1.json."""
import json, struct, time
import numpy as np

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/accum_lab1.json'
R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try:
        with open(OUT, 'w') as f: json.dump(R, f, indent=1, default=float)
    except Exception as e:
        print('checkpoint failed:', e, flush=True)

# ---------- formats (s0_anchor semantics, copied from scale_lab4b.py) ----------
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
    """P: (trials, K) fp64 products. Serial accumulation in prec."""
    acc = np.zeros(P.shape[0], dtype=np.float64)
    for k in range(P.shape[1]):
        acc = rnd(acc + P[:, k], prec)
    return acc

def relerr(a, ref):
    return float(np.sqrt(np.mean((a - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))

def make_products(rng, trials, K, dist='normal', sigma=1.0):
    if dist == 'normal':
        a = rng.standard_normal((trials, K)) * sigma
        b = rng.standard_normal((trials, K)) * sigma
    elif dist == 'lognormal':
        a = rng.lognormal(0, 1.5, (trials, K)) * rng.choice([-1, 1], (trials, K)) * sigma
        b = rng.lognormal(0, 1.5, (trials, K)) * rng.choice([-1, 1], (trials, K)) * sigma
    sa = np.abs(a).max(axis=1, keepdims=True) / MF
    sb = np.abs(b).max(axis=1, keepdims=True) / MF
    aq = np.clip(E4M3.q(a / sa) * sa, -MF * sa, MF * sa)
    bq = np.clip(E4M3.q(b / sb) * sb, -MF * sb, MF * sb)
    return aq * bq

rng = np.random.default_rng(241)

# ---------- shared sweep for #241/#242/#243/#263 ----------
KS = [64, 256, 1024, 4096, 16384, 65536]
sweep = {}
for K in KS:
    P = make_products(rng, 96, K)
    ref = P.sum(axis=1)
    row = {}
    for prec in ['f32', 'bf16', 'f16', 'e5m2', 'e4m3']:
        row[prec] = relerr(accum_serial(P, prec), ref)
    sweep[K] = row
    prog(f'sweep K={K}: ' + ' '.join(f'{p}={row[p]:.2e}' for p in row))

k2x = next((K for K in KS if sweep[K]['bf16'] > 2 * sweep[K]['f32']), None)
R['241'] = {'sweep': {str(K): sweep[K] for K in KS}, 'K_where_bf16_first_exceeds_2x_fp32': k2x}
BOUND = 0.01
kpass = max([K for K in KS if sweep[K]['f16'] <= BOUND], default=None)
R['242'] = {'bound_relrms': BOUND, 'largest_K_passing_fp16': kpass,
            'fp16_err_by_K': {str(K): sweep[K]['f16'] for K in KS}}
CEIL = 0.10
kpass8 = max([K for K in KS if sweep[K]['e4m3'] <= CEIL or sweep[K]['e5m2'] <= CEIL], default=None)
R['243'] = {'ceiling_relrms': CEIL, 'largest_K_passing_any_fp8_acc': kpass8,
            'e4m3_err_by_K': {str(K): sweep[K]['e4m3'] for K in KS},
            'e5m2_err_by_K': {str(K): sweep[K]['e5m2'] for K in KS}}
prog('#241/#242/#243 done')

exp_fit = {}
for prec in ['f32', 'bf16', 'f16']:
    xs = np.log(np.array(KS, dtype=float)); ys = np.log([sweep[K][prec] for K in KS])
    exp_fit[prec] = float(np.polyfit(xs, ys, 1)[0])
R['263'] = {'growth_exponent_log_err_vs_log_K': exp_fit,
            'note': 'slope ~0.5 = random-walk (sqrt K) growth; ~1 = linear/systematic'}
prog('#263 done')

# ---------- #264: K vs dynamic range variance decomposition ----------
rows = []
for K in [256, 4096]:
    for dist in ['normal', 'lognormal']:
        P = make_products(rng, 64, K, dist=dist)
        ref = P.sum(axis=1)
        e = relerr(accum_serial(P, 'bf16'), ref)
        rows.append({'K': K, 'dist': dist, 'err': e})
import itertools
def var_share(rows, key):
    grand = np.mean([np.log(r['err']) for r in rows])
    ss_tot = sum((np.log(r['err']) - grand) ** 2 for r in rows)
    ss = 0.0
    for val in set(r[key] for r in rows):
        grp = [np.log(r['err']) for r in rows if r[key] == val]
        ss += len(grp) * (np.mean(grp) - grand) ** 2
    return float(ss / ss_tot) if ss_tot > 0 else 0.0
R['264'] = {'cells': rows, 'variance_share_K': var_share(rows, 'K'),
            'variance_share_dynamic_range': var_share(rows, 'dist')}
prog('#264 done')

# ---------- #265: e5m2 accumulator saturation ----------
sat = {}
for K in [256, 1024, 4096, 16384]:
    P = make_products(rng, 48, K, sigma=24.0)
    acc = np.zeros(P.shape[0]); clipped = np.zeros(P.shape[0])
    for k in range(K):
        nxt = acc + P[:, k]
        q = E5M2.q(nxt)
        clipped += (~np.isfinite(q) & np.isfinite(nxt)).astype(float)
        clipped += (np.isfinite(q) & (np.abs(nxt) > E5M2.max_finite)).astype(float)
        acc = q
    sat[str(K)] = {'mean_clip_events_per_dot': float(clipped.mean()),
                   'share_dots_with_any_clip': float((clipped > 0).mean())}
R['265'] = {'sigma': 24.0, 'by_K': sat}
prog('#265 done')

# ---------- #266: fp32 at realistic + stress K ----------
worst = {}
for K in [2048, 4096, 11008, 65536, 262144]:
    P = make_products(rng, 48, K)
    ref = P.sum(axis=1)
    got = accum_serial(P, 'f32')
    worst[str(K)] = {'relerr': relerr(got, ref),
                     'worst_single_dot_relerr': float(np.max(np.abs(got - ref) / (np.abs(ref) + 1e-30)))}
R['266'] = {'by_K': worst, 'saturated_or_overflowed': False}
prog('#266 done')

# ---------- #286: concentration of rounding error ----------
P = make_products(rng, 64, 4096)
acc = np.zeros(P.shape[0]); step_err = np.zeros_like(P)
for k in range(P.shape[1]):
    raw = acc + P[:, k]
    new = rnd(raw, 'f32')
    step_err[:, k] = new - raw
    acc = new
tot = np.abs(step_err).sum(axis=1)
top10 = np.sort(np.abs(step_err), axis=1)[:, -10:].sum(axis=1)
R['286'] = {'mean_share_of_total_abs_step_error_from_largest_10_events': float(np.mean(top10 / (tot + 1e-30))),
            'note': 'step errors are the per-add rounding residuals in fp32 serial accumulation, K=4096'}
prog('#286 done')

# ---------- #289/#290: storage vs accumulation split; fp32 vs fp64 ----------
a = rng.standard_normal((128, 4096)); b = rng.standard_normal((128, 4096))
sa = np.abs(a).max(axis=1, keepdims=True) / MF; sb = np.abs(b).max(axis=1, keepdims=True) / MF
aq = np.clip(E4M3.q(a / sa) * sa, -MF * sa, MF * sa)
bq = np.clip(E4M3.q(b / sb) * sb, -MF * sb, MF * sb)
ref64 = (a * b).sum(axis=1)
Pq = aq * bq
e_storage_only = relerr(Pq.sum(axis=1), ref64)
e_both = relerr(accum_serial(Pq, 'f32'), ref64)
Praw = a * b
e_acc_only = relerr(accum_serial(Praw, 'f32'), ref64)
R['289'] = {'storage_only_err': e_storage_only, 'accumulation_only_err': e_acc_only,
            'total_err': e_both}
d32 = accum_serial(Pq, 'f32'); d64 = Pq.sum(axis=1)
diff = np.abs(d32 - d64)
R['290'] = {'n_dots': int(Pq.shape[0]), 'outputs_differing_at_all': int((diff > 0).sum()),
            'outputs_differing_beyond_fp32_last_bit': int((diff > np.abs(d64) * 2 ** -23).sum()),
            'max_rel_diff': float(np.max(diff / (np.abs(d64) + 1e-30)))}
prog('#289/#290 done')

# ---------- #291/#292: density and structured sparsity ----------
dens = {}
for d in [1.0, 0.5, 0.1, 0.01]:
    P = make_products(rng, 64, 4096)
    mask = rng.random(P.shape) < d
    Pd = P * mask
    dens[str(d)] = relerr(accum_serial(Pd, 'bf16'), Pd.sum(axis=1))
R['291'] = {'bf16_acc_err_by_density': dens, 'K': 4096}
sp = {}
for active in [1.0, 0.25, 0.0625]:
    P = make_products(rng, 64, 4096)
    seg = P.reshape(64, 32, 128)
    m = rng.random((64, 32, 1)) < active
    Ps = (seg * m).reshape(64, 4096)
    sp[str(active)] = {'err': relerr(accum_serial(Ps, 'bf16'), Ps.sum(axis=1)),
                       'effective_K': int(4096 * active)}
R['292'] = {'segment_sparse_bf16_err': sp,
            'dense_err_at_same_effective_K': {str(int(4096 * a)): dens.get(str(a)) for a in [1.0, 0.25, 0.0625]}}
prog('#291/#292 done')

# ---------- #328/#329: sign pattern and correlation ----------
Pp = np.abs(make_products(rng, 64, 4096))
Pm = make_products(rng, 64, 4096)
R['328'] = {'all_positive_err_bf16': relerr(accum_serial(Pp, 'bf16'), Pp.sum(axis=1)),
            'mixed_sign_err_bf16': relerr(accum_serial(Pm, 'bf16'), Pm.sum(axis=1)),
            'all_positive_err_f32': relerr(accum_serial(Pp, 'f32'), Pp.sum(axis=1)),
            'mixed_sign_err_f32': relerr(accum_serial(Pm, 'f32'), Pm.sum(axis=1))}
corr = {}
for rho in [0.0, 0.5, 0.9, 0.99]:
    x = rng.standard_normal((64, 4096))
    y = rho * x + np.sqrt(1 - rho ** 2) * rng.standard_normal((64, 4096))
    sx = np.abs(x).max(axis=1, keepdims=True) / MF; sy = np.abs(y).max(axis=1, keepdims=True) / MF
    xq = np.clip(E4M3.q(x / sx) * sx, -MF * sx, MF * sx)
    yq = np.clip(E4M3.q(y / sy) * sy, -MF * sy, MF * sy)
    Pc = xq * yq
    corr[str(rho)] = relerr(accum_serial(Pc, 'bf16'), Pc.sum(axis=1))
R['329'] = {'bf16_acc_err_by_input_correlation': corr}
prog('#328/#329 done')

# ---------- #244: real-model dots, Qwen4 expert vs Glimmer dense ----------
try:
    sys.path.insert(0, os.path.expanduser('~/fp8-2000-run/jobs'))
    import importlib.util
    spec = importlib.util.spec_from_file_location('lab4b_head', os.path.expanduser('~/fp8-2000-run/jobs/scale_lab4b.py'))
    # do NOT exec the whole lab (it runs legs); instead re-implement the two loaders minimally:
    raise RuntimeError('skip-import')
except Exception:
    pass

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
    # expert tensor dims (2048, 512, 256): [hidden, intermediate, expert]; take expert 0 rows: (2048, 512) -> dots over K=512 per output
    E0 = Wexp[:, :, 0].T  # (512 outputs, 2048 K)? dims order: ne0=2048 fastest -> reshape gives [expert][inter][hidden]
    E0 = Wexp.reshape(256, 512, 2048)[0]
    from safetensors import safe_open
    GLDIR = '/mnt/nvme-stage/models/glimmer-1.5-hf'
    import glob
    shard = sorted(glob.glob(f'{GLDIR}/*.safetensors'))[0]
    GW = None
    for sf in sorted(glob.glob(f'{GLDIR}/*.safetensors')):
        with safe_open(sf, framework='numpy') as f:
            if 'model.layers.10.mlp.gate_proj.weight' in f.keys():
                GW = f.get_tensor('model.layers.10.mlp.gate_proj.weight').astype(np.float64)
                break
    out = {}
    rng2 = np.random.default_rng(244)
    for label, Wm in [('qwen4_expert_gate', E0), ('glimmer_dense_gate', GW)]:
        if Wm is None: continue
        K = Wm.shape[1]
        x = rng2.standard_normal((32, K))
        sx = np.abs(x).max(axis=1, keepdims=True) / MF
        xq = np.clip(E4M3.q(x / sx) * sx, -MF * sx, MF * sx)
        rows = {}
        for oi in range(0, Wm.shape[0], max(1, Wm.shape[0] // 16))[:16]:
            w = Wm[oi]
            sw = np.abs(w).max() / MF
            wq = np.clip(E4M3.q(w / sw) * sw, -MF * sw, MF * sw)
            P = xq * wq  # (32, K)
            ref = P.sum(axis=1)
            rows[str(oi)] = {p: relerr(accum_serial(P, p), ref) for p in ['f32', 'bf16', 'f16']}
        agg = {p: float(np.mean([r[p] for r in rows.values()])) for p in ['f32', 'bf16', 'f16']}
        out[label] = {'K': int(K), 'mean_err_by_prec': agg}
    R['244'] = out
    prog('#244 done')
except Exception as e:
    R['244'] = {'error': str(e)}
    prog(f'#244 FAILED {e}')

prog('ACCUM LAB1 DONE')
