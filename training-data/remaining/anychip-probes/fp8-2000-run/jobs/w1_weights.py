#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign W1: streaming weight-tensor statistics for Glimmer (HF safetensors)
and Qwen4 (F16 GGUF) on the RX 9070 XT. All quantisation via an exact torch
searchsorted implementation of fp8ref semantics, verified in-job against
fp8ref-derived test vectors before the big pass."""
import os, sys, json, struct, time, math, zlib, base64
os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
os.environ.setdefault('TENSILE_AUTO_GSU_ALGO', '1')
import numpy as np
import torch

TESTVEC_BLOB = "TRAINING_PAYLOAD payloads/1a8d758805be11e8.b64.txt"
OUTDIR = os.path.expanduser('~/fp8-2000-run-out')
os.makedirs(OUTDIR, exist_ok=True)
DEV = 'cuda'
assert '9070' in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)
print('device:', torch.cuda.get_device_name(0), flush=True)
t0 = time.time()
def hb(msg):
    print(f'[{time.time()-t0:8.1f}s] {msg}', flush=True)

# ---------- exact FP8 tables (float64) ----------
def build_table(ebits, mbits, bias, specials):
    emax_field = (1 << ebits) - 1
    vals = []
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
        vals.append(v)
    return np.array(vals, dtype=np.float64)

class Q:
    def __init__(self, name, ebits, mbits, bias, specials, extra_bottom=False):
        self.name, self.mbits, self.specials = name, mbits, specials
        v = build_table(ebits, mbits, bias, specials)
        if extra_bottom:  # #109: one extra finite code at the bottom (half the min subnormal)
            v = np.concatenate([[v[1] / 2.0], v])
        self.vals_np = v
        self.vals = torch.tensor(v, dtype=torch.float64, device=DEV)
        self.max_finite = float(v[-1])
        self.top_mid = float(v[-1] + (v[-1] - v[-2]) / 2)
        self.inf_code = ((1 << ebits) - 1) << mbits
        pos = [x for x in v if x > 0]
        self.smallest_normal = float(min(x for x in pos if x >= pos[0] and True)) if False else None
        # smallest normal: first value whose code has exponent field 1
        for c in range(128):
            e = (c >> mbits) & ((1 << ebits) - 1)
            if e == 1 and (c & ((1 << mbits) - 1)) == 0:
                self.smallest_normal = float(v[list(v).index(v[c])]) if False else float(build_table(ebits, mbits, bias, specials)[c]) if c < len(build_table(ebits, mbits, bias, specials)) else None
                break
    def quantize(self, x):
        """x float64 GPU tensor (signed). Returns (codes int64 sign0+sign, deq float64, is_inf bool)."""
        v = self.vals
        ax = torch.abs(x)
        idx = torch.searchsorted(v, ax)
        idxc = idx.clamp(max=len(v) - 1)
        exact = (idx < len(v)) & (v[idxc] == ax)
        hi_i = idx.clamp(max=len(v) - 1)
        lo_i = (idx - 1).clamp(min=0)
        d_lo = ax - v[lo_i]
        d_hi = v[hi_i] - ax
        lo_code = lo_i  # codes are 0..len-1 in ascending order ONLY for the standard tables;
        # NOTE: magnitude table index == code for all our tables because codes ascend with value
        # and no codes are skipped except specials at the top (ieee) / top NaN (fn), which sit
        # above every finite magnitude. extra_bottom shifts indices by 1 - handled below.
        choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & (((lo_i + self._code_off) & ((1 << self.mbits) - 1)) % 2 == 1))
        pick = torch.where(choose_hi, hi_i, lo_i)
        pick = torch.where(exact, idxc, pick)
        codes = pick + self._code_off
        deq = v[pick]
        is_inf = torch.zeros_like(ax, dtype=torch.bool)
        over = ax > self.max_finite
        if bool(over.any()):
            if self.specials == 'ieee':
                is_inf = over & (ax > self.top_mid)
                codes = torch.where(is_inf, torch.full_like(codes, self.inf_code), codes)
                deq = torch.where(is_inf, torch.full_like(deq, float('inf')), deq)
            else:
                codes = torch.where(over, torch.full_like(codes, len(v) - 1 + self._code_off), codes)
                deq = torch.where(over, torch.full_like(deq, self.max_finite), deq)
        sign = (x < 0)
        codes = torch.where(sign, codes + 128, codes)
        deq = torch.where(sign, -deq, deq)
        codes = torch.where(x == 0, torch.zeros_like(codes), codes)
        deq = torch.where(x == 0, torch.zeros_like(deq), deq)
        return codes, deq, is_inf
    _code_off = 0

# fix smallest_normal properly + code offsets
def make_q(name, ebits, mbits, bias, specials, extra_bottom=False):
    q = Q.__new__(Q)
    q.name, q.mbits, q.specials = name, mbits, specials
    v = build_table(ebits, mbits, bias, specials)
    q._code_off = 0
    if extra_bottom:
        v = np.concatenate([[v[1] / 2.0], v])
        q._code_off = -1  # inserted code takes code slot of old code 0? NO - see note in results:
        # The extra bottom code is a HYPOTHETICAL code; we track it as index -1 -> code 255 marker.
        # For error statistics the code identity does not matter, only dequantised values.
        q._code_off = 0
    q.vals_np = v
    q.vals = torch.tensor(v, dtype=torch.float64, device=DEV)
    q.max_finite = float(v[-1])
    q.top_mid = float(v[-1] + (v[-1] - v[-2]) / 2)
    q.inf_code = ((1 << ebits) - 1) << mbits
    # smallest normal from table: value at code with e-field==1, m==0
    emax_field = (1 << ebits) - 1
    sn = None
    base = build_table(ebits, mbits, bias, specials)
    for c in range(128):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == 1 and m == 0:
            sn = float(base[c]); break
    q.smallest_normal = sn
    return q

VARIANTS = {}
VARIANTS['e4m3fn'] = make_q('e4m3fn', 4, 3, 7, 'fn')
VARIANTS['e4m3std'] = make_q('e4m3std', 4, 3, 7, 'ieee')
VARIANTS['e5m2'] = make_q('e5m2', 5, 2, 15, 'ieee')
VARIANTS['e4m3fn_b6'] = make_q('e4m3fn_b6', 4, 3, 6, 'fn')
VARIANTS['e4m3fn_b8'] = make_q('e4m3fn_b8', 4, 3, 8, 'fn')
VARIANTS['e4m3fn_bias15'] = make_q('e4m3fn_bias15', 4, 3, 15, 'fn')
VARIANTS['e5m2_bias7'] = make_q('e5m2_bias7', 5, 2, 7, 'ieee')
VARIANTS['e2m5fn'] = make_q('e2m5fn', 2, 5, 1, 'fn')
VARIANTS['e3m4fn'] = make_q('e3m4fn', 3, 4, 3, 'fn')
VARIANTS['e6m1fn'] = make_q('e6m1fn', 6, 1, 31, 'fn')
VARIANTS['e5m2fn'] = make_q('e5m2fn', 5, 2, 15, 'fn')
VARIANTS['e4m3fn_nanbottom'] = make_q('e4m3fn_nanbottom', 4, 3, 7, 'fn', extra_bottom=True)
MAIN = ['e4m3fn', 'e4m3std', 'e5m2']

# ---------- verify against fp8ref test vectors ----------
vec = json.loads(zlib.decompress(base64.b64decode(TESTVEC_BLOB)).decode())
xt = torch.tensor(vec['x'], dtype=torch.float64, device=DEV)
for nm, q in [('e4m3fn', VARIANTS['e4m3fn']), ('e4m3std', VARIANTS['e4m3std']), ('e5m2', VARIANTS['e5m2'])]:
    codes, deq, is_inf = q.quantize(xt)
    got = codes.cpu().numpy().tolist()
    exp = vec[nm]
    bad = sum(1 for a, b in zip(got, exp) if a != b)
    print(f'verify {nm}: {len(exp)} vectors, {bad} mismatches', flush=True)
    assert bad == 0, nm
hb('quantiser verified against fp8ref vectors')

# ---------- accumulators ----------
CLASSES = ['embed', 'lm_head', 'attn_q', 'attn_k', 'attn_v', 'attn_o', 'attn_qkv',
           'moe_router', 'moe_gate', 'moe_up', 'moe_down', 'mlp_gate', 'mlp_up', 'mlp_down',
           'norm', 'vision', 'other', 'GLOBAL']
LOGBINS = 1953  # floor((log2|x|+40)*32) in [0,1952] for |x| in [2^-40, 2^21)
def new_acc():
    a = {'n': 0, 'sum_x2': 0.0, 'sum_absx': 0.0, 'max_abs': 0.0, 'zeros': 0,
         'log_hist': np.zeros(LOGBINS, dtype=np.int64), 'log_under': 0, 'log_over': 0,
         'var': {}}
    for vn in list(VARIANTS) + ['rq_fn_e5m2', 'rq_e5m2_fn']:
        a['var'][vn] = {'sumsq': 0.0, 'sumabs': 0.0, 'sumsigned': 0.0, 'clip': 0, 'inf': 0,
                        'zerocollapse': 0, 'exact': 0}
    for vn in MAIN:
        a['var'][vn]['byte_hist'] = np.zeros(256, dtype=np.int64)
        a['var'][vn]['subn_out'] = 0
        a['var'][vn]['sumsq_ftz'] = 0.0
    a['var']['e4m3fn']['mant_hist'] = np.zeros(8, dtype=np.int64)
    a['var']['e4m3fn']['exp_hist'] = np.zeros(16, dtype=np.int64)
    a['var']['e5m2']['exp_hist'] = np.zeros(32, dtype=np.int64)
    return a

def accumulate(accs, x32):
    """x32: float32 GPU tensor (one chunk). Quantise once, add to every acc in accs."""
    x = x32.to(torch.float64)
    ax = torch.abs(x)
    n = x.numel()
    s_x2 = float((x * x).sum()); s_ax = float(ax.sum())
    mx = float(ax.max()) if n else 0.0
    nzero = int((x == 0).sum())
    log_add = None
    nz = ax > 0
    if bool(nz.any()):
        lg = torch.log2(ax[nz])
        bins = ((lg + 40.0) * 32.0).floor().to(torch.int64)
        log_add = (torch.bincount(bins.clamp(0, LOGBINS - 1), minlength=LOGBINS).cpu().numpy(),
                   int((bins < 0).sum()), int((bins >= LOGBINS).sum()))
    per = {}
    deqs = {}
    for vn, q in VARIANTS.items():
        codes, deq, is_inf = q.quantize(x)
        deqs[vn] = deq
        err = deq - x
        d = {'sumsq': float((err * err).sum()), 'sumabs': float(torch.abs(err).sum()),
             'sumsigned': float(err.sum()), 'clip': int((ax > q.max_finite).sum()),
             'inf': int(is_inf.sum()), 'zerocollapse': int(((x != 0) & (deq == 0)).sum()),
             'exact': int((deq == x).sum())}
        if vn in MAIN:
            d['byte_hist'] = torch.bincount(codes.clamp(0, 255).to(torch.int64), minlength=256).cpu().numpy()
            subn = (deq != 0) & (torch.abs(deq) < q.smallest_normal)
            d['subn_out'] = int(subn.sum())
            deq_ftz = torch.where(subn, torch.zeros_like(deq), deq)
            d['sumsq_ftz'] = float(((deq_ftz - x) ** 2).sum())
            if vn == 'e4m3fn':
                d['mant_hist'] = torch.bincount((codes & 7).to(torch.int64).cpu(), minlength=8).numpy()
                d['exp_hist'] = torch.bincount(((codes & 0x7F) >> 3).to(torch.int64).cpu(), minlength=16).numpy()
            if vn == 'e5m2':
                d['exp_hist'] = torch.bincount(((codes & 0x7F) >> 2).to(torch.int64).cpu(), minlength=32).numpy()
        per[vn] = d
    for chain, (srcn, dstn) in [('rq_fn_e5m2', ('e4m3fn', 'e5m2')), ('rq_e5m2_fn', ('e5m2', 'e4m3fn'))]:
        codes2, deq2, _ = VARIANTS[dstn].quantize(deqs[srcn])
        err = deq2 - x
        per[chain] = {'sumsq': float((err * err).sum()), 'sumabs': float(torch.abs(err).sum()),
                      'sumsigned': float(err.sum()), 'exact': int((deq2 == x).sum()),
                      'clip': 0, 'inf': 0, 'zerocollapse': 0}
    for acc in accs:
        acc['n'] += n; acc['sum_x2'] += s_x2; acc['sum_absx'] += s_ax
        acc['max_abs'] = max(acc['max_abs'], mx); acc['zeros'] += nzero
        if log_add is not None:
            acc['log_hist'] += log_add[0]; acc['log_under'] += log_add[1]; acc['log_over'] += log_add[2]
        for vn, d in per.items():
            va = acc['var'][vn]
            for k in ['sumsq', 'sumabs', 'sumsigned', 'clip', 'inf', 'zerocollapse', 'exact']:
                va[k] += d[k]
            if 'byte_hist' in d:
                va['byte_hist'] += d['byte_hist']; va['subn_out'] += d['subn_out']; va['sumsq_ftz'] += d['sumsq_ftz']
            if 'mant_hist' in d: va['mant_hist'] += d['mant_hist']
            if 'exp_hist' in d: va['exp_hist'] += d['exp_hist']

# ---------- tensor classification ----------
def classify_st(name):
    n = name.lower()
    if 'vision' in n or 'visual' in n: return 'vision'
    if 'embed' in n: return 'embed'
    if 'lm_head' in n: return 'lm_head'
    if 'q_proj' in n: return 'attn_q'
    if 'k_proj' in n: return 'attn_k'
    if 'v_proj' in n: return 'attn_v'
    if 'o_proj' in n: return 'attn_o'
    if 'gate_proj' in n: return 'mlp_gate'
    if 'up_proj' in n: return 'mlp_up'
    if 'down_proj' in n: return 'mlp_down'
    if 'norm' in n: return 'norm'
    return 'other'
def classify_gguf(name):
    n = name.lower()
    if 'token_embd' in n: return 'embed'
    if n.startswith('output'): return 'lm_head'
    if 'attn_qkv' in n: return 'attn_qkv'
    if 'attn_q' in n: return 'attn_q'
    if 'attn_k' in n: return 'attn_k'
    if 'attn_v' in n: return 'attn_v'
    if 'attn_output' in n or 'attn_out' in n: return 'attn_o'
    if 'ffn_gate_inp' in n: return 'moe_router'
    if 'ffn_gate_exps' in n: return 'moe_gate'
    if 'ffn_up_exps' in n: return 'moe_up'
    if 'ffn_down_exps' in n: return 'moe_down'
    if 'ffn_gate' in n: return 'mlp_gate'
    if 'ffn_up' in n: return 'mlp_up'
    if 'ffn_down' in n: return 'mlp_down'
    if 'norm' in n: return 'norm'
    if 'vis' in n or 'mm.' in n: return 'vision'
    return 'other'

CHUNK = 1 << 25
_FEED_COUNT = [0]
def feed(accs, cls, arr32):
    """arr32: numpy float32 array (flat). Feeds class acc + GLOBAL in one pass."""
    for off in range(0, arr32.size, CHUNK):
        part = arr32[off:off + CHUNK]
        t = torch.from_numpy(np.ascontiguousarray(part)).to(DEV)
        accumulate([accs[cls], accs['GLOBAL']], t)
        _FEED_COUNT[0] += 1
        if _FEED_COUNT[0] % 4 == 0:
            hb(f'feed chunk {_FEED_COUNT[0]} (cls {cls})')

def run_glimmer():
    import glob
    base = '/mnt/nvme-stage/models/glimmer-1.5-hf'
    idx = json.load(open(f'{base}/model.safetensors.index.json'))
    files = sorted(set(idx['weight_map'].values()))
    accs = {c: new_acc() for c in CLASSES}
    unmatched = {}
    total_tensors = 0
    for fn in files:
        path = f'{base}/{fn}'
        with open(path, 'rb') as f:
            hlen = struct.unpack('<Q', f.read(8))[0]
            header = json.loads(f.read(hlen))
        mm = np.memmap(path, dtype=np.uint8, mode='r')
        for name, meta in header.items():
            if name == '__metadata__':
                continue
            total_tensors += 1
            cls = classify_st(name)
            if cls == 'other':
                unmatched[name] = meta['shape']
            s, e = meta['data_offsets']
            dt = meta['dtype']
            esize = {'BF16': 2, 'F16': 2, 'F32': 4}.get(dt)
            if esize is None:
                print('skip dtype', dt, name, flush=True); continue
            n_el = (e - s) // esize
            BLK = 1 << 27
            for b0 in range(0, n_el, BLK):
                b1 = min(n_el, b0 + BLK)
                raw = mm[8 + hlen + s + b0 * esize: 8 + hlen + s + b1 * esize]
                if dt == 'BF16':
                    u16 = np.frombuffer(raw, dtype=np.uint16)
                    arr = (u16.astype(np.uint32) << 16).view(np.float32)
                elif dt == 'F16':
                    arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
                else:
                    arr = np.frombuffer(raw, dtype=np.float32)
                feed(accs, cls, arr)
        hb(f'glimmer {fn} done')
    return accs, unmatched, total_tensors

GGUF_TYPES = {0: ('F32', 4), 1: ('F16', 2), 8: ('Q8_0', None)}
def run_qwen4():
    path = '/mnt/nvme-stage/models/work/auth-phase2/qwen4-f16.gguf'
    with open(path, 'rb') as f:
        magic, version, nt, nkv = struct.unpack('<I I Q Q', f.read(24))
        assert magic == 0x46554747, hex(magic)
        def rd_str(f):
            ln = struct.unpack('<Q', f.read(8))[0]
            return f.read(ln).decode('utf-8', 'replace')
        def rd_val(f, t):
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if t == 8: return rd_str(f)
            if t == 9:
                et, ln = struct.unpack('<I Q', f.read(12))
                return [rd_val(f, et) for _ in range(ln)]
            return f.read(sizes[t])
        align = 32
        for _ in range(nkv):
            k = rd_str(f); t = struct.unpack('<I', f.read(4))[0]
            v = rd_val(f, t)
            if k == 'general.alignment': align = int.from_bytes(v, 'little') if isinstance(v, bytes) else v
        tensors = []
        for _ in range(nt):
            name = rd_str(f)
            nd = struct.unpack('<I', f.read(4))[0]
            dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
            tt = struct.unpack('<I', f.read(4))[0]
            off = struct.unpack('<Q', f.read(8))[0]
            tensors.append((name, dims, tt, off))
        data_start = (f.tell() + align - 1) // align * align
    mm = np.memmap(path, dtype=np.uint8, mode='r')
    accs = {c: new_acc() for c in CLASSES}
    unmatched = {}
    n_feed = 0
    for name, dims, tt, off in tensors:
        cls = classify_gguf(name)
        if cls == 'other':
            unmatched[name] = list(dims)
        if tt not in (0, 1):
            print('skip tensor', name, 'type', tt, flush=True); continue
        n_el = int(np.prod(dims))
        esize = 4 if tt == 0 else 2
        BLK = 1 << 27
        for b0 in range(0, n_el, BLK):
            b1 = min(n_el, b0 + BLK)
            raw = mm[data_start + off + b0 * esize: data_start + off + b1 * esize]
            if tt == 1:
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=np.float32)
            feed(accs, cls, arr)
        n_feed += 1
        if n_feed % 100 == 0:
            hb(f'qwen4 {n_feed}/{len(tensors)} tensors')
    return accs, unmatched, len(tensors)

def acc_out(acc):
    o = {'n': acc['n'], 'sum_x2': acc['sum_x2'], 'sum_absx': acc['sum_absx'],
         'max_abs': acc['max_abs'], 'zeros': acc['zeros'],
         'log_hist': acc['log_hist'].tolist(), 'log_under': acc['log_under'], 'log_over': acc['log_over'],
         'var': {}}
    for vn, va in acc['var'].items():
        d = {k: va[k] for k in ['sumsq', 'sumabs', 'sumsigned', 'clip', 'inf', 'zerocollapse', 'exact']}
        for k in ['byte_hist', 'mant_hist', 'exp_hist']:
            if k in va: d[k] = va[k].tolist()
        if 'subn_out' in va: d['subn_out'] = va['subn_out']
        if 'sumsq_ftz' in va: d['sumsq_ftz'] = va['sumsq_ftz']
        o['var'][vn] = d
    return o

results = {}
_ckpt = f'{OUTDIR}/weights_stats.json'
if os.path.exists(_ckpt):
    try:
        results = json.load(open(_ckpt))
        hb(f'resumed checkpoint with models: {list(results)}')
    except Exception as e:
        print('checkpoint unreadable, starting fresh:', e, flush=True)
        results = {}
for model, runner in [('glimmer', run_glimmer), ('qwen4', run_qwen4)]:
    if model in results:
        hb(f'skip {model} (already checkpointed)')
        continue
    hb(f'start {model}')
    accs, unmatched, ntens = runner()
    results[model] = {'classes': {c: acc_out(a) for c, a in accs.items() if a['n'] > 0},
                      'unmatched': {k: v for k, v in list(unmatched.items())[:40]},
                      'n_tensors': ntens}
    json.dump(results, open(f'{OUTDIR}/weights_stats.json', 'w'))
    hb(f'checkpoint written after {model}')
    g = accs['GLOBAL']
    hb(f'{model} done: {g["n"]} values, max|x| {g["max_abs"]:.4g}')
    for vn in MAIN:
        va = g['var'][vn]
        rel = math.sqrt(va['sumsq'] / g['sum_x2']) if g['sum_x2'] else 0
        print(f'  {model} {vn}: relRMS {rel:.6f} clip {va["clip"]} zerocollapse {va["zerocollapse"]} exact {va["exact"]/max(g["n"],1):.4f}', flush=True)

json.dump(results, open(f'{OUTDIR}/weights_stats.json', 'w'))
hb('weights_stats.json written')
print('W1 DONE', flush=True)
