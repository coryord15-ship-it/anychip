#!/usr/bin/env python3
"""Battery session 2 — Layer 2 (storage) opening on the subset set +
the bit-flip family leg + native-lane specials cast checks.
Real-weight tensors from the Qwen4 UD-Q4_K_M GGUF (campaign S0
protocol; T1 stats must reproduce the record before grades run).
Formats: FP16, BF16, E4M3FN, E5M2, E4M3FNUZ, E5M2FNUZ, INT8
(per-tensor + per-1024-block). Metrics per the splits protocol:
rel-L2 vs the fp64 original, zero-round share, overflow share,
in-window vs out-of-window-low error split. FNUZ grades computed
under BOTH overflow rules (clamp / NaN-out) -- identical on real
weights (no values in the overflow region), stated in the record.
No GPU timing in this job; the torch section is untimed casts."""
import json, os, struct, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np

OUT = os.path.expanduser("~/battery-out")
os.makedirs(OUT, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201 (casts only, untimed)",
                    "rocm": "7.2.4", "stack": "torch 2.11.0+rocm7.2 + numpy",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

GGUF = '/mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'

# ---------- GGUF reader + Q4_K dequant (campaign s0_anchor, verbatim) ----------
def read_gguf_tensor(path, want):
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
            if k == 'general.alignment':
                align = v if isinstance(v, int) else int.from_bytes(v, 'little')
        found = None
        for _ in range(nt):
            name = rd_str(f)
            nd = struct.unpack('<I', f.read(4))[0]
            dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
            tt = struct.unpack('<I', f.read(4))[0]
            off = struct.unpack('<Q', f.read(8))[0]
            if name == want:
                found = (dims, tt, off)
        data_start = (f.tell() + align - 1) // align * align
    assert found is not None, f'{want} not in {path}'
    return data_start, found

def scale_min_k4_vec(j, scales):
    if j < 4:
        return (scales[:, j] & 63).astype(np.float32), (scales[:, j + 4] & 63).astype(np.float32)
    sc = (scales[:, j + 4] & 0xF) | ((scales[:, j - 4] >> 6) << 4)
    mn = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)

def dequant_q4k(raw, n_blocks):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 144)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32).ravel()
    dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32).ravel()
    scales = b[:, 4:16]
    qs = b[:, 16:144]
    out = np.empty((n_blocks, 256), dtype=np.float32)
    for sub in range(8):
        sc, mn = scale_min_k4_vec(sub, scales)
        qb = qs[:, (sub // 2) * 32:(sub // 2) * 32 + 32]
        nib = (qb & 0xF) if sub % 2 == 0 else (qb >> 4)
        out[:, sub * 32:(sub + 1) * 32] = d[:, None] * sc[:, None] * nib.astype(np.float32) - dmin[:, None] * mn[:, None]
    return out.ravel()

def extract(want, n_values):
    data_start, (dims, tt, off) = read_gguf_tensor(GGUF, want)
    assert tt == 12, f'{want} type {tt} != Q4_K(12)'
    total = int(np.prod(dims))
    n_blocks = (min(n_values, total) + 255) // 256
    with open(GGUF, 'rb') as f:
        f.seek(data_start + off)
        raw = f.read(n_blocks * 144)
    return dequant_q4k(raw, n_blocks)[:n_values].astype(np.float64)

# ---------- quantizers ----------
def build_table_fn(nbits, ebits, mbits, bias):
    """campaign Fmt table for ieee/fn specials (magnitude side)."""
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(1 << (nbits - 1)):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == emax_field:
            continue
        elif e == 0: v = (m / (1 << mbits)) * 2.0 ** (1 - bias)
        else: v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        vals.append(v); codes.append(c)
    return np.array(vals), np.array(codes, dtype=np.int64)

def build_table_fnuz(ebits, mbits, bias):
    """FNUZ magnitude table: every sign-0 code is finite."""
    emax_field = (1 << ebits) - 1
    vals, codes = [], []
    for c in range(1 << (ebits + mbits)):
        e = (c >> mbits) & emax_field
        m = c & ((1 << mbits) - 1)
        if e == 0: v = (m / (1 << mbits)) * 2.0 ** (1 - bias)
        else: v = (1.0 + m / (1 << mbits)) * 2.0 ** (e - bias)
        vals.append(v); codes.append(c)
    order = np.argsort(vals)
    return np.array(vals)[order], np.array(codes, dtype=np.int64)[order]

class Q:
    """RNE quantizer over an explicit magnitude table.
    overflow: 'ieee' (past top midpoint -> Inf), 'clamp', 'nan'."""
    def __init__(self, name, vals, codes, mbits, overflow, nan_code=None):
        self.name, self.vals, self.codes = name, vals, codes
        self.mbits, self.overflow = mbits, overflow
        self.max_finite = vals[-1]
        self.top_mid = vals[-1] + (vals[-1] - vals[-2]) / 2
        self.nan_code = nan_code
    def quantize(self, x):
        x = np.asarray(x, dtype=np.float64)
        ax = np.abs(x)
        v, c = self.vals, self.codes
        idx = np.searchsorted(v, ax)
        idxc = np.minimum(idx, len(v) - 1)
        exact = (idx < len(v)) & (v[idxc] == ax)
        hi_i = idxc; lo_i = np.maximum(idx - 1, 0)
        d_lo = ax - v[lo_i]; d_hi = v[hi_i] - ax
        choose_hi = (d_hi < d_lo) | ((d_lo == d_hi) & ((c[lo_i] & 1) == 1))
        pick = np.where(choose_hi, hi_i, lo_i)
        pick = np.where(exact, idxc, pick)
        codes = c[pick].astype(np.int64).copy(); deq = v[pick].copy()
        kind = np.zeros(ax.shape, dtype=np.int8)  # 0 finite, 1 inf, 2 nan-out
        over_mid = ax > self.top_mid
        over_max = (ax > self.max_finite) & ~over_mid
        if self.overflow == 'ieee':
            kind = np.where(over_mid, 1, kind)
            codes = np.where(over_mid, (len(v) and ((int(c[-1]) >> self.mbits) + 1) << self.mbits), codes)
            deq = np.where(over_mid, np.inf, deq)
        elif self.overflow == 'nan':
            kind = np.where(over_mid | over_max, 2, kind)
            codes = np.where(over_mid | over_max, self.nan_code, codes)
            deq = np.where(over_mid | over_max, np.nan, deq)
        # clamp formats: pick already saturates via idxc at the top
        sign = x < 0
        nbits1 = int(np.log2(len(v) * 2)) if False else None
        codes = np.where(sign, codes + self.sign_bit, codes)
        deq = np.where(sign, -deq, deq)
        codes = np.where(x == 0, 0, codes); deq = np.where(x == 0, 0.0, deq)
        return codes, deq, kind

def make_q(name, kind, ebits, mbits, bias, overflow, sign_bit, nan_code=None):
    if kind == 'fnuz':
        vals, codes = build_table_fnuz(ebits, mbits, bias)
    else:
        vals, codes = build_table_fn(8, ebits, mbits, bias)
    q = Q(name, vals, codes, mbits, overflow, nan_code)
    q.sign_bit = sign_bit
    return q

QUANTS = {
    'E4M3FN': make_q('E4M3FN', 'fn', 4, 3, 7, 'clamp', 128),
    'E5M2': make_q('E5M2', 'ieee', 5, 2, 15, 'ieee', 128),
    'E4M3FNUZ_clamp': make_q('E4M3FNUZ_clamp', 'fnuz', 4, 3, 8, 'clamp', 128),
    'E4M3FNUZ_nan': make_q('E4M3FNUZ_nan', 'fnuz', 4, 3, 8, 'nan', 128, nan_code=255),
    'E5M2FNUZ_clamp': make_q('E5M2FNUZ_clamp', 'fnuz', 5, 2, 16, 'clamp', 128),
    'E5M2FNUZ_nan': make_q('E5M2FNUZ_nan', 'fnuz', 5, 2, 16, 'nan', 128, nan_code=255),
}
# fix E5M2 inf code: emax row m=0 -> (31)<<2 = 124
QUANTS['E5M2'].overflow = 'ieee'

def grade(x, deq, kind):
    """splits-protocol metrics, fp64 throughout."""
    err2 = (x - deq) ** 2
    base = float(np.sum(x ** 2))
    flushed = (x != 0) & (deq == 0)
    inf_m = kind == 1
    out_low = float(np.sum(err2[flushed])) / base if base else 0.0
    in_win = float(np.sum(err2[~flushed & ~inf_m])) / base if base else 0.0
    return {
        'rel_l2': float(np.sqrt(np.sum(err2[~inf_m]) / base)) if base else 0.0,
        'zero_round_share': float(np.mean(flushed)),
        'inf_share': float(np.mean(inf_m)),
        'nan_out_share': float(np.mean(kind == 2)),
        'err_share_out_window_low': out_low,
        'err_share_in_window': in_win,
    }

def grade_int8(x, block=None):
    if block is None:
        scale = np.max(np.abs(x)) / 127.0
        q = np.round(x / scale).clip(-127, 127)
        return q * scale, {'scale': float(scale)}
    n = (len(x) // block) * block
    xs = x[:n].reshape(-1, block)
    scale = np.max(np.abs(xs), axis=1, keepdims=True) / 127.0
    scale = np.where(scale == 0, 1.0, scale)
    q = np.round(xs / scale).clip(-127, 127)
    return (q * scale).ravel(), {'block': block}

# ---------- tensors ----------
beat("extracting tensors")
T = {}
t1 = extract('blk.10.ffn_gate_exps.weight', 4199936)
stats = {'mean': float(t1.mean()), 'std': float(t1.std()),
         'min': float(t1.min()), 'max': float(t1.max())}
res['T1_stats'] = stats
beat(f"T1 stats {stats} (record: mean -0.00002 std 0.0272 range [-0.511, 0.610])")
T['T1_qwen4_blk10_gate'] = t1
for cand in ('blk.24.ffn_gate_exps.weight', 'blk.10.ffn_up_exps.weight',
             'blk.30.ffn_gate_exps.weight'):
    try:
        T['T2_' + cand.split('.')[1] + '_' + cand.split('.')[2]] = extract(cand, 4199936)
        beat(f"T2 = {cand}")
        break
    except Exception as ex:
        beat(f"T2 candidate {cand} failed: {str(ex)[:120]}")
# Glimmer F16 GGUF probe (fail-soft)
try:
    import glob
    gdir = '/mnt/nvme-stage/models/llm/meta-models'
    files = sorted(glob.glob(gdir + '/**/*.gguf', recursive=True))
    res['glimmer_gguf_files'] = [os.path.basename(f) for f in files][:10]
    beat(f"glimmer gguf files: {res['glimmer_gguf_files']}")
except Exception as ex:
    res['glimmer_gguf_files'] = f"ERR {str(ex)[:150]}"

# ---------- storage grades ----------
beat("storage grades")
G = {}
for tname, x in T.items():
    G[tname] = {}
    d16 = x.astype(np.float16).astype(np.float64)
    G[tname]['FP16'] = grade(x, d16, np.zeros(x.shape, dtype=np.int8))
    u = x.astype(np.float32).view(np.uint32)
    b = ((u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32).astype(np.float64)
    G[tname]['BF16'] = grade(x, b, np.zeros(x.shape, dtype=np.int8))
    for qn, q in QUANTS.items():
        codes, deq, kind = q.quantize(x)
        G[tname][qn] = grade(x, deq, kind)
    deq, meta = grade_int8(x)
    G[tname]['INT8_pertensor'] = grade(x, deq, np.zeros(x.shape, dtype=np.int8))
    deq, meta = grade_int8(x, block=1024)
    n = (len(x) // 1024) * 1024
    G[tname]['INT8_block1024'] = grade(x[:n], deq, np.zeros(n, dtype=np.int8))
    beat(f"{tname} graded: " + ", ".join(
        f"{k}={v['rel_l2']:.4f}" for k, v in G[tname].items()))
res['storage'] = G

# ---------- bit-flip family ----------
beat("bit-flip leg")
x = T['T1_qwen4_blk10_gate'][:262144]
BF = {}
def flip_class(rel):
    """rel: |dx|/|x| per element (x != 0). Returns class shares."""
    return {
        'catastrophic_gt10x_share': float(np.mean(rel > 10)),
        'large_2_10x_share': float(np.mean((rel > 2) & (rel <= 10))),
        'graceful_le2x_share': float(np.mean(rel <= 2)),
        'median_rel': float(np.median(rel)),
        'top_share_of_mean': float(rel.max() / rel.sum()) if rel.sum() > 0 else 0.0,
    }
def flip_float(fmt_name, codes, decode_fn, nbits):
    out = {}
    base = decode_fn(codes)
    nz = x != 0
    for b in range(nbits):
        fc = codes ^ (1 << b)
        fd = decode_fn(fc)
        bad = ~np.isfinite(fd)
        rel = np.abs(fd - x) / np.maximum(np.abs(x), 1e-300)
        rel = np.where(nz & np.isfinite(fd), rel, np.where(bad, np.inf, 0.0))
        finite_rel = rel[np.isfinite(rel)]
        out[f'bit{b}'] = {'nonfinite_share': float(np.mean(bad)),
                          **flip_class(finite_rel)}
    return out
# FP16
c16 = x.astype(np.float16).view(np.uint16).astype(np.int64)
BF['FP16'] = flip_float('FP16', c16, lambda c: c.astype(np.uint16).view(np.float16).astype(np.float64), 16)
# BF16
cb = (x.astype(np.float32).view(np.uint32) >> 16).astype(np.int64)
BF['BF16'] = flip_float('BF16', cb, lambda c: (c.astype(np.uint32) << 16).view(np.float32).astype(np.float64), 16)
# FP8 formats via tables
for qn in ('E4M3FN', 'E5M2'):
    q = QUANTS[qn]
    codes, deq, kind = q.quantize(x)
    table = np.zeros(256)
    for cc in range(256):
        s = -1.0 if cc >= 128 else 1.0
        mag = cc & 0x7F
        i = np.where(q.codes == mag)[0]
        table[cc] = s * (q.vals[i[0]] if len(i) else np.nan)
    BF[qn] = flip_float(qn, codes, lambda c, t=table: t[c.astype(int)], 8)
# INT8 block: code flips + scale flips
xb = x.reshape(-1, 1024)
scale = np.max(np.abs(xb), axis=1, keepdims=True) / 127.0
scale = np.where(scale == 0, 1.0, scale)
qc = np.round(xb / scale).clip(-127, 127)
int8_out = {}
nz = x != 0
for b in range(8):
    fc = (qc.astype(np.int64) ^ (1 << b))
    fc = np.where(fc > 127, fc - 256, fc)
    fd = (fc * scale).ravel()
    rel = np.abs(fd - x) / np.maximum(np.abs(x), 1e-300)
    int8_out[f'code_bit{b}'] = flip_class(rel[nz])
for b in range(32):
    sb = scale.ravel().astype(np.float32).view(np.uint32) ^ (1 << b)
    fs = sb.view(np.float32).reshape(-1, 1)
    fd = (qc * fs).ravel()
    bad = ~np.isfinite(fd)
    rel = np.abs(fd - x) / np.maximum(np.abs(x), 1e-300)
    int8_out[f'scale_bit{b}'] = {'nonfinite_share': float(np.mean(bad)),
                                 **flip_class(rel[nz & np.isfinite(fd)])}
BF['INT8_block1024'] = int8_out
res['bitflip'] = BF
beat("bit-flip done")

# ---------- native-lane specials casts (torch, untimed) ----------
beat("native specials casts")
import torch
probes = [float('inf'), float('-inf'), float('nan'), 70000.0, 65520.0,
          300.0, 448.0, 240.0, 2.0 ** -11, 2.0 ** -24, 2.0 ** -25,
          1.0, -0.0, 0.0]
pv = torch.tensor(probes, dtype=torch.float32, device='cuda')
SP = {}
for nm, dt, view in (('FP16', torch.float16, torch.int16),
                    ('BF16', torch.bfloat16, torch.int32),
                    ('E4M3FN', torch.float8_e4m3fn, torch.uint8),
                    ('E5M2', torch.float8_e5m2, torch.uint8),
                    ('E4M3FNUZ', torch.float8_e4m3fnuz, torch.uint8),
                    ('E5M2FNUZ', torch.float8_e5m2fnuz, torch.uint8)):
    try:
        cast = pv.to(dt)
        back = cast.float().cpu().tolist()
        if nm == 'BF16':
            codes = (cast.view(torch.int16).cpu().numpy().astype(np.uint32) << 16)
            codes = [int(c >> 16) for c in codes]
        elif nm == 'FP16':
            codes = [int(c) & 0xFFFF for c in cast.view(view).cpu().tolist()]
        else:
            codes = [int(c) for c in cast.view(view).cpu().tolist()]
        SP[nm] = {'readback': [None if v != v else v for v in back], 'codes': codes}
    except Exception as ex:
        SP[nm] = {'error': str(ex)[:200]}
res['specials_native'] = SP
res['specials_probes'] = [str(p) for p in probes]
# s1 FNUZ cast table, for the record
try:
    s1 = json.load(open(os.path.join(OUT, 's1_census_torch.json')))
    res['s1_fnuz_cast'] = s1['formats']['FNUZ']
except Exception as ex:
    res['s1_fnuz_cast'] = f'ERR {str(ex)[:120]}'

with open(os.path.join(OUT, 's2_layer2.json'), 'w') as f:
    json.dump(res, f, indent=1)
for tname, gg in G.items():
    print(tname, {k: round(v['rel_l2'], 4) for k, v in gg.items()}, flush=True)
print("SPECIALS:", json.dumps({k: v.get('codes') for k, v in SP.items()}), flush=True)
beat("layer2 complete")
