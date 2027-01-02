#!/usr/bin/env python3
"""Battery session 3 - Layer 2 continues: block-format storage grades
(FP6 pair, FP4 pair, MX family, NVFP4) against the Layer 0 references
(refs/genref.py + refs/blockref.py, embedded; fast paths in
s3quant.py proven equal to the references in-job before grading),
on the session-2 tensors (Qwen4 blk.10 + blk.24 ffn_gate_exps).
Plus: the block-scale bit-flip extension, the 2:4 skipping numerics
(campaign #956/#1018, storage level), and the E4M3FN clamp-vs-NaN
boundary micro-probe on the native cast lanes."""
import base64, json, os, struct, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np

OUT = os.path.expanduser("~/battery-out")
REFDIR = os.path.join(OUT, "s3", "refs")
os.makedirs(REFDIR, exist_ok=True)
for _name, _b64 in (("genref.py", "TRAINING_PAYLOAD payloads/20010c1298f8e7de.b64.txt"),
                    ("blockref.py", "TRAINING_PAYLOAD payloads/18a20fb365e0f01f.b64.txt"),
                    ("s3quant.py", "TRAINING_PAYLOAD payloads/9f802a6271727089.b64.txt")):
    with open(os.path.join(REFDIR, _name), "wb") as f:
        f.write(base64.b64decode(_b64))
sys.path.insert(0, REFDIR)
import s3quant
from genref import FORMATS
import blockref

res = {"boundary": {"device": "RX 9070 XT gfx1201 (storage grades are "
                    "host arithmetic vs the exact references; the "
                    "boundary probe is the torch cast lane, untimed)",
                    "rocm": "7.2.4", "stack": "torch 2.11.0+rocm7.2 + numpy",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z"),
                    "counting_basis": "tops_v1 (no rates in this job)"}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

beat("reference self-check (fast paths vs exact references)")
res['ref_selfcheck'] = s3quant.selfcheck(rng_seed=3, n_rand=3000, n_blocks=32)
beat("self-check passed")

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

# ---------- metrics (session-2 splits protocol + VALIDITY reservoir fields) ----------
def grade(x, deq, kind):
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
        'input_nonfinite': int(np.sum(~np.isfinite(x))),
        'top_share_of_energy': float(np.max(x ** 2) / base) if base else 0.0,
    }

beat("extracting tensors")
T = {}
t1 = extract('blk.10.ffn_gate_exps.weight', 4199936)
res['T1_stats'] = {'mean': float(t1.mean()), 'std': float(t1.std()),
                   'min': float(t1.min()), 'max': float(t1.max())}
beat(f"T1 stats {res['T1_stats']} (record: mean -0.00002 std 0.0272 range [-0.511, 0.610])")
T['T1_blk10'] = t1
T['T2_blk24'] = extract('blk.24.ffn_gate_exps.weight', 4199936)
beat("T2 extracted")

# ---------- storage grades ----------
beat("storage grades: bare FP6/FP4")
G = {}
BITS = {}
for tname, x in T.items():
    G[tname] = {}
    for fn_ in ('E3M2', 'E2M3', 'E2M1', 'E1M2'):
        _c, deq, kind = s3quant.encode_vec(fn_, x)
        G[tname]['bare_' + fn_] = grade(x, deq, kind)
        BITS['bare_' + fn_] = FORMATS[fn_].nbits
    beat(f"{tname} bare done: " + ", ".join(
        f"{k}={v['rel_l2']:.4f}" for k, v in G[tname].items()))
beat("storage grades: MX family")
for tname, x in T.items():
    xb = x.reshape(-1, 32)
    for elem, label in (('E4M3FN', 'MXFP8_E4M3'), ('E5M2', 'MXFP8_E5M2'),
                        ('E3M2', 'MXFP6_E3M2'), ('E2M3', 'MXFP6_E2M3'),
                        ('E2M1', 'MXFP4'), ('INT8', 'MXINT8')):
        _c, deq, _s = s3quant.mx_vec(xb, elem)
        G[tname][label] = grade(x, deq.ravel(), np.zeros(x.shape, dtype=np.int8))
        eb = 8 if elem == 'INT8' else FORMATS[elem].nbits
        BITS[label] = eb + 8 / 32
    beat(f"{tname} MX done: " + ", ".join(
        f"{k}={v['rel_l2']:.4f}" for k, v in G[tname].items() if k.startswith('MX')))
beat("storage grades: NVFP4")
for tname, x in T.items():
    Gscale = float(np.max(np.abs(x))) / (448.0 * 6.0)
    _c, deq, _s = s3quant.nvfp4_vec(x.reshape(-1, 16), Gscale)
    G[tname]['NVFP4'] = grade(x, deq.ravel(), np.zeros(x.shape, dtype=np.int8))
    G[tname]['NVFP4_global_scale'] = Gscale
    BITS['NVFP4'] = 4 + 8 / 16
    beat(f"{tname} NVFP4 rel_l2={G[tname]['NVFP4']['rel_l2']:.4f} G={Gscale:.6g}")
res['storage'] = G
res['bits_per_value'] = BITS

# ---------- bit-flip leg (T1 sample) ----------
beat("bit-flip leg")
x = T['T1_blk10'][:262144]
nz = x != 0
def flip_class(rel):
    return {
        'catastrophic_gt10x_share': float(np.mean(rel > 10)),
        'large_2_10x_share': float(np.mean((rel > 2) & (rel <= 10))),
        'graceful_le2x_share': float(np.mean(rel <= 2)),
        'median_rel': float(np.median(rel)),
        'top_share_of_mean': float(rel.max() / rel.sum()) if rel.sum() > 0 else 0.0,
    }
BF = {}
# element flips, bare small formats
for fn_ in ('E3M2', 'E2M3', 'E2M1', 'E1M2'):
    fmt = FORMATS[fn_]
    codes, _d, _k = s3quant.encode_vec(fn_, x)
    out = {}
    for b in range(fmt.nbits):
        fd = s3quant.decode_vec(fn_, codes ^ (1 << b))
        bad = ~np.isfinite(fd)
        rel = np.abs(fd - x) / np.maximum(np.abs(x), 1e-300)
        out[f'bit{b}'] = {'nonfinite_share': float(np.mean(bad)),
                          **flip_class(rel[nz & np.isfinite(fd)])}
    BF['bare_' + fn_] = out
# MX structure for scale + element flips
xb = x.reshape(-1, 32)
mcodes, mdeq, mscales = s3quant.mx_vec(xb, 'E4M3FN')
scale_vals = np.array([float(blockref.E8M0.decode(int(c))[1])
                       if blockref.E8M0.decode(int(c))[0] == 'finite' else np.nan
                       for c in range(256)])
unit = s3quant.decode_vec('E4M3FN', mcodes)  # element values (pre-scale)
sc_vec = scale_vals[mscales]                 # (nblocks,)
base_deq = (unit * sc_vec[:, None]).ravel()
assert np.allclose(base_deq, mdeq.ravel())
# element flips inside MX blocks (scale held)
out = {}
for b in range(8):
    fd = (s3quant.decode_vec('E4M3FN', mcodes ^ (1 << b)) * sc_vec[:, None]).ravel()
    bad = ~np.isfinite(fd)
    rel = np.abs(fd - x) / np.maximum(np.abs(x), 1e-300)
    out[f'bit{b}'] = {'nonfinite_share': float(np.mean(bad)),
                      **flip_class(rel[nz & np.isfinite(fd)])}
BF['MXFP8_E4M3_elements'] = out
# E8M0 scale-word flips: one flipped scale hits all 32 values of its block
out = {}
for b in range(8):
    newsc = scale_vals[mscales ^ (1 << b)]
    fd = (unit * newsc[:, None]).ravel()
    bad = ~np.isfinite(fd)
    rel = np.abs(fd - x) / np.maximum(np.abs(x), 1e-300)
    out[f'bit{b}'] = {'nonfinite_share': float(np.mean(bad)),
                      **flip_class(rel[nz & np.isfinite(fd)])}
BF['MX_E8M0_scale'] = out
# NVFP4 structure: block scale flips + global scale flips
Gscale = float(np.max(np.abs(T['T1_blk10']))) / (448.0 * 6.0)
ncodes, ndeq, nscales = s3quant.nvfp4_vec(x.reshape(-1, 16), Gscale)
e4tab = s3quant.decode_vec('E4M3FN', np.arange(256))
sval_vec = e4tab[nscales]
unit4 = s3quant.decode_vec('E2M1', ncodes)
out = {}
for b in range(8):
    newsv = e4tab[nscales ^ (1 << b)]
    fd = (unit4 * (Gscale * newsv)[:, None]).ravel()
    bad = ~np.isfinite(fd)
    rel = np.abs(fd - x) / np.maximum(np.abs(x), 1e-300)
    out[f'bit{b}'] = {'nonfinite_share': float(np.mean(bad)),
                      **flip_class(rel[nz & np.isfinite(fd)])}
BF['NVFP4_block_scale_E4M3'] = out
out = {}
g32 = np.float32(Gscale)
for b in range(32):
    g2 = (g32.view(np.uint32) ^ np.uint32(1 << b)).view(np.float32)
    fd = ndeq.ravel() * (float(g2) / Gscale) if np.isfinite(g2) and g2 != 0 else \
        np.full(x.shape, np.nan if not np.isfinite(g2) else 0.0)
    bad = ~np.isfinite(fd)
    rel = np.abs(fd - x) / np.maximum(np.abs(x), 1e-300)
    out[f'bit{b}'] = {'nonfinite_share': float(np.mean(bad)),
                      **flip_class(rel[nz & np.isfinite(fd)])}
BF['NVFP4_global_scale_FP32'] = out
res['bitflip'] = BF
beat("bit-flip done")

# ---------- 2:4 skipping numerics (#956 / #1018, storage level) ----------
beat("2:4 skipping numerics")
x4 = T['T1_blk10'].reshape(-1, 4)
order = np.argsort(np.abs(x4), axis=1)
mask = np.ones(x4.shape, dtype=bool)
np.put_along_axis(mask, order[:, :2], False, axis=1)  # zero the 2 smallest
xskip = (x4 * mask).ravel()
xf = T['T1_blk10']
def rel_l2(a, b):
    return float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b ** 2)))
SK = {'protocol': 'storage level: skip mask applied to the fp64 tensor, '
                  'then the format quantizer; the Vulkan lane accumulates '
                  'stored codes in FP32 (session-2 GEMM err 9.3e-08 at '
                  '32^3), so storage error is the lane error to first order'}
for fn_, enc in (('E4M3FN', lambda v: s3quant.encode_vec('E4M3FN', v)[1]),
                 ('E5M2', lambda v: s3quant.encode_vec('E5M2', v)[1]),
                 ('FP16', lambda v: v.astype(np.float16).astype(np.float64))):
    dense = rel_l2(enc(xf), xf)
    skip_only = rel_l2(xskip, xf)
    total = rel_l2(enc(xskip), xf)
    SK[fn_] = {'dense_err': dense, 'skip_only_err': skip_only,
               'total_err': total, 'skip_over_dense': skip_only / dense,
               'total_over_dense': total / dense}
    beat(f"2:4 {fn_}: dense {dense:.4f} skip {skip_only:.4f} ratio {skip_only/dense:.3f}")
res['skip24'] = SK

# ---------- E4M3FN clamp-vs-NaN boundary probe (native cast lanes) ----------
beat("boundary probe")
import torch
def probe_set(vals, dt, dev):
    pv = torch.tensor(vals, dtype=torch.float32, device=dev)
    cast = pv.to(dt)
    return [int(c) for c in cast.view(torch.uint8).cpu().tolist()]
B = {}
e4m3_vals = [448.0, 449.0, 455.0, 460.0, 463.0, 463.9, 464.0, 464.1, 465.0,
             470.0, 480.0, 500.0, 512.0, 576.0, 640.0, 768.0, 1024.0,
             4096.0, 16384.0, 32768.0, 49152.0, 65504.0, 65519.0, 65520.0,
             70000.0, float('inf'), -464.0, -65520.0, -float('inf')]
fnuz_vals = [240.0, 244.0, 247.0, 247.9, 248.0, 248.1, 252.0, 256.0, 300.0,
             448.0, 65520.0, float('inf'), -248.0, -float('inf')]
e5fnuz_vals = [57344.0, 59000.0, 61000.0, 61439.0, 61440.0, 61441.0,
               65520.0, 100000.0, float('inf'), -61440.0, -float('inf')]
for dev in ('cuda', 'cpu'):
    B[dev] = {
        'E4M3FN': dict(zip([str(v) for v in e4m3_vals],
                           probe_set(e4m3_vals, torch.float8_e4m3fn, dev))),
        'E4M3FNUZ': dict(zip([str(v) for v in fnuz_vals],
                             probe_set(fnuz_vals, torch.float8_e4m3fnuz, dev))),
        'E5M2FNUZ': dict(zip([str(v) for v in e5fnuz_vals],
                             probe_set(e5fnuz_vals, torch.float8_e5m2fnuz, dev))),
    }
    beat(f"boundary probe {dev} done")
res['boundary_probe'] = B

with open(os.path.join(OUT, 's3_layer2.json'), 'w') as f:
    json.dump(res, f, indent=1)
for tname, gg in G.items():
    print(tname, {k: round(v['rel_l2'], 4) for k, v in gg.items()
                  if isinstance(v, dict)}, flush=True)
print("SKIP24:", json.dumps({k: SK[k] for k in ('E4M3FN', 'E5M2', 'FP16')}), flush=True)
print("BOUNDARY cuda E4M3FN:", json.dumps(B['cuda']['E4M3FN']), flush=True)
beat("s3 layer2 complete")
