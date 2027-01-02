#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 session 6, edge_tensor: #422/#423 cast census over the real Glimmer
HF checkpoint (streamed), #412/#413 on the captured real router logits,
#383 flush-point comparison on two real Glimmer weight matrices.
Per-leg / per-shard checkpointing to ~/fp8-2000-run-out/edge_tensor.json."""
import json, time, struct, glob
import numpy as np

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/edge_tensor.json'
R = {}
if os.path.exists(OUT):
    try: R = json.load(open(OUT))
    except Exception: R = {}
def prog(m):
    print(f'[{time.time()-t0:7.1f}s] {m}', flush=True)
    try:
        with open(OUT, 'w') as f: json.dump(R, f, indent=1, default=float)
    except Exception as e: print('checkpoint failed:', e, flush=True)
def done(n): return str(n) in R

GLIMMER_DIR = '/mnt/nvme-stage/models/glimmer-1.5-hf'
E4MAX, E4TOPMID, E4MINNORM, E4DMIN = 448.0, 464.0, 2.0**-6, 2.0**-9
E5MAX, E5TOPMID, E5MINNORM, E5DMIN = 57344.0, 61440.0, 2.0**-14, 2.0**-16

def e4m3fn_quantize(x):
    """Embedded e4m3fn quantiser (saturating, RNE) mirroring harness/fp8bulk
    semantics (verified against fp8ref in session 2). Returns dequantised values."""
    x = np.asarray(x, dtype=np.float64)
    # positive finite values in code order
    vals = []
    for c in range(128):
        e = (c >> 3) & 0xF; m = c & 7
        if e == 15:
            if m == 7: continue
            vals.append((1.0 + m / 8) * 2.0 ** 8)
        elif e == 0: vals.append((m / 8) * 2.0 ** -6)
        else: vals.append((1.0 + m / 8) * 2.0 ** (e - 7))
    vals = np.array(vals)
    ax = np.abs(x)
    idx = np.searchsorted(vals, ax, side='left')
    idx = np.clip(idx, 1, len(vals) - 1)
    lo = vals[idx - 1]; hi = vals[idx]
    dlo = ax - lo; dhi = hi - ax
    # tie-to-even: table index == code, and code parity == mantissa-field parity,
    # so at a tie the neighbour with the EVEN index wins -> hi when idx is even.
    use_hi = (dhi < dlo) | ((dhi == dlo) & ((idx % 2) == 0))
    out = np.where(use_hi, hi, lo)
    out = np.where(ax > 464.0, 448.0, out)
    return np.copysign(out, x)

def ttype(name):
    n = name.lower()
    if 'embed' in n or 'lm_head' in n or 'output' in n: return 'embed_head'
    if 'norm' in n: return 'norm'
    if any(k in n for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'qkv', 'attn')): return 'attn'
    if any(k in n for k in ('gate', 'up_proj', 'down_proj', 'mlp', 'ffn')): return 'ffn'
    if 'expert' in n or 'moe' in n or 'router' in n: return 'moe'
    return 'other'

def stream_tensor(path, meta, base):
    """Yield float32 chunks of one safetensors tensor."""
    b0, b1 = meta['data_offsets']; dt = meta['dtype']
    n = (b1 - b0) // {'BF16': 2, 'F16': 2, 'F32': 4}[dt]
    CH = 1 << 25
    with open(path, 'rb') as f:
        left = n; off = base + b0
        while left > 0:
            m = min(CH, left)
            f.seek(off)
            raw = f.read(m * {'BF16': 2, 'F16': 2, 'F32': 4}[dt])
            if dt == 'BF16':
                u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
                arr = (u << 16).view(np.float32)
            elif dt == 'F16':
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=np.float32)
            yield np.ascontiguousarray(arr, dtype=np.float32)
            off += len(raw); left -= m

# ---------------- #422 / #423 census ----------------
if not (done(422) and done(423)):
    shards = sorted(glob.glob(os.path.join(GLIMMER_DIR, 'model-*.safetensors'))) or \
             sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors')))
    prog(f'{len(shards)} glimmer shards')
    per_tensor = R.get('census_per_tensor', {})
    for si, sp in enumerate(shards):
        with open(sp, 'rb') as f:
            hlen = struct.unpack('<Q', f.read(8))[0]
            header = json.loads(f.read(hlen)); base = 8 + hlen
        for name, meta in header.items():
            if name == '__metadata__' or name in per_tensor: continue
            cnt = {'n': 0, 'amax': 0.0, 'e4_sat': 0, 'e4_torchnan': 0, 'e4_sub': 0, 'e4_flush0': 0,
                   'e5_sat': 0, 'e5_inf': 0, 'e5_sub': 0, 'e5_flush0': 0}
            for arr in stream_tensor(sp, meta, base):
                a = np.abs(arr.astype(np.float64))
                cnt['n'] += int(a.size)
                cnt['amax'] = max(cnt['amax'], float(a.max()) if a.size else 0.0)
                cnt['e4_sat'] += int((a > E4TOPMID).sum())          # saturating semantics: pinned at max code
                cnt['e4_torchnan'] += int((a > E4TOPMID).sum())     # torch semantics: these become NaN (same set)
                cnt['e4_sub'] += int(((a >= E4DMIN / 2) & (a < E4MINNORM)).sum())
                cnt['e4_flush0'] += int(((a > 0) & (a < E4DMIN / 2)).sum())
                cnt['e5_sat'] += int((a > E5TOPMID).sum())
                cnt['e5_inf'] += int((a > E5TOPMID).sum())
                cnt['e5_sub'] += int(((a >= E5DMIN / 2) & (a < E5MINNORM)).sum())
                cnt['e5_flush0'] += int(((a > 0) & (a < E5DMIN / 2)).sum())
            per_tensor[name] = cnt
            R['census_per_tensor'] = per_tensor
            prog(f'census {name} n={cnt["n"]} amax={cnt["amax"]:.4g} e4_sat={cnt["e4_sat"]}')
        prog(f'shard {si+1}/{len(shards)} done')
    tot = {'n': 0, 'e4_sat': 0, 'e4_sub': 0, 'e4_flush0': 0, 'e5_sat': 0, 'e5_sub': 0, 'e5_flush0': 0}
    by_type = {}
    worst = []
    for name, c in per_tensor.items():
        for k in tot: tot[k] += c[k if k != 'n' else 'n'] if k in c else c.get(k, 0)
        tt = ttype(name)
        bt = by_type.setdefault(tt, {'n': 0, 'e4_sat': 0, 'e5_sat': 0, 'tensors': 0})
        bt['n'] += c['n']; bt['e4_sat'] += c['e4_sat']; bt['e5_sat'] += c['e5_sat']; bt['tensors'] += 1
        worst.append((c['e4_sat'] / max(c['n'], 1), name, c['amax']))
    worst.sort(reverse=True)
    R['422'] = {'total_values': int(tot['n']),
                'e4m3fn_share_above_top_midpoint': tot['e4_sat'] / tot['n'],
                'e4m3fn_subnormal_share': tot['e4_sub'] / tot['n'],
                'e4m3fn_flush_to_zero_share': tot['e4_flush0'] / tot['n'],
                'e5m2_share_above_top_midpoint': tot['e5_sat'] / tot['n'],
                'e5m2_subnormal_share': tot['e5_sub'] / tot['n'],
                'note': 'raw cast at scale 1.0 over the full Glimmer BF16 checkpoint; above-top-midpoint values saturate under saturating semantics and become NaN under torch e4m3fn semantics (same set of values)'}
    R['423'] = {'by_type': {k: {'tensors': v['tensors'], 'values': int(v['n']),
                                'e4m3fn_saturation_rate': v['e4_sat'] / max(v['n'], 1),
                                'e5m2_saturation_rate': v['e5_sat'] / max(v['n'], 1)} for k, v in by_type.items()},
                'worst_tensors_by_e4_saturation': [(float(r), n, float(a)) for r, n, a in worst[:8]]}
    prog(f"#422 total={tot['n']} e4sat_share={R['422']['e4m3fn_share_above_top_midpoint']:.3e}")
    prog(f"#423 by_type={R['423']['by_type']}")

# ---------------- #412 / #413 router logits ----------------
LP = os.path.join(OUTD, 'actq_l24_full_ffn_moe_logits-24.f32')
if os.path.exists(LP) and not done(412):
    raw = np.fromfile(LP, dtype=np.float32)
    E = 256
    assert raw.size % E == 0, f'logits size {raw.size} not divisible by {E}'
    L = raw.reshape(-1, E).astype(np.float64)
    T = L.shape[0]
    q = e4m3fn_quantize(L)
    ties_top16 = 0; tie_rows = 0; sel_diff = 0; sel_diff_rows = 0
    load32 = np.zeros(E); load8 = np.zeros(E)
    for t in range(T):
        row = L[t]
        srt = np.sort(row)[::-1]
        band = srt[:16]
        if np.unique(band).size < 16: ties_top16 += int(16 - np.unique(band).size); tie_rows += 1
        top32 = set(np.argsort(-row, kind='stable')[:8].tolist()); load32[list(top32)] += 1
        if q is not None:
            top8 = set(np.argsort(-q[t], kind='stable')[:8].tolist()); load8[list(top8)] += 1
            d = len(top32.symmetric_difference(top8)) // 2
            sel_diff += d; sel_diff_rows += int(d > 0)
    res = {'tokens': int(T), 'experts': E, 'rows_with_exact_tie_in_top16': int(tie_rows),
           'total_tied_slots_in_top16': int(ties_top16)}
    if q is not None:
        res.update({'fp8_top8_selection_differences_total': int(sel_diff),
                    'fp8_top8_selection_differences_per_token': float(sel_diff / T),
                    'rows_with_any_selection_difference': int(sel_diff_rows),
                    'expert_load_max_abs_change': float(np.abs(load8 - load32).max()),
                    'expert_load_total_variation': float(0.5 * np.abs(load8 - load32).sum() / (8 * T))})
    R['412'] = {**res, 'part': 'tie census on the real captured logits'}
    R['413'] = {**res, 'part': 'top-8 selection + load shift under e4m3fn-quantised logits, index-order tie-breaking'}
    prog(f"#412/#413 {res}")
elif not os.path.exists(LP):
    prog('logits file missing; 412/413 skipped')

# ---------------- #383 flush points on real Glimmer matrices ----------------
if not done(383):
    shards = sorted(glob.glob(os.path.join(GLIMMER_DIR, 'model-*.safetensors'))) or \
             sorted(glob.glob(os.path.join(GLIMMER_DIR, '*.safetensors')))
    def load_tensor(want_suffix):
        for sp in shards:
            with open(sp, 'rb') as f:
                hlen = struct.unpack('<Q', f.read(8))[0]
                header = json.loads(f.read(hlen)); base = 8 + hlen
            for name, meta in header.items():
                if name.endswith(want_suffix):
                    arr = np.concatenate(list(stream_tensor(sp, meta, base)))
                    shp = meta['shape']
                    return name, arr.reshape(shp).astype(np.float64)
        return None, None
    nA, A = load_tensor('layers.12.mlp.gate_proj.weight')
    nB, Bm = load_tensor('layers.12.mlp.down_proj.weight')
    if A is None or Bm is None:
        # fall back: any two same-inner-dim matrices
        prog(f'layer-12 pair not found (A={nA}, B={nB}); 383 recorded as construction-blocked')
        R['383'] = {'blocked_reason': 'named layer-12 gate/down matrices not present under expected names'}
    else:
        H = A.shape[1]; assert Bm.shape[0] == H, (A.shape, Bm.shape)
        A = A[:512, :]; B = Bm[:, :512]     # (512,H) x (H,512)
        qa = e4m3fn_quantize(A); qb = e4m3fn_quantize(B)
        ref = qa @ qb
        # flush inputs: zero the subnormal codes of the quantised operands, then fp64 dot
        fa = qa.copy(); fb = qb.copy()
        fa[(np.abs(fa) > 0) & (np.abs(fa) < E4MINNORM)] = 0.0
        fb[(np.abs(fb) > 0) & (np.abs(fb) < E4MINNORM)] = 0.0
        out_fi = fa @ fb
        # flush products: fp64 dot with per-product flush below min normal
        acc = np.zeros((512, 512))
        KB = 32
        for k0 in range(0, H, KB):
            p = qa[:, k0:k0 + KB, None] * qb[None, k0:k0 + KB, :]
            p[np.abs(p) < E4MINNORM] = 0.0
            acc += p.sum(axis=1)
        def relrms(o): return float(np.sqrt(np.mean((o - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        R['383'] = {'tensors': [nA, nB], 'shapes': [list(A.shape), list(B.shape)],
                    'subnormal_share_A': float(((np.abs(qa) > 0) & (np.abs(qa) < E4MINNORM)).mean()),
                    'subnormal_share_B': float(((np.abs(qb) > 0) & (np.abs(qb) < E4MINNORM)).mean()),
                    'flush_inputs_relrms_vs_unflushed': relrms(out_fi),
                    'flush_products_relrms_vs_unflushed': relrms(acc),
                    'note': 'reference is the fp64 product of the e4m3fn-quantised operands; flush threshold = e4m3fn min normal 2^-6'}
        prog(f"#383 {R['383']}")

prog('EDGE TENSOR DONE')
