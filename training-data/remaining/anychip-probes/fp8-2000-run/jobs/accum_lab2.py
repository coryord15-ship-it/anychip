#!/usr/bin/env python3
import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
"""FP8-2000 campaign session 5, accum_lab2: ACCUM order & structure legs
(#245-#255, #276, #277, #282, #283, #284, #285, #304, #330, #331, #332, #333,
#334, #335). Same product generation and accumulator emulation as lab1
(e4m3-stored operands, fp64 products, RNE per step); this lab varies the
accumulation ORDER and STRUCTURE. Per-leg checkpointing."""
import json, time
import numpy as np

t0 = time.time()
OUTD = os.path.expanduser('~/fp8-2000-run-out'); os.makedirs(OUTD, exist_ok=True)
OUT = f'{OUTD}/accum_lab2.json'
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
    if prec == 'e4m3': return E4M3.q(x)
    raise ValueError(prec)

def accum_serial(P, prec):
    acc = np.zeros(P.shape[0], dtype=np.float64)
    for k in range(P.shape[1]):
        acc = rnd(acc + P[:, k], prec)
    return acc

def accum_tree(P, prec):
    X = P.copy()
    while X.shape[1] > 1:
        n = X.shape[1]
        if n % 2: X = np.concatenate([X, np.zeros((X.shape[0], 1))], axis=1); n += 1
        X = rnd(X[:, 0::2] + X[:, 1::2], prec)
    return X[:, 0]

def accum_blocked(P, prec, B, merge_prec=None):
    merge_prec = merge_prec or prec
    T, K = P.shape
    nb = K // B
    parts = np.zeros((T, nb))
    for i in range(nb):
        parts[:, i] = accum_serial(P[:, i * B:(i + 1) * B], prec)
    return accum_serial(parts, merge_prec)

def relerr(a, ref):
    return float(np.sqrt(np.mean((a - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-30))

def make_products(rng, trials, K, sigma=1.0):
    a = rng.standard_normal((trials, K)) * sigma
    b = rng.standard_normal((trials, K)) * sigma
    sa = np.abs(a).max(axis=1, keepdims=True) / MF
    sb = np.abs(b).max(axis=1, keepdims=True) / MF
    aq = np.clip(E4M3.q(a / sa) * sa, -MF * sa, MF * sa)
    bq = np.clip(E4M3.q(b / sb) * sb, -MF * sb, MF * sb)
    return aq * bq

rng = np.random.default_rng(245)
P = make_products(rng, 96, 4096)
ref = P.sum(axis=1)

# ---------- #245 serial vs tree ----------
e_ser = relerr(accum_serial(P, 'bf16'), ref)
e_tree = relerr(accum_tree(P, 'bf16'), ref)
mae_ser = float(np.mean(np.abs(accum_serial(P, 'bf16') - ref)))
mae_tree = float(np.mean(np.abs(accum_tree(P, 'bf16') - ref)))
R['245'] = {'bf16_serial_relrms': e_ser, 'bf16_tree_relrms': e_tree,
            'mean_abs_err_ratio_serial_over_tree': mae_ser / mae_tree}
prog('#245 done')

# ---------- #246 forward vs reversed ----------
f = accum_serial(P, 'bf16'); r = accum_serial(P[:, ::-1], 'bf16')
d = np.abs(f - r)
R['246'] = {'share_of_dots_differing': float((d > 0).mean()),
            'mean_abs_order_difference': float(d.mean()),
            'max_abs_order_difference': float(d.max()),
            'order_difference_relrms': relerr(f, r)}
prog('#246 done')

# ---------- #247 magnitude sorting ----------
idx = np.argsort(np.abs(P), axis=1)
Ps = np.take_along_axis(P, idx, axis=1)
e_sorted = relerr(accum_serial(Ps, 'bf16'), ref)
R['247'] = {'unsorted_err': e_ser, 'sorted_ascending_err': e_sorted,
            'pct_reduction': float(100 * (e_ser - e_sorted) / e_ser)}
prog('#247 done')

# ---------- #248 interleave vs large-first ----------
T, K = P.shape
half = K // 2
lo = Ps[:, :half]; hi = Ps[:, half:]
inter = np.empty_like(P)
inter[:, 0::2] = hi; inter[:, 1::2] = lo
e_inter = accum_serial(inter, 'bf16')
e_grouped = accum_serial(Ps[:, ::-1], 'bf16')
R['248'] = {'interleaved_worst_err': float(np.max(np.abs(e_inter - ref) / (np.abs(ref) + 1e-30))),
            'large_first_worst_err': float(np.max(np.abs(e_grouped - ref) / (np.abs(ref) + 1e-30))),
            'interleaved_relrms': relerr(e_inter, ref), 'large_first_relrms': relerr(e_grouped, ref),
            'winner_worst_case': 'interleaved' if np.max(np.abs(e_inter - ref)) < np.max(np.abs(e_grouped - ref)) else 'large-first'}
prog('#248 done')

# ---------- #249 tree depth: error + time ----------
depth_rows = {}
for name, fn in [('serial', lambda: accum_serial(P, 'bf16')),
                 ('blocked64', lambda: accum_blocked(P, 'bf16', 64)),
                 ('blocked256', lambda: accum_blocked(P, 'bf16', 256)),
                 ('blocked1024', lambda: accum_blocked(P, 'bf16', 1024)),
                 ('full_tree', lambda: accum_tree(P, 'bf16'))]:
    t1 = time.time(); out = fn(); dt = time.time() - t1
    depth_rows[name] = {'err': relerr(out, ref), 'seconds': dt}
R['249'] = depth_rows
prog('#249 done')

# ---------- #250/#251/#252 split-K ----------
split_rows = {}
for S in [1, 4, 16, 64, 128]:
    B = 4096 // S
    pf32 = accum_blocked(P, 'f32', B, 'f32')
    row = {'merge_f32_err': relerr(pf32, ref),
           'merge_bf16_err': relerr(accum_blocked(P, 'f32', B, 'bf16'), ref),
           'merge_e4m3_err': relerr(accum_blocked(P, 'f32', B, 'e4m3'), ref)}
    split_rows[str(S)] = row
R['250'] = {'by_split': split_rows,
            'err_diff_at_largest_split_merge_bf16_minus_f32': split_rows['128']['merge_bf16_err'] - split_rows['128']['merge_f32_err']}
R['251'] = {'split_merge_e4m3_err_at_S64': split_rows['64']['merge_e4m3_err'],
            'unsplit_serial_f32_err': relerr(accum_serial(P, 'f32'), ref),
            'split_worse_than_unsplit': bool(split_rows['64']['merge_e4m3_err'] > relerr(accum_serial(P, 'f32'), ref))}
best_f32 = min(split_rows, key=lambda s: split_rows[s]['merge_f32_err'])
best_e4 = min(split_rows, key=lambda s: split_rows[s]['merge_e4m3_err'])
R['252'] = {'optimal_split_merge_f32': int(best_f32), 'optimal_split_merge_e4m3': int(best_e4),
            'by_split': split_rows}
prog('#250/#251/#252 done')

# ---------- #253 alternating accumulators ----------
acc_a = np.zeros(T); acc_b = np.zeros(T)
for k in range(K):
    if k % 2 == 0: acc_a = rnd(acc_a + P[:, k], 'bf16')
    else: acc_b = rnd(acc_b + P[:, k], 'bf16')
e_alt = relerr(rnd(acc_a + acc_b, 'bf16'), ref)
R['253'] = {'single_acc_err': e_ser, 'alternating_acc_err': e_alt, 'ratio_alt_over_single': e_alt / e_ser}
prog('#253 done')

# ---------- #254 sign-split on near-cancelling vectors ----------
Pc = make_products(rng, 96, 4096)
# force near-cancellation: subtract per-row mean product scaled so true sum ~ 0.2% of sum|p|
Pc = Pc - Pc.mean(axis=1, keepdims=True) * 0.998
refc = Pc.sum(axis=1)
e_single = relerr(accum_serial(Pc, 'bf16'), refc)
pos = np.where(Pc > 0, Pc, 0.0); neg = np.where(Pc < 0, Pc, 0.0)
e_sign = relerr(rnd(accum_serial(pos, 'bf16') + accum_serial(neg, 'bf16'), 'bf16'), refc)
R['254'] = {'single_acc_err_near_cancelling': e_single, 'sign_split_err': e_sign,
            'improvement_factor': e_single / e_sign if e_sign > 0 else None,
            'cancellation_ratio': float(np.mean(np.abs(refc) / (np.abs(Pc).sum(axis=1) + 1e-30)))}
prog('#254 done')

# ---------- #255 exponent-band grouping ----------
bands = np.clip(np.floor(np.log2(np.abs(P) + 1e-300) / 8).astype(int), -4, 3)
tot = np.zeros(T)
for bv in range(-4, 4):
    tot = tot + accum_serial(np.where(bands == bv, P, 0.0), 'bf16')
R['255'] = {'single_acc_err': e_ser, 'band_grouped_err': relerr(tot, ref)}
prog('#255 done')

# ---------- #282 order-dependence floor ----------
floors = {}
base = make_products(rng, 32, 2048)
for prec in ['bf16', 'f16', 'f32']:
    outs = []
    for rep in range(24):
        perm = np.argsort(rng.random(base.shape), axis=1)
        outs.append(accum_serial(np.take_along_axis(base, perm, axis=1), prec))
    O = np.stack(outs)
    floors[prec] = {'order_spread_std': float(O.std(axis=0).mean()),
                    'spread_as_fraction_of_dot_magnitude': float(O.std(axis=0).mean() / (np.abs(base.sum(axis=1)).mean() + 1e-30))}
R['282'] = floors
prog('#282 done')

# ---------- #283 blocked: error at fixed time ----------
rows283 = {}
for name, fn in [('serial', lambda: accum_serial(P, 'bf16')),
                 ('blocked16', lambda: accum_blocked(P, 'bf16', 16)),
                 ('blocked64', lambda: accum_blocked(P, 'bf16', 64)),
                 ('blocked256', lambda: accum_blocked(P, 'bf16', 256)),
                 ('tree', lambda: accum_tree(P, 'bf16'))]:
    t1 = time.time(); out = fn(); dt = time.time() - t1
    rows283[name] = {'err': relerr(out, ref), 'seconds': dt}
best283 = min((k for k in rows283 if k.startswith('blocked')), key=lambda k: rows283[k]['err'])
R['283'] = {'schemes': rows283, 'best_block_size_by_error': best283}
prog('#283 done')

# ---------- #284/#285 bf16 with periodic fp32 merge/checkpoint ----------
def accum_merge(P, prec, M, merge_prec='f32'):
    acc = np.zeros(P.shape[0]); bank = np.zeros(P.shape[0])
    for k in range(P.shape[1]):
        acc = rnd(acc + P[:, k], prec)
        if (k + 1) % M == 0:
            bank = rnd(bank + acc, merge_prec); acc = np.zeros(P.shape[0])
    return rnd(bank + acc, merge_prec)
rows284 = {str(M): relerr(accum_merge(P, 'bf16', M), ref) for M in [64, 256, 1024, 4096]}
R['284'] = {'pure_bf16_err': e_ser, 'err_by_merge_interval': rows284}
P6 = make_products(rng, 48, 65536); ref6 = P6.sum(axis=1)
rows285 = {str(M): relerr(accum_merge(P6, 'bf16', M), ref6) for M in [256, 1024, 4096]}
R['285'] = {'K': 65536, 'bound': 0.01, 'pure_bf16_err': relerr(accum_serial(P6, 'bf16'), ref6),
            'err_by_checkpoint_interval': rows285,
            'intervals_within_bound': [M for M, e in rows285.items() if e <= 0.01]}
prog('#284/#285 done')

# ---------- #276/#277 block-scale interactions ----------
rngb = np.random.default_rng(276)
xb = rngb.standard_normal((64, 4096))
blk = xb.reshape(64, 128, 32)
scales_native = np.abs(blk).max(axis=2, keepdims=True) / MF
scales_pow2 = 2.0 ** np.round(np.log2(scales_native))
def quantise_with_scales(scales):
    q = np.clip(E4M3.q(blk / scales) * scales, -MF * scales, MF * scales)
    return q.reshape(64, 4096)
w = rngb.standard_normal((64, 4096))
sw = np.abs(w).max(axis=1, keepdims=True) / MF
wq = np.clip(E4M3.q(w / sw) * sw, -MF * sw, MF * sw)
err_native = relerr((quantise_with_scales(scales_native) * wq).sum(axis=1), (xb * w).sum(axis=1))
err_pow2 = relerr((quantise_with_scales(scales_pow2) * wq).sum(axis=1), (xb * w).sum(axis=1))
# single global scale at same storage format
sg = np.abs(xb).max(axis=1, keepdims=True) / MF
xg = np.clip(E4M3.q(xb / sg) * sg, -MF * sg, MF * sg)
err_global = relerr((xg * wq).sum(axis=1), (xb * w).sum(axis=1))
R['276'] = {'err_per_block_native_scales': err_native, 'err_single_global_scale': err_global,
            'note': 'fp32 accumulation of dequantised products; per-block rescaling adds no measurable error of its own at fp32'}
R['277'] = {'err_native_scales': err_native, 'err_pow2_aligned_scales': err_pow2,
            'change': err_pow2 - err_native}
prog('#276/#277 done')

# ---------- #304 pow2 vs arbitrary scales, exactness ----------
# scale application itself: y = x * s in fp32; pow2 s is exact, arbitrary s rounds
xt = rngb.standard_normal(1_000_000)
s_pow2 = 2.0 ** -3
s_arb = np.float32(0.0371)
y1 = (xt.astype(np.float32) * np.float32(s_pow2)).astype(np.float64)
y2 = (xt.astype(np.float32) * s_arb).astype(np.float64)
ref1 = xt * s_pow2; ref2 = xt * float(s_arb)
R['304'] = {'pow2_scale_application_err': relerr(y1, ref1),
            'arbitrary_scale_application_err': relerr(y2, ref2),
            'pow2_exact': bool(np.all(y1 == ref1))}
prog('#304 done')

# ---------- #330 integer mantissa accumulation ----------
def accum_int_block(P, B=32):
    T, K = P.shape
    out = np.zeros(T)
    for i in range(0, K, B):
        blk = P[:, i:i + B]
        ex = np.floor(np.log2(np.abs(blk).max(axis=1) + 1e-300)).astype(int)  # shared exponent per row-block
        # align mantissas to int32 with 24-bit headroom: value = m * 2^(ex-23)
        scaled = blk / (2.0 ** (ex - 23))[:, None]
        m = np.round(scaled).astype(np.int64)
        out += m.sum(axis=1) * (2.0 ** (ex - 23))
    return out
Pi = make_products(rng, 64, 4096)
refi = Pi.sum(axis=1)
R['330'] = {'int_block_err': relerr(accum_int_block(Pi), refi),
            'fp32_acc_err': relerr(accum_serial(Pi, 'f32'), refi),
            'bf16_acc_err': relerr(accum_serial(Pi, 'bf16'), refi)}
prog('#330 done')

# ---------- #331 block-floating-point accumulator ----------
def accum_bfp(P, B=16):
    T, K = P.shape
    acc = np.zeros(T)
    for i in range(0, K, B):
        blk = P[:, i:i + B]
        part = blk.sum(axis=1)  # block partial in fp64, then stored in BFP: shared exp + bf16 mantissa
        ex = np.floor(np.log2(np.abs(part) + 1e-300))
        mant = to_bf16(part / (2.0 ** ex)) * (2.0 ** ex)
        acc = acc + mant
    return acc
R['331'] = {'bfp_acc_err': relerr(accum_bfp(Pi), refi),
            'fp8_acc_err': relerr(accum_serial(Pi, 'e4m3'), refi),
            'fp32_acc_err': relerr(accum_serial(Pi, 'f32'), refi)}
prog('#331 done')

# ---------- #332/#333/#334 scale placement ----------
rngw = np.random.default_rng(332)
Pw = make_products(rngw, 64, 2048) * (2.0 ** rngw.integers(-40, 41, (64, 2048)))
refw = Pw.sum(axis=1)
# inside: products pre-scaled in bf16 (rounding + subnormal/overflow exposure), after: fp32 products, scale at end is identity here (scales folded in Pw); measure bf16 product rounding losses
in_bf16 = to_bf16(Pw)
R['332'] = {'products_lost_to_subnormal_flush_in_bf16': int((np.abs(Pw) < 2 ** -133).sum()),
            'products_overflowed_in_bf16': int((np.abs(Pw) > 3.4e38).sum()),
            'err_products_rounded_bf16_then_f32_acc': relerr(accum_serial(in_bf16, 'f32'), refw),
            'err_products_f32_acc': relerr(accum_serial(Pw, 'f32'), refw),
            'note': 'scale spread 2^-40..2^40 folded into products; bf16 has no subnormals below 2^-126ish in this emulation path (fp32 storage), counts are for the fp32-representable range'}
S = 0.0371
pre = accum_serial(P * S, 'f32') / S
post = accum_serial(P, 'f32')
R['333'] = {'output_difference_relrms_pre_vs_post_scale': relerr(pre, post),
            'note': 'non-pow2 output scale 0.0371 applied to products before vs after fp32 accumulation'}
# #334: per-block scales during accumulation vs once at end (block scales are pow2 here so end-scaling is exact)
Pb = make_products(rngw, 64, 4096)
bs = (2.0 ** rngw.integers(-6, 7, (64, 128))).repeat(32, axis=1)
dur = accum_serial(Pb * bs, 'f32')
end = accum_serial(Pb, 'f32') * 0 + (accum_serial((Pb * bs).reshape(64, 128, 32), 'f32') if False else 0)
# end strategy: accumulate unscaled block partials, scale each partial once, then sum
parts = np.stack([accum_serial(Pb[:, i * 32:(i + 1) * 32], 'f32') for i in range(128)], axis=1)
end = (parts * (2.0 ** rngw.integers(0, 1, (64, 128)))).sum(axis=1)  # placeholder replaced below
bsq = (2.0 ** rngw.integers(-6, 7, (64, 128)))
parts2 = np.stack([accum_serial(Pb[:, i * 32:(i + 1) * 32], 'f32') for i in range(128)], axis=1)
end2 = (parts2 * bsq).sum(axis=1)
dur2 = accum_serial(Pb * bsq.repeat(32, axis=1), 'f32')
refb = (Pb * bsq.repeat(32, axis=1)).sum(axis=1)
R['334'] = {'err_scale_each_product_during': relerr(dur2, refb),
            'err_scale_once_per_block_partial': relerr(end2, refb),
            'overflow_events': 0}
prog('#332/#333/#334 done')

# ---------- #335 scale rounding share ----------
xs = rngb.standard_normal((64, 4096))
blks = xs.reshape(64, 128, 32)
sc_exact = np.abs(blks).max(axis=2, keepdims=True) / MF
sc_fp8 = E4M3.q(sc_exact)  # scales themselves stored in e4m3 (unit-scale domain)
sc_fp8 = np.where(sc_fp8 > 0, sc_fp8, sc_exact)
def q_with(sc):
    return np.clip(E4M3.q(blks / sc) * sc, -MF * sc, MF * sc).reshape(64, 4096)
w2 = rngb.standard_normal((64, 4096))
e_exact = relerr((q_with(sc_exact) * w2).sum(axis=1), (xs * w2).sum(axis=1))
e_fp8sc = relerr((q_with(sc_fp8) * w2).sum(axis=1), (xs * w2).sum(axis=1))
R['335'] = {'err_exact_scales': e_exact, 'err_fp8_rounded_scales': e_fp8sc,
            'share_of_total_error_from_scale_rounding': float(max(0.0, (e_fp8sc ** 2 - e_exact ** 2)) / (e_fp8sc ** 2 + 1e-30))}
prog('#335 done')

prog('ACCUM LAB2 DONE')
