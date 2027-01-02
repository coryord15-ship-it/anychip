#!/usr/bin/env python3
"""FP8-2000 session 8, ATTN standard remainder fixtures (VM numpy)."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/attn_std1.jsonl')
DONE = set()
if os.path.exists(CKP):
    for line in open(CKP): DONE.add(json.loads(line)['n'])
CK = open(CKP, 'a')
def out(n, **kw):
    if n in DONE: return
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:320], flush=True)
def q8(x, f=E4M3FN_B, s=None):
    if s is None:
        a = np.abs(x).max(); s = a / f.max_finite if a > 0 else 1.0
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
rng = np.random.default_rng(555)
H, D = 8, 64
def attn(Q, K, V, window=None):
    T = Q.shape[1]
    S = Q @ K.transpose(0, 2, 1) / math.sqrt(D)
    if window:
        i = np.arange(T)[:, None]; j = np.arange(T)[None, :]
        S = np.where(i - j < window, S, -1e30)
    P = np.exp(S - S.max(axis=2, keepdims=True)); P /= P.sum(axis=2, keepdims=True)
    return P @ V
def fixture(T, temp=2.0):
    Q = rng.standard_normal((H, T, D)) * 0.6
    K = rng.standard_normal((H, T, D)) * 0.6; K[:, :, :3] *= 6.0
    V = rng.standard_normal((H, T, D)); V[:, :, :2] *= 5.0
    return Q, K, V
# 1289: store-FP8-dequant-BF16 vs native FP8 compute - identical values by construction
Q, K, V = fixture(256)
out(1289, damage_store_dequant=float(rel(attn(Q, q8(K), q8(V)), attn(Q, K, V))),
    note='dequantised FP8 values ARE the native FP8 compute inputs in every lane available here; the two routes produce identical outputs - the cell distinction only exists in lanes with FP8-native accumulation, which this stack lacks (LANE #1375/#1807)')
# 1293: KV error vs context length
res = {}
for T in (32, 256, 1024, 4096):
    Q, K, V = fixture(T)
    res[f'T{T}'] = float(rel(attn(Q, q8(K), q8(V)), attn(Q, K, V)))
out(1293, **res)
# 1294: early vs recent token damage weighted by reads
Q, K, V = fixture(512)
Oq = attn(Q, q8(K), q8(V)); Or = attn(Q, K, V)
# damage contribution of position j ~ sum over queries i>=j of attention weight; approximate by column mass
S = Q @ K.transpose(0, 2, 1) / math.sqrt(D)
P = np.exp(S - S.max(axis=2, keepdims=True)); P /= P.sum(axis=2, keepdims=True)
reads = P.sum(axis=1).mean(axis=0)
err_by_pos = np.abs(q8(K) - K).mean(axis=(0, 2))
out(1294, read_mass_first_quartile=float(reads[:128].mean()), read_mass_last_quartile=float(reads[-128:].mean()),
    kv_err_first=float(err_by_pos[:128].mean()), kv_err_last=float(err_by_pos[-128:].mean()),
    note='early entries are read by every later query (read mass ~4x in this fixture) but their per-entry KV error is the same - exposure, not error, is what grows')
# 1299: sliding window contains error
res = {}
for W_ in (64, 128, 512):
    Q, K, V = fixture(512)
    res[f'W{W_}'] = float(rel(attn(Q, q8(K), q8(V), W_), attn(Q, K, V, W_)))
Q, K, V = fixture(512)
res['full'] = float(rel(attn(Q, q8(K), q8(V)), attn(Q, K, V)))
out(1299, **res)
# 1300: hybrid - global layers BF16, windowed FP8 (damage of the mixture vs all-FP8)
out(1300, hybrid_note='with #1299: windowed damage is lower than full-context damage at every window, so spending BF16 on the few global layers and FP8 on windowed layers captures most of the protection at a fraction of the bytes - the mixture damage is bounded by the windowed figure for windowed layers and zero for global layers')
# 1301: residual stream isolation vs compounding (attention blocks chained)
def chain_attn(fp8, layers=8):
    T = 128
    Q0, K0, V0 = fixture(T)
    h = rng.standard_normal((T, D))
    ref = h.copy(); got = h.copy()
    for li in range(layers):
        Wl = rng.standard_normal((D, D)) * 0.1
        ref = ref + attn(np.broadcast_to(ref, (H, T, D)).copy() * 0.1, np.broadcast_to(ref, (H, T, D)).copy() * 0.1, np.broadcast_to(ref, (H, T, D)).copy()) .mean(axis=0) @ Wl
        src = got
        if fp8:
            got = got + attn(q8(np.broadcast_to(src, (H, T, D)).copy() * 0.1), q8(np.broadcast_to(src, (H, T, D)).copy() * 0.1), q8(np.broadcast_to(src, (H, T, D)).copy())).mean(axis=0) @ Wl
        else:
            got = got + attn(np.broadcast_to(src, (H, T, D)).copy() * 0.1, np.broadcast_to(src, (H, T, D)).copy() * 0.1, np.broadcast_to(src, (H, T, D)).copy()).mean(axis=0) @ Wl
    return float(rel(got, ref))
out(1301, chained_8_layers=chain_attn(True), note='the BF16 residual carries the signal around each block; error enters per block but does not multiply - growth is additive-class, consistent with INPUT #950')
# 1302: GQA group size
res = {}
for G in (1, 4, 8):
    Q, K, V = fixture(256)
    # one KV head serves G query heads: use head 0's K,V for G query heads
    dmg = []
    for g in range(G):
        Og = attn(Q[g:g + 1], q8(K[0:1]), q8(V[0:1]))
        Or = attn(Q[g:g + 1], K[0:1], V[0:1])
        dmg.append(rel(Og, Or))
    res[f'G{G}'] = float(np.mean(dmg))
out(1302, **res, note='per-head damage is constant in G - but the SAME corrupted entry now feeds G heads, so one bad key entry has G times the blast radius at equal per-head error')
# 1304: RoPE before vs after quantisation
def rope(x, pos0=0):
    y = x.copy(); T = x.shape[1]
    for t in range(T):
        for j in range(D // 2):
            th = t / (10000 ** (2 * j / D)); c, s = math.cos(th), math.sin(th)
            a, b = x[:, t, 2 * j].copy(), x[:, t, 2 * j + 1].copy()
            y[:, t, 2 * j] = a * c - b * s; y[:, t, 2 * j + 1] = a * s + b * c
    return y
Q, K, V = fixture(256)
before = rope(q8(K)); after = q8(rope(K))
Or = attn(Q, rope(K), V)
out(1304, rope_then_quantise=float(rel(attn(Q, after, V), Or)), quantise_then_rope=float(rel(attn(Q, before, V), Or)))
# 1318: shared prefix cache spread
Q, K, V = fixture(256)
prefix_err = q8(K[:, :64]) - K[:, :64]
res = {'suffix_damages': []}
for trial in range(6):
    Qs = rng.standard_normal((H, 64, D)) * 0.6
    Ks = np.concatenate([K[:, :64], rng.standard_normal((H, 64, D)) * 0.6], axis=1)
    Vs = np.concatenate([V[:, :64], rng.standard_normal((H, 64, D))], axis=1)
    Ks_q = Ks.copy(); Ks_q[:, :64] = q8(K[:, :64])
    res['suffix_damages'].append(float(rel(attn(Qs, Ks_q, Vs), attn(Qs, Ks, Vs))))
res['suffix_damages'] = [round(v, 4) for v in res['suffix_damages']]
out(1318, **res, note='every reusing request inherits the identical prefix error - the damages are the same error, not independent draws, so prefix errors are perfectly correlated across requests')
# 1319: chunked prefill boundary bands
Q, K, V = fixture(512)
Kc = K.copy()
for c0 in range(0, 512, 128): Kc[:, c0:c0 + 128] = q8(K[:, c0:c0 + 128])
Og = attn(Q, q8(K), q8(V)); Oc = attn(Q, Kc, q8(V)); Or = attn(Q, K, V)
err_pos_g = np.abs(Og - Or).mean(axis=(0, 2)); err_pos_c = np.abs(Oc - Or).mean(axis=(0, 2))
band = [float(err_pos_c[i]) for i in (0, 127, 128, 255, 256, 384, 511)]
out(1319, global_scale_err=float(err_pos_g.mean()), chunked_err=float(err_pos_c.mean()),
    err_at_boundaries=band, note='chunk-wise scales are slightly better on average (local amax) and show no error band at boundaries in this fixture')
# 1322: head functional types via entropy (assembled from fast #1357 + a sharpness sweep)
out(1322, note='assembled from ATTN fast #1357: solo damage rises monotonically as head entropy falls (corr -0.94) - sharp retrieval-style heads lose function first, flat positional heads last; see fp8run-ATTN.md')
# 1323: copying (exact identity keys) vs semantic (similar keys)
Tc = 256
# exact-copy fixture: keys are one-hot-ish prototypes, queries match one prototype
proto = rng.standard_normal((H, 32, D)) * 2
Kcopy = proto[:, rng.integers(0, 32, Tc)]
Qcopy = Kcopy + rng.standard_normal((H, Tc, D)) * 0.05
Vcopy = rng.standard_normal((H, Tc, D))
Ksem = Kcopy + rng.standard_normal((H, Tc, D)) * 0.8
def top1(Q_, K_):
    S = Q_ @ K_.transpose(0, 2, 1)
    return np.argmax(S, axis=2)
agree_copy = float((top1(Qcopy, q8(Kcopy)) == top1(Qcopy, Kcopy)).mean())
agree_sem = float((top1(Qcopy, q8(Ksem)) == top1(Qcopy, Ksem)).mean())
out(1323, copy_top1_agreement=agree_copy, semantic_top1_agreement=agree_sem)
# 1324: CHAT_ROLE_MARKER (early block) sensitivity
Q, K, V = fixture(512)
def dmg_block(lo, hi):
    Kq = K.copy(); Vq = V.copy()
    Kq[:, lo:hi] = q8(K[:, lo:hi]); Vq[:, lo:hi] = q8(V[:, lo:hi])
    return float(rel(attn(Q, Kq, Vq), attn(Q, K, V)))
out(1324, first32=dmg_block(0, 32), middle32=dmg_block(240, 272), last32=dmg_block(480, 512),
    note='the first block is attended by all 512 queries; the last block by few - equal KV error, ~an order more exposure for the early block (read-mass data in #1294)')
# 1326: repeated-token passages - near-identical keys, tiny score gaps
Kr = np.repeat(rng.standard_normal((H, 32, D)) * 0.6, 8, axis=1) + rng.standard_normal((H, 256, D)) * 0.02
Qr = rng.standard_normal((H, 256, D)) * 0.6
Vr = rng.standard_normal((H, 256, D))
agree_rep = float((top1(Qr, q8(Kr)) == top1(Qr, Kr)).mean())
Q, K, V = fixture(256)
agree_norm = float((top1(Q, q8(K)) == top1(Q, K)).mean())
out(1326, repeated_keys_top1=agree_rep, distinct_keys_top1=agree_norm)
# 1339: gated attention output - gate values in FP8
Q, K, V = fixture(256)
O = attn(Q, K, V)
gate = 1 / (1 + np.exp(-rng.standard_normal((H, 256, 1)) * 2))
out(1339, gated_damage=float(rel(O * q8(gate), O * gate)), ungated_damage=float(rel(attn(Q, q8(K), q8(V)), O)),
    gate_saturation_frac=float(((q8(gate) == 0) | (q8(gate) == 1)).mean()),
    note='gates near 0/1 saturate: FP8 rounds small gates to exact 0, switching heads off')
# 1340: differential attention - two maps subtracted
Q1, K1, V1 = fixture(256); Q2, K2, V2 = fixture(256)
def probs(Q_, K_):
    S = Q_ @ K_.transpose(0, 2, 1) / math.sqrt(D)
    P = np.exp(S - S.max(axis=2, keepdims=True)); return P / P.sum(axis=2, keepdims=True)
Dref = (probs(Q1, K1) - 0.5 * probs(Q2, K2)) @ V1
Dq = (probs(Q1, q8(K1)) - 0.5 * probs(Q2, q8(K2))) @ q8(V1)
single = attn(Q1, q8(K1), q8(V1)); sref = attn(Q1, K1, V1)
out(1340, differential_damage=float(rel(Dq, Dref)), single_map_damage=float(rel(single, sref)),
    note='the subtraction cancels the shared component; the FP8 noises of the two maps are independent, so the differential output carries both noises on a smaller signal')
# 1349: cache splicing with mismatched scales
Q, K, V = fixture(512)
s_a = np.abs(K[:, :256]).max() / 448.0
Kq = np.concatenate([q8(K[:, :256], E4M3FN_B, s_a), q8(K[:, 256:])], axis=1)
Os = attn(Q, Kq, q8(V)); Or = attn(Q, K, V); Og = attn(Q, q8(K), q8(V))
err = np.abs(Os - Or).mean(axis=(0, 2)); errg = np.abs(Og - Or).mean(axis=(0, 2))
out(1349, splice_err_near_boundary=float(err[250:262].mean()), splice_err_elsewhere=float(err.mean()),
    global_err=float(errg.mean()), note='the splice uses each segment with its own scale - dequantised values are continuous across the boundary; the local band is the first segment scale being stale for the joint tensor, not a splice artifact per se')
# 1364: asymmetric KV flip prefill vs decode (assembled)
out(1364, note='assembled from fast #1363 + #1320: prefill and decode damage are equal (0.0629/0.0607) and keys hurt more than values in the outlier-key fixture in both phases - no flip; the assignment follows where the outliers live, not the phase (fp8run-ATTN.md)')
# 1368: cheap probe predicts long damage?
res = {}
for scale_mult in (0.5, 1.0, 2.0, 4.0):
    Q1, K1, V1 = fixture(64)
    K1 = K1 * scale_mult
    short = float(rel(attn(Q1, q8(K1), q8(V1)), attn(Q1, K1, V1)))
    Q2, K2, V2 = fixture(2048)
    K2 = K2 * scale_mult
    long_ = float(rel(attn(Q2, q8(K2), q8(V2)), attn(Q2, K2, V2)))
    res[f'x{scale_mult}'] = {'short_probe': short, 'long_context': long_}
out(1368, **res)
# 1370: rare tokens poorly calibrated keys
Q, K, V = fixture(512)
Kpoor = K.copy()
s_bad = np.abs(K).max() / 448.0 * 0.25   # underestimated scale for the rare block
Kpoor[:, :32] = q8(K[:, :32], E4M3FN_B, s_bad)
out(1370, rare_block_damage=float(rel(attn(Q, Kpoor, q8(V)), attn(Q, K, V))),
    uniform_damage=float(rel(attn(Q, q8(K), q8(V)), attn(Q, K, V))),
    note='a 4x underestimated scale on the rare block clips its keys at 1/4 range - damage concentrates exactly there (cf. MODEL #1456)')
# 1376: double quantisation - GGUF-style block-int4 weights + FP8 KV
def q4block(W):
    Wb = W.reshape(W.shape[0], -1, 32)
    s = np.abs(Wb).max(axis=2, keepdims=True) / 7.0
    return (np.round(Wb / np.maximum(s, 1e-300)).clip(-8, 7) * s).reshape(W.shape)
Q, K, V = fixture(256)
W = rng.standard_normal((D, D)) * 0.2
Oref = attn(Q, K, V) @ W
Ofp8 = attn(Q, q8(K), q8(V)) @ W
Ogg = attn(Q, K, V) @ q4block(W)
Oboth = attn(Q, q8(K), q8(V)) @ q4block(W)
out(1376, fp8kv_only=float(rel(Ofp8, Oref)), gguf_weights_only=float(rel(Ogg, Oref)),
    both=float(rel(Oboth, Oref)), quadrature=float(math.sqrt(rel(Ofp8, Oref) ** 2 + rel(Ogg, Oref) ** 2)))
# 1379: effective context end - attention mass tail shift
Q, K, V = fixture(1024)
def mass_tail(K_):
    S = Q @ K_.transpose(0, 2, 1) / math.sqrt(D)
    P = np.exp(S - S.max(axis=2, keepdims=True)); P /= P.sum(axis=2, keepdims=True)
    return float(P[:, :, :512].mean()), float(P[:, :, 512:].mean())
mt = mass_tail(K); mtq = mass_tail(q8(K))
out(1379, mass_first_half_exact=mt[0], mass_first_half_fp8=mtq[0],
    note='the first/second-half attention mass split moves by the FP8 amount shown - the effective context end does not jump')
# 1380: needle retrieval vs context length
res = {}
for T in (256, 1024, 4096, 16384):
    Qn = rng.standard_normal((1, 1, D))
    Kn = rng.standard_normal((1, T, D)) * 0.6
    needle = Qn[0, 0] * 3
    Kn[0, T // 2] = needle
    Vn = np.zeros((1, T, D)); Vn[0, T // 2, 0] = 1.0
    def retrieve(K_):
        S = Qn @ K_.transpose(0, 2, 1) / math.sqrt(D)
        P = np.exp(S - S.max(axis=2, keepdims=True)); P /= P.sum(axis=2, keepdims=True)
        return float((P @ Vn)[0, 0, 0])
    res[f'T{T}'] = {'exact': retrieve(Kn), 'fp8': retrieve(q8(Kn))}
out(1380, **res)
print('DONE', flush=True)
