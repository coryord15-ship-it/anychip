#!/usr/bin/env python3
"""Session 9 repair for MIXED 1111/1147/1161/1192. v1's chain had no
normalisation: the residual stream blew up over 6 blocks, uniform-FP8
damage hit 0.70 (saturated regime) and the #1161 entropy arm degenerated
(softmax one-hot everywhere -> entropy ~0 -> zero reruns). v2 adds an
RMSNorm per block (the architecture every real model uses), bringing
uniform damage into the 0.05-0.15 band of the session-8 fixtures."""
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B

CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/mixed_std2.jsonl')
CK = open(CKP, 'a')
T0 = time.time()
def out(n, **kw):
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:330], flush=True)
def q8(x):
    a = np.abs(x).max()
    if a == 0: return x.copy()
    s = a / 448.0
    _, dq, kind = E4M3FN_B.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * 448.0) * s
def q8r(x):
    a = np.abs(x).max(axis=1, keepdims=True)
    s = np.where(a == 0, 1.0, a / 448.0)
    flat = (x / s).reshape(-1)
    _, dq, kind = E4M3FN_B.quantize(flat)
    return np.where(kind == 0, dq, np.sign(flat) * 448.0).reshape(x.shape) * s
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=-1, keepdims=True)
def relerr(a, b): return float(np.sqrt((((a - b) ** 2).sum()) / max((b ** 2).sum(), 1e-300)))
def rms(x): return x / np.sqrt((x ** 2).mean(axis=1, keepdims=True) + 1e-6)

rng = np.random.default_rng(1111)
T, D, DH = 48, 64, 128
NB = 6
blocks = []
for _ in range(NB):
    blocks.append({'Wq': rng.standard_normal((D, D)) * 0.22, 'Wk': rng.standard_normal((D, D)) * 0.22,
                   'Wv': rng.standard_normal((D, D)) * 0.22, 'Wo': rng.standard_normal((D, D)) * 0.22,
                   'W1': rng.standard_normal((D, DH)) * 0.18, 'W2': rng.standard_normal((DH, D)) * 0.18})
x0 = rng.standard_normal((T, D)) * 1.4
x0[:, :4] *= 4.0
def block(x, b, attn_w='bf', attn_a='bf', ffn_w='bf', ffn_a='bf'):
    xn = rms(x)
    Q = xn @ (q8(b['Wq']) if attn_w == 'fp8' else b['Wq'])
    K = xn @ (q8(b['Wk']) if attn_w == 'fp8' else b['Wk'])
    V = xn @ (q8(b['Wv']) if attn_w == 'fp8' else b['Wv'])
    if attn_a == 'fp8': Q, K, V = q8r(Q), q8r(K), q8r(V)
    s = softmax(Q @ K.T / math.sqrt(D))
    if attn_a == 'fp8': s = q8r(s)
    x = x + (s @ V) @ (q8(b['Wo']) if attn_w == 'fp8' else b['Wo'])
    xn = rms(x)
    h = np.maximum(xn @ (q8(b['W1']) if ffn_w == 'fp8' else b['W1']), 0)
    if ffn_a == 'fp8': h = q8r(h)
    return x + h @ (q8(b['W2']) if ffn_w == 'fp8' else b['W2'])
def chain(x, **kw):
    for b in blocks: x = block(x, b, **kw)
    return x
ref = chain(x0)

arms = {'uniform_bf': dict(),
        'uniform_fp8': dict(attn_w='fp8', attn_a='fp8', ffn_w='fp8', ffn_a='fp8'),
        'ffnW8_attnA8': dict(ffn_w='fp8', attn_a='fp8'),
        'ffnA8_attnW8': dict(ffn_a='fp8', attn_w='fp8'),
        'weights_only': dict(attn_w='fp8', ffn_w='fp8'),
        'acts_only': dict(attn_a='fp8', ffn_a='fp8')}
res = {}
for name, kw in arms.items():
    wfrac = (0.5 if kw.get('attn_w') == 'fp8' else 0) + (0.5 if kw.get('ffn_w') == 'fp8' else 0)
    res[name] = {'damage': round(relerr(chain(x0, **kw), ref), 4), 'weight_bytes_per_elem': round(2 - wfrac, 2)}
out(1111, **res, note='v2 (RMSNorm chain; v1 saturated at 0.70 damage - superseded): the #1111 split vs mirror split and uniform arms')

def chain_sel(x, fp8_blocks):
    for i, b in enumerate(blocks):
        kw = dict(attn_w='fp8', attn_a='fp8', ffn_w='fp8', ffn_a='fp8') if i in fp8_blocks else dict()
        x = block(x, b, **kw)
    return x
res = {}
allset = set(range(NB))
d_all = relerr(chain_sel(x0, allset), ref)
for i in (1, 3):
    d_alone = relerr(chain_sel(x0, {i}), ref)
    d_wo = relerr(chain_sel(x0, allset - {i}), ref)
    signed = d_all ** 2 - d_wo ** 2
    res[f'block{i}'] = {'solo_damage': round(d_alone, 4), 'sea_damage_all': round(d_all, 4),
                        'sea_damage_without': round(d_wo, 4),
                        'marginal_quadrature_signed': round(signed, 5),
                        'marginal_if_positive': round(math.sqrt(signed), 4) if signed > 0 else 0.0}
out(1147, **res, note='v2: neighbourhood dependence with the signed quadrature marginal reported (negative = the block\'s FP8 error partially cancels the sea\'s, so no positive marginal exists)')

head = rng.standard_normal((D, 32)) * 0.3
lg_bf = chain(x0) @ head
p_bf = softmax(lg_bf)
ent = -(p_bf * np.log(np.clip(p_bf, 1e-12, 1))).sum(1)
lg_f8 = chain(x0, attn_w='fp8', attn_a='fp8', ffn_w='fp8', ffn_a='fp8') @ head
# entropy judged from the FP8 logits (the cell's construction)
p_f8 = softmax(lg_f8)
ent_f8 = -(p_f8 * np.log(np.clip(p_f8, 1e-12, 1))).sum(1)
res = {}
for thr_q in (0.5, 0.75, 0.9):
    thr = np.quantile(ent_f8, thr_q)
    low = ent_f8 > thr
    mixed = lg_f8.copy(); mixed[low] = lg_bf[low]
    res[f'q{int(thr_q*100)}'] = {'frac_rerun': round(float(low.mean()), 3),
                                 'err_fp8_only': round(relerr(lg_f8, lg_bf), 4),
                                 'err_two_pass': round(relerr(mixed, lg_bf), 4),
                                 'cost_passes': round(1.0 + float(low.mean()), 3)}
out(1161, **res, note='v2 (v1 entropy degenerated in the saturated chain): two-pass BF16 re-run of the highest-entropy tokens, entropy judged from FP8 logits')

NB2 = 12
blocks2 = []
rng2 = np.random.default_rng(1192)
for _ in range(NB2):
    blocks2.append({'Wq': rng2.standard_normal((D, D)) * 0.22, 'Wk': rng2.standard_normal((D, D)) * 0.22,
                    'Wv': rng2.standard_normal((D, D)) * 0.22, 'Wo': rng2.standard_normal((D, D)) * 0.22,
                    'W1': rng2.standard_normal((D, DH)) * 0.18, 'W2': rng2.standard_normal((DH, D)) * 0.18})
def chain2(x, mode, k_bf=3):
    conv = 0
    for i, b in enumerate(blocks2):
        if mode == 'layered':
            kw = dict() if i < k_bf else dict(attn_w='fp8', attn_a='fp8', ffn_w='fp8', ffn_a='fp8')
        elif mode == 'islands':
            kw = dict(attn_w='fp8', attn_a='bf', ffn_w='fp8', ffn_a='bf'); conv += 4
        else:
            kw = dict(attn_w='fp8', attn_a='fp8', ffn_w='fp8', ffn_a='fp8')
        x = block(x, b, **kw)
    return x, conv
def chain2_ref(x):
    for b in blocks2: x = block(x, b)
    return x
ref2 = chain2_ref(x0)
o_layered, c_layered = chain2(x0, 'layered')
o_islands, c_islands = chain2(x0, 'islands')
o_all, _ = chain2(x0, 'all')
out(1192, damage_layered_3of12_bf16=round(relerr(o_layered, ref2), 4),
    damage_islands=round(relerr(o_islands, ref2), 4), damage_all_fp8=round(relerr(o_all, ref2), 4),
    conversions_layered=c_layered, conversions_islands=c_islands,
    note='v2 (RMSNorm chain): islands (BF16 residual + BF16 attention probabilities, FP8 weights, 48 conversions) vs layered (3/12 blocks fully BF16 = 25% of weight bytes, 0 conversions)')
print('ALL DONE', flush=True)
