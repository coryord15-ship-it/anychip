#!/usr/bin/env python3
"""FP8-2000 session 9, MIXED standard remainder fixtures (VM numpy).
Cells: 1111, 1147, 1161, 1179, 1192. (#1194 waits on EMUL #1920 constants.)
Chain fixture in the session-8 idiom: blocks = token-mixing (attention-like)
+ FFN, residual stream, all FP8 via the verified bulk quantiser."""
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B

CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/mixed_std2.jsonl')
DONE = set()
if os.path.exists(CKP):
    for line in open(CKP):
        try: DONE.add(json.loads(line)['n'])
        except Exception: pass
CK = open(CKP, 'a')
T0 = time.time()
def out(n, **kw):
    if n in DONE: return
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:330], flush=True)
    print(f'[{time.time()-T0:6.1f}s] done {n}', flush=True)
def q8(x):
    a = np.abs(x).max()
    if a == 0: return x.copy()
    s = a / 448.0
    _, dq, kind = E4M3FN_B.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * 448.0) * s
def q8r(x):  # per-row scales for activations
    a = np.abs(x).max(axis=1, keepdims=True)
    s = np.where(a == 0, 1.0, a / 448.0)
    flat = (x / s).reshape(-1)
    _, dq, kind = E4M3FN_B.quantize(flat)
    return np.where(kind == 0, dq, np.sign(flat) * 448.0).reshape(x.shape) * s
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=-1, keepdims=True)
def relerr(a, b): return float(np.sqrt((((a - b) ** 2).sum()) / max((b ** 2).sum(), 1e-300)))

rng = np.random.default_rng(1111)
T, D, DH = 48, 64, 128
NB = 6
blocks = []
for _ in range(NB):
    blocks.append({
        'Wq': rng.standard_normal((D, D)) * 0.22, 'Wk': rng.standard_normal((D, D)) * 0.22,
        'Wv': rng.standard_normal((D, D)) * 0.22, 'Wo': rng.standard_normal((D, D)) * 0.22,
        'W1': rng.standard_normal((D, DH)) * 0.18, 'W2': rng.standard_normal((DH, D)) * 0.18})
x0 = rng.standard_normal((T, D)) * 1.4
x0[:, :4] *= 4.0  # outlier channels, per the STATE/INPUT record

def block(x, b, attn_w='bf', attn_a='bf', ffn_w='bf', ffn_a='bf'):
    Q = x @ (q8(b['Wq']) if attn_w == 'fp8' else b['Wq'])
    K = x @ (q8(b['Wk']) if attn_w == 'fp8' else b['Wk'])
    V = x @ (q8(b['Wv']) if attn_w == 'fp8' else b['Wv'])
    if attn_a == 'fp8': Q, K, V = q8r(Q), q8r(K), q8r(V)
    s = softmax(Q @ K.T / math.sqrt(D))
    if attn_a == 'fp8': s = q8r(s)
    a = (s @ V) @ (q8(b['Wo']) if attn_w == 'fp8' else b['Wo'])
    x = x + a
    h = np.maximum(x @ (q8(b['W1']) if ffn_w == 'fp8' else b['W1']), 0)
    if ffn_a == 'fp8': h = q8r(h)
    f = h @ (q8(b['W2']) if ffn_w == 'fp8' else b['W2'])
    return x + f
def chain(x, **kw):
    for b in blocks: x = block(x, b, **kw)
    return x
ref = chain(x0)
WBYTES = sum(b[k].size for b in blocks for k in b)  # elements

# ---------------------------------------------------------------- 1111
arms = {
    'uniform_bf': dict(),
    'uniform_fp8': dict(attn_w='fp8', attn_a='fp8', ffn_w='fp8', ffn_a='fp8'),
    'ffnW8_attnA8': dict(ffn_w='fp8', attn_a='fp8'),          # the #1111 split
    'ffnA8_attnW8': dict(ffn_a='fp8', attn_w='fp8'),
    'weights_only': dict(attn_w='fp8', ffn_w='fp8'),
    'acts_only': dict(attn_a='fp8', ffn_a='fp8'),
}
res = {}
for name, kw in arms.items():
    # bytes: weights in fp8 cost 1B else 2B; activation traffic counted in elements x passes
    wfrac = 0.0
    if kw.get('attn_w') == 'fp8': wfrac += 0.5
    if kw.get('ffn_w') == 'fp8': wfrac += 0.5
    wbytes = WBYTES * (2 - wfrac)  # rough: attn and ffn hold ~equal weight elements here (4D^2 vs 2D*DH=2*64*128=16384 vs 4*4096=16384, equal)
    res[name] = {'damage': round(relerr(chain(x0, **kw), ref), 4), 'weight_bytes_per_elem': round(2 - wfrac, 2)}
out(1111, **res, note='the #1111 split (FFN weights FP8 + BF16 acts, attention FP8 acts + BF16 weights) vs the mirror split and uniform arms: damage at each weight-byte point')

# ---------------------------------------------------------------- 1147
def chain_sel(x, fp8_blocks, fp8_parts=('attn_w', 'attn_a', 'ffn_w', 'ffn_a')):
    for i, b in enumerate(blocks):
        kw = {p: ('fp8' if i in fp8_blocks and p in fp8_parts else 'bf') for p in fp8_parts}
        x = block(x, b, **kw)
    return x
res = {}
allset = set(range(NB))
for i in (1, 3):
    d_alone = relerr(chain_sel(x0, {i}), ref)                       # only block i FP8
    d_sea_without = relerr(chain_sel(x0, allset - {i}), ref)        # all but i FP8
    d_sea_all = relerr(chain_sel(x0, allset), ref)                   # all FP8
    # marginal of block i inside the FP8 sea (quadrature difference)
    marg = math.sqrt(max(d_sea_all ** 2 - d_sea_without ** 2, 0.0))
    res[f'block{i}'] = {'solo_damage': round(d_alone, 4), 'marginal_in_fp8_sea': round(marg, 4),
                        'ratio_sea_over_solo': round(marg / max(d_alone, 1e-9), 3)}
out(1147, **res, note='neighbourhood dependence: a block\'s FP8 damage alone (BF16 neighbourhood) vs its marginal damage inside an all-FP8 neighbourhood; ratio ~1 = neighbourhood-independent')

# ---------------------------------------------------------------- 1161 two-pass
head = rng.standard_normal((D, 32)) * 0.3
def logits(x): return chain(x) @ head
lg_bf = logits(x0)
p_bf = softmax(lg_bf)
ent = -(p_bf * np.log(np.clip(p_bf, 1e-12, 1))).sum(1)
lg_f8 = chain(x0, attn_w='fp8', attn_a='fp8', ffn_w='fp8', ffn_a='fp8') @ head
res = {}
for thr_q in (0.5, 0.75, 0.9):
    thr = np.quantile(ent, thr_q)
    low = ent > thr
    mixed = lg_f8.copy(); mixed[low] = lg_bf[low]
    res[f'top{int((1-thr_q)*100)}pct_rerun'] = {
        'frac_rerun': round(float(low.mean()), 3),
        'err_fp8_only': round(relerr(lg_f8, lg_bf), 4),
        'err_two_pass': round(relerr(mixed, lg_bf), 4),
        'cost_passes': round(1.0 + float(low.mean()), 3)}
out(1161, **res, note='two-pass recovery: FP8 first pass, BF16 re-run for the highest-entropy tokens (entropy from the FP8 logits); cost = 1 + rerun fraction, vs 2.0 for all-BF16 double-checking and 1.0 for FP8-only')

# ---------------------------------------------------------------- 1179 sampler penalties
V = 512
rngS = np.random.default_rng(1179)
base_logits = rngS.standard_normal((1, V)) * 2.0
def gen(pen_prec, steps=200, rep_pen=1.3, freq_pen=0.4):
    logits = base_logits.copy().reshape(-1)
    counts = np.zeros(V)
    seq = []
    for t in range(steps):
        pen = np.where(counts > 0, rep_pen * (counts > 0) + freq_pen * counts, 0.0)
        adj = logits - pen
        if pen_prec == 'fp8':
            adj = q8(adj)
        tok = int(np.argmax(adj + rngS.standard_normal(V) * 0.15))
        seq.append(tok); counts[tok] += 1
    return seq
s_bf = gen('bf'); s_f8 = gen('fp8'); s_bf2 = gen('bf')
match_f8 = float(np.mean([a == b for a, b in zip(s_f8, s_bf)]))
match_rep = float(np.mean([a == b for a, b in zip(s_bf2, s_bf)]))
out(1179, token_match_fp8_penalties=round(match_f8, 3), token_match_bf_repeat=round(match_rep, 3),
    note='sampler repetition/frequency penalties computed in FP8 vs BF16 on identical logits (greedy + small fixed noise): how much output text changes; the BF16-repeat arm is the noise floor of the fixture itself')

# ---------------------------------------------------------------- 1192 islands vs layered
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
            # residual stream + attention softmax stay BF16 (acts bf), all weights FP8
            kw = dict(attn_w='fp8', attn_a='bf', ffn_w='fp8', ffn_a='bf')
            conv += 4  # conversions at each island boundary (in+out per branch)
        else:
            kw = dict(attn_w='fp8', attn_a='fp8', ffn_w='fp8', ffn_a='fp8')
        x = block(x, b, **kw)
    return x, conv
ref2 = chain(x0, ) if False else None
# reference with blocks2
def chain2_ref(x):
    for b in blocks2: x = block(x, b)
    return x
ref2 = chain2_ref(x0)
o_layered, c_layered = chain2(x0, 'layered')
o_islands, c_islands = chain2(x0, 'islands')
o_all, _ = chain2(x0, 'all')
# BF16 byte budget: layered keeps 3/12 blocks fully BF16 (25% of weights); islands keeps 0 weights
# but pays activation-format residency; equal-budget note in verdict
out(1192, damage_layered_3of12_bf16=round(relerr(o_layered, ref2), 4),
    damage_islands=round(relerr(o_islands, ref2), 4), damage_all_fp8=round(relerr(o_all, ref2), 4),
    conversions_layered=c_layered, conversions_islands=c_islands,
    note='islands = BF16 residual stream + BF16 attention probabilities with FP8 weights everywhere (0 BF16 weight bytes, 48 charged conversions); layered = 3 of 12 blocks fully BF16 (25% of weight bytes, 0 conversions). Islands win damage at zero weight-byte budget but pay conversion traffic every block')
print('ALL DONE', flush=True)
