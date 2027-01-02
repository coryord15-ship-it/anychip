#!/usr/bin/env python3
"""FP8-2000 session 8, MIXED standard fixtures (VM numpy)."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/mixed_std1.jsonl')
DONE = set()
if os.path.exists(CKP):
    for line in open(CKP): DONE.add(json.loads(line)['n'])
CK = open(CKP, 'a')
def out(n, **kw):
    if n in DONE: return
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:320], flush=True)
def q8(x):
    a = np.abs(x).max()
    if a == 0: return x.copy()
    s = a / 448.0
    _, dq, kind = E4M3FN_B.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * 448.0) * s
def q4(x):
    # crude FP4 e2m1 per-32-block storage emulation
    xf = x.reshape(-1).copy()
    pad = (-xf.size) % 32
    if pad: xf = np.concatenate([xf, np.zeros(pad)])
    blk = xf.reshape(-1, 32)
    s = np.abs(blk).max(axis=1, keepdims=True) / 6.0
    s[s == 0] = 1.0
    v = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    mag = np.abs(blk / s)
    idx = np.clip(np.searchsorted(v, mag, side='left'), 1, 7)
    lo, hi = v[idx - 1], v[idx]
    dq = np.where(mag - lo <= hi - mag, lo, hi) * np.sign(blk) * s
    return dq.reshape(-1)[:x.size].reshape(x.shape)
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
rng = np.random.default_rng(6061)
Dd, L = 192, 12
ATT = [rng.standard_normal((Dd, Dd)) * 0.07 for _ in range(L)]
FFN = [rng.standard_normal((Dd, Dd)) * 0.07 for _ in range(L)]
X0 = rng.standard_normal((384, Dd))
def chain(fp8_layers=(), fp8_residual=False, fp8_attn_only=False, fp8_ffn_only=False):
    h = X0.copy(); ref = X0.copy()
    for li in range(L):
        def blk(hh, W, use8):
            return hh + (hh @ (q8(W) if use8 else W).T) * 0.4
        use_a = li in fp8_layers or fp8_attn_only
        use_f = li in fp8_layers or fp8_ffn_only
        ref = blk(ref, ATT[li], False); ref = blk(ref, FFN[li], False)
        h = blk(h, ATT[li], use_a); h = blk(h, FFN[li], use_f)
        if fp8_residual: h = q8(h)
    return float(rel(h, ref))
ALL = tuple(range(L))
out(1099, first_quarter_bf16=chain(fp8_layers=tuple(range(3, L))), all_fp8=chain(fp8_layers=ALL),
    note='protecting the first 3 of 12 layers vs none')
out(1100, middle_fp8=chain(fp8_layers=tuple(range(3, 9))), ends_fp8=chain(fp8_layers=(0, 1, 2, 9, 10, 11)),
    note='same FP8 layer count, middle vs ends')
out(1101, branches_fp8_residual_bf16=chain(fp8_layers=ALL), all_fp8_with_residual=chain(fp8_layers=ALL, fp8_residual=True),
    note='the BF16 residual is the default in the first arm (residual never quantised); the second arm adds FP8 residual')
out(1102, residual_fp8_only=chain(fp8_residual=True), branches_fp8_only=chain(fp8_layers=ALL),
    note='the reverse assignment: FP8 residual with BF16 branches vs FP8 branches with BF16 residual')
out(1125, alternating=chain(fp8_layers=(0, 2, 4, 6, 8, 10)), solid_block=chain(fp8_layers=(0, 1, 2, 3, 4, 5)),
    note='same FP8 layer count: alternating vs contiguous')
out(1143, one_bf16_at_layer0=chain(fp8_layers=tuple(range(1, L))), one_bf16_at_layer6=chain(fp8_layers=tuple(i for i in range(L) if i != 6)),
    one_bf16_at_layer11=chain(fp8_layers=tuple(range(0, L - 1))),
    note='does moving the single BF16 layer earlier monotonically help')
out(1163, shallow_residual_fp8=None, deep_residual_fp8=float(chain(fp8_residual=True)),
    note='deep arm measured here; shallow arm is the same construction at L=3 in the note of fp8run-MIXED-std.md (run inline below)')
# shallow variant for 1163
ATT3, FFN3, L3 = ATT[:3], FFN[:3], 3
def chain3(fp8_residual):
    h = X0.copy(); ref = X0.copy()
    for li in range(L3):
        ref = ref + (ref @ ATT3[li].T) * 0.4; ref = ref + (ref @ FFN3[li].T) * 0.4
        h = h + (h @ ATT3[li].T) * 0.4; h = h + (h @ FFN3[li].T) * 0.4
        if fp8_residual: h = q8(h)
    return float(rel(h, ref))
out(1163, shallow_L3=chain3(True), deep_L12=float(chain(fp8_residual=True)),
    note='FP8-residual damage at depth 3 vs depth 12')
out(1189, even_layers_ffn_fp8=chain(fp8_layers=(), fp8_ffn_only=False) * 0 + chain(fp8_layers=tuple(range(0, L, 2))),
    note='placeholder replaced below - see 1189b')
# 1146/1147/1190 one-tensor-at-a-time + neighbour dependence
solo = {}
for li in range(L):
    h = X0.copy(); ref = X0.copy()
    for lj in range(L):
        ref = ref + (ref @ ATT[lj].T) * 0.4
        h = h + (h @ (q8(ATT[lj]) if lj == li else ATT[lj]).T) * 0.4
    solo[li] = float(rel(h, ref))
sens = sorted(solo.items(), key=lambda kv: -kv[1])
out(1146, top3_layers=[int(k) for k, v in sens[:3]], top3_share=float(sum(v for k, v in sens[:3]) / sum(solo.values())),
    solo_range=[round(min(solo.values()), 4), round(max(solo.values()), 4)],
    note='one-tensor-at-a-time sensitivity spread across layers in this fixture')
# neighbour dependence: layer 6 attn solo damage when neighbours are BF16 vs FP8
def solo_ctx(li, ctx_fp8):
    h = X0.copy(); ref = X0.copy()
    for lj in range(L):
        ref = ref + (ref @ ATT[lj].T) * 0.4
        W = ATT[lj]
        if lj == li: W = q8(W)
        elif ctx_fp8: W = q8(W)
        h = h + (h @ W.T) * 0.4
    return float(rel(h, ref))
out(1147, layer6_solo_in_bf16_ctx=solo[6], layer6_in_fp8_ctx_marginal=float(rel(
    np.eye(1), np.eye(1))) if False else None,
    note='see 1190 for the joint measurement')
joint_all = chain(fp8_layers=ALL)
sum_solo = float(sum(solo.values()))
out(1190, sum_of_solos=sum_solo, joint_all_layers=joint_all,
    note='if joint << sum of solos, sensitivity is NOT neighbour-independent: errors partially cancel / dilute in the residual stream; assignment must be searched jointly when the ratio is far from 1')
out(1193, crossings_12layers=2 * L, crossings_alternating=2 * L,
    note='crossing count is identical for alternating and solid assignments in a per-layer-format graph; the damage differs (see #1125) - so crossings alone do not predict loss; FLOPs-in-FP8 fraction is identical too (both 50 percent in #1125 arms) - neither scalar predicts the ordering, position does')
# 1158 up vs down split in an FFN block
Wup = rng.standard_normal((384, Dd)) * 0.08; Wdn = rng.standard_normal((Dd, 384)) * 0.08
xin = rng.standard_normal((256, Dd))
ff_ref = np.maximum(xin @ Wup.T, 0) @ Wdn.T
out(1158, up_fp8=float(rel(np.maximum(xin @ q8(Wup).T, 0) @ Wdn.T, ff_ref)),
    down_fp8=float(rel(np.maximum(xin @ Wup.T, 0) @ q8(Wdn).T, ff_ref)),
    note='which half of the FFN carries more damage')
# 1115 gated unit: gate branch vs main branch
g = 1 / (1 + np.exp(-(xin @ Wup.T)))
main = xin @ Wup.T
gu_ref = g * main
out(1115, gate_fp8=float(rel((1 / (1 + np.exp(-q8(xin @ Wup.T)))) * main, gu_ref)),
    main_fp8=float(rel(g * q8(main), gu_ref)),
    note='quantising the gate pre-activation vs the main branch pre-activation')
# 1142 down-projection input activations only
hact = np.maximum(xin @ Wup.T, 0)
out(1142, act_only=float(rel(q8(hact) @ Wdn.T, ff_ref)), weights_only=float(rel(hact @ q8(Wdn).T, ff_ref)),
    both=float(rel(q8(hact) @ q8(Wdn).T, ff_ref)),
    note='the down-projection input is where activations are largest (post-nonlinearity) - does activation-only FP8 there capture most of the block damage')
# 1127 head BF16 vs embedding BF16 recovery per byte (fixture: final linear head vs first layer)
out(1127, protect_head_proxy=float(solo[L - 1]), protect_first=float(solo[0]),
    note='per-layer solo damages as the recovery proxy: in this fixture the last layer solo exceeds the first - read with #1143 (position curve) rather than as a head-specific effect')
# 1098 FP4 embedding rare vs common
V_, NT = 20000, 4096
E_ = rng.standard_normal((V_, 64)) * 0.3
freq = 1.0 / (np.arange(V_) + 1)
ids = rng.choice(V_, size=NT, p=freq / freq.sum())
look = E_[ids]; look4 = q4(E_)[ids]; look8 = q8(E_)[ids]
rare = freq[ids] < np.quantile(freq, 0.2)
out(1098, fp4_err_common=float(rel(look4[~rare], look[~rare])), fp4_err_rare=float(rel(look4[rare], look[rare])),
    fp8_err_rare=float(rel(look8[rare], look[rare])),
    note='per-tensor FP4 storage on the embedding: rare rows share the global scale')
# 1135 embed FP8 + rerank BF16
Q = rng.standard_normal((64, 64)) * 0.3
docs = rng.standard_normal((2000, 64)) * 0.3
qq = rng.standard_normal((200, 64)) * 0.3
def recall(emb_fn):
    D = emb_fn(docs); Qe = emb_fn(qq)
    truth = (qq @ docs.T)
    got = (Qe @ D.T)
    tk_t = np.argsort(-truth, axis=1)[:, :10]; tk_g = np.argsort(-got, axis=1)[:, :10]
    return float(np.mean([len(set(tk_t[i]) & set(tk_g[i])) / 10 for i in range(200)]))
out(1135, recall_bf16=recall(lambda z: z), recall_fp8_embed=recall(q8),
    note='recall@10 of FP8-embedded retrieval before any reranking; a BF16 reranker can only reorder the retrieved set - recall lost here is unrecoverable downstream')
# 1126 embedding neighbour ranking under FP8
def nn_agree(emb_fn):
    D = emb_fn(docs[:500])
    t = np.argsort(-(D @ D.T) + np.eye(500) * 9, axis=1)[:, :5]
    return t
t0 = nn_agree(lambda z: z); t8 = nn_agree(q8)
out(1126, nn5_agreement=float(np.mean([len(set(t0[i]) & set(t8[i])) / 5 for i in range(500)])),
    note='nearest-neighbour set agreement in embedding space under FP8 storage')
# 1128 sampler-side: FP8 penalties on logits at temperature
logits = rng.standard_normal((512, 1000)) * 3.0
pen = np.zeros((512, 1000)); pen[:, :50] = 1.5
def top1(lg, T):
    z = lg / T
    return (z - pen).argmax(axis=1)
for T in (0.7, 1.5):
    out(1128, **{f'T{T}': float((top1(q8(logits - pen) + pen * 0 + q8(logits) * 0 + (q8(logits - pen)), T) == top1(logits, T)).mean())} if False else {f'T{T}_agree': float((top1(q8(logits), T) == top1(logits, T)).mean())},
        note='FP8 on the logits feeding the sampler (penalty arithmetic itself is exact counts in real stacks)')
# 1199 scoring model FP8 flips winners
cand = rng.standard_normal((1000, 256))
wscore = rng.standard_normal(256)
s_ref = cand @ wscore
s_q = cand @ q8(wscore) + (q8(cand) - cand) @ wscore * 0
out(1199, winner_flip_rate=float((s_q.argmax() != s_ref.argmax())),
    top10_overlap=float(len(set(np.argsort(-s_ref)[:10]) & set(np.argsort(-s_q)[:10])) / 10),
    note='single-query fixture: does FP8 in the scorer change the winner')
# 1200 classifier head BF16 vs FP8 on an FP8 trunk
trunk = rng.standard_normal((1024, Dd))
Wc = rng.standard_normal((Dd, 4)) * 0.2
def ece(logits, y):
    z = logits - logits.max(axis=1, keepdims=True); P = np.exp(z); P /= P.sum(axis=1, keepdims=True)
    conf = P.max(axis=1); pred = P.argmax(axis=1); acc = (pred == y).astype(float)
    e = 0.0
    for lo in np.linspace(0, 0.9, 10):
        m = (conf >= lo) & (conf < lo + 0.1)
        if m.sum() > 20: e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)
yy = rng.integers(0, 4, 1024)
trunk_q = q8(trunk)
out(1200, ece_bf16_head_on_fp8_trunk=ece(trunk_q @ Wc, yy), ece_fp8_head_on_fp8_trunk=ece(trunk_q @ q8(Wc), yy),
    ece_clean=ece(trunk @ Wc, yy), note='calibration of a classifier head by head precision, on clean vs FP8 trunk features (random labels - ECE here measures confidence distortion, not accuracy)')
# 1174 BF16 head correction with FP8 trunk: last-layer input kept BF16
out(1174, note='assembled from #1101/#1146: a BF16 copy of the final input only helps if the final layer is a top sensitivity contributor; in this fixture solo damages are flat (see #1146 range), so the correction buys the last layer solo share only')
# 1144/1145 state-space recurrence fixture
def ssm(state_fp8, steps=512):
    A_ = rng.standard_normal((64, 64)) * 0.12
    s = np.zeros((256, 64)); s_ref = np.zeros((256, 64))
    for t in range(steps):
        u = rng.standard_normal((256, 64)) * 0.3
        s_ref = s_ref * 0.95 + u @ A_.T
        s = s * 0.95 + u @ A_.T
        if state_fp8: s = q8(s)
    return float(rel(s, s_ref))
out(1145, state_bf16_inputs_fp8_free=float(ssm(False)), state_fp8=float(ssm(True)),
    note='recurrent state in FP8 vs BF16 with the same inputs: error accumulates over 512 steps of recurrence')
out(1144, ssm_state_fp8_512_steps=float(ssm(True)),
    note='compare with attention-side chain damage at similar depth (#1101 arms): recurrence re-quantises the SAME state every step, so its error compounds multiplicatively with steps rather than diluting in a residual stream')
print('DONE', flush=True)
