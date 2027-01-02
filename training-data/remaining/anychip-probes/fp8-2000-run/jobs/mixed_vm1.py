#!/usr/bin/env python3
"""FP8-2000 session 8, MIXED tensor tranche (VM numpy). Clamped metric via fp8bulk;
BF16 emulated by float32->bf16 rounding through numpy view tricks (manual RNE)."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E5M2_B
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/mixed_vm1.jsonl')
DONE = set()
if os.path.exists(CKP):
    for line in open(CKP): DONE.add(json.loads(line)['n'])
CK = open(CKP, 'a')
def out(n, **kw):
    if n in DONE: return
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:340], flush=True)
def q8(x, f=E4M3FN_B, s=None):
    if s is None:
        a = np.abs(x).max(); s = a / f.max_finite if a > 0 else 1.0
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s
def bf16(x):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    lsb = (u >> 16) & 1
    r = u + 0x7FFF + lsb
    return (r & 0xFFFF0000).view(np.float32).astype(np.float64)
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
rng = np.random.default_rng(6006)
M, K, N = 256, 512, 256
A = rng.standard_normal((M, K)) * 0.7
B = rng.standard_normal((K, N)) * 0.5
C2 = rng.standard_normal((N, N)) * 0.4
ref_chain = A @ B @ C2
# 1091 three-GEMM chain FP8-BF16-FP8 vs all-BF16 vs all-FP8
o1 = q8(A) @ q8(B); o1b = bf16(o1); o2 = o1b @ bf16(C2); o2q = q8(o2)
o_b = bf16(A) @ bf16(B); o_b = bf16(o_b) @ bf16(C2)
o_8 = q8(q8(A) @ q8(B)) @ q8(C2)
out(1091, mixed_chain=rel(o2q, ref_chain), all_bf16=rel(o_b, ref_chain), all_fp8=rel(o_8, ref_chain))
# 1096 operand-side dominance at matched traffic: W8A16 vs W16A8
e_w8 = rel(q8(A) @ bf16(B), A @ B)
e_a8 = rel(bf16(A) @ q8(B), A @ B)
out(1096, weights_fp8_act_bf16=float(e_w8), weights_bf16_act_fp8=float(e_a8), both_fp8=rel(q8(A) @ q8(B), A @ B))
# 1110 convert-before-reduce vs reduce-then-convert
X = rng.standard_normal((256, 512)) * 0.7
conv_first = bf16(q8(X)).sum(axis=1)
red_first = q8(X.sum(axis=1, keepdims=True)).ravel()
exact = X.sum(axis=1)
out(1110, convert_first_err=float(np.linalg.norm(conv_first - exact) / np.linalg.norm(exact)),
    reduce_first_err=float(np.linalg.norm(red_first - exact) / np.linalg.norm(exact)))
# 1113 layernorm precision between GEMMs
def ln(x, fmt):
    mu = x.mean(axis=1, keepdims=True); sd = x.std(axis=1, keepdims=True)
    y = (x - mu) / np.maximum(sd, 1e-6)
    return fmt(y)
mid = A @ B
r_ln16 = rel(ln(mid, bf16) @ bf16(C2), ln(mid, lambda z: z) @ C2)
r_ln8 = rel(ln(mid, q8) @ q8(C2), ln(mid, lambda z: z) @ C2)
out(1113, bf16_norm_chain=float(r_ln16), fp8_norm_chain=float(r_ln8))
# 1114 bias/scale precision
bias = rng.standard_normal(N) * 2
o_fp32bias = q8(A) @ q8(B) + bias
o_bf16bias = q8(A) @ q8(B) + bf16(bias)
refb = A @ B + bias
out(1114, fp32_bias=rel(o_fp32bias, refb), bf16_bias=rel(o_bf16bias, refb),
    fp8_share_of_total=float(1 - rel(o_fp32bias, refb) / rel(q8(A) @ q8(B), A @ B)))
# 1123 accumulation precision feeding a BF16 GEMM
acc32 = (q8(A) @ q8(B))
acc16 = bf16(acc32)
out(1123, fp32_acc_next=rel(acc32 @ bf16(C2), (A @ B) @ C2),
    bf16_acc_next=rel(acc16 @ bf16(C2), (A @ B) @ C2))
# 1124 consumer: softmax vs elementwise
S = (A @ B) * 3
def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True)); return e / e.sum(axis=1, keepdims=True)
Sq = q8(A) @ q8(B) * 3
out(1124, softmax_consumer=rel(softmax(Sq), softmax(S)), silu_consumer=rel(Sq / (1 + np.exp(-Sq)), S / (1 + np.exp(-S))))
# 1136 storage x compute grid
res = {}
for stor in ('fp8', 'bf16'):
    for comp in ('fp8', 'bf16'):
        As = q8(A) if stor == 'fp8' else bf16(A)
        Bs = q8(B) if stor == 'fp8' else bf16(B)
        Ac = q8(As) if comp == 'fp8' else bf16(As)
        Bc = q8(Bs) if comp == 'fp8' else bf16(Bs)
        res[f'{stor}_store_{comp}_compute'] = rel(Ac @ Bc, A @ B)
out(1136, **res)
# 1137 split by output channel magnitude: top-decile output channels in BF16
O = A @ B
top = np.argsort(-np.abs(O).mean(axis=0))[:N // 10]
def split_err(mode):
    Aq, Bq = q8(A), q8(B)
    Oq = Aq @ Bq
    if mode == 'out_channels':
        Oq[:, top] = (bf16(A) @ bf16(B))[:, top]
    return rel(Oq, O)
out(1137, split_output_channels=split_err('out_channels'), uniform_fp8=rel(q8(A) @ q8(B), O))
# 1138 split by input channel magnitude (outlier channels via BF16 side GEMM) - error side
out_ch = np.argsort(-np.abs(A).max(axis=0))[:K // 16]
mask = np.ones(K, dtype=bool); mask[out_ch] = False
O_split = q8(A[:, mask]) @ q8(B[mask]) + bf16(A[:, out_ch]) @ bf16(B[out_ch])
out(1138, split_input_channels=rel(O_split, O), uniform_fp8=rel(q8(A) @ q8(B), O),
    side_channels=K // 16)
# 1156 scores before top-k: selection change vs score change
T, D = 128, 64
Qm = rng.standard_normal((T, D)) * 0.5; Km = rng.standard_normal((T, D)) * 0.5
S = Qm @ Km.T / math.sqrt(D)
Sq = q8(S)
k = 8
top_ref = np.argsort(-S, axis=1)[:, :k]; top_q = np.argsort(-Sq, axis=1)[:, :k]
agree = np.mean([len(set(top_ref[i]) & set(top_q[i])) / k for i in range(T)])
score_err_kept = rel(Sq[np.arange(T)[:, None], top_ref], S[np.arange(T)[:, None], top_ref])
out(1156, topk_agreement=float(agree), score_err_on_selected=float(score_err_kept))
# 1168/1169 asymmetric KV: retrieval fixture (needle key among distractors)
D = 64; Tk = 256
keys = rng.standard_normal((Tk, D)) * 0.5
vals = rng.standard_normal((Tk, D))
qi = rng.standard_normal(D)
needle = 137
keys[needle] = qi * 2.0 + rng.standard_normal(D) * 0.1
def retrieve(Km_, Vm_):
    s = Km_ @ qi / math.sqrt(D)
    p = np.exp(s - s.max()); p /= p.sum()
    return p @ Vm_, int(np.argmax(s))
oref, aref = retrieve(keys, vals)
ok, ak = retrieve(q8(keys), vals)
ov, av = retrieve(keys, q8(vals))
ob, ab = retrieve(q8(keys), q8(vals))
out(1168, keys_fp8_out_err=rel(ok, oref), keys_fp8_argmax=int(ak), needle=needle,
    values_fp8_out_err=rel(ov, oref), both_fp8_out_err=rel(ob, oref))
out(1169, keys_bf16_values_fp8=rel(retrieve(bf16(keys), q8(vals))[0], oref),
    keys_fp8_values_bf16=rel(retrieve(q8(keys), bf16(vals))[0], oref),
    mem_keys_fp8_vals_bf16='1.5 bytes/elem avg', mem_keys_bf16_vals_fp8='1.5 bytes/elem avg')
# 1175 embedding lookup: storage-only probe (gather from FP8 table + dequant vs BF16 table)
E = rng.standard_normal((10000, 256)) * np.exp(rng.standard_normal((10000, 1)) * 0.5)
idx = rng.integers(0, 10000, 4096)
E8 = q8(E); E16 = bf16(E)
out(1175, fp8_lookup_err=float(rel(E8[idx], E[idx])), bf16_lookup_err=float(rel(E16[idx], E[idx])),
    bytes_fp8=int(E.size), bytes_bf16=int(E.size * 2))
# 1177 mixed accumulation: FP8xFP16 vs FP8xBF16 (emulated accumulation in fp32 both; the
# difference is operand rounding only - plus an fp16-accumulation arm via float16 matmul)
o1 = rel(q8(A) @ bf16(B), A @ B)
acc16 = (q8(A).astype(np.float16) @ q8(B).astype(np.float16)).astype(np.float64)
out(1177, fp8xbf16_fp32acc=float(o1), fp8xfp8_fp16acc=rel(acc16, A @ B), fp8xfp8_fp32acc=rel(q8(A) @ q8(B), A @ B))
# 1191 consumer sensitivity: argmax vs smooth
logits = A @ B
lq = q8(A) @ q8(B)
agree_am = float((np.argmax(lq, axis=1) == np.argmax(logits, axis=1)).mean())
out(1191, argmax_agreement=agree_am, smooth_err=rel(lq / (1 + np.exp(-lq)), logits / (1 + np.exp(-logits))),
    rel_l2=rel(lq, logits))
# 1197 shared FP32 scales across FP8 GEMM + BF16 op
s_shared = np.abs(A).max() / 448.0
o_shared = q8(A, s=s_shared) @ q8(B, s=s_shared)
o_sep = q8(A) @ q8(B)
out(1197, shared_scale=rel(o_shared, A @ B), separate_scales=rel(o_sep, A @ B),
    rescale_ops_saved=1)
print('ALL DONE', flush=True)
