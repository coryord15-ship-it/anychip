#!/usr/bin/env python3
"""FP8-2000 session 8, CONV tensor tranche (VM numpy). fp8bulk for FP8; local E2M1
(FP4) and INT8 quantisers; BF16 via exact RNE rounding. Clamped metric."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E5M2_B
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/conv_vm1.jsonl')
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
def q8s(x, f, s):  # with explicit scale, returns dequantised
    return q8(x, f, s)
def bf16(x):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32); r = u + 0x7FFF + ((u >> 16) & 1)
    return (r & 0xFFFF0000).view(np.float32).astype(np.float64)
def fp16(x):
    return x.astype(np.float16).astype(np.float64)
FP4V = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
def q4(x, block=None):
    xf = np.asarray(x, dtype=np.float64)
    if block is None:
        s = np.abs(xf).max() / 6.0 if np.abs(xf).max() > 0 else 1.0
        v = xf / s
        idx = np.argmin(np.abs(v[..., None] - FP4V) + np.abs(v[..., None] + FP4V) * 0, axis=-1) if False else None
        # nearest in magnitude then sign
        mag = np.abs(v)
        j = np.argmin(np.abs(mag[..., None] - FP4V), axis=-1)
        return FP4V[j] * np.sign(v) * s
    out_ = np.empty_like(xf)
    for i in range(0, xf.size, block):
        seg = xf.ravel()[i:i + block]
        s = np.abs(seg).max() / 6.0 if np.abs(seg).max() > 0 else 1.0
        mag = np.abs(seg / s)
        j = np.argmin(np.abs(mag[..., None] - FP4V), axis=-1)
        out_.ravel()[i:i + block] = FP4V[j] * np.sign(seg) * s
    return out_
def qi8(x):
    s = np.abs(x).max() / 127.0 if np.abs(x).max() > 0 else 1.0
    return np.round(x / s).clip(-127, 127) * s
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
def relerr(x, y): return float(np.linalg.norm(x - y) / np.linalg.norm(y))
rng = np.random.default_rng(1717)
W = rng.standard_normal((512, 512)) * np.exp(rng.standard_normal((512, 512)) * 0.4)  # weight-like heavy tail
Act = rng.standard_normal((512, 512)) * 0.7
F = {'e4m3': E4M3FN_B, 'e5m2': E5M2_B}
# 1201 round-trip vs 2x one-way
ow = relerr(q8(W), W); rt = relerr(q8(q8(W)), W)
out(1201, one_way=float(ow), round_trip=float(rt), twice_one_way=float(2 * ow), ratio=float(rt / ow))
# 1202 chain via FP4: BF16->FP8->FP4->FP8 vs BF16->FP4->BF16
c1 = q8(q4(q8(W))); c2 = bf16(q4(bf16(W)))
out(1202, via_fp8_then_fp4=float(relerr(c1, W)), direct_fp4=float(relerr(c2, W)))
# 1203 convert before/after reduction
X = rng.standard_normal((256, 512))
cb = q8(X).sum(axis=1); ca = q8(X.sum(axis=1, keepdims=True)).ravel()
ex = X.sum(axis=1)
out(1203, convert_before=float(np.linalg.norm(cb - ex) / np.linalg.norm(ex)),
    convert_after=float(np.linalg.norm(ca - ex) / np.linalg.norm(ex)))
# 1204 rounding modes per hop: RNE then truncation vs uniform
def q8_trunc(x, f=E4M3FN_B):
    a = np.abs(x).max(); s = a / f.max_finite
    v = f.vals
    mag = np.abs(x / s)
    idx = np.searchsorted(v, mag, side='right') - 1
    idx = np.clip(idx, 0, len(v) - 1)
    return v[idx] * np.sign(x) * s
h_mixed = q8_trunc(q8(W)); h_rne = q8(q8(W)); h_tr = q8_trunc(q8_trunc(W))
out(1204, rne_then_trunc=relerr(h_mixed, W), rne_rne=relerr(h_rne, W), trunc_trunc=relerr(h_tr, W))
# 1206 scale-factor conversion FP32->BF16
s32 = np.abs(W).max() / 448.0
e_s32 = relerr(q8(W, E4M3FN_B, s32), W)
e_sbf = relerr(q8(W, E4M3FN_B, float(bf16(np.array([s32]))[0])), W)
e_data = relerr(bf16(W), W)
out(1206, scale_in_fp32=float(e_s32), scale_in_bf16=float(e_sbf), data_in_bf16=float(e_data))
# 1207/1266/1267 K-quant structure simulation: block scales Q4-style (32) vs Q8-style (32, finer values)
def block_quant(x, bits, bs=32):
    out_ = np.empty_like(x)
    for i in range(0, x.size, bs):
        seg = x.ravel()[i:i + bs]
        s = np.abs(seg).max() / (2 ** (bits - 1) - 1) if np.abs(seg).max() > 0 else 1.0
        out_.ravel()[i:i + bs] = np.round(seg / s).clip(-(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) * s
    return out_
Wq4 = block_quant(W, 4); Wq8 = block_quant(W, 8)
out(1207, from_q4k=float(relerr(q8(Wq4), W)), from_q8=float(relerr(q8(Wq8), W)),
    q4_alone=float(relerr(Wq4, W)), q8_alone=float(relerr(Wq8, W)))
# 1208 direct GGUF->FP8 vs via BF16: block-quant values are already on a grid; direct = cast of
# dequantised values (same thing) vs via bf16 rounding first
out(1208, direct=float(relerr(q8(Wq8), W)), via_bf16=float(relerr(q8(bf16(Wq8)), W)))
out(1266, recomputed_scales=float(relerr(q8(Wq8), W)),
    inherited_block_scale=float(relerr(q8(Wq8, E4M3FN_B, np.abs(Wq8).max() / 448.0), W)))
# block-artefact alignment: error correlation with block position
err = (q8(Wq4) - Wq4).ravel()
pos = np.arange(err.size) % 32
out(1267, err_by_block_pos_mean=[float(np.abs(err[pos == p]).mean()) for p in (0, 1, 15, 31)],
    overall=float(np.abs(err).mean()))
# 1209 dithering: triangular dither before cast; error-position correlation
def q8_dither(x, f=E4M3FN_B):
    a = np.abs(x).max(); s = a / f.max_finite
    step = s * 0.0078  # approx smallest normal step near 1.0 in scaled units - use local estimate
    d = (rng.random(x.shape) + rng.random(x.shape) - 1.0) * step * 64
    return q8(x + d, f, s)
ed = q8_dither(W) - W; ep = q8(W) - W
def pos_corr(e):
    return float(np.corrcoef(e.ravel()[:-1], e.ravel()[1:])[0, 1])
out(1209, err_plain=relerr(q8(W), W), err_dither=relerr(q8_dither(W), W),
    lag1_corr_plain=pos_corr(ep), lag1_corr_dither=pos_corr(ed))
# 1210 stochastic rounding: mean/worst over tensors
def q8_sr(x, f=E4M3FN_B):
    a = np.abs(x).max(); s = a / f.max_finite
    v = f.vals; mag = np.abs(x / s)
    idx = np.clip(np.searchsorted(v, mag, side='left'), 1, len(v) - 1)
    lo, hi = v[idx - 1], v[idx]
    p = np.where(hi > lo, (mag - lo) / np.maximum(hi - lo, 1e-300), 0.0)
    pick = np.where(rng.random(x.shape) < p, hi, lo)
    return pick * np.sign(x) * s
means_rne, means_sr, worst_sr = [], [], []
for t in range(8):
    Wt = rng.standard_normal((256, 256)) * np.exp(rng.standard_normal((256, 256)) * 0.4)
    means_rne.append(relerr(q8(Wt), Wt))
    es = [relerr(q8_sr(Wt), Wt) for _ in range(4)]
    means_sr.append(np.mean(es)); worst_sr.append(max(es))
out(1210, rne_mean=float(np.mean(means_rne)), sr_mean=float(np.mean(means_sr)), sr_worst=float(np.mean(worst_sr)))
# 1213 clip before vs after conversion (same relative threshold: drop top 0.1%)
thr = np.percentile(np.abs(W), 99.9)
Wclip = np.clip(W, -thr, thr)
out(1213, clip_before=relerr(q8(Wclip), W), clip_after=relerr(np.clip(q8(W), -thr, thr), W), no_clip=relerr(q8(W), W))
# 1214/1215 round-trip by format and distribution
res = {}
for nm, f in F.items():
    res[nm] = {'weights': relerr(q8(q8(W, f), f), W), 'acts': relerr(q8(q8(Act, f), f), Act)}
out(1214, **res)
big = np.abs(W) > np.percentile(np.abs(W), 90); small = ~big
res = {}
for nm, f in F.items():
    d = q8(W, f) - W
    res[nm] = {'big_err': float(np.sqrt((d[big] ** 2).mean()) / np.sqrt((W[big] ** 2).mean())),
               'small_err': float(np.sqrt((d[small] ** 2).mean()) / np.sqrt((W[small] ** 2).mean()))}
out(1215, **res)
# 1217 KV convert-and-return vs keep FP8 (attention fixture, error only; time charged qualitatively)
T, D = 128, 64
Qm = rng.standard_normal((T, D)) * 0.5; Km = rng.standard_normal((T, D)) * 0.5; Vm = rng.standard_normal((T, D))
S = Qm @ Km.T / math.sqrt(D); P = np.exp(S - S.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
Oref = P @ Vm
keep = relerr(P @ q8(Vm), Oref)
back = relerr(P @ bf16(q8(Vm)), Oref)
out(1217, keep_fp8=float(keep), convert_back=float(back))
# 1219 overflow on the way back: scales that make dequantised values exceed BF16/FP32 range
res = {}
for sname, s in (('amax', np.abs(W).max() / 448.0), ('too_small_1e-3x', np.abs(W).max() / 448.0 * 1e-3),
                 ('too_big_1e3x', np.abs(W).max() / 448.0 * 1e3)):
    dq = q8(W, E4M3FN_B, s)
    res[sname] = {'nonfinite': int((~np.isfinite(dq)).sum()), 'err': float(relerr(dq, W))}
out(1219, **res)
# 1220 via FP16 intermediate
out(1220, direct=relerr(q8(W), W), via_fp16=relerr(q8(fp16(W)), W), fp16_alone=relerr(fp16(W), W))
# 1221 via INT8 intermediate
out(1221, direct=relerr(q8(W), W), via_int8=relerr(q8(qi8(W)), W))
# 1222/1223 round-trip fixed point
x = W.copy(); changes = []
for i in range(30):
    xn = q8(x)
    changes.append(float(np.abs(xn - x).max()))
    x = xn
out(1222, changes_first5=[round(c, 6) for c in changes[:5]], changes_last=float(changes[-1]),
    trips_to_fixed_point=int(next((i for i, c in enumerate(changes) if c == 0.0), -1)))
out(1223, rne_trips=int(next((i for i, c in enumerate(changes) if c == 0.0), -1)))
# 1224 tiled conversion
def q8_tiled(x, bs):
    out_ = np.empty_like(x)
    for i in range(0, x.size, bs):
        seg = x.ravel()[i:i + bs]
        out_.ravel()[i:i + bs] = q8(seg)
    return out_
out(1224, whole=relerr(q8(W), W), tile4096=relerr(q8_tiled(W, 4096), W), tile256=relerr(q8_tiled(W, 256), W))
# 1225 per-channel vs per-row conversion of a weight matrix
def q8_axis(x, axis):
    out_ = np.empty_like(x)
    n = x.shape[axis]
    for i in range(n):
        sl = [slice(None)] * 2; sl[axis] = i
        out_[tuple(sl)] = q8(x[tuple(sl)])
    return out_
out(1225, per_output_channel=relerr(q8_axis(W, 1), W), per_row=relerr(q8_axis(W, 0), W), per_tensor=relerr(q8(W), W))
# 1226 dynamic vs fixed scale on activations (batch = rows)
cal = Act[:64]; s_fix = np.abs(cal).max() / 448.0
e_dyn = relerr(q8(Act), Act); e_fix = relerr(q8(Act, E4M3FN_B, s_fix), Act)
out(1226, dynamic=float(e_dyn), fixed_calibration=float(e_fix))
# 1227 smoothing: shift magnitude from activations to weights (SmoothQuant-style alpha 0.5)
A2 = rng.standard_normal((256, 512)) * np.exp(rng.standard_normal((1, 512)) * 1.5)
B2 = rng.standard_normal((512, 256)) * 0.5
sj = np.abs(A2).max(axis=0) ** 0.5 / np.abs(B2).max(axis=1) ** 0.5
def g(A_, B_):
    return relerr(q8(A_) @ q8(B_), A_ @ B_)
out(1227, unsmoothed=g(A2, B2), smoothed=g(A2 / sj, B2 * sj[:, None]))
# 1228 error concentration: keep worst 1% in BF16
d = q8(W)
err_el = np.abs(d - W)
idx = np.argsort(-err_el.ravel())[:err_el.size // 100]
hyb = d.copy(); hyb.ravel()[idx] = bf16(W).ravel()[idx]
out(1228, fp8_only=relerr(d, W), hybrid_worst1pct_bf16=relerr(hyb, W),
    err_share_of_worst1pct=float(err_el.ravel()[idx].sum() ** 2 / (err_el ** 2).sum()))
# 1229 sign correlation of neighbouring errors
e = (q8(W) - W)
out(1229, lag1_corr=float(np.corrcoef(e.ravel()[:-1], e.ravel()[1:])[0, 1]),
    mean_err=float(e.mean()), row_mean_abs=float(np.abs(e.mean(axis=1)).mean()))
# 1230 reconversion with fresh scale
once = q8(W); twice = q8(once)
out(1230, once=relerr(once, W), twice_fresh_scale=relerr(twice, W))
# 1231 calibration-pass reconversion: convert, then refit scale on a stream, convert again
stream = rng.standard_normal((512, 512)) * np.exp(rng.standard_normal((512, 512)) * 0.4)
s1 = np.abs(W).max() / 448.0
first = q8(W, E4M3FN_B, s1)
s2 = np.abs(stream).max() / 448.0
out(1231, single=relerr(first, W), recalibrated=relerr(q8(W, E4M3FN_B, s2), W),
    scale_ratio=float(s2 / s1))
# 1232 consumer-tuned scale: GEMM vs elementwise consumer
grid = (np.abs(W).max() / 448.0) * np.array([0.6, 0.8, 1.0, 1.25, 1.6])
B3 = rng.standard_normal((512, 256)) * 0.5
g_errs = [relerr(q8(W, E4M3FN_B, s) @ q8(B3), W @ B3) for s in grid]
e_errs = [relerr(q8(W, E4M3FN_B, s), W) for s in grid]
out(1232, gemm_best_mult=float(grid[int(np.argmin(g_errs))] / (np.abs(W).max() / 448.0)),
    elementwise_best_mult=float(grid[int(np.argmin(e_errs))] / (np.abs(W).max() / 448.0)),
    gemm_errs=[round(float(x), 4) for x in g_errs], elem_errs=[round(float(x), 4) for x in e_errs])
# 1233 embeddings NN structure: load-time (per-tensor) vs runtime (batch-aware per-row)
E = rng.standard_normal((2000, 256)) * np.exp(rng.standard_normal((2000, 1)) * 0.6)
q = E[rng.integers(0, 2000, 64)]
def nn_pres(Q, Eref):
    d = ((Q[:, None, :] - Eref[None]) ** 2).sum(axis=2)
    return np.argmin(d, axis=1)
base_nn = nn_pres(q, E)
load_nn = nn_pres(q8(q), q8(E))
run_nn = nn_pres(np.stack([q8(r) for r in q]), np.stack([q8(r) for r in E]))
out(1233, loadtime_nn_agreement=float((load_nn == base_nn).mean()),
    runtime_nn_agreement=float((run_nn == base_nn).mean()))
# 1235 zero-point offset for one-sided data
P1 = np.abs(rng.standard_normal((512, 512))) * 0.8   # post-ReLU-like
plain = relerr(q8(P1), P1)
off = P1.min()
out(1235, plain=float(plain), offset_corrected=float(relerr(q8(P1 - off) + off, P1)), offset=float(off))
# 1236/1237 sparse conversion
Sp = W * (rng.random(W.shape) >= 0.7)
out(1236, sparse_fp8_err=relerr(q8(Sp), Sp), dense_fp8_err=relerr(q8(W), W),
    nnz_frac=float((Sp != 0).mean()))
nz = Sp[Sp != 0]
out(1237, nonzero_only_err=float(relerr(q8(nz), nz)), whole_err=float(relerr(q8(Sp), Sp)))
# 1238 outlier separation
Wo = W.copy(); Wo.ravel()[rng.choice(Wo.size, 64, replace=False)] *= 100
sep = Wo.copy(); big = np.abs(Wo) > np.percentile(np.abs(Wo), 99.99)
core = np.where(big, 0.0, Wo)
hyb = q8(core); hyb[big] = bf16(Wo)[big]
out(1238, naive=relerr(q8(Wo), Wo), separated=relerr(hyb, Wo))
# 1239 percentile scale for round-trip, heavy tail
res = {}
for p in (99.0, 99.9, 99.99, 100.0):
    s = np.percentile(np.abs(W), p) / 448.0
    res[str(p)] = float(relerr(q8(W, E4M3FN_B, s), W))
out(1239, by_percentile=res)
# 1240 bias vector conversion
bias = rng.standard_normal(512) * 3
O = Act @ W + bias
Ob = Act @ W + q8(bias)
out(1240, output_err=float(relerr(Ob, O)), bias_rel_err=float(relerr(q8(bias), bias)),
    weight_only_err=float(relerr(Act @ q8(W) + bias, O)))
# 1246 protective detour: sensitive op (exp) in BF16 with detour vs in FP8
Xg = rng.standard_normal((256, 512)) * 2
det = q8(np.exp(bf16(q8(Xg))))
dir_ = q8(np.exp(q8(Xg)))
out(1246, detour=relerr(det, np.exp(Xg)), direct_fp8=relerr(dir_, np.exp(Xg)))
# 1247 e4m3->e5m2 direct vs via BF16
d = q8(q8(W, E4M3FN_B), E5M2_B); via = q8(bf16(q8(W, E4M3FN_B)), E5M2_B)
out(1247, direct=relerr(d, W), via_bf16=relerr(via, W), e4m3_only=relerr(q8(W, E4M3FN_B), W))
# 1248 e5m2 acts -> e4m3 GEMM -> back vs stay e5m2
g1 = relerr(q8(q8(Act, E4M3FN_B) @ q8(B3), E5M2_B), Act @ B3)
g2 = relerr(q8(Act, E5M2_B) @ q8(B3, E5M2_B), Act @ B3)
out(1248, convert_to_e4m3=float(g1), stay_e5m2=float(g2))
# 1249 computed vs stored source
comp = np.tanh(rng.standard_normal((512, 512)) * 3) * 5   # computed activations, wide range
out(1249, computed=relerr(q8(comp), comp), stored_weights=relerr(q8(W), W))
# 1250 OOD: calibrate on gauss, test on heavy tail (conversion scale generalisation)
s_cal = np.abs(rng.standard_normal((512, 512))).max() / 448.0
ood = rng.standard_t(3, (512, 512))
out(1250, ood_err_fixed_scale=float(relerr(q8(ood, E4M3FN_B, s_cal), ood)),
    ood_err_own_scale=float(relerr(q8(ood), ood)))
# 1251 RoPE before/after conversion (rotate pairs of key dims)
def rope(x, theta=0.7):
    y = x.copy()
    y[:, 0::2] = x[:, 0::2] * math.cos(theta) - x[:, 1::2] * math.sin(theta)
    y[:, 1::2] = x[:, 0::2] * math.sin(theta) + x[:, 1::2] * math.cos(theta)
    return y
Kd = rng.standard_normal((256, 128)) * np.exp(rng.standard_normal((1, 128)))
out(1251, convert_after_rope=relerr(q8(rope(Kd)), rope(Kd)), convert_before_rope=relerr(rope(q8(Kd)), rope(Kd)))
# 1252 normalised vs unnormalised
Nn = Kd / np.maximum(np.linalg.norm(Kd, axis=1, keepdims=True), 1e-9)
out(1252, normalised=relerr(q8(Nn), Nn), unnormalised=relerr(q8(Kd), Kd))
# 1253/1254 probability conversion vs logits conversion
lg = rng.standard_normal((512, 1000)) * 4
pr = np.exp(lg - lg.max(axis=1, keepdims=True)); pr /= pr.sum(axis=1, keepdims=True)
def top_agree(a, b, k=10):
    return float(np.mean([len(set(np.argsort(-a[i])[:k]) & set(np.argsort(-b[i])[:k])) / k for i in range(a.shape[0])]))
out(1253, prob_convert_top10=top_agree(q8(pr), pr), logit_convert_top10=top_agree(q8(lg), lg),
    prob_rel_err=float(relerr(q8(pr), pr)))
out(1254, post_softmax_top10=top_agree(q8(pr), pr),
    pre_softmax_top10=top_agree(np.exp(q8(lg) - q8(lg).max(axis=1, keepdims=True)) / np.exp(q8(lg) - q8(lg).max(axis=1, keepdims=True)).sum(axis=1, keepdims=True), pr))
# 1255 FP4 chain: down vs up loss staging
down = q4(W); up = q8(down)
out(1255, down_only=float(relerr(down, W)), down_then_up=float(relerr(up, W)),
    up_stage_added=float(relerr(up, W) - relerr(down, W)))
# 1256 block-FP4 intermediate vs plain FP8 intermediate (target FP8)
out(1256, via_block_fp4=float(relerr(q8(q4(W, block=32)), W)), via_plain_fp8=float(relerr(q8(q8(W)), W)),
    direct=float(relerr(q8(W), W)))
# 1257 near-integer tensors via INT8
Cn = np.round(rng.standard_normal((512, 512)) * 20)  # counts-like
out(1257, direct=relerr(q8(Cn), Cn), via_int8=relerr(q8(qi8(Cn)), Cn), int8_alone=relerr(qi8(Cn), Cn))
# 1262 compounding across layers: weights vs activations
def chain_err(which, layers=8):
    x = rng.standard_normal((128, 256))
    ref = x.copy(); xc = x.copy()
    for _ in range(layers):
        Wl = rng.standard_normal((256, 256)) / 16
        ref = np.tanh(ref @ Wl)
        if which == 'weights': xc = np.tanh(xc @ q8(Wl))
        else: xc = np.tanh(q8(xc) @ Wl)
    return relerr(xc, ref)
out(1262, weights=float(chain_err('weights')), activations=float(chain_err('acts')))
# 1263 drift direction across a deep graph
x = rng.standard_normal((128, 256)); means = []
for _ in range(16):
    Wl = rng.standard_normal((256, 256)) / 16
    x = np.tanh(q8(x) @ Wl)
    means.append(float(x.mean()))
out(1263, mean_trajectory=[round(m, 4) for m in means], drift=float(means[-1] - means[0]))
# 1264/1265 rounding-mode chains: bias accumulation
def chain_bias(mode):
    x = rng.standard_normal((256, 256))
    tot = 0.0
    for _ in range(20):
        Wl = rng.standard_normal((256, 256)) / 16
        xn = q8_sr(x @ Wl) if mode == 'sr' else q8(x @ Wl)
        tot += float((xn - x @ Wl).mean())
        x = np.tanh(xn)
    return tot
out(1264, rne_bias=float(chain_bias('rne')), sr_bias=float(chain_bias('sr')))
Aw = rng.standard_normal((128, 256))
out(1265, uniform_rne=float(relerr(q8(Aw), Aw)), uniform_sr=float(np.mean([relerr(q8_sr(Aw), Aw) for _ in range(4)])))
# 1268 master FP32 vs BF16 checkpoint source
W32 = rng.standard_normal((512, 512)) * np.exp(rng.standard_normal((512, 512)) * 0.4)
out(1268, from_fp32=float(relerr(q8(W32), W32)), from_bf16=float(relerr(q8(bf16(W32)), W32)),
    bf16_rounding_alone=float(relerr(bf16(W32), W32)))
# 1275/1276 residual order
res_stream = rng.standard_normal((256, 512)) * 4
branch = rng.standard_normal((256, 512)) * 0.5
exact = res_stream + branch
a1 = bf16(q8(res_stream) + q8(branch))
a2 = q8(res_stream + branch)
a3 = bf16(q8(res_stream + q8(branch)))
out(1275, add_in_fp8_then_convert=float(relerr(a1, exact)), convert_sum=float(relerr(a2, exact)),
    branch_only_fp8=float(relerr(a3, exact)))
out(1276, order_convert_first=float(relerr(a1, exact)), order_add_first=float(relerr(bf16(res_stream + branch), exact)))
print('ALL DONE', flush=True)
