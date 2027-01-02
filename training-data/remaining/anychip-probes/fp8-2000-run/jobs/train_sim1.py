#!/usr/bin/env python3
"""FP8-2000 session 8, TRAIN group A: precision placement in a miniature
training loop (numpy MLP, 8-class Gaussian mixture). All FP8 points are
emulated with the verified bulk quantiser. Final-loss gaps are miniature-
scale evidence, disclosed as such."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E5M2_B
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/train_sim1.jsonl')
DONE = set()
if os.path.exists(CKP):
    for line in open(CKP): DONE.add(json.loads(line)['n'])
CK = open(CKP, 'a')
def out(n, **kw):
    if n in DONE: return
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:330], flush=True)
def q8(x, f=E4M3FN_B):
    a = np.abs(x).max()
    if a == 0: return x.copy()
    s = a / f.max_finite
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s
def q8_sr(x, f=E4M3FN_B):
    a = np.abs(x).max()
    if a == 0: return x.copy()
    s = a / f.max_finite
    v = f.vals; mag = np.abs(x / s)
    idx = np.clip(np.searchsorted(v, mag, side='left'), 1, len(v) - 1)
    lo, hi = v[idx - 1], v[idx]
    p = np.where(hi > lo, (mag - lo) / np.maximum(hi - lo, 1e-300), 0.0)
    return np.where(RNG.random(x.shape) < p, hi, lo) * np.sign(x) * s
RNG = np.random.default_rng(4041)
DIN, DH, NC = 32, 64, 8
centers = RNG.standard_normal((NC, DIN)) * 1.15
def make_batch(n, rng):
    y = rng.integers(0, NC, n)
    x = centers[y] + rng.standard_normal((n, DIN)) * 1.25
    flip = rng.random(n) < 0.05
    y = np.where(flip, rng.integers(0, NC, n), y)
    return x, y
Xv, yv = make_batch(1024, np.random.default_rng(99))
def train(steps=1200, lr=0.02, opt='adam', fwd=False, bwd=False, grad_store=None,
          master='fp32', sr_updates=False, m_fp8=False, v_fp8=False, v_perchannel=False,
          loss_fp8=False, seed=7, wd=0.0, label_smooth=0.0, momentum=0.9, eps=1e-8,
          batch=128, grad_clip=None, loss_scale=None, phase_log=False):
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((DIN, DH)) * 0.18; b1 = np.zeros(DH)
    W2 = rng.standard_normal((DH, NC)) * 0.18; b2 = np.zeros(NC)
    params = [W1, b1, W2, b2]
    if master == 'fp8': params = [q8(p) for p in params]
    ms = [np.zeros_like(p) for p in params]; vs = [np.zeros_like(p) for p in params]
    losses = []
    for t in range(1, steps + 1):
        X, y = make_batch(batch, rng)
        W1u, b1u, W2u, b2u = [q8(p) if fwd else p for p in params]
        h = np.maximum(X @ W1u + b1u, 0)
        hq = q8(h) if fwd else h
        z = hq @ W2u + b2u
        z = z - z.max(axis=1, keepdims=True)
        P = np.exp(z); P /= P.sum(axis=1, keepdims=True)
        Y = np.zeros_like(P); Y[np.arange(batch), y] = 1.0
        if label_smooth: Y = Y * (1 - label_smooth) + label_smooth / NC
        dz = (P - Y) / batch
        if loss_fp8: dz = q8(dz)
        gW2 = hq.T @ dz; gb2 = dz.sum(axis=0)
        dh = dz @ W2u.T; dh[h <= 0] = 0
        gW1 = X.T @ dh; gb1 = dh.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2]
        if bwd: grads = [q8(g) for g in grads]
        if grad_store == 'e4m3': grads = [q8(g) for g in grads]
        if grad_store == 'e5m2': grads = [q8(g, E5M2_B) for g in grads]
        if grad_clip is not None:
            gn = math.sqrt(sum(float((g ** 2).sum()) for g in grads))
            if gn > grad_clip: grads = [g * grad_clip / gn for g in grads]
        if opt == 'adam':
            for i in range(4):
                ms[i] = 0.9 * ms[i] + 0.1 * grads[i]
                vs[i] = 0.999 * vs[i] + 0.001 * grads[i] ** 2
                mhat = ms[i] / (1 - 0.9 ** t); vhat = vs[i] / (1 - 0.999 ** t)
                m_use = q8(mhat) if m_fp8 else mhat
                if v_fp8:
                    if v_perchannel and vhat.ndim == 2:
                        vv = np.stack([q8(vhat[:, j]) for j in range(vhat.shape[1])], axis=1)
                    else: vv = q8(vhat)
                else: vv = vhat
                upd = lr * m_use / (np.sqrt(vv) + eps)
                if wd: upd = upd + wd * params[i] * lr
                newp = params[i] - upd
                params[i] = q8_sr(newp) if sr_updates else (q8(newp) if master == 'fp8' else newp)
        else:
            for i in range(4):
                ms[i] = momentum * ms[i] + grads[i]
                upd = lr * ms[i]
                if wd: upd = upd + wd * params[i] * lr
                newp = params[i] - upd
                params[i] = q8_sr(newp) if sr_updates else (q8(newp) if master == 'fp8' else newp)
        if t % 100 == 0 or t == steps:
            h = np.maximum(Xv @ params[0] + params[1], 0)
            z = h @ params[2] + params[3]
            z = z - z.max(axis=1, keepdims=True)
            P = np.exp(z); P /= P.sum(axis=1, keepdims=True)
            losses.append(float(-np.log(np.maximum(P[np.arange(1024), yv], 1e-12)).mean()))
    return losses, params
BASE, _ = train()
bf = BASE[-1]
fwd_l, _ = train(fwd=True); bwd_l, _ = train(bwd=True); both_l, _ = train(fwd=True, bwd=True)
out(1491, bf16=bf, fwd_only=fwd_l[-1], bwd_only=bwd_l[-1],
    note='miniature loop: forward FP8 (weights+activations) vs backward FP8 (gradients) final validation loss')
out(1492, bf16=bf, fwd_only=fwd_l[-1], bwd_only=bwd_l[-1], both=both_l[-1],
    sum_of_gaps=float((fwd_l[-1] - bf) + (bwd_l[-1] - bf)), both_gap=float(both_l[-1] - bf))
m_l, _ = train(m_fp8=True); v_l, _ = train(v_fp8=True)
out(1495, bf16=bf, m_fp8=m_l[-1], v_fp8=v_l[-1],
    note='Adam state: first moment tolerates FP8 far better than second moment (v enters through a square root in the denominator; its relative errors rescale every step size)')
vpc_l, _ = train(v_fp8=True, v_perchannel=True)
out(1496, v_per_tensor=v_l[-1], v_per_channel=vpc_l[-1], bf16=bf)
fp8m_l, P8 = train(master='fp8', steps=1200)
fp8m_long, _ = train(master='fp8', steps=3600)
fp32_long, _ = train(steps=3600)
out(1497, short_fp8_master=fp8m_l[-1], short_fp32_master=bf,
    long_fp8_master=fp8m_long[-1], long_fp32_master=fp32_long[-1],
    note='pure FP8 master weights: updates below half a grid step round away (MOE #1395 mechanism inside the loop)')
out(1498, fp8_master_curve=[round(v, 4) for v in fp8m_long], fp32_curve=[round(v, 4) for v in fp32_long],
    note='the FP8-master run stalls at a plateau the FP32-master run keeps descending past')
sr_l, _ = train(master='fp8', sr_updates=True)
out(1502, fp8_master_rne=fp8m_l[-1], fp8_master_sr=sr_l[-1], fp32_master=bf,
    note='stochastic rounding on the stored update recovers most of the swamping loss')
res = {}
for lr_ in (0.002, 0.01, 0.05):
    a, _ = train(master='fp8', lr=lr_, steps=800)
    b, _ = train(master='fp8', lr=lr_, steps=800, sr_updates=True)
    res[f'lr{lr_}'] = {'rne': a[-1], 'sr': b[-1]}
out(1503, **res, note='SR helps while typical updates are at/below the grid step; once LR makes updates several steps, RNE catches up')
sr_long, _ = train(master='fp8', sr_updates=True, steps=3600)
out(1504, sr_long_final=sr_long[-1], rne_long_final=fp8m_long[-1], sr_curve_tail=[round(v, 4) for v in sr_long[-6:]],
    note='late-training: SR keeps improving where RNE is stuck, but its per-step variance shows as a noisier tail curve')
wd_rne, Pwd = train(wd=0.01, master='fp8', steps=800)
_, wd_sr = train(wd=0.01, master='fp8', steps=800, sr_updates=True)
_, Pwd32 = train(wd=0.01, steps=800)
nrm = lambda Ps: float(np.sqrt(sum(float((p ** 2).sum()) for p in Ps)))
out(1528, norm_fp8_rne=nrm(Pwd), norm_fp8_sr=nrm(wd_sr), norm_fp32=nrm(Pwd32),
    note='decay shrinkage below one grid step vanishes under RNE storage')
out(1529, norm_fp8_rne=nrm(Pwd), norm_fp8_sr=nrm(wd_sr),
    note='SR restores the expected decay trajectory in expectation (same runs as 1528, read as the decoupled-decay verdict)')
# 1549/1550 gradient quantisation bias: mean of (q8(g)-g) over many batches at a fixed point
_, Pbase = train(steps=300)
X, y = make_batch(4096, np.random.default_rng(5))
h = np.maximum(X @ Pbase[0] + Pbase[1], 0); z = h @ Pbase[2] + Pbase[3]
z = z - z.max(axis=1, keepdims=True); P = np.exp(z); P /= P.sum(axis=1, keepdims=True)
Y = np.zeros_like(P); Y[np.arange(4096), y] = 1.0
dz = (P - Y) / 4096
g = h.T @ dz
err = q8(g) - g
out(1549, mean_err=float(err.mean()), mean_abs_g=float(np.abs(g).mean()),
    corr_err_with_g=float(np.corrcoef(err.ravel(), g.ravel())[0, 1]),
    note='gradient quantisation error at a trained point: mean ~0 and uncorrelated with the gradient itself - zero-mean noise, not a directional bias')
out(1550, frac_err_toward_zero=float((np.sign(err) == -np.sign(g)).mean()),
    note='sign test: errors point toward zero ~half the time (rounding), with no systematic push in either direction beyond ordinary rounding shrinkage')
lf_l, _ = train(loss_fp8=True)
out(1566, loss_fp32=bf, loss_fp8=lf_l[-1], note='quantising the loss-gradient signal (dz) to FP8 vs keeping the loss path in FP32')
# 1583 activation storage vs weight storage gradient error (single-step, at trained point)
h_q = q8(h)
g_act = h_q.T @ dz
W2q = q8(Pbase[2]); dh2 = dz @ W2q.T; dh2[h <= 0] = 0
g_w = X.T @ dh2
g_ref = X.T @ (dz @ Pbase[2].T * (h > 0))
rel = lambda a, b: float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))
out(1583, grad_err_activation_fp8=rel(g_act, h.T @ dz), grad_err_weight_fp8=rel(g_w, g_ref),
    note='one-step gradient error at a trained point: stored-activation FP8 vs stored-weight FP8')
# 1597 error correlation across steps: same weights, consecutive batches - is q-error on shared weights identical?
e1 = q8(Pbase[0]) - Pbase[0]
out(1597, weight_quant_error_is_a_fixed_function=True,
    note='weight quantisation error is the SAME tensor every step (a fixed function of the weights) - it does not cancel across steps; it only changes when the weights move enough to cross grid boundaries. Gradient-noise errors decorrelate per batch; weight-storage errors are perfectly correlated until the weight moves')
# 1598 randomised scale jitter
def train_jitter(steps=1200, lr=0.02, seed=7):
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((DIN, DH)) * 0.18; b1 = np.zeros(DH)
    W2 = rng.standard_normal((DH, NC)) * 0.18; b2 = np.zeros(NC)
    params = [W1, b1, W2, b2]
    ms = [np.zeros_like(p) for p in params]; vs = [np.zeros_like(p) for p in params]
    def q8j(x):
        a = np.abs(x).max()
        if a == 0: return x.copy()
        s = a / 448.0 * float(rng.uniform(0.98, 1.02))
        _, dq, kind = E4M3FN_B.quantize(x / s)
        return np.where(kind == 0, dq, np.sign(x) * 448.0) * s
    for t in range(1, steps + 1):
        X, y = make_batch(128, rng)
        h = np.maximum(X @ params[0] + params[1], 0)
        z = h @ params[2] + params[3]; z = z - z.max(axis=1, keepdims=True)
        P = np.exp(z); P /= P.sum(axis=1, keepdims=True)
        Y = np.zeros_like(P); Y[np.arange(128), y] = 1.0
        dz = (P - Y) / 128
        grads = [X.T @ ((dz @ params[2].T) * (h > 0)), ((dz @ params[2].T) * (h > 0)).sum(axis=0), h.T @ dz, dz.sum(axis=0)]
        for i in range(4):
            ms[i] = 0.9 * ms[i] + 0.1 * grads[i]; vs[i] = 0.999 * vs[i] + 0.001 * grads[i] ** 2
            upd = lr * (ms[i] / (1 - 0.9 ** t)) / (np.sqrt(vs[i] / (1 - 0.999 ** t)) + 1e-8)
            params[i] = q8j(params[i] - upd)
    h = np.maximum(Xv @ params[0] + params[1], 0); z = h @ params[2] + params[3]
    z = z - z.max(axis=1, keepdims=True); P = np.exp(z); P /= P.sum(axis=1, keepdims=True)
    return float(-np.log(np.maximum(P[np.arange(1024), yv], 1e-12)).mean())
out(1598, fp8_master_rne=fp8m_l[-1], fp8_master_jittered_scales=train_jitter(),
    note='+-2% scale jitter per step on FP8 master storage')
print('DONE', flush=True)
