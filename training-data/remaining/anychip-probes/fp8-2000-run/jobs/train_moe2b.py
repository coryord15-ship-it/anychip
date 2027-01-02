#!/usr/bin/env python3
"""Session 9 repair for MoE training cells 1560/1562/1563.
v1 (train_moe2.py) applied per-token SGD updates at batch-LR inside the
batch loop (96 hot updates per step); the model never learned (test acc
0.179 ~ chance 0.167), so its routing numbers measured gradient noise, not
training. v2 accumulates gradients over the batch and applies one update
per step - the train_h2 convention. Same miniature, same quantiser."""
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B

CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/train_moe2.jsonl')
CK = open(CKP, 'a')
T0 = time.time()
def out(n, **kw):
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:330], flush=True)
    print(f'[{time.time()-T0:6.1f}s] done {n}', flush=True)
def q8(x, f=E4M3FN_B):
    a = np.abs(x).max()
    if a == 0: return x.copy()
    s = a / f.max_finite
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=-1, keepdims=True)

DIN, DH, NE, TOPK, NC = 24, 32, 8, 2, 6
class MoE:
    def __init__(self, rng):
        self.Wr = rng.standard_normal((DIN, NE)) * 0.7
        self.E = [rng.standard_normal((DIN, DH)) * math.sqrt(2 / DIN) for _ in range(NE)]
        self.V = [rng.standard_normal((DH, NC)) * math.sqrt(2 / DH) for _ in range(NE)]
    def route(self, x, prec='bf'):
        Wr = q8(self.Wr) if prec == 'fp8' else self.Wr
        logits = x @ Wr
        if prec == 'fp8': logits = q8(logits)
        p = softmax(logits)
        top = np.argsort(-p, axis=1)[:, :TOPK]
        return p, top
    def forward(self, x, prec='bf'):
        p, top = self.route(x, prec)
        outv = np.zeros((len(x), NC))
        for i in range(len(x)):
            for k in range(TOPK):
                e = top[i, k]
                W = q8(self.E[e]) if prec == 'fp8' else self.E[e]
                V = q8(self.V[e]) if prec == 'fp8' else self.V[e]
                outv[i] += p[i, e] * (np.maximum(x[i] @ W, 0) @ V)
        return softmax(outv)
    def train_batch(self, x, y, lr, prec='bf'):
        n = len(x)
        p_r, top = self.route(x, prec)
        hs, outs = {}, np.zeros((n, NC))
        for i in range(n):
            for k in range(TOPK):
                e = top[i, k]
                W = q8(self.E[e]) if prec == 'fp8' else self.E[e]
                V = q8(self.V[e]) if prec == 'fp8' else self.V[e]
                h = np.maximum(x[i] @ W, 0)
                hs[(i, e)] = h
                outs[i] += p_r[i, e] * (h @ V)
        probs = softmax(outs)
        dz = probs.copy(); dz[np.arange(n), y] -= 1.0; dz /= n
        gE = [np.zeros_like(W) for W in self.E]; gV = [np.zeros_like(V) for V in self.V]
        gWr = np.zeros_like(self.Wr)
        for i in range(n):
            dall = np.zeros(NE)
            for k in range(TOPK):
                e = top[i, k]
                V = q8(self.V[e]) if prec == 'fp8' else self.V[e]
                gout = dz[i] * p_r[i, e]
                gV[e] += np.outer(hs[(i, e)], gout)
                dh = (gout @ V.T) * (hs[(i, e)] > 0)
                gE[e] += np.outer(x[i], dh)
                dall[e] = float(dz[i] @ (hs[(i, e)] @ V))
            glogit = p_r[i] * (dall - float(p_r[i] @ dall))
            gWr += np.outer(x[i], glogit)
        for e in range(NE):
            self.V[e] -= lr * (q8(gV[e]) if prec == 'fp8' else gV[e])
            self.E[e] -= lr * (q8(gE[e]) if prec == 'fp8' else gE[e])
        self.Wr -= lr * (q8(gWr) if prec == 'fp8' else gWr)
        return float(-np.log(np.clip(probs[np.arange(n), y], 1e-12, 1)).mean())

def moe_data(rng, n, nc=NC):
    centers = rng.standard_normal((nc, DIN)) * 1.2
    y = rng.integers(0, nc, n)
    x = centers[y] + rng.standard_normal((n, DIN)) * 1.1
    return x, y

res = {}
for prec in ('bf', 'fp8'):
    rng = np.random.default_rng(201)
    m = MoE(rng)
    xt, yt = moe_data(np.random.default_rng(202), 1024)
    ent0 = None
    for s in range(400):
        xb, yb = moe_data(rng, 96)
        m.train_batch(xb, yb, 0.05, prec=prec)
        if s == 0:
            p, _ = m.route(xt, prec)
            ent0 = float(-(p * np.log(np.clip(p, 1e-12, 1))).sum(1).mean())
    p, top = m.route(xt, prec)
    entF = float(-(p * np.log(np.clip(p, 1e-12, 1))).sum(1).mean())
    cntF = np.bincount(top.reshape(-1), minlength=NE) / top.size
    probs = m.forward(xt, prec)
    res[prec] = {'router_entropy_init': round(ent0, 4), 'router_entropy_final': round(entF, 4),
                 'load_min': round(float(cntF.min()), 4), 'load_max': round(float(cntF.max()), 4),
                 'dead_experts_lt1pct': int((cntF < 0.01).sum()),
                 'test_acc': round(float((probs.argmax(1) == yt).mean()), 4)}
out(1560, **res, note='v2 (batch-accumulated gradients; v1 per-token updates never learned, superseded): MoE training router entropy shift and load balance after 400 steps, FP8 vs BF16')
out(1562, **{f'{k}_dead': v['dead_experts_lt1pct'] for k, v in res.items()},
    **{f'{k}_load_min': v['load_min'] for k, v in res.items()},
    note='v2: expert collapse (<1% of tokens) after real training, by precision')

res = {}
for prec in ('bf', 'fp8'):
    for drop in (0.0, 0.25):
        rng = np.random.default_rng(203)
        m = MoE(rng)
        xt, yt = moe_data(np.random.default_rng(204), 768)
        losses = []
        for s in range(300):
            xb, yb = moe_data(rng, 96)
            if drop > 0:
                p_r, top = m.route(xb, prec)
                cap = int((1 - drop) * len(xb) * TOPK / NE)
                cnt = np.zeros(NE, int); keep = np.ones(len(xb), bool)
                for i in range(len(xb)):
                    if any(cnt[top[i, k]] >= cap for k in range(TOPK)): keep[i] = False
                    else:
                        for k in range(TOPK): cnt[top[i, k]] += 1
                xb, yb = xb[keep], yb[keep]
            losses.append(m.train_batch(xb, yb, 0.05, prec=prec))
        probs = m.forward(xt, prec)
        res[f'{prec}_drop{int(drop*100)}'] = {'final_train_loss': round(float(np.mean(losses[-20:])), 4),
                                              'test_acc': round(float((probs.argmax(1) == yt).mean()), 4)}
out(1563, **res, note='v2: token dropping (25% capacity overflow) x FP8 interaction after real training')
print('ALL DONE', flush=True)
