#!/usr/bin/env python3
"""Session 9 repair for TRAIN #1546: the first construction's stability
criterion (max sampled loss < 3.0) failed at every LR including 0.03 because
early streamed-batch losses spike past 3.0 transiently even in healthy runs.
Criterion v2: a run is stable iff all sampled losses are finite AND the
final eval loss is below the untrained level (~ln 8 = 2.08) by a wide
margin (< 1.0). Same miniature as train_h2.py."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/jobs'))
from fp8bulk import E4M3FN_B

CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/train_h2.jsonl')
def q8(x, f=E4M3FN_B):
    a = np.abs(x).max()
    if a == 0: return x.copy()
    s = a / f.max_finite
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=1, keepdims=True)
DIN, DH, NC = 32, 64, 8
class MLP:
    def __init__(self, rng):
        self.W1 = rng.standard_normal((DIN, DH)) * math.sqrt(2.0 / DIN); self.b1 = np.zeros(DH)
        self.W2 = rng.standard_normal((DH, NC)) * math.sqrt(2.0 / DH); self.b2 = np.zeros(NC)
    def params(self): return [self.W1, self.b1, self.W2, self.b2]
    def forward(self, x, prec='bf'):
        W1, W2 = self.W1, self.W2
        xq = x
        if prec == 'fp8': xq, W1, W2 = q8(x), q8(W1), q8(W2)
        h = np.maximum(xq @ W1 + self.b1, 0.0)
        if prec == 'fp8': h = q8(h)
        return softmax(h @ W2 + self.b2), h
    def loss_acc(self, x, y, prec='bf'):
        p, _ = self.forward(x, prec)
        p = np.clip(p, 1e-12, 1)
        return float(-np.log(p[np.arange(len(y)), y]).mean()), float((p.argmax(1) == y).mean())
    def step(self, x, y, lr, prec='bf'):
        p, h = self.forward(x, prec)
        n = len(y); dz = p.copy(); dz[np.arange(n), y] -= 1.0; dz /= n
        gW2 = h.T @ dz; gb2 = dz.sum(0)
        dh = (dz @ self.W2.T) * (h > 0)
        gW1 = x.T @ dh; gb1 = dh.sum(0)
        if prec == 'fp8': gW1, gW2 = q8(gW1), q8(gW2)
        for P, G in zip(self.params(), [gW1, gb1, gW2, gb2]): P -= lr * G
        return float(-np.log(np.clip(p[np.arange(n), y], 1e-12, 1)).mean())
def gen_centers(rng): return rng.standard_normal((NC, DIN)) * 1.15
def sample(rng, centers, n):
    y = rng.integers(0, NC, n)
    x = centers[y] + rng.standard_normal((n, DIN)) * 1.25
    flip = rng.random(n) < 0.05
    return x, np.where(flip, rng.integers(0, NC, n), y)

res = {}
detail = {}
for prec in ('bf', 'fp8'):
    for warm in (0, 200):
        best = None
        for lr in (0.03, 0.06, 0.12, 0.24, 0.48, 0.96):
            r2 = np.random.default_rng(59)
            cA = gen_centers(r2); m = MLP(r2)
            xe, ye = sample(np.random.default_rng(9), cA, 1024)
            ye = np.where(np.random.default_rng(10).random(1024) < 0.0, ye, ye)  # eval labels as-is
            finite = True; 
            for s in range(500):
                lr_t = lr * min(1.0, (s + 1) / max(warm, 1)) * (1 - 0.5 * s / 500)
                xb, yb = sample(r2, cA, 128)
                lc = m.step(xb, yb, lr_t, prec=prec)
                if not np.isfinite(lc): finite = False; break
            fl = m.loss_acc(xe, ye)[0] if finite else float('nan')
            detail[f'{prec}_w{warm}_lr{lr}'] = (round(fl, 3) if np.isfinite(fl) else 'diverged')
            if finite and fl < 1.0: best = lr
        res[f'{prec}_w{warm}_max_stable_lr'] = best
row = {'n': 1546, **res, 'detail': detail,
       'note': 'maximum stable peak LR by warmup x precision, criterion v2 (finite throughout + final eval loss < 1.0; v1 criterion was broken - early batch spikes past 3.0 failed every arm)'}
with open(CKP, 'a') as f: f.write(json.dumps(row, default=float) + '\n')
print('RESULT 1546 ' + json.dumps(res, default=float), flush=True)
print('ALL DONE', flush=True)
