#!/usr/bin/env python3
"""FP8-2000 session 9 (VM numpy): MIXED #1149 + #1198 distillation legs.
A BF16 teacher (small MLP on a fixed task) is distilled into students run
in BF16 and in emulated FP8 (weights+activations quantised per step).
#1149: does the FP8 student inherit the teacher's ERRORS (agreement with
the teacher on examples the teacher gets wrong) as faithfully as the BF16
student? #1198: same question in an online loop (teacher labels fresh
batches each round)."""
import json
import numpy as np
import sys, os
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B
rng = np.random.default_rng(11)
DIN, DH, NC = 24, 48, 5
CENTRES = np.random.default_rng(42).normal(0, 1.05, (NC, DIN))
def make_data(n, seed):
    r = np.random.default_rng(seed)
    y = r.integers(0, NC, n)
    x = (CENTRES[y] + r.normal(0, 1.4, (n, DIN)))/6.0
    return x.astype(np.float64), y, CENTRES
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z); return e/e.sum(1, keepdims=True)
class Net:
    def __init__(self, seed, fp8=False):
        r = np.random.default_rng(seed)
        self.W1 = r.normal(0, 1/np.sqrt(DIN), (DIN, DH)); self.b1 = np.zeros(DH)
        self.W2 = r.normal(0, 1/np.sqrt(DH), (DH, NC)); self.b2 = np.zeros(NC)
        self.fp8 = fp8
    def q(self, a):
        if not self.fp8: return a
        s = np.abs(a).max()/448.0
        if s == 0: return a
        _, dq, _ = E4M3FN_B.quantize(np.clip(a/s, -448, 448))
        return dq*s
    def fwd(self, x, train=False):
        h = np.tanh(x @ self.q(self.W1) + self.b1)
        if self.fp8: h = self.q(h)
        return h @ self.q(self.W2) + self.b2, h
    def step(self, x, target_p, lr=0.05):
        logits, h = self.fwd(x)
        p = softmax(logits)
        g = (p - target_p)/len(x)
        gW2 = h.T @ g; gb2 = g.sum(0)
        gh = (g @ self.W2.T)*(1 - h**2)
        gW1 = x.T @ gh; gb1 = gh.sum(0)
        self.W2 -= lr*gW2; self.b2 -= lr*gb2; self.W1 -= lr*gW1; self.b1 -= lr*gb1
        return float(-(target_p*np.log(p + 1e-12)).sum(1).mean())
    def predict(self, x):
        return self.fwd(x)[0].argmax(1)
Xtr, ytr, _ = make_data(1500, 1)
Xte, yte, _ = make_data(600, 2)
teacher = Net(3)
_rngn = np.random.default_rng(77)
_flip = _rngn.random(len(ytr)) < 0.08
ytr_t = np.where(_flip, _rngn.integers(0, NC, len(ytr)), ytr)
onehot = np.eye(NC)[ytr_t]
_r = np.random.default_rng(0)
for ep in range(60):
    idx = _r.permutation(len(Xtr))
    for s in range(0, len(Xtr), 128):
        b = idx[s:s+128]; teacher.step(Xtr[b], onehot[b], lr=0.1)
t_pred = teacher.predict(Xte)
t_acc = float((t_pred == yte).mean())
soft = softmax(teacher.fwd(Xtr)[0]/0.7)
res = {'teacher_acc': round(t_acc, 4)}
# offline distillation (#1149)
for nm, fp8 in (('bf16', False), ('fp8', True)):
    st = Net(4, fp8=fp8)
    for ep in range(40):
        idx = _r.permutation(len(Xtr))
        for s in range(0, len(Xtr), 128):
            b = idx[s:s+128]; st.step(Xtr[b], soft[b], lr=0.1)
    sp = st.predict(Xte)
    wrong_t = t_pred != yte
    res[f'{nm}_student_acc'] = round(float((sp == yte).mean()), 4)
    res[f'{nm}_agree_teacher'] = round(float((sp == t_pred).mean()), 4)
    res[f'{nm}_inherits_errors'] = round(float((sp[wrong_t] == t_pred[wrong_t]).mean()), 4) if wrong_t.any() else None
    print(nm, res[f'{nm}_student_acc'], res[f'{nm}_agree_teacher'], res[f'{nm}_inherits_errors'], flush=True)
# online distillation (#1198): fresh batch each round, teacher labels on the fly
for nm, fp8 in (('bf16', False), ('fp8', True)):
    st = Net(5, fp8=fp8)
    for rd in range(30):
        xb, _, _ = make_data(200, 100 + rd)
        tb = softmax(teacher.fwd(xb)[0]/0.7)
        for i in range(4): st.step(xb, tb, lr=0.05)
    sp = st.predict(Xte)
    wrong_t = t_pred != yte
    res[f'online_{nm}_acc'] = round(float((sp == yte).mean()), 4)
    res[f'online_{nm}_inherits'] = round(float((sp[wrong_t] == t_pred[wrong_t]).mean()), 4) if wrong_t.any() else None
    print('online', nm, res[f'online_{nm}_acc'], res[f'online_{nm}_inherits'], flush=True)
print('RESULT ' + json.dumps(res), flush=True)
