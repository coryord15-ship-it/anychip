#!/usr/bin/env python3
"""FP8-2000 session 9, MoE training + adapter miniatures (VM numpy).

Cells: 1560, 1562, 1563 (MoE training dynamics), 1426 (per-expert adapter
rank allocation: sensitivity vs heat), 1337 (adapters compensating a fixed
FP8 attention error), 1482 (adapted layers' FP8 sensitivity change).
All FP8 via the verified bulk quantiser; constructions disclosed per cell.
"""
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B

CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/train_moe2.jsonl')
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
def q8(x, f=E4M3FN_B):
    a = np.abs(x).max()
    if a == 0: return x.copy()
    s = a / f.max_finite
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=-1, keepdims=True)

# ============================================================ MoE miniature
DIN, DH, NE, TOPK, NC = 24, 32, 8, 2, 6
class MoE:
    def __init__(self, rng):
        self.Wr = rng.standard_normal((DIN, NE)) * 0.7          # router
        self.E = [rng.standard_normal((DIN, DH)) * math.sqrt(2 / DIN) for _ in range(NE)]
        self.V = [rng.standard_normal((DH, NC)) * math.sqrt(2 / DH) for _ in range(NE)]
        self.load = np.zeros(NE)
    def route(self, x, prec='bf'):
        Wr = q8(self.Wr) if prec == 'fp8' else self.Wr
        logits = x @ Wr
        if prec == 'fp8': logits = q8(logits)
        p = softmax(logits)
        top = np.argsort(-p, axis=1)[:, :TOPK]
        return p, top
    def forward(self, x, prec='bf', drop_rate=0.0, rng=None):
        p, top = self.route(x, prec)
        outv = np.zeros((len(x), NC))
        used = np.zeros(NE)
        for i in range(len(x)):
            for k in range(TOPK):
                e = top[i, k]
                W = q8(self.E[e]) if prec == 'fp8' else self.E[e]
                V = q8(self.V[e]) if prec == 'fp8' else self.V[e]
                h = np.maximum(x[i] @ W, 0)
                outv[i] += p[i, e] * (h @ V)
                used[e] += 1
        return softmax(outv), used
    def train_step(self, x, y, lr, prec='bf', drop_rate=0.0, rng=None):
        """Numerical-gradient-free step: train router + experts with a simple
        SGD on the experts via backprop through the chosen experts only, and
        a load-balancing-free router update via the softmax Jacobian on the
        mixed output. Miniature-grade: disclosed."""
        p_r, top = self.route(x, prec)
        n = len(x)
        # forward with cache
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
        gWr = np.zeros_like(self.Wr)
        for i in range(n):
            for k in range(TOPK):
                e = top[i, k]
                V = q8(self.V[e]) if prec == 'fp8' else self.V[e]
                W = q8(self.E[e]) if prec == 'fp8' else self.E[e]
                gout = dz[i] * p_r[i, e]
                gV = np.outer(hs[(i, e)], gout)
                dh = (gout @ V.T) * (hs[(i, e)] > 0)
                gW = np.outer(x[i], dh)
                self.V[e] -= lr * (q8(gV) if prec == 'fp8' else gV)
                self.E[e] -= lr * (q8(gW) if prec == 'fp8' else gW)
                # router grad: d out / d p_e = expert output; chain via softmax
                expert_out = hs[(i, e)] @ V
                dp = float(dz[i] @ expert_out)
                glogit = p_r[i].copy() * (-dp); glogit[e] += dp * p_r[i, e] * 0 + dp - dp * p_r[i, e]
                # simpler correct form: dL/dlogit_j = p_j * (dL/dp_j - sum_k p_k dL/dp_k)
                dall = np.zeros(NE)
                for kk in range(TOPK):
                    ee = top[i, kk]
                    VV = q8(self.V[ee]) if prec == 'fp8' else self.V[ee]
                    dall[ee] = float(dz[i] @ (hs[(i, ee)] @ VV))
                glogit = p_r[i] * (dall - float(p_r[i] @ dall))
                gWr += np.outer(x[i], glogit) / n
        self.Wr -= lr * (q8(gWr) if prec == 'fp8' else gWr)
        return float(-np.log(np.clip(probs[np.arange(n), y], 1e-12, 1)).mean())

def moe_data(rng, n, nc=NC):
    centers = rng.standard_normal((nc, DIN)) * 1.2
    y = rng.integers(0, nc, n)
    x = centers[y] + rng.standard_normal((n, DIN)) * 1.1
    return x, y, centers

res = {}
for prec in ('bf', 'fp8'):
    rng = np.random.default_rng(201)
    m = MoE(rng)
    xt, yt, _ = moe_data(np.random.default_rng(202), 1024)
    ent0 = None; loads = []
    for s in range(300):
        xb, yb, _ = moe_data(rng, 96)
        m.train_step(xb, yb, 0.05, prec=prec)
        if s % 60 == 0:
            p, top = m.route(xt, prec)
            ent = float(-(p * np.log(np.clip(p, 1e-12, 1))).sum(1).mean())
            cnt = np.bincount(top.reshape(-1), minlength=NE) / top.size
            loads.append(cnt)
            if ent0 is None: ent0 = ent
    p, top = m.route(xt, prec)
    entF = float(-(p * np.log(np.clip(p, 1e-12, 1))).sum(1).mean())
    cntF = np.bincount(top.reshape(-1), minlength=NE) / top.size
    probs, _ = m.forward(xt, prec)
    res[prec] = {'router_entropy_init': round(ent0, 4), 'router_entropy_final': round(entF, 4),
                 'load_min': round(float(cntF.min()), 4), 'load_max': round(float(cntF.max()), 4),
                 'dead_experts_lt1pct': int((cntF < 0.01).sum()),
                 'test_acc': round(float((probs.argmax(1) == yt).mean()), 4)}
out(1560, **res, note='MoE training: router entropy shift and expert load balance after 300 steps, FP8 (router logits + experts quantised) vs BF16')
out(1562, **{f'{k}_dead': v['dead_experts_lt1pct'] for k, v in res.items()},
    **{f'{k}_load_min': v['load_min'] for k, v in res.items()},
    note='expert collapse: experts receiving <1% of tokens after training, by precision')

# 1563 token dropping interaction: capacity factor drops overflow tokens
res = {}
for prec in ('bf', 'fp8'):
    for drop in (0.0, 0.25):
        rng = np.random.default_rng(203)
        m = MoE(rng)
        xt, yt, _ = moe_data(np.random.default_rng(204), 768)
        # emulate dropping: tokens beyond per-expert capacity are skipped in the loss
        losses = []
        for s in range(200):
            xb, yb, _ = moe_data(rng, 96)
            p_r, top = m.route(xb, prec)
            keep = np.ones(len(xb), bool)
            if drop > 0:
                cap = int((1 - drop) * len(xb) * TOPK / NE)
                cnt = np.zeros(NE, int)
                for i in range(len(xb)):
                    over = any(cnt[top[i, k]] >= cap for k in range(TOPK))
                    if over: keep[i] = False
                    else:
                        for k in range(TOPK): cnt[top[i, k]] += 1
            lc = m.train_step(xb[keep], yb[keep], 0.05, prec=prec)
            losses.append(lc)
        probs, _ = m.forward(xt, prec)
        res[f'{prec}_drop{int(drop*100)}'] = {'final_train_loss': round(float(np.mean(losses[-20:])), 4),
                                              'test_acc': round(float((probs.argmax(1) == yt).mean()), 4)}
out(1563, **res, note='token dropping (25% capacity overflow dropped) x FP8: loss/accuracy interaction vs no-drop arms')

# ============================================================ 1426 adapter allocation
rng = np.random.default_rng(301)
# fixture MoE layer: per-expert solo FP8 damage + heat from a routing record
NE2, D2 = 8, 128
experts = [rng.standard_normal((D2, D2)) * 0.3 for _ in range(NE2)]
heat = np.array([0.30, 0.22, 0.16, 0.12, 0.08, 0.06, 0.04, 0.02])
x = rng.standard_normal((4096, D2))
solo, routed_dmg = [], []
for e in range(NE2):
    ref = np.maximum(x @ experts[e], 0)
    got = np.maximum(x @ q8(experts[e]), 0)
    solo.append(float(np.sqrt((((ref - got) ** 2).sum()) / ((ref ** 2).sum()))))
solo = np.array(solo)
# adapters: rank-r correction trained by ridge fit on the expert's residual error
def adapter_recovery(e, r, n=2048):
    xx = rng.standard_normal((n, D2))
    ref = np.maximum(xx @ experts[e], 0)
    got = np.maximum(xx @ q8(experts[e]), 0)
    resid = ref - got
    # rank-r adapter on the input side: fit U V^T x ~ resid via SVD of the LS solution
    A = np.linalg.lstsq(xx, resid, rcond=None)[0]
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    approx = (xx @ (U[:, :r] * S[:r]) @ Vt[:r])
    return float(np.sqrt((((resid - approx) ** 2).sum()) / ((ref ** 2).sum())))
RANK = 16  # total rank budget = 2 per expert average
def allocate(weights):
    w = weights / weights.sum()
    return np.maximum(1, np.round(w * RANK * NE2 / NE2 * NE2 / NE2 * 2).astype(int))  # ~RANK total
alloc_sens = np.array([8, 4, 2, 1, 1, 0, 0, 0])     # by solo damage order (descending)
alloc_heat = np.array([8, 4, 2, 1, 1, 0, 0, 0])[np.argsort(np.argsort(-heat))]  # placeholder replaced below
order_sens = np.argsort(-solo); order_heat = np.argsort(-heat)
alloc_sens = np.zeros(NE2, int); alloc_heat = np.zeros(NE2, int)
for rank_budget, order, alloc in [(16, order_sens, alloc_sens), (16, order_heat, alloc_heat)]:
    left = rank_budget
    for i, e in enumerate(order):
        give = min(left, max(1, rank_budget // (2 ** i))) if i < 4 else 0
        alloc[e] = give; left -= give
        if left <= 0: break
rec = {}
for name, alloc in [('by_sensitivity', alloc_sens), ('by_heat', alloc_heat)]:
    tot = 0.0
    for e in range(NE2):
        after = adapter_recovery(e, alloc[e]) if alloc[e] > 0 else solo[e]
        tot += heat[e] * after
    base = float((heat * solo).sum())
    rec[name] = {'weighted_damage_after': round(tot, 5), 'recovery_share': round(1 - tot / base, 4),
                 'alloc': alloc.tolist()}
out(1426, solo_damage=[round(float(v), 4) for v in solo], heat=heat.tolist(), **rec,
    note='fixture MoE: rank-16 total adapter budget allocated by per-expert FP8 sensitivity vs by expert heat; verdict = heat-weighted damage recovered')

# ============================================================ 1337 adapters on FP8 attention
rng = np.random.default_rng(401)
D3, NH, L = 64, 4, 96
Wq = rng.standard_normal((D3, D3)) * 0.25; Wk = rng.standard_normal((D3, D3)) * 0.25
Wv = rng.standard_normal((D3, D3)) * 0.25; Wo = rng.standard_normal((D3, D3)) * 0.25
def attn(x, fp8=False, adapter=None):
    Q = x @ (q8(Wq) if fp8 else Wq); K = x @ (q8(Wk) if fp8 else Wk); V = x @ (q8(Wv) if fp8 else Wv)
    if fp8: Q, K, V = q8(Q), q8(K), q8(V)
    s = softmax(Q @ K.T / math.sqrt(D3))
    if fp8: s = q8(s)
    o = (s @ V) @ Wo
    if adapter is not None:
        A, B = adapter
        o = o + (x @ A) @ B
    return o
xs = rng.standard_normal((L, D3))
ref = attn(xs, fp8=False)
base = attn(xs, fp8=True)
def relerr(a, b): return float(np.sqrt((((a - b) ** 2).sum()) / ((b ** 2).sum())))
dmg0 = relerr(base, ref)
# train a rank-8 adapter (ridge closed form on residual) with FP8 attention frozen
resid = ref - base
A = np.linalg.lstsq(xs, resid, rcond=None)[0]
U, S, Vt = np.linalg.svd(A, full_matrices=False)
r = 8
adapter = ((U[:, :r] * S[:r]), Vt[:r])
dmg1 = relerr(attn(xs, fp8=True, adapter=adapter), ref)
# held-out tokens
xs2 = rng.standard_normal((L, D3))
ref2 = attn(xs2, fp8=False); base2 = attn(xs2, fp8=True)
dmg0h = relerr(base2, ref2); dmg1h = relerr(attn(xs2, fp8=True, adapter=adapter), ref2)
out(1337, damage_before=round(dmg0, 4), damage_after_adapter=round(dmg1, 4),
    heldout_before=round(dmg0h, 4), heldout_after=round(dmg1h, 4),
    note='single attention block fixture: rank-8 adapter fitted on the FP8-attention residual (FP8 error frozen) - how much of the fixed FP8 attention damage an adapter can absorb, train + held-out tokens')

# ============================================================ 1482 adapted-layer sensitivity
rng = np.random.default_rng(501)
D4 = 48
layers = [rng.standard_normal((D4, D4)) * 0.35 for _ in range(6)]
xin = rng.standard_normal((2048, D4))
def chain(x, qs=(), adapters=None):
    h = x
    for i, W in enumerate(layers):
        Wq_ = q8(W) if i in qs else W
        h = np.maximum(h @ Wq_, 0)
        if adapters and i in adapters:
            A, B = adapters[i]
            h = h + (h @ A) @ B
    return h
def solo_damage(i, adapters=None):
    ref = chain(xin, adapters=adapters)
    got = chain(xin, qs=(i,), adapters=adapters)
    return float(np.sqrt((((ref - got) ** 2).sum()) / ((ref ** 2).sum())))
before = [solo_damage(i) for i in range(6)]
# fine-tune adapters on layers 1 and 4 (ridge on the chain residual for a shifted input dist)
xshift = xin * 1.3 + 0.2
target = chain(xshift)
adapters = {}
for li in (1, 4):
    # fit adapter so the adapted chain output moves toward the unquantised target on shifted data
    h_in = xshift
    for i in range(li):
        h_in = np.maximum(h_in @ layers[i], 0)
    base_out = chain(xshift)
    resid = target - base_out  # zero by construction for unquantised; use FP8-chain residual instead
    fp8_out = chain(xshift, qs=tuple(range(6)))
    resid = base_out - fp8_out
    A = np.linalg.lstsq(h_in, resid, rcond=None)[0]
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    adapters[li] = ((U[:, :6] * S[:6]), Vt[:6])
after = [solo_damage(i, adapters=adapters) for i in range(6)]
out(1482, damage_before=[round(v, 4) for v in before], damage_after=[round(v, 4) for v in after],
    adapted_layers=[1, 4],
    note='6-layer miniature chain: solo-layer FP8 damage before vs after rank-6 adapters are fitted on layers 1 and 4 (adapters fitted against the all-FP8 chain residual on shifted data)')
print('ALL DONE', flush=True)
