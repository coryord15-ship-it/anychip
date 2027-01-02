#!/usr/bin/env python3
"""FP8-2000 session 9, TRAIN stateful harness (VM numpy).

Extends session 8's train_sim miniature with the state controls it lacked:
fixed datasets, two-phase pretrain/fine-tune, mid-run precision switching,
per-example learning tracking, frequency-banded knowledge, LR-schedule
parameters, outlier batches. All FP8 points emulated with the verified bulk
quantiser; the unquantised float32 arm is the BF16-class arm (the miniature
convention of sessions 5-8, disclosed in every verdict).

Cells: 1512, 1513, 1514, 1515, 1545, 1546, 1552, 1555, 1556, 1558, 1559,
1571, 1574, 1575, 1585, 1593, 1594, 1595.
"""
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E5M2_B

CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/train_h2.jsonl')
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
def q8_row(x, f=E4M3FN_B):
    """per-row (per-example) dynamic scales"""
    a = np.abs(x).max(axis=1, keepdims=True)
    s = np.where(a == 0, 1.0, a / f.max_finite)
    flat = (x / s).reshape(-1)
    _, dq, kind = f.quantize(flat)
    dq = np.where(kind == 0, dq, np.sign(flat) * f.max_finite).reshape(x.shape)
    return dq * s

DIN, DH, NC = 32, 64, 8
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=1, keepdims=True)

class MLP:
    def __init__(self, rng, din=DIN, dh=DH, nc=NC):
        self.W1 = rng.standard_normal((din, dh)) * math.sqrt(2.0 / din)
        self.b1 = np.zeros(dh)
        self.W2 = rng.standard_normal((dh, nc)) * math.sqrt(2.0 / dh)
        self.b2 = np.zeros(nc)
    def params(self): return [self.W1, self.b1, self.W2, self.b2]
    def forward(self, x, prec='bf', dyn_scale=False, scale_state=None):
        """prec: 'bf' (clean) or 'fp8' (operand-quantised fwd+bwd, STE).
        Returns probs, cache. scale_state: dict for static-scale arm."""
        W1, b1, W2, b2 = self.params()
        if prec == 'fp8':
            if dyn_scale:
                xq = q8_row(x)
            elif scale_state is not None and 'sx' in scale_state:
                sx = scale_state['sx']
                _, dq, kind = E4M3FN_B.quantize(x / sx)
                xq = np.where(kind == 0, dq, np.sign(x) * E4M3FN_B.max_finite) * sx
            else:
                xq = q8(x)
            W1q, W2q = q8(W1), q8(W2)
        else:
            xq, W1q, W2q = x, W1, W2
        h = np.maximum(xq @ W1q + b1, 0.0)
        if prec == 'fp8': h = q8_row(h) if dyn_scale else q8(h)
        z = h @ W2q + b2
        return softmax(z), (x, h, z)
    def loss_acc(self, x, y, **kw):
        p, _ = self.forward(x, **kw)
        p = np.clip(p, 1e-12, 1)
        return float(-np.log(p[np.arange(len(y)), y]).mean()), float((p.argmax(1) == y).mean())
    def train_step(self, x, y, lr, prec='bf', dyn_scale=False, scale_state=None, track=None):
        p, (x0, h, z) = self.forward(x, prec=prec, dyn_scale=dyn_scale, scale_state=scale_state)
        n = len(y)
        dz = p.copy(); dz[np.arange(n), y] -= 1.0; dz /= n
        gW2 = h.T @ dz; gb2 = dz.sum(0)
        dh = (dz @ self.W2.T) * (h > 0)
        gW1 = x0.T @ dh; gb1 = dh.sum(0)
        if prec == 'fp8':
            gW1, gW2 = q8(gW1), q8(gW2)
        for P, G in zip(self.params(), [gW1, gb1, gW2, gb2]):
            P -= lr * G
        if track is not None:
            correct = (p.argmax(1) == y)
            track.append(correct)
        lc = float(-np.log(np.clip(p[np.arange(n), y], 1e-12, 1)).mean())
        return lc

def gen_centers(rng, nc=NC, scale=1.15):
    return rng.standard_normal((nc, DIN)) * scale
def sample(rng, centers, n, noise=1.25, label_noise=0.05, band_weights=None):
    if band_weights is None:
        y = rng.integers(0, len(centers), n)
    else:
        y = rng.choice(len(centers), n, p=band_weights / band_weights.sum())
    x = centers[y] + rng.standard_normal((n, DIN)) * noise
    flip = rng.random(n) < label_noise
    y = np.where(flip, rng.integers(0, len(centers), n), y)
    return x, y

def run_train(model, rng, centers, steps, lr, prec='bf', bs=128, warmup=0,
              switch_at=None, switch_to=None, dyn_scale=False, fixed=None,
              track_x=None, track_y=None, outlier_every=0, sched_decay=True):
    """fixed: (x,y) fixed dataset cycled; else fresh batches streamed.
    Returns dict with loss series (sampled), final eval, track matrix."""
    losses = []
    track = [] if track_x is not None else None
    scale_state = {}
    if dyn_scale is False and prec == 'fp8':
        xc, _ = sample(rng, centers, 512)
        scale_state['sx'] = np.abs(xc).max() / E4M3FN_B.max_finite
    bad_events = 0
    for s in range(steps):
        cur_prec = prec
        if switch_at is not None and s >= switch_at:
            cur_prec = switch_to
        lr_t = lr * min(1.0, (s + 1) / max(warmup, 1)) if warmup else lr
        if sched_decay: lr_t *= (1.0 - 0.5 * s / steps)
        if fixed is not None:
            x, y = fixed
            idx = rng.integers(0, len(y), bs)
            xb, yb = x[idx], y[idx]
        else:
            xb, yb = sample(rng, centers, bs)
        if outlier_every and s % outlier_every == outlier_every - 1:
            xb = xb.copy(); xb[:8] *= 12.0   # outlier examples in the batch
        tr = None
        if track is not None:
            # per-example tracking evaluated on the fixed tracked set each 10 steps
            pass
        lc = model.train_step(xb, yb, lr_t, prec=cur_prec, dyn_scale=dyn_scale,
                              scale_state=scale_state)
        if not np.isfinite(lc): bad_events += 1
        if s % 10 == 0 or s == steps - 1:
            losses.append((s, lc))
        if track is not None and s % 10 == 0:
            _, acc_rows = None, None
            p, _ = model.forward(track_x, prec=cur_prec)
            track.append((p.argmax(1) == track_y))
    return {'losses': losses, 'bad_events': bad_events, 'track': track}

def evalset(rng, centers, n=1024, **kw):
    return sample(rng, centers, n, label_noise=0.0, **kw)

# ---------------------------------------------------------------- 1513 switch
rng = np.random.default_rng(1513)
centers = gen_centers(rng)
xt, yt = evalset(rng, centers)
res = {}
for arm, kw in [('bf_all', {}), ('fp8_all', {'prec': 'fp8'}),
                ('switch_600', {'prec': 'bf', 'switch_at': 600, 'switch_to': 'fp8'})]:
    r2 = np.random.default_rng(77)
    m = MLP(r2)
    hist = run_train(m, r2, centers, 1200, 0.05, **kw)
    L = dict(hist['losses'])
    res[arm] = {'loss_590': round(L.get(590, float('nan')), 4),
                'loss_610': round(L.get(610, float('nan')), 4),
                'loss_1190': round(L.get(1190, float('nan')), 4),
                'final': round(m.loss_acc(xt, yt)[0], 4)}
# recovery: steps after switch until loss <= pre-switch level + 0.005
r2 = np.random.default_rng(77)
m = MLP(r2)
hist = run_train(m, r2, centers, 1200, 0.05, prec='bf', switch_at=600, switch_to='fp8')
pre = dict(hist['losses']).get(590, 9e9)
rec = next((s for s, l in hist['losses'] if s > 600 and l <= pre + 0.005), None)
out(1513, **res, pre_switch_loss=round(pre, 4), recovery_steps=(rec - 600 if rec else None),
    note='mid-run BF16->FP8 switch at step 600 of 1200 in the stateful miniature: jump = loss_610 - loss_590, recovery = steps to regain pre-switch loss')

# ---------------------------------------------------------------- 1512 two-stage
res = {}
for arm, (pre_prec, ft_prec) in [('fp8pre_fp8ft', ('fp8', 'fp8')), ('bfpre_fp8ft', ('bf', 'fp8')),
                                 ('bfpre_bfft', ('bf', 'bf')), ('fp8pre_bfft', ('fp8', 'bf'))]:
    r2 = np.random.default_rng(31)
    centersA = gen_centers(r2)
    m = MLP(r2)
    run_train(m, r2, centersA, 800, 0.05, prec=pre_prec)
    centersB = gen_centers(np.random.default_rng(99), scale=1.3)  # fine-tune domain
    xtB, ytB = evalset(np.random.default_rng(5), centersB)
    l0, _ = m.loss_acc(xtB, ytB)
    hist = run_train(m, r2, centersB, 600, 0.05, prec=ft_prec)
    losses = [l for _, l in hist['losses']]
    tgt = 0.9
    steps_tgt = next((s for s, l in hist['losses'] if l <= tgt), None)
    res[arm] = {'ft_init_loss': round(l0, 3), 'ft_final_loss': round(losses[-1], 4),
                'steps_to_0.9': steps_tgt}
out(1512, **res, note='two-stage miniature: 800-step pretrain then 600-step fine-tune on a shifted domain; FP8-pretrained+FP8-FT vs BF16-pretrained switched to FP8 at the fine-tune boundary')

# ------------------------------------------------- 1514/1515 forgetting + bands
band_w = np.array([1.0, 1.0, 1.0, 1.0, 0.3, 0.3, 0.1, 0.1])  # exposure bands in pretrain
res = {}
for arm, ft_prec in [('fp8ft', 'fp8'), ('bfft', 'bf')]:
    r2 = np.random.default_rng(41)
    centersA = gen_centers(r2)
    m = MLP(r2)
    # pretrain with banded exposure: stream batches drawn with band weights
    for s in range(900):
        xb, yb = sample(r2, centersA, 128, band_weights=band_w)
        m.train_step(xb, yb, 0.05 * (1 - 0.5 * s / 900), prec='bf')
    rngE = np.random.default_rng(6)
    xe, ye = evalset(rngE, centersA, 4096)
    _, acc0 = m.loss_acc(xe, ye)
    per0 = {c: float((m.forward(xe[ye == c])[0].argmax(1) == c).mean()) for c in range(NC)}
    centersB = gen_centers(np.random.default_rng(100), scale=1.3)
    run_train(m, r2, centersB, 600, 0.05, prec=ft_prec)
    _, acc1 = m.loss_acc(xe, ye)
    per1 = {c: float((m.forward(xe[ye == c])[0].argmax(1) == c).mean()) for c in range(NC)}
    freq_drop = np.mean([per0[c] - per1[c] for c in (0, 1, 2, 3)])
    rare_drop = np.mean([per0[c] - per1[c] for c in (6, 7)])
    mid_drop = np.mean([per0[c] - per1[c] for c in (4, 5)])
    res[arm] = {'gen_acc_before': round(acc0, 4), 'gen_acc_after': round(acc1, 4),
                'drop_freq': round(float(freq_drop), 4), 'drop_mid': round(float(mid_drop), 4),
                'drop_rare': round(float(rare_drop), 4)}
out(1514, **res, note='forgetting: general-task accuracy drop after domain fine-tune, FP8 vs BF16 fine-tune (same BF16 pretrain)')
out(1515, **res, note='forgetting asymmetry by knowledge-frequency band (pretrain exposure 1.0 / 0.3 / 0.1): drop_rare vs drop_freq per arm')

# ---------------------------------------------------------------- 1574/1575 sequential + replay
res = {}
for arm, ft_prec, replay in [('fp8_noreplay', 'fp8', False), ('bf_noreplay', 'bf', False),
                             ('fp8_replay', 'fp8', True), ('bf_replay', 'bf', True)]:
    r2 = np.random.default_rng(43)
    cA = gen_centers(r2); cB = gen_centers(np.random.default_rng(101), scale=1.3)
    cC = gen_centers(np.random.default_rng(102), scale=0.9)
    m = MLP(r2)
    run_train(m, r2, cA, 700, 0.05, prec='bf')           # task A
    run_train(m, r2, cB, 500, 0.05, prec=ft_prec)        # task B
    xeA, yeA = evalset(np.random.default_rng(7), cA)
    _, accB_after = m.loss_acc(*evalset(np.random.default_rng(8), cB))
    _, accA_afterB = m.loss_acc(xeA, yeA)
    if replay:
        for s in range(500):
            if s % 4 == 3:
                xb, yb = sample(r2, cA, 128)
            else:
                xb, yb = sample(r2, cC, 128)
            m.train_step(xb, yb, 0.05 * (1 - 0.5 * s / 500), prec=ft_prec)
    else:
        run_train(m, r2, cC, 500, 0.05, prec=ft_prec)    # task C
    _, accA_final = m.loss_acc(xeA, yeA)
    res[arm] = {'accA_after_B': round(accA_afterB, 4), 'accA_after_C': round(accA_final, 4)}
out(1574, **res, note='sequential fine-tune A->B->C: first-task retention after the second fine-tune, FP8 vs BF16')
out(1575, **res, note='replay: 25% task-A data interleaved during task C; retention gain from replay by precision (accA_after_C replay - noreplay)')

# ---------------------------------------------------------------- 1545/1546 LR schedules
res = {}
for prec in ('bf', 'fp8'):
    for warm in (0, 50, 200, 400):
        r2 = np.random.default_rng(53)
        cA = gen_centers(r2); m = MLP(r2)
        xe, ye = evalset(np.random.default_rng(9), cA)
        hist = run_train(m, r2, cA, 800, 0.06, prec=prec, warmup=warm)
        res[f'{prec}_w{warm}'] = round(m.loss_acc(xe, ye)[0], 4)
out(1545, **res, note='final loss by warmup length x precision (peak lr 0.06, 800 steps): best warmup per precision')
res = {}
for prec in ('bf', 'fp8'):
    for warm in (0, 200):
        best = None
        for lr in (0.03, 0.06, 0.12, 0.24, 0.48):
            r2 = np.random.default_rng(59)
            cA = gen_centers(r2); m = MLP(r2)
            hist = run_train(m, r2, cA, 500, lr, prec=prec, warmup=warm)
            mx = max(l for _, l in hist['losses'])
            stable = np.isfinite(mx) and mx < 3.0
            if stable: best = lr
        res[f'{prec}_w{warm}_max_stable_lr'] = best
out(1546, **res, note='maximum stable peak LR (no loss explosion over 500 steps) by warmup x precision')

# ---------------------------------------------------------------- 1552 dynamic scaling
res = {}
for arm, kw in [('static', {'prec': 'fp8'}), ('dynamic_row', {'prec': 'fp8', 'dyn_scale': True}), ('bf', {'prec': 'bf'})]:
    r2 = np.random.default_rng(61)
    cA = gen_centers(r2); m = MLP(r2)
    hist = run_train(m, r2, cA, 800, 0.05, **kw)
    tail = [l for s, l in hist['losses'] if s >= 400]
    res[arm] = {'tail_loss_mean': round(float(np.mean(tail)), 4),
                'tail_loss_var': round(float(np.var(tail)), 6),
                'final_losses_last5': [round(l, 3) for _, l in hist['losses'][-5:]]}
out(1552, **res, note='dynamic per-row activation scales (recomputed every batch) vs one static calibration scale during training: loss variance over the second half; dynamic arm recomputes scales 800 times vs 1')

# ------------------------------------------------- 1555/1556/1571 fixed small dataset
def fixed_data(rng, centers, n):
    x, y = sample(rng, centers, n, label_noise=0.0)
    return (x, y)
res = {}
for prec in ('bf', 'fp8'):
    r2 = np.random.default_rng(67)
    cA = gen_centers(r2)
    xtr, ytr = fixed_data(r2, cA, 256)
    xva, yva = evalset(np.random.default_rng(11), cA, 1024)
    m = MLP(r2)
    gaps = {}
    best = (1e9, None)
    for s in range(600):
        idx = r2.integers(0, 256, 128)
        m.train_step(xtr[idx], ytr[idx], 0.05 * (1 - 0.5 * s / 600), prec=prec)
        if s % 60 == 0 or s == 599:
            lt, _ = m.loss_acc(xtr, ytr); lv, _ = m.loss_acc(xva, yva)
            gaps[s] = round(lv - lt, 4)
            if lv < best[0]: best = (lv, s)
    res[prec] = {'gap_by_step': gaps, 'best_val_loss': round(best[0], 4), 'best_step': best[1]}
out(1555, **{f'{k}_gap599': v['gap_by_step'][599] for k, v in res.items()},
    **{f'{k}_gap300': v['gap_by_step'][300] for k, v in res.items()},
    note='overfitting on a fixed 256-example dataset: train-val loss gap growth, FP8 vs BF16')
out(1556, **{f'{k}_best_step': v['best_step'] for k, v in res.items()},
    **{f'{k}_best_val': v['best_val_loss'] for k, v in res.items()},
    note='early-stopping point (best validation step of 600) by precision on the fixed small dataset')
res = {}
for n_data in (128, 512, 2048, 8192):
    row = {}
    for prec in ('bf', 'fp8'):
        r2 = np.random.default_rng(71)
        cA = gen_centers(r2)
        xd, yd = fixed_data(r2, cA, n_data)
        xe, ye = evalset(np.random.default_rng(12), cA)
        m = MLP(r2)
        for s in range(500):
            idx = r2.integers(0, n_data, 128)
            m.train_step(xd[idx], yd[idx], 0.05 * (1 - 0.5 * s / 500), prec=prec)
        row[prec] = round(m.loss_acc(xe, ye)[0], 4)
    res[f'n{n_data}'] = row
out(1571, **res, note='FP8-vs-BF16 loss gap versus fixed dataset size at fixed steps')

# ---------------------------------------------------------------- 1558/1559 per-example
res = {}
NTR = 512
for prec in ('bf', 'fp8'):
    r2 = np.random.default_rng(73)
    cA = gen_centers(r2)
    xtr, ytr = sample(r2, cA, NTR, label_noise=0.0)
    # noisy subset: 15% of examples get flipped labels (known ids)
    flip_ids = r2.random(NTR) < 0.15
    ytr_n = ytr.copy(); ytr_n[flip_ids] = r2.integers(0, NC, flip_ids.sum())
    xe, ye = evalset(np.random.default_rng(13), cA)
    m = MLP(r2)
    learn_step = np.full(NTR, -1)
    streak = np.zeros(NTR, dtype=int)
    for s in range(400):
        idx = r2.integers(0, NTR, 128)
        m.train_step(xtr[idx], ytr_n[idx], 0.05 * (1 - 0.5 * s / 400), prec=prec)
        if s % 5 == 0:
            p, _ = m.forward(xtr, prec=prec)
            ok = (p.argmax(1) == ytr_n)
            streak = np.where(ok, streak + 1, 0)
            newly = (streak >= 3) & (learn_step < 0)
            learn_step[newly] = s
    res[prec] = {'learn_step': learn_step, 'flip_ids': flip_ids, 'ytr': ytr, 'ytr_n': ytr_n}
ls_bf, ls_f8 = res['bf']['learn_step'], res['fp8']['learn_step']
both = (ls_bf >= 0) & (ls_f8 >= 0)
from numpy import argsort
def rankdata(a):
    order = argsort(a); ranks = np.empty(len(a), float); ranks[order] = np.arange(len(a))
    return ranks
rho = float(np.corrcoef(rankdata(ls_bf[both]), rankdata(ls_f8[both]))[0, 1])
out(1558, spearman_learn_order=round(rho, 4), n_both_learned=int(both.sum()),
    median_step_bf=float(np.median(ls_bf[ls_bf >= 0])), median_step_fp8=float(np.median(ls_f8[ls_f8 >= 0])),
    note='per-example learning order (first step an example is stably correct): Spearman correlation FP8 vs BF16')
# 1559: accuracy on clean-heldout vs the noisy-labelled training subset members (true labels)
accs = {}
for prec in ('bf', 'fp8'):
    r2 = np.random.default_rng(73)
    cA = gen_centers(r2)
    xtr, ytr = sample(r2, cA, NTR, label_noise=0.0)
    flip_ids = r2.random(NTR) < 0.15
    ytr_n = ytr.copy(); ytr_n[flip_ids] = r2.integers(0, NC, flip_ids.sum())
    xe, ye = evalset(np.random.default_rng(13), cA)
    m = MLP(r2)
    for s in range(400):
        idx = r2.integers(0, NTR, 128)
        m.train_step(xtr[idx], ytr_n[idx], 0.05 * (1 - 0.5 * s / 400), prec=prec)
    p, _ = m.forward(xtr, prec=prec)
    pred = p.argmax(1)
    accs[prec] = {'clean_subset_acc': round(float((pred[~flip_ids] == ytr[~flip_ids]).mean()), 4),
                  'noisy_subset_true_acc': round(float((pred[flip_ids] == ytr[flip_ids]).mean()), 4),
                  'heldout_acc': round(float((m.forward(xe, prec=prec)[0].argmax(1) == ye).mean()), 4)}
out(1559, **accs, note='after training on 15% label noise: accuracy on clean-labelled vs noisy-labelled examples (scored against TRUE labels) by precision')

# ---------------------------------------------------------------- 1585 bad events
res = {}
for prec in ('bf', 'fp8'):
    r2 = np.random.default_rng(79)
    cA = gen_centers(r2); m = MLP(r2)
    hist = run_train(m, r2, cA, 600, 0.08, prec=prec, outlier_every=10)
    wmax = max(float(np.abs(P).max()) for P in m.params())
    res[prec] = {'bad_loss_events': hist['bad_events'], 'final_weight_amax': round(wmax, 3),
                 'final_loss': round(hist['losses'][-1][1], 4)}
out(1585, **res, note='every 10th batch carries 8 examples at 12x amplitude: non-finite loss events and weight blow-up by precision over 600 steps')

# ------------------------------------------------- 1593/1594/1595 polish + alternation
res = {}
# 1593: FP8 fine-tune then BF16 polish
r2 = np.random.default_rng(83)
cA = gen_centers(r2); cB = gen_centers(np.random.default_rng(103), scale=1.3)
xeB, yeB = evalset(np.random.default_rng(14), cB)
m = MLP(r2); run_train(m, r2, cA, 700, 0.05, prec='bf')
run_train(m, r2, cB, 500, 0.05, prec='fp8')
l_fp8 = m.loss_acc(xeB, yeB)[0]
pol = {}
for k in (25, 50, 100, 200):
    pass
m2_losses = {}
mm = m
for k in range(1, 201):
    xb, yb = sample(r2, cB, 128)
    mm.train_step(xb, yb, 0.03, prec='bf')
    if k in (25, 50, 100, 200): pol[f'polish{k}'] = round(mm.loss_acc(xeB, yeB)[0], 4)
res['fp8_ft_loss'] = round(l_fp8, 4); res.update(pol)
# BF16 reference fine-tune
r2 = np.random.default_rng(83)
m = MLP(r2); run_train(m, r2, cA, 700, 0.05, prec='bf')
run_train(m, r2, cB, 500, 0.05, prec='bf')
res['bf16_ft_loss'] = round(m.loss_acc(xeB, yeB)[0], 4)
out(1593, **res, note='BF16 polish after FP8 fine-tune: loss after 25/50/100/200 polish steps vs the FP8 gap to the BF16 fine-tune')
# 1594: BF16 fine-tune then FP8 phase
r2 = np.random.default_rng(89)
m = MLP(r2); run_train(m, r2, cA, 700, 0.05, prec='bf')
run_train(m, r2, cB, 500, 0.05, prec='bf')
l0 = m.loss_acc(xeB, yeB)[0]
drops = {}
for k in range(1, 201):
    xb, yb = sample(r2, cB, 128)
    m.train_step(xb, yb, 0.05, prec='fp8')
    if k in (10, 50, 100, 200): drops[f'fp8_{k}'] = round(m.loss_acc(xeB, yeB)[0], 4)
out(1594, bf16_loss=round(l0, 4), **drops, note='FP8 phase after BF16 fine-tune: loss after 10/50/100/200 FP8 steps (drop per step)')
# 1595: alternating vs pure, step-matched
res = {}
for arm, pattern in [('pure_bf', ['bf']), ('pure_fp8', ['fp8']), ('alt_50', ['bf', 'fp8'])]:
    r2 = np.random.default_rng(97)
    m = MLP(r2)
    for s in range(600):
        prec = pattern[0] if len(pattern) == 1 else pattern[(s // 50) % 2]
        xb, yb = sample(r2, cA, 128)
        m.train_step(xb, yb, 0.05 * (1 - 0.5 * s / 600), prec=prec)
    res[arm] = round(m.loss_acc(*evalset(np.random.default_rng(15), cA))[0], 4)
out(1595, **res, note='alternating 50-step BF16/FP8 phases vs pure arms at matched step count (600); wall-clock note: the FP8 step on this stack is an emulation at 0.57x BF16 step rate per train_gpu1, so step-matching favours FP8 on time')
print('ALL DONE', flush=True)
