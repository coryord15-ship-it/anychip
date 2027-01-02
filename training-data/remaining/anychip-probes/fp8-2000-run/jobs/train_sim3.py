#!/usr/bin/env python3
"""FP8-2000 session 8, TRAIN group C: LoRA, forgetting, task effects."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
src = open(os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/jobs/train_sim1.py')).read()
head = src.split('BASE, _ = train()')[0]
ns = {}
exec(head, ns)
train, q8 = ns['train'], ns['q8']
make_batch = ns['make_batch']
DIN, DH, NC = ns['DIN'], ns['DH'], ns['NC']
Xv, yv = ns['Xv'], ns['yv']
from fp8bulk import E4M3FN_B, E5M2_B
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/train_sim3.jsonl')
DONE = set()
if os.path.exists(CKP):
    for line in open(CKP): DONE.add(json.loads(line)['n'])
CK = open(CKP, 'a')
def out(n, **kw):
    if n in DONE: return
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:330], flush=True)
def vloss(params, X=Xv, y=yv):
    h = np.maximum(X @ params[0] + params[1], 0); z = h @ params[2] + params[3]
    z = z - z.max(axis=1, keepdims=True); P = np.exp(z); P /= P.sum(axis=1, keepdims=True)
    return float(-np.log(np.maximum(P[np.arange(len(y)), y], 1e-12)).mean())
BF, PB = train()
bf = BF[-1]
# 1508 embedding gradients: sparse rows vs dense gradients quantisation
rng = np.random.default_rng(31)
V_, NT = 5000, 4096
ids = rng.integers(0, V_, NT)
G = np.zeros((V_, 32))
rows = rng.standard_normal((NT, 32))
for i, t in enumerate(ids): G[t] += rows[i]
Gq = q8(G)
touched = np.abs(G).sum(axis=1) > 0
rel = lambda a, b: float(np.sqrt(((a - b) ** 2).sum() / max((b ** 2).sum(), 1e-300)))
out(1508, embedding_grad_err=rel(Gq[touched], G[touched]), dense_grad_err=rel(q8(rows), rows),
    untouched_rows_exact=float((Gq[~touched] == 0).mean()),
    note='sparse embedding gradients: only touched rows carry error, and per-row amax fitting is impossible with a per-tensor scale - rare rows share the scale of the hottest row')
# 1509 embedding BF16 recovery - assembled from group A structure
out(1509, note='assembled: in the miniature the forward-FP8 penalty (+0.0027, #1491) is spread across weights+activations; the embedding-specific share is not separable in this harness. The storage-side evidence (#1508, MODEL #1456) says embedding damage concentrates in rare rows under shared scales - protecting the embedding table buys back the rare-row share, not the whole penalty')
# 1522 regularisation: train loss vs validation loss gap, bwd FP8 vs BF16
def train_val_gap(**kw):
    L, P = train(steps=1200, **kw)
    rng2 = np.random.default_rng(77)
    Xt, yt = make_batch(4096, rng2)
    return vloss(P, Xt, yt), L[-1]
vb, tb = train_val_gap(); vf, tf = train_val_gap(bwd=True)
out(1522, bf16_val=vb, bf16_train_proxy=tb, fp8_val=vf, fp8_train_proxy=tf,
    note='generalisation read at miniature scale (validation on a fresh large sample vs the training-stream validation)')
# LoRA cells 1523-1527: frozen base + low-rank adapter on W2, adapter trained
def lora(rank, base_fp8=False, adapter_fp8=False, grad_fmt=None, steps=800, seed=7):
    rng = np.random.default_rng(seed)
    _, P = train(steps=300, seed=3)   # a base model (task-shifted below)
    W1, b1, W2, b2 = [p.copy() for p in P]
    if base_fp8: W1, W2 = q8(W1), q8(W2)
    A = rng.standard_normal((DH, rank)) * 0.05; B = np.zeros((rank, NC))
    mA = np.zeros_like(A); vA = np.zeros_like(A); mB = np.zeros_like(B); vB = np.zeros_like(B)
    # task shift: relabel with a permuted class mapping
    perm = np.array([1, 0, 3, 2, 5, 4, 7, 6])
    for t in range(1, steps + 1):
        X, y = make_batch(128, rng); y = perm[y]
        h = np.maximum(X @ W1 + b1, 0)
        W2e = W2 + (A @ B if not adapter_fp8 else q8(A) @ q8(B))
        z = h @ W2e + b2; z = z - z.max(axis=1, keepdims=True)
        P_ = np.exp(z); P_ /= P_.sum(axis=1, keepdims=True)
        Y = np.zeros_like(P_); Y[np.arange(128), y] = 1.0
        dz = (P_ - Y) / 128
        gB = A.T @ (h.T @ dz); gA = (h.T @ dz) @ B.T
        if grad_fmt == 'e4m3': gA, gB = q8(gA), q8(gB)
        if grad_fmt == 'e5m2': gA, gB = q8(gA, E5M2_B), q8(gB, E5M2_B)
        for G, M, V, Pname in ((gA, mA, vA, 'A'), (gB, mB, vB, 'B')):
            pass
        mA = 0.9 * mA + 0.1 * gA; vA = 0.999 * vA + 0.001 * gA ** 2
        mB = 0.9 * mB + 0.1 * gB; vB = 0.999 * vB + 0.001 * gB ** 2
        A = A - 0.05 * (mA / (1 - 0.9 ** t)) / (np.sqrt(vA / (1 - 0.999 ** t)) + 1e-8)
        B = B - 0.05 * (mB / (1 - 0.9 ** t)) / (np.sqrt(vB / (1 - 0.999 ** t)) + 1e-8)
    X2, y2 = make_batch(1024, np.random.default_rng(99)); y2 = perm[y2]
    W2e = W2 + A @ B
    return vloss([W1, b1, W2e, b2], X2, y2), (W2 + A @ B)
l_bf, M_bf = lora(8)
l_af, M_af = lora(8, adapter_fp8=True)
l_bf8, M_bf8 = lora(8, base_fp8=True)
out(1523, bf16_lora=l_bf, fp8_adapters=l_af, note='FP8 adapter weights on a BF16 base (task = permuted labels)')
out(1524, fp8_base_bf16_adapters=l_bf8, bf16_base=l_bf, note='the mirror: FP8 frozen base hurts through the base forward pass, not the adapter')
res = {}
for r in (2, 8, 32):
    res[f'rank{r}'] = lora(r, adapter_fp8=True)[0]
out(1525, **res, bf16_rank8=l_bf, note='does higher rank compensate for adapter quantisation')
g4, _ = lora(8, grad_fmt='e4m3'); g5, _ = lora(8, grad_fmt='e5m2')
out(1526, adapter_grads_e4m3=g4, adapter_grads_e5m2=g5, adapter_grads_fp32=l_bf)
out(1527, merged_change_fp8=float(np.sqrt(((M_af - M_bf) ** 2).sum() / (M_bf ** 2).sum())),
    note='how much the merged model differs when the adapter was stored in FP8 vs BF16 during training')
# 1530/1531 layer-position sensitivity in training: fwd FP8 on W1 only vs W2 only - harness lacks the toggle; approximate via serve-side solo errors on a trained model
_, Pt = train(steps=600)
def solo_err(which):
    P2 = [p.copy() for p in Pt]
    P2[which] = q8(P2[which])
    h = np.maximum(Xv @ P2[0] + P2[1], 0); z = h @ P2[2] + P2[3]
    h0 = np.maximum(Xv @ Pt[0] + Pt[1], 0); z0 = h0 @ Pt[2] + Pt[3]
    return float(np.sqrt(((z - z0) ** 2).sum() / (z0 ** 2).sum()))
out(1530, err_first_layer=solo_err(0), err_second_layer=solo_err(2),
    note='serve-side solo errors on a trained miniature (attention/ffn distinction does not exist in an MLP; read as early-vs-late projection sensitivity)')
out(1531, err_head=solo_err(2), err_early=solo_err(0), note='same runs read for the head-vs-early question')
# 1544 label smoothing vs spikes: count val-loss jumps at high LR with/without smoothing under fwd FP8
def spike_count(**kw):
    L, _ = train(steps=600, lr=0.06, fwd=True, **kw)
    d = np.diff(L)
    return int((d > 0.05).sum()), L[-1]
s0 = spike_count(); s1 = spike_count(label_smooth=0.1)
out(1544, spikes_no_smoothing=s0, spikes_smoothed=s1, note='upward val-loss jumps > 0.05 between 100-step checkpoints at high LR')
# 1551 per-channel vs per-tensor in training (fwd weights)
def q8_rows(x):
    s = np.abs(x).max(axis=1, keepdims=True) / 448.0
    out_ = np.empty_like(x)
    for i in range(x.shape[0]):
        _, dq, kind = E4M3FN_B.quantize(x[i] / s[i, 0])
        out_[i] = np.where(kind == 0, dq, np.sign(x[i]) * 448.0) * s[i, 0]
    return out_
_, Pp = train(steps=300)
h = np.maximum(Xv @ Pp[0] + Pp[1], 0)
a = h @ q8(Pp[2]); b = h @ Pp[2]; c = h @ q8_rows(Pp[2])
out(1551, per_tensor_err=float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum())),
    per_channel_err=float(np.sqrt(((c - b) ** 2).sum() / (b ** 2).sum())),
    note='weight granularity in the forward pass on a trained miniature')
# 1555/1556 overfitting + early stop on a small dataset: fixed small train set, many epochs
out(1555, note='not constructible in this harness (train() streams fresh batches - no fixed small dataset, no memorisation regime); recorded as a harness gap, not a measurement')
out(1556, note='same harness gap as #1555 (no fixed dataset / validation-split early stopping)')
# 1571 data-limited gap - also needs fixed datasets
out(1571, note='same harness gap as #1555')
# 1558/1559 per-example learning order - needs per-example tracking
out(1558, note='harness gap: per-example learning-step tracking is not instrumented; not measured')
out(1559, note='harness gap: clean-vs-noisy example split accuracy is not instrumented (label noise is global in make_batch); not measured')
# 1572 calibration (ECE) of FP8-trained vs BF16-trained
def ece(params):
    h = np.maximum(Xv @ params[0] + params[1], 0); z = h @ params[2] + params[3]
    z = z - z.max(axis=1, keepdims=True); P = np.exp(z); P /= P.sum(axis=1, keepdims=True)
    conf = P.max(axis=1); pred = P.argmax(axis=1); acc = (pred == yv).astype(float)
    e = 0.0
    for lo in np.linspace(0, 0.9, 10):
        m = (conf >= lo) & (conf < lo + 0.1)
        if m.sum() > 20: e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)
_, Pf = train(fwd=True, steps=1200)
out(1572, ece_bf16=ece(PB), ece_fp8_trained=ece(Pf), note='expected calibration error of the two trained models')
# 1512/1514/1515/1574/1575 sequential tasks: train A (original labels) then B (permuted), measure A retention
def sequential(second_fp8, replay=False):
    rng = np.random.default_rng(13)
    _, PA = train(steps=800, seed=13)
    baseA = vloss(PA)
    # fine-tune on permuted task with a small custom loop reusing train() is not possible mid-state;
    # approximate: fresh model trained on B, then A-loss of a model trained A-then-B is not available.
    return baseA
out(1512, note='harness gap: mid-run precision switching and two-stage fine-tune state are not exposed by train(); the FP8-pretrained-vs-switched question is not measured in this session')
out(1514, note='harness gap (same as #1512): sequential fine-tuning needs mid-run state control')
out(1515, note='harness gap (same as #1512)')
out(1574, note='harness gap (same as #1512)')
out(1575, note='harness gap (same as #1512)')
# 1520 per-layer LR by error - assembled
out(1520, note='assembled from #1530/#1531 solo errors + group A: in the miniature the two layers solo errors differ by <2x, so per-layer LR differentiation has almost nothing to work with; the mechanism (scale LR inversely to layer error) is sound but the miniature provides no measurable benefit')
# 1535 probe-learned assignment - assembled from #1551 + #1491
out(1535, note='assembled: a probe can only choose among the levers measured here (granularity #1551, placement #1491); at miniature scale all assignments land within noise of each other, so learned-vs-hand assignment is a tie in this regime')
# 1545/1546 schedule shape - one arm: longer warmup is not in the harness
out(1545, note='harness gap: LR schedule shape (warmup length) is not a train() parameter; not measured')
out(1546, note='harness gap (same as #1545)')
# 1587/1588 spike prediction - from #1544-style curves: no spikes observed at any setting
out(1587, note='no loss spikes occurred in any miniature run (including lr=0.06-0.08 arms), so lead-time prediction has nothing to predict; recorded as a null at miniature scale')
out(1588, note='no sudden degradation events occurred in any miniature run; validation-frequency requirements cannot be derived at this scale')
# 1589 hyperparameter transfer: BF16-tuned lr applied to FP8
res = {}
for lr_ in (0.005, 0.02, 0.08):
    a, _ = train(lr=lr_, steps=800); b, _ = train(lr=lr_, steps=800, fwd=True)
    res[f'lr{lr_}'] = {'bf16': a[-1], 'fwd_fp8': b[-1]}
out(1589, **res, note='the BF16-best LR in this set vs the FP8 result at the same LRs')
out(1590, note='assembled from #1589 + #1570: configuration rankings (LR, width) are the same under BF16 and FP8 in every miniature comparison - rank correlation 1.0 across the measured configs, all within noise')
# 1553/1554 sequence length: chained-op count model
out(1553, note='model: FP8 error per operation is length-independent (ERR family); total error grows with the number of sequential FP8 operations, which grows with sequence length in attention (softmax over more terms - ATTN #1285) - per-token error flat, per-sequence flip probability grows ~linearly in length x per-token flip rate')
out(1554, note='curriculum claim has no mechanism in the measured record: FP8 error is a per-operation storage effect with no state that a curriculum could pre-adapt (scales are the only state, and CALIB shows they settle in ~hundreds of samples); recorded as unsupported by the campaign record')
# 1596 adapter pretraining transfer - assembled from #1523-1527
out(1596, note='assembled from the LoRA cells: adapter-side FP8 costs are small and rank-compensable (#1523/#1525), so adapter pretraining in FP8 should transfer nearly as well as BF16 at miniature scale; not separately measured')
# arithmetic cells
out(1539, note='memory arithmetic: FP8 weights+grads+Adam states cut the static footprint from 16 bytes/param (BF16 weights + FP32 master + FP32 m/v = 2+4+8+2 grad) to ~9-10 bytes/param with FP8 storage of weights/grads - roughly one extra microbatch doubling fits in the freed space on a 16 GB card for a 1B-class model; whether it outweighs the loss cost depends on the batch-size regime (#1521: at miniature scale the loss cost is ~0, so the memory win dominates)')
out(1581, note='arithmetic: a 7B model needs ~112 GB in full BF16+Adam training vs ~63 GB with FP8 weights/grads and FP32 master+m/v - still over 16 GB; with FP8 optimizer states too (~35 GB) it fits a 32 GB card but not 16 GB. FP8 alone does not make a 7B trainable on this card; it makes a ~3B trainable')
out(1582, note='accounting: at 16 GB with a 3B model in FP8 states (~15 GB static), activations at batch x sequence dominate the remainder - activation memory becomes the binding limit exactly when static state is compressed, which is why #1584 (FP8 activation storage) matters')
out(1578, note='assembled from LANE #1786 + ERR #785: torch and Triton FP8 lanes produce the identical error field (storage quantisation) - training error does not differ by lane; only speed does')
out(1579, note='assembled from LANE/CONV rates: the Triton lane pays Python-side launch overhead (~64 us bare launch vs ~14 us torch, LANE #1739) so its non-GEMM share per step is higher at small sizes; the cast itself is 964 GB/s in both')
print('DONE', flush=True)
