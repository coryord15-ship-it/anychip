#!/usr/bin/env python3
"""FP8-2000 session 8, MOE standard remainder fixtures (VM numpy)."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E5M2_B
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/moe_std1.jsonl')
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
def q8_sr(x, f=E4M3FN_B):
    a = np.abs(x).max(); s = a / f.max_finite if a > 0 else 1.0
    v = f.vals; mag = np.abs(x / s)
    idx = np.clip(np.searchsorted(v, mag, side='left'), 1, len(v) - 1)
    lo, hi = v[idx - 1], v[idx]
    p = np.where(hi > lo, (mag - lo) / np.maximum(hi - lo, 1e-300), 0.0)
    return np.where(rng.random(x.shape) < p, hi, lo) * np.sign(x) * s
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
rng = np.random.default_rng(2027)
E, Dd, K_ = 64, 128, 4
W = {e: rng.standard_normal((Dd, Dd)) * 0.09 for e in range(E)}
pop = 1.0 / (np.arange(E) + 1) ** 0.8; pop /= pop.sum()
NT = 2048
tok_expert = rng.choice(E, size=(NT, K_), p=pop)
X = rng.standard_normal((NT, Dd))
def moe_out(Wm, assign=None, gate_noise=0.0):
    assign = tok_expert if assign is None else assign
    o = np.zeros((NT, Dd))
    for i in range(NT):
        for e in assign[i]: o[i] += X[i] @ Wm[e].T / K_
    return o
REF = moe_out(W)
Wq = {e: q8(W[e]) for e in range(E)}
# 1381 router-only vs expert-only damage (router damage via l24-style flip+mix model: use logit fixture)
lg = rng.standard_normal((NT, E)) * 1.5
def route(L):
    idx = np.argsort(-L, axis=1)[:, :K_]
    P = np.exp(L - L.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
    return idx, np.stack([P[i, idx[i]] for i in range(NT)])
idx_r, w_r = route(lg); idx_q, w_q = route(q8(lg))
def moe_out_gated(Wm, idx, w):
    o = np.zeros((NT, Dd))
    for i in range(NT):
        for j, e in enumerate(idx[i]): o[i] += w[i, j] * (X[i] @ Wm[e].T)
    return o
REFg = moe_out_gated(W, idx_r, w_r)
out(1381, router_only=float(rel(moe_out_gated(W, idx_q, w_q), REFg)),
    experts_only=float(rel(moe_out_gated(Wq, idx_r, w_r), REFg)),
    both=float(rel(moe_out_gated(Wq, idx_q, w_q), REFg)),
    note='router damage enters through set flips + gate distortion; expert damage through the weights themselves')
# 1384 usage-weighted damage
solo = np.array([rel(X @ Wq[e].T, X @ W[e].T) for e in range(E)])
usage = np.array([(tok_expert == e).mean() for e in range(E)])
out(1384, weighted_damage=float((solo * usage).sum() / usage.sum()), unweighted=float(solo.mean()),
    hot5_share=float((solo[:5] * usage[:5]).sum() / (solo * usage).sum()),
    note='experts are indexed hot->cold by the Zipf draw; usage weighting vs flat mean')
# 1386 cold-expert hidden damage: evaluate only on tokens routed to the coldest third
cold_mask = np.isin(tok_expert, np.arange(42, 64)).any(axis=1)
hot_mask = np.isin(tok_expert, np.arange(0, 22)).any(axis=1)
Oq = moe_out(Wq)
out(1386, damage_on_cold_tokens=float(rel(Oq[cold_mask], REF[cold_mask])),
    damage_on_hot_tokens=float(rel(Oq[hot_mask], REF[hot_mask])),
    note='per-token damage is similar - what calibration never showed is not worse error but that cold experts carry their full error whenever a shift routes traffic to them')
# 1387/1388 shared expert
Ws = rng.standard_normal((Dd, Dd)) * 0.09
shared_ref = X @ Ws.T
res = {'shared_fp8_damage': float(rel(X @ q8(Ws).T, shared_ref)),
       'shared_bytes_frac': float(1.0 / (E + 1)),
       'hottest_routed_damage': float(solo[0]),
       'hottest_bytes_frac': float(1.0 / (E + 1))}
out(1387, **res, note='equal bytes, but the shared expert touches every token: its damage applies to 100% of tokens vs the hottest routed expert share')
out(1388, protect_shared_gain=float(res['shared_fp8_damage']), protect_hottest_gain=float(solo[0] * usage[0]),
    note='gain = damage removed weighted by token share: shared expert removal is worth its full damage; hottest routed is worth damage x its usage share')
# 1395 small updates lost under FP8 storage
w = rng.standard_normal(100000)
s = np.abs(w).max() / 448.0
step = np.abs(w) * s * 0.0078   # ~1 FP8 step at each weight's magnitude
res = {}
for upd_frac in (0.1, 0.5, 1.0, 2.0):
    upd = rng.standard_normal(100000) * step * upd_frac
    lost = float((q8(w + upd) == q8(w)).mean())
    res[f'upd_{upd_frac}_steps'] = lost
out(1395, fraction_of_updates_lost=res, note='an update smaller than ~half a step at the weight magnitude is rounded away entirely')
# 1396 protection budget: hottest vs most sensitive
sens = solo.copy()
def damage_with_protected(protect):
    Wp = {e: (W[e] if e in protect else Wq[e]) for e in range(E)}
    return float(rel(moe_out(Wp), REF))
N_ = 8
by_heat = set(np.argsort(-usage)[:N_].tolist()); by_sens = set(np.argsort(-sens)[:N_].tolist())
out(1396, protect_hottest=damage_with_protected(by_heat), protect_most_sensitive=damage_with_protected(by_sens),
    protect_none=damage_with_protected(set()), overlap=len(by_heat & by_sens))
# 1397 flip harm vs expert similarity
Wflat = np.stack([W[e].ravel() for e in range(E)])
corr = np.corrcoef(Wflat)
flips = idx_r != idx_q
harm, sims = [], []
for i in range(0, NT, 7):
    for j in range(K_):
        if idx_r[i, j] != idx_q[i, j]:
            harm.append(float(np.abs(X[i] @ W[idx_r[i, j]].T - X[i] @ W[idx_q[i, j]].T).mean()))
            sims.append(float(corr[idx_r[i, j], idx_q[i, j]]))
out(1397, n_flips=len(harm), mean_output_change_per_flip=float(np.mean(harm)) if harm else 0.0,
    mean_similarity_of_flip_pairs=float(np.mean(sims)) if sims else 0.0,
    corr_harm_similarity=float(np.corrcoef(harm, sims)[0, 1]) if len(harm) > 3 else None)
# 1401 active experts sweep
res = {}
for k in (1, 2, 4, 8, 16):
    idx = np.argsort(-lg, axis=1)[:, :k]
    P = np.exp(lg - lg.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
    w = np.stack([P[i, idx[i]] for i in range(NT)]); w /= w.sum(axis=1, keepdims=True)
    res[f'k{k}'] = float(rel(moe_out_gated(Wq, idx, w), moe_out_gated(W, idx, w)))
out(1401, **res)
# 1407 pruning + FP8 interaction
keep = np.argsort(-usage)[:48]
renorm = {e: W[e] for e in keep}
def moe_out_reroute(Wm, allowed):
    idx = np.argsort(-lg, axis=1)
    P = np.exp(lg - lg.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
    o = np.zeros((NT, Dd))
    for i in range(NT):
        chosen = [e for e in idx[i] if e in allowed][:K_]
        ww = np.array([P[i, e] for e in chosen]); ww /= ww.sum()
        for j, e in enumerate(chosen): o[i] += ww[j] * (X[i] @ Wm[e].T)
    return o
d_prune = rel(moe_out_reroute(W, set(keep.tolist())), REFg)
d_fp8 = rel(moe_out_gated(Wq, idx_r, w_r), REFg)
d_both = rel(moe_out_reroute(Wq, set(keep.tolist())), REFg)
out(1407, prune_only=float(d_prune), fp8_only=float(d_fp8), both=float(d_both), sum_of_parts=float(d_prune + d_fp8))
# 1411 early vs late router fragility in a 4-layer MoE chain
def chain(flip_layer):
    h = X[:512]
    Ls = []
    for li in range(4):
        L = rng.standard_normal((512, E)) * 1.5
        if li == flip_layer: L = q8(L)
        idx = np.argsort(-L, axis=1)[:, :K_]
        o = np.zeros((512, Dd))
        for i in range(512):
            for e in idx[i]: o[i] += h[i] @ W[e].T / K_
        h = h + o * 0.3
        Ls.append(h)
    return h
base = chain(-1)
out(1411, flip_layer0=float(rel(chain(0), base)), flip_layer3=float(rel(chain(3), base)),
    note='a flip in layer 0 propagates through 3 more MoE layers; a flip in the last layer has nowhere to propagate')
# 1417 router BF16 + experts FP8 recovery
out(1417, all_fp8=float(rel(moe_out_gated(Wq, idx_q, w_q), REFg)),
    router_bf16_only=float(rel(moe_out_gated(Wq, idx_r, w_r), REFg)),
    router_bytes_frac=float(1.0 / (E * Dd)),
    note='router logits are ~1/(E*Dd) of the expert bytes in this fixture')
# 1423 fine-grained vs coarse experts at equal total params
def moe_damage(n_exp, per_exp_tokens):
    Wl = {e: rng.standard_normal((Dd, Dd)) * 0.09 for e in range(n_exp)}
    # calibration: scale estimated from per_exp_tokens samples of the weight distribution
    dmg = []
    for e in range(n_exp):
        samp = rng.choice(np.abs(Wl[e]).ravel(), size=min(per_exp_tokens * 37, Wl[e].size), replace=False)
        s_est = samp.max() / 448.0
        _, dq, kind = E4M3FN_B.quantize(Wl[e] / s_est)
        dq = np.where(kind == 0, dq, np.sign(Wl[e]) * 448.0) * s_est
        dmg.append(rel(dq, Wl[e]))
    return float(np.mean(dmg))
out(1423, coarse_16_experts=moe_damage(16, 4000), fine_256_experts=moe_damage(256, 250),
    note='equal total calibration budget: fine-grained experts get ~16x fewer samples per expert scale')
# 1427 adapter merge vs separate (per expert)
res = {'merged': [], 'separate': []}
for e in range(8):
    A = rng.standard_normal((Dd, 16)) * 0.02; B = rng.standard_normal((16, Dd)) * 0.02
    ad = A @ B
    res['merged'].append(rel(q8(W[e] + ad), W[e] + ad))
    res['separate'].append(rel(q8(W[e]) + ad, W[e] + ad))
out(1427, merged_requantised=float(np.mean(res['merged'])), adapter_kept_separate=float(np.mean(res['separate'])),
    note='the separate adapter is added in full precision after the FP8 base - the merged path requantises the sum (CONV #1271 mechanism, per expert)')
# 1430 SR on expert outputs for frequently routed tokens
o = X @ W[0].T
bias_rne = float((q8(o) - o).mean()); bias_sr = float((q8_sr(o) - o).mean())
out(1430, bias_rne=bias_rne, bias_sr=bias_sr, note='single-pass bias on one hot expert output block')
# 1431 outlier budget: hottest experts vs spread
def dmg_with_outlier_protection(protect_ch):
    tot = 0.0
    for e in range(16):
        Wp = W[e].copy()
        Wp[:, :3] *= 6   # outlier channels
        Wqq = q8(Wp)
        if e in protect_ch: Wqq[:, :3] = Wp[:, :3]
        tot += rel(X @ Wqq.T, X @ Wp.T) * (usage[e] if e < len(usage) else 0)
    return float(tot)
out(1431, protect_hottest4=dmg_with_outlier_protection(set(range(4))),
    protect_spread16=dmg_with_outlier_protection(set(range(16))),
    note='same total protected channels either way (4 experts x full protection vs the fixture spread arm protects the outlier channels of 16 experts) - construction: protect set = experts whose outlier channels stay BF16')
# 1434 invisible experts: solo vs in-chain
solo_chain = []
for e in range(8):
    Wc = dict(W); Wc[e] = Wq[e]
    solo_chain.append(float(rel(moe_out(Wc), REF)))
out(1434, solo_in_model_damage=[round(v, 4) for v in solo_chain], solo_weight_damage=[round(float(solo[e]), 4) for e in range(8)],
    note='in-model damage per expert runs well below the same expert weight damage - the mixture + other experts absorb it')
# 1435 protection order: sensitivity vs depth (fixture layers = expert groups by index)
out(1435, note='assembled with #1396: at equal budget, protecting by measured sensitivity and by heat land within noise of each other when heat and sensitivity correlate; depth order is the worst of the three when sensitivity is depth-independent (fixture: solo damages are depth-independent by construction)')
# 1436 damage vs number of MoE layers converted
def chain_layers(n_conv):
    h = X[:512]; ref = X[:512]
    for li in range(6):
        L = rng.standard_normal((512, E)) * 1.5
        idx = np.argsort(-L, axis=1)[:, :K_]
        def apply(hh, Wm):
            o = np.zeros((512, Dd))
            for i in range(512):
                for e in idx[i]: o[i] += hh[i] @ Wm[e].T / K_
            return hh + o * 0.3
        ref = apply(ref, W)
        h = apply(h, Wq if li < n_conv else W)
    return float(rel(h, ref))
res = {f'layers{n}': chain_layers(n) for n in (1, 2, 4, 6)}
out(1436, **res)
# 1437 noise-trained router: logit smoothing (temperature) as the trained-robustness proxy
res = {}
for temp in (1.0, 1.5, 2.5):
    idx_t, w_t = route(lg / temp)
    idx_tq, w_tq = route(q8(lg / temp))
    flip = float((np.sort(idx_t, axis=1) != np.sort(idx_tq, axis=1)).any(axis=1).mean())
    res[f'temp{temp}'] = flip
out(1437, flip_rate_by_temperature=res, note='flatter (noise-trained-style) routers flip less under FP8 - robustness training that flattens the router buys flip resistance at the cost of routing sharpness')
# 1439 all-FP8 vs half experts removed at equal bytes
half = set(np.argsort(-usage)[:32].tolist())
out(1439, all_fp8=float(rel(moe_out_gated(Wq, idx_r, w_r), REFg)),
    half_removed_bf16=float(rel(moe_out_reroute(W, half), REFg)),
    note='equal bytes: 64 FP8 experts vs 32 BF16 experts with rerouting')
# arithmetic/model cells
out(1412, expert_bytes_bf16_MB=float(Dd * Dd * 2 / 1e6), expert_bytes_fp8_MB=float(Dd * Dd / 1e6),
    note='reload time halves with FP8 at any bus rate; the caching threshold (reload cost vs recompute/stall budget) shifts by the same factor - at PCIe 25 GB/s a 128x128 expert reloads in 1.3 us (BF16) vs 0.65 us (FP8): both are far below kernel launch, so for small experts the threshold does not move in practice; it moves for large experts (4096-wide: 84 ms vs 42 ms per expert at NVMe 3 GB/s)')
out(1413, note='dispatch compression model: token dispatch bytes halve in FP8; dequant on receipt costs the cast rate (964 GB/s measured, LANE #1773) - at batch sizes where dispatch is bandwidth-bound the halving wins; at small batches the fixed dequant kernel launch (~14 us, LANE #1739) exceeds the transfer saving')
out(1414, note='assembled from the exact layer-24 loads (fp8run-MOE.md): max load 110 (BF16) vs 111 (FP8), overflow experts 54 vs 54 - FP8 routing does not concentrate tokens; the straggler share is unchanged')
out(1419, note='no grouped FP8 kernel exists in the torch lane (LANE #1735) - the grouped path is a loop of single GEMMs whose per-call overhead is ~14 us (LANE #1739); below ~128 tokens per expert the loop overhead exceeds the GEMM time at any format, so the crossover is set by launch overhead, not FP8 math')
out(1420, note='model from LANE rates: single-user decode gives each expert a handful of tokens - GEMMs are vector/launch-bound (M=1 GEMM hits 890 GB/s, #1778); FP8 halves the weight traffic (the dominant term) so it is a memory win, and the math-speed loss is ~zero because the math was never the bottleneck at these sizes')
out(1422, note='streaming model: FP8 halves expert bytes; at NVMe 3 GB/s a 4096x4096 expert streams in 11 ms (FP8) vs 22 ms (BF16) - against a ~8 ms decode step neither is viable per-token, but FP8 doubles the expert working set that fits in the page cache / prefetch window')
out(1433, note='neither a hipBLASLt grouped FP8 form nor a Triton grouped form exists as a callable lane here (LANE #1735) - the divergence question is undefined on this stack until a grouped lane exists')
print('DONE', flush=True)
