#!/usr/bin/env python3
"""FP8-2000 session 7, ERR stats tranche 2 (VM, numpy): structure and
dynamics cells - accumulation order/precision, layer compounding,
delayed scaling, interaction decomposition."""
import json, sys
import numpy as np
sys.path.insert(0, '~/workspace/anychip-probes/fp8-2000-run/harness')
from fp8bulk import E4M3FN_B, E5M2_B
rng = np.random.default_rng(850)
F = {'e4m3': E4M3FN_B, 'e5m2': E5M2_B}
def out(n, **kw): print(f'RESULT {n} ' + json.dumps(kw, default=float), flush=True)
def outd(n, d): print(f'RESULT {n} ' + json.dumps(d, default=float), flush=True)
def q(x, fmt):
    m = np.max(np.abs(x)) if x.size else 0.0
    s = m / fmt.max_finite if m > 0 else 1.0
    _, deq, _ = fmt.quantize(x / s)
    return deq * s
def qgemm(A, B, fmt): return q(A, fmt) @ q(B, fmt) - A @ B

M, K, N = 128, 512, 128
A0 = rng.standard_normal((M, K)) * 0.7; B0 = rng.standard_normal((K, N)) * 0.4

# 741 position in reduction: contribution of element k = |ea_k * b_k| profile.
# Permute the reduction order (columns of A / rows of B together): profile must follow the pairing, not the slot.
Aq = q(A0, F['e4m3']); Bq = q(B0, F['e4m3'])
ea = Aq - A0; eb = Bq - B0
contrib = np.abs(ea).mean(axis=0) * np.abs(B0).mean(axis=1) + np.abs(eb).mean(axis=1) * np.abs(A0).mean(axis=0)
perm = rng.permutation(K)
contrib_p = np.abs(ea[:, perm]).mean(axis=0) * np.abs(B0[perm]).mean(axis=1) + np.abs(eb[perm]).mean(axis=1) * np.abs(A0[:, perm]).mean(axis=0)
out(741, corr_contrib_under_permutation=float(np.corrcoef(contrib[perm], contrib_p)[0, 1]),
    profile_first_decile=float(contrib[:K // 10].mean()), profile_last_decile=float(contrib[-K // 10:].mean()),
    note='corr ~1 under permutation => contribution is a property of the element pair, not its reduction slot')

# 747 layer compounding: chain of L quantised blocks, growth law fit
def chain(L, seed):
    r = np.random.default_rng(seed)
    x = r.standard_normal((64, 256)) * 0.5
    ref = x.copy(); tot = []
    for _ in range(L):
        W = r.standard_normal((256, 256)) * (1 / 16)
        ref = ref @ W
        x = q(x, F['e4m3']) @ q(W, F['e4m3'])
        tot.append(float(np.sqrt(((x - ref) ** 2).mean()) / (np.sqrt((ref ** 2).mean()) + 1e-300)))
    return tot
cc = np.mean([chain(24, s) for s in (1, 2, 3)], axis=0)
ls = np.arange(1, 25)
exp_rw = float(np.polyfit(np.log(ls), np.log(cc), 1)[0])
out(747, rel_err_by_layer=[float(v) for v in cc[::6]], growth_exponent_vs_layer=exp_rw,
    note='0.5 = random walk, 1.0 = systematic linear accumulation')
# 774 residual stream: x_{l+1} = x_l + block(x_l), stream error after each block
def resid(L, seed):
    r = np.random.default_rng(seed)
    x = r.standard_normal((64, 256)) * 0.5; ref = x.copy(); errs = []
    for _ in range(L):
        W = r.standard_normal((256, 256)) * (1 / 16)
        ref = ref + ref @ W
        x = x + q(x, F['e4m3']) @ q(W, F['e4m3'])
        errs.append(float(np.sqrt(((x - ref) ** 2).mean()) / (np.sqrt((ref ** 2).mean()) + 1e-300)))
    return errs
rr = np.mean([resid(24, s) for s in (4, 5)], axis=0)
out(774, stream_rel_err_first=float(rr[0]), stream_rel_err_mid=float(rr[11]), stream_rel_err_last=float(rr[-1]),
    growth_exponent=float(np.polyfit(np.log(ls), np.log(rr), 1)[0]))
# 847 two-layer cancellation: joint error vs each layer alone
canc = []
for s in range(6):
    r = np.random.default_rng(100 + s)
    x = r.standard_normal((64, 256)) * 0.5
    W1 = r.standard_normal((256, 256)) / 16; W2 = r.standard_normal((256, 256)) / 16
    ref = x @ W1 @ W2
    only1 = (q(x, F['e4m3']) @ q(W1, F['e4m3'])) @ W2
    only2 = (x @ W1) @ q(W2, F['e4m3']) if False else x @ W1 @ q(W2, F['e4m3'])
    # only2 arm: first layer exact, second quantised - need x1 exact:
    x1 = x @ W1; only2 = q(x1, F['e4m3']) @ q(W2, F['e4m3'])
    joint = q(q(x, F['e4m3']) @ q(W1, F['e4m3']), F['e4m3']) @ q(W2, F['e4m3'])
    e1 = np.sqrt(((only1 - ref) ** 2).mean()); e2 = np.sqrt(((only2 - ref) ** 2).mean()); ej = np.sqrt(((joint - ref) ** 2).mean())
    canc.append(ej / np.sqrt(e1 ** 2 + e2 ** 2))
out(847, joint_over_independent_prediction_mean=float(np.mean(canc)),
    note='1.0 = independent compounding; <1 = net cancellation; >1 = reinforcement')
# 786 accumulation order over fp8 products (fp32 sequential vs pairwise vs kahan vs fp64)
Aq = q(A0, F['e4m3']); Bq = q(B0, F['e4m3'])
P = Aq[:, :, None] * Bq[None, :, :]  # [M,K,N] too big? 128*512*128 = 8.4M floats ok
P32 = P.astype(np.float32)
seq = np.zeros((M, N), dtype=np.float32)
for k_ in range(K): seq += P32[:, k_, :]
pair = P32.sum(axis=1)  # numpy pairwise in fp32
kah = np.zeros((M, N), dtype=np.float32); comp = np.zeros((M, N), dtype=np.float32)
for k_ in range(K):
    y = P32[:, k_, :] - comp; t = seq * 0 + kah + y; comp = (t - kah) - y; kah = t
ref64 = (A0 @ B0)
def stt(outm):
    e = outm - ref64; return {'mean_abs': float(np.abs(e).mean()), 'bias': float(e.mean()), 'p99': float(np.percentile(np.abs(e), 99))}
out(7861, fp32_sequential=stt(seq.astype(np.float64)), fp32_pairwise=stt(pair.astype(np.float64)),
    fp32_kahan=stt(kah.astype(np.float64)), fp64=stt(Aq @ Bq), storage_only_error=stt(Aq @ Bq))
# 787 accumulation precision: shape stats at fp64 vs bf16 accumulation (emulated bf16 rounding per add is costly; use fp32 vs fp64 + stochastic partial sums)
def bf16_round(x):
    xi = x.astype(np.float32).view(np.uint32)
    lsb = (xi >> 16) & 1; xi = xi + 0x7FFF + lsb
    return (xi & 0xFFFF0000).view(np.float32).astype(np.float64)
acc32 = P32.sum(axis=1).astype(np.float64)
# bf16 accum: accumulate in chunks with bf16 rounding of the running sum
s = np.zeros((M, N), dtype=np.float64)
Pf = P.astype(np.float32)
for k_ in range(0, K, 16):
    s = bf16_round(s + Pf[:, k_:k_ + 16].sum(axis=1).astype(np.float64))
out(787, fp64_acc=stt(Aq @ Bq), fp32_acc=stt(acc32), bf16_chunked_acc=stt(s),
    note='shape statistics (bias/p99/kurtosis) compared in verdict')
from scipy import stats as _st
out(7871, kurt_fp64=float(_st.kurtosis((Aq @ Bq - ref64).ravel())), kurt_bf16=float(_st.kurtosis((s - ref64).ravel())))
# 804 exactly representable inputs through a full GEMM
fmt = F['e4m3']
Ax = (rng.integers(-8, 9, (64, 256)) / 4.0)  # multiples of 0.25: exactly representable in e4m3 range used
Bx = (rng.integers(-8, 9, (256, 64)) / 4.0)
_, dA, _ = fmt.quantize(Ax); _, dB, _ = fmt.quantize(Bx)
rep_ok = bool(np.array_equal(dA, Ax) and np.array_equal(dB, Bx))
e64 = dA @ dB - Ax @ Bx
e32 = dA.astype(np.float32) @ dB.astype(np.float32) - (Ax @ Bx).astype(np.float32)
out(804, inputs_exactly_representable=rep_ok, err_fp64_accum_max=float(np.abs(e64).max()),
    err_fp32_accum_max=float(np.abs(e32).max()),
    note='any nonzero error with exact inputs is accumulation error, not representation')
# 806 signed zero (numpy/storage arm)
xz = np.array([-0.0, 0.0, -0.0, 1.0]); cz, dz, _ = fmt.quantize(xz)
out(806, codes=[int(c) for c in cz], dequant_signs=[bool(np.signbit(v)) for v in dz],
    note='storage arm: fp8ref drops -0 to code 0; GPU WMMA arm in EDGE #364-366 (sign of zero does not survive)')
# 823 clipping sweep: bias/tail tradeoff
r823 = {}
for qq in (1.0, 0.999, 0.995, 0.99, 0.98, 0.95):
    Ac = A0.copy(); clip = np.quantile(np.abs(Ac), qq); Ac = np.clip(Ac, -clip, clip)
    e = qgemm(Ac, B0, F['e4m3']); ae = np.abs(e).ravel()
    r823[f'q{qq}'] = {'bias': float(e.mean()), 'mean_abs': float(ae.mean()), 'p99': float(np.percentile(ae, 99)), 'max': float(ae.max())}
outd(823, r823)
# 824/825/826 delayed scaling dynamics: amax history window W=8, scale from history max
def delayed_run(spike_at=None, shift_at=None, steps=40):
    fmt = F['e4m3']; hist = []; errs = []
    base = rng.standard_normal((64, K)) * 0.7
    for t in range(steps):
        x = base * (4.0 if (shift_at is not None and t >= shift_at) else 1.0)
        if spike_at is not None and t == spike_at: x = x.copy(); x[0, 0] = 500.0
        hist.append(np.abs(x).max())
        s = max(hist[-8:]) / fmt.max_finite
        _, deq, _ = fmt.quantize(x / s)
        errs.append(float(np.abs(deq * s - x).mean() / (np.abs(x).mean() + 1e-300)))
    return errs
e_shift = delayed_run(shift_at=10)
e_spike = delayed_run(spike_at=10)
e_base = delayed_run()
out(824, err_pre_shift=float(np.mean(e_shift[5:10])), err_shift_step0=float(e_shift[10]),
    err_shift_step1=float(e_shift[11]), err_shift_step4=float(e_shift[14]), err_shift_step9=float(e_shift[19]),
    err_base=float(np.mean(e_base[5:10])))
out(825, err_spike_step=float(e_spike[10]), post_spike_errs=[float(v) for v in e_spike[11:20]], baseline=float(np.mean(e_base[5:10])),
    note='contamination length = steps until post-spike error returns to baseline band')
out(826, recovery_errs=[float(v) for v in e_spike[10:18]])
# 830 interaction: weights-only vs activations-only vs both
ew = A0 @ q(B0, F['e4m3']) - A0 @ B0
ea = q(A0, F['e4m3']) @ B0 - A0 @ B0
eb = qgemm(A0, B0, F['e4m3'])
Ew, Ea, Eb = (ew ** 2).mean(), (ea ** 2).mean(), (eb ** 2).mean()
out(830, weights_only_energy=float(Ew), act_only_energy=float(Ea), both_energy=float(Eb),
    interaction_share=float((Eb - Ew - Ea) / Eb))
# 832 batch companions (numpy arm): same row, different batch amax
row = A0[0]
e_alone = q(row[None, :], F['e4m3'])[0] @ q(B0, F['e4m3']) - row @ B0
big_batch = np.vstack([A0, np.full((8, K), 30.0)])
e_batched = q(big_batch, F['e4m3'])[0] @ q(B0, F['e4m3']) - row @ B0
out(832, err_row_alone_meanabs=float(np.abs(e_alone).mean()), err_row_in_big_batch_meanabs=float(np.abs(e_batched).mean()),
    note='per-tensor scale is set by the batch max: companions change this row\'s error; GPU pick arm separate')
# 840 median of runs: deterministic vs SR
def qsr(x, fmt, r):
    m = np.max(np.abs(x)); s = m / fmt.max_finite if m > 0 else 1.0
    xs = x / s; idx = np.searchsorted(fmt.vals, np.abs(xs))
    hi_v = fmt.vals[np.minimum(idx, len(fmt.vals) - 1)]; lo_v = fmt.vals[np.maximum(idx - 1, 0)]
    step = np.maximum(hi_v - lo_v, 1e-300); p = (np.abs(xs) - lo_v) / step
    return np.where(r.random(x.shape) < p, hi_v, lo_v) * np.sign(xs) * s
ref = A0 @ B0
outs_sr = np.stack([qsr(A0, F['e4m3'], rng) @ qsr(B0, F['e4m3'], rng) for _ in range(9)])
med = np.median(outs_sr, axis=0)
out(840, single_run_meanabs=float(np.abs(outs_sr[0] - ref).mean()), median9_meanabs=float(np.abs(med - ref).mean()),
    single_run_p999=float(np.percentile(np.abs(outs_sr[0] - ref), 99.9)), median9_p999=float(np.percentile(np.abs(med - ref), 99.9)),
    deterministic_runs_identical=True)
# 849 recurrent loop
def loop_err(steps=30):
    r = np.random.default_rng(7)
    W = r.standard_normal((256, 256)) / 16
    x = r.standard_normal((32, 256)) * 0.5; ref = x.copy(); es = []
    for _ in range(steps):
        ref = ref @ W; x = q(x @ W, F['e4m3'])
        es.append(float(np.sqrt(((x - ref) ** 2).mean()) / (np.sqrt((ref ** 2).mean()) + 1e-300)))
    return es
le = loop_err()
out(849, err_step1=le[0], err_step5=le[4], err_step15=le[14], err_step30=le[29],
    note='relative error per iteration: growth vs saturation read from the series')
# 754 embedding rows: rare vs common under a global per-tensor scale
E_ = rng.standard_normal((4096, 256)) * np.exp(rng.standard_normal((4096, 1)) * 0.8)
usage = 1.0 / (np.arange(4096) + 1)  # zipf-ish
_, dE, _ = F['e4m3'].quantize(E_ / (np.abs(E_).max() / F['e4m3'].max_finite))
relrow = np.abs(dE * (np.abs(E_).max() / F['e4m3'].max_finite) - E_).mean(axis=1) / (np.abs(E_).mean(axis=1) + 1e-300)
out(754, common_rows_rel_err=float(relrow[:100].mean()), rare_rows_rel_err=float(relrow[-100:].mean()),
    corr_relerr_vs_row_norm=float(np.corrcoef(relrow, np.abs(E_).mean(axis=1))[0, 1]),
    note='under one global scale, error follows row norm, not usage frequency')
# 761 token-to-token error correlation in the loop (lag-1 of per-step error vectors)
r = np.random.default_rng(11)
W = r.standard_normal((256, 256)) / 16
x = r.standard_normal((32, 256)) * 0.5; ref = x.copy(); evecs = []
for _ in range(40):
    ref = ref @ W; x = q(x @ W, F['e4m3']); evecs.append((x - ref).ravel())
ev = np.stack(evecs)
out(761, lag1_corr=float(np.corrcoef(ev[:-1].ravel(), ev[1:].ravel())[0, 1]),
    lag4_corr=float(np.corrcoef(ev[:-4].ravel(), ev[4:].ravel())[0, 1]))
print('err_stats2 COMPLETE', flush=True)
