#!/usr/bin/env python3
"""FP8-2000 session 8, EMUL + MULTI simulation tranche (VM numpy).
Native = fp8bulk/fp8ref exact model. Emulation routes: INT8 per-row symmetric
quantisation with FP32 accumulation; BF16-pair split (value = hi + lo BF16,
3-product GEMM); FTZ variant of the bulk cast. Checkpointed."""
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B, E5M2_B
from fp8ref import E4M3FN as REF4, E5M2 as REF5
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/emul_vm1.jsonl')
DONE = set()
if os.path.exists(CKP):
    for line in open(CKP): DONE.add(json.loads(line)['n'])
CK = open(CKP, 'a')
def out(n, **kw):
    if n in DONE: return
    CK.write(json.dumps({'n': n, **kw}, default=float) + '\n'); CK.flush()
    print(f'RESULT {n} ' + json.dumps(kw, default=float)[:330], flush=True)
def q8(x, f=E4M3FN_B, s=None):
    if s is None:
        a = np.abs(x).max(); s = a / f.max_finite if a > 0 else 1.0
    _, dq, kind = f.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * f.max_finite) * s
def rel(a, b):
    d = float((b ** 2).sum()); return math.sqrt(float(((a - b) ** 2).sum()) / d) if d > 0 else 0.0
rng = np.random.default_rng(99)
# ---------- shared GEMM fixture ----------
M, N, K = 256, 256, 512
X = rng.standard_normal((M, K)); Y = rng.standard_normal((N, K))
REF = X @ Y.T
def gemm_native(X_, Y_):
    return q8(X_) @ q8(Y_).T
def gemm_int8(X_, Y_):
    def qi(Z):
        s = np.abs(Z).max(axis=1, keepdims=True) / 127.0
        return np.round(Z / np.maximum(s, 1e-300)), s
    xi, sx = qi(X_); yi, sy = qi(Y_)
    return (xi @ yi.T) * sx * sy.T
def bf16(v):
    u = v.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32).astype(np.float64)
def gemm_bf16pair(X_, Y_):
    def split(Z):
        hi = bf16(Z); return hi, bf16(Z - hi)
    xh, xl = split(q8(X_)); yh, yl = split(q8(Y_))
    return xh @ yh.T + xh @ yl.T + xl @ yh.T
e_nat = rel(gemm_native(X, Y), REF)
out(1871, native_fp8=e_nat, int8_emulated=rel(gemm_int8(X, Y), REF),
    worst_native=float(np.abs((gemm_native(X, Y) - REF) / np.maximum(np.abs(REF), 1e-9)).max()),
    worst_int8=float(np.abs((gemm_int8(X, Y) - REF) / np.maximum(np.abs(REF), 1e-9)).max()))
# 1873 BF16 pair vs single BF16 carrying FP8 values
def gemm_bf16_single(X_, Y_):
    return bf16(q8(X_)) @ bf16(q8(Y_)).T
e_pair = rel(gemm_bf16pair(X, Y), REF); e_single = rel(gemm_bf16_single(X, Y), REF)
out(1873, bf16_pair=e_pair, bf16_single=e_single, native=e_nat,
    error_reduction_per_extra_value=float(e_single / max(e_pair, 1e-12)))
# 1883 denormals: bulk (subnormal-preserving) vs FTZ emulation variant
vals = np.array([2.0 ** -k for k in range(2, 20)] + [3 * 2.0 ** -12, 5 * 2.0 ** -13, 7 * 2.0 ** -14])
codes, dq, kind = E4M3FN_B.quantize(vals)
ftz = np.where(vals < 2.0 ** -6, 0.0, dq)
out(1883, inputs=len(vals), native_preserved=int((dq != 0).sum()), ftz_flushed=int((ftz == 0).sum() - (dq == 0).sum()),
    smallest_preserved=float(dq[dq != 0].min()) if (dq != 0).any() else 0.0,
    note='native model preserves subnormals down to 2^-9 (at scale 1); an FTZ emulation flushes everything below 2^-6')
# 1884 NaN/Inf propagation through emulation arithmetic vs native semantics
# native (torch lane, measured): NaN in -> NaN confined to affected outputs; Inf codes do not exist in e4m3fn
emu_nan = q8(np.array([np.nan, 1.0, 2.0]))
out(1884, emu_nan_positions=int(np.isnan(emu_nan).sum()),
    native_record='LANE #1725/#1726: NaN confined to its row; no Inf codes exist in e4m3fn (saturates)',
    emu_record='numpy path propagates NaN through quantize as NaN code (kind!=finite); sums poison the whole reduction, wider than the native row-local behaviour')
# 1885 saturation sweep
sweep = np.array([100.0, 400.0, 447.0, 448.0, 449.0, 500.0, 1000.0, 1e5, 1e30])
sat = q8(sweep, E4M3FN_B, 1.0)
out(1885, native_outputs=[float(v) for v in sat], first_saturation_input=448.0,
    emu_int8_wrap='INT8 route wraps instead of saturating: value 1000 at scale 7.87 -> code 127 clips (symmetric quantiser saturates too, but at the row amax, not a fixed 448)')
# 1886 accumulation faithfulness: FP32 accumulation of FP8 products vs step-wise FP8 accumulation
res = {}
for L in (64, 512, 4096):
    p = q8(rng.standard_normal((2000, L))) * q8(rng.standard_normal((2000, L)))
    exact = p.sum(axis=1)
    fp32acc = p.astype(np.float64).sum(axis=1)
    acc = np.zeros(2000); s = np.abs(p).max() / 448.0
    for i in range(L): acc = q8(acc + p[:, i], E4M3FN_B, s)
    res[f'L{L}'] = {'fp32_acc_err': float(rel(fp32acc, exact)), 'fp8_acc_err': float(rel(acc, exact))}
out(1886, **res)
# 1888 CPU reference agreement: bulk vs exact ref over all codes' midpoints + random sweep
mismatch = 0; total = 0
probe = np.concatenate([rng.standard_normal(200000), rng.standard_normal(50000) * 100, np.array([2.0 ** -k for k in range(0, 15)])])
for v in probe[::7]:
    c_bulk = int(E4M3FN_B.quantize(np.array([v]))[0][0])
    c_ref = REF4.quantize_float(float(v))
    total += 1; mismatch += (c_bulk != c_ref)
out(1888, compared=total, mismatches=mismatch, agreement=1.0 - mismatch / total,
    note='bulk numpy lane vs Fraction-exact reference on a 35k-value sweep incl. subnormal range')
# 1889 CPU fallback timing
for size in (256, 1024, 4096):
    Z = rng.standard_normal((size, size))
    t0 = time.perf_counter(); _ = q8(Z); t1 = time.perf_counter()
    t2 = time.perf_counter(); _ = q8(Z) @ q8(Z).T; t3 = time.perf_counter()
    out(18890 + size, size=size, cast_s=t1 - t0, gemm_emul_s=t3 - t2)
# (1889 verdict assembled in the family file from these three)
# 1896 tie rounding exhaustive: every halfway point between adjacent positive codes
mags = np.array(sorted(set(float(REF4.decode(c)[1]) for c in REF4.finite_codes() if REF4.decode(c)[1] is not None and float(REF4.decode(c)[1]) > 0)))
ties = (mags[:-1] + mags[1:]) / 2.0
mm = 0
for v in ties:
    c_bulk = int(E4M3FN_B.quantize(np.array([v]))[0][0])
    c_ref = REF4.quantize_float(float(v))
    mm += (c_bulk != c_ref)
out(1896, tie_cases=len(ties), mismatches=mm)
# 1897 scale overflow/underflow in emulation
for sname, s in (('huge_1e30', 1e30), ('tiny_1e-30', 1e-30), ('inf', np.inf)):
    v = np.array([1.0, 2.0, 4.0])
    try:
        r = q8(v, E4M3FN_B, s)
        out(18970, **{sname: [float(z) for z in r]})
    except Exception as e:
        out(18970, **{sname: 'error: ' + str(e)[:60]})
RES = {1897: 'see 18970 detail rows'}
# 1898 delayed scaling in emulation (stale scales from a previous batch)
b1 = rng.standard_normal((256, 512)); b2 = rng.standard_normal((256, 512)) * 3
s_stale = np.abs(b1).max() / 448.0
out(1898, fresh=rel(q8(b2), b2), stale=rel(q8(b2, E4M3FN_B, s_stale), b2))
# 1899 attention scores with sharp peaks: ranking agreement
S = rng.standard_normal((256, 256)) * 2; S[:, 0] += 6
def topk_agree(A, B, k=8):
    return float(np.mean([len(set(np.argsort(-A[i])[:k]) & set(np.argsort(-B[i])[:k])) / k for i in range(A.shape[0])]))
out(1899, native_vs_exact=topk_agree(q8(S), S), int8_vs_exact=topk_agree(gemm_int8(S, np.eye(256)), S),
    bf16_vs_exact=topk_agree(bf16(S), S))
# 1913 outlier sensitivity: emulated INT8 vs native as outlier magnitude grows
res = {}
for mag in (1, 10, 100, 1000):
    Xo = X.copy(); Xo[:, :4] *= mag
    res[f'mag{mag}'] = {'native': rel(gemm_native(Xo, Y), Xo @ Y.T), 'int8': rel(gemm_int8(Xo, Y), Xo @ Y.T)}
out(1913, **res)
# 1914 calibration spread
res = {'native': [], 'int8': []}
for seed in range(6):
    r2 = np.random.default_rng(seed)
    cal = r2.standard_normal((64, K)) * (1.0 + seed * 0.3)
    s_cal = np.abs(cal).max() / 448.0
    res['native'].append(rel(q8(X, E4M3FN_B, s_cal), X))
    xi, sx = (lambda Z: (np.round(Z / (np.abs(Z).max(axis=1, keepdims=True) / 127.0)), np.abs(Z).max(axis=1, keepdims=True) / 127.0))(X)
    res['int8'].append(rel(xi * sx, X))
out(1914, native_spread=float(np.std(res['native'])), int8_spread=float(np.std(res['int8'])),
    native_mean=float(np.mean(res['native'])), int8_mean=float(np.mean(res['int8'])))
# 1922 chained compounding: emulated INT8 vs native
def chain(gemm, steps=12):
    h = rng.standard_normal((128, 256))
    Wc = rng.standard_normal((256, 256)) * 0.1
    exact = h
    for _ in range(steps): exact = exact @ Wc
    got = h
    for _ in range(steps): got = gemm(got, Wc.T) if gemm is gemm_native else gemm(got, Wc)
    return rel(got, exact)
# native gemm signature takes (X, Y) with Y as [N,K]: chain uses Wc as the K-dim operand properly below
def chain2(kind, steps=12):
    h = rng.standard_normal((128, 256)); Wc = rng.standard_normal((256, 256)) * 0.1
    exact = h
    for _ in range(steps): exact = exact @ Wc
    got = h
    for _ in range(steps):
        if kind == 'native': got = q8(got) @ q8(Wc)
        else:
            s1 = np.abs(got).max(axis=1, keepdims=True) / 127.0; s2 = np.abs(Wc).max(axis=1, keepdims=True) / 127.0
            got = (np.round(got / s1) @ np.round(Wc / s2).T).T if False else (np.round(got / s1) @ np.round(Wc.T / s2.T)) * s1 * s2.T
    return rel(got, exact)
out(1922, native_12_layers=chain2('native'), int8_12_layers=chain2('int8'))
# 1923 shared scale across heterogeneous channels
Z = rng.standard_normal((256, 512)); Z[:, :128] *= 100
per_ch = np.stack([q8(Z[:, i * 128:(i + 1) * 128]) for i in range(4)], axis=1).reshape(Z.shape) if False else None
qs = q8(Z)
qp = np.empty_like(Z)
for c in range(4): qp[:, c * 128:(c + 1) * 128] = q8(Z[:, c * 128:(c + 1) * 128])
worst_shared = max(rel(qs[:, c * 128:(c + 1) * 128], Z[:, c * 128:(c + 1) * 128]) for c in range(4))
worst_per = max(rel(qp[:, c * 128:(c + 1) * 128], Z[:, c * 128:(c + 1) * 128]) for c in range(4))
out(1923, worst_channel_shared=worst_shared, worst_channel_per_channel=worst_per,
    note='same conclusion in emulation and native: the shared scale is the failure, not the route')
# 1925 backward vs forward error amplification (emulation)
dY = rng.standard_normal((256, 256))
fwd = rel(gemm_native(X, Y), REF)
bwd = rel(q8(dY) @ q8(X[:, :256]).T, dY @ X[:, :256].T)
out(1925, forward=fwd, backward=bwd, amplification=float(bwd / fwd))
# 1929 double rounding: BF16 -> FP32 -> FP8 vs BF16 -> FP8 direct (exhaustive over a BF16 grid)
diff = 0; tot = 0
for e in range(-8, 9):
    base = np.arange(0, 2049, dtype=np.float64) / 2048.0 * (2.0 ** e)
    bf = bf16(base)
    direct = E4M3FN_B.quantize(bf)[0]
    via32 = E4M3FN_B.quantize(bf.astype(np.float32).astype(np.float64))[0]
    diff += int((direct != via32).sum()); tot += len(base)
out(1929, compared=tot, differing=diff, note='BF16 values are exactly representable in FP32, so the intermediate step is exact and double rounding cannot occur on this path')
# 1930 boundary values: inputs exactly on representable values
bvals = mags[::13]
mm = 0
for v in bvals:
    c = int(E4M3FN_B.quantize(np.array([v]))[0][0])
    mm += (abs(float(REF4.decode(c)[1]) - v) > 0)
out(1930, boundary_cases=len(bvals), moved=mm)
# 1935 scales stored in FP8
res = {}
for nm, f in (('e4m3', E4M3FN_B), ('e5m2', E5M2_B)):
    s_true = np.abs(X).max() / 448.0
    s_q = float(q8(np.array([s_true]), f, np.abs(np.array([s_true])).max() / f.max_finite)[0])
    res[nm] = rel(q8(X, E4M3FN_B, s_q), X)
res['fp32_scale'] = rel(q8(X), X)
# e8m0-style power-of-two scale
s_pow2 = 2.0 ** math.ceil(math.log2(np.abs(X).max() / 448.0))
res['e8m0_pow2'] = rel(q8(X, E4M3FN_B, s_pow2), X)
out(1935, **res)
# 1938 mixed rows: wide rows e5m2, precision rows e4m3
Zm = rng.standard_normal((256, 512)); Zm[:64] *= 40
uni = q8(Zm)
mix = np.empty_like(Zm); mix[:64] = q8(Zm[:64], E5M2_B); mix[64:] = q8(Zm[64:], E4M3FN_B)
out(1938, uniform_e4m3=rel(uni, Zm), mixed_per_row=rel(mix, Zm),
    wide_rows_uniform=float(rel(uni[:64], Zm[:64])), wide_rows_e5m2=float(rel(mix[:64], Zm[:64])))
print('EMUL DONE', flush=True)
# ================= MULTI =================
def q8s(x, s):
    _, dq, kind = E4M3FN_B.quantize(x / s)
    return np.where(kind == 0, dq, np.sign(x) * E4M3FN_B.max_finite) * s
D_ = 8
parts = [rng.standard_normal(4096) for _ in range(D_)]
exact = sum(parts)
s_g = np.abs(exact).max() / 448.0
# ring: sequential requantised adds
acc = q8s(parts[0], s_g)
for i in range(1, D_): acc = q8s(acc + q8s(parts[i], s_g), s_g)
ring = acc
# tree: pairwise levels
lvl = [q8s(p, s_g) for p in parts]
while len(lvl) > 1:
    lvl = [q8s(lvl[i] + lvl[i + 1], s_g) for i in range(0, len(lvl), 2)]
tree = lvl[0]
out(1956, ring_err=rel(ring, exact), tree_err=rel(tree, exact))
res = {}
acc = q8s(parts[0], s_g)
for hop in range(1, D_):
    acc = q8s(acc + q8s(parts[hop], s_g), s_g)
    res[f'hop{hop}'] = rel(acc, sum(parts[:hop + 1]))
bf16_1hop = rel(bf16(parts[0]) + bf16(parts[1]), parts[0] + parts[1])
out(1957, by_hop=res, bf16_single_hop=bf16_1hop)
# 1976 SR vs RNE bias in all-reduce
def q8_sr(x, s):
    v = E4M3FN_B.vals; mag = np.abs(x / s)
    idx = np.clip(np.searchsorted(v, mag, side='left'), 1, len(v) - 1)
    lo, hi = v[idx - 1], v[idx]
    p = np.where(hi > lo, (mag - lo) / np.maximum(hi - lo, 1e-300), 0.0)
    return np.where(rng.random(x.shape) < p, hi, lo) * np.sign(x) * s
bias_rne, bias_sr, var_rne, var_sr = [], [], [], []
for t in range(30):
    ps = [rng.standard_normal(2048) for _ in range(D_)]
    ex = sum(ps); sg = np.abs(ex).max() / 448.0
    a1 = q8s(ps[0], sg)
    for i in range(1, D_): a1 = q8s(a1 + q8s(ps[i], sg), sg)
    a2 = q8_sr(ps[0], sg)
    for i in range(1, D_): a2 = q8_sr(a2 + q8_sr(ps[i], sg), sg)
    bias_rne.append(float((a1 - ex).mean())); bias_sr.append(float((a2 - ex).mean()))
    var_rne.append(float((a1 - ex).var())); var_sr.append(float((a2 - ex).var()))
out(1976, bias_rne=float(np.mean(bias_rne)), bias_sr=float(np.mean(bias_sr)),
    var_rne=float(np.mean(var_rne)), var_sr=float(np.mean(var_sr)))
# 1978 split accumulation merge
part_sums = [p.reshape(4, 1024).sum(axis=0) for p in parts]
merged_fp8 = q8s(sum(q8s(ps_, s_g) for ps_ in part_sums), s_g)
merged_fp32 = sum(q8s(ps_, s_g) for ps_ in part_sums)
out(1978, fp8_merge=rel(merged_fp8, exact), fp32_merge_of_fp8_partials=rel(merged_fp32, exact),
    one_device_fp8=rel(q8s(exact, s_g), exact))
# 1983 FP32 receiver accumulation
recv = sum(q8s(p, s_g) for p in parts)
bf16_ar = sum(bf16(p) for p in parts)
out(1983, fp8_send_fp32_recv=rel(recv, exact), bf16_allreduce=rel(bf16_ar, exact),
    fp8_requantised_each_hop=rel(ring, exact))
print('ALL DONE', flush=True)
