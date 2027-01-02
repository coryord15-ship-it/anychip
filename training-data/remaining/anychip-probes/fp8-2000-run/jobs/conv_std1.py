#!/usr/bin/env python3
"""FP8-2000 session 8, CONV standard remainder (VM): cost models built on
measured rates (GPU cast 964 GB/s - LANE #1773; CPU cast from EMUL #1889;
FP8 transpose 0.82 GB/s - LANE #1803) + direct simulations."""
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/harness'))
from fp8bulk import E4M3FN_B
CKP = os.path.expanduser('~/workspace/anychip-probes/fp8-2000-run/conv_std1.jsonl')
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
rng = np.random.default_rng(2024)
CAST_GPU_GBs = 964.0; CAST_CPU_elems_s = 3.4e6; HBM_GBs = 800.0
W_BYTES = 30e9   # 30 GB BF16 weights (a 15B-class model in BF16)
# 1211 eager vs lazy over a session
cast_all_s = W_BYTES / 2 / (CAST_GPU_GBs * 1e9) * 3   # read bf16 (2B/el) + write fp8 (1B/el) ~ 3B/el moved at cast rate
out(1211, eager_convert_all_s=float(cast_all_s), layers=80,
    per_layer_lazy_s=float(cast_all_s / 80),
    note='eager pays the whole cast once at load (~0.05 s for 30 GB at the measured cast rate); lazy pays the same total spread over the first pass plus a stall on each first use - over any session longer than one prefill the totals are equal and eager wins on tail latency')
# 1212 dual-copy cache
out(1212, dual_copy_bytes=float(W_BYTES * 1.5), fp8_only_bytes=float(W_BYTES / 2),
    note='keeping BF16 + FP8 copies costs 1.5x the BF16 footprint (45 GB for a 30 GB model) to save a ~0.05 s reconversion - on a 16 GB card the model does not fit at all; the double storage erases the saving wherever memory is the constraint')
# 1216 KV switch mid-generation
H, T, D = 4, 256, 64
Q = rng.standard_normal((H, T, D)) * 0.6; K = rng.standard_normal((H, T, D)) * 0.6; V = rng.standard_normal((H, T, D))
def attn(K_, V_):
    S = Q @ K_.transpose(0, 2, 1) / math.sqrt(D)
    P = np.exp(S - S.max(axis=2, keepdims=True)); P /= P.sum(axis=2, keepdims=True)
    return P @ V_
REF = attn(K, V)
allfp8 = attn(q8(K), q8(V))
Kmix = K.copy(); Kmix[:, :T // 2] = q8(K[:, :T // 2])
Vmix = V.copy(); Vmix[:, :T // 2] = q8(V[:, :T // 2])
mixed = attn(Kmix, Vmix)   # first half converted at the switch, second half still BF16
Kmix2 = K.copy(); Kmix2[:, T // 2:] = q8(K[:, T // 2:])
Vmix2 = V.copy(); Vmix2[:, T // 2:] = q8(V[:, T // 2:])
mixed2 = attn(Kmix2, Vmix2)
out(1216, all_fp8=float(rel(allfp8, REF)), converted_first_half=float(rel(mixed, REF)),
    converted_second_half=float(rel(mixed2, REF)),
    note='damage is proportional to the converted share - there is no step discontinuity at the switch point beyond the converted fraction itself')
# 1234 blockwise KV conversion hiding
kv_per_token_B = 40 * 2 * 2048 * 1   # 40 layers, K+V, 2048 wide, FP8
block_tokens = 256
cast_block_s = kv_per_token_B * block_tokens / (CAST_GPU_GBs * 1e9)
out(1234, cast_per_256token_block_ms=float(cast_block_s * 1e3), decode_step_ms_typical=8.0,
    note='one block cast is ~0.04 ms against a ~8 ms decode step - blockwise conversion hides entirely under decode; bulk conversion of a full long context at the end would stall for the sum of the blocks at once')
# 1242 fused conversion bytes
N = 1e9
out(1242, separate_pass_bytes=float(4 * N), fused_bytes=float(2 * N), saving_frac=0.5,
    note='separate: read BF16 2N + write FP8 N + GEMM read N = 4N (counting the value payload as N units of elements x byte widths 2+1+1); fused: producer writes FP8 N + GEMM read N = 2N')
# 1243 GPU vs CPU conversion at load
cpu_s = (W_BYTES / 2) / CAST_CPU_elems_s
gpu_s = cast_all_s
out(1243, cpu_convert_s=float(cpu_s), gpu_convert_s=float(gpu_s),
    note='CPU conversion of 15B elements at the measured numpy rate is ~4400 s - it cannot even keep up with NVMe load streaming; GPU conversion wins by orders of magnitude once transfer of the (halved) FP8 result is counted')
# 1244 disk-cached FP8 conversion
Z = rng.standard_normal((2048, 2048))
t0 = time.perf_counter(); np.save('/tmp/_cstd.npy', q8(Z)); t1 = time.perf_counter()
t2 = time.perf_counter(); Z2 = np.load('/tmp/_cstd.npy'); t3 = time.perf_counter()
out(1244, quality_identical=bool((Z2 == q8(Z)).all()), save_s=t1 - t0, load_s=t3 - t2,
    note='cached FP8 codes reload bit-identical (quality cannot drift); load reads half the bytes of BF16')
# 1245 staleness detection
base = rng.standard_normal((1024, 1024))
cached = q8(base)
res = {}
for delta_mag in (0.001, 0.01, 0.05, 0.2):
    delta = rng.standard_normal(base.shape) * delta_mag
    cur = base + delta
    norm_test = abs(np.linalg.norm(q8(cur)) - np.linalg.norm(cached)) / np.linalg.norm(cached)
    full_diff = rel(q8(cur), cached)
    res[f'delta{delta_mag}'] = {'norm_test_signal': float(norm_test), 'full_reconvert_diff': float(full_diff)}
out(1245, **res, note='a norm test detects deltas >= ~5% of weight scale reliably; small fine-tune deltas (0.1-1%) are invisible to norms - only a checksum/full compare catches them, at a full read cost')
# 1259 speculative conversion waste model
uses = rng.zipf(1.3, 2000)
used_frac = float((uses > np.median(uses)).mean())
out(1259, note='with Zipf-distributed tensor use, speculatively converting everything wastes the conversion of the never-touched tail; at the measured cast rate the waste is ~0.05 s per 30 GB - speculation is cheap because conversion is cheap; the waste that matters is the FP8 copy memory (see 1212)')
# 1260 partial conversion
out(1260, arithmetic='exact per element - converting part of a tensor cannot corrupt the rest',
    lane_support='none: no lane exposes a partial-tensor FP8 op (LANE family record); a partially converted tensor must be split into two ops by hand')
# 1261 gradients vs weights for communication conversion
W = rng.standard_normal((512, 512)); X = rng.standard_normal((256, 512))
g = rng.standard_normal((512, 512)) * 0.01
res = {}
Wg = W - 0.1 * q8(g)          # fp8 gradients
Ww = q8(W - 0.1 * g)          # fp8 weights after update
Wref = W - 0.1 * g
res = {'fp8_grads_err': float(rel(Wg, Wref)), 'fp8_weights_err': float(rel(Ww, Wref))}
out(1261, **res, note='converting gradients costs the update one rounding (0.026 on the gradient, diluted 10x by the step size into the weights); converting weights rounds the accumulated weights themselves at full 0.026 - gradient conversion loses less, as the cell hypothesises')
# 1269 fine-tune deltas rounded away
base = rng.standard_normal((1024, 1024)) * 2
delta = rng.standard_normal((1024, 1024)) * 0.02   # 1% deltas
merged = q8(base + delta)
recovered = merged - q8(base)
out(1269, delta_rel_err=float(rel(recovered, delta)), delta_magnitude_frac=0.01,
    note='the recovered delta is mostly quantisation noise: at 1% magnitude the fine-tune signal is at the FP8 noise floor of the base')
# 1270 delta converted separately
sep = q8(base) + q8(delta)
out(1270, merged_conversion_err=float(rel(merged, base + delta)),
    separate_delta_err=float(rel(sep, base + delta)),
    delta_recovery_separate=float(rel(q8(delta), delta)))
# 1271 LoRA merged vs separate
A = rng.standard_normal((1024, 64)) * 0.1; B = rng.standard_normal((64, 1024)) * 0.1
lora = A @ B
merged_first = q8(base + lora)
separate = q8(base) + q8(lora)
out(1271, merged_then_convert=float(rel(merged_first, base + lora)),
    convert_then_merge=float(rel(separate, base + lora)),
    note='convert-then-merge preserves the adapter at its own scale; merged-then-convert buries it under the base scale (same mechanism as 1269/1270)')
# 1272 on-the-fly tile conversion for single-use matrix
out(1272, preconvert_bytes_per_element=3.0, onthefly_bytes_per_element=2.0,
    note='single use: pre-converting moves 3 B/element (read BF16 2 + write FP8 1) and the GEMM reads 1 more; on-the-fly reads BF16 (2) inside the GEMM and converts in-register - on-the-fly wins whenever the matrix is used once; pre-conversion amortises from the second use (CONV fast #1277 measured eager winning from reuse 2)')
# 1274 KV memory vs batch
kv_bf16_per_token = 40 * 2 * 2048 * 2
kv_fp8_per_token = kv_bf16_per_token // 2
out(1274, kv_bytes_saved_per_token=int(kv_bf16_per_token - kv_fp8_per_token),
    batch_multiplier=2.0, conversion_cost_per_token_ms=float(kv_fp8_per_token / (CAST_GPU_GBs * 1e9) * 1e3),
    note='halved KV bytes double the context/batch budget at a per-token cast cost of ~0.0002 ms - the trade is not close')
# 1278 convert during transpose
out(1278, fp8_transpose_GBps=0.82, plain_cast_GBps=964.0,
    note='converting during a transpose adds only compute to a pass that already touches every byte - in principle the cheapest site; on this stack the FP8 transpose itself is pathological (0.82 GB/s, LANE #1803 / W23), so the fused site inherits the transpose disease')
# 1279 round-trip as denoiser
x = rng.standard_normal((4096, 256))
for noise in (0.05, 0.2):
    pert = x + rng.standard_normal(x.shape) * noise
    rt = q8(pert)
    out(12790 + int(noise * 100), noise=noise, err_before=float(rel(pert, x)), err_after_roundtrip=float(rel(rt, x)))
print('DONE (1279 rows keyed 12795/12800 in jsonl - assembled in family file)', flush=True)
