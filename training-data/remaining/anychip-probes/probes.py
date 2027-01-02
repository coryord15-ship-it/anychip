#!/usr/bin/env python3
"""AnyChip v4 candidate probes, batch 1 (CPU side). Stdlib only.

Grading: float64 anchor first, speed second (house rule).
Python floats ARE float64; the anchor is a plain sequential f64 sum.

Weight-format schemes (ternary, int2, int1_binary, split_fp32_bf16,
fp64_double_single) are graded two stable ways, because a single dot
of random data can land near zero and make rel-error meaningless:
  w_rel_rms   -- RMS(dequant(w) - w) / RMS(w): format fidelity.
  dot_rel_rms -- over TRIALS activation draws: RMS(got - ref) / RMS(ref).
Activations stay float64 for those five.

The acc_* pair rounds BOTH operands to fp16 so the only difference is
accumulator precision; anchor = f64 math on the same fp16 inputs.
acc_* throughput goes through Python struct round-trips per add -- an
emulation artifact that massively understates hardware. For acc_* the
ERROR numbers are the deliverable; speed is reported but flagged.

Output per type: one plain line + one 'RESULT {json}' line, then a
PROGRESS line for the watch page.
"""
import json
import math
import random
import struct
import sys
import time

SEED = 20261226
N_ERR = 2048          # elements per correctness dot
TRIALS = 8            # activation draws per weight-format scheme
N_ACC = 8192          # long dot for the accumulation pair
ACC_TRIALS = 4
THR_N = 1024          # elements per throughput pass
THR_SECONDS = 1.0     # time box per throughput kernel

# ---------------------------------------------------------------- helpers

def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]

def f16(x):
    return struct.unpack('e', struct.pack('e', x))[0]

def bf16(x):
    """Round a Python float to bf16 precision (round-to-nearest-even)."""
    b = struct.unpack('I', struct.pack('f', x))[0]
    lsb = (b >> 16) & 1
    b += 0x7FFF + lsb
    b &= 0xFFFF0000
    return struct.unpack('f', struct.pack('I', b))[0]

def gen_vec(n, seed):
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(n)]

def anchor_dot(a, w):
    s = 0.0
    for i in range(len(a)):
        s += a[i] * w[i]
    return s

def rms(vals):
    return math.sqrt(sum(v * v for v in vals) / len(vals))

def throughput(fn, seconds=THR_SECONDS):
    fn()  # warm-up
    reps = 0
    t0 = time.perf_counter()
    while True:
        fn()
        reps += 1
        if time.perf_counter() - t0 >= seconds:
            break
    dt = time.perf_counter() - t0
    return round(reps * THR_N / dt / 1e6, 2)  # Melem/s

def grade_weight_format(name, w, dequant, dot_with, extra):
    """dequant: list of reconstructed weights. dot_with(a)->float."""
    w_ref_rms = rms(w)
    w_rel_rms = rms([dequant[i] - w[i] for i in range(len(w))]) / w_ref_rms
    diffs, refs = [], []
    for t in range(TRIALS):
        a = gen_vec(N_ERR, SEED + 100 + t)
        ref = anchor_dot(a, w)
        diffs.append(dot_with(a) - ref)
        refs.append(ref)
    rec = {'type': name, 'status': 'measured',
           'w_rel_rms': w_rel_rms,
           'dot_rel_rms': rms(diffs) / rms(refs)}
    rec.update(extra)
    return rec

# ---------------------------------------------------------------- schemes

def probe_anchor(w, a0):
    rec = {'type': 'anchor_fp64', 'status': 'measured', 'w_rel_rms': 0.0,
           'dot_rel_rms': 0.0,
           'note': 'plain float64 dot; the grading anchor and speed yardstick'}
    aa, ww = a0[:THR_N], w[:THR_N]
    def kern():
        s = 0.0
        for i in range(THR_N):
            s += aa[i] * ww[i]
        return s
    return rec, kern

def probe_ternary(w, a0):
    scale = sum(abs(x) for x in w) / len(w)
    thr = 0.5 * scale
    q = [0 if abs(x) < thr else (1 if x > 0 else -1) for x in w]
    dq = [qi * scale for qi in q]
    def dot_with(a):
        s = 0.0
        for i in range(len(a)):
            if q[i] == 1:
                s += a[i]
            elif q[i] == -1:
                s -= a[i]
        return s * scale
    rec = grade_weight_format('ternary', w, dq, dot_with,
        {'bits': 2, 'scale': scale, 'zero_frac': q.count(0) / len(q),
         'note': 'weights {-1,0,+1} x mean|w|, threshold 0.5*mean|w|; adds only'})
    aa, qq = a0[:THR_N], q[:THR_N]
    def kern():
        s = 0.0
        for i in range(THR_N):
            if qq[i] == 1:
                s += aa[i]
            elif qq[i] == -1:
                s -= aa[i]
        return s * scale
    return rec, kern

def probe_int2(w, a0):
    scale = max(abs(x) for x in w) / 2.0
    q = [max(-2, min(1, int(round(x / scale)))) for x in w]
    dq = [qi * scale for qi in q]
    def dot_with(a):
        s = 0.0
        for i in range(len(a)):
            s += q[i] * a[i]
        return s * scale
    rec = grade_weight_format('int2', w, dq, dot_with,
        {'bits': 2, 'scale': scale,
         'note': 'weights {-2,-1,0,1} x max|w|/2; max-based scale wastes levels on outliers'})
    aa, qq = a0[:THR_N], q[:THR_N]
    def kern():
        s = 0.0
        for i in range(THR_N):
            s += qq[i] * aa[i]
        return s * scale
    return rec, kern

def probe_int1_binary(w, a0):
    scale = sum(abs(x) for x in w) / len(w)
    q = [1 if x >= 0 else -1 for x in w]
    dq = [qi * scale for qi in q]
    def dot_with(a):
        s = 0.0
        for i in range(len(a)):
            if q[i] == 1:
                s += a[i]
            else:
                s -= a[i]
        return s * scale
    rec = grade_weight_format('int1_binary', w, dq, dot_with,
        {'bits': 1, 'scale': scale,
         'note': 'weights {+1,-1} x mean|w|; sign adds only'})
    aa, qq = a0[:THR_N], q[:THR_N]
    def kern():
        s = 0.0
        for i in range(THR_N):
            if qq[i] == 1:
                s += aa[i]
            else:
                s -= aa[i]
        return s * scale
    return rec, kern

def probe_split_fp32_bf16(w, a0):
    parts = []
    for x in w:
        b0 = bf16(x)
        b1 = bf16(x - b0)
        b2 = bf16(x - b0 - b1)
        parts.append((b0, b1, b2))
    dq = [p[0] + p[1] + p[2] for p in parts]
    def dot_with(a):
        s = 0.0
        for i in range(len(a)):
            b0, b1, b2 = parts[i]
            s += a[i] * b0 + a[i] * b1 + a[i] * b2
        return s
    rec = grade_weight_format('split_fp32_bf16', w, dq, dot_with,
        {'bits': 48, 'max_repr_err': max(abs(dq[i] - w[i]) for i in range(len(w))),
         'note': 'weights as 3 bf16 pieces; 3 mult-adds/elem (weights-side split; both-operand split would be 9 terms)'})
    aa, pp = a0[:THR_N], parts[:THR_N]
    def kern():
        s = 0.0
        for i in range(THR_N):
            b0, b1, b2 = pp[i]
            s += aa[i] * b0 + aa[i] * b1 + aa[i] * b2
        return s
    return rec, kern

def probe_fp64_double_single(w, a0):
    pairs = []
    for x in w:
        hi = f32(x)
        lo = f32(x - hi)
        pairs.append((hi, lo))
    dq = [p[0] + p[1] for p in pairs]
    def dot_with(a):
        s = 0.0
        for i in range(len(a)):
            hi, lo = pairs[i]
            s += a[i] * hi + a[i] * lo
        return s
    rec = grade_weight_format('fp64_double_single', w, dq, dot_with,
        {'bits': 64, 'max_repr_err': max(abs(dq[i] - w[i]) for i in range(len(w))),
         'note': 'weights as f32 hi+lo pair; 2 mult-adds/elem; sums kept in f64 so this grades representation, not DS arithmetic'})
    aa, pp = a0[:THR_N], pairs[:THR_N]
    def kern():
        s = 0.0
        for i in range(THR_N):
            hi, lo = pp[i]
            s += aa[i] * hi + aa[i] * lo
        return s
    return rec, kern

def probe_acc(name, acc_round, label):
    diffs, refs = [], []
    a_thr = w_thr = None
    for t in range(ACC_TRIALS):
        a = [f16(x) for x in gen_vec(N_ACC, SEED + 200 + t)]
        w = [f16(x) for x in gen_vec(N_ACC, SEED + 300 + t)]
        if t == 0:
            a_thr, w_thr = a[:THR_N], w[:THR_N]
        ref = anchor_dot(a, w)  # f64 math on the same fp16 inputs
        s = acc_round(0.0)
        for i in range(N_ACC):
            s = acc_round(s + a[i] * w[i])  # product exact in f64
        diffs.append(s - ref)
        refs.append(ref)
    rec = {'type': name, 'status': 'measured', 'n': N_ACC,
           'trials': ACC_TRIALS,
           'dot_rel_rms': rms(diffs) / rms(refs),
           'worst_rel_err': max(abs(diffs[i]) / abs(refs[i]) for i in range(ACC_TRIALS)),
           'note': 'fp16 inputs, exact products, accumulator rounded to %s each add; '
                   'throughput is Python struct-round-trip emulation, NOT hardware' % label}
    rnd = acc_round
    def kern():
        s = rnd(0.0)
        for i in range(THR_N):
            s = rnd(s + a_thr[i] * w_thr[i])
        return s
    return rec, kern

# ---------------------------------------------------------------- runner

def main():
    print('anychip probes batch1: python %s' % sys.version.split()[0], flush=True)
    try:
        import numpy  # noqa: F401
        print('numpy: AVAILABLE %s (probes are stdlib by design)' % numpy.__version__, flush=True)
        numpy_note = 'available; probes stdlib by design'
    except Exception as e:
        print('numpy: NOT available (%s) -- stdlib probes, no degradation' % e, flush=True)
        numpy_note = 'not available; probes stdlib by design'

    w = gen_vec(N_ERR, SEED)
    a0 = gen_vec(N_ERR, SEED + 100)

    jobs = [
        ('anchor_fp64', lambda: probe_anchor(w, a0)),
        ('ternary', lambda: probe_ternary(w, a0)),
        ('int2', lambda: probe_int2(w, a0)),
        ('int1_binary', lambda: probe_int1_binary(w, a0)),
        ('split_fp32_bf16', lambda: probe_split_fp32_bf16(w, a0)),
        ('fp64_double_single', lambda: probe_fp64_double_single(w, a0)),
        ('acc_fp16_in_fp32', lambda: probe_acc('acc_fp16_in_fp32', f32, 'fp32')),
        ('acc_fp16_in_fp16', lambda: probe_acc('acc_fp16_in_fp16', f16, 'fp16')),
    ]
    total = len(jobs)
    records = []
    for k, (label, fn) in enumerate(jobs, 1):
        try:
            rec, kern = fn()
            rec['thr_melem_s'] = throughput(kern)
        except Exception as e:
            rec = {'type': label, 'status': 'failed',
                   'error': '%s: %s' % (type(e).__name__, e)}
        records.append(rec)
        print('%s: w_rel_rms=%s dot_rel_rms=%s thr=%s Melem/s status=%s' % (
            rec.get('type'), rec.get('w_rel_rms'), rec.get('dot_rel_rms'),
            rec.get('thr_melem_s'), rec.get('status')), flush=True)
        print('RESULT ' + json.dumps(rec), flush=True)
        print('PROGRESS label=probes done=%d total=%d value=%s' % (
            k, total, rec.get('type')), flush=True)
    print('BATCH1_SUMMARY ' + json.dumps(
        {'n': total, 'numpy': numpy_note, 'records': len(records)}), flush=True)
    print('=== ANYCHIP-PROBES-CPU-BATCH1 DONE (status=done) ===', flush=True)

if __name__ == '__main__':
    main()
