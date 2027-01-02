#!/usr/bin/env python3
"""FP8-2000 campaign session 6, EDGE VM lab: definition-exact / pipeline-
simulation legs (numpy float64 + harness fp8bulk RNE quantiser, the campaign
reference semantics). Construction for every leg is stated in its verdict.
Per-leg checkpointing to edge_vm_results.json beside this script's folder."""
import json, os, sys, time
import numpy as np

sys.path.insert(0, '~/workspace/anychip-probes/fp8-2000-run/harness')
from fp8bulk import E4M3FN_B, E4M3STD_B, E5M2_B

t0 = time.time()
OUT = '~/workspace/anychip-probes/fp8-2000-run/edge_vm_results.json'
R = {}
if os.path.exists(OUT):
    R = json.load(open(OUT))
def prog(n, m=''):
    print(f'[{time.time()-t0:7.1f}s] #{n} {m}', flush=True)
    with open(OUT, 'w') as f: json.dump(R, f, indent=1, default=float)
def done(n):
    return str(n) in R
def q(fmt, x):
    """quantise -> dequantised values (float64)."""
    return fmt.quantize(np.asarray(x, dtype=np.float64))[1]
def qc(fmt, x):
    return fmt.quantize(np.asarray(x, dtype=np.float64))[0]

F3, FS, F5 = E4M3FN_B, E4M3STD_B, E5M2_B
rng = np.random.default_rng(600351)

# ---------- #357 softmax NaN survival ----------
if not done(357):
    K = 16
    row = rng.standard_normal(K); row[3] = np.nan
    mx = np.max(row)                      # NaN propagates through np.max
    p1 = np.exp(row - mx); p1 = p1 / p1.sum()
    p2 = np.exp(row); p2 = p2 / p2.sum()
    R['357'] = {'nan_in_row': int(np.isnan(p1).sum()), 'row_len': K,
                'nan_no_maxsub': int(np.isnan(p2).sum()),
                'finite_probs': int(np.isfinite(p1).sum())}
    prog(357, f"softmax: {R['357']['nan_in_row']}/{K} NaN out per 1 NaN in")

# ---------- #358 layernorm NaN ----------
if not done(358):
    K = 16
    row = rng.standard_normal(K); row[7] = np.nan
    mu = row.mean(); var = row.var()
    y = (row - mu) / np.sqrt(var + 1e-5)
    R['358'] = {'nan_out': int(np.isnan(y).sum()), 'row_len': K,
                'mean_is_nan': bool(np.isnan(mu)), 'var_is_nan': bool(np.isnan(var))}
    prog(358, f"LN: {R['358']['nan_out']}/{K} NaN")

# ---------- #359 overflow: saturate vs Inf per format ----------
if not done(359):
    scales = [1, 10, 100, 400, 440, 460, 500, 1000, 50000, 60000, 70000]
    out = {}
    for nm, fmt in (('e4m3fn', F3), ('e4m3std', FS), ('e5m2', F5)):
        out[nm] = [float(q(fmt, [s * 1.0])[0]) for s in scales]
    out['scales'] = scales
    R['359'] = out
    prog(359, f"e4m3fn@{scales[-1]}={out['e4m3fn'][-1]}, e5m2={out['e5m2'][-1]}")

# ---------- #360 break scale per format (base 1.0, multiply then quantise) ----------
if not done(360):
    res = {}
    for nm, fmt in (('e4m3fn', F3), ('e4m3std', FS), ('e5m2', F5)):
        # first scale where output reaches max finite; first where output is Inf (kind==1)
        s_reach = None; s_inf = None
        for s in np.concatenate(([1.0], np.logspace(0, 6, 4001))):
            v, kind = fmt.quantize(np.array([s]))[1][0], fmt.quantize(np.array([s]))[2][0]
            if s_reach is None and v == fmt.max_finite: s_reach = float(s)
            if kind == 1: s_inf = float(s); break
        res[nm] = {'first_scale_reaching_max': s_reach, 'first_scale_giving_inf': s_inf,
                   'top_mid': float(fmt.top_mid), 'max_finite': float(fmt.max_finite)}
    R['360'] = res
    prog(360, str({k: v['first_scale_giving_inf'] for k, v in res.items()}))

# ---------- #372 e4m3fn max boundary ----------
if not done(372):
    epss = [0.0, 2**-20, 2**-12, 2**-8, 2**-6, 2**-5, 2**-4, 0.04, 0.1]
    vals = [448.0 * (1 + e) for e in epss]
    R['372'] = {'inputs': vals, 'outputs_fn_ref': [float(v) for v in q(F3, vals)],
                'outputs_std_ref': [float(v) for v in q(FS, vals)],
                'note': 'reference (saturating) semantics; torch lane casts over-range e4m3fn to the NaN code (measured #26) - see edge_gpu for the lane table'}
    prog(372, str(R['372']['outputs_fn_ref']))

# ---------- #373 e5m2 max boundary ----------
if not done(373):
    epss = [0.0, 2**-20, 2**-12, 2**-8, 2**-5, 2**-4, 0.08, 0.2]
    vals = [57344.0 * (1 + e) for e in epss]
    o = q(F5, vals)
    R['373'] = {'inputs': vals, 'outputs': [float(v) for v in o],
                'top_mid': 61440.0}
    prog(373, str(R['373']['outputs']))

# ---------- #375 smallest denormal through stages ----------
if not done(375):
    res = {}
    for nm, fmt, dmin in (('e4m3fn', F3, 2.0**-9), ('e5m2', F5, 2.0**-16)):
        storage = float(q(fmt, [dmin])[0])
        scaled_half = float(q(fmt, [dmin * 0.5])[0])
        scaled_2 = float(q(fmt, [dmin * 2.0])[0])
        # accumulation: fp32 serial sum of n copies (float32 arithmetic)
        s32 = np.float32(0)
        for _ in range(1000): s32 = np.float32(s32 + np.float32(dmin))
        # fp8-requantised accumulation (running sum requantised each step)
        s8 = 0.0
        for _ in range(1000): s8 = float(q(fmt, [s8 + dmin])[0])
        res[nm] = {'min_denormal': dmin, 'after_storage': storage,
                   'after_scale_x0.5': scaled_half, 'after_scale_x2': scaled_2,
                   'fp32_sum_1000': float(s32), 'fp8acc_sum_1000': s8,
                   'exact_1000': 1000 * dmin}
    R['375'] = res
    prog(375, str({k: (v['after_scale_x0.5'], v['fp8acc_sum_1000']) for k, v in res.items()}))

# ---------- #381 saturated max vs true Inf, two-layer probe ----------
if not done(381):
    x = 70000.0
    res = {}
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        y1 = float(q(fmt, [x])[0])
        y2 = float(q(fmt, [y1 * 2.0])[0]) if np.isfinite(y1) else y1
        true2 = 2.0 * x
        res[nm] = {'layer1_out': y1, 'layer1_is_inf': bool(np.isinf(y1)),
                   'layer2_out': y2, 'layer2_rel_err_vs_true': float(abs(y2 - true2) / true2) if np.isfinite(y2) else None,
                   'failure_visible_at_layer': 1 if np.isinf(y1) else (2 if np.isfinite(y2) else 1)}
    R['381'] = res
    prog(381, str({k: (v['layer1_out'], v['layer2_out']) for k, v in res.items()}))

# ---------- #385 huge + many tiny ----------
if not done(385):
    def n_to_change(tiny, mode):
        if mode == 'serial32':
            s = np.float32(1.0)
            for n in range(1, 2_000_001):
                s2 = np.float32(s + np.float32(tiny))
                if s2 != s: return n
                s = s2
            return None
        if mode == 'pairwise32':
            # tinies accumulate in their own fp32 accumulator, merged at the end
            s = np.float32(0)
            for n in range(1, 2_000_001):
                s = np.float32(s + np.float32(tiny))
                if np.float32(1.0) + s != np.float32(1.0): return n
            return None
    res = {}
    for tiny in (2.0**-20, 2.0**-25):
        res[f'tiny={tiny:.3e}'] = {'serial32': n_to_change(tiny, 'serial32'),
                                   'pairwise32': n_to_change(tiny, 'pairwise32'),
                                   'half_ulp_of_1_fp32': 2.0**-24}
    R['385'] = res
    prog(385, str(res))

# ---------- #386 smallest addition moving a saturated output ----------
if not done(386):
    res = {}
    for nm, fmt, sat in (('e4m3fn', F3, 448.0), ('e5m2_maxfinite', F5, 57344.0)):
        lo, hi = 0.0, fmt.top_step  # search delta in (0, top_step]
        # smallest delta (binary search on representable grid) with q(sat+delta) != sat
        d = None
        for cand in np.linspace(0, fmt.top_step, 4097)[1:]:
            if float(q(fmt, [sat + cand])[0]) != sat: d = float(cand); break
        res[nm] = {'saturated_value': sat, 'top_step': float(fmt.top_step),
                   'smallest_delta_that_moves': d,
                   'at_exactly_half_step': float(q(fmt, [sat + fmt.top_step / 2])[0])}
    res['e5m2_inf'] = {'note': 'a true Inf output never moves under any finite addition (Inf + d = Inf)'}
    R['386'] = res
    prog(386, str({k: v.get('smallest_delta_that_moves') for k, v in res.items() if isinstance(v, dict)}))

# ---------- #387 sign symmetry at boundaries ----------
if not done(387):
    ladder = np.concatenate((F3.vals, F5.vals))
    bad3 = bad5 = 0
    for fmt, name in ((F3, 'e4m3fn'), (F5, 'e5m2')):
        v = fmt.vals
        pos = fmt.quantize(v)[1]; neg = fmt.quantize(-v)[1]
        bad = int((neg != -pos).sum())
        if name == 'e4m3fn': bad3 = bad
        else: bad5 = bad
    # zero sign: reference maps -0.0 to code 0 (session-1 #27)
    R['387'] = {'asymmetric_finite_magnitudes_e4m3fn': bad3, 'asymmetric_finite_magnitudes_e5m2': bad5,
                'zero_sign': 'reference quantiser maps -0.0 to code 0x00 (sign of zero dropped); all finite magnitudes exactly sign-mirrored (exhaustive over both magnitude tables)'}
    prog(387, f'asym {bad3}/{bad5}')

# ---------- #388 zero x large across scale orderings ----------
if not done(388):
    big = 1e30
    res = {}
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        prod_first = (0.0 * big) * 1e10            # product first, then scale: exact 0
        scaled_partner = float(q(fmt, [big * 1e10])[0])   # partner scaled first, then stored
        prod_after = 0.0 * scaled_partner          # 0 * Inf = NaN; 0 * finite = 0
        res[nm] = {'product_then_scale': prod_first, 'partner_after_scale': scaled_partner,
                   'zero_times_scaled_partner': prod_after}
    R['388'] = res
    prog(388, str({k: v['zero_times_scaled_partner'] for k, v in res.items()}))

# ---------- #391 small scales -> block behaves as zero ----------
if not done(391):
    res = {}
    blk = rng.standard_normal(1024)
    mx = np.abs(blk).max()
    for nm, fmt, dmin in (('e4m3fn', F3, 2.0**-9), ('e5m2', F5, 2.0**-16)):
        # store quantise(x*s) (block scale s applied on store); block is all-zero
        # iff every |x*s| rounds to 0, i.e. max|x*s| < dmin/2 (tie at =dmin/2 -> even -> 0)
        thr = (dmin / 2) / mx
        s_test = thr * 0.999
        allzero = bool(np.all(q(fmt, blk * s_test) == 0))
        s_above = thr * 1.001
        n_nonzero_above = int((q(fmt, blk * s_above) != 0).sum())
        res[nm] = {'threshold_scale_all_zero': float(thr), 'verified_all_zero_below': allzero,
                   'nonzero_count_just_above': n_nonzero_above, 'block_max_abs': float(mx), 'block_n': 1024}
    R['391'] = res
    prog(391, str({k: v['threshold_scale_all_zero'] for k, v in res.items()}))

# ---------- #392 large scales -> block saturates uniform ----------
if not done(392):
    res = {}
    blk = rng.standard_normal(1024)
    mn = np.abs(blk[blk != 0]).min()
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        # all outputs identical (== max finite or Inf) once min|x*s| >= top_mid
        thr = float(fmt.top_mid) / mn
        out = q(fmt, blk * (thr * 1.001))
        res[nm] = {'threshold_scale_all_saturated': thr,
                   'distinct_outputs_just_above': int(len(np.unique(out))),
                   'saturated_value': float(out[0]), 'block_min_nonzero_abs': float(mn)}
    R['392'] = res
    prog(392, str({k: v['threshold_scale_all_saturated'] for k, v in res.items()}))

# ---------- #393 boundary assignment stability ----------
if not done(393):
    x = rng.standard_normal((64, 32))
    # exact-midpoint values appended (midpoints between adjacent codes)
    mids = (F3.vals[:-1] + F3.vals[1:]) / 2
    x[0, :len(mids) % 32] = mids[:len(mids) % 32] if len(mids) >= 32 else np.resize(mids, 32)
    ref = None; stable = True
    for _ in range(100):
        codes = np.stack([qc(F3, row) for row in x])
        if ref is None: ref = codes
        elif not np.array_equal(codes, ref): stable = False
    # amax tie: two blocks sharing the same amax value get the same scale regardless of position
    R['393'] = {'codes_identical_over_100_runs': stable,
                'mechanism': 'block assignment and RNE quantisation are pure functions of the values; amax (max) is order-invariant, so no run-to-run flip is possible in a deterministic implementation'}
    prog(393, f'stable={stable}')

# ---------- #395 repeated scale round trips ----------
if not done(395):
    res = {}
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        for s in (2.0, 1.5, 10.0):
            v = fmt.vals.copy()
            cur = v.copy()
            steps = np.zeros(len(v), dtype=int)
            settled = np.zeros(len(v), dtype=bool)
            for t in range(1, 2001):
                nxt = q(fmt, q(fmt, cur * s) / s)
                moved = nxt != cur
                steps[(~settled) & (~moved)] = t
                settled |= ~moved
                cur = nxt
                if not moved.any(): break
            res[f'{nm}_s={s}'] = {'values_moved_from_start': int((cur != v).sum()),
                                  'of': int(len(v)), 'max_code_drift_steps': int(np.abs(qc(fmt, cur).astype(int) - qc(fmt, v).astype(int)).max()),
                                  'max_settle_iters': int(steps.max()), 'final_max_abs_dev': float(np.abs(cur - v).max())}
    R['395'] = res
    prog(395, str({k: v['values_moved_from_start'] for k, v in res.items()}))

# ---------- #396 NaN scale spread per granularity ----------
if not done(396):
    x = rng.standard_normal((64, 256))
    res = {}
    d = x * np.nan
    res['per_tensor'] = {'nan_elements': int(np.isnan(d).sum()), 'of': int(x.size)}
    xb = x.copy(); xb[:, 64:96] = xb[:, 64:96] * np.nan
    res['block32'] = {'nan_elements': int(np.isnan(xb).sum()), 'of': int(x.size)}
    xr = x.copy(); xr[5, :] = xr[5, :] * np.nan
    res['per_row'] = {'nan_elements': int(np.isnan(xr).sum()), 'of': int(x.size)}
    R['396'] = res
    prog(396, str({k: v['nan_elements'] for k, v in res.items()}))

# ---------- #397 Inf scale per format ----------
if not done(397):
    xs = np.array([2.0, -2.0, 0.0, 100.0])
    res = {}
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        scaled = xs * np.inf
        out = q(fmt, scaled)
        res[nm] = {'inputs': xs.tolist(), 'after_inf_scale_and_store': [float(v) for v in out],
                   'categories': ['inf->maxfinite' if np.isfinite(v) and abs(v) == fmt.max_finite else ('inf' if np.isinf(v) else ('nan' if np.isnan(v) else 'finite')) for v in out]}
    R['397'] = res
    prog(397, str({k: v['after_inf_scale_and_store'] for k, v in res.items()}))

# ---------- #399 softmax with one Inf (e5m2) ----------
if not done(399):
    row = np.array([1.0, 2.0, np.inf, 0.5, -1.0])
    mx = row.max()
    e = np.exp(row - mx); p_ms = e / e.sum()
    e2 = np.exp(row); p_noms = e2 / e2.sum()
    R['399'] = {'with_max_subtraction': [float(v) for v in p_ms],
                'without_max_subtraction': [float(v) for v in p_noms],
                'is_one_hot': bool(np.nansum(p_ms) == 1.0 and np.sum(p_ms == 1.0) == 1)}
    prog(399, str(R['399']['with_max_subtraction']))

# ---------- #400 softmax all-equal row, fp8-stored probs ----------
if not done(400):
    res = {}
    for K in (8, 128, 1024, 32000, 151936):
        p = np.full(K, 1.0 / K)
        for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
            stored = q(fmt, p)
            res[f'K={K}_{nm}'] = {'stored_value': float(stored[0]),
                                  'max_deviation_from_uniform': float(np.abs(stored - 1.0 / K).max()),
                                  'relative_deviation': float(np.abs(stored[0] - 1.0 / K) / (1.0 / K)) if stored[0] != 0 else 1.0,
                                  'sum_after_storage': float(stored.sum())}
    R['400'] = res
    prog(400, str({k: v['relative_deviation'] for k, v in res.items()}))

# ---------- #401 all-negative-large softmax ----------
if not done(401):
    row = np.array([-100.0, -101.0, -105.0, -120.0])
    mx = row.max(); e = np.exp(row - mx); p = e / e.sum()
    e_raw = np.exp(row.astype(np.float32))
    res = {'with_maxsub_probs': [float(v) for v in p], 'with_maxsub_sum': float(p.sum()),
           'raw_exp_fp32': [float(v) for v in e_raw],
           'exp_stored_e5m2_at_gaps': {}}
    for gap in (5.0, 10.0, 11.0, 11.79, 12.0, 20.0):
        res['exp_stored_e5m2_at_gaps'][f'gap={gap}'] = float(q(F5, [np.exp(-gap)])[0])
    for gap in (6.0, 6.93, 7.0, 20.0):
        res['exp_stored_e5m2_at_gaps'][f'e4m3_gap={gap}'] = float(q(F3, [np.exp(-gap)])[0])
    R['401'] = res
    prog(401, f"maxsub sum={res['with_maxsub_sum']}")

# ---------- #402 layernorm constant row ----------
if not done(402):
    row = np.full(64, 3.25)
    for eps in (1e-5, 1e-12, 0.0):
        mu, var = row.mean(), row.var()
        with np.errstate(invalid='ignore', divide='ignore'):
            y = (row - mu) / np.sqrt(var + eps)
        R['402'] = R.get('402', {})
        R['402'][f'eps={eps}'] = {'distinct_outputs': [float(v) for v in np.unique(y)],
                                  'all_zero': bool(np.all(y == 0)), 'all_nan': bool(np.all(np.isnan(y)))}
    prog(402, str(R['402']))

# ---------- #403 layernorm outlier crush ----------
if not done(403):
    res = {}
    base = rng.standard_normal(1024)
    for A in (10.0, 100.0, 1000.0, 1e4, 1e6):
        row = base.copy(); row[0] = A
        mu, var = row.mean(), row.var()
        y = (row - mu) / np.sqrt(var + 1e-5)
        for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
            stored = q(fmt, y)
            res[f'A={A:g}_{nm}'] = {'nonzero_outputs': int((stored != 0).sum()), 'of': 1024,
                                    'nonzero_excluding_outlier': int((stored[1:] != 0).sum())}
    R['403'] = res
    prog(403, str({k: v['nonzero_excluding_outlier'] for k, v in res.items()}))

# ---------- #404 residual add saturation pairs ----------
if not done(404):
    res = {}
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        vals = fmt.vals
        # smallest-sum pair (a,b) of representable values with a+b > max_finite
        best = None
        for a in vals:
            need = fmt.max_finite - a
            cand = vals[vals > need]
            if len(cand):
                b = cand[0]; s = a + b
                if best is None or s < best[2]: best = (float(a), float(b), float(s))
        # smallest pair whose sum actually converts to the saturated code (max or Inf)
        conv = None
        for a in vals:
            for b in vals:
                s = a + b
                if s > fmt.top_mid:
                    if conv is None or s < conv[2]: conv = (float(a), float(b), float(s))
        res[nm] = {'smallest_over_max_pair': best, 'smallest_pair_converting_to_saturation': conv,
                   'top_mid': float(fmt.top_mid), 'max_finite': float(fmt.max_finite)}
    R['404'] = res
    prog(404, str({k: v['smallest_over_max_pair'] for k, v in res.items()}))

# ---------- #405 residual absorption ratio ----------
if not done(405):
    res = {}
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        rows = []
        for X in (fmt.vals[len(fmt.vals) // 2], fmt.vals[-1], fmt.vals[8]):
            # largest r with q(X + r) == X is the half-step above X (tie -> even may extend)
            lo_i = np.searchsorted(fmt.vals, X)
            step_above = (fmt.vals[min(lo_i + 1, len(fmt.vals) - 1)] - X) if lo_i + 1 < len(fmt.vals) else fmt.top_step
            rows.append({'X': float(X), 'half_step_above': float(step_above / 2),
                         'absorption_ratio': float((step_above / 2) / X)})
        res[nm] = rows
    R['405'] = res
    prog(405, str({k: [(r['X'], r['absorption_ratio']) for r in v] for k, v in res.items()}))

# ---------- #407 sigmoid saturation range ----------
if not done(407):
    res = {}
    xs = np.linspace(-30, 30, 12001)
    sig = 1 / (1 + np.exp(-xs))
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        stored = q(fmt, sig)
        hi = xs[stored == 1.0]
        lo = xs[stored == 0.0]
        res[nm] = {'inputs_where_output_is_exactly_1_from': float(hi.min()) if len(hi) else None,
                   'inputs_where_output_is_exactly_0_up_to': float(lo.max()) if len(lo) else None}
    res['fp32'] = {'sigma_at_16.6': float(1 / (1 + np.exp(-16.6))), 'note': 'fp32 keeps gradient-relevant differences to |x| ~ 16.6 (sigma ~ 6e-8); fp8 storage kills them far earlier'}
    R['407'] = res
    prog(407, str({k: v for k, v in res.items() if k != 'fp32'}))

# ---------- #408 attention exp overflow/underflow gaps ----------
if not done(408):
    res = {}
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        dmin = fmt.vals[0]
        g_zero = -np.log(dmin / 2)          # exp(-g) < half min subnormal -> 0
        g_over = np.log(fmt.top_mid)        # exp(g) > top_mid -> saturate/Inf
        res[nm] = {'gap_where_exp_neg_stores_zero': float(g_zero), 'gap_where_exp_pos_overflows': float(g_over),
                   'min_subnormal': float(dmin)}
    res['fp32'] = {'exp_overflow_gap': float(np.log(np.finfo(np.float32).max)),
                   'exp_zero_gap': float(-np.log(np.nextafter(np.float32(0), np.float32(1))))}
    R['408'] = res
    prog(408, str({k: v for k, v in res.items()}))

# ---------- #409 extreme key poisons attention ----------
if not done(409):
    res = {}
    S, D = 128, 64
    Qm = rng.standard_normal((S, D)); Km = rng.standard_normal((S, D)); Vm = rng.standard_normal((S, D))
    scores = Qm @ Km.T / np.sqrt(D)
    def attn_out(sc):
        m = sc.max(axis=1, keepdims=True); e = np.exp(sc - m); return (e / e.sum(axis=1, keepdims=True)) @ Vm
    base = attn_out(scores)
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        counts = {}
        for f in (2.0, 8.0, 32.0, 128.0, 1024.0):
            Km2 = Km.copy(); Km2[0] *= f
            sc2 = q(fmt, (Qm @ Km2.T / np.sqrt(D)))
            out2 = attn_out(sc2)
            out2q = q(fmt, out2)
            baseq = q(fmt, attn_out(q(fmt, scores)))
            step = np.abs(out2q - baseq)
            counts[f'f={f:g}'] = {'queries_with_any_output_changed_by_>=1_step': int((step.max(axis=1) > 0).sum()),
                                  'of': S, 'mean_max_change': float(step.max(axis=1).mean())}
        res[nm] = counts
    R['409'] = res
    prog(409, str({k: {kk: vv['queries_with_any_output_changed_by_>=1_step'] for kk, vv in v.items()} for k, v in res.items()}))

# ---------- #410 masked leak ----------
if not done(410):
    res = {}
    n_real, n_mask = 96, 32
    real = rng.standard_normal(n_real) * 2
    mx = real.max()
    Z = np.exp(real - mx).sum()
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        row = {}
        for fill in (-1e9, -65504.0, -100.0, -30.0, -20.0):
            f_stored = float(q(fmt, [fill])[0])
            leak = n_mask * np.exp(f_stored - mx) / (Z + n_mask * np.exp(f_stored - mx)) if f_stored > -1e30 else 0.0
            row[f'fill={fill:g}'] = {'stored_fill': f_stored, 'leaked_mass': float(leak)}
        res[nm] = row
    R['410'] = res
    prog(410, str({k: {kk: vv['leaked_mass'] for kk, vv in v.items()} for k, v in res.items()}))

# ---------- #411 e4m3 mask substitute vs e5m2 true -Inf ----------
if not done(411):
    res = {}
    n_real, n_mask = 96, 32
    for regime, centre in (('mid (-30)', -30.0), ('deep (-440, e4m3 only)', -440.0)):
        real = centre + rng.standard_normal(n_real) * 2
        mx = real.max(); Z = np.exp(real - mx).sum()
        # e4m3: scores stored e4m3fn, mask substitute = -448 (the most negative encodable)
        real3 = q(F3, real); mx3 = real3.max(); Z3 = np.exp(real3 - mx3).sum()
        leak3 = n_mask * np.exp(-448.0 - mx3) / (Z3 + n_mask * np.exp(-448.0 - mx3))
        # e5m2: mask = -Inf exactly
        leak5 = 0.0
        res[regime] = {'e4m3fn_substitute_-448_leaked_mass': float(leak3), 'e5m2_true_-inf_leaked_mass': leak5,
                       'score_max': float(mx)}
    R['411'] = res
    prog(411, str({k: v['e4m3fn_substitute_-448_leaked_mass'] for k, v in res.items()}))

# ---------- #414 distribution sum deficit ----------
if not done(414):
    res = {}
    for K in (1024, 32000, 151936, 256000):
        p = rng.dirichlet(np.ones(K))
        for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
            raw = q(fmt, p)
            s = p.max() / fmt.max_finite
            scaled = q(fmt, p / s) * s
            res[f'K={K}_{nm}'] = {'raw_sum': float(raw.sum()), 'raw_deficit': float(1 - raw.sum()),
                                  'amax_scaled_sum': float(scaled.sum()), 'amax_scaled_deficit': float(1 - scaled.sum()),
                                  'nonzero_raw': int((raw != 0).sum())}
    R['414'] = res
    prog(414, str({k: round(v['raw_deficit'], 4) for k, v in res.items()}))

# ---------- #415 sampling a zero-rounded token ----------
if not done(415):
    K = 4096
    p = rng.dirichlet(np.ones(K) * 0.3)
    pq = q(F5, p / (p.max() / F5.max_finite)) * (p.max() / F5.max_finite)
    pq = pq / pq.sum()
    zeros = pq == 0
    cdf = np.cumsum(pq)
    draws = rng.random(1_000_000)
    idx = np.searchsorted(cdf, draws)
    picked_zero = int(zeros[np.minimum(idx, K - 1)].sum())
    R['415'] = {'zero_prob_tokens': int(zeros.sum()), 'of': K, 'draws': 1_000_000,
                'times_a_zero_prob_token_was_picked': picked_zero,
                'mechanism': 'inverse-CDF: a zero-probability token owns a zero-width CDF interval; Gumbel-max gives it log(0) = -inf. Both standard samplers make it unreachable; the fp8 risk is the opposite (deficit mass, #414)'}
    prog(415, f'picked_zero={picked_zero} of 1e6, zero tokens={int(zeros.sum())}')

# ---------- #416 temperature breakage ----------
if not done(416):
    res = {}
    for nm, fmt, dmin in (('e4m3fn', F3, 2.0**-9), ('e5m2', F5, 2.0**-16)):
        res[nm] = {'temperature_rounds_to_zero_at_or_below': dmin / 2,
                   'smallest_nonzero_stored_temperature': dmin,
                   'note': 'dividing by a stored temperature of exactly 0 gives +-Inf (nonzero logit) or NaN (0/0); at T = dmin the effective temperature is up to 2x off'}
    R['416'] = res
    prog(416, str({k: v['temperature_rounds_to_zero_at_or_below'] for k, v in res.items()}))

# ---------- #417 fp8 loss reads zero ----------
if not done(417):
    res = {}
    for nm, fmt, dmin in (('e4m3fn', F3, 2.0**-9), ('e5m2', F5, 2.0**-16)):
        res[nm] = {'loss_reads_zero_below': dmin / 2,
                   'with_loss_scale_2^10': (dmin / 2) / 1024}
    R['417'] = res
    prog(417, str(res))

# ---------- #418 gradient staircase ----------
if not done(418):
    res = {}
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        sub = fmt.vals[fmt.vals < (2.0 ** (1 - (7 if nm == 'e4m3fn' else 15)))]
        min_normal = float(fmt.vals[len(fmt.vals) - 1])  # placeholder replaced below
        # min normal: e4m3fn 2^-6, e5m2 2^-14
        mn = 2.0**-6 if nm == 'e4m3fn' else 2.0**-14
        subs = fmt.vals[fmt.vals < mn]
        res[nm] = {'min_normal': mn, 'subnormal_steps_below_min_normal': [float(v) for v in subs],
                   'n_subnormal_treads': int(len(subs)),
                   'gradient_at_half_min_subnormal_rounds_to': float(q(fmt, [subs[0] / 2])[0]) if len(subs) else None}
    R['418'] = res
    prog(418, str({k: v['n_subnormal_treads'] for k, v in res.items()}))

# ---------- #419 update survival RNE vs SR ----------
if not done(419):
    res = {}
    fmt = F3
    # weight sits exactly on a code; step = local grid step
    w = 1.0
    step = float(fmt.vals[np.searchsorted(fmt.vals, 1.0) + 1] - 1.0)
    for ratio in (0.01, 0.1, 0.25, 0.5, 0.9):
        u = ratio * step
        rne = float(q(fmt, [w + u])[0]) != w
        trials = 20000
        draws = rng.random(trials)
        # SR: round up with prob = fractional position between codes
        lo = w; hi = w + step
        surv = int((draws < ratio).sum())
        res[f'u/step={ratio}'] = {'rne_survives': bool(rne), 'sr_survival_rate': surv / trials, 'sr_expected': ratio}
    R['419'] = res
    prog(419, str({k: (v['rne_survives'], round(v['sr_survival_rate'], 3)) for k, v in res.items()}))

# ---------- #420 optimiser state boundaries ----------
if not done(420):
    res = {}
    b1, b2 = 0.9, 0.999
    for g in (1e-3, 0.01, 0.1, 1.0, 10.0, 25.0, 100.0, 500.0):
        for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
            m = v = 0.0; first = None
            for t in range(1, 200001):
                m = float(q(fmt, [b1 * m + (1 - b1) * g])[0])
                v = float(q(fmt, [b2 * v + (1 - b2) * g * g])[0])
                mt, vt = g * (1 - b1 ** t), g * g * (1 - b2 ** t)
                if first is None and (m != mt and abs(m - mt) > abs(mt) * 0.5 + 1e-12 or v != vt and abs(v - vt) > abs(vt) * 0.5 + 1e-12):
                    pass
                if first is None and (abs(m) >= fmt.max_finite or abs(v) >= fmt.max_finite or (t > 50 and (m == 0 or v == 0))):
                    first = t; break
            res[f'g={g}_{nm}'] = {'first_boundary_step (saturation or state collapse to 0)': first,
                                  'final_m': m, 'final_v': v, 'true_m': g, 'true_v': g * g}
    R['420'] = res
    prog(420, 'done')

# ---------- #421 momentum memory length ----------
if not done(421):
    res = {}
    beta = 0.9
    for nm, fmt, dmin in (('e4m3fn', F3, 2.0**-9), ('e5m2', F5, 2.0**-16)):
        c = 1.0; death = None
        for t in range(1, 100000):
            c = float(q(fmt, [beta * c])[0])
            if c == 0.0: death = t; break
        res[nm] = {'impulse_contribution_hits_exact_zero_at_step': death}
    c = 1.0; death32 = None
    for t in range(1, 100000):
        c = np.float32(beta) * np.float32(c)
        if c == 0: death32 = t; break
    res['fp32'] = {'impulse_contribution_hits_exact_zero_at_step': int(death32) if death32 else None}
    R['421'] = res
    prog(421, str(res))

# ---------- #424 positional encodings ----------
if not done(424):
    d = 128
    i = np.arange(d // 2)
    freqs = 10000 ** (-2 * i / d)
    res = {}
    for pos in (0, 1000, 100000, 2**22, 2**24):
        ang = pos * freqs
        pe = np.concatenate([np.sin(ang), np.cos(ang)])
        for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
            err = np.abs(q(fmt, pe) - pe).max()
            res[f'pos={pos}_{nm}'] = {'max_abs_quantise_err': float(err)}
    # fp32 angle degradation: angle computed in fp32 loses integer precision
    ang32 = np.float32(2**24) * np.float32(freqs)
    ang64 = (2**24) * freqs
    res['fp32_angle_err_at_pos_2^24'] = {'max_abs_sin_err_from_angle_rounding': float(np.abs(np.sin(ang32.astype(np.float64)) - np.sin(ang64)).max())}
    res['range_check'] = 'sinusoidal PE and RoPE cos/sin live in [-1,1] by construction: the fp8 range is never exceeded at any position; quantise error is position-independent (set by the step in [0.5,1])'
    R['424'] = res
    prog(424, str({k: v for k, v in res.items() if isinstance(v, dict) and 'max_abs_quantise_err' in v}))

# ---------- #425 rotary norm preservation ----------
if not done(425):
    res = {}
    head_dim, theta = 128, 500000.0
    i = np.arange(head_dim // 2)
    freqs = theta ** (-2 * i / head_dim)
    pos = np.arange(8192)
    ang = np.outer(pos, freqs)          # (8192, 64)
    cs, sn = np.cos(ang), np.sin(ang)
    th = rng.uniform(0, 2 * np.pi, (8192, 64))
    x, y = np.cos(th), np.sin(th)
    for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
        cq, sq = q(fmt, cs), q(fmt, sn)
        xr = x * cq - y * sq; yr = x * sq + y * cq
        norm = np.sqrt(xr**2 + yr**2)
        outq = q(fmt, xr), q(fmt, yr)
        norm2 = np.sqrt(outq[0]**2 + outq[1]**2)
        res[nm] = {'norm_ratio_mean (fp8 cos/sin only)': float(norm.mean()),
                   'norm_ratio_max_dev (fp8 cos/sin only)': float(np.abs(norm - 1).max()),
                   'norm_dev_max (cos/sin and output stored)': float(np.abs(norm2 - 1).max()),
                   'norm_dev_mean (cos/sin and output stored)': float(np.abs(norm2 - 1).mean())}
    R['425'] = res
    prog(425, str({k: round(v['norm_ratio_max_dev (fp8 cos/sin only)'], 5) for k, v in res.items()}))

# ---------- #433 broadcast scale early vs late ----------
if not done(433):
    A = rng.standard_normal((4096, 256)) * 3
    res = {}
    for mult in (2.0, 8.0):
        s = mult * A.std() / 1.0
        early = q(F3, A * s)                     # scale folded in before storage: can saturate
        late = q(F3, A) * s                      # storage at unit scale, scale applied after (fp32/fp64)
        res[f'scale_factor={mult}x_std'] = {
            'early_saturated_values': int((np.abs(A * s) > F3.top_mid).sum()),
            'early_flushed_values': int(((np.abs(A * s) < 2.0**-10) & (A != 0)).sum()),
            'late_saturated_values': 0,
            'late_rel_rms_err': float(np.sqrt(np.mean((late - A * s)**2)) / np.sqrt(np.mean((A * s)**2))),
            'early_rel_rms_err': float(np.sqrt(np.mean((early - A * s)**2)) / np.sqrt(np.mean((A * s)**2)))}
    R['433'] = res
    prog(433, str({k: v['early_saturated_values'] for k, v in res.items()}))

# ---------- #434 identical denormal dot growth ----------
if not done(434):
    res = {}
    d = 2.0**-9  # e4m3fn min subnormal; B = 1.0 so each product = d
    for mode in ('fp32_serial', 'fp16_serial', 'e4m3fn_serial', 'fp32_tree'):
        s = np.float32(0) if mode.startswith('fp32') else (np.float16(0) if mode == 'fp16_serial' else 0.0)
        stall = None; vals = {}
        N = 100000
        if mode == 'fp32_tree':
            # pairwise: accumulate in blocks of 1024 then merge (models tree reduction)
            tot = np.float32(0); blk = np.float32(0)
            for n in range(1, N + 1):
                blk = np.float32(blk + np.float32(d))
                if n % 1024 == 0: tot = np.float32(tot + blk); blk = np.float32(0)
            vals['final'] = float(tot + blk); vals['exact'] = N * d
        else:
            for n in range(1, N + 1):
                if mode == 'fp32_serial': s = np.float32(s + np.float32(d))
                elif mode == 'fp16_serial': s = np.float16(s + np.float16(d))
                else: s = float(q(F3, [s + d])[0])
                if stall is None and n > 16 and s == prev: stall = n
                prev = s
            vals['final'] = float(s); vals['exact'] = N * d
            vals['stall_step'] = stall
        res[mode] = vals
    R['434'] = res
    prog(434, str({k: (v['final'], v.get('stall_step')) for k, v in res.items()}))

# ---------- #435 alternating max dot residue ----------
if not done(435):
    res = {}
    for nm, fmt, mx in (('e4m3fn', F3, 448.0), ('e5m2', F5, 57344.0)):
        seq = np.array([mx, mx, -mx, -mx] * 250)   # pairs of same sign: serial fp8 acc saturates mid-stream
        s32 = np.float32(0)
        for v in seq: s32 = np.float32(s32 + np.float32(v))
        s8 = 0.0
        for v in seq: s8 = float(q(fmt, [s8 + v])[0])
        alt = np.array([mx, -mx] * 500)
        s8b = 0.0
        for v in alt: s8b = float(q(fmt, [s8b + v])[0])
        res[nm] = {'exact_sum': 0.0, 'fp32_serial_[+,+,-,-]': float(s32),
                   'fp8acc_serial_[+,+,-,-]': s8, 'fp8acc_serial_[+,-]': s8b}
    R['435'] = res
    prog(435, str({k: v['fp8acc_serial_[+,+,-,-]'] for k, v in res.items()}))

# ---------- #440 feedback iteration ----------
if not done(440):
    res = {}
    D = 256
    W = rng.standard_normal((D, D))
    for rho in (0.9, 1.0, 1.1):
        Wn = W * (rho / np.abs(np.linalg.eigvals(W)).max())
        for nm, fmt in (('e4m3fn', F3), ('e5m2', F5)):
            x = q(fmt, rng.standard_normal(D))
            cls = 'nonzero fixed point'; steps = None
            for t in range(1, 2001):
                xn = q(fmt, Wn @ x)
                if np.array_equal(xn, x): cls = 'nonzero fixed point' if np.any(xn != 0) else 'all-zero fixed point'; steps = t; break
                if np.any(np.isinf(xn)): cls = 'infinity/NaN'; steps = t; break
                if np.all(xn == 0): cls = 'all-zero fixed point'; steps = t; break
                x = xn
            else:
                cls = 'no fixed point in 2000 steps (limit cycle / slow drift)'
            res[f'rho={rho}_{nm}'] = {'class': cls, 'steps': steps,
                                      'max_abs_final': float(np.abs(x).max())}
    R['440'] = res
    prog(440, str({k: v['class'] for k, v in res.items()}))

prog('ALL', 'EDGE VM LAB DONE')
