#!/usr/bin/env python3
"""FMT tranche A2: hypothetical-format ideas #6 (e3m4), #7 (e6m1), #8 (e2m5).
Same FP8 reference class, alternate bit splits, FN convention, bias = 2^(e-1)-1.
Mean |relative error| over log-uniform ensembles via exact-endpoint numeric
integration (float64 logs)."""
import json, math, sys
sys.path.insert(0, '~/workspace/anychip-probes/fp8-2000-run/harness')
from fp8ref import FP8, E4M3FN, E5M2

E3M4 = FP8('E3M4', 3, 4, 3, 'fn')
E6M1 = FP8('E6M1', 6, 1, 31, 'fn')
E2M5 = FP8('E2M5', 2, 5, 1, 'fn')

def mean_abs_rel_err(f, lo, hi):
    """Mean |q(x)-x|/x over log-uniform density on [lo, hi]; saturating above max finite."""
    mags = [float(v) for _, v in f.positive_magnitudes()]
    top = mags[-1]
    num, den = 0.0, math.log(hi / lo)
    edges = [lo] + [m for m in mags if lo < m < hi] + [hi]
    for a, b in zip(edges, edges[1:]):
        mid = (a + b) / 2  # not the rounding midpoint if interval spans a code edge asymmetrically; use exact:
        # determine the code that [a,b] rounds to by sampling the interval's rounding midpoint structure:
        # split at the true rounding midpoint between the bracketing codes.
        import bisect
        i = bisect.bisect_right(mags, a)
        lo_code = mags[i - 1] if i > 0 else 0.0
        hi_code = mags[i] if i < len(mags) else top
        m = (lo_code + hi_code) / 2
        for seg_lo, seg_hi, q in ((a, min(b, m), lo_code), (max(a, m), b, hi_code)):
            if seg_hi <= seg_lo:
                continue
            # integral of |q-x|/x * (1/x) dx = | integral (q/x^2 - 1/x) dx | per monotone part; q>=x or q<x on each seg
            val = abs((-q / seg_hi + q / seg_lo) - (math.log(seg_hi) - math.log(seg_lo)))
            num += val
    return num / den

def finite_total(f):
    return len(f.finite_codes())

R = {}

# #6 e3m4
c6 = {'finite_total': finite_total(E3M4)}
step_e3m4_at_1 = 2.0 ** -4
e_e3m4 = mean_abs_rel_err(E3M4, 2.0 ** -6, 30.0)
e_e4m3 = mean_abs_rel_err(E4M3FN, 2.0 ** -6, 30.0)
n_e3m4 = mean_abs_rel_err(E3M4, 0.25, 30.0)
n_e4m3 = mean_abs_rel_err(E4M3FN, 0.25, 30.0)
R[6] = (f"Hypothetical e3m4 (bias 3, FN convention): max finite {float(E3M4.max_finite())}, min subnormal "
        f"{float(E3M4.min_subnormal())} (2^-6), {c6['finite_total']} finite codes. Near 1.0 its step is "
        f"{step_e3m4_at_1} vs e4m3's 0.125 - the extra mantissa bit exactly HALVES the step and the max error "
        f"near one. The cost is range at BOTH ends: max finite 30 vs e4m3FN's 448 (15x narrower at the top) "
        f"and min subnormal 2^-6 vs e4m3's 2^-9 (8x coarser at the floor). Verdict error at matched range "
        f"coverage splits by what 'coverage' includes: over e3m4's NORMAL shelf [0.25, 30] it wins as "
        f"advertised ({n_e3m4:.4f} vs e4m3FN {n_e4m3:.4f} mean |relative error|); over its whole window "
        f"[2^-6, 30] it LOSES ({e_e3m4:.4f} vs {e_e4m3:.4f}), because the log-uniform mass near its floor sits "
        "in e3m4's subnormal shallows (relative error up to 50%) where e4m3 still has normals. The extra "
        "mantissa bit buys its 2x only on the normal shelf, and nothing above 30 exists at all.", {})

# #7 e6m1
c7 = {'finite_total': finite_total(E6M1)}
e_e6m1 = mean_abs_rel_err(E6M1, 2.0 ** -20, 2.0 ** 20)
e_e5m2_wide = mean_abs_rel_err(E5M2, 2.0 ** -20, 2.0 ** 20)
i_e6m1 = mean_abs_rel_err(E6M1, 2.0 ** -14, 2.0 ** 14)
i_e5m2 = mean_abs_rel_err(E5M2, 2.0 ** -14, 2.0 ** 14)
R[7] = (f"Hypothetical e6m1 (bias 31, FN convention): max finite {float(E6M1.max_finite()):.3e} (2^32), min "
        f"subnormal {float(E6M1.min_subnormal()):.3e} (2^-31), {c7['finite_total']} finite codes - range "
        f"extends to 2^32 vs e5m2's 57344 (a {float(E6M1.max_finite()) / 57344:.0f}x wider top) and down to "
        f"2^-31 vs 2^-16. The price: one mantissa bit means a 50% relative step everywhere. Verdict error on "
        f"a wide-range ensemble [2^-20, 2^20]: e6m1 {e_e6m1:.4f} BEATS e5m2 {e_e5m2_wide:.4f} - not through "
        "precision but through coverage: ~20% of that ensemble's mass falls outside e5m2's window entirely "
        "(saturates at the top, underflows to zero at the bottom, ~100% error each), while e6m1 never leaves "
        f"its range. Head-to-head inside e5m2's own range [2^-14, 2^14] the ranking flips: e5m2 {i_e5m2:.4f} "
        f"vs e6m1 {i_e6m1:.4f}. So the extra exponent bit pays only for tensors that genuinely overflow e5m2, "
        "and what it buys there is catastrophe avoidance, not accuracy.", {})

# #8 e2m5 crossover. NOTE: with bias 1, e2m5's smallest NORMAL is 1.0 - everything
# below 1.0 is subnormal (step 1/32). Two sweeps: (a) ensemble on its normal shelf
# [1, 2^t]; (b) ensemble reaching below 1.0, where the subnormal desert bites.
rows_a = []
for t in range(1, 7):
    rows_a.append((t, mean_abs_rel_err(E2M5, 1.0, 2.0 ** t), mean_abs_rel_err(E4M3FN, 1.0, 2.0 ** t)))
cross_a = next((t for t, a, b in rows_a if a > b), None)
low = (mean_abs_rel_err(E2M5, 2.0 ** -6, 4.0), mean_abs_rel_err(E4M3FN, 2.0 ** -6, 4.0))
tab_a = '; '.join(f"range 2^{t}: e2m5 {a:.4f} vs e4m3 {b:.4f}" for t, a, b in rows_a)
R[8] = (f"Hypothetical e2m5 (bias 1, FN convention): max finite {float(E2M5.max_finite())}, min subnormal "
        f"{float(E2M5.min_subnormal())} (2^-5) - and the catch: with bias 1 its smallest NORMAL is 1.0, so "
        f"everything below 1.0 is a coarse subnormal ramp (absolute step 1/32). On its normal shelf "
        f"(log-uniform [1, 2^t]): {tab_a}. e2m5 beats e4m3FN through dynamic range 2^{cross_a - 1} and first "
        f"loses at 2^{cross_a}, when saturating mass past {float(E2M5.max_finite())} overwhelms the fine step. "
        f"Crossover verdict: the fine mantissa compensates up to dynamic range 2^{cross_a - 1} "
        f"({2 ** (cross_a - 1)}x) and stops at 2^{cross_a} ({2 ** cross_a}x). And if tensor mass falls below "
        f"1.0 in e2m5's units at all, it loses immediately "
        f"regardless of range (ensemble [2^-6, 4]: e2m5 {low[0]:.4f} vs e4m3 {low[1]:.4f}) - the fine mantissa "
        "only exists on a 3-octave shelf, so the compensation fails at dynamic range ~8, far sooner than the "
        "naive window ratio suggests.", {})

json.dump({str(k): v[0] for k, v in R.items()}, open('~/workspace/anychip-probes/fp8-2000-run/trancheA2-verdicts.json', 'w'), indent=1)
print(f"tranche A2 verdicts computed: {sorted(R.keys())}")
for k in sorted(R):
    print(f"--- #{k}: {R[k][0][:300]}")
