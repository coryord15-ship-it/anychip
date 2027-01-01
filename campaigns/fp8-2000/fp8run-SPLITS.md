# Splits addendum — the full FP8 exponent/mantissa ladder on real weights

Cory's order, Dec 31, 2026 (~6:11 PM ET): "Yeah see we should test all those" —
grade every 8-bit exponent/mantissa split (e1m6, e2m5, e3m4, e4m3, e5m2, e6m1)
plus e2m3 read literally as a 6-bit format (1 sign + 2 exponent + 3 mantissa),
each under three conditions: (a) unscaled, (b) block-32-scaled, (c)
block-128-scaled. Block scales are exact (fp64) per-block amax / max_finite,
blocks are consecutive elements within each tensor. Errors are elementwise
relative RMS (the Batch A/B protocol), with the error sum-of-squares split into
in-window vs out-of-window contributions: out-of-window-low = values flushed to
zero (x != 0, dequantised 0); out-of-window-high = overflow (IEEE formats give
Inf, counted separately and excluded from the RMS). This file is an addendum
beside the 2,000 numbered ideas, not a ledger renumbering.

Conventions: standard biases (bias = 2^(E-1) - 1; e1m6 bias 0), IEEE-style
specials (top exponent row reserved for Inf/NaN) except e4m3fn, which is the
FN variant (no Inf, NaN only at the all-ones pattern). Both e4m3 flavours are
graded so the ladder sits on the same scale as the record and as W1.

**Coverage check (no double-grading).** W1 (the FMT B-tensor batch) already
covered condition (a) unscaled on both full checkpoints for e2m5, e3m4, e6m1 in
FN flavour, both e4m3 flavours, and e5m2 — those numbers are cited in
fp8run-FMT.md and are NOT re-graded here as new. The splits run adds what W1
did not cover: e1m6, the 6-bit e2m3, all block-scaled conditions, the IEEE
flavours of the narrow splits, and the in/out-of-window error split everywhere.

## S0 — anchor tensor (Batch A/B protocol reproduction)

Tensor: Qwen4 blk.10.ffn_gate_exps.weight dequantised from the UD-Q4_K_M GGUF,
first 4,199,936 values. The S0 harness first reproduced the record before any
ladder number was trusted: tensor statistics match the published record exactly
(mean -0.00002, std 0.0272, range [-0.511, 0.610]) and the three record grades
reproduce to all printed digits — **e4m3 0.0294, e5m2 0.0527, e3m4 0.1660**.
On this tensor (max 0.610) no format overflows in any condition (overflow count
0 in all 24 cells), so every grade below is a clean in-window/underflow story.

| format | unscaled | block-32 | block-128 | unscaled out-of-window share |
|---|---|---|---|---|
| e1m6 | 0.3320 | 0.0114 | 0.0146 | 42.6% (underflow) |
| e2m5 | 0.3320 | **0.0069** | **0.0082** | 42.6% (underflow) |
| e3m4 | 0.1660 | 0.0114 | 0.0126 | 23.2% (underflow) |
| e4m3 (IEEE) | 0.0294 | 0.0229 | 0.0252 | 1.5% |
| e4m3fn | 0.0294 | 0.0238 | 0.0255 | 1.5% |
| e5m2 | 0.0527 | 0.0469 | 0.0507 | ~0.0% |
| e6m1 | 0.1033 | 0.0933 | 0.1002 | 0.0% |
| e2m3 (6-bit) | 0.9447 | 0.0284 | 0.0344 | **90.2% (underflow)** |

Findings on the anchor:

- **Block scaling rescues the narrow-window formats, exactly as the addendum
  predicted — and the winner changes.** Unscaled, the ranking is the record's
  (e4m3 best). Under block-32 scales, **e2m5 is the best format on the ladder
  (0.0069)** — 3.3x better than e4m3's block-32 grade (0.0229) and 4.3x better
  than e4m3 unscaled. Once a per-block scale places the window, mantissa bits
  are what remain, and e2m5 carries five. e1m6 and e3m4 tie at 0.0114.
- **e4m3 barely improves under block scaling** (0.0294 -> 0.0229): its window
  already covers this data (out-of-window share only 1.5%), so its error was
  always mantissa-limited. Block scaling is a window fix; formats that do not
  have a window problem do not gain from it.
- **e1m6 and e2m5 are the same format on this tensor** — identical grades,
  identical flush counts (1,887,593). Mechanism: with IEEE specials, e1m6's
  only normal binade is sacrificed to Inf/NaN, leaving pure subnormals with
  step 2^-5; e2m5's populated region is also its subnormal row (smallest
  normal 1.0 at bias 1), step 2^-5. Both degenerate to the same uniform grid
  where the weights live.
- **The 6-bit e2m3 fails by window, not by steps**: unscaled 0.9447 with
  97.6% of values flushed to zero (its smallest subnormal is 0.125 against
  data at sigma 0.027; 90.2% of its error sum-of-squares is underflow). Block
  scaling rescues it to 0.0284 — comparable to e4m3 unscaled, at 6 bits.
- **e6m1 fails by steps in every condition** (0.1033 / 0.0933 / 1002): zero
  underflow, zero overflow — one mantissa bit is simply a 2x quantiser, and
  no window placement fixes that.
- e5m2's unscaled error is likewise ~100% in-window (2 mantissa bits); block
  scaling gains it little (0.0527 -> 0.0469).
- Block-128 is uniformly a little worse than block-32 (coarser window fit),
  by 10-30% depending on format.

## S1 — full checkpoints (Glimmer 29.78B values + Qwen4 56.36B values)

The GPU path was cross-checked in-job against the record-verified CPU
quantiser: unscaled exact; block paths agree except for 1-code-step flips on
values whose scaled inputs differ by 1 float32 ulp between the float64 and
float32 scale computations (diagnostic job s1_diag: max step difference 1, all
mismatches midpoint-adjacent — cannot move a 4-decimal aggregate grade).
Cross-checks against W1: e4m3fn unscaled reproduces W1 exactly (Glimmer
0.0338, Qwen4 0.0266), as does e5m2 (0.0526 / 0.0528). IEEE e4m3 equals FN on
both checkpoints (no weight enters the divergence region — the #9 result at
ladder scale). Raw aggregates: PC ~/fp8-2000-run-out/splits_full.json.

**Glimmer** (rel RMS; out-of-window-low share of error in parentheses):

| format | unscaled | block-32 | block-128 |
|---|---|---|---|
| e1m6 | 0.2660 (73.7%) | 0.0107 (2.4%) | 0.0135 (3.6%) |
| e2m5 | 0.2660 (73.7%) | **0.0068** (0.8%) | **0.0079** (1.4%) |
| e3m4 | 0.1779 (60.1%) | 0.0115 (~0%) | 0.0125 (~0%) |
| e4m3 (IEEE) | 0.0338 (5.5%) | 0.0233 (~0%) | 0.0252 (~0%) |
| e4m3fn | 0.0338 (5.5%) | 0.0238 (~0%) | 0.0256 (~0%) |
| e5m2 | 0.0526 (0.0%) | 0.0474 (0.0%) | 0.0509 (0.0%) |
| e6m1 | 0.1036 (0.0%) | 0.0971 (0.0%) | 0.1017 (0.0%) |
| e2m3 (6-bit) | 0.5917 (70.4%) | 0.0279 (3.1%) | 0.0328 (5.1%) |

**Qwen4** (same layout):

| format | unscaled | block-32 | block-128 |
|---|---|---|---|
| e1m6 | 0.0594 (28.6%) | 0.0115 (23.2%) | 0.0136 (16.6%) |
| e2m5 | 0.0594 (28.6%) | **0.0058** (0.02%) | **0.0074** (0.3%) |
| e3m4 | 0.0307 (17.7%) | 0.0113 (~0%) | 0.0126 (~0%) |
| e4m3 (IEEE) | 0.0266 (0.05%) | 0.0260 (~0%) | 0.0261 (~0%) |
| e4m3fn | 0.0266 (0.05%) | 0.0242 (~0%) | 0.0257 (~0%) |
| e5m2 | 0.0528 (0.0%) | 0.0465 (0.0%) | 0.0514 (0.0%) |
| e6m1 | 0.1035 (0.0%) | 0.1019 (0.0%) | 0.1029 (0.0%) |
| e2m3 (6-bit) | 0.1996 (54.3%) | 0.0280 (4.1%) | 0.0312 (3.4%) |

Findings on the full checkpoints:

- **The anchor result generalises: block-32 e2m5 is the best cell on both
  full checkpoints** (Glimmer 0.0068, Qwen4 0.0058), beating block-32 e4m3 by
  3.4x (Glimmer) and 4.5x (Qwen4). With a per-block scale placing the window,
  the 5-mantissa-bit split wins outright on 86B real weights. Unscaled, the
  ranking inverts (e4m3 best) — the split question has no scale-free answer;
  it is a question about whether the format travels with scales.
- **e1m6 = e2m5 unscaled, again, on both checkpoints** — identical rel RMS and
  identical flush counts (Glimmer: 26,139,175,573 values flushed by both).
  The subnormal-grid coincidence is not an anchor artifact. The formats part
  company only at the top: e1m6 overflows 154,153 Glimmer values to Inf
  (window tops at 1.97) vs e2m5's 18,479.
- **e1m6's block rescue is shallower than e2m5's, and Qwen4 shows why**: its
  block-32 out-of-window share stays at 23.2% on Qwen4 (vs e2m5's 0.02%).
  Under IEEE specials e1m6 has no normal binades at all — its whole table is
  one uniform 64-step ladder, so a block whose internal dynamic range exceeds
  ~64:1 still leaks underflow error after scaling. Qwen4's wide-range blocks
  expose it; Glimmer's narrower blocks mostly do not (2.4%). Exponent range
  inside the block is a real resource, separate from window placement.
- **The 6-bit e2m3 under block-32 (0.0279 / 0.0280) matches e4m3 unscaled
  (0.0338 / 0.0266)** — a 6-bit format with scales ties the standard 8-bit
  format without them, on both checkpoints. Unscaled it is the worst cell on
  Glimmer (0.5917, 96.4% of values flushed to zero).
- e3m4's unscaled grade is model-dependent in the extreme (Glimmer 0.1779 vs
  Qwen4 0.0307) — purely a window-placement effect (Qwen4's larger-scale
  weights sit closer to e3m4's window), consistent with W1's per-class data.
- e6m1 is ~0.10 in all six of its cells across both models: the ladder's one
  purely step-limited format.
- Overflow (out-of-window-high) is a non-event at checkpoint scale except for
  unscaled e1m6 (above) and unscaled e2m3 (19,125 / 12,170 values); every
  block-scaled cell has exactly zero overflows, by construction of the scale.

## Addendum verdict

The exponent/mantissa split ranking is **condition-dependent, not absolute**:
unscaled, e4m3's balanced window wins (the record's result); block-scaled —
the way FP8 is actually deployed — **e2m5 wins by 3-4x**, because the scale
absorbs the window problem and mantissa count becomes the whole game. The
narrow formats' failures decompose cleanly: e1m6/e2m3 fail by window
(underflow shares 29-74% unscaled), e5m2/e6m1 fail by steps (~0% underflow,
error flat across conditions), e3m4 fails by window on Glimmer and by steps
on Qwen4. Any future format work in this program (DZ4 evaluation included)
should grade splits under block scales, not unscaled — unscaled grades
measure window placement, which deployment does not ask the format to do.
