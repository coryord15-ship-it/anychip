# FP8-2000 EMUL family — session-8 results (fast lane, 21 cells)

Vehicle: jobs/emul_vm1.py (VM numpy simulations against the fp8bulk/fp8ref exact
model). Emulation routes: INT8 per-row symmetric quantisation with FP32
accumulation; BF16-pair split; an FTZ cast variant. Two recorded job notes were
wrong against their own measurements (#1884, #1923) and are corrected here.

## Headlines

- **The CPU emulation IS the reference** (#1888/#1896/#1930): the bulk numpy
  lane agrees with the Fraction-exact reference on 35,717 swept values with
  ZERO mismatches, on all 125 tie cases (RNE matches exactly), and on every
  boundary value. CPU FP8 emulation is a trustworthy checker lane.
- **It is not a fast fallback** (#1889): emulated GEMM (cast + numpy matmul of
  dequantised values) takes 0.04 s at 256², 1.44 s at 1024², 10.6 s at 2048² on
  this VM — useful to ~1024² inside a 5-second budget, a checker beyond that.
- **INT8 emulation beats per-tensor FP8 on error — by granularity, not magic**
  (#1871): 0.0105 vs 0.0376 rel-L2, because per-row INT8 carries 256 scales
  against FP8's one. On sharp attention scores the same granularity preserves
  ranking better (0.985 vs 0.916 top-8 agreement, #1899). But chained over 12
  layers the INT8 route compounds far worse (1.404 vs native 0.125, #1922),
  and its outlier response is erratic where native FP8 is flat (#1913: native
  0.0376 at every outlier magnitude 1–1000; INT8 swings 0.0105–0.0413).
- **The BF16-pair trick buys nothing for FP8 values** (#1873): pair 0.037588
  vs single BF16 0.037809 vs native 0.037587. An e4m3 value has ≤4 mantissa
  bits and is exactly representable in one BF16 — there is no residual for the
  second value to carry. The pair trick pays for wider source formats, not FP8.
- **Emulation erases NaN; native propagates it** (#1884, corrected): the bulk
  emulation's clamp wrapper converts a NaN input to a finite max-magnitude
  output (0 NaN positions out) — a silent data corruption the native lane does
  not commit (LANE #1725: NaN propagates, confined to its row). Anyone using
  the emulation as a checker must special-case NaN or it will certify poisoned
  tensors as clean.
- **FP8 step-wise accumulation is the emulation's cliff** (#1886): FP32
  accumulation of FP8 products is exact (0.0 at float64 comparison); step-wise
  FP8 accumulation errs 0.349 at length 64, 0.792 at 512, 0.975 at 4096 — the
  running sum walks off the grid. (Same mechanism as MOE #1402.)
- **Shared scales do NOT hurt FP8 at ×100 channel spread** (#1923, corrected):
  worst-channel error 0.0267 shared vs 0.0265 per-channel. FP8's logarithmic
  grid makes per-channel relative error scale-invariant; a shared scale only
  bites when channels fall off the grid's ends (~2^18 spread), not at ×100.
  The job's pre-written note claiming the opposite was wrong.
- **Stale scales hurt emulation exactly as they hurt native** (#1898): 0.2236
  vs 0.0264 fresh (8.5×). FP8-stored scales hurt nothing (#1935): e4m3, e5m2
  and power-of-two (e8m0-style) scales all land at 0.02652, identical to FP32
  scales — a scale's own quantisation error shifts all codes coherently.
- **Per-row mixed formats lose again** (#1938): wide rows in e5m2 err 0.0530
  vs 0.0265 under uniform e4m3 — the same verdict as MOE #1429. Range is not
  what wide rows lack.

## Remaining cells

- #1883 denormals: the native model preserves subnormals to 2^-9 (8 of 21
  directed inputs stay nonzero; the rest round to zero legitimately); an FTZ
  emulation flushes 3 more, everything below 2^-6.
- #1885 saturation: native saturates at exactly 448 from input 448 up; the
  INT8 route also saturates, but at the row amax rather than a fixed format
  max — the divergence is where the ceiling sits, not whether it exists.
- #1897 scale extremes in emulation: scale 1e30 crushes values to zero codes;
  scale inf yields NaN; the native API boundary is more forgiving (LANE
  #1783 ran scale 1e30 cleanly; #1787 zero scale → zeros).
- #1914 calibration: native FP8 error spread across calibration sets is tiny
  (std 3.3e-5); the per-row INT8 route has no calibration choice to spread
  over (spread 0 by construction).
- #1925 backward ≈ forward in emulation: amplification 0.997 — no extra
  backward penalty.
- #1929 double rounding BF16→FP32→FP8 vs direct: 0 differences in 34,833 —
  BF16 is exactly representable in FP32, so the intermediate step is exact and
  this double-rounding path cannot occur.
