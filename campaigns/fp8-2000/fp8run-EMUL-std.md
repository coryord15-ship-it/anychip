# FP8-2000 EMUL family — session-8 standard remainder (8 of 26 cells)

Measured here: #1887, #1915 (VM). Assembled from the record: #1901, #1926,
#1928, #1933, #1934, #1936, #1937 (basis cited). #1916 flipped BLOCKED
(Vulkan cluster). The GPU timing legs (jobs/emul_gpu1.py: #1872, #1874,
#1880, #1881, #1893, #1912, #1919, #1920 + the iGPU probe for #1875/#1876/
#1939) were submitted but the Linux agent was monopolised by the MODEL
census2 job; whether the job queued server-side is unknown — session 9
must check for ~/fp8-2000-run-out/emul_gpu1.json and rerun if absent.
Those 11 cells stay QUEUED with annotations, as do #1906, #1908, #1927
(partly census-dependent) and #1931 (display-sharing cannot be measured
on a headless agent).

## Per-cell verdicts

- #1887 BF16 accumulation in emulation: nearly free — FP32-accumulated
  emulated GEMM 0.03733 vs BF16-accumulated 0.03749 (512³, chunked). The
  storage error dominates; accumulation precision is not where emulated
  FP8 loses. (Speed side not measured; the error side is the binding one
  for emulation choice.)
- #1915 dynamic vs static scaling in emulation: dynamic refit 0.0264 vs
  one-batch-stale static 0.0269 under a 30% distribution drift — dynamic
  buys ~2%. It does not pay a per-call refit except under much larger
  drift (cf. CALIB #1081's lag curve).
- #1901 weights-only vs activations-only emulation: weights-only is
  cheaper and safer — the weight cast amortises (CONV #1272: reuse ≥2)
  and weight distributions are static (CALIB #1045: checkpoint-old scales
  cost nothing); activations-only pays a full cast per call against
  drifting distributions.
- #1926 emulated FP8 gradient noise in training: assembled from TRAIN
  #1493 — gradient-store e4m3 (the emulation path) ties BF16 final loss
  in the miniature (0.3004 vs 0.3041); steps-to-target is unchanged at
  this scale.
- #1928 adversarial inputs vs emulation: assembled from EMUL fast #1888
  (emulation ≡ native values bitwise on 35,717 swept values) + INPUT
  #879 (no in-range adversary beats Gaussian for the format itself) —
  emulation inherits the format's adversarial profile exactly; there is
  no emulation-specific failure surface in range. Out-of-range, the
  emulation's clamp wrapper DIFFERS from native (it erases NaN, #1884) —
  that is the one adversarially-relevant divergence, and it favours
  hiding failures, not creating them.
- #1933 compile/load cold cost: assembled from LANE #1758/#1759 — a new
  Triton config JITs in ~48 ms in-process; a fresh process with a warm
  cache reaches first GEMM in ~333 ms including imports. Emulation lanes
  built on Triton pay this per new shape/config; library lanes pay
  ~225 ms of first-call benchmarking (ENV cold record).
- #1934 INT8 weights + FP8 activations combined: no combined kernel
  exists — torch rejects mixed operands (MIXED #1093); the realisable
  path dequantises one side, at which point it is a single-format GEMM
  with an extra cast. Verdict by construction.
- #1936/#1937 fused vs separate conversion: traffic model on measured
  rates — separate conversion reads+writes each operand (cast 964 GB/s,
  LANE #1773); fused conversion reads once. Fused wins for single-use
  operands; separate wins from the second reuse (CONV #1272 breakeven at
  reuse 2). For weights (reused every token) separate pre-conversion is
  correct; for activations (single use) fusion is correct.
