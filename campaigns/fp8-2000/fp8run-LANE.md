# FP8-2000 LANE family — session-8 results (fast lane, 80 cells)

Vehicles: jobs/lane_gpu1.py + lane_gpu1c.py + lane_gpu1d.py (acceptance/behaviour,
checkpointed lane_gpu1.json) and jobs/lane_gpu2.py (timing, lane_gpu2.json) on the
PC GPU. Lanes: torch `_scaled_mm` (hipBLASLt underneath), a Triton FP8 dot kernel,
and the manual dequant+BF16 fallback. Several constructions were discarded and
repaired before verdicts (rowwise scale mismatch, 3D-tensor shapes, B-operand
layout) — all disclosed in the job outputs; verdicts rest on repaired runs.

## Headlines

- **The API documents six scaling modes; two are reachable.** The `_scaled_mm`
  validation text lists TensorWise, RowWise, BlockWise 1x128, BlockWise 128x128,
  BlockWise 1x32 (e8m0 scales) and 1x16 (FP4). TensorWise works. RowWise works —
  BF16 output only — at 0.0371 error, but costs 27% speed vs tensorwise at 2048³
  (83.9 vs 115.3 TF, #1696/#1732). Every blockwise construction tried (contiguous
  and both column-major layouts) was rejected (#1698). Mixed modes reject
  (#1697); BF16 scales reject — scales must be FP32 (#1716); FP64 scales reject
  (#1712). No silent fallback anywhere: every unsupported configuration raises a
  clear RuntimeError (#1711/#1712).
- **Weights-only FP8 is slower than plain BF16** (#1738): both-operands FP8
  114.2 TF; weights-only with per-call dequant 43.1 TF; plain BF16 64.2 TF.
  Paying the dequant tax per call makes FP8 a net loss — FP8 weights only pay
  when the dequant is amortised or fused.
- **RowWise's speed cost, dispatch's small-size cost**: dispatch+launch is 70%
  of wall time at 64³, 62% at 256³, ~33% at 1024³ (#1710); bare launch latency
  is 14.3 µs (torch FP8), 22.9 µs (BF16), 64.4 µs (Triton through Python)
  (#1739). Small-GEMM FP8 is an overhead game, not a math game.
- **Error is lane-independent and K-flat** (#1786): torch and Triton produce
  identical error to 7 digits at every K (256→16384), and the error does not
  grow with K (0.0373→0.0375) — the error is storage quantisation, exactly as
  ERR #785 established; accumulation contributes nothing measurable.
- **Format speed parity**: e4m3 vs e5m2 in the torch lane: 116.0 vs 115.5 TF —
  no speed difference (#1715). Output dtype barely matters (F32 115.7, BF16
  123.9, FP8 118.7 TF, #1780). ROCBLAS_ATOMICS_MODE changes nothing (113.20 vs
  113.23 TF, #1761). Inference mode ≈ grad mode (#1763). Profiler distortion
  +2.9% (#1799). Interleaving BF16 GEMMs costs ~2% (#1806).
- **No FP8 convolution path exists in this stack** (probe 9999): FP8 conv2d
  raises "slow_conv2d_cuda not implemented for Float8_e4m3fn". Cells
  #1713/#1714/#1789/#1790 presuppose MIOpen FP8 convolutions and are flipped
  BLOCKED with this reason.
- **No bench binaries on this box** (#1694/#1695/#1810): the ROCm install is
  wheel-based; hipblaslt-bench/rocblas-bench are absent, so solution-count
  enumeration through vendor tooling is unavailable to jobs. The torch API
  exposes no solution index or forcing (#1800); ROCBLAS_LAYER logging does not
  reveal the hipBLASLt pick (#1801).

## Behaviour details

- Fused bias exists but is fussy (#1718): FP32 output + bias rejects; bias must
  be BF16/Half with BF16 output — then it works (err 0.0374). No fused
  activation argument exists (#1719). HIP graph capture works (#1721, err
  0.0372). torch.compile output is bitwise identical to eager (#1765,
  exact-match 1.0).
- NaN poisons exactly its row: 128 NaN outputs for a poisoned row of a 128×128
  output (#1725). Extreme scales (1e30) produce no Inf/NaN (#1726/#1783).
  Subnormals are preserved exactly (out 0.5 vs expected 0.5, #1727). FP8 output
  saturates at 448 — 4,093 of 4,096 outputs at max in the overflow construction,
  zero NaN/Inf (#1728). Conversion rounding is deterministic RNE, no stochastic
  mode (#1729/#1730, with CONV #1209). Zero scale → all-zero output, no NaN
  (#1787). Degenerate shapes M0/K0/N0/M1 all accepted gracefully (#1788,
  repaired construction).
- Alignment is a non-issue in the torch lane: offsets 0–16 all run (#1723/
  #1724), non-contiguous padded views accepted (#1777). Scale layout is NOT
  free: rowwise demands exact (M,1)/(1,N) shapes; flat vectors reject (#1776).
  Lane vs manual scale-first dequant GEMM agree to 4.1e-7 (#1782).
- Kernel picks are visible and stable: profiler shows full Cijk names (#1745),
  cold pick == warm pick (#1749), workspace-pointer offsets don't change the
  pick (#1760); no stream-K/persistent names in the sampled picks (#1772);
  the fastest pick takes the natural layout, no swizzle exposed (#1802).
- Heuristic gap (proxy): the default F32-out pick sits within 2.2–3.0% of the
  best output-dtype variant on all four panel shapes — no >20% gap found in
  the variant space torch exposes (#1747). rocBLAS has no FP8 entry point and
  no tuning hook reaches the torch lane (#1748).

## Timing details

- K-sweep at 2048×2048 (#1742): 32.8 TF (K=128) → 80.2 (512) → 114.6 (2048) →
  131.7 (8192) → 92.7 (32768): TFLOPS falls at very long K.
- L2 reuse is worth ~6% (hot B 63.4 vs fresh B 59.9 TF at 1024³, #1743). A
  second stream HELPS at 1024³ (effective 79.2 vs 61.1 TF — one GEMM
  underutilises the card, #1744).
- Triton tuning: warps saturate at 4 (30.6/59.8/61.6/60.5 TF for 1/2/4/8,
  #1751); stages are flat (#1752); the config space is peaky — 1 of 24 configs
  within 5% of best, 7 within 10% (#1753). JIT: 48 ms for a new config
  in-process (#1758); a fresh process with a warm cache dir took 333 ms
  wall including imports (#1759).
- Conversion is fast: FP32→FP8 cast at 964 GB/s effective (#1773) — but the
  FP8 TRANSPOSE/repack is pathological: 0.82 GB/s for a 0.25 GiB transpose
  (#1803), the W23 transpose disease in the cast lane.
- M=1 vector GEMM reaches 890 GB/s effective (#1778); 64 tiny GEMMs aggregate
  0.43 TF (launch-bound, #1779); a K=512 GEMM already achieves 528 GB/s ≈ 89%
  of the measured copy peak (592 GB/s), i.e. bandwidth-saturated at moderate K
  (#1805). The torch lane's 116–179 TF (bench-context dependent) vs the manual
  BF16 lane's 36.8 TF confirms the matrix-core FP8 path (#1807).

## FP8 convolution legs — RESOLVED (zero-blocked run, WHY session 2, Jan 1, 2027; jobs why2_conv.py / why2_conv_fix.py; PC why2_conv.json)

The session-8 block ("no FP8 convolution path exists") was half the story.
The MIOpen header on this stack declares FP8 data types ONLY in the FNUZ
flavour (miopenFloat8_fnuz = 7, miopenBFloat8_fnuz = 8; there is no plain
miopenFloat8 enumerator), and config.h carries FP8 defines
(MIOPEN_FP8_CLIPPING 1). torch still exposes no FP8 conv of any flavour:
F.conv2d on Float8_e4m3fn raises "slow_conv2d_cuda not implemented for
'Float8_e4m3fn'" (re-verified verbatim).

- **#1713 — MIOpen DOES have an FP8 convolution formulation — for FNUZ.**
  Descriptor probe (mioprobe2): FNUZ tensor/conv descriptors all accept
  (status 0), and miopenConvolutionForwardGetSolutionCount returns
  status 0 with **exactly 1 solution** (workspace 0) for a 2×32×28×28 →
  64×3×3 conv on gfx1201. The count API does not name the solution; the
  neighbouring evidence for MIOpen's conv formulation on this stack is
  the BF16 lane's profiled kernels: a Tensile implicit-GEMM kernel
  (Cijk_Ailk_Bljk_...) plus Im2d2Col_v2 — GEMM-formulated where it runs.
- **#1714 — no MIOpen e4m3 conv exists to compare against; the lowered
  route's error is the FP8 GEMM error.** im2col + _scaled_mm e4m3 conv
  vs FP64 reference: rel-L2 **0.0371** (2×32×28×28→64) and **0.0374**
  (8×128×56×56→128) — indistinguishable from a plain FP8 GEMM's storage
  error at the same reduction depths. BF16 MIOpen conv yardstick: 0.0029.
- **#1789 — scale-mode map.** MIOpen's FP8 conv has NO scale-mode
  surface in the classic descriptor API (the only FP8 conv knob is the
  beta MIOPEN_CONVOLUTION_ATTRIB_FP8_ROUNDING_MODE attribute; nothing
  per-tensor/per-channel). The lowered route supports per-tensor
  natively (_scaled_mm scales) and per-channel by folding the channel
  scales after the GEMM — measured at error parity with per-tensor
  (0.03715 vs 0.03707 small; 0.03747 vs 0.03741 large). The GEMM lanes
  remain the only place with a real scale-mode menu.
- **#1790 — lowering does NOT beat the native route on speed.** im2col
  full path (unfold + quantise + GEMM) vs native BF16 MIOpen conv:
  0.39 vs 0.68 TF (small shape), **4.96 vs 21.4 TF** (large shape) —
  the lowered route is 1.8×–4.3× slower and the gap grows with size;
  the lowering overhead, not the FP8 GEMM, is the cost. The MIOpen
  FNUZ-direct solution was censused (count 1) but not executed/timed —
  it is unreachable from torch and its timing is the named gap in this
  leg. Practical verdict: FP8 conv on this stack is accuracy-available
  via lowering, speed-negative; native BF16 conv is the faster route.
