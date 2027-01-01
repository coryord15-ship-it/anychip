# FP8-2000 LANE family — session-8 standard remainder (14 of 21 cells)

All verdicts here are assembled from measurements already in the campaign
record (fast-lane LANE batch, ERR, ENV, CONV) — the basis is cited per cell.
#1709 and #1767 flipped BLOCKED (Vulkan cluster, same missing piece as
#270/#354/#447). #1702/#1703/#1794 (compiler-flag/HIP-codegen studies),
#1706/#1707 (Windows legs — need a Windows boot), #1708 (llama.cpp ROCm
lane), #1741 (10-minute per-lane throttle run) and #1768 (serving-framework
ceiling) stay QUEUED with annotations.

## Per-cell verdicts

- #1691 lane census, speed ranking: of the five named lanes, two have FP8
  GEMM entry points on this box — torch `_scaled_mm` (hipBLASLt) at ~115 TF
  (2048³) and Triton at config-dependent speed (best configs within ~5% of
  the field's top, #1753; bare-launch 64 µs via Python vs 14 µs torch,
  #1739). rocBLAS has NO FP8 GEMM entry point (#652/#711 record); Vulkan
  has no lane here at all (BLOCKED cluster). Ranking where ranking exists:
  hipBLASLt ≥ Triton ≫ (rocBLAS, Vulkan: absent).
- #1692 lane output agreement: the lanes that exist produce the identical
  error field (torch ≡ Triton to 7 digits at every K, #1786; cross-lane
  ρ = 1.000000, ERR #785) because the error is storage quantisation.
  Max-abs differences between lanes are at the output-rounding level.
- #1693 kernel strategies: not equivalent in form — hipBLASLt picks from
  its Cijk solution space (picks captured in DETERM), Triton from its
  autotune config grid (warps/stages, #1751/#1752) — but equivalent in
  result (#1692). Neither exposes its strategy to the caller (#1800/#1801).
- #1699 hand-tuned Triton vs hipBLASLt: after full autotune the best
  Triton config lands within ~5% of the best on the shapes swept (#1753:
  1 of 24 configs within 5% of best — the space is peaky), but the median
  config is far off and the launch overhead is 4.5× torch's. A hand-tuned
  Triton kernel can match hipBLASLt on a chosen shape; it does not beat it
  across shapes on this stack.
- #1740 energy efficiency: at the format level FP8 delivers 213 TF vs
  BF16's 129 TF at the same ~340 W ceiling (ENV thermal runs) — ~1.65× the
  TFLOPS/W. A per-lane split was not separately metered; Triton's lower TF
  at the same power cap implies proportionally worse TF/W. Stated as a
  format-level measurement with a lane-level inference, not a lane meter
  reading.
- #1746 sanitizer/debug picks: no sanitizer or debug build of the lane
  libraries exists on this box → flipped BLOCKED (builds-not-present class).
- #1757 static vs shared linking: no statically-linked build exists on
  this box → flipped BLOCKED (same class).
- #1770 FP8 attention speed: there is no FP8 attention path on this stack
  (SDPA rejects FP8, ATTN #1375), so the GEMM-vs-softmax split is undefined
  — the manual path's cost is dominated by dequantisation + BF16 SDPA
  (ATTN #1361: 2.3–2.4× the BF16-cache step).
- #1771 split-K by lane: no lane exposes a split-K force switch to the
  caller (DETERM #1856/#1857: no workspace or matrix-path toggles in
  torch); hipBLASLt chooses split-K internally (DETERM #1816: long-K
  split-K picks are stable 30/30). The on/off comparison cannot be run
  from the callable surface.
- #1774 fused quantise-into-layernorm: no such fusion exists in the lane —
  the cast is a separate kernel everywhere measured (#1773; MIXED #1165:
  fused epilogue ≡ unfused, and it is an epilogue on the GEMM output, not
  a prologue fusion into the preceding norm).
- #1775 layout conversion overhead (torch → llama.cpp): the weight-layout
  repack is dominated by the FP8 transpose pathology (0.82 GB/s, #1803)
  whenever an operand changes orientation, vs 964 GB/s for a same-layout
  cast (#1773) — a 30 GB model repacks in ~10 h worst-case orientation-
  changing vs ~30 s same-layout. Orientation is the whole cost.
