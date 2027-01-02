# Build C1 — custom Vulkan FP8 shader harness (frees 26 ledger items)

**Zero-blocked build, Jan 1, 2027.** The Vulkan cluster's block was "no FP8
entry point in the built Vulkan libraries." The libraries' absence is not
the hardware's: this harness drives hand-written GLSL compute shaders
directly against the Vulkan driver, so the questions — which are *about the
Vulkan lane* — get answered on the Vulkan lane.

## Contents

- `fp8_common.glsl` — E4M3FN decode (256-entry LUT) and encode (RNE,
  clamp-before-cast, NaN → canonical NaN code, sign preserved) in GLSL.
  No FP8 extension assumed: codes travel packed 4-per-uint. If a driver
  later exposes `VK_KHR_shader_float8`, this harness is the reference lane
  the native lane is graded against (emulation rule).
- `fp8_convert.comp` — per-value conversion + roundtrip + abs-error output
  (the entry point #270/#354/#447 et al. had no way to drive).
- `fp8_gemm.comp` — FP32-accumulated FP8 GEMM from packed codes.
- `fp8_accum.comp` — the #270 leg: one dot product accumulated in FP32 vs
  in FP8 (re-encoded every step) under identical ordering — error-growth
  curves on this lane.
- `vk_host.c` — Vulkan C host: device enumeration with FP8-extension
  report (built-in premise re-check), all three pipelines, CPU-reference
  self-checks, exit-coded PASS/FAIL.
- `premise_check.sh` — the one-shot fresh look for an FP8 entry point in
  the built stack (run on the PC before first use; read-only).
- `build.sh` — glslangValidator + gcc -lvulkan.

## Verification status

**Built and run end-to-end on the VM's llvmpipe (Jan 1):** all three
shaders compile to SPIR-V; host passes — CONVERT 4096/4096 codes exact vs
the C reference encoder, NaN codes preserved; GEMM 32×32×32 max err
9.3e-08 vs CPU reference; ACCUM sweep runs and already shows the expected
physics (the fixed-scale FP8 accumulator absorbs small products and pins —
the same absorption wall the campaign measured for e5m2 accumulation,
ACCUM #265 family). PC run (RADV / 9070 XT + iGPU enumeration) is a short
job for the first agent-idle gap: `bash build.sh && ./vk_host 0`.

## Which items it frees

270, 354, 447, 546, 547, 655, 708, 956, 1018, 1108, 1345, 1374, 1487,
1621, 1661, 1700, 1701, 1709, 1754, 1755, 1767, 1791, 1792, 1793, 1860,
1916 — every one reclassified QUEUED with this harness as its run path.

## PC smoke result (Jan 1, 2027) — HOST PASS + a premise change

Ran on the campaign PC (RADV, device 0): CONVERT 4096/4096 exact, NaN
codes preserved; GEMM 32×32×32 max err 9.3e-08; accum sweep completed —
**HOST PASS**. And the premise re-check found what the campaign's census
did not have: **`VK_EXT_shader_float8` (revision 1) is present on the
PC's RADV stack**, with `shaderFloat8` / `shaderFloat8CooperativeMatrix`
in libvulkan_radeon.so. A native FP8 shader lane exists on the real
hardware now. The LUT lane above stands as the verified reference; a
native-lane grading leg (native vs this reference, faithfulness-first)
is new queued work the discovery creates.
