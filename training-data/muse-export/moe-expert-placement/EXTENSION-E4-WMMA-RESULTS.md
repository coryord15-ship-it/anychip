# Extension E4 — Bob's #30: Raw WMMA Instruction Peaks on gfx1201

**Date:** Nov 29, 2026, ~4:19–4:45 AM EST (overnight chain, re-dispatch — the first attempt ended during recon; its recon scripts were reused)
**Question (Bob's #30):** RDNA4 has 4-bit integer WMMA units (`V_WMMA_I32_16X16X32_IU4`, twice the K-depth per instruction of the int8 unit) and FP8 units that llama.cpp's quantized prompt path doesn't use. Microbench only: sustained TOPS for the int4 vs int8 vs FP8 WMMA builtins on the 9070 XT. **Kill criterion: if int4 isn't ~2× int8, the idea dies cheaply.**

## Verdict

**int4 = 812.58 TOPS, int8 = 380.46 TOPS → 2.14×. The kill criterion is MET — the idea survives the cheap test.** The int4 advantage is exactly the doubled K-depth per instruction (16×16×32 vs 16×16×16) at an essentially identical issue rate (per-instruction rates within ~7%, inside run variance). FP8 runs in the int8 rate class (374.87). These are register-resident instruction-rate ceilings — no memory path, no dequant, no activation quantization — so they are upper bounds, not a kernel forecast. Bob's own risk note stands: a real int4 prompt path also needs 4-bit activations (quality risk); FP8 at ~375 TOPS with an f32 accumulate is the lower-risk sibling. At the ~67–70% of raw peak that torch's library kernels achieve on this card (see context table), an int4-class kernel would ceiling around ~550 TOPS vs int8's measured library 254 TOPS — the headroom is real if anyone ever builds it.

## Results

HIP-event timing, 5 reps per variant, best taken; 512 blocks × 256 threads (4,096 wave32s), 60,000 inner iterations × 8 rotating accumulators per wave; ops counted as 2·M·N·K per WMMA. Readback checksum 11,397,324,800 (nonzero — the kernels genuinely executed; see the v1 note under Method).

| Variant | Builtin (wave32, gfx12) | Ops/WMMA | Best | Rep range |
|---|---|---|---|---|
| **int4 (iu4), K=32** | `__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12` | 16,384 | **812.58 TOPS** | 740.66–812.58 |
| int8 (iu8), K=16 | `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12` | 8,192 | **380.46 TOPS** | 342.88–380.46 |
| FP8 (fp8/fp8), K=16 | `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` | 8,192 | **374.87 TFLOPS** | 347.61–374.87 |
| FP16 control, K=16 | `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` | 8,192 | **195.10 TFLOPS** | 174.38–195.10 |

Ratios: int4/int8 **2.14×** · int8/FP16 1.95× · FP8/FP16 1.92× · FP8/int8 0.99×. Rep-to-rep spread ~±8% (consumer-card clock/thermal behavior; the gate below held throughout).

## Context: raw peak vs library vs Bob's cited microbench

| Path | FP16 | FP8 | int8 | int4 |
|---|---|---|---|---|
| **This bench (raw instruction rate, HIP builtins)** | 195.10 | 374.87 | 380.46 | **812.58** |
| Torch library, this box (FP8-INT8-AOTRITON-RESULTS.md) | 137.69 | 251.45 | 254.04 | — |
| Vulkan microbench cited by Bob (#24793 discussion) | 123 | 207 | 191 | — |

Library kernels land at ~67–70% of the raw instruction ceiling for both FP16 and FP8 on this card — a consistent efficiency story across three independent harnesses.

## Toolchain (found by the first attempt's recon, verified this run)

- **A HIP compiler exists on the box** — inside the ROCm SDK bundled with the torch venv: `D:\YourProject\gpu-driver-research\windows\venv-rocm10\Lib\site-packages\_rocm_sdk_core\` (`bin\hipcc.exe`, `lib\llvm\bin\clang++.exe`).
- hipcc: HIP 7.18.26466-51e17dbf7b; clang: AMD clang 24.0.0git (ROCm/llvm-project 424729dba65359a5e521ab2e729af131c8a5b0d4), target x86_64-pc-windows-msvc.
- Device as reported by the bench: AMD Radeon RX 9070 XT (gfx1201), 32 MPs (the WGP count; 64 CUs), warp 32, clockRate 2570 MHz at idle query. TOPS are computed from event wall time, so the idle-clock reading doesn't enter the math.
- Nothing was installed. All sources/binaries live in `D:\YourProject\moe-arm2\wmma_peak\` (`wmma_bench2.hip`/`.exe` are the bench of record; `probe_*.hip`, `p4_*`, `p5_*`, `p6_*` are the signature probes).

## Builtin signature discovery (the hard part — no .def file ships in the SDK)

The SDK ships **no `BuiltinsAMDGPU.def`**, and Bob's expected plain spellings (`__builtin_amdgcn_wmma_i32_16x16x32_iu4`, `..._iu8`, `__builtin_amdgcn_wmma_f32_16x16x32_fp8_fp8`) **do not exist** in this clang — the first attempt's probes all failed with "use of undeclared identifier." What settled it:

1. **Binary strings scan** of the SDK's clang/LLVM binaries: 1,052 unique `wmma` tokens, including the ISA mnemonics (`v_wmma_i32_16x16x32_iu4` exists; there is **no** `v_wmma_i32_16x16x32_iu8` — dense int8 WMMA on this target comes in K=16 and K=64 shapes, not K=32) and the gfx12 builtin spellings, which carry `_w32_gfx12` / `_w64_gfx12` suffixes.
2. **Iterative compile probes** (compiler as oracle): the integer builtins take **6 arguments** in the order **(bool, A, bool, B, C, bool)** — deduced from successive type errors (param 1 bool, param 2 the A vector, param 3 bool; the bool pair reads as per-operand sign flags, trailing bool as clamp — semantics don't affect issue rate; the bench passes `false` = unsigned/no-clamp). FP8 K=16 takes the plain 3-argument form (A, B, C).
3. **FP8 K=64 is not available on gfx1201**: `__builtin_amdgcn_wmma_f32_16x16x64_fp8_fp8` errors with "needs target feature wmma-n16-insts, wavefrontsize32" — a different target's instruction. FP8 was therefore benched at K=16, the same shape class as int8, which is the like-for-like comparison anyway.
4. The FP16 control only compiles in its `_w32_gfx12` form; the unsuffixed name is absent.

## Method

- One HIP source, four kernels. Each kernel keeps A/B fragments register-resident (derived from `threadIdx.x`), runs 8 independent accumulator chains (rotating accumulators, so no serial dependency chain throttles issue), and unconditionally stores its accumulator sum to global memory at the end. Timing by HIP events around a single launch after a warmup launch; per-variant sync + error checks.
- **v1 failure, kept on the record:** the first bench build guarded its sink store with `if (threadIdx.x == 9999)`; LLVM proved that dead (workitem-id range < 1024) and eliminated the loops, yielding absurd ~10⁶–10⁷ TOPS at ~0.001 ms. v2's unconditional store fixed it; the host readback checksum (11,397,324,800) is printed by the bench as execution proof.
- **Clean-machine gate:** before the run — no llama-server/llama-bench processes (checked in-job), VRAM 15.77 / 15.92 GiB free, LM Studio running with all models not-loaded, Joe Link queue empty.

## Housekeeping

- PC left clean: bench process exited, Joe Link queue empty, no current job, LM Studio running empty (all models not-loaded), RAM 21.5 GB available at the final check.
- Job IDs: `20261129-042553-ext-e4-probe` (recon replay), `-042803-ext-e4-probe2` (strings scan), `-043004-ext-e4-probe3` (filtered scan), `-043203-ext-e4-probe4`, `-043513-ext-e4-probe5`, `-043740-ext-e4-probe6` (signature probes), `-044018-ext-e4-bench` (v1, dead-sink), `-044243-ext-e4-bench2` (v2, results of record). Several show the known Joe Link v1.0 "failed" label (meta-save WinError 5); outputs are complete with DONE markers.
