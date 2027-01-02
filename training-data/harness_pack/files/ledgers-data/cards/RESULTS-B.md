# AnyChip Vulkan Batch A — RESULTS (9070 XT real-tensor formats)

**Job:** `anychip-vulkan-batchA-9070` on the Windows Joe Link agent v2.0.
Run 1: `20261226-080403-anychip-vulkan-batcha-9070` (done, exit 0).
Run 2: `20261226-080510-anychip-vulkan-batcha-9070` (done, exit 0) — rerun
after the memory-placement fix described below; correctness results are
identical between the runs, bit for bit.
**Device (verified by enumerated name, never by index alone):** index 0 =
"AMD Radeon RX 9070 XT". Also enumerated: index 1 = "AMD Radeon(TM)
Graphics" (iGPU), index 2 = "AMD Radeon RX 5700 XT". Driver: AMD Windows
Vulkan loader 1.4.363. No model was loaded; Q-tip stayed down.

## Harness: what existed vs what was built

The repo's Vulkan lane (VULKAN-LANE.md) is a llama.cpp ggml-vulkan
inference lane — it had **no** packed-format shader harness. Built new,
in `~/workspace/anychip-probes/vulkan_batchA/`:

- `fmtquant.py` — quantizer copied line-for-line in semantics from the
  repo's `format_simulator.quantize_one`, plus a bit-pattern
  encoder/decoder per format. Validated locally: exact agreement with
  the repo simulator on all 8,506 sim values × 5 formats, exact encoder
  round-trips, and the sim report's headline numbers reproduced exactly
  (fp4_e1m2 rel RMS 0.172488, fp8_e3m4 0.014052, incumbents likewise).
  A numpy twin of the quantizer was validated exact on 88k+ values
  including boundary stress cases.
- `probe.comp` / `gemv.comp` — GLSL compute shaders (compiled with
  glslangValidator 15.1.0, shipped as SPIR-V): packed decode + dot
  product with partial sums, a decode-writeback mode, and a batched-dot
  (GEMV-shape) throughput kernel. Scalar unpack path — no cooperative
  matrix, no vectorized loads; that is the stated scope of the numbers.
- `vkhost.py` — dependency-free ctypes Vulkan host (the PC has no
  Vulkan SDK, no glslang, no compiler; loader + numpy only).
- `gguf.py` — GGUF directory parser + Q4_K/Q6_K dequantizers, each
  written twice (vectorized + scalar). Verified against real tensors
  from a public Qwen2.5-0.5B GGUF (both dequantizers agree exactly;
  weight-like stats), and again inside the batch (see below).
- The whole job was smoke-tested end to end on this VM against
  llvmpipe before it touched the PC.

## Implementation correctness — the shader is an exact realization

Across all three synthetic value sets, all five formats, the real
tensor grade, and both runs:

- **Decode check: 0 mismatches.** GPU-decoded values equal the host
  simulator's quantized values exactly, element for element, for both
  operands (≈ 4.2M comparisons in the real-tensor grade alone is
  elementwise host-side; GPU decode checks cover 8,506 × 2 per format
  per set).
- **Dot check: GPU dot == fp64 anchor over the quantized values**
  (relative error 0.0 in every graded case; the values are small dyadic
  rationals, so fp32 partial sums stayed exact). The packed shader
  implementation provably computes the same numbers the simulator
  graded. Everything below is therefore a property of the *formats*,
  not of the harness.

## Synthetic sets (the simulator's own values; dot error vs originals)

Dot-product relative error vs the fp64 anchor over the *original*
(unquantized) values, both operands quantized in the same format:

| set | fp4_e2m1 | fp4_e1m2 | fp8_e4m3 | fp8_e5m2 | fp8_e3m4 |
|---|---|---|---|---|---|
| house+unit (n=4006) | 12.54 | 0.163 | 0.527 | 0.414 | **0.0127** |
| weight_small σ=0.05 (n=4000) | 1.00 | 1.00 | 0.058 | 0.893 | 1.059 |
| wide ±300 (n=500) | 0.996 | kept 0/500 | 0.114 | 0.058 | kept 0/500 |

Readings: on unit-scale values fp8_e3m4's dot is nearly exact (0.0127),
matching its sim win. Bare fp4 at weight scale collapses — its smallest
nonzero step is 0.5, so σ=0.05 operands quantize to ~0 and the dot is
0. On the wide set, fp4_e1m2 and fp8_e3m4 overflow almost everything to
inf (499/500 and 483/500 in operand A) and are excluded per the
simulator's own convention — the sim's wide-range caveat, now measured
on GPU.

## Real tensors — paper test T1: THE TIEBREAK FLIPS

Real tensor used, as T1 requires: **Qwen4-35B-A3B UD-Q4_K_M**,
`Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`, tensor
**`blk.10.ffn_gate_exps.weight`** (Q4_K, dims [2048, 512, 256]).
4,199,936 values dequantized; scalar-vs-vectorized dequant cross-check
max diff **0.0**; stats mean −0.00002, std 0.0272, range [−0.511, 0.610]
— a real, small-scale MoE gate-weight distribution.

Elementwise format grade over all 4,199,936 real weights:

| format | rel RMS | SNR dB | exact frac | verdict on real weights |
|---|---|---|---|---|
| fp8_e4m3 | **0.0294** | 30.6 | 0.0003 | best fp8 |
| fp8_e5m2 | 0.0527 | 25.6 | 0.0007 | middle |
| fp8_e3m4 | 0.1660 | 15.6 | 0.0001 | **worst fp8 — sim winner flips** |
| fp4_e2m1 | 0.9990 | 0.01 | 0.0000 | collapses |
| fp4_e1m2 | 0.9990 | 0.01 | 0.0000 | collapses |

Why: the simulation's mixed-scale value set (unit gaussians + ±300
uniforms dominating the RMS anchor) rewarded e3m4's mantissa near 1.0.
Real weights live near 0.027, where e3m4 is coarse: its min normal is
0.25 and its subnormal step is 0.0156, so the bulk of the distribution
is rounded in ~0.016-sized steps. E4M3's subnormal step is ~0.002 —
8× finer exactly where the weights are. **On real weights, fp8_e4m3
beats fp8_e3m4 by 5.6× in rel RMS.** The fp4 result is starker: bare
fp4 (either split) quantizes a σ=0.027 tensor to almost all zeros —
rel RMS 0.999. FP4 is only viable with per-block scales (MXFP4/NVFP4),
exactly as the registry's own entry notes. The sim's fp4_e1m2 "win"
was an artifact of the value set, and T1's real-tensor requirement is
what caught it.

## Throughput — and a harness bug found and fixed on the record

Batched dot, 1024 rows × K=4096 × 8 reps = 33.55M MACs per run, scalar
unpack, Gelem/s (= GMAC/s):

| format | run 1 (system RAM) | run 2 (VRAM) |
|---|---|---|
| fp4_e2m1 | 64.0 | 57.8 |
| fp4_e1m2 | 62.2 | 58.1 |
| fp8_e4m3 | 38.9 | 51.2 |
| fp8_e5m2 | 34.1 | 52.7 |
| fp8_e3m4 | 39.5 | 51.2 |
| fp32 | 6.9 | **108.9** |

Run 1's buffers silently landed in system RAM: the harness picked the
first HOST_VISIBLE|HOST_COHERENT memory type, which on this box is the
GTT heap (a diagnostic job, `20261226-080451-anychip-vulkan-memdiag`,
enumerated all 16 types: heap 0 = 15.54 GiB host, heap 1 = 15.92 GiB
device-local; DEVICE_LOCAL|HOST_VISIBLE types exist — ReBAR is on).
The harness now prefers DEVICE_LOCAL host-visible memory; run 2 is the
VRAM-resident measurement. Run 1 is kept in the record
(`results-batchA-run1-gtt.json`) because the contrast is the lesson:
fp32 went 6.9 → 108.9 Gelem/s (15.7×) on placement alone, while fp4
barely moved — it was never bus-bound.

**Headline:** with VRAM-resident buffers, the plain fp32 path is the
fastest (108.9 Gelem/s) and the packed formats are *unpack-bound* —
fp4 ≈ 58, fp8 ≈ 51–53 Gelem/s. On this naive scalar shader, per-element
bit surgery + `ldexp` costs more than the bandwidth the packing saves.
That is a property of this unpack path, not of the formats: a
production kernel (packed/vectorized decode, or matrix-core paths
where they exist) is a different measurement, and is future work, not
a claim made here.

## The fp4_e1m2 wart (documented, not hidden)

With bias 0 and a reserved top field, the scalar quantizer's subnormal
path can round up to 2.0 — a value whose bit pattern the reserved
semantics would read as +inf. The packed decoder therefore treats
e1m2's top field numerically, which reproduces every value the scalar
quantizer emits; values it sends to inf are counted as overflow and
excluded, exactly as the simulator excludes them. Decode checks pass
0-mismatch under this convention.

## Files

- `results-batchA.json` — run 2 (VRAM) full parsed results
- `results-batchA-run1-gtt.json` — run 1 (system RAM) full results
- `batchA_job_output.txt` — run 2 full job output as served
- `batchA_job_output_run1.txt` — run 1 full job output
- `vulkan_batchA/` — harness sources, shaders, drivers, validators
