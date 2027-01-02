# FP8 / int8 / AOTriton microbenches — Bob's #16, #17, #14

Run overnight Nov 29, 2026 via Joe Link (jobs `20261129-031512-fp8-int8-aotriton` and follow-up `20261129-031746-fp8-verify`). One script owns all three items end to end; a small second job pinned down correctness semantics.

**Environment:** torch 2.16.0a0+rocm10.3.0a20261123 (HIP 7.18.26466), AMD Radeon RX 9070 XT, gcnArchName gfx1201, 17.1 GB VRAM. Venv: `D:\YourProject\gpu-driver-research\windows\venv-rocm10`. Clean-machine gate passed before and after both jobs (RAM free 22.2 GB, shared GPU 137 MB, dedicated 589 MB, no llama processes, LM Studio running empty). Timing: `torch.cuda.Event` pairs, median of 30 reps after 5 warmup, per-rep timing. GEMMs are square M=N=K.

## Item #16 — FP8 matrix math

FP16 baseline, measured tonight under the identical protocol (the Nov 28 cache-sweep reference was 138.30 TFLOPS @ N=6144; tonight replicates it within 0.5%):

| N | FP16 TFLOPS | FP8 e4m3fn TFLOPS | FP8 e5m2 TFLOPS |
|---|---|---|---|
| 2048 | 98.50 | 180.46 | 181.03 |
| 4096 | 128.87 | 242.48 | 249.66 |
| 6144 | **137.69** | **246.09** | **251.45** |
| 8192 | 98.83 | 198.45 | 198.05 |

- FP8 numbers are `torch._scaled_mm` (present in this build), scalar scales = 1.0, out_dtype float16. **FP8 peak 251.45 TFLOPS (e5m2 @ 6144) = 1.83× tonight's FP16 peak; e4m3fn peaks at 246.09 = 1.79×.** At N=4096 the ratio is 1.88–1.94×. This beats the Vulkan microbenchmark Bob cited (207 FP8 vs 123 FP16, 1.7×) on both absolute and ratio.
- Plain `torch.mm` on FP8 does not run, exactly as Bob said:
  - `NotImplementedError: "addmm_cuda" not implemented for 'Float8_e4m3fn'`
  - `NotImplementedError: "addmm_cuda" not implemented for 'Float8_e5m2'`
- Correctness: `_scaled_mm` output vs the fp32 dequantized reference under the documented semantics (A @ B^T) gives relative error **0.00021** for both dtypes at N=2048 — pure FP8 rounding noise, no layout funny business. (The main job's first accuracy line used an untransposed reference and read ~1.414; the verify job re-ran it both ways — 0.00021 vs A@B^T, 1.414 vs A@B — so the kernel honors the documented semantics and the first line was a reference bug in the test, not the kernel.)
- The N=8192 dip seen in FP16 on Nov 28 (93.22 then, 98.83 now) appears in FP8 too (~198 vs ~250 peak) — it is a shape effect, not a precision effect.

**Verdict #16: Usable for Prospector, now.** `_scaled_mm` with e4m3fn/e5m2 runs at ~1.8× FP16 on this exact stack with verified numerics. This is the FP8 vehicle for the codebook-scoring GEMMs; no fnuz variants needed (and per Bob/AMD, fnuz is the wrong type here anyway).

## Item #17 — int8 matrix math

`torch._int_mm` is present and runs at every shape (int8 inputs, int32 out):

| N | int8 TOPS | vs FP16 same night |
|---|---|---|
| 2048 | 174.24 | 1.77× |
| 4096 | 228.42 | 1.77× |
| 6144 | **254.04** | 1.84× |
| 8192 | 195.10 | 1.97× |

- Exactness: at N=1024 the result is **bit-exact** against a CPU int32 reference (equal: True, max_abs_diff: 0) — true integer sums, no approximation.
- Plain `torch.mm` on int8 does not run: `NotImplementedError: "addmm_cuda" not implemented for 'Char'`. (GPU int32 `torch.mm` is likewise unimplemented — `"addmm_cuda" not implemented for 'Int'` — which is why the exactness reference ran on CPU.)

**Verdict #17: Usable for Prospector, now.** `_int_mm` matches FP8's speed (~254 TOPS peak) and gives exact integer scores — for nearest-codebook search, where the score is a sum that must not drift, int8 is arguably the cleaner of the two fast paths.

## Item #14 — AOTriton / PyTorch attention

- **AOTriton is present and ships the gfx1201 FlyDSL kernels.** `torch/lib/aotriton.images/amd-gfx120x/flash/` contains 9 kernel archives including the flyc family Bob flagged from the 0.14.2b notes: `flyc_attn_fwd.zip`, `flyc_bwd_dkdv.zip`, `flyc_bwd_dq.zip`, alongside the standard `attn_fwd.zip` / `bwd_*` set. `__signature__` records AOTRITON_GIT_SHA1 `ebcd732348ed216d98e71a18c0ae341c7742a935` (the build carries no plain version string). `import aotriton` fails (`ModuleNotFoundError`) — expected; in torch builds AOTriton ships as precompiled images, not a Python package.
- All three SDPA backend flags read enabled: flash, mem_efficient, math.
- SDPA bench (B=1, H=16, head_dim 128, fp16, causal), ms/iter, median:

| seq | FLASH_ATTENTION | EFFICIENT_ATTENTION | MATH |
|---|---|---|---|
| 512 | 0.041 | **0.036** | 0.492 |
| 4096 | **0.696** | 0.715 | 28.987 |
| 16384 | **11.017** | 11.780 | OOM |

- MATH at seq 16384: `OutOfMemoryError: CUDA out of memory. Tried to allocate 16.00 GiB. GPU 0 has a total capacity of 15.92 GiB` — the materialized attention matrix simply does not fit a 16 GB card; expected, not a bug.
- No `hipErrorInvalidValue` anywhere — the broken-Windows-AOTriton-images failure mode from TheRock #7315 does **not** bite this build. FLASH_ATTENTION runs cleanly at every length and is the fastest backend at 4096 and 16384 (~7% ahead of EFFICIENT at 16K, ~42× MATH at 4096). At seq 512 EFFICIENT edges FLASH by 0.005 ms — small-size overhead, not a trend.

**Verdict #14: Usable for Prospector, now.** AOTriton with the flyc gfx1201 kernels is in the build and the flash SDPA path works on Windows — any attention-heavy torch work (training-side experiments, diffusion) should pin `SDPBackend.FLASH_ATTENTION` and never let MATH near long sequences on this card.

## State left behind

Both jobs gated clean on exit: GPU back at idle baseline (dedicated 589 MB / shared 137 MB), RAM free ~22.1 GB, no llama processes, LM Studio untouched and empty, nothing installed. The verify job's Joe Link state shows "failed" — that is the known v1.0 meta-save WinError 5 quirk; its payload exited 0 with complete output, which is what is reported here.
