# Panel Briefs — RX 5700 XT (gfx1010) work, Dec 9, 2026

Context for all four cases: We are making an AMD RX 5700 XT (RDNA1, gfx1010) do AI and
graphics work AMD no longer supports. Windows 11, ROCm 10.1 nightly builds (the first
real-hardware runs these nightlies have had on this card). Everything below was measured
on the actual card; every claim has a full test record behind it. For each case: here is
what we did and what we measured. What would YOU have done — and what would you try next?

---

## Case 1 — FSR 1-class upscaling on RDNA1 (the "<game-engine> Scaler")

The hardware problem: official FSR 4 needs FP8 WMMA (RDNA4-only). AMD's INT8 backport
needs the DP4A dot-product instruction, which starts at RDNA2. RDNA1 has neither, so we
emulate the INT8 path in software on our own kernels.

The ship gate, stated before any run: beat plain bilinear upscaling on BOTH PSNR and
SSIM at BOTH test scales (540p→1080p and 720p→1440p).

- v1 (straightforward port): lost to bilinear on every metric at both scales.
  540p: PSNR 23.43 vs 25.29, SSIM 0.9044 vs 0.9166.
- v2 (faithful FSR1 EASU+RCAS remap): 720p won both (PSNR 29.33 vs 28.41, SSIM 0.9903
  vs 0.9287). 540p won SSIM big (0.9725 vs 0.9166) but lost PSNR 24.51 vs 25.29.
  An EASU-only ablation scored the same as the full pipeline, clearing the RCAS
  sharpening stage — the gap lives in EASU.
- v3 (AMD's exact published EASU constants from ffx_fsr1.h instead of our
  approximations): 540p PSNR gap shrank 0.78 → 0.14 dB (25.15 vs 25.29), but SSIM fell
  back to 0.9441. 720p still won both.
- v4 (per-scale selection over RCAS sharpness candidates 0.125/0.25/0.5 + EASU-only):
  720p cleared with every candidate. 540p: best candidate reached PSNR 25.27 vs
  bilinear 25.31 — 0.033 dB short — while winning SSIM (0.9360 vs 0.9160). Every
  candidate at 540p wins SSIM and loses PSNR narrowly.

Question: what would you try next to close a 0.03–0.14 dB PSNR gap at 540p without
giving back the SSIM win? Or is "beat bilinear on both metrics" the wrong ship bar for
an upscaler, and if so, what bar would you set?

---

## Case 2 — INT8 GEMM on a card the stack forgot

torch._int_mm fails on gfx1010 in the ROCm nightlies (a missing lazy Tensile library
file for the arch). We went under torch and called rocBLAS gemm_ex directly
(INT8 inputs, INT32 accumulate), with per-channel weight scales and per-token
activation quantization, dequantizing to FP16. Result: bit-exact against the reference
at every tested shape, 5.18–5.33 TOPS vs the card's FP16 ceiling of 4.1–4.3 TFLOPS.

Follow-ups that found nothing: a full FP16 tuning sweep raced all 14 candidate Tensile
solutions per shape — AMD's default pick was already the winner within ±1% at every
shape (the ceiling is in the kernels, not the selection). An INT8 speed pass then tried
every exposed algorithm/flag/solution-index lever in the library: nothing beat the
default; best measured 5.33 TOPS.

Question: is there a route to more INT8 throughput on RDNA1 under Windows ROCm that we
haven't tried — or is 5.3 TOPS simply what these kernels have in them?

---

## Case 3 — Speculative decoding without llama.cpp's draft path

llama.cpp's own speculative decoding crashes on this setup (Case 4), so we built our
own: two llama-server instances (a 4B draft on the 5700 XT, a 27B target on a 9070 XT),
with acceptance measured at the token level using the target server's
completion_probabilities — token IDs, not text matching — and the extraction route
pinned after a probe round so it can't silently change mid-run.

It works: measured acceptance 47.5% on a code prompt (K=4), 28.2% aggregate across
configurations. But it is ~6.6× SLOWER than just running the target alone (loop mean
~5.2 tok/s vs 35.5 tok/s in-run baseline). Root cause: the servers are stateless over
HTTP — every draft/verify round re-evaluates the full context on both servers
(~13–20 s of verify per 128 tokens).

Question: how would you architect speculative decoding between two llama.cpp-class
servers without paying full-context re-evaluation every round?

---

## Case 4 — The llama.cpp MTP crash (filed as ggml-org/llama.cpp issue #34232)

Setup: Qwen3.8-27B target + its official MTP sidecar draft (verified: 18 tensors, full
draft tensor set, vocab 248,320 matching the target). llama-speculative crashes with
exit code 3221225477 (0xC0000005) inside llama_init_from_model, via common_fit_params,
before generation starts.

Reproduces identically on: the lemonade b1392 prebuilt AND our own from-source build at
upstream commit 5e01c72. Ruled out by testing: the draft file (independently verified),
the prebuilt binary (our build crashes the same), the memory-fit pass (--fit off +
explicit -ngl 99 / -c 4096 / --device-draft — same crash), the second GPU, and the
target model (loads and generates standalone at ~38 tok/s).

Question: anything in that ruled-out list you would question — and what is the next
diagnostic step you would take?
