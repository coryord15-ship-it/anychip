# LANE — session-9 legs

## Codegen study (jobs/lane_codegen3.py; v1/v2 discarded — see log)

Method: hip_fp8.h conversion kernels (f32→e4m3, f32→e5m2, e4m3→f32
expand, scaled chain f32×scale→e4m3) compiled device-only at
-O0/-O2/-O3/-O3 -ffast-math for gfx1201 and -O3 for gfx1100/gfx1030/
gfx942; instruction census from the emitted assembly; timed runs of
the same kernels over 2^28 elements on the 9070 XT.

- **#1702 — optimisation level decides whether the hardware convert
  exists at all.** At -O2 and -O3 (identical output) each conversion
  kernel is 33 instructions containing exactly one packed hardware
  convert: `v_cvt_pk_fp8_f32` (e4m3), `v_cvt_pk_bf8_f32` (e5m2),
  `v_cvt_f32_fp8` (expand, 24 insns). At -O0 the bodies balloon to
  310–345 instructions with ZERO convert instructions (the conversion
  sits in un-inlined library calls) and the timed cost is 25–30×:
  14.0–20.8 GB/s at -O0 vs 434–448 GB/s at -O3. -O level does not
  change WHICH convert is picked at -O2+; it changes whether you get
  it inlined at all. O0 and O3 outputs are bit-identical on the sample
  (checksum 66420 both).
- **#1703 — fast-math does not touch FP8 conversion selection.** -O3
  -ffast-math emits the same single hardware convert per kernel
  (30 insns vs 33 — the three saved instructions are elsewhere in the
  prologue). No substitution, no approximation of the convert itself.
- **#1794 — the cross-arch split is total.** gfx1100 (RDNA 3): the same
  source compiles to 114 instructions with ZERO convert instructions
  of any kind — FP8 conversion there is a pure software bit-manipulation
  sequence. gfx1030 (RDNA 2): 99 instructions, likewise zero converts.
  gfx942 (CDNA 3): the source does not compile at all against
  ROCm 7.2.4's hip_fp8.h — `__hip_fp8_e5m2` has no float conversion
  constructor and `__hip_fp8_e4m3` has no default constructor on that
  target (its native FP8 is the FNUZ flavour; the OCP types are not
  constructible through this header path). One source, three fates:
  one native instruction (RDNA 4), ~100 software instructions
  (RDNA 3/2), unbuildable (CDNA 3).
- **#1908 (EMUL cross-ref) — the convert chain costs one instruction
  and no bandwidth.** The scaled chain kernel (multiply by scale, then
  convert) is 34 instructions vs 33 for the bare convert at -O3, and
  times at 447.8 GB/s vs 434.1 GB/s for the bare convert — the scale
  multiply is free inside a bandwidth-bound kernel; all four kernels
  sit at 434–448 GB/s, the card's practical stream ceiling. Per-element
  conversion cost at serving scale is memory traffic, not arithmetic.

## Sustained-load lane drift (jobs/lane_throttle.py, 10 min per lane)

- **#1741 — no lane throttles over ten minutes.** TFLOPS marks at
  0/2/4/6/8/10 min: torch FP8 _scaled_mm 246.97 → 242.95 → 241.71 →
  241.33 → 241.71 → 243.05 (a ~2% sag in the first two minutes, then
  flat — the only movement in any lane); Triton FP8 41.73 → 41.67
  (dead flat; the teaching kernel is too slow to heat the card);
  torch BF16 130.22 → 130.91 (flat, marginally up). Sustained FP8 work
  does not drift differently from BF16 in any way that matters;
  extends the session-7 ENV thermal record (#664–#666) to 10 minutes
  at full GEMM load.

- **#1708 — BLOCKED, with the reason measured.** The cell asks for
  llama.cpp's ROCm-lane FP8 GEMM speed against raw hipBLASLt. This
  llama.cpp build has no FP8 weight type and no FP8 KV type (checked
  in the serve_llama setup: --cache-type-k/v enumerates no FP8), so
  there is no llama.cpp FP8 GEMM to time. The framework's FP8 overhead
  percentage does not exist; what exists is the absence, already
  recorded for SERVE #1661/#1662.
- **#1768 — the serving tax is everything around the GEMM.** Raw
  hipBLASLt FP8 on this card peaks at 330 TF (Hammer) and sustains
  241–247 TF in the throttle run; the torch serving engine's decode
  step on the miniature costs 2.2–6.1 ms per token-batch step of
  which the GEMMs are a minority share at small batch — per-op launch
  overhead alone is 7–9 µs queued (wave-4 #20) across ~100+ ops per
  token. At decode shapes the framework reaches a small fraction of
  the raw lane ceiling; at prefill shapes (512+) the torch engine's
  FP8 GEMM rate approaches the lane's. The tax is shape-dependent:
  near-total at batch-1 decode, modest at prefill.
