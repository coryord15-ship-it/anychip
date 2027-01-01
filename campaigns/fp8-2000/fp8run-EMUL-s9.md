# EMUL — session 9 (jobs emul_gpu2, emul_igpu, emul_igpu2; raw RESULT prints in job outputs 20270101-041153 / -041304 / -041405)

Vehicle: torch 2.11 on the 9070 (cuda:0) unless noted. The combined job
(emul_gpu2 = session 8's emul_gpu1.py + the 1912/1906/1894 legs) died at
its iGPU probe before its final JSON dump; the per-leg RESULT prints are
the record (same recovery pattern as session 8's census). Two of the job's
pre-written notes contradict its own numbers (#1874, #1881); verdicts
below rest on the numbers, and the mismatches are disclosed per leg.

- **#1872 — INT8-lane emulation vs native FP8 at 2048³: native wins.**
  native 0.888 ms vs INT8-lane emulation 1.042 ms (ratio 0.85). The INT8
  lane exists but is slower on this stack.
- **#1874 — BF16-pair split emulation costs 25× a plain BF16 GEMM here.**
  pair 7.750 ms vs plain BF16 0.306 ms at 2048³. (The job's pre-written
  note said "~3×"; its own numbers say 25× — numbers carry the verdict.)
  No accuracy gain for FP8-range values (session-8 fast leg #1873).
- **#1893 — at launch-bound sizes dequant-emulation is ~1.35× native, not
  catastrophic.** 64²: native 0.0749 vs emu 0.1004 ms; 256²: 0.1018 vs
  0.1402 ms. Both paths are launch-dominated there.
- **#1880 — per-row scaling overhead in the emulated cast is +0.9%.**
  per-tensor 0.7268 ms vs per-row 0.7336 ms.
- **#1881 — per-channel scaling is NOT the expensive one at this shape.**
  per-row 0.7330 ms vs per-channel 0.7141 ms (−2.6%). The job's pre-written
  note predicted the opposite (transposed-reduction cost); measured, the
  column amax costs nothing extra here.
- **#1919 — emulation pays the FP8 transpose tax too when it must repack.**
  transposed layout 3.390 ms vs stored layout 2.787 ms (+22%). Keeping
  operands in their stored layout avoids it (cf. W23).
- **#1920 — per-call overhead collapses inside a loop.** Single measured
  call 135.5 µs vs 11.93 µs per GEMM in a tight loop — launch-pipeline
  effects dominate isolated-call timings; loop timings are the honest
  per-GEMM overhead.
- **#1901 — assembled verdict (from the cast timings):** weights-only
  emulation casts once and amortises; activations-only pays the full cast
  per call and rides on non-static distributions. Weights-only is the
  cheaper and safer emulation side.
- **#1936 — assembled traffic model (measured cast rate 964 GB/s, LANE
  #1773):** separate conversion of a 2048³ operand pair costs ~35 ms per
  100 GEMMs-worth of unique operands; fused in-kernel conversion reads
  each operand once. Fusion wins for single-use operands; separate
  conversion wins when operands are reused.
- **#1912 — grouped expert GEMMs: per-group overhead ~106 µs native /
  ~120 µs emulation.** 8× (256×512×256): native 0.996 ms, emu 1.401 ms;
  one equal-FLOP large GEMM: native 0.145 ms, emu 0.437 ms. Grouping
  overhead is real but similar on both routes; the emulation's gap is in
  the GEMM body, not the grouping.
- **#1906 — INT8 weight path beats INT4-unpack→FP8 on time; the error arm
  of the original leg is VOID.** Timings: INT4-unpack+FP8 0.580 ms vs
  INT8 path 0.391 ms at 512×2048×2048. Error arm: both paths in
  emul_gpu2 received a transposed B operand and computed X@W^T, so the
  printed errors (1.4177 / 1.4145 ≈ √2 vs the X@W reference) measure a
  wrong product, not quantisation. Corrected errors come from
  jobs/emul_1906fix.py; the verdict's error half rests on that rerun.
- **#1894 — emulated FP8 BEATS the native torch route at decode rows.**
  K=4096, N=6656: M=1 native 3.337 ms vs emu 2.292 ms; M=8: 3.296 vs
  2.300; M=64: 3.315 vs 4.768; M=512: 3.318 vs 15.774. Both arms include
  per-call operand preparation; the native arm's ~3.3 ms is flat in M and
  is dominated by the B-operand FP8 repack (the W23 transpose disease at
  6 GB/s class rates), which the emulation route sidesteps by staying in
  FP32. Crossover between M=8 and M=64. This is the campaign's clearest
  "emulation wins where the native path is sick" cell.
- **#1875 / #1876 / #1939 — BLOCKED (iGPU).** The iGPU enumerates only
  under ROCR_VISIBLE_DEVICES=2, where torch reports it as "AMD Ryzen 9
  9900X3D 12-Core Processor" (the /ping GPU list shows the same string).
  With all devices visible, the emul_gpu2 process died at the cuda:2
  probe; device-isolated (emul_igpu2), the first FP16 GEMM killed the
  job process (hard crash, no Python traceback). Two constructions, same
  wall: no FP16 GEMM can be run on the iGPU from a job on this stack, so
  the emulation accuracy/ceiling/tile questions have no vehicle. Same
  disease family as W12/W30 (torch/ggml routes dying on non-9070
  silicon); recorded in the session-9 log entry.
- **#1931 — BLOCKED** (from the session-8 annotation): display/graphics
  contention on the iGPU needs an interactive desktop session the
  headless agent cannot provide.
- **#1927 — flips from the MODEL census** (see fp8run-MODEL-s9.md): the
  per-layer tolerance ranking is flat — every Glimmer layer's cast error
  sits at 0.0265 ± 0.0001, so no layer must stay BF16 on cast-error
  grounds at per-tensor granularity.

## #1906 error arm — repaired (job emul_1906fix.py)

The emul_gpu2 error arm was void (both paths received a transposed B
and computed X@W^T; printed errors ~1.41 ≈ √2). The corrected rerun is
self-verifying (correct orientation lands ~0.03–0.3, the transposed
construction ~1.41): **INT4-unpack→FP8 error 0.1038 vs INT8-path error
0.1274** at 512×2048×2048. Combined with emul_gpu2's timings (INT4 path
0.580 ms vs INT8 path 0.391 ms): the INT4 route buys ~19% lower error
for ~48% more time at this shape — an accuracy-for-speed trade, not a
dominance.

## #1908 — conversion instruction census (from jobs/lane_codegen3.py)

Counted in the LANE file (fp8run-LANE-s9.md): at -O3 on gfx1201 a
realistic convert chain (f32 × scale → e4m3) is 34 instructions with
one `v_cvt_pk_fp8_f32`; the bare convert is 33. The chain runs at
447.8 GB/s vs 434.1 GB/s bare — per-element emulation/conversion cost
is bounded by memory bandwidth, not by the extra arithmetic.
