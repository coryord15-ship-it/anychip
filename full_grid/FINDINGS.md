# Full-grid findings

Measured findings from the AnyChip full-grid run, with the fix each one
produced. Newest first. AI-assisted (Muse); run directed by Cory.

---

## 2027-01-02 — Torch CPU fp16 GEMM is effectively single-threaded

**Status: problem MEASURED. Fix designed and in force as run policy
(GRID-RULES section 16); the multi-core build is pending — its results
append here when it runs.**

### Rig

Ryzen 9 9900X3D (24 threads), Ubuntu, torch 2.11.0+rocm7.2
(~/torch211-venv), stock ROCm 7.2.4 defaults. CPU lanes of the
full-grid run, Jan 2, 2027.

### The problem

Torch's CPU fp16 GEMM path runs on one thread no matter how many it
spawns, and is orders of magnitude slower than the same chip's fp32
path:

- Thread census during a CPU fp16 GEMM (/proc/stat, two-sample):
  35 threads spawned, exactly 1 at ~100%, the rest at 0%. Board
  per-thread view showed the same picture (thread 6 = 100%, 23
  threads = 0%).
- Lane AD5: fp16 TT 4096^3 took 284.1 s (0.00048 TFLOP/s) against
  fp16 NT 4096^3 at 0.385 TFLOP/s — a ~800x orientation cliff.
- Lane AJ6: fp32 NN and NT at 16384^3 each finished in 6.2 s
  (1.41 TFLOP/s). The fp16 NN cell at the same 16384^3 then ran
  6,475.5 s (1 h 48 m) on one thread without finishing and was
  killed on the operator's order. At the measured 4096^3 NT rate
  the cell projects to ~6.3 h total. Recorded as abandoned-by-order,
  not a grade.
- Contrast: CPU fp32 at 16384^3 = 1.41 TFLOP/s is roughly 70-75% of
  this chip's ~2 TFLOP/s AVX-512 fp32 ceiling. The CPU is not slow.
  The fp16 path specifically collapses.

Root cause not yet established. A diagnostic lane (8192^3, thread
count recorded) is queued; candidate is an unthreaded fp16 fallback
loop that never reaches the BLAS engine.

### The fix (GRID-RULES section 16, in force Jan 2, 2027)

1. **Chunking.** Massive cells are split into sub-cells (row blocks /
   K splits) of roughly 10 minutes or less. The chunks sum to the
   whole measurement and the cell grades whole, but no single cell
   can silently hold the whole queue for hours again, and progress
   is visible in the lane log.
2. **Multi-core build.** Build a multi-core CPU path for the
   fp16-class cells — process-parallel row-block execution and/or an
   fp16-storage / fp32-accumulate tiled GEMM — and measure how much
   of the single-thread gap it recovers. AJ6's killed cell is this
   build's first proof cell: it gets re-measured on the new path.
3. **Thread accounting.** Every CPU lane records its thread behavior
   (threads spawned vs threads actually working) as part of its
   result, so a single-core cell can never hide inside a lane again.

## BF16 skinny-rect effect (S18 check-up #2, CONFIRMED 2027-01-02)
9070 XT bf16 1024x16384x1024 runs ~55.8 TFLOP/s across 5 interleaved reps vs ~123.9 for 2048x16384x2048 and ~91.3 for its transpose 16384x1024x16384 (lane AP0, batch 23). The K=16384 M=N=1024 skinny shape is ~2.2x slower than its 2048-wide sibling - a real shape effect, not a single-rep artifact. AI-assisted (Muse).

## BF16 32768 NN collapse (S18 check-up #3, CONFIRMED 2027-01-02)
9070 XT bf16 NN 32768^3 runs 46.6-47.9 TFLOP/s across blocked (AP1) and interleaved (AQ0) reps vs ~130 at 28672 and ~103-123 at 40960 in the same lanes - a persistent ~2.2-2.8x collapse at exactly n=32768. Neighbor orientations/sizes at 24576 are pattern-dependent (UNRESOLVED, re-queued as AR0). AI-assisted (Muse).

## BF16 32768 NT collapse + interleaved-pattern artifact (S18 check-up #3b, AR0, 2027-01-02)
9070 XT bf16 NT 32768^3 also runs ~47 TFLOP/s blocked (47.053-47.282, 5 reps), confirming the 32768 collapse extends from NN to NT. Separately, the interleaved fresh-alloc + empty_cache measurement pattern collapses 24576 NT/TN to ~24.8 TFLOP/s and 32768 NT to ~9 TFLOP/s from rep1 onward while blocked reps of the same shapes stay at full rate - an allocator/measurement-pattern ARTIFACT, recorded so no future lane grades those shapes interleaved. AI-assisted (Muse).

## BF16 24576 NT/TN rate BISTABILITY (AR0+AS2, 2027-01-02)
9070 XT bf16 at 24576 in NT and TN orientations switches between two stable rates, ~107 and ~134 TFLOP/s, between consecutive reps on the SAME allocation: AR0 patternA TN ran 106.6/107.0/107.5 then 134.7/134.5; AS2 NT ran 106.8-109.4 for reps 0-2 then 133.8-134.1 for reps 3-9, and TN held ~134 with single-rep dips to 125.2 and 108.2. NN at 24576 is stable ~134. Any single-rep NT/TN number at this size is a coin flip between the two states. AI-assisted (Muse).
