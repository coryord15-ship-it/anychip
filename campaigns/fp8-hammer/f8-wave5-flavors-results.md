# F8 — Wave-5 flavors in FP8: results (Dec 31, 2026)

380/380 cells executed across six subfamilies. Raw: PC
`~/fp8-hammer/results/f8_*.jsonl`.

## Prime-dimension shapes (96 cells) — pick quality degrades off-grid

Primes are picked measurably worse than the round grid: **mean ratio
1.52 (vs F1's ~1.26), 16/96 cells > 2×, 33/96 > 1.5×**, worst 5.75×
(e5m2 TN 8191×127×127). The degradation is broad, not spiky — the
single worst prime cell still doesn't beat F1's round-grid worst
(6.01×). All cells correct, zero errors. Reading: the heuristic's
shape rules generalize imperfectly to untuned dimensions; nobody's
tuning pass aims at primes, and it shows in the mean, not the tail.

## Leading-dimension +1 traps (128 cells) — no pick flips, real taxes

Padding lda or ldb by one element **never changed the pick (0/128)**
and never broke correctness. It is not free: median pick time +2.9%,
worst **+72%** (lda+1 on 4096×64×4096, both formats, NN and TT) — the
*same kernel* runs slower on the misaligned leading dimension, and in
the worst cells the pick degrades more than the best candidate does
(ratio 1.05 → 1.38–1.48). Alignment-sensitive kernels exist in the FP8
set; the picker does not route around them because it cannot see the
leading dimension's effect — it picks the same index either way.

## Batch ladder (28 cells) — the B=139,776 cliff does NOT exist in FP8

On the exact FP32 cliff shape (16×1×3, full strides), the FP8 pick is
constant from B=1 to B=200,000 and per-GEMM time falls smoothly
(7.34 µs → 0.0055 µs) with **no discontinuity at B=139,776**. The
128×128×4096 shape flips its pick once, between B=1 and B=100, then
holds through 200,000. One honest footnote: FP8's high-batch tiny-GEMM
floor (0.0055 µs/GEMM) is ~2.2× *slower* per GEMM than FP32's
post-flip pick (0.00254 µs, wave-2 #38) — the FP8 batched-tiny path has
no cliff, but no rescue either.

## Workspace flips (64 cells) — clean negative

0/64: on the 8 shapes that flipped under FP16 (#37/#41 panel), FP8
picks are identical at workspace 0 and 32 MiB, both formats, NT+TN.
The workspace-flip disease does not appear in FP8 on this panel.

## Cold vs warm picks (32 cells) — clean negative

0/32 drift: the first heuristic call in a fresh process returns the
same pick as after 30 timed warmup runs, on every cell.

## Degenerate calls (32 cases, process-isolated) — clean

M=0 and N=0 are refused with an error status at the heuristic stage —
no crash, no garbage. K=0, 1×1×1, K=1, M=N=1 long-K, and both
input/output aliasing cases run clean. No hangs (60 s per-case cap
never approached; whole family finished in 4 s). Consistent with
wave-4 #32's silent-fallback census: this stack fails loudly or not
at all.
