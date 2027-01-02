# AnyChip wave 4 — #48 Pick-change determinism (Dec 31, 2026)

**Verdict: RAN / SPLIT — a silent pick change is exactly silent under dyadic inputs and on BF16, but it is a silent low-order-bits change under random inputs in FP32.** Raw: PC ~/wave4-results-g1/results.jsonl + ~/wave4-results-g1b/results.jsonl (stock ROCm 7.2.4, RX 9070 XT).

## (a) Workspace flips, dyadic inputs — 13/13 bit-identical
All 13 #37 flip pairs compared element-by-element (cmp): fp16 TN 16×2×1048576 (9983 vs 10612), FP32 TN 1×1, 2×2, 4×4, 8×8, 16×16, 32×32, 64×64, 100×100, 128×128, 256×256, 512×512, 1×4096. Every pair bit-identical, both sides rel-L2 = 0 vs FP64.

## (b) Batch flips, dyadic inputs — bit-identical across the flip
BF16 NN tiny-shape ladder (bcmp): at B=4095→4096 the pick is unchanged (13894); at B=139775→139776 the pick changes 13894→13861 and the outputs are STILL bit-identical (2,236,400 elements compared). Separately (bp mode), the BF16 NN 128×128×4096 pick walks four times as batch grows: B=1→4379, 8→4399, 16→4399, 17→4401, 64→4401, 256→4407, 4096→4407 — the #38 knee at B=16 is one of these pick changes.

## (c) Random inputs — FP32 is NOT bit-silent
FP32 TN 64×64×16384 workspace pair (14070 vs 14109), random inputs (cmpr): **4009/4096 elements differ, max abs diff 0.111328** — but BOTH picks are FP64-clean (rel-L2 1.70×10⁻⁶ vs 2.24×10⁻⁷; the second pick is ~7.6× more accurate here). Different accumulation order → different last-bit rounding on ~98% of elements. The BF16 17× pair (4×4×65536) under random inputs stayed bit-identical (both rel-L2 = 0.00143224) — BF16's coarse output grid absorbs the order difference. The FP16 TN 16×2×1048576 cmpr leg never completed: random inputs at that shape hang (the #44 species, now seen in TN too — see WAVE4-LOG incidents).

## Bottom line
Whether "same result" survives a silent pick change depends on the input class and the dtype: guaranteed for dyadic/exact inputs and for BF16 at these sizes; NOT guaranteed in FP32 with real-world inputs, where a workspace or batch change can silently rewrite the low-order bits of every output while staying well inside FP64 error bars.
