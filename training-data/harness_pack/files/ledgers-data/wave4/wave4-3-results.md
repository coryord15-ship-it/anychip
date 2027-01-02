# AnyChip wave 4 — #3 Determinism grading (Dec 31, 2026)

**Verdict: RAN / CLEAN — hipBLASLt GEMM output on the 9070 XT is deterministic within a process, across processes, under concurrent streams, and across library builds at equal pick behaviour.** Raw: PC ~/wave4-results-g1/results.jsonl (modes 36/36c/h36, stock ROCm 7.2.4 + install-base2 + install-pr2).

## Axes tested
- **In-process repeats** (mode 36, stock): 5 shapes × 200 runs — 1 distinct output pattern, 0 diffs (bf16 NT 128×128×16384 pick 4326; fp16 NT 128×128×65536 pick 10812; bf16 NN 2048×4096×4096 pick 4383; fp32 NT 128×128×65536 pick 13740; fp16 TN 16×2×1048576 pick 9983).
- **Concurrent streams** (36c): 3 shapes × 30 paired runs on two streams — 0 diffs on either stream, 0 cross-stream diffs. (Extends wave-3 #36, which covered the sequential case.)
- **Cross-process + cross-stack** (h36): output hashes identical across 3 separate processes on stock and on install-pr2 (same picks). install-base2 picks DIFFERENT solution indices on all 6 shapes (4326 vs 4383, 4304, 10740, 10525, 13935) yet produces bit-identical output hashes on all 6.

## Scope caveat
The cross-build bit-identity is proven on the harness's dyadic inputs. #48 shows the boundary of that claim: with random inputs in FP32, different picks (accumulation orders) diverge in the low-order bits while staying FP64-clean. Determinism per fixed build+pick is unconditional in everything measured here.
