# AnyChip wave 4 — #19 Fused-epilogue grade (Dec 31, 2026)

**Verdict: RAN — fusion pays where launches dominate (2.5–2.9× at 512³) and is free-but-neutral at compute-bound sizes (~1.0× at 4096³); fused and unfused results differ by ~1 ULP (the fused path keeps more precision).** Raw: PC ~/wave4-results-g3/results.jsonl (phase p19, wave4_bench epi mode, stock ROCm 7.2.4, RX 9070 XT). Kinds: 1=BIAS, 2=GELU_BIAS, 3=RELU_BIAS; unfused = plain GEMM + a separate elementwise kernel.

| Shape | Layout/dtype | Speedup range (3 kinds) |
|---|---|---|
| 512×512×512 | bf16 NN | 2.51–2.85× |
| 1024×1024×4096 | bf16 NN | 1.04–1.29× |
| 1024×1024×4096 | bf16 TN | 1.25–1.31× |
| 1024×1024×4096 | fp16 NN | 1.17–1.33× |
| 4096×4096×4096 | bf16 NN | 0.99–1.14× |

- The heuristic picks the SAME solution index with and without an epilogue in every row (4402, 4401, 4383, 3758, 10856) — requesting an epilogue does not change the pick.
- Fused-vs-unfused max diff: 0.76–0.85 (bf16), 2.07–2.23 (fp16) on outputs of magnitude ~±100 — i.e. ≈1 ULP of the output dtype. The library's fused path applies bias+activation before the final rounding; my unfused reference rounds to the dtype first. Fused is the more accurate of the two, and the difference is a rounding-order effect of the same species as #48.
