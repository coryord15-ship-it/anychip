# AnyChip wave 4 — #4 Activation-side grading (Dec 31, 2026)

**Verdict: RAN / FINDING — for FP8, activation-quantization error is set by the format's mantissa, not the scale scope (tensor/row/col all ≈0.026); for INT8 per-row, channel outliers are the classic wreck (5.5× degradation). FP16 remains the accuracy king by two orders of magnitude.** Raw: PC ~/wave4-results-g3/results.jsonl (phases p4/p4t) + ~/wave4-results-g3b (fp8 both-operands) + ~/wave4-results-g3c (int8 rows re-emitted). Torch 2.11, RX 9070 XT. Error = rel-L2 of (quantized-A × fp32-B) vs fp64-cast reference unless noted.

## Error by path (A-only quantization)
| Path | Gauss K=4096 | Gauss K=16384 | Outlier* K=4096 | Outlier* K=16384 |
|---|---|---|---|---|
| fp16 | 0.00036 | 0.00036 | 0.00036 | 0.00036 |
| bf16 | 0.00287 | 0.00287 | 0.00287 | 0.00287 |
| fp8e4m3 (tensor/row/col) | 0.0263 / 0.0265 / 0.0241 | ~0.026 (all scopes) | ~0.026 (all scopes) | ~0.026 (all scopes) |
| fp8e5m2 (tensor/row/col) | 0.0525 / 0.0526 / 0.0479 | ~0.052 | ~0.049–0.053 | ~0.052 |
| int8 per-row (true path) | 0.0147 | 0.0166 | 0.0512 | 0.0607 |

*Outlier construction: every 97th activation channel scaled ×20.
- FP8's per-element relative step is ~uniform, so output error ≈2.6% (e4m3) regardless of scale scope — finer scales cannot fix a mantissa. Both-operands FP8 (real _scaled_mm path): e4m3 0.0375, e5m2 0.0746.
- INT8 per-row is BETTER than FP8 on clean gaussians (0.015 vs 0.026 — finer relative step) and much WORSE under channel outliers (0.051–0.061): one row scale must cover the outlier channels, so the quiet channels quantize coarsely. This is the textbook activation-outlier failure, measured end-to-end.
- Error is K-flat in every path (K=4096 vs 16384 within noise) — consistent with wave-3 #35's corrected curves.

## Speed side (torch paths, same shapes)
- int8 vs bf16: int8 is SLOWER at M=1024 (0.43–1.63 ms vs 0.26–1.20 ms) and FASTER at decode shape M=32 (0.031 vs 0.056 ms). The int8 GEMM path only pays at small M on this stack.
- Known measurement bug, disclosed: the "int8_row_erronly" rows in the raw G3 file understate int8 error (the dequantize-first path skipped the rounding step); the true-path rows above supersede them. The _int_mm kernel itself was verified exact against a float reference (max abs diff 0.0, G3b probe).
