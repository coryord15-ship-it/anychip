# AnyChip wave 4 — #8 Lane-divergence grade (Dec 31, 2026)

**Verdict: RAN / FINDING — format rankings do NOT transfer across lanes: INT8 is the fastest format on the custom Vulkan lane and the slowest low-precision format on the ROCm library lane; FP8 inverts the other way. "Best format" is a property of the lane, not the card.** ROCm raw: PC ~/wave4-results-g3 (phase p8) + ~/wave4-results-g3c (phase p8fp8), torch 2.11, RX 9070 XT. Vulkan raw: the Dec 26 packed-dot v2 record (~/memory/topics/gpu-amd-anychip-record.md; RESULTS-packeddot.md).

## ROCm library lane (hipBLASLt/rocBLAS via torch), TFLOPS
| Shape | fp32 | bf16 | fp16 | int8 | fp8e4m3 | fp8e5m2 |
|---|---|---|---|---|---|---|
| 4096³ | 16.3 (torch path) | 105–141 | 103 | 81 | 241 | 251 |
| 2048×2048×4096 | — | 118 | — | — | 202 | 213 |
| 1024×4096×16384 | ~1 (torch fp32 fallback) | 133–147 | ~140 | 161 | 104 | 100 |

Notes: fp32 via torch is a weak path (the direct hipBLASLt FP32 pick measured 30.8 TF in #2); FP8 leads at square shapes but DROPS BELOW BF16 at the long-K shape (104 vs 133) — FP8's advantage is shape-dependent even within the lane.

## Vulkan custom lane (packed-dot v2, Gelem/s, Dec 26)
int8 sdot 182.7 > fp4_e1m2 173.9 > fp8_e4m3 116.1 > fp32 ~99–109. (Micro-kernel element throughput — a different measure from full-GEMM TFLOPS; the comparison that matters is the RANKING.)

## The divergence
- int8: 1st of 4 on Vulkan, last of the low-precision formats on ROCm at 4096³ (81 TF vs fp8's 241–251).
- fp8: 3rd of 4 on Vulkan, 1st on ROCm (square shapes).
- Any format guidance written from one lane's numbers is wrong on the other lane. This is the same lesson as #12/#26 from the numeric side: transfer the structure, re-measure the numbers.
