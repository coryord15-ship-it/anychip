# AnyChip wave 4 — #10 Warmth as a graded axis (Dec 31, 2026)

**Verdict: RAN / FINDING — warmth is a first-order benchmark pollutant on this box: a cold process's first GEMM costs 34× the warm one, and a cold 2 GiB file read runs at 1/19 the warm speed. Any A/B that doesn't control for warmth is measuring the cache.** Raw: PC ~/wave4-results-g2/results.jsonl (phase p10).

| Test | Cold | Warm | Ratio |
|---|---|---|---|
| Read 2 GiB GGUF (after drop_caches) | 1.78 s (1.21 GB/s, NVMe) | 0.09 s (22.61 GB/s, page cache) | 18.7× |
| Bench process first GEMM (fresh process, cold caches) | 4.47 s | 0.13 s | 34× |

The cold first-GEMM cost is library + Tensile solution loading from a cold page cache — it lands entirely on whichever configuration runs FIRST in a fresh process. Wave-2/3 harness design (warmup rounds inside one process) already shields the GEMM numbers; this grade exists to price the effect for everything else: model-load timings, first-token latency, and any cross-process comparison (see #3's cross-process leg) must either warm both sides or report cold/warm separately. Warmth is now a graded axis with numbers, not a footnote.
