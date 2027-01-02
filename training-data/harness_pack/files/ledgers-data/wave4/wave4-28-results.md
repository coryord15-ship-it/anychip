# AnyChip wave 4 — #28 Peak-bandwidth utilisation sweep (Dec 31, 2026)

**Verdict: RAN — on the 9070 XT, plain copy/write/read patterns reach 88–98% of theoretical bandwidth; the honest "peak" depends on the pattern (write 630 > read-reduce 569 ≈ copy 563 GB/s), and random gather collapses to 9.6 GB/s.** Raw: PC ~/wave4-results-g2/results.jsonl (torch) + ~/wave4-results-g2b (HIP probe cross-check: copy 561.7 / write 613.4 — agrees).

## RX 9070 XT (theoretical 640 GB/s, GDDR6 256-bit @ 1258 MHz per amd-smi)
| Pattern | GB/s | % of theoretical |
|---|---|---|
| Write (fill) | 630.3 | 98.5% |
| Read-reduce (sum) | 568.9 | 88.9% |
| Copy (read+write) | 562.7 | 87.9% |
| Strided-8 copy (effective payload) | 135.9 | — |
| Random gather (4B) | 9.6 | latency-bound |

The strided-8 "touched" figure (1087 GB/s) exceeds theoretical because untouched bytes in a fetched line are counted — the effective payload number (135.9) is the honest one; the pair shows how easily a bandwidth claim inflates by counting convention (see #2).

## RX 5700 XT — RERUN UNDER CORY'S EMULATED-PATHS RULE (Dec 31, 2026, job 20261231-151821-wave4-rerun5700)
Same HIP bandwidth probe patterns as job_g2b (copy + write, 1 GiB float4 buffers, median of 11), device selected **by name** ("AMD Radeon RX 5700 XT", gfx1010). Route: the probe process ran with our gfx1010 stack live — LD_LIBRARY_PATH put ~/rocblas-gfx1010-install/lib and ~/hipblaslt-gfx1010-install/lib (the seed install) first (ldd confirms librocblas.so.5 and libhipblaslt.so.1 resolved from those installs), ROCBLAS_LIB_PATH=~/stage5-fp16-out2/library (our published rocBLAS kernel library), and the process successfully created a rocBLAS handle on the 5700 through that library (status 0; a 64³ FP32 sgemm through the handle also completed, sync err 0) before the bandwidth kernels ran. Plainly: a bandwidth kernel measures card+driver, executed under our stack's environment with our libraries live — this is not a BLAS measurement. Fix state verified in-job: power/control = **on** on both 5700 XT PCI functions (0000:07:00.0 and 0000:07:00.1, before and after).

| Pattern | GB/s | % of 448 GB/s theoretical |
|---|---|---|
| Copy (read+write) | 400.5 | 89.4% |
| Write (fill) | 433.8 | 96.8% |

- SUPERSEDED (stock route, pre-rule, job 20261231-142050): copy 400.1 / write 434.2 GB/s — quarantined numbers, kept for the record only. The rerun under the rule lands within noise of them (+0.4 / −0.4 GB/s), which is expected: the route change governs which libraries are live in-process, not the memory bus.
Emulated-path work: https://github.com/coryord15-ship-it/rx5700xt-rocm

## Other devices
- iGPU (gfx1036, GTT/system RAM): copy 67.9 / write 63.3 GB/s vs DDR5-5600 theoretical 89.6 GB/s shared with the CPU (75.8% with the CPU idle).

## Torch caveat
The torch leg of this sweep segfaulted (−11) when it reached the 5700 XT — the known torch-2.11-on-gfx1010 failure, consistent with wave-3 #43. The 5700/iGPU numbers above come from the HIP probe instead (and the 5700's are quarantined per the rule, above).
