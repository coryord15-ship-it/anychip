# AnyChip wave 4 — #2 Lies census (Dec 31, 2026)

**Verdict: RAN — the claims-vs-measured gaps on this box are specific and priced: FP32 GEMM reaches 63% of the spec-sheet peak, FP16/BF16 GEMM ~40% of the dense matrix figure, two driver surfaces disagree 2× on the compute-unit count, and the driver's own max GFX clock (2570 MHz) sits below the marketed boost (2970 MHz).** Raw: PC ~/wave4-results-g1 (mode 34 peaks), ~/wave4-results-g2 + g2b (claims collection: rocminfo, amd-smi static/metric), ~/wave4-results-g3c. RX 9070 XT unless noted.

## GEMM peaks: claimed vs measured (pick = what real code gets)
| Number | Claimed | Measured (hipBLASLt pick) | % |
|---|---|---|---|
| FP32 GEMM | 48.7 TF (AMD spec) | 30.8 TF @ 4096³ | 63% |
| BF16 GEMM | ~389 TF (dense matrix spec) | 152.4 TF @ 8192³ | ~39% |
| FP16 GEMM | ~389 TF (dense matrix spec) | 154.7 TF @ 8192³ | ~40% |
| Memory bandwidth | 640 GB/s | 563–630 GB/s by pattern (#28) | 88–98% |

- Even at 4096³ the BF16 pick leaves 17.5% on the table (pick 128.4 vs best 150.9 TF) — part of the "gap" is the pick, not the silicon (see #34).
- The matrix-spec figures assume the WMMA path at boost clocks; the driver's own reported max GFX clock is 2570 MHz, not the marketed 2970 MHz boost — some of the shortfall is clock bookkeeping before any kernel runs.

## Driver-surface disagreements (all from the box itself, Dec 31)
- Compute units: amd-smi says **64**; torch's device properties say **32** (it counts WGPs). Same for the 5700 XT: 40 real CUs, torch says 20. Any tool reading the torch number understates the card 2×.
- Memory size: 16304 MB (amd-smi) vs 15.92 GiB (HIP) vs "16 GB" (box) — all the same silicon, three roundings.
- Bandwidth self-report: amd-smi VRAM MAX_BANDWIDTH field = "N/A" — the driver declines to claim the number its own spec sheet advertises.

## 5700 XT leg — GRADED (rerun under Cory's emulated-paths rule, Dec 31, 2026)
All measured numbers below come through our emulated paths only: the FP32 figure through the minimal hipBLASLt gfx1010 seed install (#39, route-compliant from the start), and the bandwidth/allocation figures from the Dec 31 rerun (job 20261231-151821-wave4-rerun5700) executed under our stack's environment with our published rocBLAS live in-process (handle created on the 5700, status 0; device selected by name; fix state power/control = on on both PCI functions). Raw: PC ~/wave4-results-rerun5700/results.jsonl.

| Number | Claimed (spec) | Measured (emulated paths) | % |
|---|---|---|---|
| FP32 GEMM | 9.75 TF | 0.74 TF flat, seed-install generic kernel (#39) | 7.6% |
| Memory bandwidth — copy | 448 GB/s | 400.5 GB/s (#28 rerun) | 89.4% |
| Memory bandwidth — write | 448 GB/s | 433.8 GB/s (#28 rerun) | 96.8% |
| Largest single allocation | 7.98 GiB reported | 7.50 GiB (#14 rerun) | 94.0% |
| Compute units | 40 (real) | torch reports 20 (WGPs) | 50% surface |

- The 5700's gap is a different species from the 9070's: the memory bus delivers 89–97% of spec and allocation takes 94% of the card — the silicon is honest. The FP32 GEMM figure (7.6% of spec) is a *library* gap, not a card gap: ROCm 7.2.4 ships no gfx1010 BLAS at all (#39/#43), and the only working path is our seed install's single generic FP32 kernel. Same census rule as the 9070, sharper: on this card the spec number assumes a library that does not exist in the stock stack.
- The pre-rule stock-route numbers this section previously inherited (copy 400.1 / write 434.2 GB/s; 7.75 GiB alloc) are superseded by the rerun and kept in the #28/#14 files for the record.
Emulated-path work: https://github.com/coryord15-ship-it/rx5700xt-rocm

## Bottom line
Nobody is lying outright; every surface rounds in its own favour. The census rule that survives: quote the measured pick number for the shape you actually run, and treat every spec figure as an upper bound that assumed a better clock, a better path, and a better pick than you have.
