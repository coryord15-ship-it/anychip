# AnyChip wave 4 — #14 Allocation-ceiling census (Dec 31, 2026)

**Verdict: RAN — no hidden allocation wall on any device: the largest single hipMalloc is 97–99% of reported memory on the 9070 XT and iGPU, and 94.0% on the 5700 XT as rerun under Cory's emulated-paths rule (see notes).** Raw: PC ~/wave4-results-g2b/results.jsonl (ctypes HIP with c_size_t argtypes; the first G2 attempt read 1.75 GiB everywhere due to a 32-bit ctypes truncation at exactly 2 GiB — that bug is recorded in WAVE4-LOG.md and its numbers are void).

| Device | Reported | Largest single alloc | % |
|---|---|---|---|
| RX 9070 XT | 15.92 GiB | 15.75 GiB | 98.9% |
| RX 5700 XT | 7.98 GiB | 7.50 GiB | 94.0% |
| iGPU (Radeon Graphics, GTT) | 15.21 GiB | 15.00 GiB | 98.6% |

Notes:
- The iGPU's "memory" is a GTT carve of system RAM (15.21 GiB ≈ half of 32 GB) — an allocation there is real but it is DDR5, not VRAM (see #28: 67.9 GB/s).
- The ~1–3% reserve is driver/runtime bookkeeping, not a per-allocation cap: multi-GB single allocations (a full 13.7 GB model, say) are not blocked by any hidden ceiling on the 9070 XT.
- **5700 XT leg RERUN under Cory's emulated-paths rule (Dec 31, 2026, job 20261231-151821-wave4-rerun5700):** the same binary search (native size_t, job_g2b's fixed algorithm) ran in a process that first loaded our published rocBLAS (LD_LIBRARY_PATH: ~/rocblas-gfx1010-install/lib + the hipBLASLt seed install's lib first; ROCBLAS_LIB_PATH=~/stage5-fp16-out2/library) and created a rocBLAS handle on the 5700, selected by name (status 0). Result: **7.50 GiB of 7.98 GiB reported (94.0%)**. Fix state verified in-job: power/control = on on both 5700 XT PCI functions (0000:07:00.0/.1).
- SUPERSEDED (stock HIP runtime, pre-rule): 7.75 GiB (97.1%) — kept for the record only. The rerun reads one 0.25 GiB step lower; the rerun process carried live rocBLAS/hipBLASLt handles (the route proof) and had just freed the #28 probe's 2 GiB of buffers, either of which can account for the step. No hidden wall either way: a single allocation still takes 94% of the card.
Emulated-path work: https://github.com/coryord15-ship-it/rx5700xt-rocm
