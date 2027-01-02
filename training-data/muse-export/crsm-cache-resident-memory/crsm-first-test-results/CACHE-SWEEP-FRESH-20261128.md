# Infinity Cache sweep -- fresh run on the current stack

**Date:** Nov 28, 2026, 7:40 PM EST
**Route:** Joe Link job `20261128-194042-cache-cliff-fresh2`
(the job-002 cache-cliff probe, run under the venv Python)
**Stack:** torch 2.16.0a0+rocm10.3 (bundled HIP 7.18 -- the
probe's own caveat stands: bundled HIP is not the installed
ROCm stack version), RX 9070 XT, gfx1201.

## Bandwidth sweep (copy, buffer pairs)

- 1 MB: 734 GB/s; 2 MB: 1,155; **4 MB: 2,178 (peak)**;
  6 MB: 1,120; 8 MB: 1,191; 12 MB: 1,335; 16 MB: 1,392;
  24 MB: 1,408; 32 MB: 1,309; **48 MB: 581**; 64 MB: 580;
  96-1024 MB: flat 566-585 GB/s.
- Flagged cliffs: 4 -> 6 MB (2,178 -> 1,120) and
  **32 -> 48 MB (1,309 -> 581)**.

Reading: a copy touches TWO buffers, so the working set is
2x the listed size. The 4 MB point (8 MB pair) is L2-resident.
The plateau holds while the pair fits the 64 MB Infinity
Cache (up to 32 MB buffers), then falls to ~580 GB/s --
DRAM speed, near the card's 640 GB/s spec -- and stays there.
The Infinity Cache boundary is exactly where it should be,
seen through a copy workload.

## GEMM sweep (FP16 square)

N=512: 12.66 TFLOPS rising through N=1024: 58.98,
N=2048: 109.43, N=3072: 123.96, N=4096: 134.20,
N=6144: 138.30 (peak), N=8192: 93.22 (footprint 403 MB --
past cache; the dip at the top shape is noted, not explained).

## Stride spot-check (256 MB buffer)

Touched-byte bandwidth halves with each stride doubling
(582 / 303 / 151 / 78 / 39 / 19 / 9.5 GB/s for strides
1-64) -- clean proportional behavior, no ledge.

## Verdict

Cache tiers behave as specified on the current stack:
L2 ~8 MB, Infinity Cache ~64 MB, DRAM ~580 GB/s sustained.
No anomaly. The kernel-selection retest (#16604 exact-grid
protocol on the newer ROCm) is the remaining item in this
thread.
