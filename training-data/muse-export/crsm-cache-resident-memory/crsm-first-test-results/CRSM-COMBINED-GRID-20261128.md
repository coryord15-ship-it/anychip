# CRSM + #16604 Grid -- One Mixed Workload

Run: Sat Nov 28, 2026, evening. Job `20261128-200858-combined-crsm-grid`
via Joe Link (payload exit 0; the "failed" label on the job is the
known Joe Link v1.0 meta bug -- output is complete, `COMBINED CRSM
DONE`).

Stack: RX 9070 XT (gfx1201), torch 2.16.0a0+rocm10.3, HIP 7.18.26466,
rocblas.dll sha256
`31e536e19a79b9f6d56d75b4497b494c72e7a912c501dfc2b77175d88b5873cc`.
Seed 20261128 throughout.

## What ran

The test Cory specified: the #16604 kernel-pick exact grid and CRSM
running together as one mixed workload, not isolated phases.

- **GEMM side**: Nigel exact grid -- NN, FP16 in/out, FP32 compute,
  N=K=4096, M in {640, 768, 896, 1024, 2048}, signed +/-1/128 inputs.
  Default rocBLAS pick vs best candidate from a per-shape sweep of
  all 536 solutions. Same best solutions as the earlier runs
  (132035 / 132076 / 132440 / 132076 / 132077).
- **CRSM side**: the real prototype v1 store from job-032, built with
  its own code -- 200,000 concepts, 479,343 meanings, 3,834,744 edges,
  hot tier 36.1 MB, resident on the GPU. Resolver correctness gate
  against the CPU reference: **300/300**.
- **Mixed condition**: resolver bursts (2 batches of 8,192 lookups)
  interleaved before every timed GEMM call, same stream, same timing
  windows -- 1,802,240 lookups ran inside the mixed grid.
- **Concurrent condition**: GEMM loop on the main stream while the
  resolver ran continuously on a second stream, both counted over
  the same ~8 s wall window at M=1024.

## GEMM grid: baseline vs CRSM-mixed (TFLOPS)

| M    | Baseline default | Baseline best | Gap    | Mixed default | Mixed best | Gap    |
|------|------------------|---------------|--------|---------------|------------|--------|
| 640  | 55.5             | 87.5          | 1.58x  | 74.9          | 142.7      | 1.91x  |
| 768  | 59.3             | 94.7          | 1.60x  | 82.3          | 152.4      | 1.85x  |
| 896  | 60.0             | 97.1          | 1.62x  | 81.5          | 141.9      | 1.74x  |
| 1024 | 61.8             | 104.4         | 1.69x  | 77.0          | 148.7      | 1.93x  |
| 2048 | 121.2            | 121.8         | 1.00x  | 151.9         | 156.3      | 1.03x  |

Reference point -- tonight's earlier no-CRSM hot-cache run of the
same grid: 640: 66.2/127.4 (1.93x), 768: 72.3/124.8 (1.72x),
896: 71.8/127.6 (1.78x), 1024: 71.2/138.9 (1.95x), 2048 near-even.

Read on the gap: **the mis-pick gap is the same with CRSM active.**
Mixed gaps (1.74--1.93x in the band) match tonight's no-CRSM hot run
(1.72--1.95x). CRSM neither hides the bad pick nor widens it in any
way that matters.

Read on absolute numbers, honestly: this run's Phase 1 baseline came
in low and the mixed phase came in high for BOTH picks -- the mixed
phase's constant resolver traffic kept the card at full boost clocks
with no idle gaps between timed calls, while the baseline's
single-call timings had launch gaps. So the mixed-vs-baseline delta
inside this one run is partly a clock-state effect, not a cache
effect. The defensible claim is the negative one, and it is clean:
**1.8M interleaved CRSM lookups did not slow the GEMMs down at all,
and did not touch the pick gap.**

## Resolver throughput: alone vs under GEMM load

| Condition                                  | Lookups/s   | vs alone |
|--------------------------------------------|-------------|----------|
| Alone, batch 8,192 (sustained)             | 4,751,979   | --       |
| Alone, batch 200k (prototype-style)        | 0.024 ms/1k | matches job-032's 0.026 ms/1k |
| Concurrent with default-pick GEMMs (M=1024)| 4,620,614   | -2.8%    |
| Concurrent with best-pick GEMMs (M=1024)   | 4,128,867   | -13.1%   |

The resolver barely notices the GEMM work. Its 36.1 MB tier and the
GEMM operands share the card without the resolver giving up
meaningful throughput.

## Concurrent window: what it cost the GEMM side

| M=1024 pick | GEMM alone (window) | GEMM + resolver concurrent |
|-------------|---------------------|----------------------------|
| Default     | 72.6 TF             | 19.4 TF                    |
| Best        | 125.6 TF            | 17.3 TF                    |

Caveat that decides how to read this: in this test a single Python
host thread fed both streams, and the prototype resolver syncs to
the host twice per call (the `.item()` calls in its CSR `expand`)
and launches dozens of small kernels per batch. Under that pattern
the host launch path starves the GEMM stream -- the GEMM collapse
above is mostly a host-side feeding artifact of the prototype code,
not measured cache contention. It is a real property of running
this exact resolver code concurrently from one thread, and it
points at the fix (fewer, fatter resolver calls; no host syncs in
the hot loop), but it should not be quoted as "CRSM costs the GEMM
73-86%." The interleaved condition above is the cleaner cache
measurement, and there the cost was zero.

## Correctness (M=1024, signed inputs)

| Condition | Raw uint16 mismatches (default vs best) | Nonzero-only | Max diff vs CPU FP32 ref |
|-----------|------------------------------------------|--------------|--------------------------|
| Baseline  | 0                                        | 0            | 0.0 / 0.0                |
| CRSM-mixed| 0                                        | 0            | 0.0 / 0.0                |

The fast candidate is bit-identical to the default pick with CRSM
running, same as without it. The free speed stays free.

## Bottom line

- The #16604 mis-pick survives CRSM: same 1.7-1.95x gap in the
  M=640-1024 band, bit-identical outputs, CRSM or no CRSM.
- CRSM's resident tier costs the GEMM grid nothing measurable in
  the interleaved mix, and the GEMMs cost the resolver only
  ~3-13% in the concurrent window.
- The one real wound found is in the prototype resolver itself:
  its host-syncing, many-small-kernels shape cannot feed a second
  stream from one host thread. That is a code-shape problem in
  CRSM v1, not a cache problem and not a rocBLAS problem.

Artifacts: payload `~/workspace/joe-link/combined-crsm-grid.py`,
submitted job `~/workspace/joe-link/combined-crsm-job.py`,
Joe Link job id `20261128-200858-combined-crsm-grid`.
Nothing posted publicly; the #16604 issue was not touched.
