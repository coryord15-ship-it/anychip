# CRSM Resolver v2 — Sync-Free Rewrite + Concurrent Rerun (Nov 28, 2026)

**Stack:** RX 9070 XT (gfx1201), torch 2.16.0a0+rocm10.3 (HIP
7.18.26466), rocblas.dll sha256
31e536e19a79b9f6d56d75b4497b494c72e7a912c501dfc2b77175d88b5873cc.
**Job:** Joe Link `20261128-203215-combined-crsm-grid-v2-fix1`
(payload exit 0, "COMBINED CRSM V2 DONE"; the job's "failed"
label is the known v1.0 meta bug — output is the truth).
Harness: `~/workspace/joe-link/combined-crsm-grid-v2.py`
(script sha256
6f91258a2589659458328d1b1be9bdf28961d29461109d7b9f6242ec2160c1a9).

One honest process note: the first v2 attempt (job
`20261128-202407`) crashed at the gate call itself — a
broadcasting trap in this torch build (a scalar `mul` into a
larger `out=` tensor gets the output *resized* instead of the
input broadcast). The edge-position step was rebuilt with
static slot/within index maps (same-shape ops only) and the
run was repeated in full. The gate was never weakened and no
v2 timing from the crashed attempt exists.

## What v2 is

Same store as v1 (job-032 construction, verbatim): 200,000
concepts / 479,343 meanings / 3,834,744 edges, hot tier
36.1 MB. Same semantics: a meaning's score is the sum of its
edge weights whose target is in the query context; winner is
the highest score, ties broken by lowest meaning id.

The rewrite exploits the store's fixed shape — every meaning
has exactly 8 edges, every concept has 1–4 meanings — so the
CSR walk becomes dense fixed-shape tensor ops: a padded
4-slot meaning expansion and a fixed 8-wide edge axis, scored
with one reduction. All intermediates live in preallocated
per-batch-size workspaces. The timed path contains **no
`.item()`, no `.cpu()`, no host sync of any kind, and no
allocation** — ~15 static kernel launches per call, down from
v1's two host syncs and dozens of dynamically-sized launches
per call.

## Correctness gate (hard gate, run before any v2 timing)

- **v2 vs CPU reference: 300/300** (the same gate queries as
  v1; v1 also re-verified 300/300 in this session).
- v2 vs v1 agreement on 8,192 fresh queries: **8192/8192**.

## Resolver throughput alone

| Resolver | Batch 8,192 | Batch 200,000 |
|---|---|---|
| v1 (same session) | 4,879,901 lookups/s (0.205 ms/1k) | — |
| v1 (job-032 / earlier session) | 4,751,979 lookups/s | 0.026 ms/1k |
| **v2** | **83,363,106 lookups/s (0.012 ms/1k)** | **0.013 ms/1k** |

**v2 is 17.1× v1 at batch 8,192**, and 2.0× v1 at the
prototype's own 200k batch size. The host-sync shape was
nearly the whole cost of v1 at working batch sizes.

## The concurrent window @ M=1024 (the headline)

Same design as the v1 run: GEMM loop on the main stream,
resolver loop on a second stream, same wall window.

| Pick | GEMM alone | GEMM + v1 resolver | GEMM + v2 resolver | Retained |
|---|---|---|---|---|
| Default | 72.6 TF | 19.4 TF | **67.5 TF** | **93.0%** |
| Best (sol 132076) | 126.9 TF | 17.3 TF | **88.7 TF** | **69.9%** |

Resolver throughput inside the window: **16,094,446
lookups/s** alongside the default pick and **21,144,705
lookups/s** alongside the best pick (v1's in-window resolver
rates were ~4.1–4.6M/s). The starvation is gone: with v2 the
two workloads genuinely share the card. What remains is
ordinary contention — the best-pick GEMM keeps ~70% because
its calls are shorter, so the resolver's kernels take a
proportionally larger share; the default pick keeps ~93%.

Method note, stated plainly: with the sync-free resolver the
host enqueues far ahead of the GPU, so the nominal 8 s
windows drained a deep backlog and ran 40.7 s (default) and
36.2 s (best) end to end. Calls and lookups counted are
everything enqueued in the host window, and the measured
time covers executing all of it — the throughputs are true
sustained rates for the combined workload, but the window is
drain-inclusive, not an 8.0 s steady-state slice. The v1
windows used the identical counting method (its host syncs
simply kept the backlog near zero).

## Mixed grid (v2 bursts interleaved, same stream)

1,802,240 v2 lookups were interleaved between the timed GEMM
calls — the same count as the v1 run. Exact grid, N=K=4096,
default vs best candidate (TFLOPS):

| M | Baseline (no CRSM) | Mixed (CRSM v2 active) |
|---|---|---|
| 640 | 56.0 / 89.2 (1.59x) | 61.8 / 102.0 (1.65x) |
| 768 | 58.4 / 92.4 (1.58x) | 64.4 / 109.1 (1.69x) |
| 896 | 61.1 / 97.2 (1.59x) | 65.9 / 112.9 (1.71x) |
| 1024 | 60.6 / 106.1 (1.75x) | 64.5 / 120.1 (1.86x) |
| 2048 | 119.1 / 118.8 (1.00x) | 127.4 / 130.6 (1.02x) |

Best solutions this run: 132086 / 132069 / 132039 / 132076 /
132076 — the 132xxx class, same as the earlier ROCm 10.3
runs (the exact winner varies slightly between sweeps).

**The pick gap is again unchanged by CRSM** (mixed 1.65–1.86x
in the band vs baseline 1.58–1.75x this run; tonight's clean
hot run read 1.72–1.95x). Same caveat as the v1 report: the
mixed phase reads higher in absolute TF for *both* picks
because the constant resolver traffic holds boost clocks —
the clean claims are the gap comparison and the concurrent
window above.

## Correctness @1024 (GEMM, signed inputs)

Baseline and mixed conditions, both picks: **0 raw uint16
mismatches, 0 nonzero-only mismatches, 0.0 max diff vs the
CPU FP32 reference.** Bit-identical, same as without CRSM.

## Bottom line

- The v1 concurrent collapse was a code-shape artifact, and
  it is fixed: GEMM throughput under true concurrency went
  from 19.4 → 67.5 TF (default) and 17.3 → 88.7 TF (best).
- The resolver itself is 17.1× faster alone (83.4M vs
  4.88M lookups/s at batch 8,192), gate-clean at 300/300
  with 8192/8192 agreement against v1.
- Nothing about the #16604 finding changes: the mis-pick
  costs the same 1.6–1.9× in the band whether or not CRSM
  is resident and resolving alongside.
