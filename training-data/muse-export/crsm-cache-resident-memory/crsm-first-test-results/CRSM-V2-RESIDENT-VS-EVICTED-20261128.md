# CRSM v2: Resident vs Evicted -- the cache trick's true worth

**Date:** Sat Nov 28, 2026 (evening)
**Card:** RX 9070 XT (gfx1201), torch 2.16.0a0+rocm10.3, HIP 7.18
**Question (Cory's closing A/B):** same v2 resolver, same store,
same queries -- does keeping the 36.1 MB hot tier resident in
the 64 MB Infinity Cache actually beat the identical code with
the tier evicted to DRAM before every batch?

## Headline ratios (resident / evicted, lookups per second)

| Batch | Ratio | Basis |
|---|---|---|
| **8,192** | **~1.1-1.4x** | Two sustained-stream runs: 1.395x and 1.125x |
| **200,000** | **~1.00x** | Two method-matched runs: 1.000x and 0.973x |

Plainly: **the residency trick is worth something real at
small batch (roughly +10-40%) and nothing measurable at
production batch (200k).** At 200k the batch touches nearly
every edge slot anyway, so an evicted tier re-warms itself in
the first fraction of the batch, and the resolver's traffic is
dominated by its own workspace streaming (~250 MB per batch),
which no 64 MB cache was ever going to hold.

## The arms

- **RESIDENT:** batches run back to back in a rotating stream;
  the tier stays in the Infinity Cache between batches.
- **EVICTED:** the cache-defeat flood from the cold GEMM work
  (768 MB of copy traffic through the 64 MB cache) runs before
  every timed batch, so the tier starts in DRAM every time.
  Same code, same VRAM, same queries -- only the starting
  cache state differs.
- Store in every run: 200,000 concepts / 479,343 meanings /
  3,834,744 edges, hot tier 36.1 MB (the job-032 store, seed
  20261128). Resolver gate before timing in every run:
  **300/300 vs the CPU reference.**

## Sanity: eviction never changes an answer

In every run, full-batch outputs were compared resident vs
evicted: best_m identical **8192/8192** and **200000/200000**,
best_score max abs diff **0.0**. Eviction costs time only;
it never touches correctness.

## Run-by-run record (what is trusted, what is not, and why)

This took five runs. Three measurement failures were caught
and are recorded here rather than averaged over.

### Batch 200,000 -- settled, ratio ~1.00x

| Run | Resident | Evicted | Ratio | Method |
|---|---|---|---|---|
| 1 | 2.2300 ms (89.69M/s) | 2.2306 ms (89.66M/s) | 1.000x | Single timed calls, 11 reps/arm, ABBA |
| 2 | 2.2990 ms (87.00M/s) | 2.2364 ms (89.43M/s) | 0.973x | Queue-fed sequences, 22 reps/arm, ABBA |
| 4 (evicted arm only) | -- | 2.2993 ms (86.98M/s) | -- | Sustained stream, bounded enqueue |

Runs 1 and 2 used different timing methods and agree to ~3%:
residency is worth nothing at this size. Run 4's evicted arm
(600 samples) corroborates the evicted rate a third time.

**Discarded:** run 4's resident event samples. They contain
physically impossible values (0.0005 ms for a batch that takes
~2.3 ms; a repeating tiny/huge multimodal pattern locked to
the sync-chunk period). Dense in-stream event sampling in
long queues is unreliable on this stack; run 4's resident
median (a spurious 2.172x) is a measurement failure, not a
result. Run 3's 200k phase died silently mid-blocks
(unbounded host enqueue-ahead; process gone, no traceback) --
no 200k numbers were taken from it.

### Batch 8,192 -- ratio ~1.1-1.4x, method-sensitive

| Run | Resident | Evicted | Ratio | Verdict |
|---|---|---|---|---|
| 3 | 0.0629 ms (130.2M/s) | 0.0878 ms (93.3M/s) | 1.395x | Sustained streams, event-sampled; raw samples lost when the job died in its 200k phase |
| 5 | 0.0734 ms (111.6M/s) | 0.0826 ms (99.2M/s) | 1.125x | Run-3 design replicated with full sample audit |
| 1 | 0.1617 ms (50.7M/s) | 0.1133 ms (72.3M/s) | 0.701x | **Discarded:** resident arm timed right after a host sync (launch latency in the bracket), evicted arm queue-fed -- mismatched methods |
| 2 | 0.1710 ms (47.9M/s) | 0.1047 ms (78.2M/s) | 0.612x | **Discarded:** ~2 ms micro-sequences; the resident arm's times track GPU clock sag, not cache state |

Run 5's audit (the reason it exists): of 14,049 resident
samples, 502 (3.6%) were below 0.02 ms and 387 above 1 ms;
of 111,409 evicted samples, 557 (0.5%) below 0.02 ms, 1,114
above 1 ms, and the minimum sample was **-4.56 ms** -- a
negative elapsed time, proof that event glitches do occur
under deep queues on this stack. They are rare enough that
the medians do not move (median with vs without flagged
samples: 0.0733 vs 0.0734 resident; 0.0833 vs 0.0826
evicted). Both sustained runs put the evicted arm at
0.083-0.088 ms; the resident arm reads 0.063-0.073 ms. The
effect is real; its exact size at this batch is 1.1-1.4x,
not a single crisp number, because small-batch timing on
this card is weather (clocks, launch feed) as much as signal.

Reference points: the v2 concurrent run measured the resident
resolver alone at 83,363,106 lookups/s (0.012 ms/1k) at batch
8192 and 0.013 ms/1k at batch 200k, wall-clock sustained.
Run 5's resident wall rate: 94,149,127/s. Same family, session
variance aside.

## Honesty notes

- **An evicted batch re-warms the tier as it runs.** There is
  no switch that turns the Infinity Cache off; the evicted arm
  measures a cold *start*, not a cache-free run. At 200k the
  batch touches ~3.84M edge slots (essentially the whole
  tier), so the re-warm is nearly total within one batch --
  this is part of why the 200k ratio is 1.0, and it is a
  property of the workload, not a flaw in the test. The ratio
  at either size is therefore exactly "the value of starting
  warm," which is the only residency claim CRSM ever made.
- **The resolver's speed is not mainly a cache story.** Even
  evicted, v2 runs at ~89M lookups/s (200k) and ~99M/s
  (8192, event-sampled). The 17x v1->v2 win came from removing
  host syncs (the dense fixed-shape walk), not from cache
  residency. Residency is a small-batch bonus on top.
- Every job also carried the known Joe Link v1.0 "failed"
  label (Dropbox meta-lock bug); all payloads exited 0 and
  printed their completion markers.

## Files

- Payloads: `~/workspace/joe-link/crsm-v2-ab.py` (run 1),
  `crsm-v2-ab2.py` (run 2), `crsm-v2-ab3.py` (run 3),
  `crsm-v2-ab4.py` (run 4), `crsm-v2-ab5.py` (run 5)
- Jobs: `20261128-205005-crsm-v2-resident-vs-evicted`,
  `20261128-205239-crsm-v2-resident-vs-evicted-run2`,
  `20261128-205539-crsm-v2-resident-vs-evicted-run3`,
  `20261128-210611-crsm-v2-resident-vs-evicted-run4`,
  `20261128-210919-crsm-v2-resident-vs-evicted-run5`
- Prior report: `CRSM-V2-CONCURRENT-20261128.md`
