# CRSM v3: The Cache-Shaped Layout -- Build It, Gate It, Rerun

**Date:** Sat Nov 28, 2026 (evening)
**Card:** RX 9070 XT (gfx1201), torch 2.16.0a0+rocm10.3, HIP 7.18
**The idea (Cory's):** tonight's resident-vs-evicted A/B was run
on a store that was never arranged *for* the cache -- the
job-032 store's edge targets are Zipf draws over a random
permutation, so the popular core is scattered through ID
space and a lookup's neighborhood spans the whole tier.
Redo the store's arrangement so the cache can string a
lookup's neighborhood together, then rerun. Does residency
become worth more than the ~1.00x @200k / ~1.1-1.4x @8192
measured on the original layout?

## Verdict, plainly

**No. Arranging the store for the cache did not make
residency worth more -- at either batch size, in the mixed
grid, or in resolver throughput.** Same session, same
queries, both layouts:

| Measure | Original layout | BFS cache-shaped layout |
|---|---|---|
| A/B ratio @ 8,192 | **1.363x** | **1.363x** |
| A/B ratio @ 200,000 | 0.985x | 0.977x |
| Resolver alone @ 8,192 | 84,295,926 /s | 84,070,229 /s |
| Resolver alone @ 200k | 0.013 ms/1k | 0.013 ms/1k |
| Mixed-grid gap, band M | (v2 run) 1.74-1.93x | 1.66-1.82x |

The 8192 ratio is identical to three decimals. The reorder
is proven bit-exact (below), so this null is not an
implementation artifact: the reordered resolver is provably
the same machine answering the same questions, and the cache
values its residency exactly as much as before -- a little
at small batch, nothing at production batch.

## The gate (passed before any timing, both jobs)

The reordering is a **pure permutation**: concepts renumbered
in BFS order over the concept graph (seeds = most-referenced
concepts first, neighbors pulled in by descending reference
count), meanings moved with their concepts keeping their
relative order inside each concept, edges keeping their
order and weights inside each meaning, targets remapped.
Because within-concept meaning order and within-meaning edge
order are preserved, every float sum the resolver computes
runs over an identical sequence and every tie-break resolves
identically -- so the gate could demand bit-exactness, and
got it:

- New resolver vs CPU reference on the new store: **300/300**
- New vs original resolver on 8,192 fresh queries, answers
  inverse-mapped through the permutation: **8192/8192**,
  best-score max abs diff **0.0**, exact-score fraction 1.0
- Content asserts in the builder: weight multiset identical,
  remapped-target multiset identical, hot tier 36.1 MB in
  both layouts (200,000 concepts / 479,343 meanings /
  3,834,744 edges)

## Scatter metrics: the vanity metrics move, the physical one doesn't

Three orderings measured (the third is a barycenter
refinement of the BFS order -- 8 passes of "move each concept
toward the mean position of its graph neighbors," the
standard linear-arrangement heuristic; CPU-only, metrics
only, for reasons stated below):

| Metric | Original | BFS | Barycenter |
|---|---|---|---|
| M1 mean \|root-target\|, walk refs | 62,891 | 87,607 | 97,009 |
| M1 mean \|src-target\|, all edges | 62,873 | 87,965 | 97,231 |
| M2 mean neighborhood span / query | 167,098 | 137,449 | 151,465 |
| M4b walk refs within +-4096 IDs | 4.10% | 2.97% | 2.51% |
| M4a span of 4,096 most-referenced | 199,942 | 99,817 | 42,513 |
| **M3 distinct 128B lines, batch 8192** | **35,432** | **35,442** | **35,298** |
| **M3 footprint, batch 8192** | **4.54 MB** | **4.54 MB** | **4.52 MB** |
| **M3 distinct lines, batch 200k** | **252,492** | **252,309** | **252,518** |
| **M3 footprint, batch 200k** | **32.32 MB** | **32.30 MB** | **32.32 MB** |

Read this table carefully, because it is the whole finding:

- **M4a does exactly what Cory asked for.** The hot core gets
  strung together: the 4,096 most-referenced concepts go from
  spanning the entire 200k ID space to a 99,817-wide band
  (BFS) to a 42,513-wide knot (barycenter).
- **M1 gets steadily *worse* as the core gets tighter**
  (62,891 -> 87,607 -> 97,009). This is not a bug; it is the
  geometry of a hub graph with uniform query roots. References
  point overwhelmingly at the core. In the original layout the
  core is smeared uniformly, so a typical root sits ~C/3 from
  a typical target. Concentrate the core anywhere and the
  uniformly spread roots that reference it are, on average,
  *farther* from it. "Stringing it together" and "keeping
  references short" are opposing goals for this graph shape.
- **M3 -- the only metric the hardware can feel -- does not
  move at all** (35.4k lines @8192 in all three orderings,
  +-0.4%; 252k lines @200k). A batch of uniform-random roots
  touches a uniform-random sample of meaning blocks under
  *any* labeling of the concepts. The set of cache lines a
  batch reads is a combinatorial invariant of the query
  distribution, not of the arrangement.

That is why the A/B could not move: residency pays for
starting warm on the lines the batch is about to read, and
the reorder changed neither which lines those are nor how
many of them there are.

There is a second, deeper reason, specific to this resolver:
**the walk never follows the strings.** A lookup reads its
root's own meaning block and *compares* the edge targets
against the query context -- the targets are leaf IDs, never
dereferenced. The neighborhood M2/M4 describe exists in the
data, but no memory traffic ever traverses it, so arranging
it cannot help. A layout could only pay off for a walk that
actually dereferences its targets (multi-hop), or for a
query stream whose roots themselves arrive with locality.
Neither is this workload. (Test 4 already closed the
multi-hop semantic-graph claim on quality grounds: counting
beats navigating, F1 0.5991 vs 0.2646.)

## A/B detail (job 1, one session, same query batches)

Protocol identical to the trusted arms of the first A/B:
8192 = run-5 sustained blocks, ABBA, audited event samples
(clean window 0.02-1.0 ms); 200k = runs 1/2 single timed
calls, 11 reps per arm, ABBA. The new layout's batches are
the permutation images of the original's. Sanity in both
layouts: eviction never changed an answer (best_m identical
8192/8192 and 200000/200000, score diff 0.0).

### Batch 8,192

| Layout | Resident | Evicted | Ratio |
|---|---|---|---|
| Original | 0.0644 ms (127,204,969/s) | 0.0878 ms (93,302,961/s) | **1.363x** |
| BFS reordered | 0.0642 ms (127,601,246/s) | 0.0875 ms (93,622,857/s) | **1.363x** |

Audits: original resident n=14,259 (8 below window, 2 above),
evicted n=112,393 (527 below, 51 above); reordered resident
n=14,262 (9 below, 10 above), evicted n=111,162 (625 below --
including another negative elapsed sample, -0.1862 ms -- 80
above). Medians with and without flagged samples agree, as
before. Resident wall rates: 92,969,166/s original,
93,284,745/s reordered.

### Batch 200,000

| Layout | Resident | Evicted | Ratio |
|---|---|---|---|
| Original | 2.2697 ms (88,117,372/s) | 2.2365 ms (89,425,442/s) | 0.985x |
| BFS reordered | 2.2641 ms (88,335,321/s) | 2.2120 ms (90,415,913/s) | 0.977x |

All 11 samples per arm inside the audit window in both
layouts. Both layouts sit on the ~1.00x of the first A/B's
two method-matched runs (1.000x, 0.973x).

## Mixed grid on the new layout (job 2)

v2 harness condition, bursts (2 x 8,192 lookups) from the
**reordered** store interleaved before every timed GEMM
call; 1,802,240 lookups inside the grid. Gate re-verified
in-job before the grid (300/300, 8192/8192, diff 0.0).

| M | Baseline def/best (TF) | Baseline gap | Mixed def/best (TF) | Mixed gap |
|---|---|---|---|---|
| 640 | 56.3 / 87.4 | 1.55x | 61.2 / 101.4 | 1.66x |
| 768 | 59.8 / 95.8 | 1.60x | 66.4 / 110.6 | 1.66x |
| 896 | 61.2 / 100.1 | 1.64x | 66.1 / 114.4 | 1.73x |
| 1024 | 61.6 / 109.1 | 1.77x | 65.8 / 120.0 | 1.82x |
| 2048 | 121.5 / 123.3 | 1.01x | 128.6 / 132.1 | 1.03x |

Best solutions: 132078 (640), 132076 (768/1024/2048),
132058 (896) -- the same 132xxx family as every run tonight.
Correctness @1024, baseline and mixed: 0 raw mismatches, 0
nonzero-only, 0.0 max diff vs the CPU FP32 reference, both
picks.

Against the original layout's mixed run (CRSM v2: gaps
1.74-1.93x mixed vs 1.58-1.75x baseline), the new layout's
mixed gaps (1.66-1.82x vs 1.55-1.77x baseline) are the same
picture inside session noise -- including the familiar
pattern of both picks reading faster in the mixed phase
(resolver traffic holding clocks), which appears under both
layouts and is not a layout effect. **The #16604 mis-pick
costs what it costs, with CRSM resident in either
arrangement.**

## Honesty notes

- **No third A/B was run on the barycenter ordering, on
  purpose.** Its M3 line counts are identical to the other
  two orderings (35,298 @8192), and M3 is the only channel
  through which an arrangement could reach the A/B. Two
  layouts already produced ratios identical to three
  decimals; a third timing run would measure the same
  invariant a third time.
- **"Evicted" still means cold start, not cache-free.** An
  evicted batch re-warms the tier as it runs (at 200k it
  touches ~89.5% of the tier's lines in a single batch --
  see M3). The ratio is "the value of starting warm," the
  only residency claim CRSM ever made, under any layout.
- **Event glitches are real on this stack** (a -0.1862 ms
  sample tonight) and were audited out exactly as in the
  first A/B; medians do not move with or without them.
- Every job carried the known Joe Link v1.0 "failed" label
  (Dropbox meta-lock bug); all payloads exited 0 and printed
  their completion markers.
- One measurement note: job 2's baseline best-solution sweep
  picked sol 132078 at M=640 and 132058 at M=896 where the
  v2 run picked others in the same family; timings are
  within the family spread seen all night.

## Files

- Payloads: `~/workspace/joe-link/crsm-v3-layout.py` (phases
  1-4: metrics, permutation + gate, A/B both layouts),
  `~/workspace/joe-link/crsm-v3-grid.py` (gate re-check,
  refined-order metrics, baseline + mixed grid)
- Jobs: `20261128-212326-crsm-v3-layout`,
  `20261128-213155-crsm-v3-grid`
- Prior reports: `CRSM-V2-RESIDENT-VS-EVICTED-20261128.md`,
  `CRSM-V2-CONCURRENT-20261128.md`
