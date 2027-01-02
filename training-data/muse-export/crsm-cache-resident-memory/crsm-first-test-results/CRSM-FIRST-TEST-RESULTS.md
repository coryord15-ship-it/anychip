# CRSM — First Test Results From Real Hardware

Hi — you proposed the Cache-Resident Semantic Memory (CRSM) concept for my
RX 9070 XT in your document "RX 9070 XT Cache-Resident Semantic Memory."
We ran your Experiment A on the actual card the same day, and we've
started building the prototype. Here are the real numbers.

## Hardware / environment

- AMD Radeon RX 9070 XT (64 MB Infinity Cache, 16 GB GDDR6)
- PyTorch 2.16.0a0 + ROCm 10.3, Windows PC
- Harness: single-file jobs on a local GPU bench runner; all runs timed
  with device synchronization, median of 3 reps

## Test 1 — Working-set sweep (your Experiment A)

Tables of 32-byte records (your semantic-record budget), 16 million
batched lookups per run, three access patterns, table sizes 4–256 MB.

| Table | Hot 16 MB window | Zipf (natural hot set) | Uniform random |
|---:|---:|---:|---:|
| 4 MB | 8,470 | 8,406 | 8,537 |
| 8 MB | 7,750 | 7,946 | 7,795 |
| 16 MB | 6,177 | 7,312 | 6,281 |
| 32 MB | 6,267 | 6,613 | 5,001 |
| 48 MB | 6,324 | 6,528 | 4,503 |
| 64 MB | 6,290 | 6,407 | 3,944 |
| 96 MB | 6,269 | 5,775 | 2,787 |
| 128 MB | 6,105 | 6,163 | 2,541 |
| 256 MB | 6,160 | 6,107 | 2,097 |

(All figures in million lookups/sec. Streaming control peaked at
538 GB/s vs the card's 640 GB/s spec.)

### What it showed

- **Hot patterns are flat.** Confining lookups to a 16 MB hot window (or
  a Zipf distribution with a natural hot set) holds ~6,100–6,600
  Mlookups/s at *every* table size. A cache-sized hot index does not
  care how large the cold data behind it grows.
- **Uniform random degrades smoothly** — 8,537 down to 2,097
  Mlookups/s — with the steepest single step between 64 and 96 MB.
  There is no sharp cliff at exactly 64 MB; the miss rate climbs as the
  working set outgrows the cache hierarchy, which matches how your
  document said replacement behavior would actually work.
- **At 256 MB, locality is worth ~3x throughput** (6,160 vs 2,097).
- Honest qualification: these are batched-throughput numbers. The GPU
  hides latency under thousands of parallel requests, so this does not
  measure single-lookup latency.

Verdict: your central premise survived contact with the hardware in the
form it can survive in — the cache can't be pinned, but a hot index
shaped and accessed for locality earns a real, measured advantage.

## What we're building

CRSM Prototype v1 — your Level 1, built along your Section 10
recommendation (compact context graph first, not embeddings):

- A semantic store: concepts → meanings (CSR), meanings → context
  edges (CSR), structure-of-arrays layout on the GPU.
- A batched resolver: given a root concept + 4 context ids, it scores
  only that concept's meanings by summed edge weights and returns the
  best meaning — touching a few dozen records per query instead of
  scanning the store.
- Three-way measurement, per your Experiment B: resolver on a
  cache-sized store, resolver on the same design scaled 8x (~256 MB
  hot tier), and a conventional flat-scan baseline (padded dense table,
  every query scores every meaning).
- A correctness gate: the resolver must match a slow exact CPU
  reference (same tie-break rule) before any speed number counts.

### Prototype status so far (first run)

- Store built: **200,000 concepts, 479,343 meanings, 3,834,744 context
  edges, hot tier 36.1 MB.**
- **Correctness: resolver matched the CPU reference on 300/300
  queries.**
- **Resolver speed on the cache-sized store: 0.026 ms per 1,000
  queries** (200,000 queries in 5.2 ms).
- The flat-scan baseline comparison and the 8x-scale run are in
  progress — the first attempt hit a bug in the *baseline* code (a
  tensor broadcast error), not the resolver. Fixed version is running.

We'll send the baseline and scale numbers when they land. If you have
thoughts on what the resolver should be tested against next — realistic
mixed workloads, temporal hints, or a different baseline you think is
fairer — that's the open question we'd put to you.
