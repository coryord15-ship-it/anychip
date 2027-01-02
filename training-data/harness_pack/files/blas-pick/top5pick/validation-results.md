# top5pick validation — 47-shape #46 panel (Dec 31, 2026)

Tool run: PC job **20261231-155441-top5pick-build-validate** (build + smoke +
full panel run + scoring, one serialized job), analysis jobs
**20261231-161231-top5pick-fetch-scores** and **20261231-161252-top5pick-withinrun**.
Environment: stock ROCm 7.2.4, RX 9070 XT selected by name,
TENSILE_AUTO_GSU_ALGO=1. Raw tool output: PC `~/top5pick/validation.jsonl`;
per-shape scores: PC `~/top5pick/scores47.json`.

## Headline

- **34/47** shapes: the tool's top-5 selection lands within 5% of the
  recorded true best (best over all 16 candidates in the G1 p46 rows,
  PC `~/wave4-results-g1/results.jsonl`).
- **Correctness: 0 failures / 47** — the heuristic pick and the tool's
  chosen candidate both check clean vs the FP64 reference on every shape
  (BF16 rel-L2 0.0007–0.0017; FP16/FP32 exactly 0 under the harness's
  dyadic inputs — the known #35 caveat, same protocol as the harness).
- Target was reproducing wave 4's 44/47. **Not reproduced as a cross-run
  score, and the gap is accounted for below — no miss is rounded into a
  pass.** Wave 4's 44/47 was a within-run figure (best-of-5 vs best-of-16
  from the same timings); recomputed from the G1 rows in this
  follow-through it is exact (W=5 → 44/47, W=8 → 46/47). The tool is
  scored across runs against G1's single-run reference numbers, which is
  a harder test.

## The 13 misses, by cause

### A. Structural — true best outside the heuristic top-5 (3 shapes; the same 3 that miss within-run in wave 4's own accounting)

| shape | recorded best | heuristic rank of best | tool best | ratio vs recorded best |
|---|---|---|---|---|
| bf16 NT 512×512×4096 | idx 4351, 0.023168 ms | 7 | idx 4331, 0.032213 ms | 1.390 |
| fp16 NN 64×64×65536 | idx 10832, 0.022604 ms | 7 | idx 10854, 0.030051 ms | 1.329 |
| fp32 TN 4096×1×4096 | idx 14102, 0.080088 ms | 15 | idx 14112, 0.108186 ms | 1.351 |

### B. Margin shape — passed within-run on the 5% margin, failed across runs (1 shape)

| shape | recorded best | rank | tool best | ratio |
|---|---|---|---|---|
| fp32 TN 512×128×4096 | idx 14112, 0.048363 ms | 15 | idx 14068 (the pick), 0.053198 ms | 1.100 |

In G1's own timings the best of the first 5 for this shape sits within 5%
of the rank-15 best; in the tool's run its top-5 best measured 10% above
the recorded true best (drift on a ~50 µs kernel plus the margin gone).

### C. Cross-run timing drift — tool chose the recorded-best index itself, measured it slower than G1 did (9 shapes)

| shape | chosen = recorded best idx | tool ms | recorded ms | ratio | pick drift (tool/G1, same kernel) |
|---|---|---|---|---|---|
| fp16 NN 100×100×65536 | 10854 | 0.054016 | 0.049421 | 1.093 | 1.049 |
| bf16 NN 1×1×16384 | 4376 | 0.122932 | 0.103105 | 1.192 | 1.192 |
| bf16 NN 32×32×65536 | 4379 | 0.017931 | 0.016002 | 1.121 | 1.121 |
| bf16 NT 256×256×512 | 4355 | 0.007430 | 0.006141 | 1.210 | 1.210 |
| bf16 NT 2048×4096×512 | 4349 | 0.089683 | 0.075854 | 1.182 | 1.182 |
| fp16 NN 1×4096×512 | 10831 (only candidate) | 0.010932 | 0.009258 | 1.181 | 1.181 |
| fp16 NN 128×128×512 | 10835 | 0.005738 | 0.005032 | 1.140 | 1.140 |
| fp16 NN 1024×1024×512 | 10861 | 0.014494 | 0.012253 | 1.183 | 1.186 |
| fp32 TN 128×128×16384 | 14086 | 0.092210 | 0.075774 | 1.217 | 1.217 |

Every one of these is a short kernel (5–123 µs), where the timing
protocol's median-of-3 still moves run to run. The selection was right —
in most cases the pick drift on the *same* kernel equals the miss ratio
almost exactly, i.e. the whole run-to-run delta is measurement/clock
variance, not a different choice. Median pick drift across all 47 shapes
is 1.003 (min 0.551, max 1.217): no systematic slowdown of the tool run.

## Also observed

- On several shapes the tool's fresh timings *beat* the recorded numbers
  (e.g. bf16 NT 100×4096×4096: tool best 0.041120 ms vs recorded best
  0.045781 ms, ratio 0.898) — drift cuts both ways, consistent with
  variance rather than bias.
- Candidate order: the tool's chosen indices and ranks are consistent
  with the G1 run's heuristic order wherever the two runs can be compared
  (spot-verified in the raw outputs; the recorded-best indices' membership
  in the tool's top-5 was checked for every shape in the scoring job).
  No candidate-order difference was observed. The rank-7/15 structural
  misses are a property of the heuristic's ranking in both runs.
