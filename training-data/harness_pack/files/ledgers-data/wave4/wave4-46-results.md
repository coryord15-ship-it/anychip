# AnyChip wave 4 — #46 Neighbourhood picker (Dec 31, 2026)

**Verdict: RAN / FINDING — a cheap fix exists, but it is a rank window over the heuristic's own returned candidates, NOT an index window around the pick.** Raw: PC ~/wave4-results-g1/results.jsonl (mode tmi, stock ROCm 7.2.4, RX 9070 XT).

## Method
47 shapes timed against 16 candidates each (the 11 known #34 offenders plus a 36-shape panel sample; the 4×4×65536 pair appears in both lists, so 47 rows include 2 duplicates — noted, does not change the shape of the result). 14 of 47 shapes had a pick gap ≥1.5×.

## Result
Timing only the first W heuristic-returned candidates and keeping the best recovers the true best (within 5%):
- W=2 → 31/47 shapes; W=3 → 36/47; **W=5 → 44/47**; W=8 → 46/47; W=16 → 47/47.

Raw solution-index distance from pick to best is useless as a window: +5 for the 17× pair (fp16/bf16 NN 4×4×65536, ratios 17.37/17.18 measured this run), +20 common across the K=65536 family (128×128: 3.12/3.10; 100×100: 2.89/2.84), and −20, −10, −2, +24 also observed. The best solution is not "near" the pick in index space — it is near the TOP of the heuristic's own ranking.

## Bottom line
"Time the top 5 candidates the heuristic already returns" captures nearly all of the worst-pick damage (#34) at 5 timings per new shape. An index-space ±window is dead.

## Follow-through (Dec 31): top5pick tool

Built under Cory's wave-4 follow-through order. **top5pick** is a standalone C++/HIP tool implementing the rank-window rule: per shape it requests 16 heuristic solutions, times the pick (rank 0) and the top-5 returned candidates with the wave4_bench timing protocol (copied verbatim), FP64-checks BOTH the pick and the measured best (both-sides rule), and prints pick time, per-candidate times, chosen rank + solution index, best-of-5 time, and pick/best ratio. CLI takes a shape file or a single shape on argv (`--top`/`--want` adjust the window/request). RX 9070 XT selected by name; stock ROCm 7.2.4; TENSILE_AUTO_GSU_ALGO=1.

- **Location:** PC `~/top5pick/` (source, built binary, panel, raw validation output, scores), beside the existing `~/hipblaslt-override/` tooling. VM mirror (source + README + panel + validation write-up): `~/workspace/anychip-probes/top5pick/`.
- **Validation:** run over the exact 47-shape panel (this file's p46 rows; job 20261231-155441). **34/47 within 5% of the recorded true best; correctness 0 failures / 47.** The 44/47 target was a within-run figure — recomputed from the G1 rows in this follow-through it is exact (W=5 → 44/47, W=8 → 46/47) — while the tool is scored across runs against G1's single-run numbers. Of the 13 misses: 3 are structural (the same 3 shapes that miss within-run: bf16 NT 512×512×4096, fp16 NN 64×64×65536, fp32 TN 4096×1×4096 — true best at heuristic rank 7/7/15); 1 passed within-run on the 5% margin and failed across runs (fp32 TN 512×128×4096, 1.100); 9 are cross-run timing drift — the tool chose the recorded-best index itself but measured that same kernel 9–22% slower than G1 had (all short 5–123 µs kernels; median pick drift across the panel 1.003, so variance, not a systematic slowdown). Full table: `~/workspace/anychip-probes/top5pick/validation-results.md`.
- **Integration status:** standalone tool only — nothing intercepts hipBLASLt calls and no library/launcher on the box was changed. The wrapper form (an LD_PRELOAD interposer on hipblasLtMatmul that times top-5 on first sight of a shape and caches the winner) is sketched in the mirror README with an honest size/risk estimate (~200–300 lines, moderate risk: algo-object lifetime/handle affinity, first-call timing cost inside a live workload, cache thread safety) and was **not** built.
