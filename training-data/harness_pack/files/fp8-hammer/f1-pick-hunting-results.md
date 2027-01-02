# F1 — FP8 pick hunting: results (Dec 31, 2026)

480/480 cells executed, 0 error cells, 0 driver losses. Raw records:
PC `~/fp8-hammer/results/f1.jsonl`. Protocol: heuristic candidates
(request 16), top 8 timed, pick and best both FP64-checked over stored
inputs (dyadic fill; sampled checks on large shapes, disclosed per cell).

## Head question: does the 17× worst-pick species bite FP8?

**No — not at that size, not in this grid.** The worst FP8 pick measured
is **6.01×** (e5m2, TT, 1×6656×4096 — a Glimmer decode-row shape: pick
index 1274 at 0.1198 ms vs best-of-8 index 1403 at 0.0199 ms). The FP16/
BF16 species from wave-2 #34 (17.1×, tiny-output long-K) does not
reproduce in FP8: the long-K tiny cells here top out at ~2.3×.

What FP8 has instead is a **TT-orientation species**: TT carries the
worst mean ratio in both formats (e4m3 1.390, e5m2 1.524) and 16 of the
27 cells above 2×. Decode rows (M=1) dominate the worst list.

## Numbers

- Worst 5: e5m2 TT 1×6656×4096 **6.013×**; e5m2 TT 1×4096×6656 4.810×;
  e5m2 TT 1×256×6656 4.407×; e4m3 TT 1×256×6656 3.348×; e4m3 TT
  512×4096×6656 3.298×.
- Ratio > 2×: 27/480 cells (e4m3 13, e5m2 14). > 5×: 1/480. > 1.5×:
  84/480.
- Mean ratio by fmt × orientation: e4m3 NN 1.207 / NT 1.181 / TN 1.186 /
  TT 1.390; e5m2 NN 1.201 / NT 1.176 / TN 1.186 / TT 1.524.
- The heuristic pick is the best of the timed 8 in only 128/480 cells
  (27%). Best-of-8 sits at rank 5–7 in 136/480 cells — the value is deep
  in the returned list, same disease as #34/#46, milder fever.
- Correctness: **every pick and every best was exactly right** — rel-L2
  0.0 on all 480 cells under the dyadic fill (the house dyadic-exactness
  regime: any deviation would have stood out; none occurred). No wrong
  kernels, no hangs in this family.
- Candidate counts: 16 returned for 428 cells; a minority return fewer
  (3–7) — concentrated in the extreme long-K tiny shapes.

Caveat (house standard): ratios are vs best-of-8-timed of the 16
returned candidates, not an exhaustive kernel search — same protocol
and same caveat as waves 2–4.
