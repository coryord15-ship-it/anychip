# AnyChip wave 4 — #17 Tile-boundary cliffs (Dec 31, 2026)

**Verdict: RAN / CLEAN NEGATIVE — no tile-boundary cliff exists in the hipBLASLt pick on the 9070 XT at any swept edge.** Raw: PC ~/wave4-results-g1/results.jsonl (mode 34 sweeps, stock ROCm 7.2.4, RX 9070 XT, TENSILE_AUTO_GSU_ALGO=1).

## Method
Pick time vs best-of-heuristic time across the classic tile edges, three axes:
- M-sweep: bf16/fp16 NN, N=128, K=4096, M ∈ {60…260} stepping across 63/64/65, 127/128/129, 255/256/257.
- K-sweep: bf16 NT 128×128, K ∈ {4088…16392} across 4096/8192/16384.
- N-sweep: bf16 TN across the same edges.

## Result
- Pick/best ratio stays ~1.00–1.15 on every axis, at and between edges. K-sweep ratio is 1.00 at 4095/4096/4097 exactly; the absolute steps at K=8192/16384 are work-proportional (twice the K, twice the time), not pick defects.
- The one absolute step, M 256→257 (11.6 → 17.8 µs), slows the pick AND the best by the same factor — a shape-size effect at launch-bound sizes, not a boundary pick failure.

## Scope honesty
These are small, launch-bound shapes (the regime where a cliff would live). Nothing here contradicts #34/#37: the pick's failures are shape-specific worst picks and workspace/batch flips, not tile-edge cliffs. The cliff hypothesis is dead; the pick's real failure modes are the ones already on file.
