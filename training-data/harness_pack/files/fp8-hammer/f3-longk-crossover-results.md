# F3 — Long-K crossover, FP8 vs BF16: results (Dec 31, 2026)

114 cells executed (78 coarse + 36 refinement; each cell also timed
BF16 at the same shape — 57 BF16 legs). NT orientation, hipBLASLt,
best-of-8-timed rates both sides. Raw: PC `~/fp8-hammer/results/
f3_coarse.jsonl` + `f3_refine.jsonl`.

## Verdict: there is no long-K crossover. The flip lives at short/mid K.

The wave-4 #8 endpoints (FP8 104 TF vs BF16 133 TF at long K) do **not**
reproduce on this lane: at every geometry, FP8's advantage *grows* with
K — at 128×128 it reaches **6.0× at K=524288** (63.7 vs 10.6 TF) and
5.6× at K=1048576. If a long-K flip exists on gfx1201, it is not on the
hipBLASLt NT path up to K=1M.

What the ladder + refinement actually found is a **mid-K valley**,
geometry-dependent:

| geometry | valley | depth | crosses 1.0 |
|---|---|---|---|
| 128×128 | parity band K ≤ ~3072 (0.97–1.00) | ~0.97 | K ≈ 3072 |
| 256×256 | K ≈ 2048 | **0.80×** (both formats) | between 4096 and 8192 |
| 512×512 | K ≈ 4096–5120 | 0.96–0.99 | K ≈ 6144 |
| 1024×256 | none seen (FP8 ≥ 1.04 everywhere, rising to ~1.2) | — | — |

Full coarse ladders (FP8/BF16 best-rate ratio): 128×128 rises
0.98 → 1.13 (K=4096) → 1.95 (16384) → 3.02 (65536) → 6.04 (524288);
512×512 sits at 1.01–1.29 with the shallow dip above; 1024×256 at
1.03–1.31.

## Reconciliation with wave-4 #8

#8's pair (104 vs 133 TF, ratio 0.78) matches the *depth* of the
256×256 valley (0.80) almost exactly. The honest synthesis: the FP8-
below-BF16 phenomenon is real but it is a **small-geometry mid-K
valley**, not a long-K collapse — at the shapes and lane #8 sampled, it
presented as "FP8 loses at long K." The GitHub-draft version of this
claim should be the valley map above (exact geometries, exact K,
both formats), not the long-K framing. Draft material updated
accordingly in the campaign verdicts file.
