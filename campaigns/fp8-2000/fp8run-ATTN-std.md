# FP8-2000 ATTN family — session-8 standard remainder (29 of 46 cells)

Vehicles: jobs/attn_std1.py (VM fixtures) + jobs/attn_std2.py (PC GPU:
determinism + decode timing). Several pre-written job notes were wrong
against their own measurements (#1294, #1300, #1323, #1339) and are corrected
here. 17 cells are annotated QUEUED for the model session (perplexity, token
flips, beam/speculative/RAG/grammar/multi-turn — they need a running model).

## Headlines

- **FP8 KV's decode benefit is not realised by the naive route — at any
  context length** (#1361/#1362, GPU timing): dequantising the FP8 cache to
  BF16 per step costs 2.3–2.4× the BF16-cache step time at T = 1k, 8k and 32k
  alike, because the dequant materialises a full BF16 copy (read FP8 + write
  BF16 + read BF16 > read BF16). The halved traffic only pays inside a fused
  dequant-in-kernel path, which this stack does not have (no FP8 SDPA,
  #1375). On this stack today, FP8 KV is a capacity feature, not a speed one.
- **Near-identical keys are FP8's worst case** (#1326): top-1 agreement
  collapses to 0.526 on repeated-token passages vs 0.940 on distinct keys.
  When ranking depends on sub-step score gaps, FP8 erases the ranking.
  Conversely exact copying with large gaps is perfectly robust (#1323:
  agreement 1.0), while semantic matching with noisy keys flips 10% — the
  deciding variable is gap size, not task type.
- **No FP8 needle cliff** (#1380): with marginal needles (strength 1.05–1.2),
  retrieval declines with context length identically in FP8 and exact
  arithmetic (differences ≤0.016, both directions, to T=16384). The decline
  belongs to the needle statistics, not the format.
- **Per-entry KV error is flat in every dimension probed**: context length
  (#1293: 0.033–0.039, no trend), position (#1294: 0.0133 vs 0.0135 first vs
  last quartile), sliding window (#1299: windowed ≈ full damage — expiring
  entries do not contain the error; new entries arrive with the same error).
  What varies is exposure and calibration, not the per-entry error.
- **Double quantisation stacks in quadrature** (#1376): FP8 KV (0.0340) +
  GGUF-style block-quantised weights (0.1007) combine to 0.1052 vs quadrature
  prediction 0.1063 — FP8 KV can sit under a block-quantised model without
  multiplicative stacking.

## Per-cell verdicts

- #1289 store-FP8/dequant-before-compute vs native FP8 compute: identical
  outputs by construction here — dequantised FP8 values are the only FP8
  compute inputs this stack has.
- #1300 hybrid models (corrected): windowed layers tolerate FP8 exactly as
  well as full layers (#1299), not better; the case for BF16 global layers
  rests on their read exposure, not on window arithmetic.
- #1301 residual stream: 8 chained attention blocks damage 0.0101 — less than
  one block's solo damage. The BF16 residual dilutes per-block error; growth
  is additive-class, not compounding.
- #1302 GQA: per-head damage is flat in group size (0.036/0.041/0.026 for
  G=1/4/8); the multiplication is in blast radius — one bad KV entry feeds G
  query heads.
- #1304 RoPE order: rotate-then-quantise 0.0200 vs quantise-then-rotate
  0.0212 — near-equal, slight edge to rotating first.
- #1318 shared prefix: six different suffixes inherit damages 0.016–0.020
  from the same quantised prefix — one error, perfectly correlated across
  every reusing request.
- #1319 chunked prefill: chunk-wise scales err 0.00153 vs global 0.00155 and
  show no boundary band (boundary positions match the average).
- #1322 head types: assembled from fast #1357 — sharp retrieval-style heads
  lose function first (damage vs entropy corr −0.94).
- #1324 system-prompt block: solo damage is position-flat (0.0077 first /
  0.0081 middle / 0.0097 last block). The system prompt's risk is exposure
  (every later query reads it), not per-entry error. (The fixture is
  non-causal; #1294's read-mass is flat here for the same reason — the
  causal exposure gradient is a deployment fact, not measured in these
  fixtures.)
- #1339 gates (corrected): gate saturation fraction is 0.0 in this fixture —
  FP8 gates do not stick or switch heads off; gated damage (0.0253) is
  slightly below ungated KV damage (0.0350).
- #1340 differential attention: damage 0.0402 vs single-map 0.0321 — the two
  maps' independent FP8 noises land on a subtracted, smaller signal; noise
  amplifies relatively, it does not cancel.
- #1347 determinism: the manual FP8 attention path is bitwise identical over
  50 repeats (1 hash) on gfx1201.
- #1349 cache splicing: no error band at the splice (boundary 0.00148 vs
  elsewhere 0.00149) when each segment keeps its own scale.
- #1364 asymmetric KV flip: none — assembled from fast #1363/#1320 (equal
  prefill/decode damage; the hurting side follows the outliers, not the phase).
- #1368 cheap probe: a 64-token probe ranks damage variants in the same order
  as 2048-token damage but underestimates the bad end (0.066 vs 0.122 at 4×
  key scale) — good for ranking, not for magnitude.
- #1370 rare tokens: a 4× underestimated scale on the rare block concentrates
  damage there (0.0770 vs 0.0353 uniform) — the MODEL #1456 mechanism in keys.
- #1379 effective context end: first/second-half attention mass split moves
  by <0.01% under FP8 — no jump (fixture attention is tail-dominated; the
  measure is weak, stated as such).
- #1346/#1378 (record-assembled): there is no FP8 attention path in any
  backend on this stack to fall back from or to enable (SDPA rejects FP8,
  #1375; flash_attn absent, #1769) — no silent fallback exists because no
  path exists.
