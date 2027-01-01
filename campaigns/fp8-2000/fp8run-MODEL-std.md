# FP8-2000 MODEL family — session-8 partial (7 of 49 cells)

Vehicles: jobs/model_vm1.py (fixtures). The per-tensor census that most of
this family needs (jobs/model_census2.py) is still running on the PC at
session close — v1 of the census produced garbage (hand-rolled FP8 tables
in wrong units; disclosed in CAMPAIGN-LOG) and v2, using the verified
harness quantiser, is slow. Session 9 harvests model_census2.jsonl and
finishes the table cells; they stay QUEUED with annotations. #1487
flipped BLOCKED (Vulkan cluster).

## Measured verdicts

- #1442 propagation by depth: solo damage at layers 0/12/23 of a 24-block
  residual chain lands at 0.0115/0.0116/0.0115 at the output — early damage
  does NOT grow through the remaining layers; the residual stream dilutes
  every layer's contribution to the same level (cf. ATTN #1301).
- #1444 head damage, top vs tail: FP8 on the head's logits flips top-1 on
  28% of fixture rows (logit σ=2 — small top-2 gaps), while the full
  distribution barely moves (KL 0.0069, top-prob shift 0.0095). The head's
  FP8 cost concentrates in argmax identity, not in the sampled
  distribution's shape.
- #1445 tied embeddings: output-side solo damage 0.0265. The input-side
  row error is the same 0.0265 relative at the embedding output. Because
  both directions use ONE table, the two errors are the same realisation,
  not independent draws — where a token's embedding feeds its own
  prediction they add coherently, never in quadrature. (The combined
  fixture construction zeroed its own input-side term; the verdict rests
  on the two solo measurements + the correlation argument, disclosed.)
- #1466 tensor-pair interactions: both-quantised damage 0.03707 vs
  quadrature prediction 0.03706 (solos 0.0261/0.0263) — pairs compose in
  quadrature in a plain chain; no super-additive pair found here.
- #1481 residual stream FP8: quantising the residual stream at layer
  boundaries costs 0.0823 vs 0.0398 for quantising every block's
  internals — the stream is the worst place in the block to put FP8
  (2.1×), confirming the MIXED #1101/#1102 assignment from the MODEL side.

## Assembled / arithmetic verdicts

- #1458 embedding trade arithmetic: Glimmer's table is 202,048 × 6,656 =
  1.345 B params — FP8 storage saves 1.345 GB against BF16. Its solo cast
  damage awaits the census; the trade's size side is fixed by the shapes.
- #1459 KV-projection insurance arithmetic: k/v projections are
  [256, 6656] vs q's [4096, 6656] (census peek, layer 10) — protecting
  both KV projections costs 1/16 the bytes of protecting q per layer,
  the cheapest per-layer insurance in the attention block by shape.
- #1488 cross-lane sensitivity transfer: assembled from LANE #1786 + ERR
  #785 — the error field is lane-identical (storage quantisation), so a
  sensitivity map measured under one lane ranks tensors identically
  under the other (ρ = 1.0 at the GEMM level). Accumulation-order
  differences between lanes are below the storage error everywhere
  measured.
