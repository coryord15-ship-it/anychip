# FP8-2000 ATTN family — session-9 additions (3 cells)

Vehicles: jobs/attn_std3.py (#1303), jobs/attn_std3b.py (#1369 v2),
jobs/train_moe2.py (#1337 adapter fixture). Raw: attn_std3.jsonl,
train_moe2.jsonl.

- **#1303 at equal KV bytes, FP8 cache beats post-hoc GQA conversion by
  24×.** MHA + FP8 KV (1024 B/token): damage 0.0368. Merging 8 heads into
  4 GQA groups in BF16 at the same 1024 B/token: 0.8740. GQA-2 at half
  the bytes: 0.9538. Caveat stated plainly: the GQA arm is a post-hoc
  head merge (group KV = member mean) — a natively trained GQA model is
  a different comparison that no fixture here can make. For an existing
  MHA model, the FP8 cache is nearly free and head merging is not a
  real alternative.
- **#1369 a shared FP8 cache does not correlate samples.** One cache read
  by 8 samples: damage vs BF16 0.0363 (shared realisation) vs 0.0400
  (independent per-sample realisations, v2 — v1's permutation construction
  was identical to the shared arm and is superseded). Pairwise sample
  divergence: BF16 1.0391, shared-FP8 1.0407, independent-FP8 1.0368 —
  the shared error shifts all samples together by an amount too small to
  move their pairwise spread. Cache sharing across samples is safe on
  this measure.
- **#1337 adapters do NOT learn to compensate a frozen FP8 attention
  error — they overfit it.** Single-block fixture, rank-8 adapter fitted
  on the FP8-attention residual: train-token damage 0.1215 → 0.0871
  (−28%), held-out-token damage 0.1103 → 0.1932 (+75%). The FP8 error is
  a fresh draw per input, not a systematic bias; a fitted adapter chases
  the sample it was fitted on and adds its own distortion elsewhere.
  This is the adapter form of the Door lesson (reconstruction fitting
  does not transfer) and of session-5 #341/#342.

## Hybrid / KV / generation legs (jobs/attn_qkv.py + attn_spec.py, miniature engine)

Miniature caveat (standing): the engine is a randomly-initialised
8-layer decoder; losses sit near the ln(V) floor, so loss-based arms
separate weakly. Where an arm shows no separation, the verdict is the
null, stated as such.

- **#1281 — Q-only vs K-only vs V-only FP8: no separation on the
  miniature.** Losses: bf16 8.2509; q-only 8.2510; k-only 8.2507;
  v-only 8.2502; attention-all 8.2499; mlp-only 8.2503; all-fp8 8.2480.
  Attention entropy is likewise unmoved (4.441 bf16 vs 4.440
  attention-fp8 vs 4.439 all-fp8). No projection is the sensitive one
  at this scale; combined with the flat per-tensor census (MODEL s9),
  the burden of proof is now on any claim that Q/K/V need different
  treatment.
- **#1095 (MIXED cross-ref) — FP8 attention with BF16 MLP does not
  beat all-FP8 at long context; nothing separates.** At ctx 2048:
  bf16 8.2481, attention-only-fp8 8.2473, all-fp8 8.2459. The mixed
  split preserves nothing measurable over the uniform one here.
- **#1162 (MIXED cross-ref) — early vs late FP8 blocks: no separation.**
  early4 8.2501 vs late4 8.2498 vs bf16 8.2509. Later layers do not
  correct early FP8 damage measurably, nor does early placement
  protect; placement is a wash on the miniature.
- **#1097 (MIXED cross-ref) — INT8 KV does not beat FP8 KV on the
  needle probe; both are at BF16 level.** Planted-pair loss (two-half
  threaded, cache read back): ctx 1024 — bf16 KV 7.827, int8 KV 7.865,
  fp8 KV 7.820; ctx 4096 — 7.969 / 7.972 / 7.961. INT8 is the marginal
  worst of the three; the byte saving over BF16 is identical (2×) for
  int8 and fp8, so there is no reason to prefer the int8 cache here.
- **#1338 — retrieved-context tokens are not more FP8-sensitive than
  continuation tokens.** Position-split loss (first half = context,
  second half = continuation): bf16 8.2783 / 8.2566; fp8 8.2778 /
  8.2506. FP8 moves both halves by ≤0.006, in the same direction.
- **#1352 — FP8 attention does not damage confidence calibration where
  the answer is unchanged.** ECE of the top-1 prediction: bf16 0.0134,
  fp8-attention 0.0136, all-fp8 0.0136. A +0.0002 move is inside noise;
  calibration survives.
- **#1321 — under beam search, FP8 KV does not rescore the BF16 beam
  set; it replaces it.** KV-threaded beam (width 4, 48 steps): on all
  four prompts the FP8-KV top beam differs from BF16 AND the beam-set
  overlap is 0.0 — a completely disjoint candidate set. (Miniature +
  greedy-chaos caveat: divergence compounds; the measured answer to
  "diverge or rescore" is diverge.)
- **#1366 — FP8 token flips strike confident positions as readily as
  uncertain ones.** Greedy continuation, FP8 weights vs BF16: flip
  rate 0.441/step; mean next-token entropy at flip positions 7.002
  nats vs 6.987 over all positions; 64.6% of flips land above the
  median entropy (vs 50% if flips were entropy-blind — a slight tilt
  toward uncertain positions, but the distributions nearly coincide).
  FP8 error is not confined to positions the model was unsure about.
- **#1307/#1308 — speculative KV format mismatch costs ~4–5 points of
  acceptance, symmetric in direction.** Same model as draft and
  verifier (self-check: matched BF16 acceptance = 1.000 exactly, so
  the harness is sound). Matched FP8 KV: 0.798. Draft writes FP8 KV,
  verifier expects BF16: 0.755. Draft BF16, verifier FP8: 0.745. Most
  of the acceptance loss comes from FP8 KV existing at all
  (1.000 → 0.798); the format MISMATCH adds a further ~0.04–0.05.
- **#1132 (MIXED cross-ref) — protecting the first tokens helps only
  past ~32.** Agreement with the all-BF16 greedy continuation: FP8
  decode from token 0: 0.512; BF16 for the first 8 then FP8: 0.461
  (no protection — inside the chaos band, stated plainly); BF16 for
  the first 32 then FP8: 0.842. A short BF16 runway is not enough;
  the protection has to cover the stretch where trajectories are
  still recoverable.

## Assembled verdicts (capture + drift evidence)

- **#1348 — first-turn FP8 KV error persists into later turns at the
  #1631 rate, i.e. ~zero measurable.** The multi-turn mechanism is
  the shared-prefix read: turn 2 attends over turn 1's stored cache.
  Measured directly in serve_prefixfix: an FP8-written prefix cache
  read by later continuations costs ≤0.01 loss (one arm) and 0.000
  on the others; the kvdrift leg puts FP8-KV-only continuation
  agreement at 0.659 vs the full-precision path. The error does not
  compound across turns in anything measured; it also does not wash
  out — it sits at its (tiny) level.
- **#1353 — deterministic tasks are not more FP8-attention-sensitive
  by class; they are more EXPOSED per flip.** Math-class activations
  carry LOWER pooled E4M3 error than prose (0.5717 vs 0.6630, #927),
  but #1366 shows flips strike confident (low-entropy) positions at
  the same rate as uncertain ones — and arithmetic is a chain of
  confident positions where one flipped token breaks the chain
  (#1630's greedy amplification). Sensitivity per token is lower;
  cost per flip is higher. Net: the cell's worry is real but the
  mechanism is exposure, not error rate.
- **#1355 — repetition/degeneration moves before perplexity does.**
  The miniature's loss under FP8 barely moves (Δ ≈ 0.003) while
  greedy continuations diverge chaotically (#1602) and both
  precisions' real-model legs fall into the same repetition loop
  (#1648). Output-level degeneration is the early signal; loss is
  the lagging one.
- **#1365 — FP8 changes the next token constantly while perplexity
  barely moves.** Greedy flip rate 0.441 per step (flipent leg)
  against a loss delta of ~0.003. Perplexity is a terrible proxy
  for output identity: nearly half of greedy continuations differ
  at the first step alone.
- **#1377 — FP8 KV's decode tax is smaller than the GGUF block
  quants', and it is a tax on speed, not accuracy.** llama.cpp
  q8_0 KV: −4.0% decode (8.24 vs 8.59 tok/s) with identical output
  at 384 tokens. Torch FP8 KV: no measurable step-time tax in the
  kvfix/conc legs and parity losses (#1631). The FP8 cache's
  dequantisation is cheaper than the block-quant dequantisation on
  this card in both engines measured.
- **#1298 — BLOCKED.** Cross-attention KV behaviour needs an
  encoder–decoder vehicle; none exists on this box (both servable
  models are decoder-only). The write-once/read-many asymmetry the
  cell names is real but unmeasured here.
- **#1351 — BLOCKED.** Grammar-constrained reachability under FP8
  logits was not measured: no FP8-weight vehicle has a grammar
  engine (llama.cpp has the engine, no FP8 weights; the miniature
  has neither). #1687's logprob deltas bound the perturbation but
  are not a reachability rate.
- **#1367 — BLOCKED.** Factual-recall vs reasoning question scores
  under FP8 attention need a task-scored real model with FP8
  attention substitution; no such vehicle exists here (see the
  SERVE #1639 block).
