# FP8-2000 TRAIN family — session-8 fast cells (5)

All VM numpy fixtures (jobs inline, checkpoint train_vm1.jsonl).

- #1505 FP8 gradient accumulation drifts with microbatch count: accumulated
  error 0.0271 (1 microbatch) → 0.0429 (4) → 0.0780 (16) → 0.1859 (64). Each
  microbatch's rounding is baked in before the sum; the drift compounds.
- #1506 FP32 accumulation of the same FP8 microbatch gradients removes most of
  it: 0.0158 / 0.0173 / 0.0226 at 4/16/64 microbatches — roughly count-invariant
  and 8.2× better than FP8 accumulation at 64. The fix costs one FP32 buffer.
- #1532 post-layernorm activations are neither FP8-friendly nor hostile at the
  cast level: 0.0264 vs 0.0266 (FFN with outlier channels) vs 0.0265
  (post-GELU) — all at the generic e4m3 level in this fixture.
- #1565 FP8 softmax denominator: denominator error 0.0255 passes through to
  attention-weight error 0.0268 — ~1:1, no amplification (consistent with ATTN
  #1286's no-position-bias result).
- #1567 cross-entropy from FP8 logits on confident-wrong predictions: loss is
  understated, in the predicted direction, by 0.0117 on a mean CE of 20.93
  (−0.06%) — real but negligible; logit noise mostly cancels in the log-sum-exp.
