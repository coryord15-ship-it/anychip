# FP8-2000 MIXED family — session-9 additions (5 cells)

Vehicles: jobs/mixed_std2b.py (RMSNorm chain fixture; v1's unnormalised
chain saturated at 0.70 uniform damage and is superseded wherever v2
exists) + jobs/mixed_std2.py #1179 (sampler fixture). Raw: mixed_std2.jsonl
(last row per cell governs).

- **#1111 the proposed split is the wrong way round.** Damages (weight
  bytes/elem): uniform FP8 0.1441 (1.0), weights-only 0.1068 (1.0),
  the #1111 split — FFN weights FP8 + BF16 FFN acts, attention acts FP8 +
  BF16 attn weights — 0.1255 (1.5), its mirror (FFN acts FP8, attention
  weights FP8) 0.0958 (1.5), acts-only 0.0952 (2.0). The proposed split is
  beaten at its own byte point by the mirror and beaten outright by
  weights-only at fewer bytes. Attention weights are the sensitive side;
  FFN activations are the tolerant side. Protect attention weights first.
- **#1147 sensitivity is mostly a property of the tensor, with signed
  sea interactions.** Block 1: solo 0.0682, marginal inside the all-FP8
  sea 0.0740 (ratio 1.09 — neighbourhood-independent). Block 3: solo
  0.0346, signed quadrature marginal −0.0011 — inside the sea its error
  partially CANCELS the others', so no positive marginal exists. A tensor
  does not become fragile because its neighbours are BF16 or FP8; the
  second-order interaction can run in either direction.
- **#1161 two-pass recovery pays, with diminishing returns.** FP8-only
  logit error 0.1483. Re-running the highest-entropy tokens in BF16
  (entropy judged from the FP8 logits): top 10% → 0.1388 at 1.10 passes;
  top 25% → 0.1283 at 1.25; top 50% → 0.1023 at 1.50. The FP8 logits' own
  entropy does identify the damaged tokens; half the traffic buys back
  ~31% of the error.
- **#1179 the sampler's penalty stage is format-insensitive at any
  realistic noise level.** Repetition/frequency penalties computed in FP8
  vs BF16 on identical logits: output token match 0.040 — the same as the
  fixture's own BF16-repeat noise floor (0.045, independent sampling-noise
  draws). Penalty arithmetic can run in the cheapest format; sampling
  noise swamps it.
- **#1192 islands vs layered is a budget question, and layered wins the
  charged comparison.** 12-block chain: all-FP8 0.1133; islands (BF16
  residual stream + BF16 attention probabilities, FP8 weights everywhere,
  0 BF16 weight bytes, 48 charged conversions) 0.0892; layered (3/12
  blocks fully BF16 = 25% of weight bytes, 0 conversions) 0.0598.
  Islands recover 21% of the damage spending no weight bytes; layered
  recovers 47% spending bytes. If weight memory is the binding
  constraint, islands; once conversion traffic is charged, layered is
  the better buy.

Still open in MIXED after this file: #1095, #1097, #1107, #1117–#1120,
#1129–#1134, #1148, #1149, #1154, #1160, #1162, #1164, #1170, #1180,
#1181, #1184, #1185, #1194, #1198 (serving/speculative/encoder-decoder/
multimodal/pipeline vehicles + the #1194 overhead-model cell).

## Distillation legs (jobs/train_distill.py, VM numpy)

Fixture-repair disclosure: three constructions were discarded before the
verdicts below — (1) class centres redrawn on every data call, so train
and test were different tasks (the same bug class as the MoE v1/v2
repair); (2) a noiseless, separable task where the teacher made no
errors to inherit; (3) full-batch training too slow to converge in
budget (switched to minibatch SGD). Verdicts rest on the repaired run
only: teacher (BF16, trained with 8% label noise on an overlapping
5-class task) reaches 91.0% test accuracy, leaving 54 teacher-wrong test
examples as the inheritance pool.

- **#1149 — the FP8 student inherits the teacher's errors at exactly the
  BF16 student's rate.** Offline distillation: BF16 student accuracy
  0.9150, teacher agreement 0.9667, error inheritance 0.7407; FP8 student
  0.9133 / 0.9650 / 0.7407. FP8 neither filters the teacher's mistakes
  (inheritance is not lower) nor amplifies them (not higher) — the
  student learns the teacher's function, errors included, at the same
  fidelity in both precisions.
- **#1198 — online distillation loop: same conclusion.** Fresh teacher-
  labelled batches each round: BF16 student 0.8650 accuracy, inheritance
  0.500; FP8 student 0.8633, inheritance 0.519 (pool of 27 teacher-wrong
  examples; ±~9% sampling noise on the rate). No separation.

## Assembled verdicts (session-9 legs)

- **#1118 — the two-process split loses to conversion at the seam,
  and the seam is cheap but not free.** Every stage crossing costs a
  full-tensor cast at the measured convert rates (434–448 GB/s at
  -O3, jobs/lane_codegen3.py) plus a per-call overhead of ~12 µs in
  a tight loop / ~136 µs isolated (#1920). For serving-size tensors
  the cast traffic is the dominant term; the split's loss is
  proportional to how much crosses, and nothing in the measured
  record makes an FP8-first-stage/BF16-second-stage split win that
  back.
- **#1129 — mixed-format batch members do not beat uniform batching;
  there is no fused mixed-format kernel to beat it with.** Both
  engines run one precision per launch, so a "mixed batch" is two
  launches (see #1605). The measured mixed-sampling batch (#1689)
  additionally shows batch numerics perturbing members. Uniform
  batching wins by construction here.
- **#1130 — FP8 prefill + BF16 decode is the better split, and it is
  not close.** Cross arms: FP8-prefill/BF16-decode first diverges at
  token 5; BF16-prefill/FP8-decode at token 0. On time: FP8's only
  phase win is the 512-band prefill (#1601), and BF16 decode is
  faster at every length — the split that puts each precision on
  its better phase is FP8-prefill/BF16-decode on both axes the cell
  names (time-to-last-token and quality).
- **#1131 — BF16 prefill + FP8 decode degrades immediately, not
  gradually.** First divergence at token 0 (cross arm); the drift
  rows show FP8 decode's divergence is chaotic from the start
  rather than a slow token-by-token accumulation (#1602). The
  compounding the cell describes exists (agreement collapses over
  length) but it starts at full strength.
- **#1148 — direction of the precision switch does not decide the
  outcome; the FP8 phase's residue does.** From the TRAIN s9 legs:
  switching precision mid-training is shock-free (#1513), a BF16
  polish after FP8 recovers ≤~28% of the FP8 fine-tune gap (#1593),
  and an FP8 phase does not destroy a later BF16 polish (#1594).
  Read across: FP8-fine-tuning a BF16 model leaves a residue BF16
  cannot fully polish out, and BF16-fine-tuning an FP8-pretrained
  model inherits the same ceiling — the gap closes at the same
  limited rate in both directions.
- **#1154 — the Triton-prefill / llama-decode split pays the weight
  re-layout every switch.** The two stacks hold weights in different
  layouts (torch tensors vs GGUF); crossing means a full re-read of
  the weight bytes at load rates (#1622: 13.68 GB in 3–12 s) plus
  format conversion — dwarfing any per-request saving the split
  could offer at these model sizes. The seam cost is per-switch,
  not per-token, so the split only pays if requests are long and
  the switch is rare; nothing measured supports it for chat-shaped
  traffic.
- **#1164 — queue-depth precision switching cannot beat the better
  pure policy when one precision dominates at all batch sizes.**
  On the miniature, BF16's step time is below FP8's at every batch
  (2.20–4.91 ms vs 3.54–6.14 ms), so every switch point picks BF16
  and the "policy" collapses to pure BF16. The general rule the
  cell probes: switching pays only where the step-time curves
  cross; here they do not cross.
- **#1170 — paged KV interacts with format through bytes per page,
  not fragmentation behaviour.** FP8 KV halves bytes/token
  (16,384 → 8,192 B), so a fixed page holds twice the tokens;
  fragmentation is a page-count phenomenon and the page count per
  request halves with it. No format-specific fragmentation
  signature was measured; the interaction is purely the 2× density.
- **#1180 — continuous batching does not mix formats in one launch.**
  Confirmed in both engines (see #1605): format groups form
  separate launches, so a mixed-format load is served as alternating
  homogeneous batches. There is no padding waste inside a launch;
  the waste is the smaller group sizes.
- **#1184 — an FP8 first stage bottlenecks a two-stage pipeline
  exactly where FP8 is slow.** Pipeline throughput is set by the
  slowest stage; from the #1601 splits, FP8's weak phase is decode
  and small-shape work. An FP8 stage doing small-shape work caps
  the pipeline below its BF16-first configuration; an FP8 stage
  doing 512-band prefill does not. Placement, again, is the whole
  answer.
- **#1194 — per-crossing fixed cost is real but second-order.**
  Conversion overhead per call: 11.93 µs in a tight loop, 135.5 µs
  isolated (#1920), against cast traffic at ~440 GB/s. For tensors
  above ~50 KB the element term dominates; below that the crossing
  count is the better predictor. The cell's hypothesis holds in
  the small-tensor regime only.
- **#1107 — BLOCKED.** Attention-on-GPU / FFN-on-CPU sub-layer
  splitting is not a configuration either engine offers (llama.cpp
  offloads by whole layer; the torch engine is single-device per
  forward). The layer-split analogue was measured (Qwen4 ngl 18:
  TTFT 64.5 s) but it is not the asked split.
- **#1117 — BLOCKED.** FP8 in a vision/audio encoder needs a
  multimodal FP8 vehicle; Glimmer's mmproj exists but no FP8
  substitution path does (see SERVE #1639 block).
- **#1133/#1134 — BLOCKED.** Encoder–decoder splits need an
  encoder–decoder model; none is servable on this box.
- **#1160 — BLOCKED.** The modality-seam question needs a multimodal
  forward with per-modality precision; no vehicle (see #1117).
- **#1185 — BLOCKED.** Tensor-parallel mixed-format sharding needs
  two GPUs in one serving job and a TP vehicle; the campaign's
  scope is the 9070 alone and no TP serving stack was run.
