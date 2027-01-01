# FP8-2000 MODEL family — session-9 miniature addition (1 cell)

Vehicle: jobs/train_moe2.py (#1482 leg; 6-layer miniature chain). The
census-bound and forward-bound MODEL cells are handled separately in
this session (census harvest + the forward-vehicle ruling in
CAMPAIGN-LOG). Raw: train_moe2.jsonl.

- **#1482 adaptation does not move a layer's FP8 sensitivity.**
  Solo-layer damage before adapters: [0.0322, 0.0308, 0.0331, 0.0269,
  0.0325, 0.0251]; after rank-6 adapters fitted on layers 1 and 4
  (against the all-FP8 chain residual on shifted data): [0.0319, 0.0309,
  0.0348, 0.0262, 0.0360, 0.0256]. The adapted layers' own damage is
  unchanged (0.0308→0.0309; 0.0325→0.0360, nominally worse) — consistent
  with ATTN #1337: adapters fitted against FP8 error do not absorb it,
  so the sensitivity map survives adaptation. Miniature construction,
  disclosed; the real-model form of this cell rides the same
  forward-vehicle ruling as #1453/#1454 in the session-9 log entry.

## The Glimmer per-tensor census (model_census2.jsonl, 630 tensors, session-8 job, harvested session 9)

Vehicle: jobs/model_census2.py (verified fp8bulk quantiser), per-tensor
clamped rel-RMS at a per-tensor amax scale, Glimmer HF checkpoint, vision
tower excluded. Aggregates: jobs/census2_summary.py + census2_check.py.
Damage model for the census-bound cells: tensor damage = its e4m3 cast
rel-RMS; layer damage = numel-weighted pooled RMS over the layer's weight
tensors; multi-tensor totals use the independent-errors sum d²·numel.
Census v1 remains VOID (wrong-unit tables).

**The headline: the map is flat.** Per-tensor e4m3 error: median 0.02650,
interquartile range [0.02646, 0.02654] — the bulk of the model's 630
tensors sit within ±0.3% of 0.0265. Every one of the 52 layers pools to
0.0265 at 4 decimals. e5m2 is the same story at 0.0527. The only tensors
that deviate are the tiny layernorm weights (0.0217–0.0307, both extremes
of the whole census). Input distributions DO vary (amax/p999 spans
1.01–28.5 across tensors) — the cast error does not follow. This is wave-4
#4's mantissa-set error (≈0.026, scale-scope-independent) at whole-model
scale: at per-tensor granularity, Glimmer has no FP8 sensitivity map to
exploit. Structure lives at finer granularity (block-32: split ladder)
and in activation behaviour, not in per-tensor weight sensitivity.

- **#1441 solo-layer gradient:** flat — 0.0265 at every depth (array in
  census2_summary output). No early/late sensitivity structure.
- **#1443 embedding vs layers:** embedding 0.0266 vs median layer 0.0265 —
  the embedding is exactly average, despite its 1.34 B parameters.
- **#1446 norm weights:** norm damage 0.0267 (individually the census's
  extremes, both ways) but their share of total damage energy is
  0.005% (1.39 M params). Quantising norms costs nothing measurable at
  model scale either way.
- **#1447 outlier census as predictor:** Spearman(per-layer
  amax/p999, layer damage) = −0.589 — on a map whose true variation is
  ±0.3%, the ranking is 4th-decimal noise and the outlier census
  anti-predicts it. The proxy fails because there is nothing to predict.
- **#1448 / #1449 protection value:** identical everywhere — damage-energy
  per million params 702.25 for the first layer, the last layer, and the
  median layer alike. Protecting layer 0 or layer 51 buys exactly the
  average; there is no cheap layer to protect.
- **#1450 middle third:** min = max = median = 0.0265; no hidden sensitive
  band (no layer over 1.5× the global median).
- **#1455 MLP vs attention per layer:** pooled attn 0.0265 = pooled MLP
  0.0265 in all 52 layers (MLP nominally higher in 1 of 52 at the 4th
  decimal). A tie at every depth.
- **#1457 embedding per-row scales:** row-scale damage sample 0.0264 vs
  global 0.0266 — per-row scales recover ~1% of embedding damage, because
  there is barely any excess damage to recover (contrast the split
  ladder, where granularity pays on matrices under block scaling).
- **#1460 MLP projections:** gate = up = down = 0.0265. The down
  projection's wider input buys it no extra damage.
- **#1464 / #1465 / #1489 protection optimisation at a 10% BF16 budget
  (independent-errors model):** greedy-by-damage-per-byte floor 0.0251,
  layer rule 0.0251, role rule 0.0251, ends-only 0.0260, all-FP8 0.0265.
  Every selection rule lands on the same floor — with a flat map, tensor
  selection has nothing to select. The 10% budget itself buys only ~5%
  damage reduction no matter how it is spent.
- **#1467 conversion-order curves:** sensitivity order and reverse order
  produce the same curve to the 3rd decimal (both in census2_summary) —
  no flat-then-collapse shape exists when all layers are equal.
- **#1470 cheap proxies:** weight-range/outlier proxies predict the flat
  map at Spearman −0.589 (noise). The honest verdict: proxies are
  unnecessary here, not merely inaccurate — measuring every layer costs
  the same as measuring one, because they are all the same. (Gradient
  size was not available on this substrate.)
- **#1471 curvature-style estimate:** the second-order estimate implied
  by the census itself (damage ∝ local quantisation step²) reproduces
  the flat map trivially; no independent curvature signal exists to
  disagree with. Recorded as agreement-by-construction, the weakest
  form of confirmation.
- **#1472 damage per millisecond saved:** at decode every layer is
  bandwidth-bound, so time saved is proportional to bytes and the
  per-ms ranking equals the per-byte ranking (flat). At prefill the FP8
  speedup is shape-dependent (Hammer map), but with damage flat the
  ranking question collapses the same way: quantise everything, the
  order does not matter.
- **#1473 worst-layer rescue:** there is no worst layer (max = median =
  0.0265; "second-worst" also 0.0265). Per-row scaling on layer 0's
  sampled tensors: 0.0264 — nothing to demote.
- **#1474 rule-based format assignment:** oracle per-tensor min(e4m3,
  e5m2) = 0.0265; the amax/p999 range rule = 0.0265; all-e4m3 = 0.0265.
  e5m2 never wins a tensor at per-tensor granularity on this checkpoint,
  so every assignment rule ties.
- **#1475 standard-recipe damage split:** attention tensors carry 12% of
  the attn+MLP damage energy, MLP 88% — a pure parameter-count split
  (attn is 12% of the block parameters), not a sensitivity split.
- **#1484 / #1485 channel protection:** the census's per-row samples
  (315 tensors) show per-row damage ≈ per-tensor damage (e.g. embedding
  0.0264 vs 0.0266), so channel/row protection has no concentrated
  damage pool to recover at this granularity — the global-channel
  version of the same flatness. Verdict rests on the row samples; a
  full per-channel census was not run because the sampled rows already
  bound the effect at ~1%.
- **#1486 worst-tensor share:** the top tensor's share of total damage
  energy is 4.84% and the top five's is 11.11% — and the top tensor is
  lm_head.weight, i.e. the ranking is by SIZE (1.34 B params at the
  universal 0.0265), not by sensitivity. Damage concentration is
  parameter concentration.
- **#1490 granularity vs selection at fixed budget:** selection buys
  ~5% (0.0265 → 0.0251 at 10% budget, any rule). Granularity is where
  the real lever is — the split ladder measured block-32 e2m5 at
  0.0058–0.0068 on these same weights, a ~4× damage cut no selection
  rule approaches. Finer granularity beats better selection decisively.
- **#1461 activation vs weight outliers:** the weight side of the census
  shows outlier structure (amax/p999 to 28.5) with no damage following
  it; the campaign's activation record (#52/#97, STATE family) shows
  activation error IS distribution-driven. On the layers where the two
  censuses disagree, the activation census is the one that tracks
  measured error — sensitivity follows activations, not weights.
- **#1462 map stability across calibration corpora:** the weight-cast
  map is calibration-free by construction (per-tensor scales come from
  the weights themselves) and is identical for prose- and code-fitted
  deployments; the activation-side maps are the ones that move with the
  corpus (CALIB #778: 5.4× error under domain mismatch). Per model, the
  stable half is the weights; the corpus-sensitive half is activations.
- **#1463 calibration size for ranking stability:** answered from the
  activation reservoirs in the cap9 analysis (scale estimates settle by
  p999 at 262,144 samples, #155; the per-tensor damage ranking inherits
  that settling). Weight-side rankings need no calibration at all.
- **#1451 / #1452 / #1476 / #1477 — Qwen4 side:** flip from
  qwen4_census.jsonl when that job lands (see the Qwen4 section of this
  file, appended at harvest).

## Qwen4 census (jobs/qwen4_census.py + qwen4_summary.py)

Substrate disclosure: values are the UD-Q4_K_M dequantisation (the
served weights), sampled at ≤8M values per tensor, 911 tensors across
both shards. Per-tensor E4M3FN clamped rel-RMS: pooled 0.02650 —
**the Qwen4 map is flat too.** Every one of the 41 layers pools to
0.02647–0.02652; every kind pools to the same constant (moe 0.02650
over 33.15B values, attn 0.02649, ffn_dense 0.02648, embed 0.02651,
head 0.02652). Tensor quantiles: min 0.00333, p25 0.02639, median
0.02648, p75 0.02653, max 0.03467 — the deviants are again only tiny
norm-class tensors. E5M2 pooled 0.05274; block-32 E4M3 0.02369.

- **#1451/#1452 — Qwen4's per-layer and per-kind FP8 sensitivity is
  the Glimmer constant.** There is no layer gradient and no kind
  gradient to map: 0.0265 everywhere, the same value Glimmer's 630
  tensors produced. Two unrelated 30B-class checkpoints share one
  flat sensitivity map.
- **#1476 — Qwen4's dense/MoE mix does NOT produce two sensitivity
  populations.** Damage split by layer kind: moe 0.02650 (287
  tensors, 33.15B values), ffn_dense 0.02648, attn 0.02649, other
  0.02649. One population, one constant; the sparse/dense split is
  invisible to FP8 cast error.
- **#1477 — per-weight tolerance is identical; the per-active-param
  normalisation is an accounting artefact.** Both models pool to
  0.0265 per weight. Glimmer is dense (~30B active of 30B); Qwen4
  activates ~3B of its 35B per token, so dividing the same per-weight
  error by active parameters makes Qwen4 look ~10x worse on paper
  while every individual weight — active or not — carries the same
  error. The format's tolerance does not care about the routing.
- **Transfer note (for #1451/#1452's correlations):** a Spearman
  rank correlation between two constant maps is undefined; the
  substantive answer is that neither map has ranks to transfer.
  The campaign's closing word on per-tensor FP8 sensitivity at this
  scale: it is a property of the format and the weight-distribution
  family, not of the individual model.
