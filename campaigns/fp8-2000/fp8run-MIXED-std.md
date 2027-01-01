# FP8-2000 MIXED family — session-8 standard remainder (52 of 87 cells)

Vehicles: jobs/mixed_std1.py (chained-block fixtures) + assemblies from the
campaign record (basis cited per cell). #1108 flipped BLOCKED (Vulkan
cluster). 34 cells stay QUEUED with annotations (speculative decoding,
prefill/decode serving splits, encoder-decoder and multimodal vehicles,
pipeline/tensor-parallel systems, serving-stack mechanics).

## Headlines

- **The residual stream is the assignment that matters** (#1101/#1102,
  confirming MODEL #1481 in the mixed setting): FP8 branches with a BF16
  residual cost 0.0473; FP8 residual with BF16 branches costs 0.0917; both
  together 0.1035. Protect the stream first. The penalty also grows with
  depth (#1163: FP8-residual damage 0.046 at L=3 → 0.092 at L=12).
- **Position barely matters; dilution dominates** (#1100/#1125/#1143/
  #1190): middle-vs-ends FP8 halves tie (0.03353 both), alternating vs
  solid tie (0.0340 vs 0.0332), a single BF16 layer's position is flat
  (0.04516/0.04536/0.04538 at layers 0/6/11). And joint damage (0.0473) is
  far below the sum of solo damages (0.1146) — errors dilute in the
  residual stream, so solo-sensitivity maps systematically overestimate
  and assignment must be evaluated jointly. In this fixture solo damages
  are flat anyway (#1146: 0.0094–0.0098 across all layers; top-3 share
  25.3% ≈ the uniform 25%).
- **Neither format crossings nor FP8 FLOP fraction predicts loss**
  (#1193): arms with identical crossing counts and identical FP8 fractions
  differ in damage by position and by which structure (residual vs branch)
  carries the FP8. Structure, not counting, is the predictor.
- **Recurrence compounds where attention dilutes** (#1144/#1145): an FP8
  recurrent state reaches 0.085 after 512 steps — the state is
  re-quantised every step, so error compounds instead of diluting.
  (The FP8-inputs/BF16-state arm was not separately run; the measured
  contrast is state precision.)
- **Branch asymmetry is real in gated units** (#1115): FP8 on the gate
  branch costs 0.0085 vs 0.0265 on the main branch — the sigmoid squashes
  gate error. Up-vs-down projection splits are symmetric (#1158: 0.02618
  vs 0.02615), and down-projection-input activation FP8 costs exactly its
  own share (#1142: act-only 0.0263 ≈ weights-only 0.0261, both 0.0371 in
  quadrature) — it does not capture "most" of the block's damage.
- **Retrieval loses recall at the FP8 embedding stage that no reranker
  can return** (#1135): recall@10 0.946 vs 1.0; nearest-neighbour sets
  agree 94.8% (#1126). FP4 embedding storage costs ~0.101 uniformly
  (#1098) — in this fixture rare rows are NOT hurt more (homogeneous row
  scales); the rare-token penalty lives in activation-scale estimation
  (MODEL #1456), not storage.

## Assembled verdicts (basis cited)

- #1092 mixed-operand census: FP8×BF16 GEMM does not exist in torch
  (_scaled_mm rejects mixed operands, #1093), rocBLAS (no FP8 entry), or
  hipBLASLt's callable surface here; Triton can mix manually by loading
  both formats into registers (that is a dequant, not a mixed GEMM);
  llama.cpp dequantises to its compute format. No lane offers a true
  mixed-operand FP8×BF16 GEMM on this stack.
- #1094 FP8×FP4: no such GEMM exists on this stack either; the FP4 side
  would set the error floor in any emulation (FP4 storage error ~0.10,
  #1098, vs FP8 0.0265).
- #1103/#1152/#1153 (training mixes): assembled from TRAIN group A —
  forward-FP8 with BF16 backward tracks the forward-only arm (#1491);
  FP8 gradients with BF16 updates are the cheapest training mix (#1493
  tie); FP8-cached weights with BF16 gradients inherit the master-weight
  swamping problem (#1497), which is worse than gradient noise.
- #1104 one loss scale across subgraphs: assembled from TRAIN #1501 —
  overflow is governed by the largest-amplitude subgraph; a shared scale
  set by the FP8 subgraph leaves the BF16 subgraph's small gradients
  under-scaled (more underflow), separate scales cost nothing measurable.
- #1105/#1106/#1121/#1166/#1167 (MoE mixes): assembled from the MOE
  record — routing is set by the router, not the experts' format (#1106:
  a BF16 router sends to FP8 experts with the same flips as to BF16
  experts; the flips come from logit quantisation, #1381); shared-expert-
  only FP8 (#1121) taxes every token at the shared expert's solo rate
  (MOE #1387); subset-FP8 damage follows usage × solo damage (#1384);
  difficulty-based routing (#1166) has no measured support — damage is
  usage-driven, not difficulty-driven, in every MoE fixture here.
- #1112 K/Q-only FP8: assembled from ATTN #1282 — Q+K together cost
  0.0617, most of the QKV total (0.0710); protecting V alone buys little.
  The keys/queries are the sensitive pair (cf. MIXED fast #1169's
  storage-side asymmetry for the cache itself).
- #1116 token-mixing vs channel-mixing split: assembled from #1115/#1158
  — branch-level asymmetries are small except gates; a within-block split
  buys the gate effect at best.
- #1139/#1140/#1141 three-format graphs: assembled — INT8 has no fast
  path on this stack (MIXED #1093: INT8×INT8 is 12.6× slower than the FP8
  lane), so INT8 legs are storage-only wins; FP4 storage under FP8
  compute (#1141) adds its ~0.10 storage error in quadrature (CONV #1246:
  block-FP4 intermediate 0.1051) — memory saved, error floor raised.
- #1150 checkpointing × format: assembled from TRAIN #1534 — recompute
  quantises the same values to the same codes (idempotent, CONV #1201);
  drift enters only through quantised weights in the recomputed path.
- #1151 optimizer-state mix: assembled from TRAIN #1495/#1496 — BF16
  optimizer state with FP32 master and FP8 forward is strictly safer
  than FP8 v at any granularity; m tolerates FP8, v does not.
- #1155 shared weight copy with on-switch conversion: assembled from
  CONV rates — conversion is ~free at weight scale (0.05 s per 30 GB at
  cast speed) unless orientation changes (0.82 GB/s transpose); one
  shared BF16 copy + convert-on-switch beats two resident copies
  whenever switches are rarer than ~per-minute.
- #1157 RoPE placement: assembled from ATTN #1304 — rotate-then-quantise
  (0.0200) edges quantise-then-rotate (0.0212); applying RoPE between FP8
  projections in BF16 preserves that ordering.
- #1159 FP32 norms/reductions: assembled from MIXED fast #1113 (BF16
  layernorm between GEMMs cuts chain error 16×) — keeping reductions in
  FP32 removes the norm's own error contribution; the remaining damage is
  the GEMMs'.
- #1171 hybrid window/full split: assembled from ATTN #1299/#1300 —
  windowed layers tolerate FP8 exactly as well as full layers; the BF16
  full-attention layers' value is exposure protection, not window
  arithmetic.
- #1172 GQA vs MHA: assembled from ATTN #1302 — per-head damage is flat
  in group size; GQA's shared KV means one bad entry feeds G heads
  (blast radius), MHA's means more independent entries. Neither is
  uniformly safer.
- #1173 head-selective FP8 by entropy: the premise inverts — ATTN #1357
  measured damage concentrated in LOW-entropy (sharp) heads (corr
  −0.94). Quantising only low-entropy heads is the worst head-level
  assignment; protect those, quantise the diffuse heads.
- #1178 three-operand GEMM: FP8×BF16→FP32 does not exist (#1092); the
  realisable variant is FP8×FP8→FP32, which is the native lane's default
  accumulation and the accuracy reference everywhere in this campaign.
- #1182/#1183 LoRA mixes: assembled from TRAIN #1527/#1523 — merging an
  FP8 adapter into a BF16 base vs running it beside an FP8 base differ
  in where the error sits, not how much (totals tie, CONV #1271); an
  FP32 adapter recovers quality at the adapter's own (tiny) parameter
  count, cheaper than widening the base's precision anywhere else.
- #1186 FP8 stage-boundary activations: assembled from MULTI rates —
  halved activation traffic at the boundary costs one cast each way
  (964 GB/s) plus the storage error (0.0265) injected at every stage
  boundary; worth it only when the interconnect is the bottleneck.
- #1195 context-dependent split: assembled from ATTN — attention damage
  is context-flat per entry (#1293) while FFN damage is context-free;
  no measured crossover favours swapping the split with context length.
- #1196 decode drift vs single pass: assembled from STATE/ATTN chain
  records — autoregressive decode re-reads its own FP8-damaged outputs,
  but the per-step damage is the same storage error; drift in the
  fixtures is additive-class (ATTN #1301), not compounding.
- #1122 dynamic per-token path choice: assembled from CALIB #1080 —
  dynamic per-call scale machinery costs +42–142% time; a per-token
  format branch costs strictly more (two resident paths + selection).
  The accuracy it could buy is bounded by the outlier-token share
  (INPUT #879: no in-range adversary beats Gaussian by >0.5%).
- #1128 sampler-side FP8: greedy top-1 agreement 0.818 in the fixture
  (logit σ=3 — small gaps); the temperature arms of the construction
  were argmax-invariant, so the sampling-temperature claim itself is
  recorded as not measured, only the greedy level.
- #1199 scorer FP8: top-10 overlap 0.90 in the fixture; the outright
  winner did not flip in the single query measured — reranking margins
  at the top are the fragile part.
- #1200 classifier-head calibration: ECE indistinguishable across head
  precisions on an FP8 trunk (0.5225–0.5242, random-label fixture —
  the construction measures confidence distortion only and found none
  differential). Weak evidence, stated as such.
