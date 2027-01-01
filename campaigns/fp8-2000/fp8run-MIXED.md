# FP8-2000 MIXED family (fast-lane subset) — session 8

Vehicles: VM numpy tensor simulations (jobs/mixed_vm1.py; BF16 emulated by exact
RNE rounding), PC GPU (jobs/mixed_gpu1.py). Dense FP8 baseline 0.03746 (VM fixture).

## Headlines

- **The cast is the cost; everything downstream is bookkeeping.** In the
  storage×compute grid, every cell containing an FP8 cast lands at ≈0.0375 and
  only the pure-BF16 cell is lower (0.0024) (#1136). FP8-store/BF16-compute
  (0.03752) ≡ FP8-store/FP8-compute (0.03746): once values are stored in FP8,
  the compute format cannot buy anything back.
- **Converting at every kernel boundary never pays at ≤2048³.** BF16-outside /
  FP8-inside loses to all-BF16 at every size in both lanes (torch lane: 0.084 vs
  0.012 ms at 64³, 0.913 vs 0.265 ms at 2048³; the naive Triton lane is worse)
  (#1187). No crossover exists in the tested range for either lane (#1188).
  (Scope: per-call casts, as the cells specify — persistent FP8 weights are a
  different design and are not what was measured.)
- **There is no FP8×INT8 GEMM on this box.** torch._scaled_mm rejects mixed
  operands ("a and b should be float8"); the dequantise fallback costs 10.6×
  the FP8×FP8 time at 512×1024×512 for +0.0015 error (#1093). INT8×INT8 exists
  and is MORE accurate (0.0164 vs 0.0374) but 12.6× slower than the FP8 lane in
  this stack — INT8 is not a fast path on gfx1201 here (#1176).
- **In the KV cache, values carry the error; keys are nearly free.** With a
  dominant needle, FP8 keys move the retrieval output by 1.4e-9 while FP8 values
  cost 0.0288 (#1168). At equal memory, FP8-keys + BF16-values (0.00197) beats
  BF16-keys + FP8-values (0.0288) by 14.7× (#1169). Compress K, protect V.
- **Softmax amplifies FP8 error; layernorm placement decides chain error.**
  FP8 GEMM → BF16 softmax: 0.1681 vs → SiLU 0.0376 (logit scale ×3 fixture) —
  renormalisation does NOT absorb the error (#1124). A BF16 layernorm between
  GEMMs cuts the two-GEMM chain error 16× vs an FP8 norm (0.0023 vs 0.0375)
  (#1113).

## Per-cell verdicts

- #1091 three-GEMM chain: mixed FP8→BF16→FP8 0.04579, all-BF16 0.00332, all-FP8 0.05298 — the mixed chain sits close to all-FP8; the two seams cost less than one extra FP8 GEMM.
- #1093 FP8×INT8: does not exist in torch on this build (API-level rejection); fallback error 0.03896 vs FP8 0.03745 at 10.6× time. (First run's int8 arms overflowed a hand-set ×100 scale and were discarded; repaired with per-tensor int8 scales.)
- #1096 operand dominance: W8/A16 0.02641 vs W16/A8 0.02662 — symmetric; neither operand side dominates (both beat both-FP8 0.03746 by the same ~30%).
- #1109 fused silu+cast: fused 0.0611 ms vs separate 0.1294 ms (2.1× faster) but NOT bit-identical — the fused Triton rounding path (fp32 exp) differs from torch's; fusion changes low-order bits.
- #1110 convert-before vs after reduction: convert-first 0.02786 vs reduce-first 0.02238 — reducing in full precision and converting once is 20% more accurate.
- #1113 norm precision: BF16 norm chain 0.00234 vs FP8 norm chain 0.03748 — see headlines.
- #1114 bias/scale precision: FP32 bias 0.036175 vs BF16 bias 0.036176 — bias precision is unmeasurable against GEMM error; keep biases in whatever precision is free.
- #1123 accumulation into next GEMM: FP32-acc 0.037361 vs BF16-acc 0.037393 — the BF16 re-read costs 0.1%; accumulation precision is not the seam that matters.
- #1124 consumer: softmax 0.16807 vs silu 0.03763 — see headlines.
- #1136 storage×compute: fp8/fp8 0.03746, fp8-store/bf16-compute 0.03752, bf16-store/fp8-compute 0.03752, bf16/bf16 0.00236 — see headlines.
- #1137 output-channel split (top decile in BF16): 0.03547 vs uniform 0.03746 — a 5% gain for 10% of channels in BF16.
- #1138 input-channel split (top 1/16 channels in BF16 side GEMM): 0.03622 vs 0.03746 — a 3% gain; the side GEMM's accuracy purchase is small.
- #1156 scores before top-k: top-8 agreement 93.65% while the score error on selected tokens is only 0.0265 — FP8 changes WHICH tokens are selected (6.4% churn) far more than it changes the scores of the selected.
- #1165 fused epilogue: fused vs unfused rel diff 7.0e-8 (max abs 7.6e-6) — no difference beyond rounding noise. (The Triton epilogue kernel is slower than torch's unfused path here; the cell asked about output difference, which is nil. First run had a B-layout bug producing rel diff 1.17; repaired and rerun.)
- #1168 keys vs values: see headlines (fixture: single dominant needle — scoped).
- #1169 asymmetric KV: see headlines — at equal bytes the assignment is one-directional: precision belongs to V.
- #1175 embedding lookup: FP8 table lookup error 0.02650 vs BF16 0.00166 at half the bytes — pure storage compression, exactly as hypothesised; no compute effect (gather only).
- #1176 mixed routes: FP8 0.0191 ms / err 0.0374; INT8 0.2403 ms / err 0.0164; fallback 0.2024 ms / err 0.0390 — no route exploits both fast paths; each native route wins on exactly one axis.
- #1177 accumulation precision: FP8×BF16 fp32-acc 0.02641; FP8×FP8 fp16-acc 0.03747 vs fp32-acc 0.03746 — fp16 accumulation costs nothing measurable at K=512 (the operand rounding dominates).
- #1187 conversion overhead: see headlines (full size table in mixed_gpu1.json).
- #1188 crossover: none ≤2048³ in either lane.
- #1191 consumer sensitivity: argmax agreement 92.97% at rel-L2 0.0375 — a comparison consumer converts a 3.7% value error into a 7% decision flip rate; smooth consumer error 0.0379 ≈ the value error. Format choice does depend on the consumer.
- #1197 shared FP32 scales: shared 0.03729 vs separate 0.03746 — sharing scales across the seam is free (and saves the rescale op).
