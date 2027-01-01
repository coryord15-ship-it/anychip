# FP8-2000 SPARSE family (#951–1030) — session 8

Vehicles: VM numpy (jobs/sparse_vm1.py, sparse_vm1b.py, sparse_vm1c.py), PC captures +
GPU lanes (jobs/sparse_pc1.py, pick repair jobs/sparse_pick_fix.py). Convention:
unless a cell says "vs dense", error is the FP8 quantisation error against the
SPARSE-EXACT product (sparsity damage excluded by construction; #951/#952 also
renormalise survivors to matched RMS). Dense baselines: e4m3 0.03737, e5m2 0.07468
(VM fixture); attention fixture dense e4m3 0.05138.

## Headlines

- **FP8 quantisation error is flat in sparsity.** Weight sparsity 0→90%: 0.0371–0.0376
  (e4m3). Activation sparsity: same. Both operands sparse, any overlap pattern, block
  sizes 1–256, N:M patterns, clustered or dispersed — every construction lands within
  ±2% of the dense quantisation error (#951–954, #958, #959, #982, #986). Zeros are
  exact in FP8 and the survivors' rounding doesn't notice the holes.
- **Sparsity damage and FP8 damage don't interact.** Where both are measured against
  the dense output (KV eviction #973, top-k attention #965, operand sparsification
  #987), the sparsity term is 10–30× the FP8 term and the sum is the sparsity term
  plus noise. Pruning decisions and FP8 decisions are separable.
- **No lane exploits sparsity on this box.** hipBLASLt pick is identical for dense,
  sparse-A, sparse-B and across 0–99% sparsity (#955, #975); torch lane time is flat
  vs sparsity (0.585 → 0.543 ms, launch-noise range); a Triton block-skip kernel is
  SLOWER than its dense twin at every rate (#979) — no crossover exists at this
  shape (#1024). rocBLAS has no FP8 GEMM and hipBLASLt has no 2:4 mode (#957):
  the benefit of FP8 sparsity here is storage only.
- **Skipping zeros is bit-exact.** Triton masked vs zeroed-dense outputs are
  bit-identical (#978, #1017); zeros stay exactly zero through cast+scale (#1020);
  the FP8 cast is idempotent — a second pass changes nothing (#1022), and
  prune-then-quantise ≡ quantise-then-prune exactly (#991).
- **Scale bookkeeping after pruning is nearly free to skip.** Stale (dense-fitted)
  scales after pruning cost ≤0.5% error at rates ≤0.7 (#992, #993, #1013); refits
  recover almost nothing because there is almost nothing to recover. One real
  exception: sparse weights prefer a slightly LARGER scale (×1.5 multiplier,
  −0.5% error; ×0.5 doubles the error) (#1028).
- **Attention-specific:** the dropped tail dwarfs rounding of the kept weights in
  top-k attention (0.998 vs 0.032 at k=4) (#965); thresholding softmax outputs at
  1e-2 IMPROVES FP8 attention error (0.0514 → 0.0391) by deleting the
  relatively-worst-rounded tail (#988); protecting 4 sink tokens' V rows cuts
  output error 31% (#1015); KV block eviction misaligned with scale blocks costs
  +29% over aligned (#1012).

## Per-cell verdicts

- #951 weight sparsity 0/30/50/70/90%: e4m3 0.03737/0.03752/0.03748/0.03710/≈0.037 — flat.
- #952 activation sparsity: same flat profile (0.03724–0.03756).
- #953 K-overlap: aligned 0.03724, random 0.03764 — overlap pattern irrelevant; anti-aligned annihilates the product itself (both exact and quantised products are 0; the 0.0 "error" is the degenerate 0/0 case, reported as such).
- #954 placement asymmetry: sparse-act 0.03736 vs sparse-weight 0.03726 — symmetric.
- #955 pick by placement: identical kernel (Cijk_Alik_Bljk_F8SS…MT16x16x64) for dense / sparse-A / sparse-B. (First capture grabbed the quantise helper's elementwise kernel; repaired and rerun — discarded reading noted.)
- #957 2:4 entry points: rocBLAS FP8 entry point NO, hipBLASLt 2:4 mode NO; dense-lane emulation of the 2:4 pattern gives 0.03746 ≈ dense 0.03737 — the pattern costs nothing in error; there is simply no native lane to run it on.
- #958 patterns at 50%: 2:4 0.03738, 2:8 0.03726, 4:8 0.03739, unstructured 0.03736 — pattern flexibility buys nothing in quantisation error.
- #959 block size 1–256: 0.03716–0.03748 — flat.
- #960 per-block scales for block-sparse: block64 vs tensor within 0.0005 at rates 0.5–0.9 — no rescue needed because nothing is broken.
- #961 rows vs columns pruned: 0.03736 vs 0.03721 — symmetric.
- #962 outlier-channel pruning vs random (12.5% of channels): 0.03735 vs 0.03747 (quantisation error of the survivors) — no meaningful gain; the value of outlier pruning is in the damage term, not the rounding term.
- #963 causal masking: surviving-entry error 0.0416 vs full-matrix 0.0514 (e4m3) — causal survivors are EASIER (the masked half carried the diffuse tail).
- #964 sliding window: w=8 0.0365, w=32 0.0358, w=128 0.0328 — smaller windows slightly easier; no adverse interaction.
- #965 top-k: k=4 total 0.9990 = tail 0.9983 + rounding 0.0316; k=16 total 0.9150 — the dropped tail is ~97% of the damage at k=4.
- #966 token dropping, frozen vs refit scales: identical at 10% drop (0.03730); at 30% frozen 0.03751 vs refit 0.03745 — drop distortion of scales is a ≤0.2% effect.
- #968 pruning the largest weights: amax falls 2.328 → 0.823 at 10% pruned, yet quantisation error IMPROVES slightly (0.03709 vs random-prune 0.03735) — the scale retunes itself via refit; no hidden cost.
- #969 pruning only small weights: amax unchanged (2.328), error flat 0.03736–0.03752 — pure signal loss, zero scale effect, as predicted.
- #970 magnitude vs random pruning margin: quantisation-error margin ≈ 0 in both formats; TOTAL error vs dense — magnitude 0.1254 vs random 0.5485 (30%), FP8 margin 0.4231 vs FP16 margin 0.4274 — the pruning-method margin is format-invariant (supplement run, same fixture seed).
- #971 gradient top-k: direction error FP8 vs FP16 — keep 50%: 0.00348 vs 0.00314; keep 10%: 0.0726 vs 0.0723; keep 1%: FP8 0.302 (1−cos) — top-k damage swamps the format gap at every keep rate.
- #973 KV eviction split: eviction-only 1.5168, eviction+FP8 1.5170, FP8-only 0.0514 — FP8 adds 0.01% on top of eviction.
- #974 importance vs recency eviction (FP8 survivors): 1.4883 vs 1.5170 (e4m3) — importance wins by ~2%, both catastrophic in this flat-attention fixture; the FP8 part is not the differentiator.
- #975 pick across sparsity 0–99%: identical kernel at every rate; any_change = False.
- #976 per-survivor error: total 0.03751–0.03758, per-survivor rel 0.02652–0.02666 across 0–90% — per-element error does NOT rise; total falls only because there are fewer elements (in the unnormalised reading).
- #977 survivor magnitude shift: survivor RMS ratio 1.19 (30%) → 2.10 (90%) after magnitude pruning, error still flat 0.03746–0.03761 — bigger survivors on a coarser relative grid cost nothing measurable.
- #978 skip vs dense-with-zeros: bit-identical (max diff 0.0).
- #979 speed: torch 0.585/0.558/0.551/0.543 ms at 0/50/90/99% (flat); Triton skip 0.577/0.565/0.551/0.541 vs Triton dense 0.495/0.487/0.478/0.472 — the skip kernel never beats its dense twin; sparsity is storage-only on both lanes.
- #980 natural per-layer near-zero fraction (Qwen4 ffn/attn reservoirs, |x| < 1% amax): 8.4%–22.4% across layers 0–39, spread 14 points — a single model-wide sparsity assumption does fail per layer.
- #981 per-token dynamic sparsity: average-fitted scale 0.03759 vs row scales 0.03720 — a 1% penalty for ignoring token-level variation.
- #982 static×dynamic: both-sparse 0.03749 vs additive prediction 0.03760 and multiplicative 0.03760 — neither; the errors simply don't stack (each alone ≈ dense).
- #983 hybrid dense-outlier-channels: 0.03737 vs uniform 0.03748 — BUT the hybrid carried 78,810 nnz vs uniform 65,501 (construction flaw, disclosed): per-nnz the hybrid is not better.
- #984 sparsity only in outlier channels (30–90%): 0.03741–0.03756 — flat; the outlier channels are not where FP8 error lives.
- #985 block/scale-group misalignment (offset 16): 0.03740 vs aligned 0.03765 — misalignment costs nothing (slightly better, noise).
- #986 clustered vs dispersed: 0.03732 vs 0.03739 — no difference.
- #987 operand sensitivity (total vs dense output): V 0.7704 >> K 0.2620 ≈ Q 0.2509 — V sparsification is the destructive one; Q/K damage is absorbed by softmax renormalisation.
- #988 softmax thresholding: 1e-4 and 1e-3 change nothing (identical to 7 digits); 1e-2 IMPROVES error to 0.0391 (e4m3) / 0.0776 (e5m2) — see headlines.
- #989 induced zero fraction per layer (Qwen4 reservoirs): 0.73%–1.75% of activation values round to zero at fitted per-tensor scales.
- #990 induced zeros vs depth: layer 0 = 1.61%, mid-layers ~0.8%, layer 30 spike 1.75% — NO monotone depth trend; underflow pruning is not a depth schedule in this model.
- #991 order: prune-first = quantise-first exactly (0.037576 both) — the operations commute here.
- #992 stale scales post-pruning: stale = refit at 30% (0.03766); at 50% stale 0.03727 vs refit 0.03711 — ≤0.4% cost.
- #993 recalibration recovery: recovered share 0.11% (e4m3) / 0.34% (e5m2) of the stale error — there is almost nothing to recover.
- #994 N:M group-local vs global: 0.03734 vs 0.03752 — group-local marginally better.
- #995 2:4 by format: e4m3 0.03734 (dense 0.03743), e5m2 0.07449 (dense 0.07466) — e5m2 does not "rescue" 2:4 because e4m3 was never failing it; both are at their dense error.
- #996 per-row error spread: row-error CV 0.0625 (dense) → 0.0641 (90% sparse) — sparsity does not widen the row spread.
- #997 row imbalance (skip lane): uneven rows 0.5476 ms vs uniform-50% 0.5510 ms — imbalance costs nothing at block granularity.
- #999 token-drop scale misfit: pre-drop vs post-drop scales identical at 10% (0.03741) and 30% (0.03757) — no misfit.
- #1000 head pruning × scale scope: shared 0.03756 vs per-head 0.03756 (2 heads), 0.03720 vs 0.03760 (4 heads) — no interaction.
- #1002 vocabulary pruning: surviving-token cast error with pre-prune scale = post-prune scale exactly (0.0265765); dense 0.0264514 — pruning half the vocabulary does not shift the fitted scale (the amax token survived).
- #1004 per-layer optimal rates: every layer's error curve is flat across rates 0–0.9 (all within ~1% of dense), so the "optimal rate spread" is degenerate — uniform rates waste nothing in quantisation error.
- #1005 error-driven vs magnitude-driven allocation: 0.03709 vs 0.03699 at matched nnz (~65.5k) — magnitude allocation is as good as error-driven; no gain from error feedback.
- #1006 mask seed: seed std 0.000167 vs the 50→60% rate step 0.000201 — seed choice and a 10-point rate change are the same size: both negligible.
- #1007 adversarial sparsity (zero the largest scale groups): 0.03782 vs random 0.03726 — the adversary buys +1.5%; sparsity placement cannot weaponise FP8 error.
- #1008 concentration: outlier-concentrated 0.03750 (nnz 117,760 — construction flaw: the rate arithmetic overshot, disclosed), bulk 0.03740 (65,634), even 0.03730 (65,320) — even at unmatched nnz everything ties; concentration is not a lever.
- #1009 padding contamination: shared-scale real-token error 0.03767 (25% pad) / 0.03773 (50%) / 0.03760 (75%) vs masked-scale 0.03741 / 0.03747 / ≈0.0374 — padding with large values costs ≤0.8% through the shared scale.
- #1010 survivor placement: step-centre survivors 0.02631 vs boundary survivors 0.02779 (cast-level) — boundary placement costs +5.6% on the cast, the largest placement effect in the family, still small.
- #1011 denormal-heavy survivors: survivor rel error 0.02644 → 0.02647 as denormal fraction goes 0 → 0.9 — denormal survivors are NOT lost; they round as accurately as normal ones at these magnitudes.
- #1012 KV block eviction alignment: aligned 0.5915 vs misaligned 0.7614 (total vs dense output) — alignment with scale blocks is worth 29% of the (eviction-dominated) error.
- #1013 stale-scale share: stale vs refit differ by ≤0.00008 at all rates; the "share of damage" ratio is undefined (division by ~zero damage) at 50% — reported from absolutes: stale scales are not the damage.
- #1015 sink protection: sinks-exact 0.02760 vs sinks-FP8 0.04010 — protecting 4 sink V-rows cuts output error 31%.
- #1017 Triton masked vs zeroed: bit-identical (max diff 0.0).
- #1019 both operands 2:4: both 0.03733 vs additive 0.03730 / multiplicative 0.03730 predictions and dense 0.03743 — compounding is neither; the pattern is free on both sides at once.
- #1020 zeros through bias+scale: max |value| at zero positions = 0.0; 65,728/65,728 zeros exact.
- #1021 mask leakage via scale fitting: fit-before-mask 0.03761 vs fit-after-mask 0.03741 — leaked outliers in the fit cost +0.5%.
- #1022 double quantisation: single = double exactly (cast 0.0264097 both) — idempotent; checkpoint recompute pays no second rounding.
- #1024 crossover: none — no sparsity rate makes sparse execution beat dense on either lane at 256×512×256 (skip kernel loses to its dense twin at every rate; torch lane is sparsity-blind).
- #1025 early-exit continuers: all-token scale 0.03739 vs continuer-fitted 0.03736 — exit-driven statistic shift is negligible.
- #1026 FFN intermediate vs hidden: at 50% — 0.03775 vs 0.03751; at 90% — 0.03729 vs 0.03747 — the wide FFN tensor is not a better sparsity target in quantisation error; per-nnz error is identical by construction of the flat curve.
- #1027 criterion ranking: quantisation error — magnitude 0.03758, gradient 0.03754, random 0.03728 in FP8; FP16 all ≈0.00029 — the criteria do NOT reorder between formats in the rounding term (their real ranking lives in the damage term, cf. #970, also format-invariant).
- #1028 optimal scale for sparse weights: multiplier sweep best at ×1.5 for rates 0.3/0.5 (0.03737 vs 0.03754 at ×1.0); ×0.5 → 0.0815 — sparse weights want a slightly inflated scale; the gain is ~0.5%.
- #1030 rotated keep-patterns: rotated 0.9954 vs identical 1.0544 mean error — rotation decorrelates ~6% of the (eviction-dominated) error; second-order.

## Construction flaws disclosed (verdicts scoped accordingly)

#953 anti-aligned arm is degenerate (zero product). #983 and #1008 arms did not
match nnz across conditions. #1013's share ratio is undefined where damage ≈ 0.
None of these change the family headline: every well-formed arm in the family
lands on the same flat quantisation-error curve.
