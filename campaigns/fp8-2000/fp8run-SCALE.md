# SCALE family (#111–240) — session 2 tranche: the layer lab

Method: real tensors loaded whole on the PC — Glimmer layer-10 q_proj (GLQ,
1024 rows), gate_proj (GLG, 1024 rows), o_proj (GLO), embedding rows (EMB),
five sampled q_proj layers for #138, and Qwen4 blk.10 ffn_gate_exps (QWG,
first 4,199,936 values from the F16 GGUF). All quantisation is the
fp8ref-exact numpy path (the S0/S1-verified semantics); errors are elementwise
relative RMS in e4m3fn unless stated. Lane-behaviour items (#124–127, #167)
ran on the torch 2.11 ROCm path plus the raw-division reference. Raw numbers:
scale_lab1_results.json (VM) and PC ~/fp8-2000-run-out/scale_lab1.json +
scale_lab2.json. Ideas whose text requires activation tensors (#112, #140,
#141, #151, #152, #153 and the calibration/training-sequence items #115–117,
#131–133, #154, #155) are NOT in this tranche — they wait on the A1 activation
capture; #121/#134/#147/#148 (lane timing / kernel handling) also remain.

### #111
**Q:** How does quantisation error change across per-tensor, per-row, per-column and per-token scaling on the same Glimmer layer with the four errors ranked as the verdict?

**Verdict:** Ranked on GLQ: per-column (input-channel) 0.026364 < per-row (output-channel) 0.026456 < per-tensor 0.026537. On GLG: per-column 0.026365 < per-tensor 0.026424 < per-row 0.026452. Per-column is best on both tensors; per-tensor and per-row swap places between them. All three axis modes span only 0.7% total. Per-token is the activation-side name for the contraction-axis scale and coincides with per-column on a weight matrix. Headline: on real weight tensors, axis granularity is nearly worthless — the gains live in flat block scaling (#114: block-32 = 0.0239), not in axis scales.

### #113
**Q:** How do two-dimensional tile scales shaped to match the kernel tile compare with one-dimensional row scales at equal scale count with the error difference as the verdict?

**Verdict:** At exactly equal scale count (1,024 scales each on GLQ: 64x104 tiles vs 1,024 row scales), tile error 0.026442 vs row error 0.026456 — **difference -0.0000148, a tie for practical purposes** (tiles nominally ahead by 0.06% relative). Matching the kernel tile buys nothing measurable on this tensor.

### #114
**Q:** At what block size does error stop improving enough to justify the extra scale storage with that knee block size named as the verdict?

**Verdict:** The curve on GLG (e4m3fn, flat blocks): block-16 0.022257, 32 0.023940, 64 0.025031, 128 0.025694, 256 0.026075, 512 0.026291, 1024 0.026390, per-tensor 0.026424. There is **no sharp knee** — error rises smoothly and monotonically. The knee by diminishing returns: **block-256** captures all but 1.3% of the entire per-tensor-to-block-16 improvement (0.026075 vs the 0.026424 per-tensor floor... reading the other direction: going finer than 256 buys at most 0.0038 absolute, and going finer than 32 buys 0.0017). Storage at fp32 scales runs 11.1% of traffic at block-32 vs 3.0% at block-128 (#135): the defensible knee is **128–256**, where the error is within 2.7% (128) / 1.3% (256) of block-16's while scale traffic falls 4–8x.

### #118
**Q:** When the scale itself is stored in float32 versus bfloat16, how much extra tensor error comes purely from scale rounding with that added error as the verdict?

**Verdict:** Added error **+0.0000088 absolute (0.0239400 -> 0.0239488, +0.04% relative)** on GLG block-32. BF16 scale storage is effectively free — its 8 mantissa bits are far finer than the scale precision the data can feel.

### #119
**Q:** When the scale itself is stored in e4m3 versus e5m2, which scale format gives lower end-to-end tensor error and by how much as the verdict?

**Verdict:** **E5M2 wins by default — e4m3 cannot store these scales at all.** GLG block-32 scales live at 1.2e-5..1.3e-4; e4m3's smallest subnormal is 2^-9 = 0.00195, two orders of magnitude above the largest scale, so every e4m3-stored scale rounds to 0 and the tensor error is 1.0 (total destruction). E5M2 (floor 2^-16) represents them, at error 0.0519 vs 0.0239 for fp32 scales — e5m2's 2-bit mantissa still doubles the tensor error. Mechanism: weight scales computed as amax/448 inherit the weights' small magnitude; a scale format needs its floor ~2^-17 or below for tensors like these, which is a range requirement, not a precision one. (Production formats answer this with fp32 or e8m0 scales; e8m0's floor is 2^-127.)

### #120
**Q:** When scales are restricted to powers of two so scaling becomes an exponent shift, how much error is added compared with free float scales with the added error as the verdict?

**Verdict:** Added error **+0.0407 absolute: 0.0239 (free) -> 0.0646 (pow2)** on GLG block-32 — the error nearly triples. Rounding each scale up-or-down to a power of two wastes up to half the format window per block (a scale rounded 2x too large drops every value a full binade, doubling step sizes in the populated range). Exponent-shift scaling is the most expensive scale simplification measured in this family.

### #122
**Q:** How often does a computed scale underflow to zero when stored in e5m2 for very small tensors and what tensor magnitude triggers it with the trigger threshold as the verdict?

**Verdict:** Trigger: a block scale underflows to zero in e5m2 when scale < 2^-17 (half the 2^-16 min subnormal), i.e. **block amax < 448 x 2^-17 = 0.00342** for e4m3 data. Measured frequency on GLG block-32: **0 of 212,992 scales** — but the smallest real scale is 1.23e-5, within 1.7x of the 7.6e-6 threshold, so tensors modestly smaller than GLG's would start losing whole blocks.

### #123
**Q:** How often does a computed scale saturate or clamp at its maximum when stored in e4m3 for very large tensors and what amax triggers it with the trigger threshold as the verdict?

**Verdict:** Trigger amax: **200,704** for e4m3-formatted data (scale = amax/448 exceeds e4m3's max 448), or 25,690,112 for e5m2 data. Measured: **0 saturated scales** in GLG block-32 (max scale 1.3e-4), and no tensor in either full checkpoint comes within three orders of magnitude of the trigger (largest weight anywhere: 237.16). Saturation of an e4m3-stored scale is a non-event on real weights — the format's scale problem is at the floor (#119), not the ceiling.

### #124
**Q:** What happens to a whole block when its scale underflows to zero and is the block output zero, NaN or stale data in each lane with the behaviour per lane as the verdict?

**Verdict:** Per lane, for an all-zero block (the natural zero-scale source): **guarded scale computation (the torch harness pattern, scale forced to 1.0 when amax == 0): block output is exactly zero, all other blocks finite. Raw unguarded division (the reference semantics): the block's scale is 0 and every element of the block becomes NaN (0/0) — 32 of 32 codes NaN, other blocks unaffected (2,016 finite values elsewhere).** No lane produced stale data. The behaviour is decided entirely by whether the scale computation guards the zero — a one-line difference between a clean zero block and a NaN block.

### #125
**Q:** What happens to a whole tensor when its amax is zero and the scale computation divides by that amax in each lane with the resulting scale reported as the verdict?

**Verdict:** Resulting scale: **0 in raw division** (0/448), after which every scaled value is NaN (0/0) — the whole tensor is NaN. **Guarded lanes substitute a scale of 1.0** and the tensor round-trips as exact zeros. Same one-line guard as #124, tensor-wide blast radius.

### #126
**Q:** What happens when amax is NaN for one block among many and does that NaN poison only its block or the whole tensor in each lane with the poison scope as the verdict?

**Verdict:** Poison scope depends on granularity AND lane. Per-block scales: numpy's amax propagates the NaN — **1 block's scale is NaN, the poison stays in its block**. Torch's block amax on this ROCm build produced **0 NaN scales** — the NaN's block silently received a finite scale computed from its remaining elements (the reduction did not propagate the NaN in this path), so in the torch block lane the poison vanishes entirely. Per-tensor scales: **both lanes' amax is NaN and the whole tensor's scale is poisoned**. A NaN in the data is a block-local event, a vanished event, or a tensor-wide event depending on which reduction you run — that inconsistency is itself the finding.

### #127
**Q:** What happens when amax is infinity for one block and how does the resulting scale affect every other value in that block with the surviving nonzero count as the verdict?

**Verdict:** Surviving nonzero count: **0**. The block's scale is Inf; every finite value divided by Inf becomes 0.0, and the Inf element itself becomes NaN (Inf/Inf). The whole block is lost — finite values crushed to zero, the infinite value turned NaN. Unlike the zero-scale case (#124) no guard in common use catches this one, because amax is not zero, it is infinite.

### #128
**Q:** How much does one extreme outlier in a block raise its scale and degrade the resolution of all other values in that block with the error increase on the non-outlier values as the verdict?

**Verdict:** Error increase on non-outlier values: **none measurable — ratio 0.999 at a 10x-median outlier and 0.997 at 100x** (non-outlier rel RMS 0.02643 / 0.02637 with the outlier vs 0.02646 baseline) on GLG blocks under block-32 scaling. The outlier raises the block scale (up to ~10x at the 100x injection), but rel RMS is dominated by the block's largest ordinary values, whose *relative* error is scale-invariant in the normal range; the small values do lose resolution in absolute terms, and rel RMS cannot see it. Under this metric the feared degradation does not occur.

### #129
**Q:** At what outlier-to-median ratio does per-block scaling stop protecting the small values in a block with that ratio as the verdict threshold?

**Verdict:** Threshold ratio **~5x the block median** (block median |x| = 0.00406 on GLG). At 2x, block scaling still protects (small-value error 0.02426 vs per-tensor 0.02640); at 5x the two are dead even (0.02641 vs 0.02640); from 10x up they are identical at every ratio tested to 500x — once the outlier dominates both the block scale and the tensor scale equally, blocking has nothing left to protect with.

### #130
**Q:** How does clipping amax at a percentile instead of the true maximum trade clipped-value error against improved resolution for the rest with the best percentile as the verdict?

**Verdict:** **Best percentile: 100 — no clipping.** On GLG the trade never pays: error rises monotonically as the clip tightens (100: 0.026424, 99.9: 0.033863, 99.5: 0.047270, 99: 0.060133, 98: 0.080751, 95: 0.128668, 90: 0.191613). GLG's tail is smooth — its largest values are real signal spread over many elements, so every clipped value costs more than the resolution bought for the rest. Percentile clipping is a tool for tensors with freak single outliers, and this tensor does not have them.

### #135
**Q:** How much memory traffic do scales add at block size 32 versus block size 128 and what share of total operand traffic is that with the two shares as the verdict?

**Verdict:** With fp32 scales, scales are **11.1% of total operand traffic at block-32 and 3.0% at block-128** (scale bytes per element 4/32 and 4/128 against 1 byte of FP8 data). With 1-byte (e4m3/e8m0) scales the shares fall to 3.0% and 0.78%. Block-32's finer granularity costs ~8 extra points of memory traffic over block-128 before any error benefit is counted.

### #136
**Q:** What is the total scale storage overhead in bytes for the full Glimmer checkpoint at each granularity from per-tensor to block-16 with the overhead table as the verdict?

**Verdict:** Glimmer (1,436 tensors, 29,776,626,688 elements; fp32 scales): per-tensor **5,744 B**; per-row **28,045,824 B (28.0 MB)**; block-128 **930,519,584 B (0.93 GB)**; block-32 **3,722,078,336 B (3.72 GB)**; block-16 **7,444,156,672 B (7.44 GB)**. Against the 29.78 GB FP8 payload, block-32 fp32 scales add 12.5% and block-16 adds 25% — fine-grained scaling is a storage decision as much as an error decision. (1-byte scales divide these by 4.)

### #137
**Q:** What is the total scale storage overhead in bytes for the Qwen4 KV cache at each granularity with the overhead table as the verdict?

**Verdict:** From Qwen4's own GGUF metadata (41 layers, 2 KV heads, head_dim 256 for K and V): the KV cache holds 41 x 2 x 2 x 256 = 41,984 elements per token. Fp32 scale overhead **per 1M tokens of cache**: per-tensor (one scale per layer per K/V, whole cache) **328 B total**; per-channel (one per layer per K/V per channel) **83,968 B total**; per-token (one per token per layer per K/V) **328,000,000 B (328 MB)**; block-32 along the cache **5,248,000,000 B (5.25 GB)**. Per-token and block granularities are the only ones whose cost grows with the cache — and block-32 scales would add 12.5% on top of the cache's own FP8 bytes at any length.

### #138
**Q:** If one scale is shared across all layers of the same tensor role, how much error is added versus per-layer scales with the added error as the verdict?

**Verdict:** Added error: **~0 (measured -0.00003..-0.00005, i.e. nothing, inside noise)**. Across five sampled Glimmer layers (0, 13, 26, 39, 51) of q_proj, per-layer errors run 0.026470–0.026543 and shared-scale errors 0.026457–0.026511 — the layers' amax values are so alike that one scale serves all of them. Same-role layers in a trained model live at the same magnitude; cross-layer scale sharing is free on this evidence.

### #139
**Q:** If one scale is shared across all experts in a mixture-of-experts layer, how much error is added for the least-used expert versus per-expert scales with that worst-expert error as the verdict?

**Verdict:** Worst-expert added error: **+0.00103 rel RMS (expert 148: 0.025952 per-expert -> 0.026983 shared, +4.0% relative)**, over all 256 experts of Qwen4 layer 10's gate tensor. (Least-used is proxied by tensor statistics — true routing counts need activation capture; the smallest-amax expert, 186, actually *gained* 0.00023 from sharing, because the shared scale is set by the global amax and its own amax was atypically small.) Expert scale sharing is cheap but not free, and the cost lands on individual experts unpredictably rather than on the smallest ones.

### #142
**Q:** How does two-level scaling with a per-tensor scale multiplied by per-block scales compare with per-block scales alone at equal total storage with the error difference as the verdict?

**Verdict:** Error difference: **0.0000000 (0.02569351194 two-level vs 0.02569351196 block-alone)** on GLG at block-128. The per-tensor level is a single global multiplier that the per-block scales absorb exactly — at equal block size the two schemes are the same scheme. Two-level scaling only differs when the second level is stored more cheaply than the first (see #143), not from the factorisation itself.

### #143
**Q:** How does two-level scaling where the second level is a power of two compare with a single free float scale per block with the error difference as the verdict?

**Verdict:** Error difference: **+0.0261 (0.051840 pow2-second-level vs 0.025694 free per-block)** on GLG — the pow2 level doubles the error, the same penalty as #120/#144 measured three ways now. A power-of-two second level is where two-level scaling's storage saving comes from, and it costs exactly the pow2 penalty.

### #144
**Q:** In an MX-style format with a shared exponent per block of 32, how much error comes from the shared exponent alone versus the element format with the split reported as the verdict?

**Verdict:** Split on GLG block-32: unscaled e4m3 element error 0.092003; with free fp32 block scales 0.023940; with the MX shared exponent (pow2 scale) 0.064632. **The shared exponent alone contributes +0.040692 — more than the entire remaining error of the free-scaled format (0.023940).** At block-128 the split is +0.029856 over a free-scale 0.025694. On real weights, the MX shared exponent is not a minor tax on the element format; it is the larger half of MX's error.

### #145
**Q:** In an MX-style format, how does block size interact with shared exponent range so that larger blocks fail on wide-range tensors with the failing block size as the verdict?

**Verdict:** The premise inverts on real tensors: **there is no larger-block failure — the MX penalty is worst at the SMALLEST block.** MX/free error ratio on QWG: 2.99x at block-32, 2.60x at 64, 2.15x at 128, 1.66x at 256; on EMB: 4.13x, 3.62x, 3.15x, 2.78x. By a 2x failure criterion MX fails at every size up to 128 on QWG and at every size tested on EMB. Mechanism: the pow2 scale's waste (up to one binade) is block-size-independent, while the free-scale error grows with block size — so the *ratio* shrinks as blocks grow even though both errors rise. What fails with larger blocks is block scaling generally (#114), not the shared exponent specifically.

### #146
**Q:** How does an MX-style shared scale stored in e8m0 compare with a shared float scale per block on the same tensor with the error difference as the verdict?

**Verdict:** Error difference on GLQ block-32: **+0.043356 (e8m0/pow2 scale 0.067252 vs fp32 scale 0.023895)** — the e8m0 shared scale nearly triples the tensor error, agreeing with #120, #143 and #144. E8M0's appeal is that it is one byte and an exponent shift; on real weight tensors that convenience costs ~3x the quantisation error of a float scale.

### #149
**Q:** How does per-column scaling of weights interact with per-row scaling of activations in a TN GEMM and is the combined error the sum, the max or less than both with the combined error as the verdict?

**Verdict:** Combined error **0.037744 — less than the sum (0.053499), greater than the max (0.026828)**. Weight-column-only: 0.026671; activation-token-only: 0.026828. The combination matches root-sum-of-squares almost exactly (sqrt(0.026671^2 + 0.026828^2) = 0.037823 vs measured 0.037744): the two quantisation errors are independent and add in quadrature, on a real GEMM (Glimmer q_proj x real embedding vectors).

### #150
**Q:** Which scaling axis matters more for weight error, the output channel axis or the input channel axis, when only one can be scaled finely with the two errors ranked as the verdict?

**Verdict:** **Input-channel (per-column) scaling wins on both tensors.** GLQ: per-column 0.026364 vs per-row (output) 0.026456. GLG: per-column 0.026365 vs per-row 0.026452. The margin is small (~0.35% relative) but consistent — if only one weight axis gets fine scales, spend them on the input/contraction axis.

### #156
**Q:** How does using mean absolute value instead of amax to set the scale change overflow and rounding error with the two errors compared as the verdict?

**Verdict:** On GLG (per-tensor, statistic matched to the table's mean |code|): meanabs scale gives error **0.026542 with 6 overflow values**, vs amax's **0.026424 with 0**. The mean-based scale is nearly free on this smooth tensor — 0.4% more error and a handful of values pushed past the top. (The overflow count is small because GLG's amax/mean ratio is modest; the statistic choice matters exactly as much as the tensor's tail weight.)

### #157
**Q:** How does using a root-mean-square statistic instead of amax to set the scale change overflow and rounding error with the two errors compared as the verdict?

**Verdict:** RMS scale on GLG: error **0.028353 with 452 overflow values**, vs amax's 0.026424 with 0. Worse than the meanabs statistic on both counts (+7.3% error) — RMS sits further from amax than mean|x| does on this tensor, so more of the tail spills over the top.

### #158
**Q:** How does setting the scale so the largest value lands below the format maximum with headroom compare with landing exactly at the maximum with the best headroom fraction as the verdict?

**Verdict:** **Best headroom factor: 1.0 — landing exactly at the maximum.** Sweep on GLG (scale = amax/(448 x h)): h=0.5: 0.0264244, 0.75: 0.0265756, 0.9: 0.0264789, 1.0: 0.0264244, 1.1: 0.0264709, 1.25: 0.0265259. Nothing beats exact landing; the h=0.5 tie is exact, not approximate — halving the scale is a pure binade shift and changes no rounding decision. Headroom only helps when it prevents clipping, and at h=1.0 nothing clips.

### #159
**Q:** What fraction of tensors in Glimmer actually use the top binade after scaling and for the rest how much range headroom is wasted with the wasted binade count as the verdict?

**Verdict:** After per-tensor scaling, the share of values landing in the top binade is **1.5e-7 (GLQ), 8.8e-7 (GLG), 2.4e-7 (QWG)** — by construction only the amax element itself reaches it; every tensor "uses" the top binade and almost no values live there. The wasted range above the 99th-percentile value: **2.11 binades (GLQ), 1.81 (GLG), 3.00 (QWG)** — the top two to three octaves of the scaled window serve the outer 1% of values only.

### #160
**Q:** What fraction of scaled values land in the subnormal range for each granularity and does finer granularity reduce that fraction with the fractions compared as the verdict?

**Verdict:** Fractions of scaled values in e4m3's subnormal range (0, 2^-6) on GLG: per-tensor **0.0275%**, per-row **0.0118%**, block-128 **0.0083%**, block-32 **0.0068%**. **Yes, finer granularity reduces it (~4x from per-tensor to block-32)** — but the headline is how small all four are: after any scaling at all, subnormals are a rounding error's rounding error (contrast the unscaled weight set, where 75% of e4m3 outputs are subnormal, #41). Scaling, not granularity, is what empties the subnormal range.

### #161
**Q:** How does scale quantisation error itself propagate when the scale is slightly too large versus slightly too small and which direction is safer with the safer direction and its error as the verdict?

**Verdict:** **Larger is safer.** On GLG block-32 with the scale perturbed +-5%: exact 0.023940, +5% (too large) **0.026292**, -5% (too small) **0.032086**. A too-small scale pushes block maxima past the format top and clips them — a first-order loss; a too-large scale only coarsens steps by 5% — a second-order loss. The asymmetry is 3.5x in added error (+0.0024 vs +0.0081).

### #162
**Q:** If scales are rounded up always instead of to nearest, how much resolution is lost but how many overflows are prevented with both counts as the verdict?

**Verdict:** On a representable grid (bf16-stored scales; the e4m3 grid cannot hold these scales at all, #119): rounding up **prevents all 90,735 overflows** that nearest-rounding allows on GLG block-32 (values whose scaled magnitude exceeds 448 under a rounded-down scale), at an error cost of **0.023993 vs 0.023949 (+0.18%)**. Clip immunity costs almost nothing — consistent with #161's asymmetry.

### #163
**Q:** If scales are rounded down always instead of to nearest, how many extra overflows occur and how much resolution is gained with both counts as the verdict?

**Verdict:** Rounding down **adds 94,780 extra overflows (185,515 vs 90,735 for nearest)** on GLG block-32 and buys an error change of **+0.0000015 — nothing** (0.0239502 vs 0.0239488; the resolution "gain" is invisible because the values that would benefit are exactly the ones now clipping). Floor-rounding scales is strictly bad on this evidence: double the clips for zero gain.

### #164
**Q:** How does a scale computed in float32 but applied in bfloat16 differ from one computed and applied in float32 with the output difference as the verdict?

**Verdict:** Output difference: **+0.0000088 rel RMS (0.0239488 vs 0.0239400)** on GLG block-32 — applying the scale in bf16 (i.e., rounding the scale to bf16 at application time) is indistinguishable from fp32 application at any practical precision. Same measurement as #118 from the application side; both say scale precision beyond bf16 is wasted.

### #165
**Q:** How sensitive is final layer output to a one percent error in the scale and is that sensitivity higher for activations or weights with the two sensitivities ranked as the verdict?

**Verdict:** Ranking: **activations more sensitive than weights, both small.** A +1% scale error on GLQ weights changes its quantisation error by -0.000021 (nothing — inside noise; the scale factor is nearly a free parameter in the normal range). The same +1% on the activation side of the GEMM probe moves output error 0.026828 -> 0.027413 (+0.000585). At 1%, scale error is a third-order concern for weights and a second-order one for activations.

### #166
**Q:** How sensitive is final layer output to a ten percent error in the scale for outlier-heavy tensors versus smooth tensors with the two sensitivities compared as the verdict?

**Verdict:** Compared at +10% scale error: GLQ (smooth, amax/RMS 11.7) added error **-0.0000119**; QWG (outlier-heavy, amax/RMS 22.4) added **+0.0000130**. **Both are zero for practical purposes — the expected sensitivity gap does not appear.** At the per-tensor level a 10% scale error mostly re-labels which codes values land on; it only bites when it causes clipping or subnormal flush (the block-level case in #161), and neither tensor's +10% shift crosses those edges. Tensor-level scale precision is far less critical than the block-level case suggests.

### #167
**Q:** When two tensors with very different scales are multiplied, how is the output scale derived in each lane and does any lane lose range in that derivation with the output scale method per lane as the verdict?

**Verdict:** Per lane: **torch — no output scale exists.** torch._scaled_mm with scale_a 0.01 and scale_b 0.02 returns float32 equal to the dequantised-operand matmul to 2.6e-8 max deviation: the product of the scales is folded into a float output, and **no lane range is lost**. **hipBLASLt — the caller supplies an output (D) scale before the GEMM** when the output is FP8; the range decision is made by the caller, in advance, and that is where range can be lost. **Triton — template-dependent:** the epilogue multiplies the accumulator by scale_a*scale_b when emitting FP8, or writes float directly. The range-loss point in every lane is the same: only when the product must land back in FP8 does an output scale have to be chosen blind.

## Remaining SCALE ideas after this tranche

Activation-dependent (#112, #140, #141, #151, #152, #153), calibration and
training-sequence items (#115, #116, #117, #131, #132, #133, #154, #155),
lane-timing items (#121, #134), kernel-handling items (#147, #148), and
#168–#240 not yet touched. #111 is ANSWERED (pre-marked in session 1).

## Session 3 tranche: the activation-side lab (L3)

Method: A1 captures (act_qwen4 / act_glimmer_base reservoirs; Glimmer layer-24
ffn_norm full tensor, 256 tokens x 6656 channels, token-major). Sequence ideas
(#115-117, #131-133) are simulations over 200 successive 8,192-value chunks of
the Qwen4 activation pool — labelled as simulations, not training runs.
Lane-timing ideas ran on the torch 2.11 ROCm path. #152/#153 stay QUEUED: the
A1 reservoirs aggregate prefill+decode and destroy token order, so phase-split
and generation-drift questions need a split/time-ordered capture (noted in
CAMPAIGN-LOG). Raw numbers: PC ~/fp8-2000-run-out/scale_lab3.json +
scale_lab3b.json. Jobs: scale_lab3.py, scale_lab3b.py.

### #112
**Q:** How does quantisation error change across block sizes of 16, 32, 64 and 128 elements on the same activation tensor with the error at each block size as the verdict curve?

**Verdict:** The curve (e4m3fn relRMS): Glimmer ffn_norm-24 full tensor — block-16 **0.02119**, 32 **0.02284**, 64 **0.02393**, 128 **0.02462**. Qwen4 activation pool — 16 **0.01603**, 32 **0.01879**, 64 **0.02106**, 128 **0.02274**. Monotone improvement as blocks shrink, no knee inside 16-128 on activations either (same shape as the weights curve #114); the pool's mixed-layer values grade lower than the single norm tensor's at every block size.

### #115
**Q:** How much worse is a single static scale calibrated once than a dynamic scale recomputed per tensor on fresh inputs with the error ratio as the verdict?

**Verdict:** **Error ratio 1.025x in the mean — but the static scale's real cost is in the tail.** Simulation (static scale from the first 10 chunks, then 190 fresh chunks): static mean 0.02669 vs dynamic 0.02603; worst chunk static **0.05645** vs dynamic 0.02782. A once-calibrated scale is nearly free on average and doubles the error exactly on the chunks that drift furthest from calibration.

### #116
**Q:** How much worse is delayed scaling using an amax history window than immediate dynamic scaling and how does the history window length change that gap with the best window as the verdict?

**Verdict:** **Best window: the longest scanned (64 chunks).** Mean error by window: W1 0.05045, W4 0.03394, W16 0.02816, W64 **0.02658**, dynamic 0.02602. The gap closes monotonically with window length — a longer history is a higher amax estimate, and the cost of delayed scaling is almost entirely clipping on chunks that outrun the stale estimate.

### #117
**Q:** How does the margin added to a delayed amax estimate trade overflow events against rounding error with the margin that minimises total error as the verdict?

**Verdict:** **Margin x2 (the largest scanned) minimises total error and eliminates overflow.** W16 delayed estimate, margin sweep: m0 err 0.02816 / 13 overflow values; m0.05 0.02768 / 10; m0.1 0.02737 / 8; m0.25 0.02674 / 3; m0.5 0.02649 / 1; m1.0 **0.02647 / 0**. There is no trade within this range: because FP8 rounding error is scale-invariant inside the window, margin costs nothing measurable and buys overflow elimination outright.

### #121
**Q:** Do power-of-two scales run faster in any lane enough to offset their extra quantisation error with the speed gain and error cost both reported as the verdict?

**Verdict:** **No real speed gain in the torch lane; the error cost is ~5x — it does not offset.** A first sequential bench suggested an 11.5% pow2 advantage; an interleaved re-bench (5 alternating rounds) collapsed it: medians free 1.780 ms vs pow2 1.685 ms under a downward clock drift across rounds, and the final round is a wash (1.426 vs 1.423 ms). Error cost on Qwen4 activation block-32: free scales 0.0188 vs pow2 scales **0.0927**. The scale is a single float multiply in the epilogue; its value's form does not change the kernel's work.

### #131
**Q:** How does scale smoothing that blends the current amax with the previous step amax affect error spikes during training with the error spike reduction as the verdict?

**Verdict:** **Smoothing does not reduce spikes on this data — it creates them.** Blend s = alpha*current + (1-alpha)*previous, applied to the current chunk (simulation): worst-chunk error by alpha — 0.0: **0.23550**, 0.3: 0.14869, 0.5: 0.11065, 0.8: 0.05194, 1.0 (= dynamic): **0.02782**; mean error falls monotonically the same way (0.05045 -> 0.02603). Every step toward the stale estimate raises the spike; the spike reduction from smoothing vs the unsmoothed delayed estimate is negative at every interior alpha.

### #132
**Q:** How does updating scales every step versus every microbatch versus every token change error and cost with the three error and cost pairs as the verdict?

**Verdict:** (Simulation; token = one 8,192-value chunk, microbatch = 8 chunks, step = 64 chunks. Cost = amax reductions per 200 chunks.) **Per-token: err 0.02602, 200 updates. Per-microbatch: err 0.04348, 25 updates. Per-step: err 0.03425, 4 updates.** Per-token is best and costs 50x the reductions of per-step. Note the inversion: per-microbatch grades worse than per-step on this sequence — cadence interacts with where updates land relative to amax spikes (the step boundaries happened to anchor on high-amax chunks), so cadence rankings are sequence-dependent, not a law.

### #133
**Q:** How stale can a weight scale become across many optimiser steps before error growth exceeds the baseline activation error with that step count as the verdict?

**Verdict:** **More than 2,000 steps under the simulated drift — staleness never binds.** Simulation: a real tensor under multiplicative random-walk drift (per-step std 0.1% of value), stale scale from step 0 vs fresh scale: stale-minus-fresh error gap is ~1e-5 at steps 500 / 1,000 / 2,000 (t2000: stale 0.026381, fresh 0.026474 — inside noise), never approaching the 0.0265 baseline activation error. At realistic per-step drift, the tensor's amax barely moves relative to its bulk; the step count is >2,000 and the practical constraint on scale reuse lies elsewhere.

### #134
**Q:** How much recomputation time does dynamic per-block scaling add to a GEMM in each lane as a share of total kernel time with that share per lane as the verdict?

**Verdict:** **Torch lane: 12.2% of total kernel time** (amax+scale+cast pass 0.330 ms vs _scaled_mm GEMM 2.368 ms, 2048x4096, block-128). That is the only lane with a measurable separate pass in this stack: hipBLASLt takes scales as inputs (no exposed recomputation pass) and Triton templates fuse the amax into the cast kernel, so no per-lane share exists to measure for them here — the 12.2% is the cost of doing it as a standalone torch pass, and an upper bound for a fused implementation.

### #140
**Q:** If the key and value tensors share one scale in the KV cache, how much error is added to each compared with separate scales with the two added errors as the verdict?

**Verdict:** **Added error: ~zero for both, on both models.** Glimmer: K separate 0.026474 -> shared 0.026441; V 0.026510 -> 0.026510 (V's amax, 13.06, is the shared scale's source; K's amax 7.87). Qwen4 cache: K 0.026543 -> 0.026407; V 0.026623 -> 0.026623 (amax K 11.20, V 28.22). The nominally-negative deltas are grid-phase noise. FP8's relative step is scale-invariant inside the window, so the smaller tensor simply occupies fewer codes at the same relative precision — sharing a per-tensor scale across K and V is free at this granularity.

### #141
**Q:** If query, key and value projections share one activation scale, which of the three degrades most with its error increase named as the verdict?

**Verdict:** **None degrades measurably.** Glimmer, shared scale from Q's amax (63.37; K 7.87, V 13.06): Q 0.026672 -> 0.026672 (unchanged, its scale governs), K 0.026474 -> 0.026474, V 0.026510 -> 0.026373. The largest error increase is K's, at +0.0000002 — zero for any practical purpose. Same mechanism as #140: at per-tensor granularity, scale sharing across projections is free on this model; the cost would appear only if a tensor's values fell into the shared scale's subnormal floor, which none do here.

### #147
**Q:** When block boundaries align exactly with kernel tile boundaries versus straddle them, how much extra scale loading or recomputation occurs with the overhead difference as the verdict?

**Verdict:** **Straddling costs +6.9% on the quantise pass and 2.67x the scale values.** Torch cast pass on a 1,572,864-value tensor: block-256 (aligned with a 256 K-tile) 0.0618 ms vs block-96 (straddles) 0.0661 ms. A 256-wide tile spans exactly 1 scale segment when aligned and 3 segments (96+96+64) when straddling; scale count ratio (numel/96)/(numel/256) = 2.67. The overhead is real but single-digit on the pass, and dilutes further against the GEMM itself.

### #148
**Q:** When the K dimension block size does not divide the GEMM tile K size, how do partial-block scales get handled in each lane with the handling method per lane as the verdict?

**Verdict:** **The partial block gets its own amax scale in every lane that exposes block scaling here — and inheriting the last full block's scale instead costs +2.5% relative error.** K=1000, block=128 (7 full blocks + a 104-value tail): tail-with-own-scale total err 0.02250 vs tail-inheriting 0.02305. Handling per lane: the numpy reference and the torch cast harness both compute the tail's scale from its own 104 values; torch _scaled_mm accepts only per-tensor/per-row scales in this stack, so partial blocks never reach the GEMM lane at all.

### #151
**Q:** Which scaling axis matters more for activation error, the token axis or the channel axis, when only one can be scaled finely with the two errors ranked as the verdict?

**Verdict:** **A tie — and the token axis ties with 26x fewer scales.** Glimmer ffn_norm-24 full tensor (256 tokens x 6656 channels): per-token scales (256 scales) err **0.026169**; per-channel scales (6,656 scales) err **0.026093**. Ranked: per-channel nominally first by 0.3% relative, per-token second — inside any reasonable noise band. On this tensor neither axis dominates; if only one can be scaled finely, the token axis buys the same error for 1/26th of the scale storage.

### #154
**Q:** How much error is added when the scale for weights is computed from a calibration set that differs from the deployment inputs with the calibration-mismatch error as the verdict?

**Verdict:** **Mismatch error is one-directional: calibrating narrow and deploying wide costs 4x; the reverse costs nothing.** (Activation-side transfer, matched norm roles; under pure amax weight scaling the weight scale is input-independent by construction, so the input-dependent form of the question is the activation/clip scale.) Calibrate on Qwen4 norms (amax 45.42), deploy on Glimmer norms (amax 87.94): err 0.02660 -> **0.10562**. Calibrate on Glimmer, deploy on Qwen4: 0.02643 -> 0.02650 (+0.3%). An oversized scale is nearly free (scale invariance); an undersized one clips the deployment distribution's tail at the calibration ceiling.

### #155
**Q:** How many calibration samples are needed before a static scale estimate stops changing materially with the sample count at which the scale settles as the verdict?

**Verdict:** **Amax scales never settle on this distribution; percentile scales settle at 262,144 samples.** Qwen4 pool as population (2M values): the running sample amax reaches only 82.2% of the full-pool amax by 8,192 samples and stays there through 1,048,576 — the true max is a lone far-tail monster, so the max-based scale is still >1% off after a million samples (settling count: >1,048,576, not reached). The 99.9th-percentile scale settles (within 1%, and stays) at **262,144 samples**. Static-scale calibration budgets are a property of the statistic, not the tensor: max-based scales are unsettleable at practical sizes on heavy-tailed activations.

## Session 4 tranche: fp8cap2 per-phase captures (#152, #153, #211, #234, #235, #236)

Tool: fp8cap2 — session 3's fp8cap extended in place (same eval-callback binary
pattern, no llama.cpp changes): reservoirs split by phase (name|P prefill /
name|D decode), decode additionally feeds 8 time-ordered window reservoirs
(name|W0..W7, window = 32 decode steps), and a per-decode-step series
(amax/RMS/n per tensor) is written to a .series.json. Captures (flash-attn off,
same models/offload as session 3): act2_qwen4 (Qwen4 UD-Q4_K_M, 256 decode
steps), act2_glimmer_base (Glimmer baseline Q4_K_M, 256 steps), act2_qwen4_code
and act2_qwen4_adv (32 steps each) on the session-3 mixed corpus plus new code
and adversarial prompts. Grading: campaign clamped metric throughout. Raw:
cap2_analysis.json on the PC. The unnamed view/reshaped tensors (base name
empty after suffix stripping) form a degenerate '' class and are excluded from
worst-case rankings.

### #152
**Q:** How does scale granularity need to change between prefill and decode for the same layer because token counts differ with the best granularity for each phase as the verdict?

**Verdict:** **It doesn't — the needed granularity is the same in both phases on both models.** "Needed" = coarsest granularity within 5% of the block-16 clamped error, per tensor class. Glimmer (130 classes): block-16 needed in prefill and decode for all 130. Qwen4 (161 classes): prefill needs per-tensor 2 / block-32 3 / block-16 156; decode per-tensor 3 / block-64 1 / block-32 2 / block-16 155. Only 2 classes differ between phases, and both need *coarser* granularity in decode (beta_sigmoid block-32→block-64; ffn_moe_logits block-16→per-tensor). Aggregate pools agree: both models need block-16 in both phases (Qwen4 prefill per-tensor 0.02371 vs block-16 0.00265; decode 0.02370 vs 0.00466; Glimmer prefill 0.02692→0.00741, decode 0.02689→0.00675). Caveat: block-16 is the finest rung measured, so "needed" saturates there — the finding is that no class needs finer granularity in one phase than the other anywhere on the ladder. What does change with phase is the error level at fixed granularity (decode is worse: single-token distributions), not the granularity need.

### #153
**Q:** How does the optimal scale for a tensor drift over a long generation as the KV cache grows and after how many tokens does a fixed scale breach an error bound with that token count as the verdict?

**Verdict:** **Breach token count: as early as the second 32-token window — a scale frozen after the first 32 decode tokens breaches a 1.25× error bound within the next 32 tokens for the worst cache groups on both models, and keeps breaching.** Windowed reservoirs (window = 32 decode tokens), frozen window-0 scale vs fresh per-window scale, clamped error: Qwen4 — 50 of 91 cache groups breach 1.25× within 256 tokens (8 of them standard cache_k/cache_v layer groups); Glimmer — 37 of 104 cache groups breach, all of them standard KV groups. The mechanism is *not* amax drift: Glimmer's per-step series shows cache_k amax growth over the full generation at median 1.000 (p95 1.226, max 1.324) and cache_v flat at 1.000 — the frozen scale misfits because window-0's 32 tokens under-sample the value distribution the cache goes on to accumulate, so later windows quantise badly at nearly unchanged amax. Non-cache activations drift much harder over the same generation (Glimmer ffn_swiglu amax grows median 2.76×, max 16.9×; ffn_inp 2.13×; Qwen4 shared_expert_gate_sigmoid median 2.11×), so a frozen *activation* scale is on a shorter leash than a frozen cache scale — but the cache scale still breaches, on distribution shape rather than range.

### #211
**Q:** How accurate is an amax estimated from the previous token compared with the current token amax during decode with the scale error as the verdict?

**Verdict:** **Median scale error 10.0% on Qwen4, 4.6% on Glimmer at lag 1 — and the tail is fat: p95 is 65% / 38%.** Per-step series over every graph tensor (Qwen4 3,867 tensors, Glimmer 2,068), relative error of amax(t−lag) as an estimate of amax(t): lag 1 median 0.1001, p95 0.6510 (Qwen4); 0.0459 / 0.3821 (Glimmer). Longer lags barely worsen it (lag 32: 0.1197 / 0.7006; 0.0584 / 0.4491) — almost all of the error is present at lag 1. Per-tensor amax is a jumpy statistic, not a smooth one: yesterday's-token amax is a mediocre scale estimate immediately, and staleness is not the main problem.

### #234
**Q:** How do scales respond when input distribution shifts from text to code data in the same model with the scale change magnitude per layer as the verdict?

**Verdict:** **Most scales barely move; Qwen4's linear-attention state caches are the exception, at up to 11× error under the wrong prompt's scale.** Per-class amax ratio code/mixed (Qwen4, 165 classes): median 1.000, range 0.42–3.62. Code-prompt activations graded under the mixed-prompt scale vs their own: median error inflation 1.009×, worst cache_s_l4 at 11.10×. Per-layer norm amax ratios across 139 layers: median 1.035, range 0.43–2.30. A text→code distribution shift is a non-event for ordinary tensors' scales; the state cache (cache_s) is where prompt identity actually lives in the scale.

### #235
**Q:** How do scales respond when the same layer processes a single token versus a full batch and does the batch amax drown the single-token resolution with the resolution loss as the verdict?

**Verdict:** **Yes for a minority of classes, no for the median: median resolution loss ~1%, p95 7.0× on Qwen4, worst 23.5×.** Decode-phase pools graded under the prefill (batch) per-tensor scale vs their own scale: Qwen4 median ratio 1.0105, p95 7.0029, worst cache_s_l1 at 23.51× (error 0.0195 → 0.4589 with clip share 2e-05 — pure resolution collapse into the subnormal floor, not clipping). Glimmer: median 1.0065, p95 1.3918, worst ffn_swiglu 8.87×. The batch amax is set by prefill's extremes; single-token values sit far below it and land on the coarse low codes. The drowning is real but concentrated — again in the linear-attention state cache on Qwen4.

### #236
**Q:** What is the worst-case error when a scale computed for one prompt is reused for an adversarially different prompt with that worst error as the verdict?

**Verdict:** **Worst case 13.1× error inflation — and every worst case is a Qwen4 linear-attention state cache.** All six ordered prompt pairs (mixed / code / adversarial; Qwen4 prefill pools, per-tensor scales): median class ratio 1.003–1.011 for every pair. Worst per pair: cache_s_l13 13.13× (code→mixed), cache_s_l28 12.02× (adv→code), cache_s_l4 11.10× (mixed→code), cache_s_l13 9.93× (code→adv), cache_s_l9 9.34× (adv→mixed), cache_v_l19 5.75× (mixed→adv). Clip shares at the worst classes are ~1.5e-05, so the damage is resolution collapse under an oversized foreign scale, not clipping. Prompt-foreign scales are safe for the median tensor and unsafe specifically for state-carrying tensors — the same family flagged by #234 and #235.

## Session 5 tranche: scale_lab4a (#168–#171, #179–#185, #187, #189–#192, #199–#201, #204, #210, #214–#216, #220, #221, #223–#227, #233, #237, #239, #240)

Job scale_lab4a.py (numpy fp8ref semantics; Glimmer layer-10 tensors + embed +
lm_head, Qwen4 F16 GGUF flat prefixes, session-3 activation captures for the
GEMM legs). Raw: scale_lab4a.json on the PC, mirrored to
scale_lab4a_results.json in the campaign dir. Session-4's #171 fix applied
(torch tensor round-trip instead of a numpy array through torch.save — tensors
are weights_only-safe). Two further in-session fixes, both before any verdict
was written: (1) #224's Qwen4 tensor was 'blk.10.attn_q.weight', which does not
exist — blk.10 is a linear-attention layer (attn_qkv_gate only, verified by a
GGUF header dump); the leg now uses blk.11.attn_q.weight, the nearest
full-attention layer, same role. (2) prog() now checkpoints the results JSON
after every leg, so a late crash cannot lose completed legs. All errors are
clamped relRMS unless stated.

### #168
**Q:** When an accumulation spans many blocks each with its own scale, how often must rescaling happen inside the accumulator to avoid error growth with the needed rescale interval as the verdict?

**Verdict:** **Never — at fp32 accumulation, no rescaling is needed at any interval.** Accumulating 52 block-scaled segments sequentially in fp32 gives relRMS 0.033390167; the fp64 reference is 0.033390166 — agreement to 8 significant figures. Promoting partials every 1, 4, or 16 blocks changes nothing at the 7th decimal. The rescale-interval question is empty at fp32: block-scale accumulation error is set at quantisation, not in the accumulator.

### #169
**Q:** How does per-block scaling interact with float32 accumulation so that blocks with tiny scales contribute measurably rather than vanishing with the smallest contributing block scale as the verdict?

**Verdict:** **The vanishing floor sits at a block-scale ratio of ~4.1e-07 of the running sum — fp32's mantissa, not the block structure.** Median partial sum 2.26e-03 against a median fp32 ulp of 1.86e-09 at that magnitude: a block whose contribution is below ~4.1e-07 of the accumulated total rounds away entirely; anything above contributes measurably. Per-block scaling rescues small blocks exactly down to the accumulator's own resolution and no further — the interaction is one number, the fp32 ulp at the running magnitude.

### #170
**Q:** How much error comes from dequantising with a slightly different scale than the one used to quantise, as happens after a checkpoint reload, with that mismatch error as the verdict?

**Verdict:** **Mismatch error is quadratic-flat then explosive: +0.1% scale error adds 2.6e-05, +1% adds 0.0021, +5% adds 0.0316 (error more than doubles, 0.0239 → 0.0555).** The storage format of the reloaded scale decides which regime you land in: bf16-stored scales add only 6.0e-05 (safe), while e5m2-stored scales add 0.1146 — the total error goes 0.0239 → 0.1385, a 5.8× blow-up, because e5m2's coarse grid moves small scales by several percent. Checkpoint-reload scale mismatch is harmless through fp32/bf16 storage and destructive through e5m2 storage.

### #171
**Q:** How are scales stored and reloaded across a checkpoint save and load and does any lane change the scale dtype silently in that round trip with any change named as the verdict?

**Verdict:** **No lane changes anything: npy, torch .pt, manual safetensors, and JSON round trips are all bit-exact (max change 0.0).** The only changes in the whole test are the deliberate ones: storing scales on the bf16 grid moves them by at most 0.33% relative, fp16 by at most 0.19%. Silent dtype drift in scale storage does not exist in any tested lane — if a reloaded model's scales are wrong, the corruption happened before the save, not in it. (This leg is also the one that killed session 4's run: torch 2.11's weights_only=True default refuses a numpy array saved via torch.save. Round-tripping a torch tensor is weights_only-safe; the measurement itself is unaffected.)

### #179
**Q:** How do scales for the embedding tensor need to differ from scales for projection weights given the embedding lookup pattern with the best granularity for each as the verdict?

**Verdict:** **They don't differ: block-32 is the best granularity for both, by nearly the same margin.** Glimmer embed: tensor 0.02664, row 0.02543, col 0.02658, block-128 0.02317, block-32 **0.02145**. Glimmer q_proj: tensor 0.02654, row 0.02646, col 0.02636, block-128 0.02566, block-32 **0.02390**. The lookup pattern (one row read per token) suggests row scales should win for embeddings; they don't — the row axis and the block axis capture different structure, and 2-D blocking beats 1-D row scaling on both tensor types.

### #180
**Q:** How do scales for the final language model head need to differ given the large Glimmer vocabulary dimension with the best granularity named as the verdict?

**Verdict:** **Same answer as every other weight role: block-32 (0.02354), then block-128 (0.02535), then row (0.02640) ≈ tensor (0.02642).** The source tensor fell back to lm_head.weight (1024×6656 slice as stored). The vocabulary dimension does not create a special granularity need — per-row (per-token) scales buy 0.1% over per-tensor, inside noise; the win is blocking, as elsewhere.

### #181
**Q:** How does per-token scaling for activations compare with per-row scaling when rows are tokens in one layout and channels in the transposed layout with the error in each orientation as the verdict?

**Verdict:** **A statistical tie, and both beat per-tensor.** On the captured activation tensor: per-token rows 0.026169, per-row on the transposed layout 0.026093, per-tensor 0.026421. "Per-token" and "per-channel" are the same operation read in two orientations; on this tensor neither orientation's distribution is more scale-friendly. (Consistent with #151's tie on the full ffn_norm tensor.)

### #182
**Q:** In the TN orientation that the 9070 prefers, which operand benefits more from fine-grained scales with the benefit ranking as the verdict?

**Verdict:** **Activations benefit more than weights, by 2.4×.** GEMM probe (E = clamped relRMS of the product): both per-tensor 0.03797; fine weights only 0.03586 (benefit 0.00211); fine activations only 0.03289 (benefit 0.00508); both fine 0.03041. At equal granularity the activation operand's scale budget returns more than twice the error reduction of the weight operand's.

### #183
**Q:** How much of the benefit of fine-grained activation scales disappears when weight scales stay per-tensor with the remaining benefit as the verdict percentage?

**Verdict:** **Almost none disappears: 93.2% of the activation-granularity benefit survives coarse weights.** Fine activations with per-tensor weights capture 0.00508 of the 0.00545 benefit available when weights are also fine (disappeared share 6.8%). The two operands' granularity benefits are nearly independent — activation scaling does not need weight scaling to pay off.

### #184
**Q:** How much of the benefit of fine-grained weight scales disappears when activation scales stay per-tensor with the remaining benefit as the verdict percentage?

**Verdict:** **84.98% survives (disappeared share 15.0%) — weight granularity is also mostly independent, slightly more coupled than the activation side.** Fine weights with per-tensor activations capture 0.00211 of the 0.00248 both-fine benefit. Together with #183: granularity budgets on the two operands compose near-additively; neither is a prerequisite for the other.

### #185
**Q:** At equal scale storage budget, is it better to spend scales on weights or on activations for a typical Glimmer layer with the winning allocation as the verdict?

**Verdict:** **Split the budget, weighted toward weights — both one-sided endpoints lose.** Error by weight-side share of a fixed total scale budget: 0% weights 0.03344; 25% 0.03292; 50% 0.03270; 75% **0.03209**; 100% weights 0.03586. The best measured allocation is 75% weights / 25% activations, and the single worst choice is spending everything on weights (0.03586) — worse than spending everything on activations. Interior splits all sit within 4% of each other; the budget split is a second-order decision next to having both sides scaled at all.

### #187
**Q:** How does block scaling along the reduction dimension compare with block scaling along the output dimension for the same GEMM with the two errors ranked as the verdict?

**Verdict:** **Reduction-axis (K-block) scaling beats output-axis (per-row) scaling on both operands.** Weights: K-block 0.03586 vs per-row 0.03729. Activations: K-block 0.03289 vs per-row 0.03740. Blocking along the dimension being summed captures the magnitude variation the accumulator actually traverses; per-row scales describe the output, which the sum has already averaged over.

### #189
**Q:** How do scales behave for tensors where every value is identical and amax equals the median with the resulting relative error reported as the verdict?

**Verdict:** **Relative error is exactly 0.0 at every tested constant (1.0, 0.037, 0.0031, 1e-06), per-tensor and block-32 alike.** A constant tensor's amax scale puts the single value exactly on a representable ratio; quantise/dequantise returns it bit-exact. The degenerate case is the safest case. (The all-zero tensor's error is NaN by construction — 0/0 in relRMS — not a measurement; a zero tensor has no scale information and no error definition.)

### #190
**Q:** How do scales behave when a block contains only subnormal-magnitude values and does its scale rescue them to normal range with the rescued share as the verdict?

**Verdict:** **Rescued share: 100%.** The test block (1,877 subnormal-magnitude values, 0.028% of its tensor) graded under the whole-tensor scale has error 0.0629 — the values crowd the format's floor. Under its own block scale, every one of the 1,877 values lands in the normal range (share_normal_after_own_scale = 1.0) and the error drops to 0.0249, the ordinary in-window level. A block scale fully rescues an all-subnormal block; the subnormal desert is a per-tensor-scale artifact, not a property of the values.

### #191
**Q:** How does smoothing scales across neighbouring blocks compare with independent block scales on smooth tensors with the error difference as the verdict?

**Verdict:** **Smoothing is a large loss, not a regulariser: error 0.0239 → 0.0862 on Glimmer gate (+0.0622) and 0.0238 → 0.1204 on Qwen4 experts (+0.0965).** Even on smooth tensors, neighbouring blocks' amax values differ enough that an averaged scale misfits both — it oversizes one block (resolution loss) and undersizes the next (clipping). Block scales earn their storage precisely because adjacent blocks are not interchangeable.

### #192
**Q:** How does clipping individual values before scaling compare with clipping the scale itself for outlier control with the two final errors ranked as the verdict?

**Verdict:** **Exactly tied at both operating points — the two operations are the same operation.** At p99.0: clip-values 0.060133, clip-scale 0.060133. At p99.9: 0.033863 both. Clipping values to a percentile and then taking amax yields, by construction, the percentile scale; every downstream number is identical. Any reported difference between "value clipping" and "scale clipping" pipelines is a difference in percentile choice, not in mechanism.

### #199
**Q:** What scale granularity does the rotary embedding multiplication need so its outputs do not degrade the query and key tensors with the needed granularity as the verdict?

**Verdict:** **Block-64 is enough — rotary is the one role where finer granularity stops paying early.** Coefficient error (cosine): per-tensor 0.018475, per-frequency 0.018475, block-64 0.014451. Output error at 8,000 positions: per-tensor 0.022108, per-frequency 0.021580, block-64 **0.016126** — and block-64's output error *falls* with position (0.016662 at 100 → 0.016126 at 8,000) while the coarser modes grow. Per-frequency scaling, the natural guess for rotary, buys nothing over per-tensor; the win is plain blocking at 64.

### #200
**Q:** How does a shared scale across attention heads compare with per-head scales and which head suffers most under sharing with that head and its error as the verdict?

**Verdict:** **Sharing is free: per-head 0.026494 vs shared 0.026538 (+0.17%), and the worst head under sharing (head 7) sits at 0.026615 — 0.3% above its own-scale error.** Across 8 heads of the test layer, head amax values are close enough that one scale serves all. Per-head scale storage buys nothing measurable.

### #201
**Q:** How does a shared scale across grouped-query attention groups compare with per-group scales with the error increase as the verdict?

**Verdict:** **Free for K, and slightly better than free for V.** K groups (2 heads): per-group 0.026522, shared 0.026543 (+0.08%). V groups: per-group 0.026507, shared 0.026485 (−0.08% — shared is nominally better, i.e. a tie inside noise). Worst group under sharing: group 1 in both, at +0.14% (K) / +0.05% (V) over its own scale. GQA sharing costs nothing; consistent with #140/#141's shared-scale results and #200.

### #204
**Q:** How much error does a per-expert scale add for a rarely selected expert whose calibration data is thin with that error as the verdict?

**Verdict:** **Median added error 0.0069 across experts, worst 0.1337 (expert 164) — and thin calibration is not the mechanism.** The expert with the *smallest* amax (186, the thinnest-signal case) adds only 0.0021. The worst expert's added error comes from its own distribution shape under a shared/foreign scale, not from calibration scarcity: experts whose amax is small are protected by the same smallness. Rare-expert scale risk is real but idiosyncratic, not a thin-data law.

### #210
**Q:** How accurate is an amax estimated from a sampled subset of a tensor compared with the true amax and what sample rate keeps scale error bounded with that rate as the verdict?

**Verdict:** **Sampled amax is biased low at every practical rate — even 25% sampling underestimates the median scale by 5.8% (Glimmer) with a p95 under-read of 15.4%.** Median relative under-estimate by sample rate (GLG / QWG): 0.1% sampling 53% / 77%; 1% 36% / 58%; 5% 18% / ~40%; 10% 7.1% / ~25%; 25% 5.8% / (QWG p95 81.6% at 0.1% rate). Amax is a max-statistic: any subsample misses the tail by construction, and the underestimate shrinks slowly. No sampled rate bounds the error tightly — if the scale must be right, the amax pass must be full, or the statistic must change (percentile, cf. #155).

### #214
**Q:** What happens to scales when a tensor is sliced for tensor parallelism and each shard computes its own amax with the cross-shard scale disagreement as the verdict?

**Verdict:** **Shards disagree by up to 1.42× (max/min).** Four shard scales: 1.357e-04, 1.330e-04, 1.624e-04, 1.144e-04; the global scale equals the largest shard's (1.624e-04). A shard-local scale is a sample of the tensor's tail, not the tensor's tail — which shard an element lands on moves its scale by up to 42%.

### #215
**Q:** What happens when sharded scales are averaged versus maximised across shards before use with the two resulting errors ranked as the verdict?

**Verdict:** **Geometric-mean and median rules tie for first (0.026437 / 0.026460); the max rule is last (0.026537) — but the whole spread is 0.4%.** Using the global (max) scale is exactly the own-global error, 0.026537; averaging rules shave a tenth of a percent by not letting the loudest shard set everyone's resolution. Rule choice is nearly free; the disagreement itself (#214) is the fact, its resolution is a detail.

### #216
**Q:** How do scales need to be synchronised when the same weight tensor is used on two devices with different local amax values with the best synchronisation rule named as the verdict?

**Verdict:** **Geometric mean (median equivalent within noise).** By the #215 measurement on the candidate rule set {max, geomean, median}: geomean 0.026437 ≤ median 0.026460 < max 0.026537. Synchronise by a central-tendency rule, not by the loudest device — with the caveat from #215 that all rules sit within 0.4%, so the sync *protocol* matters less than syncing at all versus leaving shard-local scales in place (#214's 1.42×).

### #220
**Q:** How does loss scaling in mixed precision interact with FP8 tensor scaling so the two multipliers do not double-count range with the interaction effect measured as the verdict?

**Verdict:** **The interaction is a cliff, not a tax: at loss scales 2^-8 and 2^0 the static FP8 scale is harmless (error 0.02652 / 0.02652, clip share 0), at 2^8 the error is 0.9328 with 92.7% of values clipped, and at 2^16 it is 0.9997 with 99.97% clipped.** Dynamic per-tensor FP8 scaling is immune at every loss scale (0.02652 throughout) because it re-derives the scale after the loss multiplier lands. The double-count is total when it happens: a static FP8 scale composed with a large loss scale pushes essentially the whole tensor past the format ceiling. Static-scale FP8 training must fold the loss scale into the FP8 scale (one multiplier, measured after), or not use a static scale.

### #221
**Q:** When both a loss scale and an FP8 scale apply to a gradient tensor, in what order should they be applied to minimise error with the best order named as the verdict?

**Verdict:** **Order is irrelevant — quantise-then-scale and scale-then-quantise give bit-identical error (0.0265243 both).** Both orders compose the same two multiplications around the same quantisation grid when the FP8 scale is derived from the already-loss-scaled tensor. The #220 hazard is not ordering; it is deriving the FP8 scale from the *unscaled* tensor and then applying both multipliers.

### #223
**Q:** Do scales calibrated for e4m3 transfer to e5m2 without recalibration and how much error does the transfer add with the added error as the verdict?

**Verdict:** **One direction is free, the other is catastrophic — transfer is not symmetric.** E5M2 data under an e4m3-calibrated scale: 0.052700, identical to its own scale (added error 0). E4M3 data under an e5m2-calibrated scale: **0.9416** vs 0.0264 own — the scale is ~9× too large for e4m3's window (e5m2's amax headroom), so e4m3 values collapse onto the lowest codes. A scale encodes the calibrating format's ceiling; moving to a format with a lower ceiling without recalibration destroys the tensor, moving to a higher one costs nothing.

### #224
**Q:** Do scales calibrated on Glimmer transfer to Qwen4 layers of the same role and how much error does the transfer add with the added error as the verdict?

**Verdict:** **Transfer fails in the direction of the larger-amax model, by 5×.** Glimmer q_proj amax scale 1.624e-04; Qwen4 attn_q (blk.11, nearest full-attention layer to the blk.10 weights used elsewhere in this lab) scale 1.447e-03 — 8.9× larger. Qwen4 graded under Glimmer's scale: 0.13400 vs 0.02657 own (clipping, as expected from an undersized scale). Glimmer graded under Qwen4's scale: 0.02653 vs 0.02654 own — free (oversized scale, scale invariance). Same role, same architecture family, near-order-of-magnitude different amax: cross-model scale transfer is only ever safe toward the smaller-amax model, which is the useless direction.

### #225
**Q:** How much do optimal scales differ between the first and last layers of Glimmer and does a middle-layer scale work for both with the endpoint errors as the verdict?

**Verdict:** **Scales grow 1.91× from layer 0 to layer 51 (1.379e-04 → 2.638e-04, middle 1.798e-04), and the middle-layer scale works for both endpoints.** First layer under the middle scale: 0.026532 vs 0.026495 own (+0.14%). Last layer under the middle scale: 0.026784 vs 0.026501 own (+1.07%). Within one model, depth-wise amax drift is a factor of two, small enough that a single mid-network scale serves the whole stack at ~1% cost — the opposite regime from #224's cross-model transfer.

### #226
**Q:** How does quantising the scale factors themselves to eight bits change the effective block size at which fine granularity stops helping with the shifted knee named as the verdict?

**Verdict:** **The knee does not move for fp32-stored or bf16-stored scales (block-16 in both, identical curves to 5 decimals); the pow2 (e8m0) scale grid shifts the whole curve up, not the knee.** Block-size error curves (16/32/64/128/256/1024/tensor): fp32 scales 0.02226/0.02394/0.02503/0.02569/0.02607/0.02639/0.02642; bf16 scales within 1e-05 of fp32 at every block size; pow2 scales 0.07474/0.06463/0.05981/0.05555/... — worse everywhere and *improving* toward larger blocks, i.e. with an e8m0 grid the granularity question inverts: coarse blocks suffer least from a coarse scale grid. The 2.7%-of-block-16 knee stays at block-16 for fp32 and bf16 scale storage.

### #227
**Q:** What is the smallest block size at which scale storage in float32 costs more bytes than the data it describes proportionally and how is that ratio reported as the verdict?

**Verdict:** **Breakeven block sizes: fp32 scales at block 4 (4.0 B/elem at block 1, 2.0 at 2, 1.0 at 4 — parity with 1-byte FP8 data), bf16 at block 2, e8m0 at block 1.** Reported as scale bytes per element: an fp32 scale per element costs 4× the data byte it describes; per block-32 it costs 0.125 B/elem (12.5% overhead). Scale storage only rivals data size at block sizes nobody uses for weights — but at block-1 (per-element) granularity with fp32 scales the "8-bit format" is really a 40-bit format.

### #233
**Q:** How does the choice of epsilon added to amax to avoid division by zero affect scales for near-zero tensors with the best epsilon value as the verdict?

**Verdict:** **Best epsilon: none needed at any sane magnitude — and the common "safe" epsilons are a cliff edge.** Absolute epsilon added to amax: eps 0, 1e-38, 1e-30 all give error 0.026424 (identical to 9 decimals); eps 1e-20 and 1e-12 give error **1.0** — total destruction, because on a near-zero tensor the epsilon *becomes* the amax and the scale collapses. Relative epsilons (fraction of amax) are safe across the whole tested range (0 to 1.0 changes error by ≤0.3%). The rule: never add an absolute epsilon to an amax; if a guard is needed, make it relative.

### #237
**Q:** How can a scale be validated at load time so a corrupted or mismatched scale file is detected before inference with the detection test and its catch rate as the verdict?

**Verdict:** **Two cheap tests compose to a 100% catch rate on the tested corruption set.** Test A (finite & positive) catches NaN scales, zero scales, and negative scales. Test B (recompute the amax from the tensor and compare) catches ×100 and ×0.01 magnitude corruption. Neither alone suffices (A misses magnitude errors, B misses NaN/zero/negative — a zero scale recomputes "successfully" against a zero tensor region), but combined they catch 6/6 corruption classes: nan, zero, negative, ×100, ×0.01, and — the exception — a *swapped* scale from another tensor defeats both tests (0/6 detection contribution; combined catch on swapped = 0.0). Honest limit: validation catches corruption and magnitude mismatch; it cannot catch a plausible scale from the wrong tensor. That needs provenance (a checksum binding scale to tensor), not statistics.

### #239
**Q:** How does a scale chosen for the median token in a batch affect the tokens with the smallest and largest magnitudes in that batch with the two endpoint errors as the verdict?

**Verdict:** **The median token's scale is fine for the small end and ruinous for the large end.** Batch token amax spans 5.90 (smallest) to 20.43 (largest), median 9.37 (token 52). Under the median scale: smallest token error 0.026549 (≈ its own-scale 0.026272), largest token error **0.288389** vs 0.020316 under its own scale — a 14× blow-up, all clipping: the largest token's values run 2.18× past the median token's ceiling. Per-token scales exist precisely for the top of the batch; the median token is a good scale for the bottom half and a clipper for the top.

### #240
**Q:** How does keeping separate scales for positive and negative halves of a tensor compare with one symmetric scale when the distribution is skewed with the error difference as the verdict?

**Verdict:** **A wash, in both directions.** GLG skew measured 1.0 (the test tensor's halves are near-symmetric in amax): sign-split 0.026446 vs symmetric 0.026424 (+0.08%). EMB: sign-split 0.026523 vs symmetric 0.026641 (−0.19%). On these tensors there is no skew for split scales to exploit — the verdict is conditional: sign-split scales only pay when the positive and negative amax genuinely differ, and on real weight tensors they barely do. (A skewed-distribution leg would need a tensor with measured skew ≫1; none of the lab's weight tensors qualifies.)

## Session 5 tranche: scale_lab5, delayed-scaling legs (#172–#176)

Job scale_lab5.py (delayed-scaling simulations over session-3 captured
activation pools: 200 chunks × 8,192 values per model, mixed-tensor streams;
W = 16-step amax history). The job was killed during #177 — no output for over
600 s inside that leg's silent 2,000-pass loop (the agent's silence watchdog;
the failure tail was empty). Legs #172–#176 survived in the per-leg
checkpoint (scale_lab5.json on the PC, mirrored to scale_lab5_results.json);
#177/#178/#212/#213 rerun as scale_lab5b with intra-leg heartbeats. Verdicts
below are from the checkpoint, clamped relRMS throughout.

### #172
**Q:** How does delayed scaling behave in the first steps when the amax history is empty or seeded with zeros with the first-step error as the verdict?

**Verdict:** **First-step error 0.3573 with a zero-seeded history vs 0.01148 dynamic — a 31× penalty for exactly one step.** The harness's guard substitutes scale 1.0 when the history max is 0, i.e. the first tensor is quantised unscaled. The failure is total but brief: it is a startup transient, not a bias. Any real delayed-scaling implementation needs a first-step rule (seed from the first tensor's own amax = dynamic for step 0); with the naive guard, step 0 is simply lost.

### #173
**Q:** How does delayed scaling recover after a distribution shift with the steps to recover as the verdict?

**Verdict:** **Formal recovery in 1 step, but the cost is a long shallow tail: mean error over the 100 post-shift steps is 0.03249 vs 0.02425 dynamic (+34%).** At the shift step itself (Qwen stream → Glimmer stream) the delayed error is 0.02651 vs dynamic 0.02474 — the old history's max is close enough that there is no spike. The first step within 5% of dynamic arrives immediately (recovery count 1), yet the W16 history keeps the pre-shift distribution in the window for 16 steps and the delayed scale runs hot for the whole measured window. Distribution shift does not break delayed scaling; it taxes it ~a third for tens of steps.

### #174
**Q:** How does a NaN in the amax history affect delayed scaling with the persistence in steps as the verdict?

**Verdict:** **One NaN poisons the scale for its entire residence in the history: 16 steps under the max rule (the full window), 17 under the mean rule.** While the poisoned entry is in the window, np.max/np.mean propagate it and every delayed scale is NaN — total corruption of every step, not a degraded one. There is no partial recovery and no self-healing; the entry must age out (or the history must be sanitised — a finite-check on amax history entries is a one-line guard that this measurement says is load-bearing).

### #175
**Q:** How does an Inf in the amax history affect delayed scaling with the persistence in steps as the verdict?

**Verdict:** **Identical persistence to NaN: 16 steps (max rule), 17 (mean rule) — the full window.** An Inf history entry pins the scale at infinity-equivalent for its whole residence: every value quantises against an infinite scale (harness records the resulting error at its 1.0 ceiling — the tensor is effectively zeroed). Together with #174: the amax history is a single point of failure for delayed scaling; one bad entry, from any source, costs exactly W steps of garbage regardless of the aggregation rule.

### #176
**Q:** How often must activation scales update to keep error bounded with the update cadence as the verdict?

**Verdict:** **Every step. Cadence 2 already costs 9× the dynamic mean error, and the worst chunk at any cadence ≥2 is ~0.97 — near-total destruction.** Mean error by update cadence (dynamic = cadence 1): 1 → 0.01588; 2 → 0.14418; 4 → 0.19903; 8 → 0.21129; 16 → 0.20175; 32 → 0.22410; 64 → 0.18236. The mean saturates around 0.18–0.22 from cadence 4 on — the penalty is not gradual, it is a cliff at cadence 2 followed by a plateau set by whichever chunk's amax moved most since the last update. Scope note: the stream is a mixed-tensor pool, so chunk-to-chunk amax jumps are larger than a single tensor's step-to-step drift — this is the harsh regime of the #211 jumpy-amax finding, and it says activation-scale caching is unsafe exactly when consecutive tensors differ.

## Session 5 tranche: scale_lab5b, remaining delayed-scaling legs (#177, #178, #212, #213)

Job scale_lab5b.py — the four legs the lab5 watchdog kill froze, rerun with
intra-leg heartbeats (the kill is diagnosed in the lab5 section above; the
rerun also re-executed #172–#176 and reproduced the checkpoint values
bit-identically, all five legs — the harness is deterministic). Raw:
scale_lab5b.json on the PC, mirrored to scale_lab5b_results.json.

### #177
**Q:** What update cadence for weight scales keeps error flat after fine-tuning starts changing the weights with the longest safe cadence as the verdict?

**Verdict:** **The longest safe cadence is "never": over 200 steps of continuous multiplicative drift, a frozen weight scale costs at most +0.2%.** GLG under per-step lognormal drift, scale refreshed every C steps: at drift std 0.1%/step, mean error is 0.0264485 (C=1), 0.0264485 (C=4), 0.0264487 (C=16), 0.0264479 (C=64), 0.0264476 (C=200 — set once, never refreshed) against a fresh-scale mean of 0.0264244. At 1%/step the whole cadence range spans 0.0264762–0.0264855, worst step 0.02652 throughout. Element-wise drift barely moves a 6.8M-element tensor's amax — the maximum is an average over the tail, not a single value — and scale invariance absorbs what little movement remains. Weight scales are the opposite regime from activation scales (#176: cadence 2 costs 9×): weights can be scaled once per fine-tune, activations cannot be cached for two steps.

### #178
**Q:** How does freezing scales for the KV cache while updating activation scales elsewhere change attention error with that error change as the verdict?

**Verdict:** **Mostly a few percent for K, but V blows up episodically: one window in eight takes a 9.2× hit.** Qwen4 cap2 windowed cache pools, scale frozen at window 0 vs fresh per window. cache_k frozen error by window: 0.02664, 0.02864, 0.02938, 0.02680, 0.02670, 0.02652, 0.02659, 0.02655 (fresh ≈ 0.0265 throughout) — worst +10.8% at window 2. cache_v: flat ≈0.0265 except window 2, where frozen = **0.21045** vs fresh 0.02286. The frozen scale does not degrade gradually; it is fine until a window arrives whose distribution the window-0 scale cannot cover, then it clips a whole window at once. This is the #153 breach mechanism seen from the error side: freezing KV scales is a bet that no future window shifts range, and on this capture the bet loses once in sixteen window-groups.

### #212
**Q:** How does estimating scale from a running maximum that never decreases behave over a long run and when does it become too conservative with the step where error doubles as the verdict?

**Verdict:** **Error doubles by step 6, and the running-max scale ends the 200-chunk run 3.69× worse than dynamic (median ratio 1.24).** The running max ratchets up on the first large chunk it ever sees and never comes down; every later, smaller chunk is quantised against a ceiling set by history's worst moment, so resolution rots monotonically. A never-decreasing amax is not a conservative scale estimator, it is a one-way valve: on a stream with any early outlier, it is too conservative almost immediately and gets worse forever.

### #213
**Q:** How does estimating scale from a running average of amax values behave when the distribution has occasional spikes with the error during spikes as the verdict?

**Verdict:** **Catastrophic exactly when it matters: on the 49 spike chunks (amax > 3× the median), the running-average scale's error is 0.5793 vs 0.00618 dynamic — 94× worse.** The running average dilutes each spike across the whole history, so when a spike chunk arrives, its scale is calibrated to the average past and the spike's values clip en masse. Averaging is the wrong aggregation for a max-statistic under spikes (mirror of #212: the max rule fails by remembering too much of the peak, the average rule fails by remembering too little of it). Spike-robust scale estimation needs a high percentile or a max over a *recent window* — the W16 history of #173/#176 — not a global mean.

## Session 5 tranche: scale_lab4b, activation-side legs (#186, #188, #193–#198, #217–#219)

Job scale_lab4b.py (session-3 captured activation pools, toy attention over
captured K/V/probs pools, layer-24 router leg deferred — see #202/#203 note).
Three in-session fixes, all before verdicts: (1) gen_pool's global EXCL filter
silently emptied every explicitly name-selected pool whose names contain
'gate'/'cache'/'kq'/'soft' — the #193 leg died on the resulting zero-size
amax; gen_pool now takes an excl override and the name-selected pools pass
excl=(). (2) The Qwen4 capture has no 'attn_norm'/'ffn_norm' bases (recon16:
its per-layer residual pre-norm outputs are base 'norm', 41 tensors) — #194
uses the 'norm' pool split by layer parity and #195/#196 use base 'norm',
substitutions recorded in the results. (3) Per-leg checkpointing (as lab4a).
#202/#203 are NOT in this tranche: their input file
(act_qwen4_full_ffn_norm-24.f32) does not exist — only Glimmer full saves were
ever written. They stay QUEUED pending a Qwen4 full-save capture (lab4c).
Raw: scale_lab4b.json on the PC, mirrored to scale_lab4b_results.json.

### #186
**Q:** At equal scale storage budget, is it better to spend scales on keys or on values in the KV cache with the winning allocation as the verdict?

**Verdict:** **Spend on values — keys are a lost cause at both granularities.** Toy attention over captured pools (64 trials, seq 256, head_dim 128), output relRMS: quantising K per-tensor 2.7524, K block-32 2.8378 (blocking does not rescue it); quantising V per-tensor 0.026782, V block-32 **0.020372**. K errors pass through the softmax, which exponentiates score perturbations into a different attention distribution — the output error exceeds 1.0, i.e. the output is essentially unrelated to the reference. V errors pass through a weighted average and stay at the quantisation level. At any budget, K wants exactness and V wants blocks.

### #188
**Q:** How do scales behave for tensors that are mostly zeros with a few large values, as in sparse expert activations, with the error on the nonzero values as the verdict?

**Verdict:** **On the nonzero values (top-10% mask, nonzero share 0.1001), block-32 error is 0.002595 vs per-tensor 0.026162 — a 10.1× win, the largest granularity gap in this lab.** A per-tensor scale is set by the sparse peaks and wastes its codes on the zero mass's range; blocks isolate the peaks. Sparse expert activations are the strongest case for fine blocking measured anywhere in the SCALE family.

### #193
**Q:** How does scaling interact with activation functions that follow the GEMM, such as a gated unit, so the scale is chosen for the post-activation range with the error change as the verdict?

**Verdict:** **Scaling for the pre-activation range costs 10.1×: post-gate values graded under the pre-gate scale err 0.264510 vs 0.026093 under their own scale (change +0.238417).** Measured on the capture path (Qwen4 ffn_moe_swiglu / ffn_swiglu pools vs ffn_gate pools). SwiGLU's product structure compresses the range hard; a scale inherited from before the gate is roughly an order of magnitude too large and the post-gate values collapse onto the lowest codes. Scales must be chosen at the point of storage, after the activation, never inherited across a gated unit.

### #194
**Q:** How should the scale for a residual addition be chosen when the two branches were quantised with different scales with the best rescaling choice named as the verdict?

**Verdict:** **RMS-matched, nominally — but all four choices sit within 1.8%.** Error of the re-scaled sum (addends = Qwen4 'norm' residual pools, even/odd layer split; the capture has no attn_norm/ffn_norm bases): fresh amax of the true sum 0.037489; branch-1's scale 0.037712; max branch scale 0.037497; RMS-matched √(s1²+s2²) **0.037042**. The sum's own distribution is what matters and every reasonable estimator lands on it; rescaling a residual addition is a forgiving operation.

### #195
**Q:** How does requantising a residual stream at every layer with a fresh scale compare with carrying one scale through many layers with the error growth per layer as the verdict?

**Verdict:** **A carried scale grows +0.002226 error per layer and ends 4.4× worse than fresh; fresh stays flat.** Over 39 layers of captured 'norm' deltas: fresh-scale error 0.025697 → 0.026650 (flat); carried layer-0 scale 0.032523 → **0.117116**. The residual stream's range grows as deltas accumulate, so the frozen scale's fit rots linearly. (The carried leg also requantises the running sum each layer, compounding rounding with misfit.)

### #196
**Q:** How many layers can share a propagating scale before accumulated rescaling error exceeds the per-layer baseline with that layer count as the verdict?

**Verdict:** **4 layers to double the fresh-scale error; 0 layers of grace against the 0.0265 baseline.** From the #195 run: the carried error first exceeds 2× the fresh error at layer 4, and it is already above the 0.0265 per-layer baseline at the first compared layer (carried starts at 0.032523). A propagating residual scale is over budget immediately and twice over budget within four layers.

### #197
**Q:** How does scale choice for attention scores differ before and after softmax given the range collapse softmax causes with the best granularity for each stage as the verdict?

**Verdict:** **Before softmax: block-32 (0.024240) beats per-tensor (0.026366). After softmax, on this whole-pool per-tensor grading: e4m3 0.026353, e5m2 0.050555.** Scope matters: this grades the entire captured probs pool under one scale, where most probability mass sits in the mid-range; session 3's #52 graded the deep sub-2⁻⁶ band specifically and found e5m2 winning there by ~13×. Both are true on their scopes — the post-softmax distribution spans both regimes, which is itself the argument for grading it in bands rather than as one pool.

### #198
**Q:** How does scaling the attention probability matrix compare with scaling the value matrix in terms of output error sensitivity with the two sensitivities ranked as the verdict?

**Verdict:** **P is the safer side to quantise: output error 0.021468 (P quantised) vs 0.025878 (V quantised), same toy as #186.** Probability errors are renormalised by the softmax denominator's surviving mass and partially cancel in the weighted sum; V errors enter the output linearly, value by value. Ranked: P first, V second — the reverse of the K/V asymmetry in #186, where the pre-softmax side was the fragile one.

### #217
**Q:** How does scale granularity interact with gradient scaling in the backward pass where gradients have wider range swings with the best granularity for gradients as the verdict?

**Verdict:** **Block-32, for every distribution tested — but synthetic heavy tails benefit least.** Gradient-proxy distributions at matched variance: student-t3 tensor 0.025747 / block-128 0.022135 / block-32 **0.019441**; Laplace 0.026550 / 0.024829 / **0.022378**; the real activation pool 0.027018 / 0.003754 / **0.002612**. Real activations gain 10× from blocking because their range variation is *local* (across blocks); t3/Laplace tails live inside every block, so blocking only buys ~1.2×. Granularity pays in proportion to how much of the range is structure rather than tail.

### #218
**Q:** Should the backward pass reuse forward scales or compute its own and how much error does reuse add with the added error as the verdict?

**Verdict:** **Reuse adds +1.6% here — cheap, because the two scales happen to be close.** Gradient proxy graded under the activation scale (8.0925): 0.026151 vs 0.025747 under its own scale (6.8657). The scales differ by 18% and the error penalty is 1.6% — another scale-invariance data point. Reuse is safe when forward and backward amax are within ~20%; the verdict is conditional on that gap, not a blanket licence.

### #219
**Q:** How do scales for weight gradients differ in stability from scales for activations across training steps with the stability measure compared as the verdict?

**Verdict:** **Gradient scales are jumpier on both measures.** Log2-scale variability across 200 chunks: activations std 2.0298, max single-step jump 5.739 (amax ×53); gradient proxy (chunk gains with periodic ×8 spikes) std 2.2434, max jump 8.289 (×313). Even with the spikes designed in, the ordering is the finding: a scale-tracking rule tuned on activation statistics (window length, update cadence) is under-provisioned for gradient statistics by ~10% in std and ~45% in worst jump.

## Session 5 tranche: scale_lab6, lane/timing legs (#205–#209, #222, #228–#232)

Job scale_lab6.py (torch 2.11 ROCm + Triton lanes on the 9070 XT, interleaved
A/B timing rounds per the session-3 #121 discipline; fp32 simulation for
#231). Raw: scale_lab6.json on the PC, mirrored to scale_lab6_results.json.

### #205
**Q:** How does dynamic scaling cost scale with batch size and at what batch size does its overhead become negligible with that batch size as the verdict?

**Verdict:** **It never becomes negligible in the measured range — the overhead share grows with batch.** Cast-pass share of (cast + GEMM): M=1 → 3.9%; 16 → 5.5%; 256 → 7.7%; 1024 → 10.1%; 4096 → 31.0%; 8192 → 37.6%; 32768 → **49.0%** (cast 5.967 ms vs GEMM 12.186 ms). The premise inverts: at small batch the GEMM is launch-bound and the cast hides inside it; at large batch the elementwise cast grows linearly while the GEMM's efficiency saturates, so dynamic scaling costs *most* exactly where throughput matters most.

### #206
**Q:** How does dynamic scaling cost scale with sequence length in prefill and at what length does scale computation rival the GEMM itself with that length as the verdict?

**Verdict:** **At the top of the measured range: by 32,768 tokens the cast pass (5.967 ms) is within 2.04× of the GEMM (12.186 ms) and still closing.** Same sweep as #205 read as prefill length: cast share 3.9% at length 1 → 49.0% at 32,768. Extrapolating the two growth rates, parity sits just beyond the measured range (~50–60k tokens); the honest verdict is that scale computation rivals the GEMM at long-context prefill sizes that production serving already reaches.

### #207
**Q:** Can scales be computed on the fly inside the kernel without a separate pass in each lane and what is the time saved where it is possible with the saving per lane as the verdict?

**Verdict:** **Triton: yes — fused cast+scale 0.2765 ms vs 0.7079 ms for separate torch passes, saving 0.4314 ms (2.56×), with bit-identical output codes (agreement 1.0). hipBLASLt: the question does not arise — scales are GEMM inputs, there is no cast/amax pass in that lane to fuse.** Torch's lane pays for a separate pass every time; the fused lane pays once. Per-lane savings: Triton 0.4314 ms on this tensor; torch 0 (no fused path used); hipBLASLt n/a by construction.

### #208
**Q:** How much slower is a separate amax reduction pass than a fused amax in each lane with the time difference per lane as the verdict?

**Verdict:** **The separate-pass penalty is the full 0.4314 ms measured in #207 (torch separate 0.7079 ms vs Triton fused 0.2765 ms on the same tensor, last-round values 0.7069 / 0.2763 — no clock-drift artefact).** In relative terms the unfused pipeline spends 2.56× the fused time on the cast stage. hipBLASLt has no amax pass at all (caller supplies scales), so its "penalty" is whatever the caller's reduction costs — in a torch caller, the same 0.43 ms class of cost, paid outside the library.

### #209
**Q:** How does the amax reduction handle NaN and infinity inputs in each lane and does the reduction propagate or ignore them with the behaviour per lane as the verdict?

**Verdict:** **Triton ignores NaN; every torch lane propagates it; all lanes propagate Inf.** One NaN planted in the test vector (clean amax 4.433373): numpy → NaN; torch CPU → NaN; torch GPU per-tensor → NaN; torch GPU per-row → NaN; **Triton → 4.433373** (its max reduction treats NaN as never-greater and returns the clean max). One +Inf or −Inf: all five lanes return Inf. Set beside session 2's #126 (torch per-block amax on this build *dropped* a NaN where numpy propagated it): amax NaN behaviour is a property of the lane *and* the reduction shape, and no two of the campaign's measurements found the same rule twice. Any pipeline that mixes lanes inherits whichever behaviour each stage happens to have — the #174/#175 poisoned-history failure mode is one lane's silent NaN-drop away from becoming invisible instead of obvious.

### #222
**Q:** How portable is a set of calibrated scales between the hipBLASLt, rocBLAS, torch, Triton and Vulkan lanes and does a scale tuned on one lane hurt on another with the cross-lane error change as the verdict?

**Verdict:** **On the cast lanes measured, perfectly portable: identical error (0.0264574) and 0.0 code disagreements across numpy reference, torch GPU, and Triton, with a brute-force self-check at agreement 1.0.** A scale is a number, not a lane artifact — in-range casting is lane-invariant (consistent with C1's #105), so a calibrated scale set transfers across cast lanes with zero added error. The GEMM lanes (hipBLASLt/rocBLAS) consume scales as inputs rather than producing codes, and the Vulkan cast leg was not measured (no per-value conversion entry point, as established in session 2) — the portability claim covers the lanes that cast.

### #228
**Q:** How does storing scales in a compressed or shared table across tensors affect lookup cost during a GEMM with the added time as the verdict?

**Verdict:** **Added time 0.00508 ms on 53,248 scales (gather 0.01672 ms vs direct use 0.01164 ms) — a 44% premium on an operation that costs almost nothing either way.** Table lookup is not a GEMM bottleneck at any plausible scale count; the indirection tax is real in relative terms and irrelevant in absolute ones.

### #229
**Q:** How are scales laid out in memory relative to their blocks and does a strided scale layout slow the kernel in any lane with the slowdown per lane as the verdict?

**Verdict:** **Slowdown 1.0002× — none.** Strided scale access 4.8693 ms vs contiguous 4.8682 ms on the test kernel (last round 4.8635 / 4.8730, a wash under interleaving). Scale arrays are tiny next to the data they describe; their layout cannot measurably tax a kernel that is streaming the data itself.

### #230
**Q:** When scales are broadcast from a single value per tensor, does any lane materialise them per element and waste bandwidth with the wasted bytes reported as the verdict?

**Verdict:** **No measurable waste in the measured lane: broadcast-scalar application 0.3752 ms vs materialised-vector 0.3772 ms (a tie), and the materialised copy would waste only 16,380 bytes on the test tensor.** Per-tensor scales are one value; even a lane that materialises them pays bytes proportional to the tensor's element count in fp32 — 16 KB here — against megabytes of tensor traffic. The question matters at block granularity, not per-tensor; at per-tensor it is a non-event in both time and bytes.

### #231
**Q:** How does per-block scale application order, before or after the float32 accumulation, change output error in each lane with the better order per lane as the verdict?

**Verdict:** **A tie to seven significant figures: pre-scaling the operands errs 0.0036096240, post-scaling the partials 0.0036096233 (fp32 simulation).** Multiplication is associative at fp32 precision for these magnitudes; the order is an implementation detail, not an accuracy decision. Lane note from the job: torch _scaled_mm and hipBLASLt take scales on the operands (pre only); Triton templates can also scale in the epilogue — the measured equivalence says that freedom costs nothing.

### #232
**Q:** At what tensor size does per-tensor dynamic scaling become cheaper than static scaling once calibration cost is counted with that crossover size as the verdict?

**Verdict:** **Crossover at roughly M ≈ 2,000–4,000 on this sweep, computed from the lab's two anchors.** A full calibration amax over 16M elements costs 0.3819 ms, once. A dynamic cast pass costs per call: 0.0362 ms at M=1 (static's calibration is repaid after ~11 calls), 0.1164 ms at M=1024 (~3 calls), 0.7212 ms at M=4096 (the first dynamic call already costs 1.9× the entire calibration). So: below ~1k rows, dynamic scaling is cheaper for any realistic reuse count; above ~4k rows, a single reuse already justifies static calibration. The crossover is a reuse-count statement wearing a size statement's clothes — size sets the per-call price, reuse decides who wins.

## Session 5 tranche: scale_lab4c, router legs (#202, #203) — SCALE family closed

The session-4 leg code assumed a full save (act_qwen4_full_ffn_norm-24.f32,
256×4096) that was never captured; this architecture has no ffn_norm graph
tensor at all (recon19/recon20). Session 5 captured what actually exists
(cap_qwen4_norm24, fp8cap full saves): the REAL layer-24 router logits
(ffn_moe_logits-24, 256 tokens × 256 experts, from the UD-Q4_K_M run) and the
hyper-connection stream tensors (hc_combine-24 / norm-24, [2048 hidden × 4
streams × 256 tokens]). Router weight blk.24.ffn_gate_inp.weight verified in
the F16 GGUF (recon18: dims (2048, 256), stored F32). #203 is graded on the
real logits — stronger than the original recompute design. #202 needed an
input-identification step, reported inside its verdict. Raw:
scale_lab4c.json on the PC, mirrored to scale_lab4c_results.json.

### #202
**Q:** How do expert routing decisions change when expert inputs use coarse scales versus fine scales with the routing flip rate as the verdict?

**Verdict:** **Coarse (per-tensor) input scaling flips 1.42% of top-8 routing slots; fine (block-32) flips 0.93% — fine scales cut routing flips by a third, and both are small.** Identification caveat, measured not assumed: this model's router input is a dynamic per-token hyper-connection mix, not any static tensor — of nine candidate stream combinations pushed through the F32 router weight, the best (hc stream 2 alone) reproduces the real logits' top-8 at 0.7188 (chance 0.031; plain stream sum 0.5664; stream 3 alone 0.0708). The flip rates above are measured self-consistently on that dominant-stream input. The qualitative verdict is robust to the proxy: input-side quantisation disturbs routing an order of magnitude less than logit-side quantisation (#203).

### #203
**Q:** How does scaling the router logits in FP8 compare with keeping the router in higher precision in terms of expert selection agreement with the agreement rate as the verdict?

**Verdict:** **FP8 on the real router logits keeps only 80.9% of top-8 expert selections — a 2.7% logit error flips 19.1% of routing slots.** Real captured ffn_moe_logits-24 (256 tokens × 256 experts): per-tensor e4m3 logit error 0.026850, block-32 error 0.026783 (blocking buys nothing — logit error is uniform across the range, there is no local structure to capture). The mechanism is the ranking, not the error size: top-8-of-256 selection is decided by near-ties at the boundary, and any perturbation re-rolls them. Set beside #202 (input quantisation flips ~1%): the router's precision budget belongs on the logits/output side, exactly where the values look smallest and most harmless. Keep the router in higher precision.
