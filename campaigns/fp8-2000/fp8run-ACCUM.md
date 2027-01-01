# FP8-2000 campaign — ACCUM family verdicts (#241–#350)

Session 5. Simulation method (labs 1–5): operand pairs quantised to e4m3
(per-tensor scales), products formed in fp64, then accumulated under an
emulated accumulator precision — serial order, round-to-nearest-even at every
step, trials vectorised; fp64 accumulation of the same products is the
reference unless a leg says otherwise. Lane legs (lab 6) run on the 9070 XT.
Raw: accum_lab*.json on the PC, mirrored to accum_lab*_results.json locally.

## Tranche accum_lab1 (+1b/1c reruns): the precision ladder

Sweep (e4m3 storage, serial accumulation, relRMS vs fp64): fp32 stays at
1.5e-7 (K=64) → 4.9e-6 (K=65536); bf16 9.5e-3 → 2.5e-1; fp16 1.1e-3 → 3.3e-2;
e5m2 accumulator 0.25 → 1.00; e4m3 accumulator 0.12 → 0.90.

### #241
**Q:** Whether fp32 accumulation at fixed e4m3 storage beats bf16 accumulation on error per dot as K grows from short to very long, with the verdict being the K where bf16 error first exceeds twice the fp32 error.

**Verdict:** **There is no such K in range — bf16 is already more than 2× worse at the shortest K measured (K=64: bf16 9.48e-3 vs fp32 1.49e-7, a 63,000× gap), and the gap only widens (at K=65536, 2.53e-1 vs 4.88e-6).** The premise of a crossover assumes the two are close somewhere; they are not close anywhere. bf16 accumulation error is a per-step rounding tax (~0.4% per add, random-walking), fp32's is ~1e-7 per add. Any K long enough to be a real GEMM dot is already deep in bf16-loses territory.

### #242
**Q:** Whether fp16 accumulation at fixed e4m3 storage stays within a stated error bound for short K while failing for long K, with the verdict being the largest K that still passes the bound.

**Verdict:** **Bound stated: relRMS ≤ 0.01. Largest passing K = 4096** (fp16 error: K=64 1.12e-3; 256 2.38e-3; 1024 4.08e-3; 4096 9.35e-3; 16384 1.63e-2 — first failure; 65536 3.25e-2). fp16 accumulation is legitimate for short-to-mid dots and quietly leaves the bound between 4k and 16k — exactly the K range of real FFN dots, which is why the bound matters.

### #243
**Q:** Whether fp8 accumulation at fixed e4m3 storage produces usable dots at any K beyond trivial length, with the verdict being a pass or fail against a fixed relative error ceiling.

**Verdict:** **FAIL at every measured K.** Ceiling relRMS 0.10: the e4m3 accumulator errs 0.124 already at K=64 and 0.90 at K=65536; e5m2 errs 0.247 at K=64 and ~1.00 at K=65536. An fp8 accumulator cannot hold a running sum — its grid is too coarse relative to the partials it must represent (see #265: it fails by absorption, not overflow). No K beyond a handful of terms is usable.

### #244
**Q:** Whether accumulation precision matters more for Qwen4-35B-A3B expert dots than for Glimmer dense dots at the same K, with the verdict being a ranked error gap per model.

**Verdict:** **No model effect — the gap is a K effect, and per-model numbers rank by dot length, not by model.** Real weight rows × e4m3-quantised inputs (16 output rows each): Qwen4 expert gate (blk.10 ffn_gate_exps expert 0, K=2048): fp32 7.59e-7, bf16 0.0471, fp16 0.0062. Glimmer dense gate (model.language_model.layers.10.mlp.gate_proj, K=6656): fp32 1.36e-6, bf16 0.0832, fp16 0.0117. Glimmer's errors are ~1.8× Qwen4's at every precision, and its K is 3.25× longer — consistent with the √K growth in #263 (predicted ratio 1.80). The bf16/fp32 penalty ratio is ~61–62k× for both. Accumulation precision matters exactly as much for expert dots as for dense dots of the same length. (First pass died on a missing safetensors module and a wrong tensor name; rerun with a hand-rolled reader and the substring match that found model.language_model.layers.10.mlp.gate_proj.weight.)

### #263
**Q:** Whether error growth versus K in fp8 accumulation is linear, sublinear, or superlinear for each accumulation precision, with the verdict being the fitted growth exponent per precision.

**Verdict:** **Sublinear — square-root growth — at every precision: fitted log-log exponents fp32 0.486, bf16 0.463, fp16 0.483.** Accumulation error is a random walk, not a systematic drift, for zero-mean products in all three precisions. Precision changes the step size (the constant), never the exponent. Any error model that grows accumulation error linearly in K overstates long-K error by orders of magnitude.

### #264
**Q:** Whether fp8 dot error at fixed K depends more on the dynamic range of the inputs than on K itself, with the verdict being which factor explains more variance across test vectors.

**Verdict:** **K explains more: 76.8% of log-error variance vs 20.7% for dynamic range** (2×2 factorial, bf16 accumulation: normal vs wide-lognormal inputs at K=256/4096; errors 0.0184/0.0121 at K=256, 0.0790/0.0333 at K=4096). Note the direction inside the cells: the wide-range lognormal inputs err *less* than normal inputs at the same K — a few dominant products make the sum large relative to the rounding steps. Range matters, but as a second-order, sign-surprising effect; K is the main dial.

### #265
**Q:** Whether accumulator saturation in e5m2 accumulation clips large partial sums silently during long dots, with the verdict being the count and size of clipped events per K.

**Verdict:** **Zero clipped events in every regime tried — the e5m2 accumulator never reaches its ceiling, because it stalls first.** Three regimes: per-tensor-normalised products (0 clips, K≤16384); zero-mean products at σ=256 (0 clips; final errors 0.56–0.95); same-sign drift products (mean 256, σ=64 — partials should cross 57,344 by K≈224; still 0 ceiling events, final errors 0.94–0.996). The mechanism is absorption: e5m2's grid coarsens as the partial grows (ulp 4,096 at 32,768), increments far below the ulp round away, and the running sum asymptotes far below the true sum without ever touching 57,344. The failure is quieter than clipping — nothing saturates, the sum just stops growing. (First two regimes recorded in lab1/lab1b; the drift regime in lab1c was designed specifically to force the ceiling and still produced no clip events.)

### #266
**Q:** Whether fp32 accumulation ever saturates or loses integer precision on the largest realistic Glimmer and Qwen4 dot lengths, with the verdict being a yes or no with the worst observed relative error.

**Verdict:** **No.** fp32 accumulation from K=2048 through a 262,144 stress case: relRMS 7.9e-7 → 1.2e-5, worst single-dot relative error 2.6e-4 (at K=4096), no saturation, no overflow. Realistic model dots (≤ ~11k) sit at ~1e-6. fp32's 24-bit mantissa is not a constraint at any dot length these models contain.

### #286
**Q:** Whether fp8 accumulation error is dominated by a few large rounding events rather than many small ones, with the verdict being the share of total error from the largest ten rounding events per dot.

**Verdict:** **Many small ones: the largest 10 of 4,096 per-step rounding residuals carry only 1.18% of the total absolute step error** (fp32 serial accumulation, K=4096). There is no heavy tail of catastrophic adds to hunt or fix; the error is democratic — thousands of ulp-sized roundings random-walking (consistent with #263's √K exponent). Compensation schemes that target rare big events are aimed at a population that does not exist.

### #289
**Q:** Whether accumulation in fp32 hides the known e4m3 activation quantisation error or merely adds to it, with the verdict being total error split into storage and accumulation parts.

**Verdict:** **Storage error 0.0372474; accumulation-only error 1.06e-6; total 0.0372475. fp32 accumulation adds 3e-8 of relative error on top of storage — it neither hides nor meaningfully adds; it is simply not in the error budget.** The entire fp8 GEMM error conversation is a storage conversation. (This is the quantitative form of the campaign's running result: optimise where values are stored, not how partials are summed — in fp32.)

### #290
**Q:** Whether raising accumulation precision past fp32 to fp64 changes any realistic fp8 GEMM output beyond the last bit, with the verdict being the number of outputs that change on a large probe set.

**Verdict:** **Every output changes, almost none beyond the last bit.** 128 dots at K=4096 (e4m3 products): fp32 vs fp64 accumulation differ on 128/128 outputs; 112/128 differ by more than one fp32 ulp of the result; max relative difference 8.6e-5. So fp64 accumulation is not a no-op — but the differences live at 1e-5, four orders below the storage error (#289: 0.037). Beyond-fp32 accumulation is a determinism tool, not an accuracy tool.

### #291
**Q:** Whether fp8 dots with mostly zero products accumulate exactly while sparse nonzero products still round badly, with the verdict being error as a function of density at fixed K.

**Verdict:** **Zeros accumulate exactly and dilute the error: bf16-accumulation error at K=4096 falls monotonically with density — 1.0 → 0.0958, 0.5 → 0.0436, 0.1 → 0.0201, 0.01 → 0.00558.** The nonzero products round exactly as badly per product as in the dense case; there are just fewer rounding steps and the exact zeros add nothing. Error scales with the count of nonzero products, not with K — density is effective K (#292).

### #292
**Q:** Whether accumulating products from a MoE expert with few active tokens behaves differently from dense accumulation at the same K, with the verdict being error per effective K for sparse versus dense inputs.

**Verdict:** **No different behaviour: segment-sparse dots (whole 128-term token blocks active) land on the same error curve as dense dots at the same effective K.** Sparse (bf16 acc): effective K 4096 → 0.0666, 1024 → 0.0350, 256 → 0.0232; dense anchors at matched counts from #291 sit on the same trend. An expert with few active tokens is just a shorter dot as far as accumulation is concerned — no sparsity bonus, no sparsity penalty. (The dense comparison at 1024/256 was interpolated from #291's density curve; the sparse points were measured directly.)

### #328
**Q:** Whether accumulation error is worse when all products share the same sign than when signs mix, with the verdict being error split by sign pattern at fixed magnitudes.

**Verdict:** **Same-sign is far worse in bf16 (0.5859 vs 0.0697, 8.4×) and mildly worse in fp32 (2.20e-6 vs 1.32e-6).** With mixed signs the partials random-walk near zero where the grid is fine; with one sign the partial grows monotonically into coarse-grid territory and every rounding is one-directional (no cancellation of rounding errors — they compound as bias, not walk). Sign pattern is a first-order accumulation variable that zero-mean test vectors hide completely.

### #329
**Q:** Whether accumulation error is worst at a specific input correlation level, with the verdict being error as a function of correlation between the two input vectors.

**Verdict:** **Error rises monotonically with correlation and saturates: bf16 accumulation error ρ=0 → 0.0744, 0.5 → 0.3933, 0.9 → 0.4959, 0.99 → 0.5076.** No interior worst point — the worst is the limit ρ→1, where products become one-signed and #328's mechanism takes over fully. Correlated operand pairs (which real activations are, channel by channel) accumulate ~7× worse than the independent-vector benchmarks suggest.

## Tranche accum_lab2 (+2b): order and structure

All legs bf16 accumulation of the same e4m3-product sets unless stated
(K=4096, serial baseline error 0.0767 throughout — the lab-1 products).

### #245
**Q:** Whether serial left-to-right accumulation in e4m3 GEMM drifts further from a fp64 reference than pairwise tree accumulation, with the verdict being the ratio of their mean absolute errors.

**Verdict:** **Serial drifts 11.0× further than tree: mean-absolute-error ratio 11.04 (relRMS 0.0767 serial vs 0.00642 tree).** Pairwise summation keeps every partial small and shortens each value's rounding chain from K steps to log2(K); it is the single largest error lever available inside the accumulator, larger than most precision upgrades short of fp32.

### #246
**Q:** Whether reversing accumulation order changes the fp8 dot result enough to matter, with the verdict being the distribution of differences between forward and reversed orders over many random vectors.

**Verdict:** **It changes every dot, by more than the error itself: 100% of dots differ between forward and reversed serial bf16 accumulation; the order-difference relRMS is 0.117 vs the serial error vs truth of 0.0767 (mean |Δ| 5.79, max 20.0 on these product scales).** In bf16, "the result" of a dot is an order sample, not a number — any bitwise comparison across two summation orders is meaningless at this precision.

### #247
**Q:** Whether sorting products by magnitude before accumulation reduces fp8 dot error versus unsorted order, with the verdict being the percentage error reduction at fixed K.

**Verdict:** **Sorting ascending by magnitude cuts bf16 error 57.9% (0.0767 → 0.0323) at K=4096.** Small products accumulate among themselves while the running sum is still small enough to represent them; the large products arrive last and round once. It is the cheapest 2.4× in the whole ACCUM family — and it is exactly what a serial hardware accumulator cannot do, which is why blocked/tree orders (its implementable cousins) matter.

### #248
**Q:** Whether interleaving large and small products during accumulation beats grouping all large products first, with the verdict being which ordering gives the lower worst-case error.

**Verdict:** **Interleaving wins: relRMS 0.0635 vs 0.1078 for large-first, and the largest absolute deviation across dots is also smaller interleaved.** Large-first front-loads the coarse-grid regime and then asks small products to round against a huge running sum (most are absorbed — #265's mechanism in miniature). Interleaving keeps the sum moderate throughout. (Per-dot worst *relative* errors are denominator-dominated by near-zero reference dots in both arms and are not the basis of this verdict.)

### #249
**Q:** Whether tree reduction depth in fp8 accumulation trades speed for accuracy monotonically, with the verdict being error and time plotted per depth level.

**Verdict:** **Accuracy improves monotonically as the serial chain shortens — serial 0.0767 → blocked-1024 0.0363 → blocked-256 0.0195 → blocked-64 0.0138 → full tree 0.00642 — and in this numpy emulation the tree is also the fastest (0.002 s vs 0.011 s), so no speed/accuracy trade is visible.** Honest scope: the times measure numpy's vectorisation (pairwise levels are wide vector ops; serial is a Python loop), not hardware. The error ordering is the finding; the time ordering is an artefact of the bench and is not claimed for silicon.

### #250
**Q:** Whether split-K with fp32 partials merged in fp32 beats split-K with fp32 partials merged in bf16 for e4m3 inputs, with the verdict being the error difference at the largest split count.

**Verdict:** **At the largest split (S=128): merge-in-fp32 errs 2.48e-7, merge-in-bf16 errs 0.01201 — a difference of 0.01201, i.e. the merge precision is the whole result.** Split-K with fp32 partials is only as good as its merge: merging in bf16 throws away the partials' precision at the last step (and gets worse with more splits: 0.0020 at S=1 → 0.0120 at S=128, more partials = more bf16 roundings). Merging in e4m3 is worse still (0.026 → ~0.26 across the sweep).

### #251
**Q:** Whether split-K with partials merged in fp8 destroys the benefit of splitting for e4m3 GEMM, with the verdict being a yes or no based on whether split error exceeds unsplit error.

**Verdict:** **Yes — destroys it completely. Split-K (S=64) with e4m3 merge errs 0.1635 against the unsplit serial fp32 dot's 1.26e-6: splitting made the result 130,000× worse than not splitting.** fp8 cannot hold partial sums (#243's absorption applies to partials too). Any split-K scheme whose partials touch fp8 storage is worse than no split at all.

### #252
**Q:** Whether the optimal split-K count for fp8 differs from the optimal split-K count already graded for other formats because fp8 partials carry different rounding noise, with the verdict being the fp8-specific optimal count.

**Verdict:** **With fp32 partials merged in fp32, the optimum is S=64 (1.94e-7, vs 1.26e-6 unsplit). With fp8 anywhere in the merge, the optimum is S=1 — do not split (0.0262, and every added split makes it worse).** The fp8-specific answer is not a different count; it is that the count question only exists once partials are held in a format that can hold them. The optimal split is a property of the merge format, not of the input format.

### #253
**Q:** Whether split-accumulation across two accumulators alternating per element beats a single accumulator for e4m3 dots, with the verdict being the error ratio between the two schemes.

**Verdict:** **Alternating wins: error ratio 0.632 (0.0485 vs 0.0767 single).** Two accumulators halve each chain's length and halve the magnitude each partial reaches — a poor man's blocked accumulation, capturing about a third of the available improvement for almost no machinery.

### #254
**Q:** Whether splitting accumulation by sign, keeping positive and negative partial sums separate until the end, reduces cancellation error in fp8 dots, with the verdict being error improvement on near-cancelling vectors.

**Verdict:** **The opposite: sign-splitting makes near-cancellation 11× WORSE (relative error 315.9 vs 28.1 single-accumulator, on vectors whose true sum is 4.1e-5 of Σ|products|).** Both errors are astronomically large relative to the tiny true sums — that regime is hopeless in bf16 either way — but the mechanism is the opposite of the intuition: serial accumulation through a cancelling stream is self-correcting, because the running sum stays near zero where bf16's grid is fine. Sign-splitting forces each side to grow to full magnitude on the coarse part of the grid, then subtracts two large rounded numbers. Cancellation is the serial accumulator's friend, not its enemy.

### #255
**Q:** Whether splitting accumulation by exponent range, grouping products of similar magnitude, reduces fp8 rounding loss, with the verdict being error versus a single mixed-magnitude accumulator.

**Verdict:** **Band grouping cuts error ~48% (0.0396 vs 0.0767).** Accumulating each magnitude band separately keeps small products out of the large partials' shadow; the bands are combined once at the end in fp64 (in this simulation). It is #247's sorting insight in a hardware-plausible form — grouping, not ordering — and it captures most of sorting's benefit.

### #276
**Q:** Whether per-block scales that differ widely across a dot force fp32 accumulation to rescale partials in a way that adds its own rounding error, with the verdict being error versus a single global scale at the same storage.

**Verdict:** **No added error: per-block-scaled dots accumulated in fp32 err 0.04065 vs 0.04267 for a single global scale — the rescaling is free at fp32 and the block structure slightly wins on its own merits.** fp32 has enough mantissa to absorb per-block scale factors without measurable loss. (The storage error dominates both arms; this leg isolates the accumulation-side effect, which is nil.)

### #277
**Q:** Whether aligning all block scales to a common exponent before accumulation reduces fp8 dot error, with the verdict being error change versus native per-block scaling.

**Verdict:** **Alignment hurts: rounding block scales to powers of two raises error from 0.04065 to 0.08790 (+0.0473, 2.2×).** The pow2 grid is coarser than the scale distribution — snapping each scale to the nearest pow2 misfits every block by up to 41% (2^0.5). Whatever bookkeeping convenience common exponents buy, it is paid for in quantisation error at roughly double. (Contrast #304: pow2 scale *application* is exact — the loss here is in the scale values themselves being wrong, not in applying them.)

### #282
**Q:** Whether order-dependence alone sets an error floor for fp8 dots that no accumulation precision below fp64 can beat, with the verdict being the measured floor as a fraction of the dot magnitude.

**Verdict:** **The floor is real but it is per-precision, not universal: across 24 random orders, result spread (std) as a fraction of dot magnitude is bf16 5.69%, fp16 0.71%, fp32 8.5e-7.** The idea's strong form — one floor no sub-fp64 precision beats — is false: fp32's floor is ~67,000× below bf16's. The true content: within a precision, no ordering scheme beats that precision's floor; order optimisation moves you inside the spread, it does not shrink it. Only precision shrinks it.

### #283
**Q:** Whether blocked accumulation with a fixed block size gives a better error-versus-speed tradeoff than either serial or full tree accumulation for e4m3, with the verdict being the best block size by error at fixed time.

**Verdict:** **Best block size 64 (error 0.0138, vs serial 0.0767, blocked-16 0.0242, blocked-256 0.0195) — but the full tree beats every blocked variant on error (0.00642), so blocked accumulation is the best *serial-compatible* scheme, not the best scheme.** Times in this emulation are flat across schemes (~0.011 s; tree 0.001 s on numpy vectorisation) and are not evidence about hardware cost. Error vs block size is U-shaped: too small and the merge chain lengthens, too large and blocks behave like serial.

### #284
**Q:** Whether accumulating in bf16 with fp32 merge every fixed number of elements beats pure bf16 accumulation for fp8 GEMM, with the verdict being error versus merge interval.

**Verdict:** **Yes, monotonically in the interval: merge every 64 → 0.00956; 256 → 0.0188; 1024 → 0.0362; never (pure bf16) → 0.0767.** Periodic fp32 merging is blocked accumulation wearing a training-loop costume, and it buys back up to 8× of bf16's error at interval 64. The interval is the whole design: at 1024 it has already given back half the benefit.

### #285
**Q:** Whether periodic fp32 checkpointing of a bf16 accumulator prevents the long-K error blowup seen in pure bf16 accumulation, with the verdict being the checkpoint interval that keeps error within a stated bound.

**Verdict:** **No interval tested prevents it at K=65536: bound relRMS 0.01; pure bf16 errs 0.3148; checkpointing every 256 errs 0.0181, every 1024 errs 0.0353, every 4096 errs 0.0852 — all outside the bound.** Checkpointing buys a constant factor (~17× at interval 256), not a change of regime: the within-interval chains still random-walk, and at 65k terms there are enough intervals for the merged error to grow past any fixed bound. Prevention at this K needs intervals far below 256 or a precision change, not a checkpoint schedule.

### #304
**Q:** Whether accumulating scaled products where each block scale is a power of two is exact in fp32 while arbitrary scales are not, with the verdict being error split by scale type.

**Verdict:** **Confirmed exactly as stated: multiplying fp32 values by a pow2 scale is bit-exact (error 0.0, 1,000,000/1,000,000 exact), while an arbitrary scale (0.0371) rounds every single product (error 2.53e-8, inexact share 1.0).** Pow2 scales are free in fp32 — the multiply only touches the exponent. (Lab2's first pass confounded this with an fp64→fp32 input cast and reported pow2_exact=False; the clean rerun in lab2b, with fp32 inputs exact by construction, isolates the multiply and confirms exactness. Set beside #277: pow2 scales cost error when the *scale values* must be snapped to the pow2 grid, and cost nothing when the true scales happen to be pow2.)

### #330
**Q:** Whether integer accumulation of fp8 mantissas with a shared exponent could beat floating accumulation for blocked fp8 dots, with the verdict being error and cost of the integer scheme versus fp32 accumulation.

**Verdict:** **The integer scheme beats fp32 accumulation outright: error 7.51e-8 vs fp32's 1.05e-6 (14× better) and bf16's 0.0672.** Per 32-product block, mantissas are aligned to a shared exponent and summed as exact integers (int64 here; the headroom analysis is int32-feasible for e4m3 products at block 32), leaving one rounding at the block boundary instead of one per add. Cost: an alignment shift per product — the scheme trades fp32's per-step rounding for exactness at block scope. This is the Kulisch/quire idea at block scale, and on these numbers it is the best accumulator measured in the family that is not fp64.

### #331
**Q:** Whether a block floating point accumulator, with one shared exponent per block of partial sums, sits between fp8 and fp32 accumulation in accuracy, with the verdict being its error rank among the three.

**Verdict:** **It sits between, much closer to fp32 than to fp8: BFP accumulator error 0.00158, vs fp32 1.05e-6 and fp8 (e4m3) 0.613.** Rank: fp32 first, BFP second (1,500× behind fp32), fp8 third (390× behind BFP). A shared-exponent block accumulator captures most of the practical benefit — it is 390× better than the fp8 accumulator it would replace in a low-precision pipeline.

### #332
**Q:** Whether the accumulator needs headroom bits beyond fp32 when block scales are applied inside the dot rather than after it, with the verdict being overflow or precision loss counts per scale placement.

**Verdict:** **At a deliberately wide scale spread (2^-40…2^+40 folded into the products), overflow events: 0; subnormal-flush losses: 1 product in 131,072. The measurable cost of inside-scaling is not range, it is rounding: products rounded to bf16 before fp32 accumulation err 0.00180 vs 4.01e-7 for fp32 products — a 4,500× penalty paid in mantissa, not headroom.** fp32's exponent range is ample for inside-applied block scales at any realistic spread; the headroom question answers itself — the risk was never overflow.

### #333
**Q:** Whether applying the output scale before accumulation instead of after changes the result beyond rounding noise, with the verdict being output difference between the two placements.

**Verdict:** **The placements differ by 1.48e-6 relRMS — exactly rounding-noise scale for fp32, with no systematic component.** A non-pow2 output scale (0.0371) applied to the products before accumulation vs to the sum after: the results differ only in which fp32 roundings happen, not in any bias or growth. Placement is a free implementation choice at fp32.

### #334
**Q:** Whether accumulating unscaled products and scaling once at the end beats scaling each product during accumulation for per-block fp8, with the verdict being error and overflow counts per strategy.

**Verdict:** **Scaling once per block partial beats scaling every product: error 1.11e-7 vs 9.51e-7 (8.6×), overflow events 0 in both.** Fewer scale multiplies = fewer roundings; the per-product strategy pays a rounding per term for the same mathematical result. (Pow2 block scales here, so the end-scaling is exact per partial — #304's exactness is doing quiet work in this leg; with arbitrary scales the gap would narrow but the rounding-count argument stands.)

### #335
**Q:** Whether accumulation in fp32 still loses accuracy when the scale factors themselves were rounded to fp8, with the verdict being the share of total error caused by scale rounding.

**Verdict:** **Scale rounding causes 60.5% of the total error variance: with exact fp32 scales the dot errs 0.02159; with the same scales stored in e4m3 it errs 0.03433.** fp32 accumulation cannot protect a pipeline whose scales were themselves quantised to fp8 — the scale error enters multiplicatively on every block and dwarfs the accumulation error (#289) by orders of magnitude. Scales are the highest-precision real estate in the whole fp8 stack; this is the SCALE family's #170 finding (e5m2-stored scales destructive) restated as an error budget.

## Tranche accum_lab3: rounding modes and compensation

### #256
**Q:** Whether stochastic rounding in the accumulator beats round-to-nearest-even in the accumulator for long e4m3 dots, with the verdict being bias and variance of the error over repeated runs.

**Verdict:** **A single stochastic-rounded run is worse than RNE (relRMS 0.2318 vs 0.1626 at K=16384, bf16 accumulator) — SR trades bias for variance, and the variance is larger than the bias it removes. Only the mean of 16 independent SR runs beats RNE (0.0579), which is an ensemble method, not an accumulator.** SR's unbiasedness is real but it is a property of the average over runs; any one run carries more error than the deterministic rounding it replaced. (The signed-bias sub-metrics were denominator-dominated by near-zero reference dots and are not reported as findings.)

### #257
**Q:** Whether stochastic rounding applied only at storage conversion, with deterministic fp32 accumulation, captures most of the benefit of stochastic rounding everywhere, with the verdict being the share of error reduction retained.

**Verdict:** **Share retained: none — there is no benefit to retain. SR at storage conversion made the fp32-accumulated result worse (0.0477 vs RNE storage 0.0324), and SR everywhere was worse again (0.1074 vs the bf16-acc baseline 0.0646).** RNE is the better point estimate for a value that will be rounded exactly once; SR's unbiasedness only pays when the same value is re-rounded many times independently. Storage conversion is a one-shot rounding, so SR is pure added variance there.

### #258
**Q:** Whether stochastic rounding in accumulation introduces run-to-run nondeterminism large enough to break bitwise reproducibility requirements, with the verdict being the spread of outputs across repeated identical runs.

**Verdict:** **Yes, catastrophically for bitwise purposes: identical inputs accumulated 16 times with SR differ run-to-run with a standard deviation of 25.3% of the dot magnitude (max range across runs 220 on dots of mean |value| ≈ 90).** SR nondeterminism is not last-bit jitter; at bf16 accumulator precision it is a quarter of the answer. Any pipeline with reproducibility requirements cannot use SR in the accumulator at this precision.

### #259
**Q:** Whether truncation toward zero at the fp32-to-fp8 conversion point biases GEMM outputs systematically downward in magnitude, with the verdict being the measured mean signed bias.

**Verdict:** **Yes: truncation shrinks output magnitudes to a mean of 93.3% of the true magnitude (mean magnitude ratio 0.9333) — a systematic ~6.7% downward magnitude bias, versus RNE's outputs which centre on the true magnitude.** Truncation rounds every value toward zero, so the bias is one-directional by construction and survives averaging: it does not wash out over many dots, it accumulates as a scale error on everything downstream.

### #261
**Q:** Whether rounding mode at the weight conversion point matters more than rounding mode at the activation conversion point for e4m3 GEMM error, with the verdict being a ranking of the two effects.

**Verdict:** **Both matter and they compound: both-RNE 0.0324; weights-truncated 0.0535; activations-truncated 0.0643; both-truncated 0.0943.** Truncation on either side costs 1.7–2.0× the RNE error; on both sides, 2.9×. The activation side measured slightly worse, but this probe's two operands are distributionally symmetric (both standard normal), so the weight-vs-activation ranking is within the probe's own noise — the resolvable finding is that neither side is safe to truncate, not which side is worse. A real ranking needs real weight/activation distributions.

### #262
**Q:** Whether rounding mode at the output conversion point dominates total error when accumulation is already fp32, with the verdict being the fraction of total error attributable to that single conversion.

**Verdict:** **The output conversion accounts for 37.8% of total error variance: total error rises from 0.0324 (fp32 output) to 0.0410 when the output is cast to e4m3.** Not a majority — storage of the inputs is still the largest term — but the single cheapest conversion in the pipeline to keep wide is responsible for over a third of the error variance. With fp32 accumulation, the error budget is: input storage first, output conversion second, accumulation nowhere (#289).

### #273
**Q:** Whether gradient accumulation over microbatches in fp8 stays unbiased when each microbatch gradient is rounded to e4m3 before summing, with the verdict being drift from the fp32 accumulated gradient after many steps.

**Verdict:** **It does not stay unbiased: after 512 microbatches, the fp8-accumulated gradient has drifted 0.4038 relRMS from the fp32-accumulated one, with a mean signed bias of +0.3057 — the drift is systematic, not noise.** (The fp32-accumulated arm itself sits 0.0285 from the unquantised reference — that is the gradients' storage error.) An e4m3 accumulator on gradient streams manufactures a directional error that grows with step count; this is the training-side form of #243's absorption failure.

### #274
**Q:** Whether accumulating microbatch gradients in fp32 while storing each gradient in fp8 beats accumulating in fp8 outright, with the verdict being final loss difference on a fixed short training probe.

**Verdict:** **Decisively: final loss fp32 reference 0.007946; gradients stored fp8 + accumulated fp32: 0.007946 (identical to five digits — the fp8 storage of updates costs nothing measurable); accumulated in fp8 outright: 0.221977, 28× worse.** The storage/accumulation split from #289 holds in a training loop: store narrow, accumulate wide. (Synthetic linear-regression probe, fixed seed and data; the fp8-acc arm also requantised the weight vector each step, disclosed in the raw record.)

### #275
**Q:** Whether the order in which microbatch gradients are accumulated changes the fp8 training result, with the verdict being the spread of final losses across shuffled orders.

**Verdict:** **Order moves the final loss by 1.49% relative spread across 8 shuffles (losses 0.007894–0.008012) in the fp8-storage/fp32-accumulation arm.** Small but real: at this precision the training result is a distribution over orders, not a number — the training-loop echo of #246. In the fp8-accumulation arm the order effect would be swamped by #274's 28× error; order only becomes the visible term once accumulation is wide.

### #278
**Q:** Whether Kahan compensated accumulation in an fp8 GEMM recovers enough accuracy to justify its extra operations, with the verdict being error reduction divided by time cost.

**Verdict:** **Kahan in a bf16 accumulator cuts error 37.0× (0.0928 → 0.00251) at 3.8× the emulation time — a ~10× error-reduction-per-time trade.** Whether that justifies itself depends on the alternative: against simply using fp32 accumulation (error ~1e-6, hardware-cheap on this GPU class) it does not; in a pipeline pinned to bf16 accumulators by hardware, 37× for 3.8× is the best compensation deal measured. (Time ratio is from the numpy emulation — the operation count ratio, ~4 ops per add vs 1, is the portable part.)

### #279
**Q:** Whether a two-term compensated accumulator captures most of the Kahan benefit for e4m3 dots at lower cost, with the verdict being the percentage of Kahan error reduction retained.

**Verdict:** **It captures all of it: Neumaier two-term compensation errs 0.00165 vs Kahan's 0.00251 — 100.9% of Kahan's error reduction retained (marginally better than Kahan on this probe).** The second-order term Kahan tracks is not where the remaining error lives. If compensation is used at all, the two-term form is the whole benefit at lower state.

### #280
**Q:** Whether compensated accumulation matters only when products nearly cancel, with the verdict being error benefit split by cancellation level of the test vectors.

**Verdict:** **Partially measured — only the high-cancellation bin populated. In that bin (true sum < 3% of Σ|products|), compensation is worth 21× (plain bf16 relRMS 12.84 vs Kahan 0.605).** The low/medium bins did not populate: the construction (mean-subtracted product streams) forced near-total cancellation in all 24 trials, an artefact disclosed here rather than papered over. The claim "compensation matters only under cancellation" is consistent with the one bin measured plus #278's modest 37× on ordinary vectors, but the split itself was not measured and the leg is recorded as a partial.

### #281
**Q:** Whether products that land in the denormal range of the accumulator get flushed or rounded in a way that biases long fp8 dots, with the verdict being signed bias on vectors built from tiny products.

**Verdict:** **In the subnormal regime the e4m3 accumulator returns noise: relRMS 1.0 (output uncorrelated with the true sum) with a mean signed bias of +0.03125, where fp32 accumulation of the same tiny products errs 1.1e-6.** 100% of partials sat in e4m3's subnormal range (below 2^-6), where the grid has at most 3 mantissa steps — the running sum quantises to a handful of values and the dot's information is destroyed, with a small positive bias from the rounding asymmetry. Subnormal-range accumulation in fp8 is not degraded precision; it is no precision.

### #308
**Q:** Whether stochastic rounding in gradient accumulation prevents the stagnation where small updates round to zero in round-to-nearest mode, with the verdict being the smallest update size that still moves the weight.

**Verdict:** **Confirmed cleanly. In bf16 (ulp 0.00390625 at w=1.0), RNE moves the weight by exactly 0.0 for every update ≤ 0.5 ulp — stagnation is total below half an ulp. SR moves it in aggregate at every size tested, tracking the exact expectation: at 0.5 ulp, net +0.867 over 400 updates (exact 0.781); at 0.01 ulp, net +0.0234 (exact 0.0156).** Smallest moving update: RNE — just above 0.5 ulp; SR — no floor found, movement persists at 0.01 ulp (1% of an ulp) given enough steps. This is SR's one unambiguous win in the family, and it is a training-side win (#256/#258 price it on the inference side).

### #309
**Q:** Whether error feedback, carrying the rounding residue of each fp8 accumulation into the next step, recovers the accuracy lost to fp8 storage, with the verdict being convergence gap versus plain fp8 accumulation.

**Verdict:** **Error feedback recovers 45×: accumulating a 2,000-step stream through fp8 storage errs 0.0261 plain vs 0.000580 with residue feedback.** The residue is the information fp8 storage discards; carrying it forward costs one extra fp32 vector and buys back nearly all of the loss. Of the compensation schemes measured, feedback is the strongest per unit of machinery — because it fixes storage error, which is the dominant term (#289), rather than accumulation error.

### #310
**Q:** Whether accumulation over many training steps amplifies a tiny per-step fp8 bias into a visible model drift, with the verdict being parameter drift after a fixed number of steps.

**Verdict:** **Not at 10,000 steps on this probe: parameter drift is 0.144% relRMS (mean signed drift −0.00110) against a reference that includes a deliberate +0.0002/step systematic update component.** The per-step fp8 rounding of updates behaves like noise at this scale, not like a compounding bias — the systematic component of the updates survives quantisation almost intact. Drift amplification would need either far more steps or a bias mechanism (like #259's truncation) that pushes the same direction every step; RNE storage does not supply one.

### #326
**Q:** Whether rounding the product before accumulation, rather than rounding only the running sum, changes fp8 dot error materially, with the verdict being error for product-rounded versus sum-rounded schemes.

**Verdict:** **Product rounding is 37× cheaper than sum rounding: products rounded to bf16 then accumulated in fp32 err 0.00173; exact products accumulated in bf16 err 0.0642.** A product is rounded once; a running sum is rounded K times, each time at the magnitude of everything accumulated so far. Where the rounding happens matters more than the precision it happens in — one bf16 rounding per product beats one bf16 rounding per partial by the full chain-length factor.

### #327
**Q:** Whether keeping products in bf16 inside a fp32 accumulator beats keeping products in fp8 inside the same accumulator, with the verdict being how much of the total error comes from product rounding alone.

**Verdict:** **With an fp32 accumulator, essentially all of the error is product rounding: exact products err 1.21e-6; bf16 products 0.00173; e4m3 products 0.0324.** bf16 products beat fp8 products 19×, and both are pure product-rounding error — the accumulator contributes nothing measurable underneath. "Accumulation precision" debates that keep products in fp8 are debating the wrong term (#289 again, from the product side).

### #336
**Q:** Whether repeated accumulation and requantisation cycles, as in recurrent or iterative refinement loops, compound fp8 error geometrically, with the verdict being error growth per iteration.

**Verdict:** **Compounding is superlinear but sub-geometric: fitted growth exponent 0.795 (error: 1 iter 0.0266 → 2: 0.0381 → 4: 0.0576 → 8: 0.1029 → 16: 0.2369 → 32: 0.4185 → 64: 0.5751).** Faster than a random walk (0.5) — each cycle's requantisation error is correlated with the state it corrupts — but slower than linear, let alone geometric. Practical form: an fp8 state carried through ~16 refinement cycles has already lost a quarter of its magnitude to quantisation noise; recurrent fp8 state has a working lifetime measured in tens of cycles. (Set beside session 4's #234–#236: the recurrent state cache was also the one tensor family whose scales did not transfer.)

## Tranche accum_lab4 (+4b/4c): attention, norms, router, stacks, KV

Toy attention: seq 256, head dim 128, synthetic Q/K/V; stack legs: 12-layer
tanh-residual stack, hidden 512, e4m3-quantised weights.

### #271
**Q:** Whether attention softmax denominators need fp32 accumulation even when the surrounding GEMMs tolerate bf16 accumulation, with the verdict being attention output error per denominator precision.

**Verdict:** **Yes — the denominator is the most precision-hungry scalar in attention. With everything else exact: denominator in fp32 → output error 2.3e-7; bf16 → 0.0438; e4m3 → 1.55 (output destroyed).** A bf16 denominator alone costs 4.4% output error — more than a bf16 GEMM accumulation costs the whole dot at these lengths — because the denominator error scales every probability in the row multiplicatively. Denominators stay fp32.

### #272
**Q:** Whether accumulating attention scores in fp8 before the softmax corrupts the probability distribution more than accumulating the value-weighted sum in fp8, with the verdict being a ranking of the two error sites.

**Verdict:** **Scores first, value-sum second: fp8 accumulation of the QK scores errs 0.3128 on the attention output; fp8 accumulation of the probability×V sum errs 0.2199.** Score errors pass through the softmax's exponential, which amplifies the large-score end; value-sum errors pass through a weighted average, which dilutes them. If one site gets the wide accumulator, it is the score dot.

### #296
**Q:** Whether accumulating the query-key dot in fp8 but the attention output dot in fp32 gives a better accuracy tradeoff than the reverse split, with the verdict being which split loses less accuracy on a fixed attention probe.

**Verdict:** **The reverse split loses less: QK in fp32 + output dot in fp8 errs 0.2199, against QK in fp8 + output in fp32 at 0.3128.** Same ranking as #272 from the other direction — the score dot is where fp8 accumulation does the damage, so the fp32 budget belongs there.

### #297
**Q:** Whether softmax denominator accumulation in fp32 protects against a single large score dominating and rounding away all small scores in fp8, with the verdict being probability mass lost per denominator precision.

**Verdict:** **With one score 12 above the rest (true small-score mass 4.25e-5): fp32 loses ~0% of the small mass; bf16 loses 4.2%; e4m3 loses 100.0% — the computed small mass is exactly 0.0, every small term absorbed against the running denominator.** The small scores are individually negligible and collectively the entire tail of the distribution; an fp8 denominator deletes the tail wholesale. (Lab4's first pass used a gap of 30 and a mis-built numerator that measured nothing; the rerun in lab4b with gap 12 and both sides accumulated in the tested precision is the measurement reported here.)

### #298
**Q:** Whether log-sum-exp accumulation for softmax in fp8 needs a max-subtraction step more urgently than in fp32, with the verdict being overflow or underflow counts with and without the step.

**Verdict:** **Without max subtraction, 6,804 of 131,072 exp terms (5.2%) overflow to Inf when exp is held in bf16; with max subtraction, zero overflows.** The 63,063 underflow-to-zero terms in the shifted arm are not a loss — after shifting, those terms are below 1e-38 relative to the row max and carry no probability mass. In low precision the max-subtraction step is not an optimisation; without it the softmax produces Infs on ordinary wide-range score distributions. (Lab4's first design stored exp outputs under per-row scales, which normalised the overflow away before it could be counted; lab4b's bf16-exp rerun is the measurement reported.)

### #299
**Q:** Whether layernorm mean and variance accumulation in fp8 biases the normalisation enough to shift every output of the layer, with the verdict being output shift per accumulation precision.

**Verdict:** **Statistics accumulation precision shifts the whole layer: normalised-output error fp32 statistics 3.2e-7; bf16 0.2385; e4m3 5.95 (the normalised output is unrecognisable).** A mean/variance error is not per-element noise — it re-centres and re-scales every output of the layer coherently, which is why a bf16 statistics path costs 24% output error even though the normalisation arithmetic itself is elementwise. LayerNorm statistics are fp32 territory, full stop.

### #300
**Q:** Whether accumulating variance with a one-pass formula in fp8 loses more accuracy than a two-pass formula, with the verdict being variance error for each formula at the same storage.

**Verdict:** **A tie at total loss: one-pass variance error 0.9856, two-pass 0.9854 in an e4m3 accumulator.** The textbook one-pass cancellation problem is real but invisible here — both formulas are destroyed by the accumulator before their difference can express itself. Formula choice is a second-order question that only exists once the accumulator works.

### #301
**Q:** Whether Welford online accumulation beats naive sum and sum-of-squares accumulation for fp8 layernorm statistics, with the verdict being a ranking of the three methods by error.

**Verdict:** **Ranking, such as it is: Welford 0.9854316 < two-pass 0.9854325 < one-pass 0.9856132 — a dead heat at ~98.5% error.** Welford "wins" by 2e-4 relative on a quantity that is entirely wrong in all three arms. The honest verdict: in an fp8 accumulator there is no ranking; all layernorm statistics methods fail identically, and Welford's genuine advantage (visible in fp32/bf16 work elsewhere) cannot be measured through this much accumulator noise.

### #302
**Q:** Whether accumulation precision for the embedding lookup sum in a MoE router changes which experts get picked, with the verdict being the rate of top-k selection flips per precision.

**Verdict:** **Router-dot accumulation precision flips selections at rates that should end the discussion: e4m3 accumulation flips 58.2% of top-8 slots; bf16 9.2%; fp16 2.3%; fp32 0% (synthetic 2048→256 router dots, 64 tokens).** Set beside SCALE #203 (fp8 on the finished logits flips 19.1%): accumulating the router dot in fp8 is three times worse than quantising its output. The router needs precision in the accumulation, not just at the storage points around it.

### #303
**Q:** Whether router score accumulation in fp8 creates a systematic bias toward certain experts, with the verdict being selection frequency skew versus the fp32 router.

**Verdict:** **No systematic favouritism on this probe — the flips are symmetric noise: max selection-frequency deviation under e4m3 accumulation is 0.0078 (one extra selection in 512), mean absolute deviation 0.0023; bf16 and fp16 are proportionally smaller.** fp8 accumulation scrambles *which* experts fire without consistently favouring any of them. Caveat: this is a random-geometry router; a trained router's near-tie structure could convert the same noise into directional skew, which this probe cannot see.

### #293
**Q:** Whether accumulation error compounds across stacked fp8 layers faster than it compounds across K within one layer, with the verdict being error growth per layer versus per doubling of K.

**Verdict:** **Across layers, error grows gently and saturates: per-layer error 0.0145 → 0.0512 over 12 layers, with the layer-over-layer ratio decaying from ~1.4 toward ~1.06 (tanh contraction absorbs it). Across K within one GEMM, a doubling costs a flat ~1.36× (bf16: K=512 0.0263 → K=1024 0.0356).** Twelve layers of compounding (3.5× total) is roughly two K-doublings' worth — depth is the gentler axis, because each layer's nonlinearity contracts what the previous layer's error became.

### #294
**Q:** Whether layer-by-layer rescaling between fp8 GEMMs resets accumulation error or carries it forward, with the verdict being output error with and without rescaling at each layer.

**Verdict:** **Requantising activations to e4m3 at every layer makes the end error worse, not better: 0.1190 with per-layer rescaling vs 0.0512 without.** Rescaling does not reset anything — the error already made is inside the values; requantisation only adds a fresh storage error per layer on top of it. Carrying activations in fp32 between fp8 GEMMs is worth 2.3× at the stack output.

### #295
**Q:** Whether the residual stream should accumulate in fp32 even when every GEMM around it is fp8, with the verdict being end-of-stack error for fp32 versus fp8 residual accumulation.

**Verdict:** **Yes: end-of-stack error 0.0512 with an fp32 residual stream vs 0.1207 with the residual carried in e4m3 — the residual is the stack's memory, and quantising it taxes every subsequent layer.** The GEMMs around it can be as narrow as they like; the stream they all read from and write to should stay wide. (Mirrors SCALE #195's carried-scale rot from the value side.)

### #311
**Q:** Whether mixed accumulation, where early layers accumulate in fp32 and later layers in bf16, beats uniform bf16 accumulation at the same cost, with the verdict being end error per placement strategy.

**Verdict:** **Mixed beats uniform, and early precision beats late precision at equal cost: uniform bf16 0.0613; first-half fp32 0.0538; second-half fp32 0.0584; uniform fp32-accumulation 0.0510.** With six wide layers to spend, spending them early buys 0.0075 of end error; spending them late buys 0.0029 — early errors pass through more downstream layers, so they are worth more to prevent.

### #312
**Q:** Whether the first and last layers of a stack need higher accumulation precision than middle layers for fp8 inference, with the verdict being sensitivity ranking of layers to accumulation downgrade.

**Verdict:** **Ranking: first layer most sensitive, then middle, then last — but the spread is small. Downgrading one layer to bf16 accumulation (rest fp32-acc): layer 0 → end error 0.0531; layer 5 → 0.0518; layer 11 → 0.0514, against 0.0510 with no downgrade.** The first layer's downgrade costs 4× the last layer's, consistent with #311, but no single layer is a cliff: sensitivity is graded, not concentrated.

### #313
**Q:** Whether accumulation precision requirements shrink when inputs are clipped to a narrower range before quantisation, with the verdict being the lowest accumulation precision that passes at each clip range.

**Verdict:** **They do not shrink — they grow. Lowest precision passing relRMS 0.01: unclipped → fp16 (0.00738); clipped at 99.9% → fp16 (0.00947); at 99% → fp32 (fp16 slips to 0.01010); at 95% → fp32 (fp16 0.01025).** Clipping slightly worsens accumulation error at every precision in this probe (e4m3: 0.547 unclipped → 0.672 at 95%): removing the tails concentrates the distribution, the per-tensor scale shrinks onto a denser grid region, and the accumulation sees relatively larger rounding per product. The intuition that narrower range = easier accumulation is not supported.

### #337
**Q:** Whether KV cache accumulation over long contexts in fp8 drifts as more tokens are added, with the verdict being attention output error versus context length.

**Verdict:** **No drift — the error is large and flat: per-tensor-scaled e4m3 cache gives attention output error 1.477 at 256 tokens, 1.454 at 1024, 1.312 at 4096.** Nothing accumulates over length because nothing is being accumulated — each token's K/V is stored once, and the error is set by the storage granularity from the first token. (Per-tensor cache scaling is the coarse choice; the campaign's SCALE legs showed per-channel/block cache scaling errs ~0.02. This leg's number is the per-tensor warning label, and its flatness over length is the finding.)

### #338
**Q:** Whether accumulating attention over cached keys in fp8 favours recent tokens because later additions round against a larger running sum, with the verdict being measured recency bias in the output.

**Verdict:** **Recency bias is real and runs in the direction the idea proposed — but absorption dwarfs it. Under incremental accumulation of the attention denominator stream (512 terms): mean survival weight by position — bf16 accumulator: first quarter 0.184, middle 0.072, last quarter 0.440; e4m3 delayed-scale: 0.108 / 0.201 / 0.268. Late tokens keep 2.4–6× more of their true weight than early ones, because an early contribution is re-rounded at every subsequent step while a late one is rounded once. But 87.9% (bf16) to 93.8% (e4m3) of all terms are fully absorbed — doubling them changes the final sum by nothing — and the e4m3 stream's final sum is 8.64 against a true 40.32.** Individual survival weights are chaotic (0 to 3.9); the quarter means are the stable statistic. (Two artefact designs were caught and discarded on the way: lab4's end-point divergence, which did not measure recency, and lab4b's per-step self-scaled requantisation, which is a no-op on a scalar — both disclosed in the raw records.)

### #339
**Q:** Whether prefix-sum style accumulation for causal attention in fp8 gives different results from recomputing each dot from scratch, with the verdict being divergence between incremental and fresh computation.

**Verdict:** **The divergence is large from the first checkpoint and flat: incremental-vs-fresh attention output divergence 1.519 at position 64, 1.272 at 256, 1.276 at 1024.** Incremental fp8 attention state does not gradually drift away from fresh computation — it is simply a different, much noisier computation from the start, and the gap neither grows nor heals with position. (Per-tensor cache scaling as in #337; the flatness is the finding, the magnitude is the granularity's fault.)

### #346
**Q:** Whether accumulation rounding errors across many dots are independent enough to cancel at the model level or correlate into a systematic shift, with the verdict being measured correlation of errors across layers.

**Verdict:** **They correlate: mean pairwise signed-error correlation across the 12 layers is 0.515, and 51.5% of layer pairs have |correlation| > 0.5.** fp8 errors in a stack are not independent noise that averages out — the same input structure produces the same-signed errors layer after layer, so stack error grows like a systematic shift, not a random walk. This is the cross-layer counterpart of #263's within-dot sqrt-K: inside a dot, errors walk; across layers, they march.

### #347
**Q:** Whether calibrating a per-layer correction bias can cancel the systematic part of fp8 accumulation error, with the verdict being error reduction from a fitted bias alone.

**Verdict:** **It cannot — the fitted bias does not transfer: test-batch error 0.0530 without correction vs 0.0546 with the calibration batch's mean error subtracted (slightly worse).** #346's correlation is input-dependent structure, not a constant offset: the systematic part lives in directions that change with the input, so a fixed bias fitted on one batch is noise on the next. The systematic error is real and uncorrectable by the cheap route.

## Tranche accum_lab5: prediction, flagging, adaptive precision

### #305
**Q:** Whether delayed scaling, where scales update from accumulated amax history, interacts with accumulation precision to change GEMM error over time, with the verdict being error drift across scale updates.

**Verdict:** **Barely: over 200 steps of +0.4%/step distribution drift with scales refreshed every 25 steps, bf16-accumulation error drifts 0.0340 → 0.0378 (+11% relative) while fp32 stays flat at ~5.5e-7.** Delayed scaling's staleness and accumulation precision do not compound each other in any material way — the drift cost lands on the quantisation side (stale scales), and it is small at this drift rate. The interaction the idea hypothesises is not measurable here.

### #306
**Q:** Whether amax accumulation for dynamic scaling should itself be exact or can tolerate fp8 rounding, with the verdict being scale error and downstream GEMM error per amax method.

**Verdict:** **Amax can tolerate rounding completely: computing amax over the e4m3-rounded tensor gives a scale with 0.0 relative error (the maximum element quantises to the top code of its own scale — the amax is self-consistent), and amax over bf16-rounded values errs 0.14% on the scale with downstream GEMM error unchanged (0.02521 vs 0.02549 exact — inside noise).** The max is the one statistic quantisation cannot hurt, because the scale is defined by it. Amax exactness is a non-requirement.

### #307
**Q:** Whether accumulating amax over a whole tensor versus per block changes the effective accumulation error of the GEMM that follows, with the verdict being error per amax granularity.

**Verdict:** **Downstream GEMM error: block-32 amax 0.01714 < per-tensor amax 0.02254 << p99.9 amax 0.33513.** The p99.9 result is the warning: on this heavy-tailed tensor, basing the scale on the 99.9th percentile clips real signal and costs 15× the error. (No contradiction with SCALE #155, where p999 was the most *stable* scale statistic over sampling — stability of the statistic and downstream error after clipping are different questions, and here clipping loses.)

### #314
**Q:** Whether accumulation error scales with the number of output channels sharing one accumulator pattern or is independent per output, with the verdict being error correlation across outputs of the same GEMM.

**Verdict:** **Independent: mean cross-output signed-error correlation is −0.0008 (0.15% of output pairs exceed |0.5|).** Outputs sharing an input vector and an accumulation pattern still err independently, because each output's rounding chain runs over a different weight row. Set beside #346 (errors correlate 0.515 across *layers*): correlation lives along the depth axis, not the width axis.

### #340
**Q:** Whether accumulation error in fp8 GEMM can be predicted from input statistics alone without running the GEMM, with the verdict being prediction accuracy of a simple error model over many shapes.

**Verdict:** **Poorly: a log-linear model on (log2 K, log dynamic range, density) over 300 varied dots explains R² = 0.279 of log-error variance (median prediction ratio 0.95 — unbiased but uselessly wide).** The median is right and the spread is enormous: accumulation error depends on the realised rounding path, not on summary statistics of the inputs. Cheap prediction of *which* dots will err is not available from these features — which is why #341's flag fails too.

### #341
**Q:** Whether a cheap online error estimate, tracking accumulator magnitude versus product magnitude, can flag fp8 dots that need fp32 redo, with the verdict being flag precision and recall against true high-error dots.

**Verdict:** **This statistic cannot flag: at a top-25% flag rate, precision is 0.04 and recall 0.10 against the true top-decile-error dots; at top-10% flagging, precision and recall are both 0.0.** The max-partial/mean-product ratio carries essentially no information about realised accumulation error (consistent with #340). Recorded as a clean negative for this statistic, not for flagging in principle.

### #342
**Q:** Whether redoing only the flagged worst dots in fp32 recovers most of the full fp32 accuracy at a fraction of the cost, with the verdict being accuracy recovered per percentage of dots redone.

**Verdict:** **With #341's flag, no: redoing the flagged 10% recovers nothing (hybrid relRMS 0.3811 vs 0.3815 unredone); 25% → 0.3210; 50% → 0.1037.** The recovery curve is just the redone share collecting its average benefit — the flag contributes no targeting value, so selective redo degenerates into partial redo. The strategy is sound exactly when the flag is; here the flag is not, and the numbers say so honestly.

### #343
**Q:** Whether accumulation precision can be chosen per row based on row magnitude, with the verdict being total error and time for adaptive precision versus uniform fp32.

**Verdict:** **Weak: putting the top-quartile rows by dynamic range into fp32 (25% of rows at fp32 cost) improves total error from 0.0871 (uniform bf16) to 0.0738 — a 15% gain for 25% of the fp32 cost, against uniform fp32's 1.36e-6.** Row magnitude is a poor precision selector (same lesson as #341): the rows that err are not reliably the rows that look dangerous. Adaptive precision by simple statistics buys little.

### #344
**Q:** Whether accumulation precision can be chosen per token in a MoE layer based on token routing confidence, with the verdict being output error per adaptive policy.

**Verdict:** **Weak but real: accumulating the lowest-margin quartile of tokens in fp32 (25% of tokens at fp32) improves MoE output error from 0.02615 (uniform bf16) to 0.02266 (−13%), against uniform fp32's 4.04e-7.** Routing confidence is a slightly better selector than row magnitude (#343) — uncertain tokens do err a bit more — but the gain is nowhere near the precision gap it samples from. Confidence-based adaptation is a marginal optimisation, not a strategy.

### #345
**Q:** Whether the accumulation error of an fp8 GEMM shows up more in the largest outputs or spread evenly across outputs, with the verdict being error concentration measured across the output distribution.

**Verdict:** **Absolute error concentrates mildly in large outputs (top decile holds 16.0% of total absolute error; magnitude–error correlation 0.294), but relative error concentrates heavily in small outputs: mean relative error 0.0381 in the top decile vs 0.4695 in the rest.** Both statements are true and they answer different worries: the outputs that matter most in absolute terms carry a bit more than their share of error; the outputs most likely to be individually wrong are the small ones.

### #348
**Q:** Whether accumulation in fp32 with fp8 storage beats accumulation in bf16 with bf16 storage at the same memory traffic for model quality, with the verdict being quality per byte moved for each scheme.

**Verdict:** **It does not need the traffic handicap — it wins outright: fp8 storage + fp32 accumulation errs 0.0436 at 1 byte/element; bf16 storage + bf16 accumulation errs 0.1038 at 2 bytes/element. Per byte moved: 0.0436 vs 0.0519.** The narrow-storage/wide-accumulation scheme is better on quality, better on traffic, and better on quality-per-byte simultaneously. bf16-everything is dominated on every axis this leg measures. (Traffic counted on operand storage; accumulation is on-chip in both schemes.)

## Tranche accum_lab6: format pairs and FMA

### #315
**Q:** Whether fused multiply-add accumulation in fp8 hardware rounds once per product-add while separate multiply and add round twice, with the verdict being error difference between fused and unfused paths.

**Verdict:** **Separate multiply-then-add costs 7.3% more error than FMA in a bf16 accumulator (0.07022 vs 0.06542).** The second rounding is real but small — the product rounding is a minor term next to the running-sum rounding it joins (#326's asymmetry in miniature). FMA's advantage in accumulation is worth single-digit percent, not a regime change.

### #322
**Q:** Whether accumulation order effects are larger for e5m2 inputs than for e4m3 inputs at the same K because of the wider exponent range, with the verdict being order-dependence magnitude per format.

**Verdict:** **No difference: forward-vs-reversed order divergence is 0.10143 (e4m3 inputs) vs 0.10248 (e5m2 inputs) in a bf16 accumulator — 1% apart.** Order dependence is set by the accumulator's mantissa, not by the inputs' exponent range. The wider-range format does not pay an order tax.

### #323
**Q:** Whether bf16 accumulation of e5m2 products is safer than bf16 accumulation of e4m3 products because the formats share exponent width, with the verdict being error comparison between the two pairings.

**Verdict:** **Marginally, in the predicted direction: bf16 accumulation error 0.08017 for e5m2 products vs 0.08345 for e4m3 products (−4%).** The shared 8-bit exponent story is not wrong, it is just small — e5m2 products land on bf16-representable exponents more often, but the products' mantissas still round identically. A 4% effect is a curiosity, not a design rule. (fp32-accumulation arms are identical at ~1.2e-6, as expected.)

### #324
**Q:** Whether fp16 accumulation overflows on e5m2 dots that fp32 accumulation handles fine, with the verdict being the input magnitude where fp16 accumulation first produces infinity.

**Verdict:** **First overflow at operand scale 1024 (K=1024, e5m2 storage): partial sums cross fp16's 65,504 ceiling there; scales 1–256 accumulate finitely, and fp32 handles the 1024 case without incident.** The margin is the product of K and operand magnitude — at realistic unit-scale activations the ceiling is far away, but e5m2's whole point is wide-range data, and wide-range data is exactly what walks an fp16 accumulator into the ceiling. Range in the inputs must be matched by range in the accumulator.

### #325
**Q:** Whether accumulating in the wider of the two input formats beats accumulating in the narrower when an fp8 GEMM mixes e4m3 and e5m2 inputs, with the verdict being error per accumulation format choice.

**Verdict:** **The narrower format wins: mixed e4m3×e5m2 products accumulated in e4m3 err 0.6659 vs 0.8541 in e5m2 — e4m3's finer grid matters more than e5m2's wider range for partial sums that are already in range.** Both are catastrophic next to bf16 accumulation (0.0599) and fp32 (1.1e-6), so the verdict is about which fp8 accumulator loses less, not about a usable option: if an fp8 accumulator is forced on a mixed-format GEMM, choose the finer grid, not the wider exponent.

## Tranche accum_lane + accum_lane2: vendor and Triton lanes on the 9070 XT

Measured on the RX 9070 XT (gfx1201), torch 2.11 / ROCm 7.2.4, identical e4m3-quantised inputs (256×1024×256 unless noted), fp64 dequantised reference. Two construction notes: torch `_scaled_mm` only accepts a row-major × column-major operand pair, so the NT orientation is measured as the transposed problem in TN form; and numpy arrays derived from a transposed view arrive F-ordered, which silently cancels a later `.t()` — `ascontiguousarray` is load-bearing in the operand construction (recon21).

### #267
**Q:** Whether the reduction order used by hipBLASLt's fp8 GEMM produces measurably different results from the reduction order used by rocBLAS on identical inputs, with the verdict being maximum output difference between the two libraries.

**Verdict:** **The two lanes' outputs differ by 0.00290 relRMS (max abs 0.519) — but the difference is the rocBLAS arm's operand representation, not its reduction order.** The rocBLAS arm (torch.matmul on the identical values stored in bf16, fp32 accumulation) carries its own error of 0.002899 against the fp64 reference — numerically the whole inter-lane difference — while the hipBLASLt FP8 lane sits at 3.5e-7. Any pure reduction-order component is below the bf16 operand-rounding floor and not separately visible in this construction: on identical inputs the libraries disagree exactly as much as the lower-precision operand format forces, and no more.

### #268
**Q:** Whether torch's scaled_mm on ROCm uses hipBLASLt internally and matches its results bitwise, with the verdict being percentage of outputs differing between torch and a direct hipBLASLt call.

**Verdict:** **BLOCKED — the direct-library arm cannot be built on this system: the hipBLASLt development headers (`hipblasLt.h`) are not installed anywhere (searched /opt and the full filesystem, recon23); only the runtime `libhipblaslt.so` ships with this ROCm 7.2.4 install.** torch's `_scaled_mm` is documented to dispatch to hipBLASLt on ROCm, but the bitwise comparison needs a compiled direct call, and that needs the headers. Missing piece named: hipblaslt-dev headers. (Consistent with #317's finding that even large tile changes leave Triton outputs bit-identical — library-internal kernel choice on this stack appears to fix one reduction order — but that is a neighbouring measurement, not this verdict.)

### #287
**Q:** Whether accumulation error differs across the four GEMM orientations on identical data, with the verdict being accumulation error per orientation.

**Verdict:** **No difference on the orientations this stack can run: TN errs 3.4916e-7 and NT 3.4885e-7 against the fp64 reference — a tie to three significant figures. NN and TT are not reachable through torch's FP8 lane at all** (the API accepts only row-major × column-major and rejects both with that message; the direct-library route that could set transpose flags is blocked per #268). Orientation is a performance choice on gfx1201, not an accuracy one.

### #288
**Q:** Whether the one good TN orientation also gives the lowest accumulation error or whether accuracy and speed pull in opposite directions, with the verdict being whether the TN orientation's error is minimal among the four.

**Verdict:** **Speed and accuracy do not pull apart: NT is nominally lowest at 3.4885e-7 vs TN's 3.4916e-7 — 0.09% apart, a tie — so the fast orientation (TN, per the campaign's FP8 census record) gives up nothing measurable in accumulation accuracy.** There is no accuracy tax for taking the fast orientation, and no accuracy prize for avoiding it.

### #316
**Q:** Whether the tensor-core accumulation path and the scalar fallback path diverge measurably on the same fp8 GEMM, with the verdict being maximum divergence between the two paths.

**Verdict:** **They diverge only at fp32-rounding level: max absolute divergence 1.75e-4 on outputs of RMS ~30 (relative ~1e-6), and the tensor path's own error (3.49e-7) is actually below the fp32 GEMM path's (6.34e-7).** The fallback arm here is the fp32 GEMM/einsum reduction on dequantised values (the non-WMMA route); both paths accumulate in fp32 and their disagreement is the rounding noise of different reduction orders — three orders of magnitude below the fp8 storage error. Which path a GEMM takes is not an accuracy decision.

### #269
**Q:** Whether a Triton fp8 GEMM with fp32 accumulator has measurably worse accumulation error than the vendor library on the same shape, with the verdict being the error gap between Triton and vendor accumulation.

**Verdict:** **No gap: Triton errs 3.4886e-7 vs hipBLASLt's 3.4916e-7 (ratio 0.9991) on identical inputs.** A hand-written Triton fp8 GEMM with an fp32 accumulator matches the vendor library's accumulation accuracy exactly at this shape — the vendor advantage, where it exists, is speed and coverage, not accumulation quality.

### #317
**Q:** Whether changing the Triton tile size changes fp8 GEMM outputs through reduction order, with the verdict being output variation across tile sizes on identical inputs.

**Verdict:** **Zero variation: BLOCK_K ∈ {32, 64, 128, 256} produces bit-identical outputs (max pairwise difference exactly 0.0, all errors 3.4886e-7).** On this backend the WMMA accumulation order is fixed by the instruction, not by the tiling — tile size is a pure performance knob with no reproducibility or accuracy side effects.

### #318
**Q:** Whether a wavefront that accumulates partial products in shared memory and reduces once differs in error from one that reduces through global memory in stages, with the verdict being error per reduction structure.

**Verdict:** **A tie: single-pass (register) accumulation errs 3.4886e-7, staged split-8 through global fp32 partials errs 3.4834e-7.** With fp32 partials, staging through memory costs no accuracy — the partials are wide enough that the second reduction stage adds nothing measurable.

### #319
**Q:** Whether shared-memory accumulation and register accumulation in a Triton fp8 GEMM produce bitwise-different outputs, with the verdict being the bitwise difference rate between the two accumulation sites.

**Verdict:** **9.78% of outputs differ bitwise between the register (single-pass) and staged routes, max difference 1.5e-5.** (The staged arm stages partials through global memory, the cross-programme route available in Triton; within-programme shared-memory staging is compiler-managed and not separately addressable.) The two reduction groupings round differently on about one output in ten, at magnitudes ~1e-6 relative — bitwise-different, numerically irrelevant.

### #320
**Q:** Whether atomic-add split-K accumulation is nondeterministic across runs on the same inputs, with the verdict being run-to-run output spread for atomic versus deterministic reduction.

**Verdict:** **Yes, nondeterministic but negligibly so: across 16 identical runs, 11.4% of outputs vary, with max spread 1.9e-5 absolute and run-pair relRMS 2.2e-8; the deterministic two-stage reduction's spread is exactly 0.** Atomic ordering noise is real and measurable with a bitwise comparator, and about eight orders of magnitude below the fp8 storage error — it cannot move any downstream verdict.

### #321
**Q:** What deterministic accumulation mode costs in speed on real fp8 GEMM shapes, with the verdict being the speed penalty percentage for deterministic reduction.

**Verdict:** **Deterministic reduction is not a cost on this stack — it is 8.2× faster than the atomic route (0.369 ms vs 3.030 ms at 1024×4096×1024, a "penalty" of −87.8%).** fp32 global atomic adds with 16-way same-address contention are the expensive epilogue on gfx1201; the staged deterministic reduction wins on speed AND reproducibility simultaneously. The usual assumption that determinism is bought with speed is inverted here.

### #349
**Q:** What the speed ratio between fp32 and bf16 accumulation is on gfx1201 at matched throughput, with the verdict being the measured accumulation-precision speed ratio.

**Verdict:** **No bf16 speed advantage: fp32 accumulation runs 0.272 ms vs 0.301 ms for bf16 accumulation at 1024×4096×1024 (bf16/fp32 speed ratio 0.90).** Construction disclosed: a native bf16-accumulator `tl.dot` is rejected by this Triton/ROCm backend, so the bf16 arm emulates accumulation by rounding the running sum to bf16 after each K-block — the rounding points a hardware bf16 accumulator imposes at block granularity, with some extra instruction overhead charged to the bf16 arm. Even with that caveat, the direction is clear: WMMA throughput is set by the fp8 inputs, and accumulator width buys no speed on this card. (The accuracy side is #241's: bf16 accumulation costs >2× the error at every K. Slower-or-equal and less accurate — bf16 accumulation has no case on gfx1201.)

### #350
**Q:** Whether fp8 accumulation ever wins on speed enough to justify its error on real Glimmer and Qwen4 shapes, with the verdict being yes or no with the best speed gain and its error.

**Verdict:** **No — fp8 accumulation loses on both axes at both real shapes.** At 512×2048×4096 it runs 1.039 ms vs the fp32 accumulator's 0.278 ms (−73.3% "gain") with error 0.1502 vs 3.9e-7; at decode shape 32×2048×4096 it runs 0.355 ms vs 0.077 ms (−78.3%) with error 0.1511. The per-block cast round-trip costs more time than the narrow accumulator could ever save on a WMMA part whose rate is set by the inputs, and the error is the known fp8-accumulator catastrophe (#243). There is no shape on this card where fp8 accumulation is a rational trade.

### #268 — RESOLVED (zero-blocked run, WHY session 2, Jan 1, 2027)
**Q:** Whether torch scaled_mm accumulation matches hipBLASLt accumulation bitwise on identical e4m3 inputs and scales, with the verdict being the percentage of outputs that differ at all.
**Verdict:** **No at FP32 output; effectively yes at BF16 output.** Identical e4m3 code bytes + calibrated per-tensor scales, hipBLASLt heuristic pick vs torch _scaled_mm (jobs why2_268.py / why2_268_fix.py; PC why2_268.json): FP32 outputs differ bitwise on **48.9%** (128×128×4096), **16.0%** (256×256×2048), **13.8%** (1024³) of elements — all low-bit accumulation-order differences (max |Δ| ≤ 4.3e-4; both lanes sit at rel-L2 ≈ 6e-8–1.3e-7 vs the FP64 reference, i.e. equal quality, different order). BF16 outputs differ on ≤0.006% (single-ulp rounding-boundary cases only). torch _scaled_mm is hipBLASLt underneath with its own solution pick (direct picks here: 9583/9576/9564 FP32-out, 8631/8624/8612 BF16-out) — the bitwise gap is the pick, not the library. Accident worth keeping: in the first (mis-scaled) run, ~4% of inputs were NaN codes and every output was NaN — and the two lanes still agreed bitwise on 100% of outputs; the accumulated-NaN bit pattern is lane-independent here. The old BLOCKED premise (hipblasLt headers missing) was dead — the harness compiled against /opt/rocm headers routinely (BLOCKED-AUDIT §2.2).
