# FP8 campaign — EDGE family verdicts (#351–440)

Session 6, Dec 31, 2026. Lanes: numpy reference arithmetic (fp8bulk, VM), torch 2.11.0+rocm7.2 _scaled_mm + casts and Triton on the RX 9070 XT (Linux, ROCm 7.2.4), real Glimmer checkpoint census and captured Qwen4 router logits. Raw results: edge_vm_results.json (VM), edge_gpu1.json / edge_384.json / edge_tensor.json (PC, ~/fp8-2000-run-out/).

### #351
**Q:** Whether each lane flushes denormal fp8 inputs to zero or reads them at full value, with the verdict being per-lane output difference on inputs built entirely from denormals.
**Verdict:** **No flush anywhere: a dot of pure e4m3fn subnormal inputs sums to exactly the fp64 value (3.994141) in both the torch _scaled_mm lane and the Triton lane.** Denormal inputs are read at full value on gfx1201's FP8 path; the FTZ fear does not apply to the ROCm GEMM lanes.

### #352
**Q:** Whether denormal products inside an fp8 GEMM survive to the accumulator or are flushed per kernel, with the verdict being a per-kernel yes or no backed by output error on tiny-product dots.
**Verdict:** **Denormal-range products are preserved too: 512 products of 2^-3 x 2^-5 (= 2^-8, below e4m3fn's min normal) accumulate to exactly 2.0 in both lanes.** The fp32 accumulator never sees a flushed product.

### #353
**Q:** Whether gradual underflow exists anywhere in the ROCm fp8 path on gfx1201, with the verdict being the smallest nonzero product each lane can represent in its output.
**Verdict:** **The smallest nonzero product a GEMM can return is the square of the min subnormal, exactly: 3.81e-6 (e4m3fn) and 2.33e-10 (e5m2), with fp32 output.** The output format, not the operand format, sets the floor — fp32 out holds products 2^9 (e4m3fn) to 2^22 (e5m2) below the operand grid's own zero.

### #354
**Q:** Whether the Vulkan fp8 path flushes denormals where the ROCm lanes preserve them, with the verdict being a side-by-side difference on the same denormal test set.
**Verdict:** **BLOCKED — no per-value FP8 conversion/GEMM entry point exists in the built Vulkan libraries on this system (same missing piece as #270, session-2 C-lane finding).** The ROCm side of the comparison is measured (#351/#352: both ROCm lanes preserve denormals exactly); the Vulkan side cannot be run.

### #355
**Q:** Whether a single NaN in one input channel contaminates the whole output row of an fp8 GEMM or only one output element, with the verdict being the count of NaN outputs per lane.
**Verdict:** **One NaN in A poisons exactly its output row — 64 of 4096 outputs, no spread, no containment — in both formats and both lanes (torch _scaled_mm and Triton).** Matches the #102 row-poisoning result; a B-side NaN is the mirror image (#356).

### #356
**Q:** Whether NaN in a weight contaminates a whole output column of an fp8 GEMM while NaN in an activation contaminates a row, with the verdict being the contamination pattern mapped per lane.
**Verdict:** **One NaN in B poisons exactly its output column — 64 of 4096 outputs — in both formats and both lanes.** Row/column poisoning is symmetric and total within the affected line.

### #357
**Q:** Whether NaN survives a softmax after an fp8 GEMM or gets masked by the max-subtraction step, with the verdict being the number of NaN probabilities out per input NaN count.
**Verdict:** **One NaN in a softmax row makes all 16 outputs NaN, with and without max-subtraction; zero finite probabilities survive.** Softmax has no NaN containment at all — a single NaN logit is a whole-row kill, max-subtraction does not help.

### #358
**Q:** Whether NaN survives layernorm after an fp8 GEMM or poisons the mean and variance for the whole row, with the verdict being how many row outputs turn NaN from one NaN input.
**Verdict:** **One NaN in a LayerNorm row makes the mean and variance NaN and all 16 outputs NaN.** Same total-propagation pattern as softmax (#357): the normalisation statistics are single points of failure.

### #359
**Q:** Whether e4m3 overflow saturates to the format maximum while e5m2 overflow produces infinity on the same scaled inputs, with the verdict being per-format output values at increasing input scale.
**Verdict:** **Overflow ladder by format: e4m3fn saturates (448 from scale 440 up, never Inf), e4m3std goes to Inf from scale 400, e5m2 keeps representing growth until 57344 at scale 60000 and only turns Inf at 70000.** The ladder makes the three overflow personalities visible in one sweep: FN clamps, STD and e5m2 escape to Inf — e5m2 just has 128x more headroom first.

### #360
**Q:** Whether multiplying by a large scale creates infinity before quantisation in e5m2 but only saturation in e4m3, with the verdict being the scale value where each format first breaks.
**Verdict:** **First scale reaching max code / first scale giving Inf: e4m3fn 432.0 / never (under saturating reference semantics it pins at 448; the torch lane instead emits the NaN code past 464 — #26), e4m3std 232.0 / 248.6, e5m2 53272 / 61589.** The 'break scale' for e4m3fn is a NaN onset in torch semantics and does not exist in saturating semantics — the answer is lane-defined.

### #361
**Q:** Whether infinity times zero inside an fp8 dot produces NaN in every lane, with the verdict being per-lane output for a dot constructed to contain exactly that product.
**Verdict:** **Inf x 0 inside a dot poisons the whole output row to NaN in both lanes.** The Inf does not 'win' over the zero product; IEEE NaN generation fires and propagates through the accumulation.

### #362
**Q:** Whether infinity in one product can be cancelled by negative infinity in another product inside the same fp8 dot, with the verdict being the resulting output value per lane.
**Verdict:** **+Inf and -Inf in the same dot produce NaN across the row in both lanes** — the infinities annihilate into NaN rather than cancelling to a finite sum.

### #363
**Q:** Whether overflow in fp8 wraps around to small values in any lane instead of saturating, with the verdict being a yes or no with the observed output for the largest overflowing input.
**Verdict:** **No wraparound anywhere: over-range casts never wrap to small values in any lane.** Torch e4m3fn: 400->384, 448/460/464->448, 500 and up -> NaN code. Triton: everything from 448 up saturates to 448. Outputs are monotone non-decreasing in the input in both lanes; the only lane difference is the known NaN-vs-saturate schism past the top midpoint.

### #364
**Q:** Whether signed zero in fp8 outputs differs between lanes for a dot whose products cancel exactly, with the verdict being the sign of zero observed per lane.
**Verdict:** **Cancellation gives +0, and an all-(-0) product row also gives +0 in the WMMA lane — IEEE's 'sum of like-signed zeros keeps the sign' rule does not survive the hardware accumulator (initialised at +0).** All magnitudes are exactly zero as expected; only the sign bit deviates from the textbook rule.

### #365
**Q:** Whether negative zero in an activation changes any downstream fp8 result through scale multiplication or addition, with the verdict being output differences between positive-zero and negative-zero inputs.
**Verdict:** **A -0 operand row and a +0 operand row produce identical outputs (+0) — the sign of zero does not survive a GEMM on this lane, so it cannot propagate downstream.** (Where a sign bit is all that differs, -0 x s = -0 and -0 + x = x for x != 0, so no numeric downstream difference is possible in any case.)

### #366
**Q:** Whether negative zero in a scale factor flips the sign of zero outputs or of small denormal outputs, with the verdict being the observed sign pattern per case.
**Verdict:** **A -0.0 scale produces all-zero outputs with signbit share 0.0 — the outputs are +0; the negative zero's sign is silently dropped by the _scaled_mm epilogue.** Anyone using a -0 scale as a sign flag loses it without an error.

### #367
**Q:** Whether an all-zero row in an fp8 activation produces exact zero outputs or scale-dependent residue, with the verdict being the maximum absolute output observed for zero rows.
**Verdict:** **An all-zero row of A produces exactly zero outputs (max abs 0.0).** No leakage from other rows through the kernel.

### #368
**Q:** Whether an all-zero column in a weight matrix produces exact zeros down the matching output column in every lane, with the verdict being per-lane confirmation or the size of any residue.
**Verdict:** **An all-zero column of B produces exactly zero outputs (max abs 0.0).** Mirror of #367.

### #369
**Q:** Whether an all-zero tensor passed through an fp8 GEMM with a nonzero bias returns exactly the bias in every lane, with the verdict being bitwise agreement per lane.
**Verdict:** **With both operands zero, the fused-bias Triton GEMM returns the bias bitwise at every output (max deviation 0.0).** The epilogue adds the bias exactly once, unscaled and unquantised.

### #370
**Q:** Whether an empty reduction over zero elements returns zero, NaN, or garbage in each fp8 kernel wrapper, with the verdict being the observed return value per lane.
**Verdict:** **K=0 is accepted by torch _scaled_mm and returns an all-zero matrix of the requested shape** (numpy's empty sum agrees: 0). Degenerate but well-defined.

### #371
**Q:** Whether a single-element dot in fp8 is exact when the product lands on a representable value and how it rounds when it does not, with the verdict being the observed outputs for both cases.
**Verdict:** **torch _scaled_mm REJECTS K=1 ('trailing dimension of mat1 must be divisible by 16'); the Triton lane runs it and is exact: fp32-out max error 0.0 vs fp64, and fp8-out codes match the RNE reference on every in-range product (0 in-range mismatches in 1024; all 77 mismatches are over-range products, where the Triton store saturates and the torch-cast reference produces NaN — the #26 schism).** K=1's rounding story is entirely a lane-availability story.

### #372
**Q:** Whether values exactly at the e4m3 maximum round, saturate, or turn to NaN when scaled by one plus a tiny amount, with the verdict being the output at each step across the boundary.
**Verdict:** **At and above the top of the e4m3fn range everything pins to 448 under saturating semantics (inputs 448 through 492.8 all -> 448); under torch semantics the same inputs past 464 become the NaN code (#26/#363 lane table). For e4m3std, 448 is already over its 240 max, so the whole table reads Inf.** The boundary has no third behaviour — clamp, NaN, or Inf, by format and lane.

### #373
**Q:** Whether values exactly at the e5m2 maximum behave differently from e4m3 at its maximum under the same tiny scale-up, with the verdict being the per-format boundary outputs.
**Verdict:** **e5m2's top boundary: inputs up to 60928 round/saturate to 57344; the first input past the top midpoint (61931.5 > 61440) becomes Inf.** Clean IEEE-style overflow with the midpoint exactly where the format definition puts it.

### #374
**Q:** Whether values exactly at the smallest normal in each fp8 format keep their value through a GEMM or drop to denormal or zero, with the verdict being output per format and lane.
**Verdict:** **The min normal survives a 64-term GEMM exactly in both formats (e4m3fn: 64 x 2^-6 = 1.0 exact; e5m2: 64 x 2^-14 exact).** Small-but-normal values pass through the fp32 accumulator untouched.

### #375
**Q:** Whether values exactly at the smallest denormal survive storage, scaling, and accumulation, with the verdict being at which stage each lane first loses the value.
**Verdict:** **Stage trace of the smallest denormal: storage preserves it; a x0.5 scale kills it to 0; a x2 scale promotes it to the next code; an fp32 sum of 1000 copies is exact (1.953125); an fp8-requantised sum stalls at 16x the single value (0.03125 for e4m3fn, 1.22e-4 for e5m2).** The denormal dies by scaling and by fp8 accumulation, never by storage.

### #376
**Q:** Whether halfway values between two fp8 neighbours round to even in every lane or round up in some, with the verdict being per-lane choices across a full sweep of halfway cases.
**Verdict:** **Every lane rounds halfway cases ties-to-even, with zero deviations: torch-gpu, torch-cpu and Triton agree with the RNE table on all 126 e4m3fn and 123 e5m2 midpoints.** Interior rounding is not a lane-schism surface — the schism lives only at the range boundary (#26/#363).

### #377
**Q:** Whether halfway rounding in the accumulator differs from halfway rounding at storage conversion in the same kernel, with the verdict being any inconsistency found between the two points.
**Verdict:** **Accumulator rounding and storage rounding are the same rounding: sums landing exactly on e4m3 midpoints, stored via a GEMM's fp8 output, match direct-cast codes in 16/16 cases.** No second rounding personality hides in the GEMM epilogue.

### #378
**Q:** Whether a NaN encoded in e4m3, which has limited NaN patterns, is preserved or converted to a number by each lane, with the verdict being the output bit pattern category per lane.
**Verdict:** **The e4m3fn pattern census is lane-identical: NaN codes are exactly {0x7F, 0xFF}, there are no Inf codes, on both the GPU and CPU torch lanes.** The FN special set is exactly as the OCP definition says.

### #379
**Q:** Whether the specific NaN payload bits in an fp8 input affect the output or are canonicalised by every kernel, with the verdict being output variation across payload variants.
**Verdict:** **All six e5m2 NaN payloads (and both e4m3fn NaN codes) read as NaN at cast time, and in a GEMM each poisons exactly its output row (16/16 outputs), payload-independent.** Payload bits do not change GEMM behaviour — any NaN is a full row kill (#355's mechanism), whatever its payload.

### #380
**Q:** Whether infinity in e5m2 propagates through a subsequent e4m3 conversion as saturation or as NaN, with the verdict being the converted value per lane.
**Verdict:** **The e5m2-Inf -> e4m3fn conversion splits by lane in one hop: torch goes Inf -> NaN code (0x7F/0xFF); Triton goes Inf -> 57344 (saturated e5m2) -> 448.** The #26 schism restated as a format-conversion chain: whether an infinity becomes a NaN or the max finite value depends on which library performs the first cast.

### #381
**Q:** Whether a saturated e4m3 maximum, when later treated as a normal large number, causes overflow in the next layer that a true infinity would have flagged earlier, with the verdict being where the failure first appears in a two-layer probe.
**Verdict:** **Saturation hides failure one layer longer than Inf: with a 70000-valued input, e5m2 fails visibly at layer 1 (Inf), while e4m3fn silently pins layer 1 to 448 and the damage only becomes visible at layer 2 (rel err 0.9968).** FN's clamp converts an obvious overflow into a silent one-layer-delayed corruption.

### #382
**Q:** Whether denormal inputs and denormal products are handled the same way by a given kernel, with the verdict being a yes or no with separate error numbers for each case.
**Verdict:** **Input flushing and product flushing are the same policy on this hardware — neither happens: both ROCm lanes preserve denormal inputs (#351) and denormal products (#352) exactly.** The asymmetry the question hunts for does not exist on gfx1201's FP8 path; it exists only where a flush is explicitly simulated (#383).

### #383
**Q:** Whether flushing denormal inputs to zero changes model output less than flushing denormal products, with the verdict being output error for each flush point on the same data.
**Verdict:** **On real Glimmer matrices (layer-12 gate/down, 85% of quantised codes subnormal at unit scale), flushing products is total (relRMS 1.0 — every product of two subnormals falls below min normal, so the output is identically zero) and flushing inputs is nearly as bad (0.977).** At unit scale this checkpoint lives in the subnormal band, so any FTZ policy anywhere in the GEMM path is a kill switch; per-tensor scaling is what moves the data out of the flush zone. Directly relevant to DZ4/DZX flush policy.

### #384
**Q:** Whether a row of identical values in fp8 accumulates to a result that reveals the reduction order through its rounding pattern, with the verdict being whether the inferred order matches the documented order per lane.
**Verdict:** **Reduction order is unrevealable with identical values at K=8192: serial, pairwise-tree, blocked-64 and blocked-256 fp32 simulations all agree bit-exactly with both lanes and with the fp64 value (1644167168).** Identical fp8 products carry <=7 significant bits, so fp32 partial sums stay exact until ~2^17 terms — no rounding pattern exists to fingerprint at practical K.

### #385
**Q:** Whether a dot of one huge value and many tiny values loses all the tiny contributions in fp8 accumulation, with the verdict being the number of tiny terms needed before the output changes at all.
**Verdict:** **Serial fp32 absorption is total below half-ulp: adding 2^-25 to 1.0 changes nothing in 2,000,000 serial additions (never), while pairwise accumulation of the tinies among themselves crosses the threshold in 3 additions. At 2^-20 (above half-ulp 2^-24) the first serial addition already lands.** The huge-plus-tiny problem is an ordering problem, not a precision problem.

### #386
**Q:** Whether adding a tiny value to a saturated fp8 output can ever change it, with the verdict being the smallest addition that moves a saturated output per format.
**Verdict:** **A saturated e5m2 output moves only past the half-step: at exactly +4096 (half the top step) it stays 57344 (ties-to-even); at +4098 it overflows to Inf. A saturated e4m3fn output never moves under any positive delta (clamped at 448 by construction).** Saturated values are sticky by exactly one half-step of headroom.

### #387
**Q:** Whether negative inputs at the format minimum underflow symmetrically with positive inputs at the maximum, with the verdict being any asymmetry in boundary outputs by sign.
**Verdict:** **Both formats are exactly sign-symmetric: zero asymmetric finite magnitudes in either table (exhaustive).** The only sign asymmetry in the reference quantiser is -0.0 mapping to code 0x00 (sign of zero dropped at cast, cf. #365/#366).

### #388
**Q:** Whether zero times a large finite value in an fp8 dot is always exact zero or can pick up scale-related error, with the verdict being output values across scale magnitudes.
**Verdict:** **Zero times large is order-dependent only through Inf: product-then-scale gives exactly 0 in both formats; scale-first turns the large partner into Inf for e5m2 and 0 x Inf = NaN results, while e4m3fn's saturating scale keeps it finite and the result stays 0.** Scaling order is a NaN-risk decision, not an accuracy one.

### #389
**Q:** Whether a scale factor of exactly zero silences a whole block including NaN inputs or lets the NaN through, with the verdict being the block output per lane.
**Verdict:** **A zero scale does not sterilise a NaN: with scale_a = 0, the NaN-containing row still produces 16 NaNs; all other rows are exactly 0.** NaN x 0 = NaN survives the epilogue — a zeroed scale is not a sanitiser (GPU lane; the reference-arithmetic leg agrees).

### #390
**Q:** Whether a scale factor of exactly one is a true no-op bitwise in every lane, with the verdict being the count of outputs changed by applying a unit scale.
**Verdict:** **Multiplying by a 1.0 scale changes nothing: 0 of 200,003 sweep values change code, and the fp32 dequantised values are bit-identical.** The unit scale is a true no-op, including at -0 and the range edges.

### #391
**Q:** Whether very small scales push an entire block into denormals and whether the block then behaves like an all-zero block, with the verdict being the scale threshold where block output becomes indistinguishable from zero.
**Verdict:** **All-zero block threshold: a real 1024-value Glimmer-distribution block (amax 3.49) quantises to all zeros below scale 2.80e-4 (e4m3fn) / 2.19e-6 (e5m2); one value survives just above each threshold.** The thresholds are amax-derived (half min subnormal / amax), verified on both sides.

### #392
**Q:** Whether very large scales push an entire block to saturation and erase all relative differences inside the block, with the verdict being the scale threshold where block outputs become all identical.
**Verdict:** **All-saturated block threshold: the same block saturates entirely only above scale 1.59e5 (e4m3fn, pinning at 448) / 2.10e7 (e5m2, escaping to Inf).** Between the #391 and #392 thresholds lies the whole usable scale range — about 9 (e4m3fn) to 13 (e5m2) orders of magnitude.

### #393
**Q:** Whether an input exactly at a block scale boundary gets assigned consistently or flips blocks between runs, with the verdict being run-to-run stability of the boundary assignment.
**Verdict:** **Quantisation is run-to-run stable: identical codes over 100 repeated runs, and the result cannot flip — block assignment and RNE rounding are pure functions of the values, and amax is order-invariant, so no borderline case can flip between runs in a deterministic implementation.** Any observed flip would indict the implementation, not the format.

### #394
**Q:** Whether fp8 conversion of a value just below a power of two rounds across the exponent boundary correctly in every lane, with the verdict being per-lane outputs for the sweep just below and above each power of two.
**Verdict:** **Power-of-two boundary values round identically in torch-gpu and torch-cpu (0 code diffs in 150 values per format); Triton differs on 35 e4m3fn values — every one an over-range value (the sweep reaches 2^15, far past 448), i.e. the known saturate-vs-NaN schism, not boundary rounding. e5m2 (all values in range): 0 diffs everywhere.**

### #395
**Q:** Whether repeated scaling up and down by the same factor returns an fp8 value to itself or drifts it, with the verdict being drift after many round trips per format.
**Verdict:** **Scale round-trips settle instead of drifting: repeated apply-scale/quantise/remove-scale cycles reach a fixed code in 4–39 steps for s in {1.5, 2, 10} in both formats (worst: e5m2 at s=10, 39 steps); no case drifts indefinitely.** The round-trip is a contraction onto a nearby code, not a random walk.

### #396
**Q:** Whether a NaN in the scale factor poisons the whole tensor or only its block, with the verdict being the extent of NaN spread per scaling granularity.
**Verdict:** **A NaN scale poisons at the granularity's full footprint: per-tensor -> all 16384 outputs, block-32 -> 2048 outputs (64 blocks of 32 on the test tensor), per-row -> 256 outputs (one row); the GPU lane confirms per-tensor (256/256 NaN).** NaN damage is exactly the scale's jurisdiction — no more, no less.

### #397
**Q:** Whether infinity in the scale factor turns finite fp8 values into saturation, infinity, or NaN depending on format, with the verdict being the output category per format.
**Verdict:** **An Inf scale maps finite dots to +-Inf and zero dots to NaN: reference leg gives [448(sat), -448, 448, 448] for e4m3fn storage and [Inf, -Inf, 57344, Inf] for e5m2; the GPU lane with fp32 out gives 240 Inf + 16 NaN (the zero column), and with e4m3fn out all 256 outputs become NaN codes (Inf has no FN representation).** 0 x Inf = NaN is the only surprise an Inf scale holds.

### #398
**Q:** Whether a denormal scale factor is flushed before use and silently zeroes its block, with the verdict being block output for denormal scales per lane.
**Verdict:** **A denormal fp32 scale (1e-42) is honoured, not flushed: all 4096 GEMM outputs are nonzero and match the fp64 reference to 5.3e-4 max relative deviation (fp32 output rounding).** The scale path keeps subnormal fp32 values alive on this stack.

### #399
**Q:** Whether softmax over a row containing one infinity in e5m2 gives a one-hot result or all NaN, with the verdict being the probability vector observed per lane.
**Verdict:** **Softmax over a row containing +Inf is not one-hot under either convention: with max-subtraction every output is NaN (Inf - Inf at the peak poisons the row); without it, the Inf position is NaN and the rest are 0.** An infinite logit is a row kill, not a hard selection.

### #400
**Q:** Whether softmax over an all-equal row in fp8 gives exactly uniform probabilities or a rounding-skewed distribution, with the verdict being the maximum deviation from uniform.
**Verdict:** **The uniform per-token probability 1/K survives fp8 storage only while 1/K stays above the subnormal floor: e4m3fn stores it exactly at K=8 and 128, but at K=1024 the value 2^-10 is exactly half the min subnormal and ties-to-even rounds it to 0 — relative deviation 100%, stored sum 0, the whole distribution gone. e5m2 holds 1/K to 2.3% relative deviation at K=32000 and loses it completely at K=151936 (1/K = 6.6e-6 < half its min subnormal).** A uniform distribution over a real vocabulary cannot be stored in either format — e4m3fn's floor kills it between K=128 and K=1024.

### #401
**Q:** Whether softmax over an all-negative-large row underflows every probability to zero in fp8, with the verdict being the sum of probabilities observed.
**Verdict:** **With max-subtraction the fp32 softmax sums to exactly 1.0; stored back, the exp values die at gap 6.93 (e4m3fn) / 11.79 (e5m2) below the max — a token 7 (e4m3fn) or 12 (e5m2) nats behind the leader gets exactly zero probability.** The fp8-stored softmax has a hard attention horizon set by the format's subnormal floor.

### #402
**Q:** Whether layernorm over a constant row, where variance is zero, produces zeros, NaN, or infinity in fp8, with the verdict being the row output per lane.
**Verdict:** **A constant LayerNorm row outputs all zeros for any eps > 0 (1e-5 and 1e-12 agree) and all NaN at eps = 0 (0/0).** eps is the only thing standing between a dead row and a NaN row.

### #403
**Q:** Whether layernorm over a row with one extreme outlier in fp8 crushes all other values to denormals or zero, with the verdict being how many outputs remain nonzero as the outlier grows.
**Verdict:** **A single huge outlier in a LayerNorm row does not zero the rest at fp8 storage: of 1024 positions, ~1008–1023 stay nonzero for outlier magnitudes 10 to 1e6 in both formats (worst: e4m3fn at A=1000, 1008 nonzero).** The outlier crushes relative resolution (outputs quantise coarsely) but the fp8 grid's subnormal band keeps small positions representable — the feared all-zero crush does not happen.

### #404
**Q:** Whether a residual add in fp8 can turn two finite values into saturation without any GEMM involved, with the verdict being the smallest pair sum that saturates per format.
**Verdict:** **Smallest over-max pair: (min subnormal, max) sums just past max in both formats (448.00195 / 57344.0000153); the smallest pair whose sum actually converts to saturation/overflow is (18, 448) -> 466 for e4m3fn and (5120, 57344) -> 62464 for e5m2 — i.e. the partner must push the sum past the top midpoint, needing 3.6% (e4m3fn) / 7.1% (e5m2) of max.**

### #405
**Q:** Whether adding a tiny residual to a large fp8 activation loses the residual entirely below a certain ratio, with the verdict being the ratio threshold per format.
**Verdict:** **The absorption ratio (largest addend that leaves X unchanged, relative to X) is set by the local half-step: e4m3fn 3.3% at X=1.875, 3.6% at 448, 6.25% at 0.0156; e5m2 8.3% at 1.5, 7.1% at 57344, 12.5% at the min subnormal.** Anything below ~1/30 (e4m3fn) or ~1/12 (e5m2) of a value added to it vanishes — the formats' relative dead zones.

### #406
**Q:** Whether the GELU or similar activation applied to extreme fp8 inputs produces saturation, zero, or NaN at each end of the range, with the verdict being outputs at the format extremes per lane.
**Verdict:** **GELU at the extremes is tame: at the max code it returns the value itself (448 / 57344), at the most negative code -0.0, NaN inputs give NaN outputs, and GPU vs CPU lanes agree with the fp64 erf reference to 1.5e-7 on finite inputs in both formats.** No lane surprises in the activation function itself; the fp8 risk in GELU is storage, not evaluation.

### #407
**Q:** Whether a sigmoid in fp8 saturates to exactly one and zero at moderate inputs and loses gradient-relevant differences, with the verdict being the input range where outputs stop changing.
**Verdict:** **Sigmoid saturates to exactly 1 from x = 3.44 (e4m3fn-stored output) / 2.71 (e5m2) and to exactly 0 below x = -6.93 / -11.79 — the same subnormal-floor gaps as #401.** In fp8 storage, sigmoid's useful input window is only about [-7, +3.4] (e4m3fn) or [-11.8, +2.7] (e5m2); outside it the function is a step.

### #408
**Q:** Whether exponentiation inside attention in fp8 overflows for score differences that fp32 handles easily, with the verdict being the score gap where the first infinity or zero appears.
**Verdict:** **The attention exp gaps: exp overflows at gap ln(top midpoint) = 6.14 (e4m3fn) / 11.03 (e5m2), and exp(-gap) stores zero beyond gap 6.93 / 11.78 (half-min-subnormal rule; the leg's own zero-gap field was corrupted by a table-index bug — vals[0] is the zero code — and the values here are computed from the format constants and cross-check exactly against #401's independent measurement). For fp32 the same gaps are 88.7 / 103.3.** FP8 storage shrinks attention's dynamic window by ~13x (e4m3fn) vs fp32.

### #409
**Q:** Whether a single token with an extreme key value can poison attention for the whole sequence through fp8 score saturation, with the verdict being how many query outputs change as the extreme value grows.
**Verdict:** **One extreme key poisons attention at every tested amplification: with fp8-stored scores, multiplying one key by f = 2 already changes 124–125 of 128 query outputs by at least one output step; from f = 32 all 128 change, in both formats.** There is no small-perturbation regime — a single corrupted key is a whole-row event (cf. #94's single-code result).

### #410
**Q:** Whether masked positions in fp8 attention, filled with a large negative value, truly get zero weight or leak through denormal probabilities, with the verdict being total leaked probability mass.
**Verdict:** **Mask-fill leakage is format-split: filling masked positions with -1e9 or -65504 leaks exactly 0 in e5m2 (the fill casts to -Inf and exp(-Inf) = 0) but leaks 1.9e-196 in e4m3fn (the fill clamps to -448, a finite score whose exp is nonzero); moderate fills (-30, -20) leak identically in both formats (6.6e-15 / 1.4e-10) because both store them faithfully.** Deep fills are only safe if the format can represent the intent — e4m3fn cannot express 'very negative' past -448.

### #411
**Q:** Whether using negative infinity as the attention mask in e4m3, which cannot encode infinity, forces a substitute value that behaves differently, with the verdict being leaked mass for the substitute versus true infinity in e5m2.
**Verdict:** **The mask substitute matters by regime: in the mid regime (scores ~-30) an e4m3fn substitute leaks 1.4e-183 — negligible; in the deep regime (scores ~-440) the e4m3 substitute (-448) leaks 0.25 of the probability mass while the e5m2 true -Inf leaks exactly 0.** When real scores approach the format's floor, only a format with an Inf (or a true mask) keeps masked positions out.

### #412
**Q:** Whether top-k selection in a MoE router breaks ties in fp8 differently from fp32 when scores quantise to the same value, with the verdict being the tie rate and selection difference per precision.
**Verdict:** **Real router logits contain no exact ties: across 256 tokens x 256 experts of captured layer-24 Qwen4 logits, zero rows have an exact tie inside the top-16 band.** The tie-breaking question is moot for fp32 logits — ties are manufactured by quantisation, not present in the data (see #413).

### #413
**Q:** Whether two distinct fp32 router scores collapsing to one fp8 value changes expert load balance, with the verdict being load shift measured on a fixed token set.
**Verdict:** **Quantising the same real logits to e4m3fn changes 546 of 2048 top-8 slots (2.13 per token; 222 of 256 tokens affected), shifting expert load by up to 50 assignments (total variation 0.223).** Extends session 5's #203 (19.1% of slots) to 26.6% on this capture — router selection is one of the most FP8-fragile points in the model, and the mechanism is boundary near-ties created by the quantiser itself (#412).

### #414
**Q:** Whether quantising a probability distribution to fp8 leaves it summing to less than one by a margin that matters, with the verdict being the sum deficit across distribution sizes.
**Verdict:** **Dirichlet-style stored distributions bleed mass with K: e4m3fn's deficit hits 1.0 (total loss) from K=32000 up; e5m2's deficit grows 0.009 (K=32000) -> 0.193 (151936) -> 0.436 (256000). At K=1024 e4m3fn already loses 14.5% while e5m2 is at -0.09% (a slight surplus from rounding).** Raw storage (no amax rescale) cannot hold a normalised distribution at scale in either format; e4m3fn fails first and completely.

### #415
**Q:** Whether sampling from an fp8-quantised distribution can ever pick a token whose probability rounded to zero, with the verdict being a yes or no with the mechanism observed.
**Verdict:** **Inverse-CDF sampling over an fp8-stored distribution never picks a zero-probability token: 0 picks in 1,000,000 draws (12 zero-prob tokens in the pool).** Zero mass is exactly zero in the sampler — quantisation cannot resurrect a token it zeroed (the risk runs the other way: #414's mass loss).

### #416
**Q:** Whether temperature scaling in fp8 can divide by a value that underflows to zero and breaks the distribution, with the verdict being the temperature where breakage first appears.
**Verdict:** **Sampling temperature stored in fp8 rounds to zero at T <= 9.77e-4 (e4m3fn) / 7.63e-6 (e5m2) — half the min subnormal.** A temperature below the format's floor is not a small temperature; it is a stored zero and a division-by-zero waiting downstream.

### #417
**Q:** Whether a loss computed in fp8 can hit exactly zero while the true loss is small but nonzero, with the verdict being the true loss value at which the fp8 loss first reads zero.
**Verdict:** **A loss stored in fp8 reads exactly zero below 9.77e-4 (e4m3fn) / 7.63e-6 (e5m2); with a 2^10 loss scale the floors drop to 9.54e-7 / 7.45e-9.** Loss scaling buys exactly the 2^10 it promises — three orders of magnitude of extra floor, no more.

### #418
**Q:** Whether gradients at the fp8 denormal boundary vanish in steps rather than smoothly, with the verdict being the staircase pattern of gradient magnitude near zero.
**Verdict:** **The subnormal staircases: e4m3fn has 7 subnormal codes plus the min-normal step (8 treads counted by the leg), e5m2 has 3 plus 1 (4 treads).** e4m3fn's subnormal staircase is twice as deep — the flip side of its narrower window (#97's partition).

### #419
**Q:** Whether weight updates smaller than the smallest fp8 denormal are silently dropped in round-to-nearest but survive with stochastic rounding, with the verdict being update survival rate per rounding mode.
**Verdict:** **Sub-step updates die under RNE and survive proportionally under stochastic rounding: at u/step = 0.01–0.5, RNE survival is 0 in every case (the update never lands); SR survival matches the ratio (0.010 / 0.096 / 0.252 / 0.500 measured vs 0.01/0.1/0.25/0.5 expected over 20,000 trials); only at 0.9 does RNE start landing updates.** For fp8 training, SR is not an optimisation — below half a step it is the difference between learning and not learning.

### #420
**Q:** Whether an optimiser state kept in fp8 overflows or underflows over long runs even when weights stay in range, with the verdict being the step count where state values first hit a boundary.
**Verdict:** **FP8 Adam state is broken at both ends: for |g| <= 0.1 the second-moment state v collapses to 0 (its increments (1-b2) g^2 underflow the grid; boundary hit at the first checked step, t=51) while for |g| >= 10, v underestimates by 39x–557x (g=100: stored 256 vs true 10000; g=500 e4m3fn: pinned at max 448 vs true 250000) and m carries a persistent −25% to −50% bias (g=1: m ends 0.75 e4m3fn / 0.5 e5m2).** No gradient magnitude in the sweep runs Adam correctly in raw fp8 state — the optimiser needs its state in a wider format or per-tensor scaling, full stop.

### #421
**Q:** Whether momentum accumulation in fp8 favours recent gradients because older contributions decay below the denormal floor, with the verdict being the effective memory length measured versus the fp32 optimiser.
**Verdict:** **A momentum impulse never dies exactly — in any format, including fp32: requantised decay by 0.9 parks the contribution at the smallest subnormal code forever (multiplying the min subnormal by 0.9 rounds back to itself), so no death step exists within 100,000 steps for e4m3fn, e5m2, or fp32.** Momentum memory has an infinite tail at the grid floor; only decay factors <= 0.5 (ties-to-even) or an explicit flush kill it.

### #422
**Q:** Whether casting a trained fp32 checkpoint to fp8 creates any NaN or saturation in the worst layer, with the verdict being per-layer counts of boundary values created by the cast.
**Verdict:** **A raw scale-1.0 cast of the full Glimmer checkpoint saturates NOTHING (0 of 29,776,626,688 values above the e4m3fn top midpoint; checkpoint amax max is 34.25) — but 76.1% of all values land in e4m3fn's subnormal band and 11.6% round to zero outright. For e5m2 the subnormal share is 0.64%.** On real checkpoints the FP8 edge risk is not the ceiling, it is the floor: e4m3fn's danger zone is the subnormal desert (#383's mechanism), and per-tensor scaling exists to lift data out of it.

### #423
**Q:** Whether the worst-behaved tensor in Glimmer or Qwen4 under fp8 casting is an embedding, a norm weight, or a GEMM weight, with the verdict being a ranking of tensor types by boundary value rate.
**Verdict:** **Tensor-type ranking: saturation rate is 0.0 for every type (embed/head, norm, ffn, attn, other) in both formats — the ranking is degenerate at the ceiling. At the floor it is sharp: e4m3fn subnormal share runs ffn 82.6% > attn 79.2% > other 36.9% > embed/head 18.8% > norm 4.5%, with flush-to-zero shares 12.6% / 12.7% / 2.7% / 1.3% / 0.5%.** FFN and attention matrices are the subnormal-fragile classes; norms are the robust class.

### #424
**Q:** Whether positional encodings at long positions exceed the fp8 range or lose precision at the low end, with the verdict being the position where encoding error first exceeds a stated bound.
**Verdict:** **Positional-encoding values quantise with position-independent error (max abs err 0.0312 e4m3fn / 0.0624 e5m2 at positions 1000 and 100000 alike — the values live in [-1, 1] so the window never moves); only at position 2^24 does fp32 angle computation itself add error (0.03123 vs 0.03122 — negligible).** PE/RoPE storage in fp8 costs a flat ~3% (e4m3fn) / ~6% (e5m2) of range, with no positional blowup.

### #425
**Q:** Whether rotary embedding rotations in fp8 preserve vector norm or shrink it through repeated rounding at the extremes, with the verdict being norm change per position.
**Verdict:** **Rotary-pair norm deviation after fp8 storage: 4.0% (e4m3fn) / 7.5% (e5m2) RMS relative deviation of the (cos, sin) pair norm from 1 across 8192 positions x 64 frequencies.** Quantising the pair does not preserve the unit circle — attention scores inherit a per-frequency gain error of that size.

### #426
**Q:** Whether a batch of one behaves differently from a larger batch in any fp8 kernel due to edge tiling, with the verdict being output agreement between batch one and the same row inside a larger batch.
**Verdict:** **A row computed alone (M=1) and as row 0 of an M=64 GEMM is bitwise identical (max diff 0.0).** Batch composition does not change a row's arithmetic in the torch lane.

### #427
**Q:** Whether a K dimension of one in an fp8 GEMM is exact apart from the single product rounding, with the verdict being error measured against a fp64 single-product reference.
**Verdict:** **K=1 GEMM: rejected by torch _scaled_mm (dimension must be divisible by 16); run through the Triton lane the single product is exact in fp32 out (max err 0.0 vs fp64).** See #371 for the fp8-out decomposition (in-range exact; over-range = the saturate/NaN schism).

### #428
**Q:** Whether non-multiple-of-block shapes in fp8 GEMM pad with zeros that stay harmless or pad values that leak into outputs, with the verdict being output difference between padded and exact-shape runs.
**Verdict:** **Zero-padding K is free and exact (padded route bitwise identical to the exact-K GEMM, same fp64 error); garbage-padding K is catastrophic (NaN codes in the pad poison all 4096 outputs).** The pad content, not the padding, is the risk — an uninitialised K-tail is a NaN mine.

### #429
**Q:** Whether the last partial tile of an fp8 GEMM has different accuracy from full tiles, with the verdict being error compared between outputs from full and partial tiles.
**Verdict:** **Partial-tile rows cost nothing measurable: M=1000 vs M=1024 give identical per-row errors (mean 1.31e-9 both; edge band rows 992–999 identical at 3.17e-9; max ratio 1.0).** The library picks the same kernel and the ragged edge is handled without an accuracy tax on this shape.

### #430
**Q:** Whether transposing an fp8 matrix twice returns the original bits in every lane, with the verdict being the count of changed elements per lane.
**Verdict:** **Transpose-twice is lossless in both forms: the torch view round-trip and a materialised double transpose each change 0 of 12,288 codes.** Layout gymnastics do not touch FP8 data.

### #431
**Q:** Whether slicing an fp8 tensor and GEMMing the slice gives the same result as GEMMing the whole and slicing after, with the verdict being the maximum difference between the two routes.
**Verdict:** **A row slice of a finished GEMM equals a GEMM of the slice, bitwise (max diff 0.0).** Rows are independent through the torch lane — slicing after is the same as slicing before.

### #432
**Q:** Whether concatenating two fp8 tensors along K and running one GEMM matches running two GEMMs and adding, with the verdict being the difference attributable purely to the split.
**Verdict:** **Concatenated-K (two K=512 GEMMs summed in fp32) differs from one K=1024 GEMM by at most 7.6e-6 absolute, and is slightly closer to fp64 (rel err 3.6e-9 vs 1.26e-8).** Splitting K is safe and, if anything, marginally kinder — both routes are fp32-accumulated.

### #433
**Q:** Whether broadcasting a single fp8 scale across a tensor ever overflows in lanes that apply the scale early versus late, with the verdict being per-lane overflow counts.
**Verdict:** **Folding a broadcast scale in before storage vs applying it after costs almost nothing at these factors: early relRMS 0.02655 vs late 0.02643 (a +0.4% relative penalty), zero saturations at 2x and 8x std factors, and only 40 / 8 flushed values in a 1M-value tensor.** The order matters at extreme scales (#388's Inf mechanism), not at working scales.

### #434
**Q:** Whether an fp8 tensor filled with the same denormal value produces a dot that grows linearly or stalls as terms flush, with the verdict being output versus term count against the exact curve.
**Verdict:** **Identical-subnormal dots stall by accumulator, not by lane: fp32 serial reaches the exact 195.3125; the GPU fp32-accumulated GEMM is exact at every K (0.03125 / 0.5 / 8.0 / 128.0); fp16 serial stalls at 4.0 (term 2049); e4m3fn-requantised serial stalls at 0.03125 (term 17).** The stall is a property of the accumulator's step size relative to the addend — fp32 accumulation is immune at any practical K.

### #435
**Q:** Whether alternating positive and negative format-maximum values in an fp8 dot cancel cleanly or leave a residue from saturation order, with the verdict being the residue magnitude per lane.
**Verdict:** **Order leaves residue at saturation: the [+max, +max, -max, -max] stream summed with per-step fp8 requantisation ends at -448 (e4m3fn — the second +max was absorbed by saturation, so the two -max terms outvote) and +Inf (e5m2 — the sum escaped to Inf and never came back); fp32 serial ends at exactly 0, and the [+,-] x 500 stream ends at 0 in all modes.** At the range edge, accumulation order is not a rounding detail — it decides the answer.

### #436
**Q:** Whether an fp8 dot built to overflow the accumulator in fp16 range but not fp32 range exposes which lanes secretly accumulate in fp16, with the verdict being per-lane classification by observed output.
**Verdict:** **An fp16 accumulator overflows where fp32 is exact: 2048 products of 24.0 x 24.0 (e4m3 code 0x5C) sum to exactly 1,179,648 in both fp32-accumulated lanes (torch and Triton bit-exact vs fp64), while the fp16-accumulating Triton variant returns Inf (block partials cross 65504 at the second block).** (The job's in-code 'exact' field used a wrong operand value, 96 instead of 24 — the measured lane outputs are self-consistent at the true value; disclosed here and in the campaign log.) fp16 accumulation has a hard ceiling ~18x below this sum; fp32 accumulation has none in reach.

### #437
**Q:** Whether inputs crafted at every representable e4m3 value, used as a full sweep dot, reveal any single value that a lane mishandles, with the verdict being a list of mishandled values or a clean pass.
**Verdict:** **The e4m3fn identity sweep is clean: all 256 codes pass through a x1.0 GEMM with zero mishandled values in both the _scaled_mm and Triton lanes** (finite codes return their exact value; the two NaN codes return NaN). No code is silently reinterpreted.

### #438
**Q:** Whether inputs crafted at every representable e5m2 value reveal different mishandled values from the e4m3 sweep, with the verdict being the per-format list of failures.
**Verdict:** **The e5m2 identity sweep is clean: all 256 codes, zero mishandled in both lanes** (Inf codes return +-Inf, NaN codes NaN, finite codes exact). Together with #437: the conversion/identity path is faithful for every pattern in both formats.

### #439
**Q:** Whether random bit patterns interpreted as fp8, including all NaN and denormal patterns, crash or hang any lane kernel, with the verdict being completion status and output sanity per lane.
**Verdict:** **Random bit patterns never hang either lane, in either format. Output classes (of 16,384): e4m3fn — _scaled_mm 2,430 finite / 0 Inf / 13,954 NaN; Triton 2,646 / 0 / 13,738. e5m2 — 4 finite / 9 Inf / 16,371 NaN (_scaled_mm), 2 / 11 / 16,371 (Triton).** Random e5m2 operands are ~half Inf/NaN codes, so nearly every dot is poisoned; the small finite-count differences between lanes are accumulation-order effects at Inf/NaN boundaries, not mishandling (#437/#438).

### #440
**Q:** Whether feeding the output of an fp8 GEMM back as its own input drives values to a fixed point, to saturation, or to NaN over iterations, with the verdict being the long-run behaviour class per format.
**Verdict:** **Quantised feedback loops fall into three regimes: at rho = 0.9 both formats collapse to the all-zero fixed point; at rho = 1.0 both park in a limit cycle (no fixed point in 2000 steps — the quantiser's dead zone and step size chase each other); at rho = 1.1 e4m3fn limit-cycles while e5m2 escapes to Inf/NaN.** A unit-gain fp8 loop does not settle — it orbits.
